/**
 * Programmatic video & audio inspection, motion/action peak detection, scene-cut
 * detection, SFX transient peak finding, and head-motion-compensated lip-sync
 * alignment scoring.
 *
 * Pure numeric routines run anywhere (including Node/Vitest) with zero native
 * binaries; browser wrappers decode via Mediabunny + WebCodecs + OfflineAudioContext.
 */
import {
  ALL_FORMATS,
  AudioBufferSink,
  BlobSource,
  CanvasSink,
  Input,
} from 'mediabunny';

const round = (n: number, places = 3) => Math.round(n * 10 ** places) / 10 ** places;

export interface NormalizedRect {
  /** Left fraction in [0, 1]. */
  x: number;
  /** Top fraction in [0, 1]. */
  y: number;
  /** Width fraction in (0, 1]. */
  width: number;
  /** Height fraction in (0, 1]. */
  height: number;
}

export interface SceneBoundary {
  time: number;
  frame: number;
  mad: number;
  histDiff: number;
}

export interface MotionPeak {
  time: number;
  frame: number;
  intensity: number;
  region: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right' | 'full';
}

export interface FrozenSpan {
  start: number;
  end: number;
  duration: number;
  meanMad: number;
}

export interface WarpSpike {
  time: number;
  frame: number;
  mad: number;
  ratio: number;
}

export interface LumaAnalysis {
  duration: number;
  sampleFps: number;
  sampleCount: number;
  meanMad: number;
  medianMad: number;
  maxMad: number;
  frozenRatio: number;
  sceneBoundaries: SceneBoundary[];
  motionPeaks: MotionPeak[];
  frozenSpans: FrozenSpan[];
  warpSpikes: WarpSpike[];
  perStepMad: number[];
}

export interface TimeSpan {
  start: number;
  end: number;
  duration: number;
  rms?: number;
}

export interface AudioAnalysis {
  duration: number;
  hopSecs: number;
  rms: number;
  peak: number;
  noiseFloor: number;
  speechSegments: TimeSpan[];
  silenceSegments: TimeSpan[];
  speechSpan: [number, number] | null;
  totalSpeechSecs: number;
  truncatedEnd: boolean;
  tailRms: number;
  transientPeak: { onsetTime: number; peakTime: number; peakLevel: number } | null;
  speechEnvelope: number[];
}

export type LipSyncVerdict = 'good' | 'weak' | 'delayed' | 'voice_over' | 'truncated' | 'no_speech';

export interface LipSyncReport {
  verdict: LipSyncVerdict;
  /** 0 (completely unaligned / frozen mouth) to 100 (crisp synchronized speech). */
  score: number;
  pass: boolean;
  speechSpan: [number, number] | null;
  totalSpeechSecs: number;
  /** Fraction of active speech windows with distinct local mouth/jaw movement. */
  activeMouthRatio: number;
  /** Mean residual lower-face/mouth MAD during active speech windows. */
  mouthDuringSpeech: number;
  /** Mean residual lower-face/mouth MAD during silent windows. */
  mouthDuringSilence: number;
  /** Mean background/global MAD during active speech windows. */
  globalDuringSpeech: number;
  /** Speech-to-silence mouth motion ratio (> 1 means mouth moves more while speaking). */
  speechSilenceRatio: number;
  /** Best envelope cross-correlation lag in seconds (+ means mouth moves AFTER audio). */
  lagSeconds: number;
  /** Pearson correlation at lag 0 (in [-1, 1]). */
  corrAtZero: number;
  /** Peak Pearson correlation over [-2.5s, +2.5s]. */
  corrAtBestLag: number;
  /** True when dialogue appears clipped at the end of the clip. */
  truncatedEnd: boolean;
  audioDuration?: number;
  videoDuration?: number;
  roi: NormalizedRect;
  summary: string;
  recommendation?: string;
}

export interface VideoInspectReport {
  path: string;
  duration: number;
  width: number;
  height: number;
  fps: number;
  frames: number;
  videoCodec: string | null;
  audio: {
    codec: string | null;
    sampleRate: number;
    channels: number;
    analysis: AudioAnalysis;
  } | null;
  visual: LumaAnalysis;
  issues: string[];
  sheetPath?: string;
}

/** Default lower-face / mouth inspection band for solo head-and-shoulders close-ups. */
export const DEFAULT_MOUTH_ROI: NormalizedRect = { x: 0.34, y: 0.42, width: 0.32, height: 0.28 };

function median(values: readonly number[]): number {
  if (!values.length) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid]! : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
}

function clampRect(r: NormalizedRect): NormalizedRect {
  const x = Math.max(0, Math.min(0.92, r.x));
  const y = Math.max(0, Math.min(0.92, r.y));
  const width = Math.max(0.06, Math.min(1 - x, r.width));
  const height = Math.max(0.06, Math.min(1 - y, r.height));
  return { x: round(x, 3), y: round(y, 3), width: round(width, 3), height: round(height, 3) };
}

/** Convert RGBA canvas bytes into a compact 8-bit grayscale luma buffer. */
export function rgbaToLuma(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array {
  const n = width * height;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    out[i] = (rgba[o]! * 77 + rgba[o + 1]! * 150 + rgba[o + 2]! * 29) >> 8;
  }
  return out;
}

function lumaHistogram16(frame: Uint8Array): Float64Array {
  const bins = new Float64Array(16);
  const n = frame.length || 1;
  for (let i = 0; i < frame.length; i++) bins[frame[i]! >> 4]! += 1;
  for (let b = 0; b < 16; b++) bins[b]! /= n;
  return bins;
}

function histL1(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < 16; i++) s += Math.abs(a[i]! - b[i]!);
  return s;
}

/**
 * Pure frame-sequence motion analysis: scene cut boundaries, visual action peaks
 * (for SFX syncing), static/frozen spans, and isolated warp/teleport spikes.
 */
export function analyzeLumaSequence(
  frames: readonly Uint8Array[],
  width: number,
  height: number,
  sampleFps: number,
  sourceFps = sampleFps,
  totalDuration?: number,
): LumaAnalysis {
  const fps = Math.max(0.5, sampleFps);
  const srcFps = Math.max(1, sourceFps);
  const duration = totalDuration ?? (frames.length > 1 ? (frames.length - 1) / fps : 0);
  if (frames.length < 2 || width < 2 || height < 2) {
    return {
      duration: round(duration),
      sampleFps: round(fps, 2),
      sampleCount: frames.length,
      meanMad: 0,
      medianMad: 0,
      maxMad: 0,
      frozenRatio: frames.length ? 1 : 0,
      sceneBoundaries: [],
      motionPeaks: [],
      frozenSpans: duration >= 0.8 ? [{ start: 0, end: round(duration, 2), duration: round(duration, 2), meanMad: 0 }] : [],
      warpSpikes: [],
      perStepMad: [],
    };
  }

  const hw = width >> 1;
  const hh = height >> 1;
  const n = width * height;
  const steps = frames.length - 1;
  const perStepMad: number[] = new Array(steps);
  const perStepHist: number[] = new Array(steps);
  const perStepRegion: MotionPeak['region'][] = new Array(steps);

  let prevHist = lumaHistogram16(frames[0]!);
  for (let i = 0; i < steps; i++) {
    const a = frames[i]!;
    const b = frames[i + 1]!;
    let sum = 0;
    let q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      const bottom = y >= hh;
      for (let x = 0; x < width; x++) {
        const d = Math.abs(b[row + x]! - a[row + x]!);
        sum += d;
        const right = x >= hw;
        if (!bottom && !right) { q0 += d; c0++; }
        else if (!bottom && right) { q1 += d; c1++; }
        else if (bottom && !right) { q2 += d; c2++; }
        else { q3 += d; c3++; }
      }
    }
    const mad = sum / n;
    perStepMad[i] = round(mad, 3);
    const curHist = lumaHistogram16(b);
    perStepHist[i] = histL1(prevHist, curHist);
    prevHist = curHist;

    const qm = [
      { r: 'top-left' as const, v: c0 ? q0 / c0 : 0 },
      { r: 'top-right' as const, v: c1 ? q1 / c1 : 0 },
      { r: 'bottom-left' as const, v: c2 ? q2 / c2 : 0 },
      { r: 'bottom-right' as const, v: c3 ? q3 / c3 : 0 },
    ].sort((u, v) => v.v - u.v);
    perStepRegion[i] = qm[0]!.v > qm[1]!.v * 1.25 && qm[0]!.v > 1.0 ? qm[0]!.r : 'full';
  }

  const meanMad = perStepMad.reduce((s, v) => s + v, 0) / steps;
  const medMad = median(perStepMad);
  const maxMad = Math.max(...perStepMad);

  // Scene cut boundaries
  const cutIndices = new Set<number>();
  const sceneBoundaries: SceneBoundary[] = [];
  const minCutGap = Math.max(1, Math.round(0.4 * fps));
  let lastCut = -minCutGap;
  for (let i = 0; i < steps; i++) {
    const m = perStepMad[i]!;
    const h = perStepHist[i]!;
    const isCut = (h >= 0.42 && m >= 24) || (m >= 48 && h >= 0.25);
    if (isCut && i - lastCut >= minCutGap) {
      cutIndices.add(i);
      lastCut = i;
      const time = (i + 1) / fps;
      sceneBoundaries.push({
        time: round(time, 2),
        frame: Math.round(time * srcFps),
        mad: round(m, 2),
        histDiff: round(h, 3),
      });
    }
  }

  // Frozen / static stretches (>= 0.8 s with MAD < 0.75)
  const FREEZE_MAD = 0.75;
  const frozenSpans: FrozenSpan[] = [];
  let frozenSteps = 0;
  let runStart = -1;
  let runSum = 0;
  const flushRun = (endIdx: number) => {
    if (runStart < 0) return;
    const len = endIdx - runStart;
    const dur = len / fps;
    if (dur >= 0.8) {
      frozenSpans.push({
        start: round(runStart / fps, 2),
        end: round(Math.min(duration, endIdx / fps), 2),
        duration: round(dur, 2),
        meanMad: round(runSum / len, 2),
      });
    }
    runStart = -1;
    runSum = 0;
  };
  for (let i = 0; i < steps; i++) {
    if (perStepMad[i]! < FREEZE_MAD) {
      frozenSteps++;
      if (runStart < 0) runStart = i;
      runSum += perStepMad[i]!;
    } else {
      flushRun(i);
    }
  }
  flushRun(steps);

  // Local motion/action peaks (non-cut maxima for SFX snapping)
  const peakThresh = Math.max(2.0, medMad * 1.35);
  const candidates: Array<{ i: number; v: number }> = [];
  for (let i = 0; i < steps; i++) {
    if (cutIndices.has(i)) continue;
    const v = perStepMad[i]!;
    if (v < peakThresh) continue;
    const prev = i > 0 ? perStepMad[i - 1]! : 0;
    const next = i + 1 < steps ? perStepMad[i + 1]! : 0;
    if (v >= prev && v >= next) candidates.push({ i, v });
  }
  candidates.sort((a, b) => b.v - a.v);
  const minPeakGap = Math.max(1, Math.round(0.45 * fps));
  const chosen: number[] = [];
  const motionPeaks: MotionPeak[] = [];
  for (const c of candidates) {
    if (chosen.some((j) => Math.abs(j - c.i) < minPeakGap)) continue;
    chosen.push(c.i);
    const time = (c.i + 0.5) / fps;
    motionPeaks.push({
      time: round(time, 2),
      frame: Math.round(time * srcFps),
      intensity: round(c.v, 2),
      region: perStepRegion[c.i]!,
    });
    if (motionPeaks.length >= 8) break;
  }

  // Isolated warp / teleport anomalies inside a continuous shot
  const warpSpikes: WarpSpike[] = [];
  const halfWin = Math.max(2, Math.round(0.6 * fps));
  for (let i = 0; i < steps; i++) {
    if (cutIndices.has(i)) continue;
    const m = perStepMad[i]!;
    if (m < 18) continue;
    const neighbors: number[] = [];
    for (let j = Math.max(0, i - halfWin); j <= Math.min(steps - 1, i + halfWin); j++) {
      if (Math.abs(j - i) > 1 && !cutIndices.has(j)) neighbors.push(perStepMad[j]!);
    }
    const base = Math.max(1.5, median(neighbors));
    const ratio = m / base;
    if (ratio >= 3.5 && perStepHist[i]! < 0.42) {
      const time = (i + 0.5) / fps;
      warpSpikes.push({
        time: round(time, 2),
        frame: Math.round(time * srcFps),
        mad: round(m, 2),
        ratio: round(ratio, 2),
      });
    }
  }

  return {
    duration: round(duration),
    sampleFps: round(fps, 2),
    sampleCount: frames.length,
    meanMad: round(meanMad, 2),
    medianMad: round(medMad, 2),
    maxMad: round(maxMad, 2),
    frozenRatio: round(frozenSteps / steps, 3),
    sceneBoundaries,
    motionPeaks,
    frozenSpans,
    warpSpikes: warpSpikes.slice(0, 8),
    perStepMad,
  };
}

/**
 * Find the sharpest transient onset & peak inside a sound effect waveform so SFX
 * placement (`alignPeak: true`) lands the actual impact rather than leading silence.
 */
export function findAudioTransientPeak(
  mono: Float32Array,
  sampleRate: number,
): { onsetTime: number; peakTime: number; peakLevel: number } | null {
  if (!mono.length || sampleRate <= 0) return null;
  const hop = Math.max(1, Math.round(sampleRate * 0.005)); // 5 ms resolution
  const nHops = Math.ceil(mono.length / hop);
  const env = new Float32Array(nHops);
  let maxPeak = 0;
  let peakIdx = 0;
  for (let h = 0; h < nHops; h++) {
    const start = h * hop;
    const end = Math.min(mono.length, start + hop);
    let sumSq = 0;
    for (let i = start; i < end; i++) sumSq += mono[i]! * mono[i]!;
    const r = Math.sqrt(sumSq / Math.max(1, end - start));
    env[h] = r;
    if (r > maxPeak) {
      maxPeak = r;
      peakIdx = h;
    }
  }
  if (maxPeak < 0.005) return null;
  // Walk back from peak to where energy first crossed 25% of peak (true percussive onset).
  const thresh = maxPeak * 0.25;
  let onsetIdx = peakIdx;
  while (onsetIdx > 0 && env[onsetIdx - 1]! >= thresh) onsetIdx--;
  return {
    onsetTime: round((onsetIdx * hop) / sampleRate, 3),
    peakTime: round(((peakIdx + 0.5) * hop) / sampleRate, 3),
    peakLevel: round(maxPeak, 3),
  };
}

/**
 * Analyze mono audio samples for speech-band energy envelope (~250–3400 Hz),
 * active speech segments, silence stretches, end-of-clip cutoff, and transient peak.
 */
export function analyzeAudioSamples(
  mono: Float32Array,
  sampleRate: number,
  hopSecs = 0.05,
): AudioAnalysis {
  const sr = Math.max(1, sampleRate);
  const duration = mono.length / sr;
  if (!mono.length) {
    return {
      duration: 0,
      hopSecs,
      rms: 0,
      peak: 0,
      noiseFloor: 0,
      speechSegments: [],
      silenceSegments: [],
      speechSpan: null,
      totalSpeechSecs: 0,
      truncatedEnd: false,
      tailRms: 0,
      transientPeak: null,
      speechEnvelope: [],
    };
  }

  // Lightweight 1-pole high-pass (~250 Hz) + low-pass (~3400 Hz) speech-band filter.
  const dt = 1 / sr;
  const rcHp = 1 / (2 * Math.PI * 250);
  const aHp = rcHp / (rcHp + dt);
  const rcLp = 1 / (2 * Math.PI * 3400);
  const aLp = dt / (rcLp + dt);

  const hop = Math.max(1, Math.round(sr * hopSecs));
  const nHops = Math.ceil(mono.length / hop);
  const speechEnvelope: number[] = new Array(nHops);

  let hpPrevY = 0;
  let hpPrevX = mono[0]!;
  let lpPrevY = 0;
  let totalSq = 0;
  let peak = 0;

  for (let h = 0; h < nHops; h++) {
    const start = h * hop;
    const end = Math.min(mono.length, start + hop);
    let bandSq = 0;
    for (let i = start; i < end; i++) {
      const x = mono[i]!;
      totalSq += x * x;
      const ax = Math.abs(x);
      if (ax > peak) peak = ax;
      const hp = aHp * (hpPrevY + x - hpPrevX);
      hpPrevX = x;
      hpPrevY = hp;
      const lp = lpPrevY + aLp * (hp - lpPrevY);
      lpPrevY = lp;
      bandSq += lp * lp;
    }
    speechEnvelope[h] = round(Math.sqrt(bandSq / Math.max(1, end - start)), 4);
  }

  const sortedEnv = speechEnvelope.slice().sort((a, b) => a - b);
  // Cap floor using the 5th percentile so clips where speech spans >85% of duration don't swallow speech as "noise".
  const noiseFloor = Math.min(0.016, sortedEnv[Math.floor(sortedEnv.length * 0.05)] ?? 0);
  const speechThresh = Math.min(0.04, Math.max(0.012, noiseFloor * 2.5));

  // Merge active hops separated by <= 0.35 s, drop ultra-short clicks (< 0.12 s).
  const rawSpans: Array<[number, number]> = [];
  let s = -1;
  for (let h = 0; h < nHops; h++) {
    if (speechEnvelope[h]! >= speechThresh) {
      if (s < 0) s = h;
    } else if (s >= 0) {
      rawSpans.push([s, h]);
      s = -1;
    }
  }
  if (s >= 0) rawSpans.push([s, nHops]);

  const gapHops = Math.round(0.35 / hopSecs);
  const merged: Array<[number, number]> = [];
  for (const [a, b] of rawSpans) {
    const last = merged[merged.length - 1];
    if (last && a <= last[1] + gapHops) last[1] = b;
    else merged.push([a, b]);
  }

  const speechSegments: TimeSpan[] = [];
  let activeSum = 0;
  let activeCount = 0;
  for (const [a, b] of merged) {
    const startT = a * hopSecs;
    const endT = Math.min(duration, b * hopSecs);
    const dur = endT - startT;
    if (dur < 0.12) continue;
    let sum = 0;
    for (let h = a; h < b; h++) {
      sum += speechEnvelope[h]!;
      activeSum += speechEnvelope[h]!;
      activeCount++;
    }
    speechSegments.push({ start: round(startT, 2), end: round(endT, 2), duration: round(dur, 2), rms: round(sum / (b - a), 4) });
  }

  const silenceSegments: TimeSpan[] = [];
  let cursor = 0;
  for (const seg of speechSegments) {
    if (seg.start - cursor >= 0.5) {
      silenceSegments.push({ start: round(cursor, 2), end: seg.start, duration: round(seg.start - cursor, 2) });
    }
    cursor = seg.end;
  }
  if (duration - cursor >= 0.5) {
    silenceSegments.push({ start: round(cursor, 2), end: round(duration, 2), duration: round(duration - cursor, 2) });
  }

  const totalSpeechSecs = speechSegments.reduce((acc, seg) => acc + seg.duration, 0);
  const speechSpan: [number, number] | null = speechSegments.length
    ? [speechSegments[0]!.start, speechSegments[speechSegments.length - 1]!.end]
    : null;

  // Tail cutoff check: last ~120 ms of the SPEECH-BAND envelope (not raw ambience/SFX bass) still strongly energetic.
  const tailHops = Math.min(nHops, Math.max(1, Math.round(0.12 / Math.max(0.01, hopSecs))));
  let tailSum = 0;
  for (let h = nHops - tailHops; h < nHops; h++) tailSum += speechEnvelope[h]!;
  const tailRms = tailSum / tailHops;
  const meanActive = activeCount > 0 ? activeSum / activeCount : 0;
  const truncatedEnd =
    totalSpeechSecs >= 0.4 &&
    tailRms >= Math.max(0.025, meanActive * 0.48) &&
    tailRms > noiseFloor * 2.5;

  return {
    duration: round(duration),
    hopSecs,
    rms: round(Math.sqrt(totalSq / mono.length), 4),
    peak: round(peak, 3),
    noiseFloor: round(noiseFloor, 4),
    speechSegments,
    silenceSegments,
    speechSpan,
    totalSpeechSecs: round(totalSpeechSecs, 2),
    truncatedEnd,
    tailRms: round(tailRms, 4),
    transientPeak: findAudioTransientPeak(mono, sr),
    speechEnvelope,
  };
}

/**
 * Compute residual local motion inside `roi` after compensating for dominant 2D head/camera
 * translation `(dx, dy)` estimated from the surrounding context band.
 */
export function compensatedRoiMotion(
  prev: Uint8Array,
  curr: Uint8Array,
  width: number,
  height: number,
  roi: NormalizedRect = DEFAULT_MOUTH_ROI,
  searchRadius = 4,
): { localMad: number; effectiveMad: number; peakCellMad: number; globalMad: number; shiftX: number; shiftY: number } {
  const r = clampRect(roi);
  const rx0 = Math.max(0, Math.floor(r.x * width));
  const ry0 = Math.max(0, Math.floor(r.y * height));
  const rx1 = Math.min(width, Math.ceil((r.x + r.width) * width));
  const ry1 = Math.min(height, Math.ceil((r.y + r.height) * height));

  // Uncompensated global frame MAD.
  let gSum = 0;
  const n = width * height || 1;
  for (let i = 0; i < n; i++) gSum += Math.abs(curr[i]! - prev[i]!);
  const globalMad = gSum / n;

  // Estimate dominant integer translation from forehead / upper-face / cheeks outside `roi`.
  const padX = Math.max(4, Math.round((rx1 - rx0) * 0.35));
  const padY = Math.max(4, Math.round((ry1 - ry0) * 0.45));
  const cx0 = Math.max(searchRadius, rx0 - padX);
  const cy0 = Math.max(searchRadius, ry0 - padY);
  const cx1 = Math.min(width - searchRadius, rx1 + padX);
  const cy1 = Math.min(height - searchRadius, ry1 + Math.round(padY * 0.3));

  let bestDx = 0;
  let bestDy = 0;
  let bestSad = Infinity;
  let bestDist = Infinity;
  for (let dy = -searchRadius; dy <= searchRadius; dy++) {
    for (let dx = -searchRadius; dx <= searchRadius; dx++) {
      let sad = 0;
      let cnt = 0;
      for (let y = cy0; y < cy1; y++) {
        const rA = y * width;
        const rB = (y + dy) * width;
        for (let x = cx0; x < cx1; x++) {
          if (x >= rx0 && x < rx1 && y >= ry0 && y < ry1) continue;
          sad += Math.abs(curr[rB + x + dx]! - prev[rA + x]!);
          cnt++;
        }
      }
      if (cnt > 0) {
        const avg = sad / cnt;
        const dist = Math.abs(dx) + Math.abs(dy);
        if (avg < bestSad - 1e-6 || (Math.abs(avg - bestSad) <= 1e-6 && dist < bestDist)) {
          bestSad = avg;
          bestDist = dist;
          bestDx = dx;
          bestDy = dy;
        }
      }
    }
  }

  // Residual non-rigid MAD inside the mouth ROI after removing `(bestDx, bestDy)`.
  // Also track a 4×4 sub-grid so small crisp cartoon mouths on flat solid fills aren't diluted away.
  const grid = 4;
  const cellSum = new Float64Array(grid * grid);
  const cellCnt = new Uint32Array(grid * grid);
  const roiW = Math.max(1, rx1 - rx0);
  const roiH = Math.max(1, ry1 - ry0);
  let lSum = 0;
  let lCnt = 0;
  for (let y = ry0; y < ry1; y++) {
    const ny = y + bestDy;
    if (ny < 0 || ny >= height) continue;
    const gy = Math.min(grid - 1, Math.floor(((y - ry0) * grid) / roiH));
    const rA = y * width;
    const rB = ny * width;
    for (let x = rx0; x < rx1; x++) {
      const nx = x + bestDx;
      if (nx < 0 || nx >= width) continue;
      const d = Math.abs(curr[rB + nx]! - prev[rA + x]!);
      lSum += d;
      lCnt++;
      const gx = Math.min(grid - 1, Math.floor(((x - rx0) * grid) / roiW));
      const idx = gy * grid + gx;
      cellSum[idx]! += d;
      cellCnt[idx]! += 1;
    }
  }
  const localMad = lCnt > 0 ? lSum / lCnt : 0;
  let top1 = 0;
  let top2 = 0;
  for (let c = 0; c < grid * grid; c++) {
    if (cellCnt[c]! < 2) continue;
    const avg = cellSum[c]! / cellCnt[c]!;
    if (avg >= top1) {
      top2 = top1;
      top1 = avg;
    } else if (avg > top2) {
      top2 = avg;
    }
  }
  const peakCellMad = top2 > 0 ? (top1 + top2) * 0.5 : top1;
  // Cartoon-safe effective mouth activity: prevents small crisp mouths on flat-colored faces from diluting below threshold
  // while staying near 0 when every sub-cell is still (true voice-over).
  const effectiveMad = Math.max(localMad, peakCellMad * 0.45);
  return { localMad, effectiveMad, peakCellMad, globalMad, shiftX: bestDx, shiftY: bestDy };
}

/**
 * Automatically locate the most speech-correlated speaking ROI across the frame when no explicit `roi` is given.
 * Finds off-center, upper-third, or stylized/cartoon character mouths (e.g. a talking fridge or wide-framed character)
 * while falling back to `DEFAULT_MOUTH_ROI` when the whole clip is static or evenly lit.
 */
export function detectBestMouthRoi(
  frames: readonly Uint8Array[],
  width: number,
  height: number,
  speechEnvelope: readonly number[],
): NormalizedRect {
  const steps = Math.min(frames.length - 1, speechEnvelope.length);
  if (steps < 3 || width < 16 || height < 16) return DEFAULT_MOUTH_ROI;

  const sortedA = speechEnvelope.slice(0, steps).sort((u, v) => u - v);
  const floor = Math.min(0.016, sortedA[Math.floor(sortedA.length * 0.05)] ?? 0);
  const speechThresh = Math.min(0.04, Math.max(0.012, floor * 2.5));
  const isSpeech: boolean[] = Array.from({ length: steps }, (_, i) => speechEnvelope[i]! >= speechThresh);
  const speechCount = isSpeech.filter(Boolean).length;
  if (speechCount < 2) return DEFAULT_MOUTH_ROI;
  const silCount = steps - speechCount;

  // Coarse 5×4 overlapping face/mouth tiles plus DEFAULT_MOUTH_ROI.
  const candidates: NormalizedRect[] = [DEFAULT_MOUTH_ROI];
  const tileW = 0.26;
  const tileH = 0.24;
  for (const y of [0.1, 0.26, 0.42, 0.58]) {
    for (const x of [0.08, 0.23, 0.37, 0.51, 0.66]) {
      candidates.push({ x, y, width: tileW, height: tileH });
    }
  }

  // Precompute fast 12×8 block MADs per frame step so scoring all 21 candidates is O(W*H*steps) once.
  const gxN = 12;
  const gyN = 8;
  const cellMad: Float32Array[] = Array.from({ length: steps }, () => new Float32Array(gxN * gyN));
  const stepGlobal = new Float32Array(steps);
  for (let i = 0; i < steps; i++) {
    const prev = frames[i]!;
    const curr = frames[i + 1]!;
    const sums = new Float64Array(gxN * gyN);
    const cnts = new Uint32Array(gxN * gyN);
    let gSum = 0;
    for (let y = 0; y < height; y++) {
      const gy = Math.min(gyN - 1, Math.floor((y * gyN) / height));
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const d = Math.abs(curr[row + x]! - prev[row + x]!);
        gSum += d;
        const gx = Math.min(gxN - 1, Math.floor((x * gxN) / width));
        const idx = gy * gxN + gx;
        sums[idx]! += d;
        cnts[idx]! += 1;
      }
    }
    stepGlobal[i] = gSum / (width * height || 1);
    const dst = cellMad[i]!;
    for (let k = 0; k < gxN * gyN; k++) dst[k] = cnts[k]! > 0 ? sums[k]! / cnts[k]! : 0;
  }

  const envSlice = speechEnvelope.slice(0, steps);
  let bestRect = DEFAULT_MOUTH_ROI;
  let bestScore = -1;
  let defaultScore = -1;

  for (let ci = 0; ci < candidates.length; ci++) {
    const c = clampRect(candidates[ci]!);
    const cx0 = Math.max(0, Math.floor(c.x * gxN));
    const cy0 = Math.max(0, Math.floor(c.y * gyN));
    const cx1 = Math.min(gxN, Math.max(cx0 + 1, Math.ceil((c.x + c.width) * gxN)));
    const cy1 = Math.min(gyN, Math.max(cy0 + 1, Math.ceil((c.y + c.height) * gyN)));

    const series: number[] = new Array(steps);
    let speechSum = 0;
    let silSum = 0;
    for (let i = 0; i < steps; i++) {
      const cm = cellMad[i]!;
      let peak1 = 0;
      let peak2 = 0;
      let sum = 0;
      let cnt = 0;
      for (let gy = cy0; gy < cy1; gy++) {
        for (let gx = cx0; gx < cx1; gx++) {
          const v = cm[gy * gxN + gx]!;
          sum += v;
          cnt++;
          if (v >= peak1) {
            peak2 = peak1;
            peak1 = v;
          } else if (v > peak2) {
            peak2 = v;
          }
        }
      }
      const mean = cnt > 0 ? sum / cnt : 0;
      const peak = peak2 > 0 ? (peak1 + peak2) * 0.5 : peak1;
      // Emphasize localized motion above the global frame floor.
      const excess = Math.max(0, Math.max(mean, peak * 0.6) - stepGlobal[i]! * 0.35);
      series[i] = excess;
      if (isSpeech[i]) speechSum += excess;
      else silSum += excess;
    }

    const speechAvg = speechSum / speechCount;
    const silAvg = silCount > 0 ? silSum / silCount : 0;
    const corr = Math.max(0, pearson(envSlice, series, 0));
    const contrast = silCount >= 2 ? Math.min(3, speechAvg / Math.max(0.25, silAvg)) : 1.0;
    // Slight preference for central/default region only on near-ties.
    const centerBonus = ci === 0 ? 1.1 : 1.0;
    const score = speechAvg * (0.6 + 0.5 * contrast + 0.9 * corr) * centerBonus;

    if (ci === 0) defaultScore = score;
    if (score > bestScore && speechAvg >= 0.9) {
      bestScore = score;
      bestRect = c;
    }
  }

  // Only leave DEFAULT_MOUTH_ROI when another tile is meaningfully stronger (> 25% better).
  if (bestRect !== DEFAULT_MOUTH_ROI && defaultScore > 0 && bestScore < defaultScore * 1.25) {
    return DEFAULT_MOUTH_ROI;
  }
  return bestRect;
}

function pearson(a: readonly number[], b: readonly number[], lag: number): number {
  const n = Math.min(a.length, b.length);
  const start = Math.max(0, -lag);
  const end = Math.min(n, n - lag);
  const len = end - start;
  if (len < 4) return 0;
  let ma = 0, mb = 0;
  for (let i = start; i < end; i++) {
    ma += a[i]!;
    mb += b[i + lag]!;
  }
  ma /= len;
  mb /= len;
  let num = 0, da = 0, db = 0;
  for (let i = start; i < end; i++) {
    const xa = a[i]! - ma;
    const xb = b[i + lag]! - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const den = Math.sqrt(da * db);
  return den > 1e-9 ? num / den : 0;
}

/**
 * Score alignment between head-motion-compensated mouth motion and speech-band audio RMS.
 * Catches voice-over (mouth closed while speaking), delayed lip movement (mouth opens after
 * silent opening actions), weak articulation, and mid-sentence audio cutoff.
 */
export function scoreLipSync(
  mouthMotion: readonly number[],
  globalMotion: readonly number[],
  speechRms: readonly number[],
  hopSecs: number,
  opts: {
    roi?: NormalizedRect;
    expectedAudioDuration?: number;
    videoDuration?: number;
    truncatedEnd?: boolean;
  } = {},
): LipSyncReport {
  const n = Math.min(mouthMotion.length, globalMotion.length, speechRms.length);
  const roi = clampRect(opts.roi ?? DEFAULT_MOUTH_ROI);
  if (n < 3 || hopSecs <= 0) {
    return {
      verdict: 'no_speech',
      score: 0,
      pass: true,
      speechSpan: null,
      totalSpeechSecs: 0,
      activeMouthRatio: 0,
      mouthDuringSpeech: 0,
      mouthDuringSilence: 0,
      globalDuringSpeech: 0,
      speechSilenceRatio: 0,
      lagSeconds: 0,
      corrAtZero: 0,
      corrAtBestLag: 0,
      truncatedEnd: false,
      audioDuration: opts.expectedAudioDuration,
      videoDuration: opts.videoDuration,
      roi,
      summary: 'Clip too short to evaluate lip-sync.',
    };
  }

  const mArr = mouthMotion.slice(0, n);
  const gArr = globalMotion.slice(0, n);
  const aArr = speechRms.slice(0, n);

  const sortedA = aArr.slice().sort((u, v) => u - v);
  const floor = Math.min(0.016, sortedA[Math.floor(sortedA.length * 0.05)] ?? 0);
  const speechThresh = Math.min(0.04, Math.max(0.012, floor * 2.5));

  let firstS = -1, lastS = -1;
  let speechCount = 0, silCount = 0;
  let mSpeech = 0, mSil = 0, gSpeech = 0;
  let movingSpeechCount = 0;
  const MOUTH_ACTIVE_MAD = 1.15;

  const pureArr: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    // Only discount extreme full-frame whip-pans where global motion overwhelms local mouth activity;
    // rigid head/camera shift is already removed by compensatedRoiMotion, and cartoon characters often gesture while talking.
    const gExcess = gArr[i]! > mArr[i]! * 2.5 && gArr[i]! > 6.0 ? (gArr[i]! - mArr[i]!) * 0.25 : 0;
    pureArr[i] = Math.max(0, mArr[i]! - gExcess);
  }

  // Smooth over a tiny ±1 step (~0.1–0.2 s) syllabic window so 2D cartoon animation on 2s/3s
  // (held vowel frames between crisp mouth transitions) isn't diluted to half energy vs continuous motion,
  // while leaving truly closed voice-overs (0.2 everywhere) and delayed openings unchanged.
  const syllabicArr: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const prevM = i > 0 ? pureArr[i - 1]! : 0;
    const nextM = i + 1 < n ? pureArr[i + 1]! : 0;
    syllabicArr[i] = Math.max(pureArr[i]!, prevM * 0.85, nextM * 0.85);
  }

  for (let i = 0; i < n; i++) {
    const sm = syllabicArr[i]!;
    if (aArr[i]! >= speechThresh) {
      if (firstS < 0) firstS = i;
      lastS = i;
      speechCount++;
      mSpeech += sm;
      gSpeech += gArr[i]!;
      if (sm >= MOUTH_ACTIVE_MAD) movingSpeechCount++;
    } else {
      silCount++;
      mSil += sm;
    }
  }

  const totalSpeechSecs = speechCount * hopSecs;
  const speechSpan: [number, number] | null = firstS >= 0
    ? [round(firstS * hopSecs, 2), round((lastS + 1) * hopSecs, 2)]
    : null;

  if (totalSpeechSecs < 0.25) {
    return {
      verdict: 'no_speech',
      score: 100,
      pass: true,
      speechSpan,
      totalSpeechSecs: round(totalSpeechSecs, 2),
      activeMouthRatio: 0,
      mouthDuringSpeech: 0,
      mouthDuringSilence: silCount ? round(mSil / silCount, 2) : 0,
      globalDuringSpeech: 0,
      speechSilenceRatio: 0,
      lagSeconds: 0,
      corrAtZero: 0,
      corrAtBestLag: 0,
      truncatedEnd: false,
      audioDuration: opts.expectedAudioDuration,
      videoDuration: opts.videoDuration,
      roi,
      summary: 'No active dialogue detected in audio track.',
    };
  }

  const mouthDuringSpeech = mSpeech / speechCount;
  const mouthDuringSilence = silCount > 0 ? mSil / silCount : 0;
  const globalDuringSpeech = gSpeech / speechCount;
  const activeMouthRatio = movingSpeechCount / speechCount;
  const speechSilenceRatio = silCount > 0 ? mouthDuringSpeech / Math.max(0.25, mouthDuringSilence) : mouthDuringSpeech / 1.0;

  // Cross-correlation lag (+ lag => mouth moves AFTER audio).
  const maxLag = Math.min(Math.floor(n / 2), Math.max(1, Math.round(2.5 / hopSecs)));
  const corrAtZero = pearson(aArr, syllabicArr, 0);
  let bestLag = 0;
  let bestCorr = corrAtZero;
  for (let lag = -maxLag; lag <= maxLag; lag++) {
    const c = pearson(aArr, syllabicArr, lag);
    if (c > bestCorr) {
      bestCorr = c;
      bestLag = lag;
    }
  }
  const lagSeconds = bestLag * hopSecs;
  const durationShort = opts.expectedAudioDuration !== undefined && opts.videoDuration !== undefined
    && opts.expectedAudioDuration > opts.videoDuration + 0.15;
  const truncatedEnd = Boolean(opts.truncatedEnd || durationShort);

  let verdict: LipSyncVerdict;
  let recommendation: string | undefined;

  const clearlyDelayed =
    Math.abs(lagSeconds) >= 0.7 &&
    silCount >= 3 &&
    mouthDuringSilence >= mouthDuringSpeech * 1.35 &&
    ((bestCorr >= corrAtZero + 0.22 && bestCorr >= 0.45) ||
      (mouthDuringSilence >= mouthDuringSpeech * 1.45 && (activeMouthRatio < 0.65 || mouthDuringSpeech < 1.8)));

  if (mouthDuringSpeech < 1.0 && activeMouthRatio < 0.28) {
    verdict = 'voice_over';
    recommendation = 'Mouth stayed almost shut during speech (reads like voice-over). Put speaking FIRST in the prompt with `<d>exact line</d>`, use a solo close-up with mouth clearly visible, or call `apply_lipsync`.';
  } else if (clearlyDelayed) {
    verdict = 'delayed';
    recommendation = lagSeconds > 0
      ? `Mouth opened ~${round(lagSeconds, 1)} s AFTER speech started. Either move speaking to frame 0 in the prompt, or pass \`audio_offset: ${round(Math.min(lagSeconds, 3.0), 1)}\` with \`apply_lipsync\` / \`generate_video\`.`
      : `Mouth moved ~${round(Math.abs(lagSeconds), 1)} s BEFORE speech started. Adjust prompt timing or re-run \`apply_lipsync\`.`;
  } else if (truncatedEnd) {
    verdict = 'truncated';
    recommendation = 'Dialogue appears cut off at the end of the clip. Omit `seconds` when using `say`/`soundtrack` (or shorten the line to <= 12 words) and regenerate.';
  } else if (activeMouthRatio < 0.42 || mouthDuringSpeech < 1.55) {
    verdict = 'weak';
    recommendation = 'Mouth movement is subtle/intermittent during speech. Try `apply_lipsync` with a stronger on-camera talking prompt (or `soundtrack_mode: "inpaint"` / a new seed).';
  } else {
    verdict = 'good';
  }

  // Also append truncation notice if mouth failed AND audio was cut off.
  if (truncatedEnd && verdict !== 'truncated' && recommendation) {
    recommendation += ' Also note: dialogue appears truncated at the clip end — omit `seconds` so the clip auto-extends to fit the full line.';
  }

  // Smooth 0..100 score reflecting coverage, contrast vs silence, correlation, and sync.
  const coveragePts = Math.min(1, activeMouthRatio / 0.75) * 40;
  const energyPts = Math.min(1, mouthDuringSpeech / 3.5) * 25;
  const contrastPts = silCount >= 3 ? Math.min(1, Math.max(0, (speechSilenceRatio - 0.5) / 1.5)) * 15 : 10;
  const syncPts = Math.max(0, Math.min(1, (corrAtZero + 0.2) / 0.8)) * 20;
  const lagPenalty = clearlyDelayed ? 20 : 0;
  const truncPenalty = truncatedEnd ? 18 : 0;
  const score = Math.max(0, Math.min(100, Math.round(coveragePts + energyPts + contrastPts + syncPts - lagPenalty - truncPenalty)));
  if (verdict === 'good' && score < 50) {
    verdict = 'weak';
    recommendation = 'Mouth activity did not clearly track the speech envelope. Try `apply_lipsync` with speaking first in the prompt (or a new seed).';
  }
  const pass = (verdict === 'good' && score >= 50) || (verdict === 'weak' && score >= 52 && !truncatedEnd);

  const summary =
    `Lip-sync ${verdict.toUpperCase()} (score ${score}/100): speech ${speechSpan![0]}–${speechSpan![1]} s (${round(totalSpeechSecs, 2)} s active), ` +
    `mouth active ${Math.round(activeMouthRatio * 100)}% of speech (MAD ${round(mouthDuringSpeech, 2)} speaking vs ${round(mouthDuringSilence, 2)} silent), ` +
    `lag ${lagSeconds >= 0 ? '+' : ''}${round(lagSeconds, 2)} s${truncatedEnd ? ', AUDIO CUT OFF AT END' : ''}.`;

  return {
    verdict,
    score,
    pass,
    speechSpan,
    totalSpeechSecs: round(totalSpeechSecs, 2),
    activeMouthRatio: round(activeMouthRatio, 3),
    mouthDuringSpeech: round(mouthDuringSpeech, 2),
    mouthDuringSilence: round(mouthDuringSilence, 2),
    globalDuringSpeech: round(globalDuringSpeech, 2),
    speechSilenceRatio: round(speechSilenceRatio, 2),
    lagSeconds: round(lagSeconds, 2),
    corrAtZero: round(corrAtZero, 3),
    corrAtBestLag: round(bestCorr, 3),
    truncatedEnd,
    audioDuration: opts.expectedAudioDuration !== undefined ? round(opts.expectedAudioDuration, 2) : undefined,
    videoDuration: opts.videoDuration !== undefined ? round(opts.videoDuration, 2) : undefined,
    roi,
    summary,
    recommendation,
  };
}

// --- Browser / Mediabunny decoding wrappers --------------------------------

function openInput(bytes: Uint8Array): Input {
  return new Input({ formats: ALL_FORMATS, source: new BlobSource(new Blob([bytes as BlobPart])) });
}

async function decodeMonoAudio(bytes: Uint8Array, name: string): Promise<{ mono: Float32Array; sampleRate: number; codec: string | null; channels: number } | null> {
  if (/\.(mp3|wav|ogg|oga|opus|flac|m4a|aac|weba)$/i.test(name) && typeof OfflineAudioContext !== 'undefined') {
    try {
      const ctx = new OfflineAudioContext({ numberOfChannels: 1, length: 1, sampleRate: 16_000 });
      const buf = await ctx.decodeAudioData(bytes.slice().buffer);
      const mono = new Float32Array(buf.length);
      for (let c = 0; c < buf.numberOfChannels; c++) {
        const ch = buf.getChannelData(c);
        const w = 1 / buf.numberOfChannels;
        for (let i = 0; i < buf.length; i++) mono[i]! += ch[i]! * w;
      }
      return { mono, sampleRate: buf.sampleRate, codec: name.split('.').pop()?.toLowerCase() ?? null, channels: buf.numberOfChannels };
    } catch {
      /* fall through to container reader */
    }
  }
  const input = openInput(bytes);
  try {
    if (!(await input.canRead().catch(() => false))) return null;
    const track = await input.getPrimaryAudioTrack();
    if (!track) return null;
    const codec = await track.getCodec();
    const channels = await track.getNumberOfChannels();
    const parts: AudioBuffer[] = [];
    for await (const wrapped of new AudioBufferSink(track).buffers(0, undefined)) parts.push(wrapped.buffer);
    if (!parts.length) return null;
    const sampleRate = parts[0]!.sampleRate;
    const totalLen = parts.reduce((s, p) => s + p.length, 0);
    const mono = new Float32Array(totalLen);
    let at = 0;
    for (const p of parts) {
      const w = 1 / Math.max(1, p.numberOfChannels);
      for (let c = 0; c < p.numberOfChannels; c++) {
        const ch = p.getChannelData(c);
        for (let i = 0; i < p.length; i++) mono[at + i]! += ch[i]! * w;
      }
      at += p.length;
    }
    return { mono, sampleRate, codec, channels };
  } finally {
    input.dispose();
  }
}

async function decodeLumaSamples(
  bytes: Uint8Array,
  sampleFps: number,
  maxWidth = 160,
): Promise<{
  frames: Uint8Array[];
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  sourceFps: number;
  sourceFrames: number;
  duration: number;
  videoCodec: string | null;
  effectiveSampleFps: number;
}> {
  const input = openInput(bytes);
  try {
    if (!(await input.canRead().catch(() => false))) throw new Error('unreadable video container');
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw new Error('file has no video track');
    const stats = await track.computePacketStats();
    const sourceWidth = await track.getDisplayWidth();
    const sourceHeight = await track.getDisplayHeight();
    const sourceFps = stats.averagePacketRate || 24;
    const sourceFrames = stats.packetCount;
    const first = await track.getFirstTimestamp();
    const duration = Math.max(0, (await track.computeDuration()) - first);
    const videoCodec = await track.getCodec();

    const scale = Math.min(1, maxWidth / Math.max(1, sourceWidth));
    const width = Math.max(16, Math.round(sourceWidth * scale));
    const height = Math.max(16, Math.round(sourceHeight * scale));
    // Cap decoded samples to keep long video inspection snappy (< ~240 frames).
    const maxSamples = 240;
    const effectiveSampleFps = duration > 0 ? Math.min(sampleFps, Math.max(1, (maxSamples - 1) / duration)) : sampleFps;
    const n = duration > 0 ? Math.min(maxSamples, Math.max(2, Math.floor(duration * effectiveSampleFps) + 1)) : 1;
    const timestamps = Array.from({ length: n }, (_, k) => first + Math.min(Math.max(0, duration - 0.005), k / effectiveSampleFps));

    const scratch = typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(width, height)
      : Object.assign(document.createElement('canvas'), { width, height });
    const ctx = scratch.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null;
    if (!ctx) throw new Error('2D canvas unavailable');

    const sink = new CanvasSink(track, { width, height, fit: 'fill' });
    const frames: Uint8Array[] = [];
    for await (const wrapped of sink.canvasesAtTimestamps(timestamps)) {
      if (!wrapped) continue;
      ctx.drawImage(wrapped.canvas as CanvasImageSource, 0, 0, width, height);
      const data = ctx.getImageData(0, 0, width, height).data;
      frames.push(rgbaToLuma(data, width, height));
    }
    return { frames, width, height, sourceWidth, sourceHeight, sourceFps: round(sourceFps, 3), sourceFrames, duration: round(duration), videoCodec, effectiveSampleFps };
  } finally {
    input.dispose();
  }
}

/** Full programmatic inspection of a video: metadata, cuts, action peaks, freezes, warps, and audio stats. */
export async function inspectVideo(
  bytes: Uint8Array,
  path: string,
  opts: { sampleFps?: number } = {},
): Promise<VideoInspectReport> {
  const sampleFps = Math.max(2, Math.min(12, opts.sampleFps ?? 8));
  const [dec, aud] = await Promise.all([
    decodeLumaSamples(bytes, sampleFps, 160),
    decodeMonoAudio(bytes, path).catch(() => null),
  ]);
  const visual = analyzeLumaSequence(dec.frames, dec.width, dec.height, dec.effectiveSampleFps, dec.sourceFps, dec.duration);
  const audioAnalysis = aud ? analyzeAudioSamples(aud.mono, aud.sampleRate, 0.05) : null;
  const issues: string[] = [];
  if (visual.frozenRatio >= 0.75 && dec.duration >= 1.5) {
    issues.push(`mostly frozen (${Math.round(visual.frozenRatio * 100)}% static frames)`);
  } else if (visual.frozenSpans.length) {
    const longest = visual.frozenSpans.reduce((a, b) => (b.duration > a.duration ? b : a));
    if (longest.duration >= 1.8) {
      issues.push(`long static hold ${longest.start}–${longest.end} s (${longest.duration} s)`);
    }
  }
  if (visual.warpSpikes.length) {
    issues.push(`abrupt motion spike(s) at ${visual.warpSpikes.map((w) => `${w.time}s`).join(', ')} (check for morphing/warp)`);
  }
  if (audioAnalysis?.truncatedEnd) {
    issues.push(`audio still loud at end (tail RMS ${audioAnalysis.tailRms}) — dialogue may be cut off mid-sentence`);
  }
  return {
    path,
    duration: dec.duration,
    width: dec.sourceWidth,
    height: dec.sourceHeight,
    fps: dec.sourceFps,
    frames: dec.sourceFrames,
    videoCodec: dec.videoCodec,
    audio: aud && audioAnalysis
      ? { codec: aud.codec, sampleRate: aud.sampleRate, channels: aud.channels, analysis: audioAnalysis }
      : null,
    visual,
    issues,
  };
}

/** Measure head-motion-compensated mouth alignment against embedded or external dialogue audio. */
export async function checkLipSync(
  videoBytes: Uint8Array,
  videoPath: string,
  opts: { audioBytes?: Uint8Array; audioPath?: string; roi?: NormalizedRect; sampleFps?: number } = {},
): Promise<LipSyncReport> {
  const sampleFps = Math.max(6, Math.min(16, opts.sampleFps ?? 10));
  const [dec, aud] = await Promise.all([
    decodeLumaSamples(videoBytes, sampleFps, 180),
    opts.audioBytes
      ? decodeMonoAudio(opts.audioBytes, opts.audioPath ?? 'audio.wav')
      : decodeMonoAudio(videoBytes, videoPath),
  ]);
  const roi = clampRect(opts.roi ?? DEFAULT_MOUTH_ROI);
  if (!aud) {
    return {
      verdict: 'no_speech',
      score: 0,
      pass: false,
      speechSpan: null,
      totalSpeechSecs: 0,
      activeMouthRatio: 0,
      mouthDuringSpeech: 0,
      mouthDuringSilence: 0,
      globalDuringSpeech: 0,
      speechSilenceRatio: 0,
      lagSeconds: 0,
      corrAtZero: 0,
      corrAtBestLag: 0,
      truncatedEnd: false,
      videoDuration: dec.duration,
      roi,
      summary: 'Video has no audio track and no external audio file was supplied.',
      recommendation: 'Supply a dialogue audio file (`audio`) or regenerate with `say`/`soundtrack`.',
    };
  }
  const hopSecs = 1 / Math.max(1, dec.effectiveSampleFps);
  const env = analyzeAudioSamples(aud.mono, aud.sampleRate, hopSecs);
  // Auto-locate the speaking mouth region when caller did not pin an explicit ROI (handles off-center & cartoon characters).
  const activeRoi = opts.roi ? roi : detectBestMouthRoi(dec.frames, dec.width, dec.height, env.speechEnvelope);
  const mouthMotion: number[] = [];
  const globalMotion: number[] = [];
  for (let i = 0; i + 1 < dec.frames.length; i++) {
    const r = compensatedRoiMotion(dec.frames[i]!, dec.frames[i + 1]!, dec.width, dec.height, activeRoi, 4);
    mouthMotion.push(r.effectiveMad);
    globalMotion.push(r.globalMad);
  }
  return scoreLipSync(mouthMotion, globalMotion, env.speechEnvelope, hopSecs, {
    roi: activeRoi,
    expectedAudioDuration: env.duration,
    videoDuration: dec.duration,
    truncatedEnd: env.truncatedEnd,
  });
}

/** Find the strongest visual action/impact timestamp inside a video clip (optionally within `[from, to]`). */
export async function findClipMotionPeak(
  videoBytes: Uint8Array,
  opts: { window?: [number, number]; sampleFps?: number } = {},
): Promise<{ time: number; intensity: number; region: MotionPeak['region'] } | null> {
  const dec = await decodeLumaSamples(videoBytes, opts.sampleFps ?? 10, 128);
  const vis = analyzeLumaSequence(dec.frames, dec.width, dec.height, dec.effectiveSampleFps, dec.sourceFps, dec.duration);
  const [w0, w1] = opts.window ?? [0, dec.duration];
  const inWin = vis.motionPeaks.filter((p) => p.time >= w0 && p.time <= w1);
  if (inWin.length) return { time: inWin[0]!.time, intensity: inWin[0]!.intensity, region: inWin[0]!.region };
  // Fall back to max raw step MAD inside the window.
  let bestI = -1;
  let bestV = -1;
  for (let i = 0; i < vis.perStepMad.length; i++) {
    const t = (i + 0.5) / vis.sampleFps;
    if (t < w0 || t > w1) continue;
    if (vis.perStepMad[i]! > bestV) {
      bestV = vis.perStepMad[i]!;
      bestI = i;
    }
  }
  return bestI >= 0 ? { time: round((bestI + 0.5) / vis.sampleFps, 2), intensity: round(bestV, 2), region: 'full' } : null;
}

/** Format a compact, LLM-friendly summary of a `VideoInspectReport`. */
export function formatInspectReport(r: VideoInspectReport): string {
  const lines: string[] = [
    `/${r.path}: ${r.duration} s, ${r.width}×${r.height} at ${r.fps} fps (${r.frames} frames, ${r.videoCodec ?? 'unknown'})`,
    `Motion: mean MAD ${r.visual.meanMad}, median ${r.visual.medianMad}, peak ${r.visual.maxMad}, frozen ${Math.round(r.visual.frozenRatio * 100)}%`,
  ];
  if (r.visual.sceneBoundaries.length) {
    lines.push(`Scene cuts (${r.visual.sceneBoundaries.length}): ${r.visual.sceneBoundaries.map((c) => `${c.time}s (f${c.frame})`).join(', ')}`);
  }
  if (r.visual.motionPeaks.length) {
    lines.push(`Action peaks (for SFX sync): ${r.visual.motionPeaks.slice(0, 6).map((p) => `${p.time}s [${p.intensity}, ${p.region}]`).join(', ')}`);
  }
  if (r.visual.frozenSpans.length) {
    lines.push(`Static holds: ${r.visual.frozenSpans.map((f) => `${f.start}–${f.end}s (${f.duration}s)`).join(', ')}`);
  }
  if (r.visual.warpSpikes.length) {
    lines.push(`Warp/jump spikes: ${r.visual.warpSpikes.map((w) => `${w.time}s (f${w.frame}, ×${w.ratio})`).join(', ')}`);
  }
  if (r.audio) {
    const a = r.audio.analysis;
    const segs = a.speechSegments.length ? a.speechSegments.map((s) => `${s.start}–${s.end}s`).join(', ') : 'none';
    lines.push(`Audio: ${r.audio.codec ?? 'unknown'} ${r.audio.sampleRate} Hz ${r.audio.channels} ch, RMS ${a.rms}, peak ${a.peak}, active ${a.totalSpeechSecs}s [${segs}]${a.truncatedEnd ? ' [CUT OFF AT END]' : ''}`);
    if (a.transientPeak) lines.push(`Loudest audio hit: onset ${a.transientPeak.onsetTime}s, peak ${a.transientPeak.peakTime}s (level ${a.transientPeak.peakLevel})`);
  } else {
    lines.push('Audio: none (silent)');
  }
  if (r.issues.length) lines.push(`Warnings: ${r.issues.join('; ')}`);
  if (r.sheetPath) lines.push(`Contact sheet: /${r.sheetPath}`);
  return lines.join('\n');
}

export interface CharacterSheetReport {
  pass: boolean;
  /** Fraction (0..1) of outer border pixels that are clean bright white or transparent. */
  borderCleanRatio: number;
  /** Standard deviation of outer border brightness (low = uniform plain backdrop; high = cluttered scene). */
  borderStd: number;
  /** Fraction (0..1) of frame pixels occupied by the non-background subject. */
  subjectCoverage: number;
  /** Normalized subject bounding box `[x0, y0, x1, y1]` in 0..1 (null if blank). */
  bbox: [number, number, number, number] | null;
  issues: string[];
  summary: string;
}

/**
 * Pure pixel-level inspection of a character or prop reference sheet (`RGBA` buffer `w×h`).
 * Verifies clean blank white/transparent backdrop, clear centered subject, and absence of harsh edge clipping
 * so even text-only LLMs get an automatic quality review & remake gate on character references!
 */
export function analyzeCharacterSheetPixels(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
): CharacterSheetReport {
  if (width < 8 || height < 8 || rgba.length < width * height * 4) {
    return {
      pass: false,
      borderCleanRatio: 0,
      borderStd: 0,
      subjectCoverage: 0,
      bbox: null,
      issues: ['image could not be decoded or is too small'],
      summary: 'Character sheet check failed: invalid or empty image.',
    };
  }
  const marginX = Math.max(2, Math.round(width * 0.05));
  const marginY = Math.max(2, Math.round(height * 0.05));

  let borderCnt = 0;
  let borderClean = 0;
  let borderLumaSum = 0;
  let borderLumaSq = 0;
  let borderR = 0;
  let borderG = 0;
  let borderB = 0;
  let borderOpaque = 0;

  for (let y = 0; y < height; y++) {
    const onYBorder = y < marginY || y >= height - marginY;
    for (let x = 0; x < width; x++) {
      if (!onYBorder && x >= marginX && x < width - marginX) continue;
      const off = (y * width + x) * 4;
      const r = rgba[off]!;
      const g = rgba[off + 1]!;
      const b = rgba[off + 2]!;
      const a = rgba[off + 3]!;
      borderCnt++;
      if (a < 24) {
        borderClean++;
        borderLumaSum += 255;
        borderLumaSq += 255 * 255;
        continue;
      }
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC - minC;
      // Clean white / very light neutral studio paper backdrop
      if (luma >= 218 && sat <= 32) borderClean++;
      borderLumaSum += luma;
      borderLumaSq += luma * luma;
      borderR += r;
      borderG += g;
      borderB += b;
      borderOpaque++;
    }
  }

  const borderCleanRatio = borderCnt > 0 ? borderClean / borderCnt : 0;
  const meanBorderLuma = borderCnt > 0 ? borderLumaSum / borderCnt : 0;
  const borderVar = borderCnt > 0 ? Math.max(0, borderLumaSq / borderCnt - meanBorderLuma * meanBorderLuma) : 0;
  const borderStd = Math.sqrt(borderVar);
  const bgR = borderOpaque > 0 ? borderR / borderOpaque : 255;
  const bgG = borderOpaque > 0 ? borderG / borderOpaque : 255;
  const bgB = borderOpaque > 0 ? borderB / borderOpaque : 255;

  // Locate subject pixels that clearly stand out from the white/border backdrop.
  let fgCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let topTouch = 0;
  let leftTouch = 0;
  let rightTouch = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const off = (y * width + x) * 4;
      const r = rgba[off]!;
      const g = rgba[off + 1]!;
      const b = rgba[off + 2]!;
      const a = rgba[off + 3]!;
      if (a < 24) continue;
      // Compare against pure white AND the measured border backdrop so tinted studio backgrounds don't hide the subject.
      const diffWhite = Math.abs(255 - r) + Math.abs(255 - g) + Math.abs(255 - b);
      const diffBg = Math.abs(bgR - r) + Math.abs(bgG - g) + Math.abs(bgB - b);
      const isSubject = borderCleanRatio >= 0.65 ? diffWhite > 68 : diffBg > 72;
      if (!isSubject) continue;
      fgCount++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (y === 0) topTouch++;
      if (x === 0) leftTouch++;
      if (x === width - 1) rightTouch++;
    }
  }

  const totalPx = width * height;
  const subjectCoverage = fgCount / totalPx;
  const bbox: [number, number, number, number] | null =
    maxX >= minX && maxY >= minY
      ? [round(minX / width, 3), round(minY / height, 3), round((maxX + 1) / width, 3), round((maxY + 1) / height, 3)]
      : null;

  const issues: string[] = [];
  if (borderCleanRatio < 0.62 || (borderCleanRatio < 0.78 && borderStd > 38)) {
    issues.push(
      `background is not plain white (${Math.round(borderCleanRatio * 100)}% clean white border, variation ${round(borderStd, 1)}) — character/prop references must be alone on a solid blank white background with no room scenery`,
    );
  }
  if (subjectCoverage < 0.025) {
    issues.push('character/subject appears blank or barely visible in frame');
  } else if (subjectCoverage > 0.88 && borderCleanRatio < 0.75) {
    issues.push('image fills the entire frame like a full scene instead of an isolated reference on blank white');
  }
  if (bbox && borderCleanRatio >= 0.62) {
    const topClip = topTouch / width > 0.22;
    const bothSidesClip = leftTouch / height > 0.25 && rightTouch / height > 0.25;
    if (topClip) issues.push('top of the character/head is clipped against the top frame edge (ask for full body/whole object with generous white margin)');
    if (bothSidesClip) issues.push('character is clipped on both left and right edges (zoom out so the entire figure fits with white margins)');
  }

  const pass = issues.length === 0;
  const summary = pass
    ? `Character sheet check PASSED (clean white background ${Math.round(borderCleanRatio * 100)}%, subject ${Math.round(subjectCoverage * 100)}% of frame, clean margins).`
    : `Character sheet check NEEDS REMAKE: ${issues.join('; ')}.`;

  return {
    pass,
    borderCleanRatio: round(borderCleanRatio, 3),
    borderStd: round(borderStd, 1),
    subjectCoverage: round(subjectCoverage, 3),
    bbox,
    issues,
    summary,
  };
}

/** Decode a PNG/JPEG/WebP character or prop reference in-browser and run `analyzeCharacterSheetPixels`. */
export async function inspectCharacterSheet(
  imageBytes: Uint8Array,
  mime = 'image/png',
): Promise<CharacterSheetReport | null> {
  if (typeof OffscreenCanvas === 'undefined' || typeof createImageBitmap === 'undefined') return null;
  try {
    const blob = new Blob([imageBytes as BlobPart], { type: mime });
    const bmp = await createImageBitmap(blob);
    try {
      const maxSide = 160;
      const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
      const w = Math.max(16, Math.round(bmp.width * scale));
      const h = Math.max(16, Math.round(bmp.height * scale));
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      ctx.drawImage(bmp, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h).data;
      return analyzeCharacterSheetPixels(data, w, h);
    } finally {
      bmp.close();
    }
  } catch {
    return null;
  }
}
