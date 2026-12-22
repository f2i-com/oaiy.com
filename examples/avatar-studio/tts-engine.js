/**
 * TTS.computer v1.6.0 for Avatar Studio and static website exports.
 * Neural speech and vocal effects run on the CPU in WebAssembly. The same
 * synthesis result drives the audio clock, full-frame packs and micro-models.
 */

import initTts, { TTS, encodeWav } from "./tts/tts.js";

const PHONE_TO_VISEME = {
  SIL: 0,
  P: 1, B: 1, M: 1,
  F: 2, V: 2,
  TH: 3, DH: 3, L: 3,
  T: 4, D: 4, N: 4, K: 4, G: 4, NG: 4,
  S: 5, Z: 5,
  SH: 6, CH: 6, JH: 6, ZH: 6,
  IY: 7, IH: 7, Y: 7,
  EH: 8, AE: 8, AH: 8, AX: 8, ER: 8, HH: 8,
  AA: 9,
  AO: 10,
  UW: 11, UH: 11, W: 11, R: 11,
};

// Visual lip salience of each ARPAbet phoneme:
// Vowels & labial/rounded consonants shape the lips strongly (0.80–1.0), whereas internal
// tongue-only consonants (T/D/N/K/G/NG/L) occur behind the lips and naturally coarticulate
// with neighboring vowels instead of flashing a separate mouth pose for 40 ms!
const PHONE_VISUAL_SALIENCE = {
  P: 0.88, B: 0.88, M: 0.84,
  F: 0.86, V: 0.86,
  W: 0.90, SH: 0.82, CH: 0.82, JH: 0.78, ZH: 0.76,
  S: 0.64, Z: 0.60,
  TH: 0.56, DH: 0.44,
  R: 0.52, Y: 0.48, HH: 0.34,
  T: 0.24, D: 0.24, N: 0.22, K: 0.20, G: 0.20, NG: 0.20, L: 0.28,
  IY: 1.0, IH: 0.86, EH: 0.94, AE: 0.98, AH: 0.82, AX: 0.72, ER: 0.84,
  AA: 1.0, AO: 1.0, UW: 1.0, UH: 0.88,
  EY: 0.98, AY: 1.0, AW: 1.0, OW: 1.0, OY: 0.98,
};

function phoneSalience(ph, spanSec) {
  const base = PHONE_VISUAL_SALIENCE[ph] ?? 0.75;
  // Sustained consonants (> 95 ms, e.g. long "ssss" or stressed "th") gain a bit more visual weight.
  if (base < 0.7 && spanSec > 0.095) {
    return Math.min(0.82, base + (spanSec - 0.095) * 2.2);
  }
  return base;
}

const DIPHTHONGS = {
  EY: [8, 7, 0.55], AY: [9, 7, 0.58], AW: [9, 11, 0.58],
  OW: [10, 11, 0.60], OY: [10, 7, 0.55],
};

function samplesToBase64Pcm16(samples) {
  const bytes = new Uint8Array(samples.length * 2);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    dv.setInt16(i * 2, Math.round(s * 32767), true);
  }
  let bin = "";
  const STEP = 0x8000;
  for (let i = 0; i < bytes.length; i += STEP) {
    bin += String.fromCharCode(...bytes.subarray(i, Math.min(i + STEP, bytes.length)));
  }
  return btoa(bin);
}

/**
 * Sample continuous 60 Hz articulatory weights (`Float32Array(11)`) + raw 200 Hz vocal-tract
 * parameters at exact timestamp `tSec` with natural anticipatory/carryover coarticulation
 * (`+/- 82 ms`) and tongue-consonant absorption so lips glide organically instead of flashing!
 */
export function sampleSpeechArticulators(speech, tSec, outWeights = new Float32Array(11)) {
  outWeights.fill(0);
  const duration = Math.max(
    0,
    Number(speech?.duration) || (speech?.samples?.length || 0) / (speech?.sampleRate || 24000)
  );
  // 35 ms visual anticipation matches human motor-to-acoustic latency.
  const LEAD_SEC = 0.035;
  const t = Math.min(duration, Math.max(0, tSec + LEAD_SEC));
  const vis = speech?.visemes || null;
  const vRate = Math.max(1, Number(speech?.visemeRate) || 200);
  const stride = Array.isArray(speech?.visemeFields) && speech.visemeFields.length > 0
    ? speech.visemeFields.length
    : 9;
  const vCount = vis ? Math.floor(vis.length / stride) : 0;

  let jaw = 0.03;
  let lipRound = 0.03;
  let lipSpread = 0.0;
  let lipClose = 0.7;
  let energy = 0.0;
  if (vCount > 0) {
    // Average across a tiny 30 ms symmetric window to remove single-frame articulatory jitter.
    let sJaw = 0, sRnd = 0, sSpr = 0, sCls = 0, sEn = 0, wSum = 0;
    for (let k = -2; k <= 2; k++) {
      const wt = k === 0 ? 0.34 : Math.abs(k) === 1 ? 0.24 : 0.09;
      const ti = Math.min(duration, Math.max(0, t + k * 0.008));
      const vi = Math.min(vCount - 1, Math.max(0, Math.round(ti * vRate)));
      const b = vi * stride;
      sJaw += (vis[b] || 0) * wt;
      sRnd += (vis[b + 4] || 0) * wt;
      sSpr += (vis[b + 5] || 0) * wt;
      sCls += (vis[b + 6] || 0) * wt;
      sEn += (vis[b + 8] || 0) * wt;
      wSum += wt;
    }
    jaw = sJaw / wSum;
    lipRound = sRnd / wSum;
    lipSpread = sSpr / wSum;
    lipClose = sCls / wSum;
    energy = sEn / wSum;
  }

  const phones = Array.isArray(speech?.phones) ? speech.phones : [];
  // Natural human coarticulation window: lips anticipate upcoming vowels ~82 ms early and relax ~78 ms after!
  const COART_PRE = 0.082;
  const COART_POST = 0.078;
  let matched = false;
  let bilabialClosure = 0;

  for (let i = 0; i < phones.length; i++) {
    const p = phones[i];
    if (!p || !p.phone || p.phone === "SIL") continue;
    if (p.end + COART_POST < t) continue;
    if (p.start - COART_PRE > t) break;

    const ph = p.phone.replace(/[0-2]$/, "");
    const span = Math.max(0.035, p.end - p.start);
    const sal = phoneSalience(ph, span);
    const u = Math.min(1, Math.max(0, (t - p.start) / span));

    // Bilabial closures (P/B/M) have tighter, crisper lip-contact timing (~40 ms skirts)
    // so they gently press lips closed on "p/b/m" without suppressing surrounding vowels too wide.
    const isBilabial = ph === "P" || ph === "B" || ph === "M";
    const pre = isBilabial ? 0.028 : COART_PRE;
    const post = isBilabial ? 0.026 : COART_POST;
    if (t < p.start - pre || t > p.end + post) continue;

    let env = 1.0;
    const attackEnd = p.start + Math.min(0.025, span * 0.25);
    const releaseStart = p.end - Math.min(0.025, span * 0.25);
    const attackStart = p.start - pre;
    const releaseEnd = p.end + post;
    if (t <= attackStart || t >= releaseEnd) {
      env = 0;
    } else if (t < attackEnd) {
      const a = (t - attackStart) / Math.max(0.005, attackEnd - attackStart);
      env = 0.5 - 0.5 * Math.cos(Math.PI * a);
    } else if (t > releaseStart) {
      const a = (releaseEnd - t) / Math.max(0.005, releaseEnd - releaseStart);
      env = 0.5 - 0.5 * Math.cos(Math.PI * a);
    }
    if (env <= 0.001) continue;

    const w = env * sal;
    if (isBilabial) {
      bilabialClosure = Math.max(bilabialClosure, env);
    }

    // Smooth cosine diphthong glides (no abrupt mid-vowel flip)
    const glide = 0.5 - 0.5 * Math.cos(Math.PI * u);
    if (ph === "EY") {
      outWeights[7] += w * (1 - glide); // EH -> IY
      outWeights[6] += w * glide;
    } else if (ph === "AY") {
      outWeights[8] += w * (1 - glide); // AA -> IY
      outWeights[6] += w * glide;
    } else if (ph === "AW") {
      outWeights[8] += w * (1 - glide); // AA -> OO
      outWeights[10] += w * glide;
    } else if (ph === "OW") {
      outWeights[9] += w * (1 - glide); // OH -> OO
      outWeights[10] += w * glide;
    } else if (ph === "OY") {
      outWeights[9] += w * (1 - glide); // OH -> IY
      outWeights[6] += w * glide;
    } else {
      const v = PHONE_TO_VISEME[ph] ?? 8;
      if (v >= 1 && v <= 11) {
        outWeights[v - 1] += w;
      }
    }
    matched = true;
  }

  // When a bilabial closure (P/B/M) is strictly at its peak (> 0.45), gently dampen competing
  // open vowels so lips visibly meet on P/B/M without swallowing short adjacent vowels like "my".
  if (bilabialClosure > 0.45) {
    const excess = (bilabialClosure - 0.45) / 0.55;
    const damp = Math.max(0.45, 1 - excess * 0.55);
    for (let i = 1; i < 11; i++) outWeights[i] *= damp;
  }

  if (!matched && (energy > 0.025 || jaw > 0.16)) {
    const amp = Math.min(1.0, Math.max(0.25, energy * 2.1 + jaw * 0.85));
    if (lipClose > 0.70 && jaw < 0.16) {
      outWeights[0] = amp;
    } else {
      const wAA = Math.max(0, (jaw - 0.28) * 1.4) * (1 - lipRound * 0.55);
      const wOH = Math.max(0, jaw * lipRound * 1.6);
      const wOO = Math.max(0, (1 - jaw * 0.8) * lipRound * 1.5);
      const wIY = Math.max(0, lipSpread * 1.35);
      const wEH = Math.max(0, jaw * 0.9 * (1 - lipRound) * (1 - Math.max(0, jaw - 0.5)));
      outWeights[8] = Math.min(1, wAA * amp);
      outWeights[9] = Math.min(1, wOH * amp);
      outWeights[10] = Math.min(1, wOO * amp);
      outWeights[6] = Math.min(1, wIY * amp);
      outWeights[7] = Math.min(1, wEH * amp);
    }
  }

  // Modulate subtle unstressed syllables smoothly by vocal-tract activity so quiet syllables
  // open modestly rather than flashing full wide shapes.
  const activity = Math.min(1.0, Math.max(0.32, jaw * 1.1 + energy * 1.7 + lipRound * 0.65 + lipSpread * 0.55 + bilabialClosure * 0.7));
  let sum = 0;
  let peakIdx = -1;
  let peakVal = 0;
  for (let i = 0; i < 11; i++) {
    outWeights[i] *= 0.45 + 0.55 * activity;
    sum += outWeights[i];
    if (outWeights[i] > peakVal) {
      peakVal = outWeights[i];
      peakIdx = i;
    }
  }
  if (sum > 1.0) {
    const s = 1.0 / sum;
    for (let i = 0; i < 11; i++) outWeights[i] *= s;
    peakVal *= s;
  }

  return {
    viseme: peakVal > 0.10 ? peakIdx + 1 : 0,
    variant: peakVal > 0.62 ? 2 : peakVal > 0.30 ? 1 : 0,
    weights: outWeights,
    jaw,
    lipRound,
    lipSpread,
    lipClose,
    energy,
  };
}

// Use fractional frame coordinates throughout. Rounding each duration would
// accumulate drift, especially over a sentence with many brief consonants.
function mouthGestures(phones, fps) {
  const runs = [];
  const add = (shape, start, end, glide = false) => {
    if (!(end > start)) return;
    const prev = runs[runs.length - 1];
    if (prev?.shape === shape && Math.abs(prev.end - start) < 1e-7) {
      prev.end = end;
      prev.glide = prev.glide && glide;
    } else {
      runs.push({ shape, start, end, glide });
    }
  };
  for (const p of phones) {
    const phone = String(p.phone || "SIL").replace(/[0-2]$/, "");
    const start = p.start * fps, end = p.end * fps;
    const glide = DIPHTHONGS[phone];
    if (glide) {
      const split = start + (end - start) * glide[2];
      add(glide[0], start, split);
      add(glide[1], split, end, true);
    } else {
      add(PHONE_TO_VISEME[phone] ?? 8, start, end);
    }
  }
  return runs;
}

// A 20 ms consonant can straddle two frames and lose both overlap votes.
// Find the best path through the intersecting gestures, scoring overlap plus
// a one-time reward per gesture. A longer vowel can then give up one frame
// for the consonant without shifting any later gesture outside its window.
function scheduleMouthShapes(speech, fps, totalFrames) {
  const count = Math.ceil(totalFrames);
  const phones = speech.phones || [];
  const runs = mouthGestures(phones, fps);
  const scratch = new Float32Array(11);
  let first = 0, paths = [{ score: 0 }];
  for (let k = 0; k < count; k++) {
    const end = Math.min(k + 1, totalFrames);
    const next = [];
    while (first < runs.length && runs[first].end <= k) first++;
    let covered = 0;
    for (let i = first; i < runs.length && runs[i].start < end; i++) {
      const run = runs[i];
      const overlap = Math.min(end, run.end) - Math.max(k, run.start);
      if (overlap < 1e-7) continue;
      covered += overlap;
      // Prefer lip closures and lip-to-teeth contact in very fast speech.
      // A diphthong tail may yield to a consonant when the frame is shared.
      const reward = !run.shape ? 0 : run.glide ? 0.75
        : run.shape === 1 ? 2.5 : run.shape === 2 ? 2 : 1.5;
      let best = null;
      for (const prev of paths) {
        const score = prev.score + overlap + (prev.run === run ? 0 : reward);
        if (!best || score > best.score) best = { score, run, shape: run.shape, prev };
      }
      next.push(best);
    }
    const uncovered = end - k - covered;
    if (uncovered > covered) {
      const t = (k + end) / (2 * fps);
      const sound = !phones.length || speech.segments?.some(s => s.sound && s.start <= t && t < s.end);
      const shape = sound ? sampleSpeechArticulators(speech, t, scratch).viseme : 0;
      const prev = paths.reduce((a, b) => a.score >= b.score ? a : b);
      next.push({ score: prev.score + uncovered, shape, prev });
    }
    paths = next;
  }
  const shapes = new Uint8Array(count);
  let path = paths.reduce((a, b) => a.score >= b.score ? a : b);
  for (let k = count - 1; k >= 0; k--) {
    shapes[k] = path.shape;
    path = path.prev;
  }
  return shapes;
}

export function speechToVisemeTimeline(speech, fps = 25, variants = 5) {
  // Multiply before dividing to avoid a spurious trailing frame at exact boundaries.
  const totalFrames = speech.samples?.length
    ? speech.samples.length * fps / (speech.sampleRate || 24000)
    : Math.max(0, (Number(speech.duration) || 0) * fps - 1e-9);
  const shapes = scheduleMouthShapes(speech, fps, totalFrames);
  const count = shapes.length;

  // A phoneme marks a target, not a complete open-close cycle. Maintain the
  // contact through a consonant and let short vowels share the movement of
  // their neighbours. Only give long vowels their own approach and release.
  const timeline = new Array(count);
  const peak = Math.floor(variants / 2);
  const phones = speech.phones || [];
  let phone = 0;
  for (let i = 0; i < count;) {
    let end = i + 1;
    while (end < count && shapes[end] === shapes[i]) end++;
    const len = end - i;
    const v = shapes[i];
    const mid = (i + end) / (2 * fps);
    while (phone < phones.length && phones[phone].end <= mid) phone++;
    const sound = String(phones[phone]?.phone || "").replace(/[0-2]$/, "");
    const weak = sound === "AX" || sound === "HH" || sound === "ER";
    const short = len / fps < 0.105;
    const vowel = v >= 7 && v <= 11;
    const glide = DIPHTHONGS[sound];
    // The first/last slots for a vowel are the less articulated real
    // frames in the bank. A weak syllable should never flash a wide jaw.
    let target = v ? peak : 0;
    if (variants >= 5) {
      if (v === 8 && (short || weak)) target = 0;
      if (v === 9 && short && (glide || len > 1)) target = 0;
      if (v === 7 && (glide || (short && len > 1) || sound === "IH")) target = 1;
    }
    const ease = vowel && target === peak && len / fps >= 0.15 && len >= 4;
    const outer = v === 9 || v === 10 || v === 11 ? 0 : Math.max(0, peak - 1);
    for (let k = i; k < end; k++) {
      let variant = target;
      if (ease && k === i && !(shapes[i - 1] >= 7 && shapes[i - 1] <= 10)) variant = outer;
      if (ease && k === end - 1 && !(shapes[end] >= 7 && shapes[end] <= 10)) variant = variants - 1 - outer;
      timeline[k] = [v, variant];
    }
    i = end;
  }
  return timeline;
}

export class ClientNeuralTtsEngine {
  constructor() {
    this.interruptId = 0;
    this.initialized = false;
    this.initPromise = null;
    this.voice = null;
    this.overlayMode = "none";
    this.neuralBytes = null;
    this.polishBytes = { male: null, female: null };
    this.basePath = "./tts";

    // Playback scheduler (Web Audio OR SoftN v2 host audio stream bridge)
    this.audioCtx = null;
    this.gainNode = null;
    this.muted = false;
    this.nextAudioTime = 0;
    this.activeSources = new Set();
    this.softnStreamId = null;
    this.softnNextEndSec = 0;

    this.playbackItems = [];
    this.rafHandle = null;
    this.onStateChange = null;
    this.isSpeaking = false;
    this._scratchWeights = new Float32Array(11);
  }

  hasSoftnBridge() {
    return (
      typeof globalThis.__softnAudioStreamOpen === "function" &&
      typeof globalThis.__softnAudioStreamCmd === "function"
    );
  }

  canPlayLocally() {
    return Boolean(
      this.hasSoftnBridge() || globalThis.AudioContext || globalThis.webkitAudioContext
    );
  }

  setBasePath(basePath) {
    if (basePath) this.basePath = basePath.replace(/\/+$/, "");
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    if (this.gainNode) {
      this.gainNode.gain.value = this.muted ? 0 : 1;
    }
    if (this.softnStreamId && this.hasSoftnBridge()) {
      globalThis.__softnAudioStreamCmd(this.softnStreamId, "update", {
        muted: this.muted,
      });
    }
  }

  ensureAudioContext() {
    if (this.hasSoftnBridge()) {
      if (!this.softnStreamId) {
        this.softnStreamId = `tts-local-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        globalThis
          .__softnAudioStreamOpen(this.softnStreamId, {
            sampleRate: 24000,
            channels: 1,
            format: "i16",
            bufferMs: 36,
            muted: this.muted,
            volume: 1,
          })
          .catch(() => {});
      } else {
        globalThis.__softnAudioStreamCmd(this.softnStreamId, "update", {
          muted: this.muted,
          resume: true,
        });
      }
      return null;
    }

    if (!this.audioCtx) {
      const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AudioCtx) return null;
      this.audioCtx = new AudioCtx({ sampleRate: 24000 });
      this.gainNode = this.audioCtx.createGain();
      this.gainNode.gain.value = this.muted ? 0 : 1;
      this.gainNode.connect(this.audioCtx.destination);
      this.nextAudioTime = this.audioCtx.currentTime + 0.03;
    }
    if (this.audioCtx.state === "suspended") {
      this.audioCtx.resume().catch(() => {});
    }
    return this.audioCtx;
  }

  _clockSec() {
    if (this.audioCtx) return this.audioCtx.currentTime;
    return performance.now() * 0.001;
  }

  async ensureLoaded({ mode = "neural", gender = "female", onStatus = null } = {}) {
    if (!this.initialized) {
      if (!this.initPromise) {
        this.initPromise = (async () => {
          if (onStatus) onStatus("Loading TTS.computer v1.6.0 (2.18 MiB)…");
          await initTts(`${this.basePath}/tts.wasm`);
          this.voice = new TTS(gender === "male" ? "male" : "female");
          this.initialized = true;
        })().catch((err) => {
          this.initPromise = null;
          throw err;
        });
      }
      await this.initPromise;
    }

    const wantGender = gender === "male" ? "male" : "female";
    if (this.voice && this.voice.gender !== wantGender) {
      this.voice.setGender(wantGender);
    }

    if (mode === "neural") {
      if (this.overlayMode !== "neural") {
        if (!this.neuralBytes) {
          if (onStatus) onStatus("Loading neural voice (4.74 MiB)…");
          const res = await fetch(`${this.basePath}/overlays/neural.ttsn`);
          if (!res.ok) throw new Error(`Could not load neural.ttsn (HTTP ${res.status})`);
          this.neuralBytes = new Uint8Array(await res.arrayBuffer());
        }
        this.voice.clearOverlay();
        this.voice.loadOverlay(this.neuralBytes);
        this.overlayMode = "neural";
      }
    } else if (mode === "polish") {
      if (this.overlayMode !== `polish:${wantGender}`) {
        if (!this.polishBytes[wantGender]) {
          if (onStatus) onStatus(`Loading ${wantGender}.ttso (185 KB)…`);
          const res = await fetch(`${this.basePath}/overlays/${wantGender}.ttso`);
          if (!res.ok) throw new Error(`Could not load ${wantGender}.ttso (HTTP ${res.status})`);
          this.polishBytes[wantGender] = new Uint8Array(await res.arrayBuffer());
        }
        this.voice.clearOverlay();
        this.voice.loadOverlay(this.polishBytes[wantGender]);
        this.overlayMode = `polish:${wantGender}`;
      }
    } else {
      if (this.overlayMode !== "dsp") {
        this.voice.clearOverlay();
        this.overlayMode = "dsp";
      }
    }
    return this.voice;
  }

  async synthesize(text, {
    mode = "neural",
    gender = "female",
    speed = 1.0,
    pitchHz = null,
    expressiveness = 1.0,
    laughter = 0.0,
    fps = 25,
    variants = 5,
    onStatus = null,
  } = {}) {
    const ticket = this.interruptId;
    const voice = await this.ensureLoaded({ mode, gender, onStatus });
    if (ticket !== this.interruptId) throw new DOMException("Speech interrupted", "AbortError");
    const cfg = {
      speed: Math.max(0.65, Math.min(1.6, Number(speed) || 1.0)),
      expressiveness: Math.max(0, Math.min(2.0, Number(expressiveness) ?? 1.0)),
      laughter: Math.max(0, Math.min(1.0, Number(laughter) || 0.0)),
    };
    if (typeof pitchHz === "number" && Number.isFinite(pitchHz) && pitchHz >= 70 && pitchHz <= 320) {
      cfg.pitchHz = pitchHz;
    }
    voice.configure(cfg);

    const t0 = performance.now();
    const hasTag = /\[[a-zA-Z]/.test(text);
    const speech = hasTag ? voice.speakScript(text) : voice.speak(text);
    const synthMs = Math.round(performance.now() - t0);
    const timeline = speechToVisemeTimeline(speech, fps, variants);
    return { speech, timeline, synthMs };
  }

  encodeWav(speech) {
    return encodeWav(speech.samples, speech.sampleRate || 24000);
  }

  /**
   * Queue synthesized speech for sample-exact audio playback AND synchronized visual lip-sync
   * (supports both Web Audio API and SoftN v2 host bridge, driving both `onFrame` & `onArticulator`).
   */
  enqueueSpeechPlayback(speech, timeline, { fps = 25, frameLeadSec, onFrame, onMotion, onArticulator, onStateChange } = {}) {
    if (!speech?.samples?.length) return { queued: false, duration: 0 };
    this.onStateChange = onStateChange || this.onStateChange;

    const sr = speech.sampleRate || 24000;
    const dur = speech.samples.length / sr;

    let startTime = 0;
    let hwLat = 0;

    if (this.hasSoftnBridge()) {
      this.ensureAudioContext();
      const now = this._clockSec();
      startTime = Math.max(now + 0.036, this.softnNextEndSec);
      this.softnNextEndSec = startTime + dur;
      if (this.softnStreamId) {
        // Push in 0.5 s slices so SoftN worker bridge stays responsive & low-latency.
        const sliceLen = Math.max(4800, Math.floor(sr * 0.5));
        for (let off = 0; off < speech.samples.length; off += sliceLen) {
          const chunk = speech.samples.subarray(off, Math.min(speech.samples.length, off + sliceLen));
          globalThis.__softnAudioStreamCmd(this.softnStreamId, "push", {
            rate: sr,
            channels: 1,
            format: "i16",
            pcm: samplesToBase64Pcm16(chunk),
          });
        }
      }
      hwLat = 0.015;
    } else {
      const ctx = this.ensureAudioContext();
      if (!ctx) return { queued: false, duration: 0 };
      const buf = ctx.createBuffer(1, speech.samples.length, sr);
      buf.getChannelData(0).set(speech.samples);

      const now = ctx.currentTime;
      if (this.nextAudioTime < now + 0.015) {
        this.nextAudioTime = now + 0.03;
      }
      startTime = this.nextAudioTime;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this.gainNode);
      src.onended = () => this.activeSources.delete(src);
      this.activeSources.add(src);
      src.start(startTime);
      this.nextAudioTime = startTime + buf.duration;

      hwLat = Math.min(
        0.06,
        Math.max(
          0,
          typeof ctx.outputLatency === "number" && ctx.outputLatency > 0
            ? ctx.outputLatency
            : typeof ctx.baseLatency === "number" && ctx.baseLatency > 0
              ? ctx.baseLatency
              : 0
        )
      );
    }

    this.playbackItems.push({
      startTime: startTime + hwLat,
      duration: dur,
      fps,
      // Interpolated playback draws directly in this callback. Compensate
      // for half a display refresh, without advancing the voice or its queue.
      frameLeadSec: onArticulator ? 0 : frameLeadSec ?? (onMotion ? 1 / 120 : Math.min(0.020, 0.5 / fps)),
      speech: onArticulator ? speech : null,
      onMotion, onFrame, onArticulator,
      timeline,
      lastFrame: -1,
    });

    if (!this.isSpeaking) {
      this.isSpeaking = true;
      if (this.onStateChange) this.onStateChange(true);
    }
    this._ensureClockLoop();
    return {
      queued: true,
      duration: dur,
      startDelayMs: Math.max(0, Math.round((startTime - this._clockSec()) * 1000)),
    };
  }

  _ensureClockLoop() {
    if (this.rafHandle !== null) return;
    const tick = () => {
      this.rafHandle = null;
      if (this.playbackItems.length === 0) {
        if (this.isSpeaking) {
          this.isSpeaking = false;
          if (this.onStateChange) this.onStateChange(false);
        }
        return;
      }

      const now = this._clockSec();
      while (
        this.playbackItems.length > 0 &&
        now >= this.playbackItems[0].startTime + this.playbackItems[0].duration
      ) {
        this.playbackItems.shift();
      }
      if (this.playbackItems.length === 0) {
        if (this.isSpeaking) {
          this.isSpeaking = false;
          if (this.onStateChange) this.onStateChange(false);
        }
        return;
      }

      const cur = this.playbackItems[0];
      const elapsed = now - cur.startTime;
      if (elapsed >= 0 && cur.onArticulator && cur.speech) {
        const art = sampleSpeechArticulators(cur.speech, elapsed, this._scratchWeights);
        cur.onArticulator(art);
      }
      const frameTime = elapsed + cur.frameLeadSec;
      if (frameTime >= 0 && cur.onMotion) cur.onMotion(cur.timeline, Math.min(frameTime, cur.duration));
      const fi = Math.min(cur.timeline.length - 1, Math.floor(frameTime * cur.fps));
      if (fi >= 0 && fi !== cur.lastFrame) {
        cur.lastFrame = fi;
        const pair = cur.timeline[fi];
        if (pair && cur.onFrame) cur.onFrame(pair[0], pair[1]);
      }

      if (typeof requestAnimationFrame === "function") {
        this.rafHandle = requestAnimationFrame(tick);
      } else {
        this.rafHandle = setTimeout(tick, 16);
      }
    };
    if (typeof requestAnimationFrame === "function") {
      this.rafHandle = requestAnimationFrame(tick);
    } else {
      this.rafHandle = setTimeout(tick, 16);
    }
  }

  interrupt() {
    this.interruptId++;
    for (const src of this.activeSources) {
      try { src.stop(); } catch {}
    }
    this.activeSources.clear();
    if (this.softnStreamId && this.hasSoftnBridge()) {
      globalThis.__softnAudioStreamCmd(this.softnStreamId, "close", {});
      this.softnStreamId = null;
      this.softnNextEndSec = 0;
    }
    this.playbackItems = [];
    if (this.audioCtx) {
      this.nextAudioTime = this.audioCtx.currentTime + 0.03;
    }
    if (this.rafHandle !== null) {
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(this.rafHandle);
      else clearTimeout(this.rafHandle);
      this.rafHandle = null;
    }
    if (this.isSpeaking) {
      this.isSpeaking = false;
      if (this.onStateChange) this.onStateChange(false);
    }
  }
}
