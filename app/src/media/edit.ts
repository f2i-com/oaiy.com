/**
 * Video and audio editing in the page: what a file holds, frames out of a
 * video, cutting it up, and composing clips and sounds on a timeline into a
 * new video (or an audio file).
 *
 * Decoding and encoding are the browser's (WebCodecs: hardware H.264 and AAC
 * where it has them, Opus where AAC is missing); Mediabunny reads and writes
 * the MP4, WebM and WAV containers. The mix is an OfflineAudioContext, so
 * placement, trims, loops, volume, fades and ducking are Web Audio nodes.
 * Everything is re-encoded: a cut is exact to the frame, at the cost of one
 * encode.
 */
import {
  ALL_FORMATS,
  AudioBufferSink,
  AudioBufferSource,
  BlobSource,
  BufferTarget,
  CanvasSink,
  CanvasSource,
  Input,
  Mp4OutputFormat,
  OggOutputFormat,
  Output,
  QUALITY_HIGH,
  WebMOutputFormat,
  getFirstEncodableAudioCodec,
  getFirstEncodableVideoCodec,
  type AudioCodec,
  type InputAudioTrack,
  type InputVideoTrack,
  type VideoCodec,
} from 'mediabunny';

import { findAudioTransientPeak, findClipMotionPeak } from './analyze';
import {
  buildCssFilter,
  drawVignette,
  renderTextOverlay,
  resolveRect,
  type FlipMode,
  type ImageAdjust,
  type RectInput,
  type TextOverlayStyle,
} from './imageEdit';

export class EditError extends Error {}

const IMAGE_MIME: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', gif: 'image/gif', bmp: 'image/bmp', avif: 'image/avif' };
const AUDIO_ONLY = /\.(mp3|wav|ogg|oga|opus|flac|m4a|aac|weba)$/i;
/** The longest timeline composed in one go. */
const MAX_SECONDS = 30 * 60;
/** Frames written out of a video in one call. */
const MAX_FRAMES_OUT = 300;
const SAMPLE_RATE = 48_000;

export const extOf = (name: string) => {
  const slash = Math.max(name.lastIndexOf('/'), name.lastIndexOf('\\'));
  const dot = name.lastIndexOf('.');
  return dot > slash + 1 ? name.slice(dot + 1).toLowerCase() : '';
};
const isImage = (name: string) => extOf(name) in IMAGE_MIME;
const round = (n: number, places = 3) => Math.round(n * 10 ** places) / 10 ** places;

function openInput(bytes: Uint8Array): Input {
  return new Input({ formats: ALL_FORMATS, source: new BlobSource(new Blob([bytes as BlobPart])) });
}

async function readable(input: Input, name: string): Promise<void> {
  if (!(await input.canRead().catch(() => false))) throw new EditError(`${name} is not a video or audio file this browser can read`);
}

// --- What a file holds -----------------------------------------------------

export interface MediaInfo {
  kind: 'video' | 'audio' | 'image';
  container?: string;
  duration?: number;
  width?: number;
  height?: number;
  video?: { codec: string | null; width: number; height: number; fps: number; frames: number };
  audio?: { codec: string | null; sampleRate: number; channels: number };
}

async function videoFacts(track: InputVideoTrack): Promise<{ width: number; height: number; fps: number; frames: number; codec: string | null }> {
  const stats = await track.computePacketStats();
  return {
    codec: await track.getCodec(),
    width: await track.getDisplayWidth(),
    height: await track.getDisplayHeight(),
    fps: round(stats.averagePacketRate, 3),
    frames: stats.packetCount,
  };
}

export async function mediaInfo(bytes: Uint8Array, name: string): Promise<MediaInfo> {
  if (isImage(name)) {
    const bitmap = await createImageBitmap(new Blob([bytes as BlobPart], { type: IMAGE_MIME[extOf(name)] }));
    const info: MediaInfo = { kind: 'image', width: bitmap.width, height: bitmap.height };
    bitmap.close();
    return info;
  }
  const input = openInput(bytes);
  try {
    await readable(input, name);
    const format = await input.getFormat();
    const video = await input.getPrimaryVideoTrack();
    const audio = await input.getPrimaryAudioTrack();
    const info: MediaInfo = { kind: video ? 'video' : 'audio', container: format.name, duration: round(await input.computeDuration()) };
    if (video) {
      info.video = await videoFacts(video);
      info.width = info.video.width;
      info.height = info.video.height;
    }
    if (audio) info.audio = { codec: await audio.getCodec(), sampleRate: await audio.getSampleRate(), channels: await audio.getNumberOfChannels() };
    return info;
  } finally {
    input.dispose();
  }
}

// --- Frames out of a video -------------------------------------------------

export interface FrameRequest {
  /** Times in seconds. */
  times?: number[];
  /** Frame numbers, from 0. */
  frames?: number[];
  /** One frame every this many seconds. */
  every?: number;
  /** Extract this many evenly spaced frames across the clip (always includes first and last when >= 2). */
  count?: number;
  first?: boolean;
  last?: boolean;
  /** The longest side of the images (default: the video's size). */
  maxSize?: number;
}

export interface Frame {
  frame: number;
  time: number;
  png: Uint8Array;
  width: number;
  height: number;
}

async function canvasPng(canvas: HTMLCanvasElement | OffscreenCanvas): Promise<Uint8Array> {
  const blob = 'convertToBlob' in canvas
    ? await canvas.convertToBlob({ type: 'image/png' })
    : await new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new EditError('the frame could not be encoded'))), 'image/png'));
  return new Uint8Array(await blob.arrayBuffer());
}

export async function videoFrames(bytes: Uint8Array, name: string, req: FrameRequest): Promise<{ frames: Frame[]; fps: number; duration: number; count: number }> {
  const input = openInput(bytes);
  try {
    await readable(input, name);
    const track = await input.getPrimaryVideoTrack();
    if (!track) throw new EditError(`${name} has no video`);
    const facts = await videoFacts(track);
    const fps = facts.fps || 30;
    const start = await track.getFirstTimestamp();
    const duration = await track.computeDuration();
    const count = facts.frames;
    // Frame n is shown from start + n / fps: look a little into it, so rounding never lands on the one before.
    const wanted = new Map<number, number>();
    const addFrame = (n: number) => {
      const f = Math.max(0, Math.min(count - 1, Math.round(n)));
      wanted.set(f, start + (f + 0.25) / fps);
    };
    for (const f of req.frames ?? []) addFrame(f);
    for (const t of req.times ?? []) addFrame(Math.floor((Math.max(0, t) - 0) * fps + 1e-6));
    if (req.every && req.every > 0) for (let t = 0; t < duration && wanted.size < MAX_FRAMES_OUT + 1; t += req.every) addFrame(Math.floor(t * fps + 1e-6));
    if (req.count && req.count > 0 && count > 0) {
      const n = Math.min(MAX_FRAMES_OUT, Math.max(1, Math.round(req.count)));
      if (n === 1) addFrame(0);
      else for (let k = 0; k < n; k++) addFrame((k * (count - 1)) / (n - 1));
    }
    if (req.first) addFrame(0);
    if (req.last) addFrame(count - 1);
    if (!wanted.size) throw new EditError('say which frames: times, frames, every, count, first or last');
    if (wanted.size > MAX_FRAMES_OUT) throw new EditError(`${wanted.size} frames asked for; at most ${MAX_FRAMES_OUT} at a time`);
    const scale = req.maxSize && Math.max(facts.width, facts.height) > req.maxSize ? req.maxSize / Math.max(facts.width, facts.height) : 1;
    const width = Math.max(2, Math.round(facts.width * scale));
    const height = Math.max(2, Math.round(facts.height * scale));
    const sink = new CanvasSink(track, { width, height, fit: 'fill' });
    const order = [...wanted.entries()].sort((a, b) => a[1] - b[1]);
    const frames: Frame[] = [];
    let i = 0;
    for await (const wrapped of sink.canvasesAtTimestamps(order.map(([, t]) => t))) {
      const [frame] = order[i++];
      if (!wrapped) continue;
      frames.push({ frame, time: round(frame / fps), png: await canvasPng(wrapped.canvas), width, height });
    }
    return { frames, fps, duration: round(duration), count };
  } finally {
    input.dispose();
  }
}

/** Arrange extracted video frames into one labelled PNG contact sheet for quick sequence inspection. */
export async function framesContactSheet(
  frames: readonly Frame[],
  options: { cols?: number; cellMaxSide?: number } = {},
): Promise<{ png: Uint8Array; width: number; height: number }> {
  if (!frames.length) throw new EditError('no frames to build a contact sheet from');
  const first = frames[0]!;
  const cellMax = Math.max(120, Math.round(options.cellMaxSide ?? 420));
  const scale = Math.min(1, cellMax / Math.max(first.width || 1, first.height || 1));
  const cellW = Math.max(2, Math.round((first.width || 320) * scale));
  const cellH = Math.max(2, Math.round((first.height || 180) * scale));
  const cols = Math.max(1, Math.min(frames.length, Math.round(options.cols ?? (frames.length <= 4 ? 2 : 3))));
  const rows = Math.ceil(frames.length / cols);
  const gap = 4;
  const width = cols * cellW + (cols + 1) * gap;
  const height = rows * cellH + (rows + 1) * gap;
  const canvas = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(width, height)
    : Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  if (!ctx) throw new EditError('2D canvas unavailable for contact sheet');
  ctx.fillStyle = '#111111';
  ctx.fillRect(0, 0, width, height);
  ctx.font = 'bold 13px sans-serif';
  ctx.textBaseline = 'top';
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i]!;
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = gap + col * (cellW + gap);
    const y = gap + row * (cellH + gap);
    const bmp = await createImageBitmap(new Blob([f.png as BlobPart], { type: 'image/png' }));
    try {
      ctx.drawImage(bmp, x, y, cellW, cellH);
    } finally {
      bmp.close();
    }
    const tag = `#${i + 1} f${f.frame} (${f.time.toFixed(2)}s)`;
    const tw = Math.ceil(ctx.measureText(tag).width);
    ctx.fillStyle = 'rgba(0,0,0,0.72)';
    ctx.fillRect(x + 4, y + 4, tw + 10, 20);
    ctx.fillStyle = '#ffe55c';
    ctx.fillText(tag, x + 9, y + 7);
  }
  return { png: await canvasPng(canvas), width, height };
}

// --- The timeline ----------------------------------------------------------

export type TransitionKind =
  | 'cut'
  | 'crossfade'
  | 'fade_black'
  | 'fade_white'
  | 'wipe_left'
  | 'wipe_right'
  | 'slide_left'
  | 'slide_right'
  | 'zoom_in';

export interface ZoomSpec {
  start?: number;
  end?: number;
  fromX?: number;
  fromY?: number;
  toX?: number;
  toY?: number;
}

export interface ClipSpec {
  /** Optional scene/shot identifier (used to anchor SFX/audio/overlays via `atClip`). */
  id?: string;
  bytes: Uint8Array;
  name: string;
  /** In the source, seconds (a video): where the clip starts and ends. */
  start?: number;
  end?: number;
  /** How long a still image shows (seconds, default 3). */
  duration?: number;
  /** Hold the opening frame still for this many seconds before motion begins. */
  holdStart?: number;
  /** Hold the final frame still for this many seconds after motion ends. */
  holdEnd?: number;
  /** Playback speed multiplier (`0.25` slow-mo to `4` fast-forward, default `1`). */
  speed?: number;
  /** Play video frames and clip audio backwards. */
  reverse?: boolean;
  /** Crop the source frame (pixels or normalized `0..1`) before scaling — great for punch-in close-ups. */
  crop?: RectInput;
  /** Smooth Ken Burns zoom/pan across the clip (`start`/`end` scale >= 1, focal points in `[0, 1]`). */
  zoom?: ZoomSpec;
  /** Rotate clip in degrees. */
  rotate?: number;
  /** Flip clip horizontally, vertically, or both. */
  flip?: FlipMode;
  /** Per-clip color grade / filter adjustments (`brightness`, `contrast`, `saturation`, `grayscale`, `blur`, `vignette`, etc.). */
  adjust?: ImageAdjust;
  /** Override timeline `fit` (`contain` or `cover`) for this clip. */
  fit?: 'contain' | 'cover';
  /** Letterbox fill color for this clip (default timeline `background` or `#000000`). */
  background?: string;
  /** Fades from and to black, seconds. */
  fadeIn?: number;
  fadeOut?: number;
  /** Transition from the previous clip (`cut` default). */
  transition?: TransitionKind;
  /** Overlap duration for non-cut transitions, seconds (default 0.35). */
  transitionDuration?: number;
  /** The clip's own sound: 1 as it is, 0 silent. */
  volume?: number;
  /** Silence this clip's own sound without losing its configured `volume`. */
  mute?: boolean;
}

export interface AudioSpec {
  bytes: Uint8Array;
  name: string;
  /** Where it starts on the timeline, seconds (default 0; overridden when `atClip` is given). */
  at?: number;
  /** Anchor placement to a clip's `id`, 0-based index, or path/basename substring (e.g. `"shot7"`). */
  atClip?: string | number;
  /** Anchor point inside `atClip`: `'start'` (default), `'end'`, or `'motion_peak'`. */
  anchor?: 'start' | 'end' | 'motion_peak';
  /** Offset in seconds added to the resolved anchor (e.g. `4.2` or `-0.5`). */
  offset?: number;
  /** Optional `[from, to]` seconds inside `atClip` restricting `'motion_peak'` detection. */
  peakWindow?: [number, number];
  /** Shift placement so the SFX file's sharpest transient onset lands on the target time instead of leading silence. */
  alignPeak?: boolean;
  /** The part of the file to use, seconds. */
  start?: number;
  end?: number;
  /** 1 as it is, 0.5 half, 2 double. */
  volume?: number;
  /** Skip this track non-destructively. */
  muted?: boolean;
  /** Playback rate multiplier (`0.25` to `4`, default `1`). */
  speed?: number;
  /** Play audio slice backwards. */
  reverse?: boolean;
  /** Stereo pan from `-1` (left) to `+1` (right). */
  pan?: number;
  fadeIn?: number;
  fadeOut?: number;
  /** Repeat it to the end of the timeline (or to `until`). */
  loop?: boolean;
  until?: number;
  /** While this plays, every other sound drops to this level (0-1): a voice over music. */
  duck?: number;
}

export interface OverlayTiming {
  id?: string;
  start?: number;
  end?: number;
  duration?: number;
  atClip?: string | number;
  anchor?: 'start' | 'end';
  offset?: number;
  fadeIn?: number;
  fadeOut?: number;
  opacity?: number;
}

export interface TextOverlaySpec extends OverlayTiming, TextOverlayStyle {
  kind: 'text';
}

export interface ImageOverlaySpec extends OverlayTiming {
  kind: 'image';
  bytes: Uint8Array;
  name: string;
  x?: number;
  y?: number;
  width?: number;
  height?: number;
  normalized?: boolean;
  layerAnchor?: 'top_left' | 'center' | 'top_right' | 'bottom_left' | 'bottom_right';
  rotate?: number;
  flip?: FlipMode;
  radius?: number;
}

export type OverlaySpec = TextOverlaySpec | ImageOverlaySpec;

export interface ComposeSpec {
  clips: ClipSpec[];
  audio: AudioSpec[];
  /** Optional burnt-in text, subtitle, lower-third, logo, or image/PiP overlays. */
  overlays?: OverlaySpec[];
  /** mp4 or webm for a video; wav, m4a or webm/ogg (Opus) for sound only. */
  output: 'mp4' | 'webm' | 'wav' | 'm4a' | 'ogg';
  width?: number;
  height?: number;
  fps?: number;
  /** Render a fast low-resolution draft preview (max 480 px wide, 12 fps unless overridden). */
  preview?: boolean;
  /** contain (letterbox, default) or cover (crop) for clips of another shape. */
  fit?: 'contain' | 'cover';
  /** Canvas background color behind letterboxed/faded clips (default `#000000`). */
  background?: string;
  /** The clips' own sound (default true). */
  clipAudio?: boolean;
  /** The whole mix. */
  volume?: number;
  fadeIn?: number;
  fadeOut?: number;
  /** The length of a sound-only timeline (default: to the end of its last sound). */
  duration?: number;
}

export interface TimelineEntry {
  index: number;
  id?: string;
  name: string;
  start: number;
  end: number;
  duration: number;
}

export interface AudioPlacement {
  name: string;
  at: number;
  until: number;
  anchoredTo?: string;
  peakShift?: number;
}

export interface ComposeResult {
  bytes: Uint8Array;
  duration: number;
  width?: number;
  height?: number;
  fps?: number;
  videoCodec?: string;
  audioCodec?: string;
  /** The loudest sample before any limiting, 1 is full scale. */
  peak: number;
  /** The mix was turned down this much to keep it from clipping. */
  limitedBy?: number;
  /** Exact rendered timeline spans for each clip. */
  timeline?: TimelineEntry[];
  /** Resolved timeline placement for each overlaid audio/SFX track. */
  audioPlacements?: AudioPlacement[];
}

interface PlacedClip {
  spec: ClipSpec;
  offset: number;
  /** Total timeline duration including `holdStart`, `playedLength`, and `holdEnd`. */
  length: number;
  /** Source media span (seconds in the original file). */
  mediaLength: number;
  /** Timeline duration of the moving portion (`mediaLength / speed`). */
  playedLength: number;
  speed: number;
  reverse: boolean;
  holdStart: number;
  holdEnd: number;
  /** Transition overlap with the previous clip, seconds. */
  overlap: number;
  transition: TransitionKind;
  sourceStart: number;
  input?: Input;
  video?: InputVideoTrack;
  audio?: InputAudioTrack | null;
  image?: ImageBitmap;
  width: number;
  height: number;
  fps?: number;
}

/** Clamp playback speed into a safe range (`0.25×` to `4×`). */
export function clampSpeed(raw: number | undefined): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return 1;
  return Math.max(0.25, Math.min(4, raw));
}

/** Compute a clip's rendered timeline durations given source span, speed, and start/end holds. */
export function computeClipTimelineLength(
  sourceSpan: number,
  opts: { speed?: number; holdStart?: number; holdEnd?: number } = {},
): { speed: number; playedLength: number; holdStart: number; holdEnd: number; totalLength: number } {
  const speed = clampSpeed(opts.speed);
  const playedLength = Math.max(0, sourceSpan) / speed;
  const holdStart = Math.max(0, Math.min(30, opts.holdStart ?? 0));
  const holdEnd = Math.max(0, Math.min(30, opts.holdEnd ?? 0));
  return {
    speed,
    playedLength: round(playedLength, 4),
    holdStart: round(holdStart, 4),
    holdEnd: round(holdEnd, 4),
    totalLength: round(holdStart + playedLength + holdEnd, 4),
  };
}

/** Compute the source video timestamp (seconds) for timeline offset `rel` within a clip. */
export function computeSourceSampleTime(
  rel: number,
  opts: {
    sourceStart: number;
    sourceLength: number;
    playedLength: number;
    holdStart: number;
    speed: number;
    reverse?: boolean;
    srcEps: number;
  },
): number {
  const srcMax = Math.max(0, opts.sourceLength - opts.srcEps);
  const movingRel = Math.max(0, Math.min(opts.playedLength, rel - opts.holdStart));
  const forwardOffset = Math.max(0, Math.min(srcMax, movingRel * opts.speed));
  const offset = opts.reverse ? Math.max(0, srcMax - forwardOffset) : forwardOffset;
  return opts.sourceStart + Math.min(srcMax, offset) + opts.srcEps * (opts.reverse ? 0.5 : 1);
}

/** Resolve an overlay's `[start, end]` timeline window (supporting `atClip` anchoring). */
export function resolveOverlayTiming(
  timing: OverlayTiming,
  clips: ReadonlyArray<{ id?: string; name: string; offset: number; length: number }>,
  total: number,
): { start: number; end: number } | null {
  let start = Math.max(0, timing.start ?? 0);
  let end = timing.end;
  if (timing.atClip !== undefined && clips.length > 0) {
    const ci = resolveClipAnchor(clips, timing.atClip);
    if (ci < 0) return null;
    const target = clips[ci]!;
    const base = timing.anchor === 'end' ? target.offset + target.length : target.offset;
    start = Math.max(0, base + (timing.offset ?? 0));
    end = timing.duration !== undefined
      ? start + Math.max(0, timing.duration)
      : timing.end !== undefined
        ? timing.end
        : target.offset + target.length;
  } else if (end === undefined) {
    end = timing.duration !== undefined ? start + Math.max(0, timing.duration) : total;
  }
  const clampedStart = Math.max(0, Math.min(total, start));
  const clampedEnd = Math.max(clampedStart, Math.min(total, end));
  if (clampedEnd <= clampedStart) return null;
  return { start: round(clampedStart, 3), end: round(clampedEnd, 3) };
}

/** Reverse audio samples in-place (for `reverse: true` playback). */
export function reverseAudioBufferData(samples: Float32Array): Float32Array {
  for (let i = 0, j = samples.length - 1; i < j; i++, j--) {
    const tmp = samples[i]!;
    samples[i] = samples[j]!;
    samples[j] = tmp;
  }
  return samples;
}

/** Resolve a clip-relative audio anchor (`id`, 0-based index, or path/basename substring). */
export function resolveClipAnchor<T extends { id?: string; name: string }>(
  clips: readonly T[],
  key: string | number,
): number {
  if (typeof key === 'number' && Number.isInteger(key)) {
    return key >= 0 && key < clips.length ? key : -1;
  }
  const raw = String(key).trim();
  if (!raw) return -1;
  const low = raw.toLowerCase();
  const byId = clips.findIndex((c) => c.id?.toLowerCase() === low);
  if (byId >= 0) return byId;
  const byExact = clips.findIndex((c) => {
    const n = c.name.replace(/^\/+/, '').toLowerCase();
    const base = n.split('/').pop() ?? n;
    const stem = base.replace(/\.[a-z0-9]+$/i, '');
    return n === low || base === low || stem === low;
  });
  if (byExact >= 0) return byExact;
  const bySub = clips.findIndex((c) => c.name.toLowerCase().includes(low));
  if (bySub >= 0) return bySub;
  if (/^\d+$/.test(raw)) {
    const idx = Number(raw);
    if (idx >= 0 && idx < clips.length) return idx;
  }
  return -1;
}

/** Compute exact start time (and trimmed source start when transient precedes t=0) for an anchored audio track. */
export function computeAudioPlacement(opts: {
  baseTime: number;
  offset?: number;
  sourceStart?: number;
  transientOnset?: number;
}): { at: number; start: number; peakShift: number } {
  const srcStart = Math.max(0, opts.sourceStart ?? 0);
  const shift = opts.transientOnset !== undefined && opts.transientOnset > srcStart
    ? opts.transientOnset - srcStart
    : 0;
  const rawAt = opts.baseTime + (opts.offset ?? 0) - shift;
  if (rawAt >= 0) return { at: round(rawAt, 3), start: round(srcStart, 3), peakShift: round(shift, 3) };
  return { at: 0, start: round(srcStart + (-rawAt), 3), peakShift: round(shift, 3) };
}

async function loadClips(specs: ClipSpec[]): Promise<PlacedClip[]> {
  const clips: PlacedClip[] = [];
  let cursor = 0;
  try {
    for (const spec of specs) {
      const prev = clips[clips.length - 1];
      if (isImage(spec.name)) {
        const image = await createImageBitmap(new Blob([spec.bytes as BlobPart], { type: IMAGE_MIME[extOf(spec.name)] }));
        const length = spec.duration && spec.duration > 0 ? spec.duration : 3;
        const transition: TransitionKind = spec.transition ?? 'cut';
        const overlap = prev && transition !== 'cut'
          ? Math.max(0, Math.min(prev.length * 0.45, length * 0.45, spec.transitionDuration ?? 0.35))
          : 0;
        const offset = Math.max(0, cursor - overlap);
        clips.push({ spec, offset, length, mediaLength: length, playedLength: length, speed: 1, reverse: false, holdStart: 0, holdEnd: 0, overlap, transition, sourceStart: 0, image, width: image.width, height: image.height });
        cursor = offset + length;
        continue;
      }
      const input = openInput(spec.bytes);
      let kept = false;
      try {
        await readable(input, spec.name);
        const video = await input.getPrimaryVideoTrack();
        if (!video) throw new EditError(`${spec.name} has no video: put sound in audio, not clips`);
        const first = await video.getFirstTimestamp();
        const full = (await video.computeDuration()) - first;
        const sourceStart = Math.max(0, Math.min(spec.start ?? 0, full));
        const sourceEnd = Math.max(sourceStart, Math.min(spec.end ?? full, full));
        const mediaLength = sourceEnd - sourceStart;
        if (mediaLength <= 0) throw new EditError(`${spec.name}: the part from ${sourceStart} s to ${sourceEnd} s is empty`);
        const timing = computeClipTimelineLength(mediaLength, { speed: spec.speed, holdStart: spec.holdStart, holdEnd: spec.holdEnd });
        const length = timing.totalLength;
        const transition: TransitionKind = spec.transition ?? 'cut';
        const overlap = prev && transition !== 'cut'
          ? Math.max(0, Math.min(prev.length * 0.45, length * 0.45, spec.transitionDuration ?? 0.35))
          : 0;
        const offset = Math.max(0, cursor - overlap);
        const facts = await videoFacts(video);
        clips.push({
          spec,
          offset,
          length,
          mediaLength,
          playedLength: timing.playedLength,
          speed: timing.speed,
          reverse: spec.reverse === true,
          holdStart: timing.holdStart,
          holdEnd: timing.holdEnd,
          overlap,
          transition,
          sourceStart: first + sourceStart,
          input,
          video,
          audio: await input.getPrimaryAudioTrack(),
          width: facts.width,
          height: facts.height,
          fps: facts.fps,
        });
        kept = true;
        cursor = offset + length;
      } finally {
        if (!kept) input.dispose();
      }
    }
    return clips;
  } catch (error) {
    for (const c of clips) {
      c.input?.dispose();
      c.image?.close();
    }
    throw error;
  }
}

/** Decode a whole sound file (or a video's sound) to an AudioBuffer. */
async function decodeSound(ctx: BaseAudioContext, spec: { bytes: Uint8Array; name: string }): Promise<AudioBuffer> {
  if (AUDIO_ONLY.test(spec.name)) {
    try {
      return await ctx.decodeAudioData(spec.bytes.slice().buffer);
    } catch {
      /* try the container reader */
    }
  }
  const input = openInput(spec.bytes);
  try {
    await readable(input, spec.name);
    const track = await input.getPrimaryAudioTrack();
    if (!track) throw new EditError(`${spec.name} has no sound`);
    return (await joinBuffers(ctx, track, 0, Infinity)).buffer;
  } finally {
    input.dispose();
  }
}

/**
 * A track's sound from `start` to `end` (source seconds) as one AudioBuffer,
 * and how far into it `start` falls (the first decoded block can begin a
 * little before it).
 */
async function joinBuffers(ctx: BaseAudioContext, track: InputAudioTrack, start: number, end: number): Promise<{ buffer: AudioBuffer; lead: number }> {
  const parts: AudioBuffer[] = [];
  let firstAt: number | null = null;
  for await (const wrapped of new AudioBufferSink(track).buffers(start, Number.isFinite(end) ? end : undefined)) {
    firstAt ??= wrapped.timestamp;
    parts.push(wrapped.buffer);
  }
  if (!parts.length) return { buffer: ctx.createBuffer(2, 1, ctx.sampleRate), lead: 0 };
  const rate = parts[0].sampleRate;
  const channels = Math.max(...parts.map((p) => p.numberOfChannels));
  const length = parts.reduce((n, p) => n + p.length, 0);
  const joined = new AudioBuffer({ length, sampleRate: rate, numberOfChannels: channels });
  let at = 0;
  for (const p of parts) {
    for (let c = 0; c < channels; c++) joined.copyToChannel(p.getChannelData(Math.min(c, p.numberOfChannels - 1)), c, at);
    at += p.length;
  }
  return { buffer: joined, lead: Math.max(0, start - (firstAt ?? start)) };
}

/** Merge overlapping [start, end) intervals, plus those separated by at most `gap` seconds. */
export function mergeIntervals(intervals: Array<[number, number]>, gap = 0): Array<[number, number]> {
  const sorted = intervals.slice().sort((a, b) => a[0] - b[0]);
  const out: Array<[number, number]> = [];
  for (const [s, e] of sorted) {
    const last = out[out.length - 1];
    if (last && s <= last[1] + gap) last[1] = Math.max(last[1], e);
    else out.push([s, e]);
  }
  return out;
}

/** Clamp/scale fade-in and fade-out durations so `inEnd <= outStart` and gain never jumps mid-fade. */
export function computeFadeTimes(from: number, to: number, fadeIn = 0, fadeOut = 0): { inEnd: number; outStart: number } {
  const dur = Math.max(0, to - from);
  let fIn = Math.max(0, fadeIn);
  let fOut = Math.max(0, fadeOut);
  if (fIn + fOut > dur && fIn + fOut > 0) {
    const scale = dur / (fIn + fOut);
    fIn *= scale;
    fOut *= scale;
  }
  return { inEnd: from + fIn, outStart: Math.max(from + fIn, to - fOut) };
}

/** Fade a gain in at `from` and out before `to`. */
export function fades(gain: AudioParam, level: number, from: number, to: number, fadeIn = 0, fadeOut = 0): void {
  if (to <= from) {
    gain.setValueAtTime(0, from);
    return;
  }
  const { inEnd, outStart } = computeFadeTimes(from, to, fadeIn, fadeOut);
  if (inEnd > from) {
    gain.setValueAtTime(0, from);
    gain.linearRampToValueAtTime(level, inEnd);
  } else {
    gain.setValueAtTime(level, from);
  }
  if (outStart < to) {
    if (inEnd <= from || outStart > inEnd) gain.setValueAtTime(level, outStart);
    gain.linearRampToValueAtTime(0, to);
  }
}

/** Mix a decoded AudioBuffer down to mono for transient peak detection. */
function bufferToMono(buffer: AudioBuffer): Float32Array {
  const mono = new Float32Array(buffer.length);
  const w = 1 / Math.max(1, buffer.numberOfChannels);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const ch = buffer.getChannelData(c);
    for (let i = 0; i < buffer.length; i++) mono[i]! += ch[i]! * w;
  }
  return mono;
}

/** Extract the primary audio track of a video or audio file as 16-bit PCM WAV bytes. */
export async function extractAudioWav(bytes: Uint8Array, name: string): Promise<{ wav: Uint8Array; duration: number; sampleRate: number }> {
  const ctx = new OfflineAudioContext({ numberOfChannels: 2, length: 1, sampleRate: SAMPLE_RATE });
  const buf = await decodeSound(ctx, { bytes, name });
  return { wav: wavBytes(buf), duration: round(buf.duration, 3), sampleRate: buf.sampleRate };
}

/** The whole mix: clips' sound in place, the audio tracks placed (including clip/peak anchors), trimmed, looped, faded, ducked. */
async function mixSound(
  clips: PlacedClip[],
  specs: AudioSpec[],
  total: number,
  spec: ComposeSpec,
): Promise<{ buffer: AudioBuffer | null; peak: number; limitedBy?: number; placements: AudioPlacement[] }> {
  const withClipSound = spec.clipAudio !== false ? clips.filter((c) => c.audio && !c.spec.mute && (c.spec.volume ?? 1) > 0) : [];
  // Zero gain can still trigger ducking on other sounds. Muting disables the whole track.
  const activeTracks = specs.filter((t) => !t.muted && (
    (t.volume ?? 1) > 0 || (t.volume === 0 && t.duck !== undefined && t.duck >= 0 && t.duck < 1)
  ));
  if (!withClipSound.length && !activeTracks.some((t) => (t.volume ?? 1) > 0)) return { buffer: null, peak: 0, placements: [] };
  const length = Math.max(1, Math.ceil(total * SAMPLE_RATE));
  const ctx = new OfflineAudioContext({ numberOfChannels: 2, length, sampleRate: SAMPLE_RATE });
  const master = ctx.createGain();
  fades(master.gain, spec.volume ?? 1, 0, total, spec.fadeIn, spec.fadeOut);
  master.connect(ctx.destination);
  const sliceAndReverse = (buf: AudioBuffer, fromSec: number, durSec: number): AudioBuffer => {
    const startIdx = Math.max(0, Math.min(buf.length - 1, Math.floor(fromSec * buf.sampleRate)));
    const count = Math.max(1, Math.min(buf.length - startIdx, Math.round(durSec * buf.sampleRate)));
    const out = new AudioBuffer({ length: count, sampleRate: buf.sampleRate, numberOfChannels: buf.numberOfChannels });
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const copy = buf.getChannelData(c).slice(startIdx, startIdx + count);
      reverseAudioBufferData(copy);
      out.copyToChannel(copy, c);
    }
    return out;
  };
  // Every sound goes through its own level and a ducking stage.
  const voices: Array<{ duck: GainNode; from: number; to: number; ducks?: number }> = [];
  for (const clip of withClipSound) {
    const sound = await joinBuffers(ctx, clip.audio!, clip.sourceStart, clip.sourceStart + clip.mediaLength);
    const source = ctx.createBufferSource();
    source.buffer = clip.reverse ? sliceAndReverse(sound.buffer, sound.lead, clip.mediaLength) : sound.buffer;
    source.playbackRate.value = clip.speed;
    const level = ctx.createGain();
    const duck = ctx.createGain();
    const audioStart = clip.offset + clip.holdStart;
    const audioEnd = audioStart + clip.playedLength;
    const xfIn = clip.overlap > 0 ? Math.max(clip.spec.fadeIn ?? 0, clip.overlap) : clip.spec.fadeIn;
    fades(level.gain, clip.spec.volume ?? 1, audioStart, audioEnd, xfIn, clip.spec.fadeOut);
    source.connect(level).connect(duck).connect(master);
    source.start(audioStart, clip.reverse ? 0 : sound.lead);
    source.stop(audioEnd);
    voices.push({ duck, from: audioStart, to: audioEnd });
  }
  const clipKeys = clips.map((c) => ({ id: c.spec.id, name: c.spec.name }));
  const placements: AudioPlacement[] = [];
  for (const track of activeTracks) {
    const sound = await decodeSound(ctx, track);
    let baseTime = track.at ?? 0;
    let anchoredTo: string | undefined;
    if (track.atClip !== undefined && clips.length > 0) {
      const ci = resolveClipAnchor(clipKeys, track.atClip);
      if (ci < 0) throw new EditError(`${track.name}: at_clip "${String(track.atClip)}" did not match any clip`);
      const target = clips[ci]!;
      const anchor = track.anchor ?? 'start';
      if (anchor === 'end') {
        baseTime = target.offset + target.length;
        anchoredTo = `${target.spec.id ?? target.spec.name}:end`;
      } else if (anchor === 'motion_peak' && !target.image) {
        const peak = await findClipMotionPeak(target.spec.bytes, { window: track.peakWindow }).catch(() => null);
        const relSrc = peak
          ? Math.max(0, Math.min(target.mediaLength, peak.time - (target.spec.start ?? 0)))
          : target.mediaLength * 0.5;
        const rel = (target.reverse ? target.mediaLength - relSrc : relSrc) / target.speed;
        baseTime = target.offset + target.holdStart + rel;
        anchoredTo = `${target.spec.id ?? target.spec.name}:motion_peak@${round(rel, 2)}s`;
      } else {
        baseTime = target.offset;
        anchoredTo = `${target.spec.id ?? target.spec.name}:start`;
      }
    }
    const trackSpeed = clampSpeed(track.speed);
    const transient = track.alignPeak && !track.reverse ? findAudioTransientPeak(bufferToMono(sound), sound.sampleRate) : null;
    const placed = computeAudioPlacement({
      baseTime,
      offset: track.offset,
      sourceStart: track.start,
      transientOnset: transient ? (track.start ?? 0) + (transient.onsetTime - (track.start ?? 0)) / trackSpeed : undefined,
    });
    const start = Math.max(0, Math.min(placed.start, sound.duration));
    const end = Math.max(start, Math.min(track.end ?? sound.duration, sound.duration));
    const sliceLen = end - start;
    if (sliceLen <= 0) throw new EditError(`${track.name}: the part from ${start} s to ${end} s is empty`);
    const playedSpan = sliceLen / trackSpeed;
    const at = Math.max(0, placed.at);
    const until = track.loop ? Math.min(total, track.until ?? total) : Math.min(total, at + playedSpan);
    if (until <= at) continue;
    const source = ctx.createBufferSource();
    source.buffer = track.reverse ? sliceAndReverse(sound, start, sliceLen) : sound;
    source.playbackRate.value = trackSpeed;
    if (track.loop) {
      source.loop = true;
      source.loopStart = track.reverse ? 0 : start;
      source.loopEnd = track.reverse ? source.buffer.duration : end;
    }
    const level = ctx.createGain();
    const duck = ctx.createGain();
    fades(level.gain, track.volume ?? 1, at, until, track.fadeIn, track.fadeOut);
    if (track.pan !== undefined && Number.isFinite(track.pan) && track.pan !== 0 && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, track.pan));
      source.connect(panner).connect(level).connect(duck).connect(master);
    } else {
      source.connect(level).connect(duck).connect(master);
    }
    source.start(at, track.reverse ? 0 : start);
    source.stop(until);
    voices.push({ duck, from: at, to: until, ducks: track.duck });
    placements.push({
      name: track.name,
      at: round(at, 2),
      until: round(until, 2),
      ...(anchoredTo ? { anchoredTo } : {}),
      ...(placed.peakShift > 0 ? { peakShift: placed.peakShift } : {}),
    });
  }
  // Ducking: while a voice that ducks plays, every other sound drops to its level (ramps of a fifth of a second).
  // Merge intervals separated by <= 2 * RAMP (0.4 s) so closely spaced speech stays smoothly ducked without ramp collisions.
  const RAMP = 0.2;
  for (const voice of voices) {
    const others = voices.filter((o) => o !== voice && o.ducks !== undefined && o.ducks < 1 && o.to > voice.from && o.from < voice.to);
    const intervals = mergeIntervals(others.map((o) => [o.from, o.to] as [number, number]), 2 * RAMP);
    const level = Math.min(...others.map((o) => o.ducks!), 1);
    voice.duck.gain.setValueAtTime(1, 0);
    for (const [s, e] of intervals) {
      const rampStart = Math.max(0, s - RAMP);
      if (rampStart < s) {
        voice.duck.gain.setValueAtTime(1, rampStart);
        voice.duck.gain.linearRampToValueAtTime(level, s);
      } else {
        voice.duck.gain.setValueAtTime(level, s);
      }
      voice.duck.gain.setValueAtTime(level, e);
      voice.duck.gain.linearRampToValueAtTime(1, e + RAMP);
    }
  }
  const buffer = await ctx.startRendering();
  let peak = 0;
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < data.length; i++) {
      const v = Math.abs(data[i]);
      if (v > peak) peak = v;
    }
  }
  // Louder than full scale would clip: turn the whole mix down just enough.
  let limitedBy: number | undefined;
  if (peak > 0.99) {
    const k = 0.99 / peak;
    limitedBy = round(k, 3);
    for (let c = 0; c < buffer.numberOfChannels; c++) {
      const data = buffer.getChannelData(c);
      for (let i = 0; i < data.length; i++) data[i] *= k;
    }
  }
  return { buffer, peak: round(peak, 3), limitedBy, placements };
}

/** A slice of an AudioBuffer, for feeding the encoder a second at a time. */
function sliceBuffer(buffer: AudioBuffer, from: number, to: number): AudioBuffer {
  const length = Math.max(1, to - from);
  const out = new AudioBuffer({ length, sampleRate: buffer.sampleRate, numberOfChannels: buffer.numberOfChannels });
  for (let c = 0; c < buffer.numberOfChannels; c++) out.copyToChannel(buffer.getChannelData(c).subarray(from, to), c);
  return out;
}

/** 16-bit PCM WAV. */
function wavBytes(buffer: AudioBuffer): Uint8Array {
  const channels = buffer.numberOfChannels;
  const frames = buffer.length;
  const data = new DataView(new ArrayBuffer(44 + frames * channels * 2));
  const text = (at: number, s: string) => [...s].forEach((ch, i) => data.setUint8(at + i, ch.charCodeAt(0)));
  text(0, 'RIFF');
  data.setUint32(4, 36 + frames * channels * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  data.setUint32(16, 16, true);
  data.setUint16(20, 1, true);
  data.setUint16(22, channels, true);
  data.setUint32(24, buffer.sampleRate, true);
  data.setUint32(28, buffer.sampleRate * channels * 2, true);
  data.setUint16(32, channels * 2, true);
  data.setUint16(34, 16, true);
  text(36, 'data');
  data.setUint32(40, frames * channels * 2, true);
  const chans = Array.from({ length: channels }, (_, c) => buffer.getChannelData(c));
  let at = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      const v = Math.max(-1, Math.min(1, chans[c][i]));
      data.setInt16(at, v < 0 ? v * 0x8000 : v * 0x7fff, true);
      at += 2;
    }
  }
  return new Uint8Array(data.buffer);
}

function even(n: number): number {
  return Math.max(2, Math.round(n / 2) * 2);
}

/** Draw a video/image clip frame with optional crop, Ken Burns zoom/pan, rotation, flip, color grade, and vignette. */
function drawClipFrame(
  g: OffscreenCanvasRenderingContext2D,
  source: CanvasImageSource,
  sw: number,
  sh: number,
  w: number,
  h: number,
  clipSpec: ClipSpec,
  progress: number,
  alpha: number,
  fallbackFit: 'contain' | 'cover',
  fallbackBg: string,
  clear = true,
): void {
  const bg = clipSpec.background?.trim() || fallbackBg || '#000';
  if (clear) {
    g.globalAlpha = 1;
    g.filter = 'none';
    g.fillStyle = bg;
    g.fillRect(0, 0, w, h);
  }
  const baseCrop = clipSpec.crop ? resolveRect(clipSpec.crop, sw, sh) : { x: 0, y: 0, width: sw, height: sh };
  let sx = baseCrop.x;
  let sy = baseCrop.y;
  let cw = baseCrop.width;
  let ch = baseCrop.height;

  if (clipSpec.zoom) {
    const p = Math.max(0, Math.min(1, progress));
    const z0 = Math.max(1, clipSpec.zoom.start ?? 1);
    const z1 = Math.max(1, clipSpec.zoom.end ?? z0);
    const z = z0 + (z1 - z0) * p;
    if (z > 1.0001) {
      const fx = Math.max(0, Math.min(1, clipSpec.zoom.fromX ?? 0.5));
      const fy = Math.max(0, Math.min(1, clipSpec.zoom.fromY ?? 0.5));
      const tx = Math.max(0, Math.min(1, clipSpec.zoom.toX ?? fx));
      const ty = Math.max(0, Math.min(1, clipSpec.zoom.toY ?? fy));
      const cx = baseCrop.x + baseCrop.width * (fx + (tx - fx) * p);
      const cy = baseCrop.y + baseCrop.height * (fy + (ty - fy) * p);
      cw = baseCrop.width / z;
      ch = baseCrop.height / z;
      sx = Math.max(baseCrop.x, Math.min(baseCrop.x + baseCrop.width - cw, cx - cw / 2));
      sy = Math.max(baseCrop.y, Math.min(baseCrop.y + baseCrop.height - ch, cy - ch / 2));
    }
  }

  const fit = clipSpec.fit ?? fallbackFit;
  const deg = clipSpec.rotate ? clipSpec.rotate % 360 : 0;
  const quarterTurn = Math.abs(deg) === 90 || Math.abs(deg) === 270;
  const effW = quarterTurn ? ch : cw;
  const effH = quarterTurn ? cw : ch;
  const scale = fit === 'cover' ? Math.max(w / effW, h / effH) : Math.min(w / effW, h / effH);
  const dw = cw * scale;
  const dh = ch * scale;
  const cssFilter = buildCssFilter(clipSpec.adjust);
  const op = clipSpec.adjust?.opacity !== undefined && Number.isFinite(clipSpec.adjust.opacity)
    ? Math.max(0, Math.min(1, clipSpec.adjust.opacity))
    : 1;

  g.save();
  g.globalAlpha = Math.max(0, Math.min(1, alpha * op));
  g.filter = cssFilter;
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.translate(w / 2, h / 2);
  if (deg) g.rotate((deg * Math.PI) / 180);
  const fx = clipSpec.flip === 'horizontal' || clipSpec.flip === 'both' ? -1 : 1;
  const fy = clipSpec.flip === 'vertical' || clipSpec.flip === 'both' ? -1 : 1;
  if (fx !== 1 || fy !== 1) g.scale(fx, fy);
  g.drawImage(source, sx, sy, cw, ch, -dw / 2, -dh / 2, dw, dh);
  g.restore();

  if (clipSpec.adjust?.vignette && clipSpec.adjust.vignette > 0) {
    drawVignette(g, w, h, clipSpec.adjust.vignette * Math.max(0, Math.min(1, alpha)));
  }
}

/** Blend outgoing (`under`) and incoming (`over`) frames using `kind` at progress `p` in `[0, 1]`. */
function drawTransitionFrame(
  g: OffscreenCanvasRenderingContext2D,
  under: OffscreenCanvas,
  over: OffscreenCanvas,
  w: number,
  h: number,
  kind: TransitionKind,
  p: number,
): void {
  const t = Math.max(0, Math.min(1, p));
  const u = t * t * (3 - 2 * t);
  g.save();
  g.filter = 'none';
  g.globalAlpha = 1;
  switch (kind) {
    case 'fade_black':
    case 'fade_white':
      g.fillStyle = kind === 'fade_white' ? '#ffffff' : '#000000';
      g.fillRect(0, 0, w, h);
      if (t < 0.5) {
        g.globalAlpha = 1 - t * 2;
        g.drawImage(under, 0, 0, w, h);
      } else {
        g.globalAlpha = (t - 0.5) * 2;
        g.drawImage(over, 0, 0, w, h);
      }
      break;
    case 'wipe_left':
      g.drawImage(under, 0, 0, w, h);
      g.beginPath();
      g.rect(w * (1 - u), 0, w * u, h);
      g.clip();
      g.drawImage(over, 0, 0, w, h);
      break;
    case 'wipe_right':
      g.drawImage(under, 0, 0, w, h);
      g.beginPath();
      g.rect(0, 0, w * u, h);
      g.clip();
      g.drawImage(over, 0, 0, w, h);
      break;
    case 'slide_left':
      g.drawImage(under, -w * u, 0, w, h);
      g.drawImage(over, w * (1 - u), 0, w, h);
      break;
    case 'slide_right':
      g.drawImage(under, w * u, 0, w, h);
      g.drawImage(over, -w * (1 - u), 0, w, h);
      break;
    case 'zoom_in': {
      const sOut = 1 + 0.18 * u;
      g.save();
      g.translate(w / 2, h / 2);
      g.scale(sOut, sOut);
      g.globalAlpha = 1 - u;
      g.drawImage(under, -w / 2, -h / 2, w, h);
      g.restore();
      const sIn = 0.88 + 0.12 * u;
      g.save();
      g.translate(w / 2, h / 2);
      g.scale(sIn, sIn);
      g.globalAlpha = u;
      g.drawImage(over, -w / 2, -h / 2, w, h);
      g.restore();
      break;
    }
    case 'crossfade':
    case 'cut':
    default:
      g.drawImage(under, 0, 0, w, h);
      g.globalAlpha = t;
      g.drawImage(over, 0, 0, w, h);
      break;
  }
  g.restore();
}

function drawImageOverlay(
  g: OffscreenCanvasRenderingContext2D,
  ov: ImageOverlaySpec,
  bmp: ImageBitmap,
  w: number,
  h: number,
  extraAlpha: number,
): void {
  const coord = (v: number, tot: number) =>
    (ov.normalized === true || (ov.normalized !== false && Math.abs(v) <= 1) ? v * tot : v);
  let dw = ov.width !== undefined ? coord(ov.width, w) : undefined;
  let dh = ov.height !== undefined ? coord(ov.height, h) : undefined;
  if (dw !== undefined && dh === undefined) dh = (bmp.height * dw) / Math.max(1, bmp.width);
  else if (dh !== undefined && dw === undefined) dw = (bmp.width * dh) / Math.max(1, bmp.height);
  else if (dw === undefined && dh === undefined) {
    dw = bmp.width;
    dh = bmp.height;
  }
  dw = Math.max(1, dw!);
  dh = Math.max(1, dh!);
  const ax = ov.x !== undefined ? coord(ov.x, w) : 0;
  const ay = ov.y !== undefined ? coord(ov.y, h) : 0;
  const anchor = ov.layerAnchor ?? 'top_left';
  const dx = anchor === 'center' ? ax - dw / 2 : anchor === 'top_right' || anchor === 'bottom_right' ? ax - dw : ax;
  const dy = anchor === 'center' ? ay - dh / 2 : anchor === 'bottom_left' || anchor === 'bottom_right' ? ay - dh : ay;

  g.save();
  g.globalAlpha = Math.max(0, Math.min(1, (ov.opacity ?? 1) * extraAlpha));
  g.translate(dx + dw / 2, dy + dh / 2);
  if (ov.rotate) g.rotate((ov.rotate * Math.PI) / 180);
  const fx = ov.flip === 'horizontal' || ov.flip === 'both' ? -1 : 1;
  const fy = ov.flip === 'vertical' || ov.flip === 'both' ? -1 : 1;
  if (fx !== 1 || fy !== 1) g.scale(fx, fy);
  if (ov.radius && ov.radius > 0) {
    const rr = Math.min(ov.radius, dw / 2, dh / 2);
    g.beginPath();
    g.moveTo(-dw / 2 + rr, -dh / 2);
    g.arcTo(dw / 2, -dh / 2, dw / 2, dh / 2, rr);
    g.arcTo(dw / 2, dh / 2, -dw / 2, dh / 2, rr);
    g.arcTo(-dw / 2, dh / 2, -dw / 2, -dh / 2, rr);
    g.arcTo(-dw / 2, -dh / 2, dw / 2, -dh / 2, rr);
    g.closePath();
    g.clip();
  }
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(bmp, -dw / 2, -dh / 2, dw, dh);
  g.restore();
}

function fadeAlpha(t: number, length: number, fadeIn = 0, fadeOut = 0): number {
  let a = 1;
  if (fadeIn > 0 && t < fadeIn) a = Math.min(a, t / fadeIn);
  if (fadeOut > 0 && t > length - fadeOut) a = Math.min(a, (length - t) / fadeOut);
  return a;
}

/** Clips one after another, with the sound mixed over them, into a new file. */
export async function compose(spec: ComposeSpec, onProgress: (message: string) => void = () => {}): Promise<ComposeResult> {
  const soundOnly = spec.output === 'wav' || spec.output === 'm4a' || spec.output === 'ogg';
  if (soundOnly && spec.clips.length) throw new EditError(`a .${spec.output} output is sound only: give the videos as audio, or write .mp4`);
  if (!soundOnly && !spec.clips.length) throw new EditError('a video needs clips (videos or pictures); for sound only, write .wav or .m4a');
  const clips = await loadClips(spec.clips);
  try {
    const videoLength = clips.length ? Math.max(...clips.map((c) => c.offset + c.length)) : 0;
    const timeline: TimelineEntry[] = clips.map((c, index) => ({
      index,
      ...(c.spec.id ? { id: c.spec.id } : {}),
      name: c.spec.name,
      start: round(c.offset, 2),
      end: round(c.offset + c.length, 2),
      duration: round(c.length, 2),
    }));
    let total = videoLength;
    if (soundOnly) {
      if (spec.duration && spec.duration > 0) total = spec.duration;
      else {
        // To the end of the last sound that does not loop.
        const ctx = new OfflineAudioContext({ numberOfChannels: 1, length: 1, sampleRate: SAMPLE_RATE });
        for (const a of spec.audio) {
          if (a.muted || (a.volume ?? 1) <= 0) continue;
          if (a.loop && !a.until) continue;
          const sound = await decodeSound(ctx, a);
          const len = (Math.min(a.end ?? sound.duration, sound.duration) - Math.max(0, a.start ?? 0)) / clampSpeed(a.speed);
          total = Math.max(total, a.loop ? a.until! : (a.at ?? 0) + len);
        }
      }
      if (!(total > 0)) throw new EditError('nothing to hear: give audio, and a duration for sounds that loop');
    }
    if (total > MAX_SECONDS) throw new EditError(`the timeline is ${Math.round(total)} s; at most ${MAX_SECONDS / 60} minutes at a time`);
    onProgress('mixing the sound…');
    const mix = await mixSound(clips, spec.audio, total, spec);

    if (soundOnly) {
      if (!mix.buffer) throw new EditError('nothing to hear');
      if (spec.output === 'wav') return { bytes: wavBytes(mix.buffer), duration: round(total), peak: mix.peak, limitedBy: mix.limitedBy, audioCodec: 'pcm-s16', audioPlacements: mix.placements };
      const codec = spec.output === 'm4a' ? await getFirstEncodableAudioCodec(['aac', 'opus'], { numberOfChannels: 2, sampleRate: SAMPLE_RATE }) : await getFirstEncodableAudioCodec(['opus'], { numberOfChannels: 2, sampleRate: SAMPLE_RATE });
      if (!codec) throw new EditError(`this browser cannot encode ${spec.output} audio; write .wav`);
      const target = new BufferTarget();
      const outputFormat = spec.output === 'm4a'
        ? new Mp4OutputFormat({ fastStart: 'in-memory' })
        : spec.output === 'ogg'
          ? new OggOutputFormat()
          : new WebMOutputFormat();
      const output = new Output({ format: outputFormat, target });
      const source = new AudioBufferSource({ codec, bitrate: QUALITY_HIGH });
      output.addAudioTrack(source);
      await output.start();
      for (let at = 0; at < mix.buffer.length; at += SAMPLE_RATE * 5) await source.add(sliceBuffer(mix.buffer, at, Math.min(mix.buffer.length, at + SAMPLE_RATE * 5)));
      await output.finalize();
      return { bytes: new Uint8Array(target.buffer!), duration: round(total), peak: mix.peak, limitedBy: mix.limitedBy, audioCodec: codec, audioPlacements: mix.placements };
    }

    // The frame: the given size, else the first clip's (scaled down for fast preview); even sides, as H.264 wants.
    let rawW = spec.width ?? clips[0].width;
    let rawH = spec.height ?? clips[0].height;
    if (spec.preview && !spec.width && !spec.height) {
      const longSide = Math.max(rawW, rawH);
      if (longSide > 480) {
        const sc = 480 / longSide;
        rawW *= sc;
        rawH *= sc;
      }
    }
    const width = even(rawW);
    const height = even(rawH);
    const baseFps = Math.round(clips.find((c) => c.fps)?.fps ?? 30);
    const fps = Math.max(1, Math.min(60, spec.fps ?? (spec.preview ? Math.min(12, baseFps) : baseFps)));
    const webm = spec.output === 'webm';
    const videoCodec: VideoCodec | null = await getFirstEncodableVideoCodec(webm ? ['vp9', 'vp8', 'av1'] : ['avc', 'vp9', 'av1'], { width, height });
    if (!videoCodec) throw new EditError(`this browser cannot encode ${width}×${height} video`);
    const audioCodec: AudioCodec | null = mix.buffer ? await getFirstEncodableAudioCodec(webm ? ['opus', 'vorbis'] : ['aac', 'opus'], { numberOfChannels: 2, sampleRate: SAMPLE_RATE }) : null;
    if (mix.buffer && !audioCodec) throw new EditError('this browser cannot encode the sound');
    const canvas = new OffscreenCanvas(width, height);
    const g = canvas.getContext('2d')!;
    const target = new BufferTarget();
    const output = new Output({ format: webm ? new WebMOutputFormat() : new Mp4OutputFormat({ fastStart: 'in-memory' }), target });
    const videoSource = new CanvasSource(canvas, { codec: videoCodec, bitrate: QUALITY_HIGH, keyFrameInterval: 2 });
    output.addVideoTrack(videoSource, { frameRate: fps });
    const audioSource = mix.buffer && audioCodec ? new AudioBufferSource({ codec: audioCodec, bitrate: QUALITY_HIGH }) : null;
    if (audioSource) output.addAudioTrack(audioSource);
    await output.start();
    const fit = spec.fit ?? 'contain';
    const bgColor = spec.background?.trim() || '#000000';
    const overlayClipRefs = clips.map((c) => ({ id: c.spec.id, name: c.spec.name, offset: c.offset, length: c.length }));
    const resolvedOverlays: Array<{ spec: OverlaySpec; start: number; end: number; bitmap?: ImageBitmap }> = [];
    for (const ov of spec.overlays ?? []) {
      const win = resolveOverlayTiming(ov, overlayClipRefs, total);
      if (!win) continue;
      if (ov.kind === 'image') {
        const mime = IMAGE_MIME[extOf(ov.name)] ?? 'image/png';
        const bitmap = await createImageBitmap(new Blob([ov.bytes as BlobPart], { type: mime }));
        resolvedOverlays.push({ spec: ov, start: win.start, end: win.end, bitmap });
      } else {
        resolvedOverlays.push({ spec: ov, start: win.start, end: win.end });
      }
    }
    const transitionScratch = clips.some((c) => c.overlap > 0) ? new OffscreenCanvas(width, height) : null;
    const transitionCtx = transitionScratch?.getContext('2d') ?? null;
    try {
      const frameCount = Math.max(1, Math.round(total * fps));
      let audioAt = 0;
      let frame = 0;
      let lastReport = 0;
      // Buffered tail frames from previous clip when the next clip transitions over it.
      let pendingTail = new Map<number, OffscreenCanvas>();
      const emitFrame = async (t: number) => {
        for (const ro of resolvedOverlays) {
          if (t < ro.start || t > ro.end) continue;
          const len = Math.max(0.001, ro.end - ro.start);
          const rel = t - ro.start;
          const ovAlpha = fadeAlpha(rel, len, ro.spec.fadeIn, ro.spec.fadeOut);
          if (ovAlpha <= 0) continue;
          if (ro.spec.kind === 'text') {
            renderTextOverlay(g, ro.spec, width, height, rel / len, ovAlpha);
          } else if (ro.bitmap) {
            drawImageOverlay(g, ro.spec, ro.bitmap, width, height, ovAlpha);
          }
        }
        await videoSource.add(t, 1 / fps);
        frame++;
        // The sound goes in alongside, a second at a time, so the file interleaves.
        if (audioSource && mix.buffer) {
          const due = Math.min(mix.buffer.length, Math.ceil((t + 1) * SAMPLE_RATE));
          if (due - audioAt >= SAMPLE_RATE) {
            await audioSource.add(sliceBuffer(mix.buffer, audioAt, due));
            audioAt = due;
          }
        }
        if (frame - lastReport >= Math.max(fps, frameCount / 20)) {
          lastReport = frame;
          onProgress(`making the video: ${Math.floor((frame / frameCount) * 100)}%`);
        }
      };
      for (let ci = 0; ci < clips.length; ci++) {
        const clip = clips[ci]!;
        const next = clips[ci + 1];
        const nextOverlapStart = next && next.overlap > 0 ? Math.round(next.offset * fps) : Number.POSITIVE_INFINITY;
        const nextTail = new Map<number, OffscreenCanvas>();
        const first = Math.round(clip.offset * fps);
        const last = Math.min(frameCount, Math.round((clip.offset + clip.length) * fps));
        const frameIndices = Array.from({ length: Math.max(0, last - first) }, (_, k) => first + k);
        const handleFrame = async (fi: number, picture: CanvasImageSource | null, sw: number, sh: number) => {
          const t = fi / fps;
          const rel = t - clip.offset;
          const progress = clip.length > 0 ? Math.max(0, Math.min(1, rel / clip.length)) : 0;
          const alpha = fadeAlpha(rel, clip.length, clip.spec.fadeIn, clip.spec.fadeOut);
          const under = pendingTail.get(fi);
          if (under && transitionScratch && transitionCtx) {
            pendingTail.delete(fi);
            const mixP = clip.overlap > 0 ? Math.max(0, Math.min(1, rel / clip.overlap)) : 1;
            if (picture) {
              drawClipFrame(transitionCtx, picture, sw, sh, width, height, clip.spec, progress, alpha, fit, bgColor, true);
            } else {
              transitionCtx.fillStyle = clip.spec.background?.trim() || bgColor;
              transitionCtx.fillRect(0, 0, width, height);
            }
            drawTransitionFrame(g, under, transitionScratch, width, height, clip.transition, mixP);
          } else if (picture) {
            drawClipFrame(g, picture, sw, sh, width, height, clip.spec, progress, alpha, fit, bgColor, true);
          } else {
            g.globalAlpha = 1;
            g.fillStyle = clip.spec.background?.trim() || bgColor;
            g.fillRect(0, 0, width, height);
          }
          if (fi >= nextOverlapStart) {
            const snap = new OffscreenCanvas(width, height);
            snap.getContext('2d')!.drawImage(canvas, 0, 0);
            nextTail.set(fi, snap);
          } else {
            await emitFrame(t);
          }
        };
        if (clip.image) {
          for (const fi of frameIndices) await handleFrame(fi, clip.image, clip.width, clip.height);
        } else {
          const sink = new CanvasSink(clip.video!, { poolSize: 2 });
          let previous: CanvasImageSource | null = null;
          const srcEps = 0.25 / (clip.fps || fps);
          const sampleTimes = frameIndices.map((fi) =>
            computeSourceSampleTime(fi / fps - clip.offset, {
              sourceStart: clip.sourceStart,
              sourceLength: clip.mediaLength,
              playedLength: clip.playedLength,
              holdStart: clip.holdStart,
              speed: clip.speed,
              reverse: clip.reverse,
              srcEps,
            }),
          );
          if (clip.reverse) {
            // Decode reversed clips in ascending 24-frame slices to keep decoder seeking bounded and memory low.
            const CHUNK = 24;
            for (let startIdx = 0; startIdx < frameIndices.length; startIdx += CHUNK) {
              const sliceIdx = frameIndices.slice(startIdx, startIdx + CHUNK);
              const sliceTimes = sampleTimes.slice(startIdx, startIdx + CHUNK);
              const ascPairs = sliceIdx.map((fi, k) => ({ fi, time: sliceTimes[k]! })).sort((a, b) => a.time - b.time);
              const decoded = new Map<number, OffscreenCanvas>();
              let k = 0;
              for await (const wrapped of sink.canvasesAtTimestamps(ascPairs.map((p) => p.time))) {
                const pair = ascPairs[k++]!;
                if (wrapped) {
                  const snap = new OffscreenCanvas(clip.width, clip.height);
                  snap.getContext('2d')!.drawImage(wrapped.canvas, 0, 0, clip.width, clip.height);
                  decoded.set(pair.fi, snap);
                }
              }
              for (const fi of sliceIdx) {
                const snap = decoded.get(fi);
                if (snap) previous = snap;
                await handleFrame(fi, previous, clip.width, clip.height);
              }
            }
          } else {
            let i = 0;
            for await (const wrapped of sink.canvasesAtTimestamps(sampleTimes)) {
              const fi = frameIndices[i++]!;
              if (wrapped) previous = wrapped.canvas;
              await handleFrame(fi, previous, clip.width, clip.height);
            }
          }
        }
        pendingTail = nextTail;
      }
      // Flush any unconsumed tail frames (defensive guard if rounding left one).
      for (const [fi, snap] of [...pendingTail.entries()].sort((a, b) => a[0] - b[0])) {
        g.globalAlpha = 1;
        g.drawImage(snap, 0, 0, width, height);
        await emitFrame(fi / fps);
      }
      if (audioSource && mix.buffer && audioAt < mix.buffer.length) await audioSource.add(sliceBuffer(mix.buffer, audioAt, mix.buffer.length));
      onProgress('finishing the file…');
      await output.finalize();
      return { bytes: new Uint8Array(target.buffer!), duration: round(frameCount / fps), width, height, fps, videoCodec, audioCodec: audioCodec ?? undefined, peak: mix.peak, limitedBy: mix.limitedBy, timeline, audioPlacements: mix.placements };
    } finally {
      for (const ro of resolvedOverlays) ro.bitmap?.close();
    }
  } finally {
    for (const c of clips) {
      c.input?.dispose();
      c.image?.close();
    }
  }
}

/** Cut a video at points (seconds): each part re-encoded, exact to the frame. */
export async function splitVideo(bytes: Uint8Array, name: string, points: number[], onProgress: (message: string) => void = () => {}): Promise<Array<{ bytes: Uint8Array; start: number; end: number; frames: number }>> {
  const info = await mediaInfo(bytes, name);
  if (info.kind !== 'video' || !info.duration) throw new EditError(`${name} is not a video`);
  const cuts = [...new Set(points.filter((p) => p > 0 && p < info.duration!).map((p) => round(p, 4)))].sort((a, b) => a - b);
  if (!cuts.length) throw new EditError(`no cut points inside the video (it is ${info.duration} s long)`);
  const bounds = [0, ...cuts, info.duration];
  const parts: Array<{ bytes: Uint8Array; start: number; end: number; frames: number }> = [];
  for (let i = 0; i < bounds.length - 1; i++) {
    onProgress(`cutting part ${i + 1} of ${bounds.length - 1}…`);
    const result = await compose({ clips: [{ bytes, name, start: bounds[i], end: bounds[i + 1] }], audio: [], output: extOf(name) === 'webm' ? 'webm' : 'mp4', fps: info.video?.fps ? Math.round(info.video.fps) : undefined });
    parts.push({ bytes: result.bytes, start: bounds[i], end: bounds[i + 1], frames: Math.round((bounds[i + 1] - bounds[i]) * (result.fps ?? 30)) });
  }
  return parts;
}
