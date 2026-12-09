/**
 * Image/video editing, inspection, lip-sync verification/repair, and persistent
 * JSON timeline project tools for the agent (`edit_image`, `inspect_video`,
 * `check_lipsync`, `apply_lipsync`, `video_project`).
 */
import { normalizePath, type Vfs } from '../vfs/vfs';
import type { FrameReview, ToolSpec, VideoReview } from './protocol';
import { applyNoSubtitleDefaults, defaultImageEditModel, defaultMediaModel, generateImage, generateVideo, mediaReady, type MediaFile, type MediaSettings } from './media';
import { voiceFor } from './voices';
import { contentHash, MAX_VIDEO_REDOS, readReviews, reviewOf, storyFolder, writeReviews, type FrameKind } from './review';
import {
  MAX_REVISION_BUDGET,
  buildAutoCaptionOverlays,
  checkShotCharacterReferences,
  clampBudget,
  createVideoProject,
  duplicateSceneEntry,
  exportProjectSubtitles,
  findSceneIndex,
  findShotDialogue,
  formatProjectSummary,
  moveSceneEntry,
  popProjectUndo,
  pushProjectUndo,
  readVideoProject,
  recordGeneratedClip,
  recordGeneratedImage,
  recordSceneCheck,
  renameSceneEntry,
  reorderScenes,
  resolveProjectPath,
  splitSceneEntry,
  swapSceneEntries,
  upsertAudioTrack,
  upsertOverlay,
  writeVideoProject,
  type ProjectAudioTrack,
  type ProjectOverlay,
  type ProjectScene,
  type ProjectTransition,
  type ProjectZoom,
  type VideoProject,
} from '../media/project';
import type { AudioSpec, ClipSpec, ComposeResult, OverlaySpec, TransitionKind } from '../media/edit';
import type {
  CreateCanvasSpec,
  FlipMode,
  ImageAdjust,
  ImageEditOps,
  ImageLayerSpec,
  PadSpec,
  RectInput,
  ResizeSpec,
  TextAnimation,
  TextOverlayStyle,
  TextPosition,
} from '../media/imageEdit';
import type { LipSyncReport, NormalizedRect, VideoInspectReport } from '../media/analyze';

const str = { type: 'string' };
const int = { type: 'integer' };
const numSchema = { type: 'number' };

const AUDIO_EXT_MIME: Record<string, string> = {
  wav: 'audio/wav',
  mp3: 'audio/mpeg',
  ogg: 'audio/ogg',
  opus: 'audio/opus',
  flac: 'audio/flac',
  m4a: 'audio/mp4',
  aac: 'audio/aac',
  webm: 'audio/webm',
};

const IMG_EXT_MIME: Record<string, string> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
  bmp: 'image/bmp',
  avif: 'image/avif',
};

function fileBytes(vfs: Vfs, rawPath: string): { path: string; bytes: Uint8Array } {
  const path = normalizePath(rawPath);
  if (vfs.stat(`/${path}`)?.type !== 'file') throw new Error(`/${path} does not exist`);
  return { path, bytes: vfs.readBytes(`/${path}`) };
}

function asMediaFile(vfs: Vfs, rawPath: string, kind: 'image' | 'audio'): MediaFile {
  const { path, bytes } = fileBytes(vfs, rawPath);
  const ext = path.split('.').pop()?.toLowerCase() ?? '';
  const map = kind === 'image' ? IMG_EXT_MIME : AUDIO_EXT_MIME;
  const mime = map[ext] ?? (kind === 'image' ? 'image/png' : 'audio/wav');
  return { bytes, mime, name: path.split('/').pop() ?? path };
}

function optStr(o: Record<string, unknown>, k: string): string | undefined {
  return typeof o[k] === 'string' && (o[k] as string).trim() ? (o[k] as string).trim() : undefined;
}

function optNum(o: Record<string, unknown>, k: string): number | undefined {
  const v = o[k];
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() && Number.isFinite(Number(v))) return Number(v);
  return undefined;
}

function parseRoi(raw: unknown): NormalizedRect | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const x = optNum(o, 'x');
  const y = optNum(o, 'y');
  const width = optNum(o, 'width');
  const height = optNum(o, 'height');
  if (x === undefined || y === undefined || width === undefined || height === undefined) return undefined;
  return { x, y, width, height };
}

function parsePeakWindow(raw: unknown): [number, number] | undefined {
  if (!Array.isArray(raw) || raw.length < 2) return undefined;
  const a = Number(raw[0]);
  const b = Number(raw[1]);
  if (!Number.isFinite(a) || !Number.isFinite(b) || b <= a) return undefined;
  return [Math.max(0, a), b];
}

function parseSoundtrackMode(v: unknown): 'frozen' | 'inpaint' | 'guide' | undefined {
  return v === 'frozen' || v === 'inpaint' || v === 'guide' ? v : undefined;
}

export const TRANSITION_VALUES: readonly TransitionKind[] = [
  'cut',
  'crossfade',
  'fade_black',
  'fade_white',
  'wipe_left',
  'wipe_right',
  'slide_left',
  'slide_right',
  'zoom_in',
];

const TEXT_POSITIONS = new Set<TextPosition>([
  'top',
  'center',
  'bottom',
  'lower_third',
  'top_left',
  'top_right',
  'bottom_left',
  'bottom_right',
]);

const TEXT_ANIMS = new Set<TextAnimation>(['none', 'pop', 'slide_up', 'typewriter']);
const LAYER_ANCHORS = new Set(['top_left', 'center', 'top_right', 'bottom_left', 'bottom_right']);

export function parseTransition(v: unknown): ProjectTransition | undefined {
  return typeof v === 'string' && (TRANSITION_VALUES as readonly string[]).includes(v) ? (v as ProjectTransition) : undefined;
}

export function parseFlip(v: unknown): FlipMode | undefined {
  return v === 'horizontal' || v === 'vertical' || v === 'both' ? v : undefined;
}

export function parseRectInput(raw: unknown): RectInput | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const x = optNum(o, 'x');
  const y = optNum(o, 'y');
  const width = optNum(o, 'width');
  const height = optNum(o, 'height');
  if (x === undefined || y === undefined || width === undefined || height === undefined) return undefined;
  return { x, y, width, height, ...(typeof o.normalized === 'boolean' ? { normalized: o.normalized } : {}) };
}

export function parseZoom(raw: unknown): ProjectZoom | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const start = optNum(o, 'start');
  const end = optNum(o, 'end');
  const fromX = optNum(o, 'from_x') ?? optNum(o, 'fromX');
  const fromY = optNum(o, 'from_y') ?? optNum(o, 'fromY');
  const toX = optNum(o, 'to_x') ?? optNum(o, 'toX');
  const toY = optNum(o, 'to_y') ?? optNum(o, 'toY');
  if (start === undefined && end === undefined && fromX === undefined && fromY === undefined && toX === undefined && toY === undefined) {
    return undefined;
  }
  return { start, end, fromX, fromY, toX, toY };
}

export function parseImageAdjust(raw: unknown): ImageAdjust | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const unitBool = (k: string): number | boolean | undefined =>
    typeof o[k] === 'boolean' ? (o[k] as boolean) : optNum(o, k);
  const out: ImageAdjust = {
    brightness: optNum(o, 'brightness'),
    contrast: optNum(o, 'contrast'),
    saturation: optNum(o, 'saturation'),
    hue: optNum(o, 'hue'),
    blur: optNum(o, 'blur'),
    grayscale: unitBool('grayscale'),
    sepia: unitBool('sepia'),
    invert: unitBool('invert'),
    opacity: optNum(o, 'opacity'),
    vignette: optNum(o, 'vignette'),
  };
  return Object.values(out).some((v) => v !== undefined) ? out : undefined;
}

export function parseTextOverlayStyle(raw: Record<string, unknown>): TextOverlayStyle | undefined {
  const text = typeof raw.text === 'string' ? raw.text : undefined;
  if (!text || !text.trim()) return undefined;
  const posRaw = optStr(raw, 'position') as TextPosition | undefined;
  const animRaw = optStr(raw, 'animation') as TextAnimation | undefined;
  const alignRaw = optStr(raw, 'align');
  return {
    text,
    position: posRaw && TEXT_POSITIONS.has(posRaw) ? posRaw : undefined,
    x: optNum(raw, 'x'),
    y: optNum(raw, 'y'),
    normalized: typeof raw.normalized === 'boolean' ? raw.normalized : undefined,
    size: optNum(raw, 'size'),
    font: optStr(raw, 'font'),
    bold: typeof raw.bold === 'boolean' ? raw.bold : undefined,
    italic: typeof raw.italic === 'boolean' ? raw.italic : undefined,
    color: optStr(raw, 'color'),
    strokeColor: optStr(raw, 'stroke_color') ?? optStr(raw, 'strokeColor'),
    strokeWidth: optNum(raw, 'stroke_width') ?? optNum(raw, 'strokeWidth'),
    background: optStr(raw, 'background'),
    padding: optNum(raw, 'padding'),
    radius: optNum(raw, 'radius'),
    align: alignRaw === 'left' || alignRaw === 'center' || alignRaw === 'right' ? alignRaw : undefined,
    maxWidth: optNum(raw, 'max_width') ?? optNum(raw, 'maxWidth'),
    shadow: typeof raw.shadow === 'boolean' ? raw.shadow : undefined,
    opacity: optNum(raw, 'opacity'),
    lineHeight: optNum(raw, 'line_height') ?? optNum(raw, 'lineHeight'),
    animation: animRaw && TEXT_ANIMS.has(animRaw) ? animRaw : undefined,
  };
}

/** Parse one overlay item from `media_compose` input into an `OverlaySpec`. */
export function parseComposeOverlay(vfs: Vfs, raw: Record<string, unknown>): OverlaySpec | null {
  const timing = {
    id: optStr(raw, 'id'),
    start: optNum(raw, 'start'),
    end: optNum(raw, 'end'),
    duration: optNum(raw, 'duration'),
    atClip: typeof raw.at_clip === 'number' ? raw.at_clip : optStr(raw, 'at_clip'),
    anchor: raw.anchor === 'end' ? ('end' as const) : raw.anchor === 'start' ? ('start' as const) : undefined,
    offset: optNum(raw, 'offset'),
    fadeIn: optNum(raw, 'fade_in') ?? optNum(raw, 'fadeIn'),
    fadeOut: optNum(raw, 'fade_out') ?? optNum(raw, 'fadeOut'),
    opacity: optNum(raw, 'opacity'),
  };
  const imgPath = optStr(raw, 'image_path') ?? optStr(raw, 'path');
  const isImage = raw.kind === 'image' || (!raw.text && !!imgPath);
  if (isImage) {
    if (!imgPath) throw new Error('image overlay requires path / image_path');
    const loaded = fileBytes(vfs, imgPath);
    const la = optStr(raw, 'layer_anchor') ?? optStr(raw, 'image_anchor');
    return {
      kind: 'image',
      ...timing,
      bytes: loaded.bytes,
      name: loaded.path,
      x: optNum(raw, 'x'),
      y: optNum(raw, 'y'),
      width: optNum(raw, 'width'),
      height: optNum(raw, 'height'),
      normalized: typeof raw.normalized === 'boolean' ? raw.normalized : undefined,
      layerAnchor: la && LAYER_ANCHORS.has(la) ? (la as 'top_left' | 'center' | 'top_right' | 'bottom_left' | 'bottom_right') : undefined,
      rotate: optNum(raw, 'rotate'),
      flip: parseFlip(raw.flip),
      radius: optNum(raw, 'radius'),
    };
  }
  const style = parseTextOverlayStyle(raw);
  if (!style) return null;
  return { kind: 'text', ...style, ...timing };
}

function parseCreateSpec(raw: unknown): CreateCanvasSpec | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const width = optNum(o, 'width');
  const height = optNum(o, 'height');
  if (!width || !height) throw new Error('create requires positive width and height');
  let gradient: CreateCanvasSpec['gradient'];
  if (o.gradient && typeof o.gradient === 'object' && !Array.isArray(o.gradient)) {
    const gr = o.gradient as Record<string, unknown>;
    const from = optStr(gr, 'from');
    const to = optStr(gr, 'to');
    if (from && to) gradient = { from, to, angle: optNum(gr, 'angle') };
  }
  return { width, height, background: optStr(o, 'background'), gradient };
}

function parseResizeSpec(raw: unknown): ResizeSpec | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const width = optNum(o, 'width');
  const height = optNum(o, 'height');
  const maxSide = optNum(o, 'max_side') ?? optNum(o, 'maxSide');
  const scale = optNum(o, 'scale');
  if (width === undefined && height === undefined && maxSide === undefined && scale === undefined) return undefined;
  const fit = o.fit === 'cover' || o.fit === 'fill' || o.fit === 'contain' ? o.fit : undefined;
  return { width, height, maxSide, scale, fit, background: optStr(o, 'background') };
}

function parsePadSpec(raw: unknown): PadSpec | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const o = raw as Record<string, unknown>;
  const aspect = typeof o.aspect === 'number' ? o.aspect : optStr(o, 'aspect');
  const top = optNum(o, 'top');
  const right = optNum(o, 'right');
  const bottom = optNum(o, 'bottom');
  const left = optNum(o, 'left');
  if (aspect === undefined && top === undefined && right === undefined && bottom === undefined && left === undefined) return undefined;
  return { top, right, bottom, left, aspect, color: optStr(o, 'color') };
}

function parsePixelEditOps(vfs: Vfs, input: Record<string, unknown>, outExt: string): { ops: ImageEditOps; hasOps: boolean } {
  const create = parseCreateSpec(input.create);
  const crop = parseRectInput(input.crop);
  const rotate = optNum(input, 'rotate');
  const flip = parseFlip(input.flip);
  const resize = parseResizeSpec(input.resize);
  const pad = parsePadSpec(input.pad);
  const adjust = parseImageAdjust(input.adjust);
  const roundCorners = optNum(input, 'round_corners');
  const layers: ImageLayerSpec[] = [];
  if (Array.isArray(input.layers)) {
    for (const item of input.layers) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const o = item as Record<string, unknown>;
      const lp = optStr(o, 'path');
      if (!lp) throw new Error('each item in layers requires path');
      const mf = asMediaFile(vfs, lp, 'image');
      const anchorRaw = optStr(o, 'anchor');
      layers.push({
        bytes: mf.bytes,
        mime: mf.mime,
        x: optNum(o, 'x'),
        y: optNum(o, 'y'),
        width: optNum(o, 'width'),
        height: optNum(o, 'height'),
        normalized: typeof o.normalized === 'boolean' ? o.normalized : undefined,
        anchor: anchorRaw && LAYER_ANCHORS.has(anchorRaw) ? (anchorRaw as ImageLayerSpec['anchor']) : undefined,
        opacity: optNum(o, 'opacity'),
        rotate: optNum(o, 'rotate'),
        flip: parseFlip(o.flip),
        blend: optStr(o, 'blend') as GlobalCompositeOperation | undefined,
        radius: optNum(o, 'radius'),
      });
    }
  }
  const texts: TextOverlayStyle[] = [];
  if (Array.isArray(input.texts)) {
    for (const item of input.texts) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const parsed = parseTextOverlayStyle(item as Record<string, unknown>);
      if (parsed) texts.push(parsed);
    }
  }
  const format: 'png' | 'jpeg' | 'webp' =
    outExt === 'jpg' || outExt === 'jpeg' ? 'jpeg' : outExt === 'webp' ? 'webp' : 'png';
  const quality = optNum(input, 'quality');
  const hasOps = Boolean(
    create ||
    crop ||
    (rotate !== undefined && rotate % 360 !== 0) ||
    flip ||
    resize ||
    pad ||
    adjust ||
    (roundCorners !== undefined && roundCorners > 0) ||
    layers.length ||
    texts.length ||
    quality !== undefined,
  );
  return {
    ops: {
      create,
      crop,
      rotate,
      rotateBackground: optStr(input, 'rotate_background'),
      flip,
      resize,
      pad,
      adjust,
      roundCorners,
      layers: layers.length ? layers : undefined,
      texts: texts.length ? texts : undefined,
      format,
      quality,
    },
    hasOps,
  };
}

/** Shared executor for AI semantic and/or deterministic Canvas2D image edits. */
async function executeImageEdit(
  vfs: Vfs,
  input: Record<string, unknown>,
  ctx: VideoToolRunnerCtx,
  overrideSource?: { bytes: Uint8Array; mime: string; name: string; pathLabel: string },
  defaultOutPath?: string,
  reviewOpts?: { skipAutoReview?: boolean; kind?: FrameKind; shot?: string; recreate?: boolean },
): Promise<{ outPath: string; bytes: Uint8Array; summary: string; modelUsed?: string }> {
  const rawSrc = optStr(input, 'path');
  const prompt = optStr(input, 'prompt');
  const recreate = reviewOpts?.recreate === true;
  const createGiven = input.create && typeof input.create === 'object' && !Array.isArray(input.create);
  if (!recreate && !overrideSource && !rawSrc && !createGiven) {
    throw new Error('edit_image requires `path` (source image) or `create: { width, height }`');
  }
  const rawOut = optStr(input, 'output') ?? defaultOutPath ?? rawSrc;
  if (!rawOut) throw new Error('edit_image requires `output` when creating a new canvas with `create`');
  let outPath = normalizePath(rawOut);
  if (!/\.(png|jpe?g|webp)$/i.test(outPath)) outPath = `${outPath.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`;
  const outExt = outPath.split('.').pop()?.toLowerCase() ?? 'png';

  const { ops, hasOps } = parsePixelEditOps(vfs, input, outExt);
  if (recreate && !prompt) {
    throw new Error('recreate: true requires `prompt` describing the fresh frame to generate');
  }
  if (!recreate && !prompt && !hasOps) {
    // Allow format conversion when output extension differs from source extension.
    const srcExt = rawSrc ? normalizePath(rawSrc).split('.').pop()?.toLowerCase() : '';
    if (!rawSrc || srcExt === outExt) {
      throw new Error('give `prompt` (AI edit) and/or at least one image edit (`create`, `crop`, `rotate`, `flip`, `resize`, `pad`, `adjust`, `layers`, `texts`, `round_corners`, or a different output format)');
    }
  }

  let working: { bytes: Uint8Array; mime: string; name: string } | null = recreate
    ? null
    : overrideSource
      ? { bytes: overrideSource.bytes, mime: overrideSource.mime, name: overrideSource.name }
      : rawSrc
        ? asMediaFile(vfs, rawSrc, 'image')
        : null;
  const steps: string[] = [];
  let modelUsed: string | undefined;
  let usedRefPaths: string[] = [];

  if (prompt) {
    const media = ctx.media?.();
    if (!media || !mediaReady(media).image) {
      throw new Error('AI image editing requires an image service configured in Settings');
    }
    if (!recreate && !working) {
      throw new Error('AI image editing (`prompt`) requires a source image `path`');
    }
    const extraRefPaths = (Array.isArray(input.reference_images) ? input.reference_images : [])
      .map((r) => normalizePath(String(r)))
      .filter((p) => p && (recreate || !rawSrc || p.toLowerCase() !== normalizePath(rawSrc).toLowerCase()));
    const isEdit = !recreate || extraRefPaths.length > 0;
    const editDefault = defaultImageEditModel(media);
    const rawModel = optStr(input, 'model');
    const requestedModel = rawModel && !/^(default|auto)$/i.test(rawModel) ? rawModel : undefined;
    const model = requestedModel ?? (isEdit ? (editDefault ?? defaultMediaModel(media, 'image')) : defaultMediaModel(media, 'image'));
    const modelInfo = media.imageModels.find((m) => m.id === model);
    if (isEdit && modelInfo?.edits === false) {
      const hint = editDefault && editDefault !== modelInfo.id ? ` — omit \`model\` to use your image editing default (${editDefault})` : '';
      throw new Error(`${modelInfo.id} does not support image editing${hint}`);
    }
    if (recreate) {
      const storyDir = storyFolder(vfs, outPath);
      const editCapableInfo = modelInfo?.edits === true
        ? modelInfo
        : (!requestedModel && editDefault ? media.imageModels.find((m) => m.id === editDefault && m.edits === true) : undefined);
      if (storyDir !== null && editCapableInfo) {
        const existingRevs = vfs.exists('/.oaiy/reviews.json') ? readReviews(vfs) : {};
        const reviewKinds = Object.fromEntries(Object.entries(existingRevs).map(([k, v]) => [k, v.kind]));
        const check = checkShotCharacterReferences(vfs, {
          storyDir,
          path: outPath,
          kind: reviewOpts?.kind,
          shot: reviewOpts?.shot,
          prompt,
          referencePaths: extraRefPaths,
          maxReferences: editCapableInfo.maxReferences,
          reviewKinds,
        });
        if (check.error) throw new Error(check.error);
      }
    }
    const refs: MediaFile[] = recreate
      ? extraRefPaths.map((p) => asMediaFile(vfs, p, 'image'))
      : [working!, ...extraRefPaths.map((p) => asMediaFile(vfs, p, 'image'))];
    usedRefPaths = recreate ? extraRefPaths : [...(rawSrc ? [normalizePath(rawSrc)] : []), ...extraRefPaths];
    if (modelInfo?.maxReferences !== undefined && refs.length > modelInfo.maxReferences) {
      throw new Error(`${modelInfo.id} accepts at most ${modelInfo.maxReferences} reference image${modelInfo.maxReferences === 1 ? '' : 's'} (got ${refs.length})`);
    }
    const rawSize = optStr(input, 'size')?.replace(/\s*[×xX]\s*/g, 'x').replace(/\s*px$/i, '');
    ctx.progress?.(
      recreate
        ? `recreating /${outPath} with ${model ?? 'default model'}…`
        : `editing ${overrideSource?.pathLabel ?? `/${normalizePath(rawSrc!)}`} with ${model ?? 'default edit model'}…`,
    );
    const res = await generateImage(media, {
      prompt,
      model,
      size: rawSize,
      n: 1,
      seed: optNum(input, 'seed'),
      references: refs,
      release: input.release === true ? true : undefined,
    }, ctx.signal);
    const outBytes = res.images[0];
    if (!outBytes?.length) throw new Error('image model returned no image');
    working = { bytes: outBytes, mime: 'image/png', name: outPath.split('/').pop() ?? 'edited.png' };
    modelUsed = res.model;
    steps.push(
      recreate
        ? `recreated (${res.model}${extraRefPaths.length ? ` + ${extraRefPaths.length} ref${extraRefPaths.length === 1 ? '' : 's'}` : ''})`
        : `AI edit (${res.model}${extraRefPaths.length ? ` + ${extraRefPaths.length} ref${extraRefPaths.length === 1 ? '' : 's'}` : ''})`,
    );
  }

  let width: number | undefined;
  let height: number | undefined;
  const needFormatConvert = Boolean(working && !hasOps && ((outExt === 'jpg' || outExt === 'jpeg') && working.mime !== 'image/jpeg' || outExt === 'webp' && working.mime !== 'image/webp' || outExt === 'png' && working.mime !== 'image/png'));
  if (hasOps || needFormatConvert) {
    const imgEdit = await import('../media/imageEdit');
    ctx.progress?.(`applying image edits -> /${outPath}…`);
    const edited = await imgEdit.applyImageEdits(working, ops);
    working = {
      bytes: edited.bytes,
      mime: edited.format === 'jpeg' ? 'image/jpeg' : edited.format === 'webp' ? 'image/webp' : 'image/png',
      name: outPath.split('/').pop() ?? 'edited.png',
    };
    width = edited.width;
    height = edited.height;
    if (edited.applied.length) steps.push(...edited.applied);
    else if (needFormatConvert) steps.push(`convert to ${edited.format}`);
  }

  if (!working) throw new Error('no image output produced');
  vfs.writeFile(`/${outPath}`, working.bytes, { parents: true });
  ctx.outFiles.push(outPath);

  // Refresh review entry hash (and queue auto-review for scripted-video frames, unless pure title card or skipped for immediate clip regen).
  const story = storyFolder(vfs, outPath);
  const isCardCanvas = Boolean(createGiven && !rawSrc && !overrideSource && !recreate);
  if (story !== null && !isCardCanvas) {
    const reviews = vfs.exists('/.oaiy/reviews.json') ? readReviews(vfs) : {};
    const existing = reviews[outPath]?.media !== 'video' ? reviews[outPath] : undefined;
    if (existing || reviewOpts?.kind || prompt) {
      const fix = existing?.verdict === 'redo' ? existing.notes : existing?.verdict === 'waiting' ? existing.fix : undefined;
      const kind = reviewOpts?.kind ?? existing?.kind;
      const shot = reviewOpts?.shot ?? existing?.shot;
      const scene = existing?.scene;
      const references = usedRefPaths.length ? usedRefPaths : (existing?.references ?? []);
      const verdict = reviewOpts?.skipAutoReview ? 'pass' : 'waiting';
      reviews[outPath] = {
        ...(existing ?? { redos: 0 }),
        hash: contentHash(working.bytes),
        verdict,
        kind,
        shot,
        scene,
        references,
        ...(fix ? { fix } : {}),
      };
      writeReviews(vfs, reviews);
      if (!reviewOpts?.skipAutoReview && ctx.images !== false && ctx.outReview) {
        ctx.outReview.push({
          path: outPath,
          kind,
          shot,
          scene,
          references,
          story,
          ...(fix ? { fix } : {}),
        });
      }
    }
  }
  recordGeneratedImage(vfs, { path: outPath, kind: reviewOpts?.kind, shot: reviewOpts?.shot, prompt });

  const dims = width && height ? `${width}×${height} px, ` : '';
  const summary = `Saved /${outPath} (${dims}${(working.bytes.byteLength / 1024).toFixed(0)} KB; ${steps.join(' → ')}). Shown to the user in the chat.`;
  return { outPath, bytes: working.bytes, summary, modelUsed };
}

export const VIDEO_EDIT_TOOL_NAMES = [
  'edit_image',
  'inspect_video',
  'check_lipsync',
  'apply_lipsync',
  'video_project',
] as const;

export const VIDEO_TOOL_SPECS: ToolSpec[] = [
  {
    name: 'edit_image',
    description:
      'Edit an existing image or build a title/end card: AI semantic edit via `prompt` (omit `model` for edit default; optional `reference_images`) and/or instant Canvas pixel edits (`create`, `crop`, `rotate`, `flip`, `resize`, `pad`, `adjust`, `layers`, `texts`, `round_corners`). `output` defaults to `path`.',
    parameters: {
      type: 'object',
      properties: {
        path: { ...str, description: 'Source image path (omit only with `create`).' },
        output: { ...str, description: 'Output .png/.jpg/.webp path (defaults to `path`).' },
        prompt: { ...str, description: 'AI semantic edit instruction (omit `model` for edit default).' },
        reference_images: { type: 'array', items: str, description: 'Extra reference images for AI edit.' },
        model: { ...str, description: 'Optional editing model override (omit to use default).' },
        size: { ...str, description: 'WIDTHxHEIGHT for AI edit.' },
        seed: int,
        release: { type: 'boolean', description: 'Unload image worker after AI edit.' },
        create: { type: 'object', description: 'New canvas: {width, height, background?, gradient?:{from,to,angle?}}.' },
        crop: { type: 'object', description: '{x, y, width, height, normalized?}.' },
        rotate: { ...numSchema, description: 'Clockwise degrees.' },
        rotate_background: str,
        flip: { type: 'string', enum: ['horizontal', 'vertical', 'both'] },
        resize: { type: 'object', description: '{width?, height?, max_side?, scale?, fit?:contain|cover|fill, background?}.' },
        pad: { type: 'object', description: '{top?, right?, bottom?, left?, aspect?:"16:9", color?}.' },
        adjust: { type: 'object', description: '{brightness?, contrast?, saturation?, hue?, blur?, grayscale?, sepia?, invert?, opacity?, vignette?}.' },
        round_corners: numSchema,
        layers: {
          type: 'array',
          description: 'Composite image layers: {path, x?, y?, width?, height?, normalized?, anchor?, opacity?, rotate?, flip?, blend?, radius?}.',
          items: { type: 'object', required: ['path'], properties: { path: str } },
        },
        texts: {
          type: 'array',
          description: 'Text overlays: {text, position?:top|center|bottom|lower_third|..., x?, y?, size?, font?, bold?, color?, stroke_color?, background?, padding?, align?, shadow?}.',
          items: { type: 'object', required: ['text'], properties: { text: str } },
        },
        quality: { ...numSchema, minimum: 0.1, maximum: 1 },
      },
    },
  },
  {
    name: 'inspect_video',
    description:
      'Analyze a video programmatically (works on text-only models): duration, scene cuts, motion/action peaks (timestamps for SFX), freezes, warp spikes, audio speech spans/cutoff, and optional contact sheet (`sheet: true`).',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        sample_fps: { ...numSchema, minimum: 2, maximum: 12 },
        sheet: { type: 'boolean', description: 'Save labelled contact-sheet PNG.' },
        frames: { ...int, minimum: 3, maximum: 24 },
      },
    },
  },
  {
    name: 'check_lipsync',
    description:
      'Measure mouth movement vs dialogue audio (`good|weak|delayed|voice_over|truncated|no_speech`, 0–100 score, lag seconds, fix hint). Works on text-only models.',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        audio: { ...str, description: 'Optional external dialogue audio.' },
        roi: { type: 'object', description: 'Normalized mouth box {x,y,width,height} in 0..1.' },
        sample_fps: { ...numSchema, minimum: 6, maximum: 16 },
      },
    },
  },
  {
    name: 'apply_lipsync',
    description:
      'Re-sync lip movements on a talking clip keeping its exact dialogue audio (embedded or `audio`), auto-sizing duration, regenerating the clip, and updating `project.json`.',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        output: str,
        audio: str,
        transcript: { ...str, description: 'Exact spoken words for `<d>...</d>`.' },
        start_image: str,
        prompt: { ...str, description: 'Motion/expression (speaking FIRST!).' },
        audio_offset: { ...numSchema, minimum: 0, maximum: 15 },
        soundtrack_mode: { type: 'string', enum: ['frozen', 'inpaint', 'guide'] },
        seed: int,
        model: str,
        project: str,
        scene_id: str,
      },
    },
  },
  {
    name: 'video_project',
    description:
      'Manage a persistent `project.json` video timeline with full surgical control at any stage and rolling `undo`: `init`/`status`/`update_meta`, `edit_scene_frame` (edit or `recreate: true` a scene image + optional `regenerate: true`), `regenerate_scene`, `replace_scene`, `edit_timeline` (trim/speed/reverse/crop/zoom/adjust/transitions/reorder/split/insert/remove), `edit_audio` (peak-synced SFX/music), `edit_overlay` (text/image overlays; add captions ONLY if user explicitly requests subtitles), `export_subtitles`, `undo`, `render_preview`, `render`.',
    parameters: {
      type: 'object',
      required: ['action', 'project'],
      properties: {
        action: {
          type: 'string',
          enum: [
            'init',
            'status',
            'update_meta',
            'replace_scene',
            'edit_scene_frame',
            'regenerate_scene',
            'edit_timeline',
            'edit_audio',
            'edit_overlay',
            'export_subtitles',
            'undo',
            'render_preview',
            'render',
          ],
        },
        project: { ...str, description: 'Project folder or project.json path.' },
        title: str,
        premise: str,
        style: str,
        script: str,
        fps: int,
        width: int,
        height: int,
        background: str,
        revision_budget: { ...int, minimum: 1, maximum: MAX_REVISION_BUDGET },
        output: str,
        preview_path: str,
        scene_id: { type: ['string', 'integer'], description: 'Scene id, shot, clip path, or 0-based index.' },
        target_scene_id: { type: ['string', 'integer'] },
        new_id: str,
        clip_path: str,
        start_image: str,
        end_image: str,
        reference_images: { type: 'array', items: str },
        recreate: { type: 'boolean', description: 'For edit_scene_frame: generate a fresh frame from prompt + reference_images instead of editing the existing frame.' },
        from_clip: { type: 'boolean', description: 'Extract frame from clip at `at`s.' },
        target: { type: 'string', enum: ['start', 'end'] },
        regenerate: { type: 'boolean', description: 'Regenerate scene clip after frame edit/recreate.' },
        video_prompt: str,
        prompt: str,
        model: str,
        video_model: str,
        size: str,
        seed: int,
        seconds: numSchema,
        audio: { type: 'boolean' },
        audio_offset: { ...numSchema, minimum: 0, maximum: 15 },
        soundtrack_mode: { type: 'string', enum: ['frozen', 'inpaint', 'guide'] },
        say: str,
        voice: str,
        voice_description: str,
        dialogue_audio: str,
        force: { type: 'boolean' },
        op: {
          type: 'string',
          enum: ['update', 'reorder', 'move', 'swap', 'duplicate', 'rename', 'split', 'insert', 'remove', 'enable', 'disable', 'batch', 'upsert', 'clear', 'auto_captions'],
        },
        edits: { type: 'array', items: { type: 'object' }, description: 'Atomic edit_timeline batch ops.' },
        order: { type: 'array', items: str },
        split_at: numSchema,
        index: int,
        kind: { type: 'string', enum: ['video', 'image', 'dialogue', 'music', 'sfx', 'ambience', 'text'] },
        disabled: { type: 'boolean' },
        trim_start: { type: ['number', 'null'] },
        trim_end: { type: ['number', 'null'] },
        hold_start: numSchema,
        hold_end: numSchema,
        speed: { ...numSchema, minimum: 0.25, maximum: 4 },
        reverse: { type: 'boolean' },
        crop: { type: ['object', 'null'], description: '{x,y,width,height,normalized?} or null.' },
        zoom: { type: ['object', 'null'], description: '{start,end,from_x?,from_y?,to_x?,to_y?} or null.' },
        rotate: numSchema,
        flip: { type: 'string', enum: ['horizontal', 'vertical', 'both'] },
        adjust: { type: ['object', 'null'], description: '{brightness?,contrast?,saturation?,hue?,blur?,grayscale?,sepia?,invert?,opacity?,vignette?} or null.' },
        resize: { type: 'object' },
        pad: { type: 'object' },
        layers: { type: 'array', items: { type: 'object' } },
        texts: { type: 'array', items: { type: 'object' } },
        fade_in: numSchema,
        fade_out: numSchema,
        volume: numSchema,
        mute: { type: 'boolean' },
        muted: { type: 'boolean' },
        pan: { ...numSchema, minimum: -1, maximum: 1 },
        transition: { type: 'string', enum: [...TRANSITION_VALUES] },
        transition_duration: numSchema,
        track_id: str,
        track_path: str,
        remove: { type: 'boolean' },
        at: numSchema,
        at_clip: { type: ['string', 'integer'] },
        anchor: { type: 'string', enum: ['start', 'end', 'motion_peak'] },
        offset: numSchema,
        peak_window: { type: 'array', items: numSchema },
        align_peak: { type: 'boolean', description: 'Align SFX hit to anchor.' },
        start: numSchema,
        end: numSchema,
        duration: numSchema,
        loop: { type: 'boolean' },
        until: numSchema,
        duck: numSchema,
        overlay_id: str,
        text: str,
        image_path: str,
        position: { type: 'string', enum: ['top', 'center', 'bottom', 'lower_third', 'top_left', 'top_right', 'bottom_left', 'bottom_right'] },
        x: numSchema,
        y: numSchema,
        normalized: { type: 'boolean' },
        layer_anchor: { type: 'string', enum: ['top_left', 'center', 'top_right', 'bottom_left', 'bottom_right'] },
        font: str,
        bold: { type: 'boolean' },
        italic: { type: 'boolean' },
        color: str,
        stroke_color: str,
        stroke_width: numSchema,
        padding: numSchema,
        radius: numSchema,
        align: { type: 'string', enum: ['left', 'center', 'right'] },
        max_width: numSchema,
        shadow: { type: 'boolean' },
        opacity: numSchema,
        animation: { type: 'string', enum: ['none', 'pop', 'slide_up', 'typewriter'] },
        format: { type: 'string', enum: ['srt', 'vtt'] },
        from_dialogue: { type: 'boolean' },
        keep_clip_audio: { type: 'boolean' },
        master_volume: numSchema,
        fit: { type: 'string', enum: ['contain', 'cover'] },
        characters: { type: 'array', items: { type: 'object' } },
        props: { type: 'array', items: { type: 'object' } },
        scenes: { type: 'array', items: { type: 'object' } },
        audio_tracks: { type: 'array', items: { type: 'object' } },
        overlays: { type: 'array', items: { type: 'object' } },
      },
    },
  },
];

/**
 * Rich, action-grouped usage recipes returned ONLY on demand by `find_tools`
 * (zero upfront token cost in the system prompt or listed tool definitions).
 */
export const VIDEO_TOOL_RECIPES: Record<string, string> = {
  video_project: [
    'Action recipes (always pass `project` = folder or project.json):',
    '- `init`: `{action:"init", project:"video/NAME"}` (auto-imports `script.md`). `status` inspects current scenes/audio/overlays. `undo` reverts last timeline change.',
    '- `edit_scene_frame`: edit OR recreate a scene image at any stage, optionally re-animating it right away:',
    '  • Edit existing frame: `{action:"edit_scene_frame", project, scene_id:"shot2", prompt:"...", reference_images?:[...], regenerate?:true}` (also accepts `crop`/`adjust`/`texts` pixel ops, `target:"start"|"end"`, `from_clip:true`, `video_prompt`).',
    '  • Recreate fresh frame from scratch: `{action:"edit_scene_frame", project, scene_id:"shot2", recreate:true, prompt:"...", reference_images:[".../scene1-bg.png",".../char-ref.png"], regenerate?:true}`.',
    '- `regenerate_scene`: `{action:"regenerate_scene", project, scene_id:"shot2", prompt?:"...", start_image?, end_image?, seed?, say?, voice?, audio_offset?, force?}` (keeps dialogue & updates `project.json`).',
    '- `replace_scene`: swap `clip_path`/`start_image`/`end_image`/`prompt`/`say`/`voice` on a scene without regenerating.',
    '- `edit_timeline`: `{action:"edit_timeline", project, op:"update|reorder|move|swap|duplicate|rename|split|insert|remove|enable|disable|batch", scene_id?, trim_start?, trim_end?, hold_start?, hold_end?, speed?, reverse?, crop?, zoom?, rotate?, flip?, adjust?, transition?, transition_duration?, mute?, volume?}`.',
    '- `edit_audio`: `{action:"edit_audio", project, track_id, track_path, kind:"sfx|music|ambience|dialogue", at_clip?:"shot7", anchor?:"motion_peak"|"start"|"end", align_peak?:true, offset?, volume?, pan?, speed?, reverse?, loop?, duck?, muted?, op?:"remove"|"clear"}`.',
    '- `edit_overlay`: `{action:"edit_overlay", project, op:"upsert|auto_captions|remove|clear", overlay_id?, text?, image_path?, at_clip?, position?, animation?}` (ONLY add subtitles/`auto_captions` when the user explicitly requests subtitles or captions!). `export_subtitles`: `{action:"export_subtitles", project, format:"srt"|"vtt", from_dialogue?:true}`.',
    '- `render_preview` (fast 480p 12fps check) / `render` (full resolution final MP4).',
  ].join('\n'),
  edit_image: [
    'Common recipes (`output` defaults to overwriting `path`; omit `model` to use the image editing default):',
    '- Clean up / remove unwanted objects before animating: `{path:"frames/shot2-start.png", prompt:"Remove the stray extra mug and background clutter on the right, keep the characters and kitchen identical"}`.',
    '- Semantic AI fix: `{path:"frames/shot2-start.png", prompt:"Fix the coffee mug to blue ceramic, keep everything else identical", reference_images?:["refs/char-ref.png"]}`.',
    '- Instant pixel edit: `{path:"...", crop:{x,y,width,height,normalized:true}, resize:{width:1024,height:576,fit:"cover"}, adjust:{brightness:1.05,contrast:1.1}, flip:"horizontal"}`.',
    '- Crisp title/end card: `{create:{width:1024,height:576,background:"#101828"}, output:"frames/title.png", texts:[{text:"TITLE", position:"center", size:72, bold:true, color:"#fff"}]}`.',
  ].join('\n'),
  generate_image: [
    'Video-project build order & consistency recipes (omit `model` to auto-route T2I vs editing defaults):',
    '- (a) Character refs (person, animal, OR sentient object like a talking fridge): `{path:".../refs/name-ref.png", frame:"character", prompt:"Full length/whole character with generous white margin, neutral expression, pure solid white #FFFFFF background, no scenery. <Style>"}`. Every character ref is reviewed right after creation — recreate at the same path with `generate_image` (clearer prompt/new seed) or refine with `edit_image` if anything is off!',
    '- (b) Scene backgrounds: `{path:".../frames/scene1-bg.png", frame:"background", scene:"1", prompt:"Empty room... <Style>"}`. For a fixture-character (e.g. a talking fridge in a kitchen), EITHER pass its ref in `reference_images` so the exact same item is built in, OR leave its spot empty ("empty corner, no fridge") so the background never invents a different one.',
    '- (c) Concept storyboard FIRST (map out all motions, angles & stages up front — ALWAYS pass `reference_images` with scene background + visible character refs so concepts match your actual characters & room; NOT animated directly!): `{path:".../storyboard/shot1-concept.png", frame:"storyboard", shot:"1", reference_images:[".../frames/scene1-bg.png",".../refs/char-ref.png"], prompt:"Storyboard stage 1: framing & action... <Style>"}` (for talking shots use solo close-up + ONLY speaker ref + background; when a shot needs a guided start→end transition/reveal, also make `{path:".../storyboard/shot1-end-concept.png", frame:"storyboard", shot:"1", reference_images:[".../storyboard/shot1-concept.png",".../frames/scene1-bg.png",".../refs/char-ref.png"], prompt:"Storyboard stage 1 END pose... <Style>"}`).',
    '- (d) Final shot start frame (made right before animating Shot N!): `{path:".../frames/shot2-start.png", frame:"start", shot:"2", reference_images:[".../storyboard/shot2-concept.png",".../frames/shot1-last.png",".../frames/scene1-bg.png",".../refs/char-ref.png"], prompt:"... <Style>"}` (for a brand-new scene omit `shot1-last.png`; for a continuous shot skip making a new start frame and reuse `frames/shot1-last.png` straight as `start_image`). Auto-reviewed; clean up any stray clutter with `edit_image` BEFORE animating!',
    '- (e) Optional final end frame (ONLY when a shot needs a guided start→end pose/reveal — skip for open reactions/dialogue): `{path:".../frames/shot2-end.png", frame:"end", shot:"2", reference_images:[".../frames/shot2-start.png",".../storyboard/shot2-end-concept.png",".../refs/char-ref.png"], prompt:"Same scene/characters/lighting; only what moved/changed... <Style>"}`.',
  ].join('\n'),
  generate_video: [
    'Animation recipes (generate ONE clip at a time, never parallel — do shot N frame(s) → review/cleanup → shot N clip before shot N+1!):',
    '- Standard shot (start-only OR start→end): `{path:".../clips/shot1.mp4", shot:"1", start_image:".../frames/shot1-start.png", end_image?:".../frames/shot1-end.png", prompt:"1-2 concrete motion beats + camera + ambience/SFX"}` (pass `end_image` ONLY when the shot needs a guided start→end target pose/reveal; auto-captures `frames/shot1-last.png` so Shot 2 can continue seamlessly from that last frame OR cut to a new scene!).',
    '- Dialogue shot (REQUIRED for EVERY shot with Dialogue in script.md!): MUST be a solo close-up of ONLY the speaking character\'s face (no other characters in frame!), ALWAYS pass `say` + `voice` (from `create_voice`) — OR pre-generated `soundtrack` + `transcript` (never both) — OMIT `seconds` and OMIT `audio: false` so dialogue is baked in with synced lips! Put speaking FIRST in `prompt` (or pass `audio_offset` in seconds after a silent beat). OAIY automatically suppresses unwanted burnt-in subtitles/captions.',
    '- Full control after generation: edit/clean up or recreate any scene\'s image (`edit_image` / `video_project` `edit_scene_frame` with `prompt` or `recreate:true`) and re-animate just that shot (`regenerate:true` or `regenerate_scene`), fix lips (`apply_lipsync`), or trim/crop/speed (`edit_timeline`).',
  ].join('\n'),
  review_frame: [
    'Review & consistency recipes:',
    '- Scripted video images are auto-reviewed on creation against their references, script, AND earlier passed shot frames.',
    '- Call manually anytime to check quality or compare against specific earlier frames: `{path:".../frames/shot3-start.png", compare_with:[".../frames/shot2-start.png",".../frames/scene1-bg.png"]}`.',
    '- After `review_frame`, you can always recreate (`generate_image` at same path) or surgically fix (`edit_image`), or accept after 3 tries with `{path:"...", accept:true, notes:"..."}`.',
  ].join('\n'),
  review_video:
    'Splits a video into evenly spaced frames + contact sheet to verify motion, start/end continuity, anatomy, and audio metadata. If anything is off, fix surgically: `apply_lipsync` for speech sync, `video_project` `edit_scene_frame` (`prompt` or `recreate:true`, `regenerate:true`) for a flawed frame, `edit_timeline` for trim/crop/speed, or `regenerate_scene` for broken motion.',
  apply_lipsync:
    'Repairs lip-sync on a talking clip while keeping its exact dialogue audio track (no re-recording): `{path:".../clips/shot2.mp4", transcript:"Exact spoken words", start_image?:".../frames/shot2-start.png", audio_offset?:0, project?:"video/NAME", scene_id?:"shot2"}`.',
  inspect_video:
    'Programmatic check (works on text-only models too): `{path:".../clips/shot1.mp4", sheet?:true}` returns duration, cuts, motion peaks (timestamps for SFX `at_clip`+`motion_peak`), freezes, warp spikes, and audio cutoff.',
  check_lipsync:
    'Programmatic lip-sync check (works on text-only models too): `{path:".../clips/shot2.mp4", audio?:"..."}` returns verdict (`good|weak|delayed|voice_over|truncated|no_speech`), score 0–100, and lag in seconds.',
  media_compose:
    'Direct timeline joiner/mixer when not using `video_project`: joins `clips` (with `start`/`end`/`speed`/`reverse`/`crop`/`zoom`/`adjust`/`transition`) + `audio` (with `at_clip`/`anchor:"motion_peak"`/`align_peak:true`/`pan`/`duck`) + `overlays` (text/image), or extracts `.wav`/`.m4a` audio.',
};

export interface VideoToolRunnerCtx {
  vfs: Vfs;
  media?: () => MediaSettings | null;
  progress?: (message: string) => void;
  signal?: AbortSignal;
  spoken?: Map<string, string>;
  images?: boolean;
  outFiles: string[];
  outReview?: FrameReview[];
  outVideoReview?: VideoReview[];
}

/** Format the timeline and SFX placement lines produced by `edit.compose`. */
export function formatComposeSummary(outputPath: string, result: ComposeResult, isPreview = false): string {
  const facts = [
    `${result.duration} s`,
    result.width && `${result.width}×${result.height} at ${result.fps} fps`,
    isPreview && 'low-res preview',
    result.videoCodec && `video ${result.videoCodec}`,
    result.audioCodec ? `sound ${result.audioCodec}, peak ${result.peak}${result.limitedBy ? ` (turned down to ×${result.limitedBy} to keep it from clipping)` : ''}` : 'no sound',
    `${(result.bytes.byteLength / 1e6).toFixed(1)} MB`,
  ].filter(Boolean);
  const lines = [`Saved /${outputPath}: ${facts.join(', ')}. The user has a player for it in the chat.`];
  if (result.timeline?.length) {
    lines.push(
      'Timeline: ' +
        result.timeline.map((t) => `[${t.index}] ${t.id ?? t.name.split('/').pop()} ${t.start}–${t.end}s`).join(' | '),
    );
  }
  if (result.audioPlacements?.length) {
    lines.push(
      'Audio mix: ' +
        result.audioPlacements
          .map((a) => `${a.name.split('/').pop()} @ ${a.at}–${a.until}s${a.anchoredTo ? ` (${a.anchoredTo})` : ''}${a.peakShift ? ` [peak -${a.peakShift}s]` : ''}`)
          .join(' | '),
    );
  }
  if (isPreview) {
    lines.push('Tip: inspect this preview with `inspect_video` (`sheet: true`), adjust any scene/audio/overlay via `video_project` (`undo` reverts mistakes), then run `render` for full resolution.');
  } else if (result.videoCodec) {
    lines.push('Tip: verify final cuts, motion and audio with `inspect_video`; fix any single scene/track surgically in `video_project` without regenerating the whole video.');
  }
  return lines.join('\n');
}

/**
 * Best-effort programmatic post-generation check for any video clip.
 * Gracefully returns `null` in environments without WebCodecs / OffscreenCanvas (e.g. Node unit tests).
 */
export async function runProgrammaticClipAudit(
  vfs: Vfs,
  clipPath: string,
  opts: { hasSpeech: boolean; audioPath?: string },
): Promise<{
  inspect: VideoInspectReport;
  lipsync: LipSyncReport | null;
  failedReason?: string;
  note: string;
} | null> {
  if (typeof OffscreenCanvas === 'undefined' && typeof document === 'undefined') return null;
  try {
    const analyze = await import('../media/analyze');
    const bytes = vfs.readBytes(`/${clipPath}`);
    const inspect = await analyze.inspectVideo(bytes, clipPath, { sampleFps: 8 });
    let lipsync: LipSyncReport | null = null;
    if (opts.hasSpeech) {
      const extAudio = opts.audioPath && vfs.exists(`/${opts.audioPath}`) ? vfs.readBytes(`/${opts.audioPath}`) : undefined;
      lipsync = await analyze.checkLipSync(bytes, clipPath, {
        ...(extAudio ? { audioBytes: extAudio, audioPath: opts.audioPath } : {}),
        sampleFps: 10,
      }).catch(() => null);
    }
    const failReasons: string[] = [];
    if (inspect.visual.frozenRatio >= 0.85 && inspect.duration >= 1.5) {
      failReasons.push(`clip is almost completely frozen (${Math.round(inspect.visual.frozenRatio * 100)}% static frames)`);
    }
    const hardLipsyncFail = Boolean(
      lipsync &&
      !lipsync.pass &&
      ((lipsync.verdict === 'voice_over' && lipsync.mouthDuringSpeech < 0.9 && lipsync.activeMouthRatio < 0.25) ||
        lipsync.verdict === 'truncated' ||
        (lipsync.verdict === 'delayed' && Math.abs(lipsync.lagSeconds) >= 0.9 && lipsync.score < 42)),
    );
    if (lipsync && hardLipsyncFail) {
      failReasons.push(lipsync.summary + (lipsync.recommendation ? ` Fix: ${lipsync.recommendation}` : ''));
    } else if (!lipsync && opts.hasSpeech && inspect.audio?.analysis.truncatedEnd) {
      failReasons.push('dialogue audio appears cut off mid-sentence at the end of the clip');
    }

    const parts: string[] = [];
    if (inspect.visual.motionPeaks.length) {
      parts.push(`Action peaks: ${inspect.visual.motionPeaks.slice(0, 4).map((p) => `${p.time}s (${p.region})`).join(', ')}.`);
    }
    if (inspect.issues.length) parts.push(`Auto-check warnings: ${inspect.issues.join('; ')}.`);
    if (lipsync) parts.push(lipsync.summary + (lipsync.recommendation && !lipsync.pass ? ` ${lipsync.recommendation}` : ''));

    recordSceneCheck(vfs, clipPath, {
      status: failReasons.length ? 'redo' : undefined,
      ...(failReasons.length ? { notes: failReasons.join(' | ') } : {}),
      lastCheck: {
        ...(lipsync ? { lipsync: lipsync.verdict, lipsyncScore: lipsync.score, lagSeconds: lipsync.lagSeconds, truncatedEnd: lipsync.truncatedEnd } : {}),
        motionPeaks: inspect.visual.motionPeaks.slice(0, 5).map((p) => p.time),
        issues: inspect.issues,
      },
    });

    return {
      inspect,
      lipsync,
      ...(failReasons.length ? { failedReason: failReasons.join(' | ') } : {}),
      note: parts.join(' '),
    };
  } catch {
    return null;
  }
}

/** Update `.oaiy/reviews.json` when a programmatic check fails (even on text-only models!). */
export function recordProgrammaticRedo(vfs: Vfs, clipPath: string, reason: string, meta?: { shot?: string; prompt?: string; say?: string; soundtrack?: string; model?: string }): { redos: number; budget: number } {
  const projPath = readVideoProject(vfs, clipPath.includes('/') ? clipPath.slice(0, clipPath.lastIndexOf('/')) : '')
    ?? (clipPath.split('/').length > 2 ? readVideoProject(vfs, clipPath.split('/').slice(0, -2).join('/')) : null);
  const budget = projPath?.revisionBudget ?? MAX_VIDEO_REDOS;
  const reviews = readReviews(vfs);
  const before = reviews[clipPath]?.media === 'video' ? reviews[clipPath] : undefined;
  const redos = (before?.redos ?? 0) + 1;
  reviews[clipPath] = {
    ...(before ?? {}),
    hash: contentHash(vfs.readBytes(`/${clipPath}`)),
    verdict: 'redo',
    media: 'video',
    redos,
    notes: reason,
    fix: reason,
    ...(meta?.shot ? { shot: meta.shot } : {}),
    ...(meta?.prompt ? { prompt: meta.prompt } : {}),
    ...(meta?.say ? { say: meta.say } : {}),
    ...(meta?.soundtrack ? { soundtrack: meta.soundtrack } : {}),
    ...(meta?.model ? { model: meta.model } : {}),
  };
  writeReviews(vfs, reviews);
  return { redos, budget };
}

function renderProjectClips(vfs: Vfs, project: VideoProject, force: boolean): { clips: ClipSpec[]; audio: AudioSpec[]; overlays: OverlaySpec[] } {
  const activeScenes = project.scenes.filter((s) => !s.disabled);
  if (!activeScenes.length) throw new Error('project has no enabled scenes to render');
  const reviews = vfs.exists('/.oaiy/reviews.json') ? readReviews(vfs) : {};
  const clips: ClipSpec[] = [];
  for (const sc of activeScenes) {
    if (!sc.clipPath) throw new Error(`scene "${sc.id}" has no clip_path set`);
    const p = normalizePath(sc.clipPath);
    if (vfs.stat(`/${p}`)?.type !== 'file') throw new Error(`scene "${sc.id}" file /${p} does not exist yet`);
    if (!force && sc.kind !== 'image') {
      const rev = reviewOf(vfs, reviews, p);
      if (rev?.media === 'video' && rev.verdict === 'redo') {
        throw new Error(
          `scene "${sc.id}" (/${p}) failed verification (${rev.notes ?? 'needs revision'}). ` +
          `Fix it with regenerate_scene / apply_lipsync, accept it with review_video (accept: true) after ${project.revisionBudget} tries, or pass force: true for a draft render.`,
        );
      }
    }
    clips.push({
      id: sc.id,
      bytes: vfs.readBytes(`/${p}`),
      name: p,
      start: sc.trimStart,
      end: sc.trimEnd,
      duration: sc.kind === 'image' ? (sc.seconds ?? 3) : undefined,
      holdStart: sc.holdStart,
      holdEnd: sc.holdEnd,
      speed: sc.speed,
      reverse: sc.reverse,
      crop: sc.crop,
      zoom: sc.zoom,
      rotate: sc.rotate,
      flip: sc.flip,
      adjust: sc.adjust,
      fit: sc.fit,
      background: sc.background,
      fadeIn: sc.fadeIn,
      fadeOut: sc.fadeOut,
      transition: sc.transition,
      transitionDuration: sc.transitionDuration,
      volume: sc.volume,
      mute: sc.mute,
    });
  }
  const audio: AudioSpec[] = project.audioTracks
    .filter((t) => !t.muted)
    .map((t) => {
      const p = normalizePath(t.path);
      if (vfs.stat(`/${p}`)?.type !== 'file') throw new Error(`audio track "${t.id}" file /${p} does not exist`);
      return {
        bytes: vfs.readBytes(`/${p}`),
        name: p,
        at: t.at,
        atClip: t.atClip,
        anchor: t.anchor,
        offset: t.offset,
        peakWindow: t.peakWindow,
        alignPeak: t.alignPeak,
        start: t.start,
        end: t.end,
        volume: t.volume,
        muted: t.muted,
        speed: t.speed,
        reverse: t.reverse,
        pan: t.pan,
        fadeIn: t.fadeIn,
        fadeOut: t.fadeOut,
        loop: t.loop,
        until: t.until,
        duck: t.duck,
      };
    });
  const overlays: OverlaySpec[] = [];
  for (const o of project.overlays ?? []) {
    if (o.disabled) continue;
    const timing = {
      id: o.id,
      start: o.start,
      end: o.end,
      duration: o.duration,
      atClip: o.atClip,
      anchor: o.anchor,
      offset: o.offset,
      fadeIn: o.fadeIn,
      fadeOut: o.fadeOut,
      opacity: o.opacity,
    };
    if (o.kind === 'image') {
      if (!o.imagePath) continue;
      const p = normalizePath(o.imagePath);
      if (vfs.stat(`/${p}`)?.type !== 'file') throw new Error(`overlay "${o.id}" image /${p} does not exist`);
      overlays.push({
        kind: 'image',
        ...timing,
        bytes: vfs.readBytes(`/${p}`),
        name: p,
        x: o.x,
        y: o.y,
        width: o.width,
        height: o.height,
        normalized: o.normalized,
        layerAnchor: o.layerAnchor,
        rotate: o.rotate,
        flip: o.flip,
        radius: o.radius,
      });
    } else if (o.text?.trim()) {
      overlays.push({
        kind: 'text',
        ...timing,
        text: o.text,
        position: o.position,
        x: o.x,
        y: o.y,
        normalized: o.normalized,
        size: o.size,
        font: o.font,
        bold: o.bold,
        italic: o.italic,
        color: o.color,
        strokeColor: o.strokeColor,
        strokeWidth: o.strokeWidth,
        background: o.background,
        padding: o.padding,
        radius: o.radius,
        align: o.align,
        maxWidth: o.maxWidth,
        shadow: o.shadow,
        animation: o.animation,
      });
    }
  }
  return { clips, audio, overlays };
}

function applySceneTimelinePatch(sc: ProjectScene, input: Record<string, unknown>): void {
  if (optNum(input, 'seconds') !== undefined) sc.seconds = optNum(input, 'seconds');
  if (input.trim_start === null) delete sc.trimStart;
  else if (optNum(input, 'trim_start') !== undefined) sc.trimStart = optNum(input, 'trim_start');
  if (input.trim_end === null) delete sc.trimEnd;
  else if (optNum(input, 'trim_end') !== undefined) sc.trimEnd = optNum(input, 'trim_end');
  if (input.hold_start === null) delete sc.holdStart;
  else if (optNum(input, 'hold_start') !== undefined) sc.holdStart = optNum(input, 'hold_start');
  if (input.hold_end === null) delete sc.holdEnd;
  else if (optNum(input, 'hold_end') !== undefined) sc.holdEnd = optNum(input, 'hold_end');
  if (input.speed === null) delete sc.speed;
  else if (optNum(input, 'speed') !== undefined) sc.speed = Math.max(0.25, Math.min(4, optNum(input, 'speed')!));
  if (typeof input.reverse === 'boolean') sc.reverse = input.reverse;
  if (input.crop === null) delete sc.crop;
  else if (input.crop !== undefined) sc.crop = parseRectInput(input.crop);
  if (input.zoom === null) delete sc.zoom;
  else if (input.zoom !== undefined) sc.zoom = parseZoom(input.zoom);
  if (input.rotate === null) delete sc.rotate;
  else if (optNum(input, 'rotate') !== undefined) sc.rotate = optNum(input, 'rotate');
  if (input.flip === null) delete sc.flip;
  else if (parseFlip(input.flip)) sc.flip = parseFlip(input.flip);
  if (input.adjust === null) delete sc.adjust;
  else if (input.adjust !== undefined) sc.adjust = parseImageAdjust(input.adjust);
  if (input.fit === null) delete sc.fit;
  else if (input.fit === 'contain' || input.fit === 'cover') sc.fit = input.fit;
  if (input.background === null) delete sc.background;
  else if (optStr(input, 'background')) sc.background = optStr(input, 'background');
  if (input.fade_in === null) delete sc.fadeIn;
  else if (optNum(input, 'fade_in') !== undefined) sc.fadeIn = optNum(input, 'fade_in');
  if (input.fade_out === null) delete sc.fadeOut;
  else if (optNum(input, 'fade_out') !== undefined) sc.fadeOut = optNum(input, 'fade_out');
  if (optNum(input, 'volume') !== undefined) sc.volume = optNum(input, 'volume');
  if (typeof input.mute === 'boolean') sc.mute = input.mute;
  if (typeof input.disabled === 'boolean') sc.disabled = input.disabled;
  const tr = parseTransition(input.transition);
  if (tr) sc.transition = tr;
  if (input.transition_duration === null) delete sc.transitionDuration;
  else if (optNum(input, 'transition_duration') !== undefined) sc.transitionDuration = optNum(input, 'transition_duration');
}

function applyTimelineOp(vfs: Vfs, proj: VideoProject, input: Record<string, unknown>): string {
  const op = optStr(input, 'op') ?? 'update';
  if (optNum(input, 'revision_budget') !== undefined) proj.revisionBudget = clampBudget(optNum(input, 'revision_budget'));
  if (typeof input.keep_clip_audio === 'boolean') proj.keepClipAudio = input.keep_clip_audio;
  if (optNum(input, 'fps') !== undefined) proj.fps = Math.max(1, Math.min(60, Math.round(optNum(input, 'fps')!)));
  if (optNum(input, 'width') !== undefined) proj.width = Math.round(optNum(input, 'width')!);
  if (optNum(input, 'height') !== undefined) proj.height = Math.round(optNum(input, 'height')!);
  if (optNum(input, 'master_volume') !== undefined) proj.masterVolume = optNum(input, 'master_volume');
  // Apply project-level fit/background only when no target scene_id is named.
  const hasTarget = (optStr(input, 'scene_id') ?? optNum(input, 'index')) !== undefined;
  if (!hasTarget) {
    if (input.fit === 'cover' || input.fit === 'contain') proj.fit = input.fit;
    if (optStr(input, 'background')) proj.background = optStr(input, 'background');
  }

  if (op === 'reorder') {
    if (!Array.isArray(input.order) || !input.order.length) throw new Error('order array is required for op: "reorder"');
    reorderScenes(proj, input.order as Array<string | number>);
    return 'reordered scenes';
  }
  if (op === 'move') {
    const key = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
    const pos = optNum(input, 'index');
    if (key === undefined || pos === undefined) throw new Error('scene_id and index are required for op: "move"');
    const moved = moveSceneEntry(proj, key, pos);
    return `moved "${moved.id}" to index ${proj.scenes.indexOf(moved)}`;
  }
  if (op === 'swap') {
    const a = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
    const b = optStr(input, 'target_scene_id') ?? optNum(input, 'target_scene_id');
    if (a === undefined || b === undefined) throw new Error('scene_id and target_scene_id are required for op: "swap"');
    const [sa, sb] = swapSceneEntries(proj, a, b);
    return `swapped "${sa.id}" and "${sb.id}"`;
  }
  if (op === 'duplicate') {
    const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
    if (key === undefined) throw new Error('scene_id is required for op: "duplicate"');
    const copy = duplicateSceneEntry(proj, key, optStr(input, 'new_id'), optStr(input, 'scene_id') ? optNum(input, 'index') : undefined);
    applySceneTimelinePatch(copy, input);
    return `duplicated scene as "${copy.id}"`;
  }
  if (op === 'rename') {
    const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
    const nextId = optStr(input, 'new_id');
    if (key === undefined || !nextId) throw new Error('scene_id and new_id are required for op: "rename"');
    const res = renameSceneEntry(proj, key, nextId);
    return `renamed scene "${res.oldId}" -> "${res.newId}"${res.updatedAnchors ? ` (updated ${res.updatedAnchors} anchor${res.updatedAnchors === 1 ? '' : 's'})` : ''}`;
  }
  if (op === 'split') {
    const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
    const at = optNum(input, 'split_at');
    if (key === undefined || at === undefined) throw new Error('scene_id and split_at are required for op: "split"');
    const [a, b] = splitSceneEntry(proj, key, at);
    return `split into "${a.id}" and "${b.id}"`;
  }
  if (op === 'insert') {
    const clipPath = optStr(input, 'clip_path');
    if (!clipPath) throw new Error('clip_path is required for op: "insert"');
    const id = optStr(input, 'scene_id') ?? normalizePath(clipPath).split('/').pop()!.replace(/\.[a-z0-9]+$/i, '');
    const isImg = input.kind === 'image' || /\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(clipPath);
    const entry: ProjectScene = {
      id,
      kind: isImg ? 'image' : 'video',
      clipPath: normalizePath(clipPath),
      seconds: optNum(input, 'seconds') ?? (isImg ? 2.5 : 5),
      transition: 'cut',
      status: vfs.exists(`/${normalizePath(clipPath)}`) ? 'generated' : 'pending',
      revisions: 0,
    };
    applySceneTimelinePatch(entry, input);
    const pos = optNum(input, 'index');
    if (pos !== undefined) proj.scenes.splice(Math.max(0, Math.min(proj.scenes.length, Math.round(pos))), 0, entry);
    else proj.scenes.push(entry);
    return `inserted "${entry.id}"`;
  }
  if (op === 'remove') {
    const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
    if (key === undefined) throw new Error('scene_id is required for op: "remove"');
    const idx = findSceneIndex(proj, key);
    if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
    const [removed] = proj.scenes.splice(idx, 1);
    return `removed "${removed!.id}"`;
  }
  if (op === 'enable' || op === 'disable') {
    const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
    if (key === undefined) throw new Error(`scene_id is required for op: "${op}"`);
    const idx = findSceneIndex(proj, key);
    if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
    proj.scenes[idx]!.disabled = op === 'disable';
    return `${op}d "${proj.scenes[idx]!.id}"`;
  }
  if (op === 'batch') {
    if (!Array.isArray(input.edits) || !input.edits.length) throw new Error('edits array is required for op: "batch"');
    const notes: string[] = [];
    for (const item of input.edits) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      notes.push(applyTimelineOp(vfs, proj, item as Record<string, unknown>));
    }
    return `batch (${notes.length}): ${notes.join('; ')}`;
  }
  const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
  if (key !== undefined) {
    const idx = findSceneIndex(proj, key);
    if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
    applySceneTimelinePatch(proj.scenes[idx]!, input);
    return `updated "${proj.scenes[idx]!.id}"`;
  }
  return 'updated timeline settings';
}

/** Dispatch one of the four new video editing / inspection tools. Returns `null` if unhandled. */
export async function runVideoTool(
  name: string,
  input: Record<string, unknown>,
  ctx: VideoToolRunnerCtx,
): Promise<string | null> {
  const { vfs } = ctx;
  switch (name) {
    case 'edit_image': {
      const res = await executeImageEdit(vfs, input, ctx);
      return res.summary;
    }

    case 'inspect_video': {
      const raw = optStr(input, 'path');
      if (!raw) throw new Error('path is required');
      const { path, bytes } = fileBytes(vfs, raw);
      const analyze = await import('../media/analyze');
      ctx.progress?.(`inspecting /${path}…`);
      const report = await analyze.inspectVideo(bytes, path, { sampleFps: optNum(input, 'sample_fps') });
      if (input.sheet === true) {
        try {
          const edit = await import('../media/edit');
          const count = Math.min(24, Math.max(3, Math.round(optNum(input, 'frames') ?? 8)));
          const extracted = await edit.videoFrames(bytes, path, { count, maxSize: 480 });
          if (extracted.frames.length) {
            const sheet = await edit.framesContactSheet(extracted.frames, { cellMaxSide: 360 });
            const stem = path.replace(/\.[a-z0-9]+$/i, '');
            const sheetPath = `${stem}-inspect/sheet.png`;
            vfs.writeFile(`/${sheetPath}`, sheet.png, { parents: true });
            ctx.outFiles.push(sheetPath);
            report.sheetPath = sheetPath;
          }
        } catch {
          /* report stays complete without sheet */
        }
      }
      recordSceneCheck(vfs, path, {
        lastCheck: {
          motionPeaks: report.visual.motionPeaks.slice(0, 6).map((p) => p.time),
          issues: report.issues,
          truncatedEnd: report.audio?.analysis.truncatedEnd,
        },
      });
      return analyze.formatInspectReport(report);
    }

    case 'check_lipsync': {
      const raw = optStr(input, 'path');
      if (!raw) throw new Error('path is required');
      const { path, bytes } = fileBytes(vfs, raw);
      const audioRaw = optStr(input, 'audio');
      const extAudio = audioRaw ? fileBytes(vfs, audioRaw) : null;
      const analyze = await import('../media/analyze');
      ctx.progress?.(`checking lip-sync on /${path}…`);
      const rep = await analyze.checkLipSync(bytes, path, {
        ...(extAudio ? { audioBytes: extAudio.bytes, audioPath: extAudio.path } : {}),
        roi: parseRoi(input.roi),
        sampleFps: optNum(input, 'sample_fps'),
      });
      recordSceneCheck(vfs, path, {
        lastCheck: {
          lipsync: rep.verdict,
          lipsyncScore: rep.score,
          lagSeconds: rep.lagSeconds,
          truncatedEnd: rep.truncatedEnd,
        },
      });
      const lines = [
        `/${path}: ${rep.summary}`,
        `Metrics: corr@0=${rep.corrAtZero}, peakCorr=${rep.corrAtBestLag} at lag ${rep.lagSeconds >= 0 ? '+' : ''}${rep.lagSeconds}s, speech/silence ratio=${rep.speechSilenceRatio}, global MAD=${rep.globalDuringSpeech}${rep.audioDuration !== undefined && rep.videoDuration !== undefined ? `, audio=${rep.audioDuration}s vs video=${rep.videoDuration}s` : ''}`,
      ];
      if (rep.recommendation) lines.push(`Suggestion: ${rep.recommendation}`);
      return lines.join('\n');
    }

    case 'apply_lipsync': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).video) throw new Error('no video service is set up');
      const rawPath = optStr(input, 'path');
      if (!rawPath) throw new Error('path is required');
      const { path, bytes: origBytes } = fileBytes(vfs, rawPath);
      let outPath = normalizePath(optStr(input, 'output') ?? path);
      if (!/\.mp4$/i.test(outPath)) outPath = `${outPath.replace(/\.[a-z0-9]{1,5}$/i, '')}.mp4`;

      const edit = await import('../media/edit');
      const audioRaw = optStr(input, 'audio');
      let soundtrack: MediaFile;
      let soundtrackLabel: string;
      if (audioRaw) {
        soundtrack = asMediaFile(vfs, audioRaw, 'audio');
        soundtrackLabel = normalizePath(audioRaw);
      } else {
        ctx.progress?.(`extracting dialogue audio from /${path}…`);
        const extracted = await edit.extractAudioWav(origBytes, path);
        soundtrack = { bytes: extracted.wav, mime: 'audio/wav', name: 'dialogue.wav' };
        soundtrackLabel = `${path} (embedded audio, ${extracted.duration} s)`;
      }

      const startRaw = optStr(input, 'start_image');
      let startImage: MediaFile;
      let startLabel: string;
      if (startRaw) {
        startImage = asMediaFile(vfs, startRaw, 'image');
        startLabel = `/${normalizePath(startRaw)}`;
      } else {
        ctx.progress?.(`extracting first frame of /${path}…`);
        const first = await edit.videoFrames(origBytes, path, { first: true });
        if (!first.frames.length) throw new Error(`could not extract first frame from /${path}`);
        startImage = { bytes: first.frames[0]!.png, mime: 'image/png', name: 'first.png' };
        startLabel = `first frame of /${path}`;
      }

      // Look up transcript / prompt from project.json or previous TTS record when omitted.
      const projRaw = optStr(input, 'project');
      const projectPath = projRaw ? resolveProjectPath(projRaw) : null;
      const proj = projectPath ? readVideoProject(vfs, projectPath) : null;
      const sceneKey = optStr(input, 'scene_id') ?? path;
      const sceneIdx = proj ? findSceneIndex(proj, sceneKey) : -1;
      const scene = sceneIdx >= 0 ? proj!.scenes[sceneIdx] : undefined;

      const transcript =
        optStr(input, 'transcript') ??
        (audioRaw ? ctx.spoken?.get(normalizePath(audioRaw)) : undefined) ??
        scene?.dialogue?.text;
      const basePrompt =
        optStr(input, 'prompt') ??
        scene?.prompt ??
        'Static close-up talking shot. Natural blinks, subtle head movements, expressive face and clearly moving lips synced tightly to every word spoken.';
      const audioOffset = optNum(input, 'audio_offset');
      const soundtrackMode = parseSoundtrackMode(input.soundtrack_mode);
      const seed = optNum(input, 'seed');
      const model = optStr(input, 'model') ?? defaultMediaModel(media, 'video');
      const modelInfo = media.videoModels.find((m) => m.id === model);

      const rawPrompt = transcript && !basePrompt.includes('<d>')
        ? (audioOffset && audioOffset >= 0.8
            ? `${basePrompt.trim()} After a brief reaction beat, at ${audioOffset.toFixed(1)} s the speaker looks clearly toward camera and moves their lips in tight sync saying <d>${transcript.replace(/"/g, "'")}</d>.`
            : `Speaking directly on camera in close-up from the very first moment, lips and jaw articulating clearly in sync with every syllable: <d>${transcript.replace(/"/g, "'")}</d>. ${basePrompt.trim()}`)
        : `Speaking directly on camera in close-up with clearly visible moving lips and natural facial expression synced tightly to every syllable of the voice. ${basePrompt.trim()}`;
      const cleanSync = applyNoSubtitleDefaults({ prompt: rawPrompt, modelInfo, hasSpeech: true });
      const prompt = cleanSync.prompt;

      ctx.progress?.(`re-syncing lips on /${outPath}…`);
      // Omit `seconds` so MiniMax-H3 auto-sizes the clip to fit the full dialogue audio without cutoff.
      const res = await generateVideo(media, {
        prompt,
        model,
        startImage,
        audio: soundtrack,
        transcript,
        negativePrompt: cleanSync.negativePrompt,
        audioOffset,
        soundtrackMode,
        seed,
      }, (m) => ctx.progress?.(m), ctx.signal);

      vfs.writeFile(`/${outPath}`, res.bytes, { parents: true });
      ctx.outFiles.push(outPath);

      const durNum = res.seconds ? Number(res.seconds) : undefined;
      recordGeneratedClip(vfs, {
        clipPath: outPath,
        shot: scene?.shot,
        prompt,
        model: res.model,
        seed: res.seed,
        seconds: durNum && Number.isFinite(durNum) ? durNum : undefined,
        startImage: startRaw ? normalizePath(startRaw) : scene?.startImage,
        soundtrack: audioRaw ? normalizePath(audioRaw) : scene?.dialogue?.audioPath,
        audioOffset,
        soundtrackMode,
        say: transcript,
      });

      const audit = await runProgrammaticClipAudit(vfs, outPath, {
        hasSpeech: true,
        audioPath: audioRaw ? normalizePath(audioRaw) : undefined,
      });
      if (audit?.lipsync?.pass) {
        const reviews = readReviews(vfs);
        const prev = reviews[outPath];
        if (prev?.media === 'video' && prev.verdict === 'redo') {
          prev.hash = contentHash(res.bytes);
          prev.verdict = 'pass';
          prev.notes = `Lip-sync repaired: ${audit.lipsync.summary}`;
          writeReviews(vfs, reviews);
        }
        recordSceneCheck(vfs, outPath, { status: 'pass', notes: audit.lipsync.summary });
      } else if (audit?.failedReason) {
        recordProgrammaticRedo(vfs, outPath, audit.failedReason, { prompt, model: res.model });
      }
      if (ctx.images !== false && ctx.outVideoReview) {
        const story = storyFolder(vfs, outPath);
        const reviews = readReviews(vfs);
        const before = reviews[outPath]?.media === 'video' ? reviews[outPath] : undefined;
        const fix = before?.verdict === 'redo' ? before.notes : before?.verdict === 'waiting' ? before.fix : undefined;
        reviews[outPath] = {
          hash: contentHash(res.bytes),
          verdict: 'waiting',
          media: 'video',
          redos: before?.redos ?? 0,
          shot: scene?.shot,
          prompt,
          startImage: startRaw ? normalizePath(startRaw) : scene?.startImage,
          say: transcript,
          soundtrack: audioRaw ? normalizePath(audioRaw) : scene?.dialogue?.audioPath,
          model: res.model,
          ...(fix ? { fix } : {}),
        };
        writeReviews(vfs, reviews);
        ctx.outVideoReview.push({
          path: outPath,
          shot: scene?.shot,
          prompt,
          startImage: startRaw ? normalizePath(startRaw) : scene?.startImage,
          say: transcript,
          soundtrack: audioRaw ? normalizePath(audioRaw) : scene?.dialogue?.audioPath,
          model: res.model,
          story,
          ...(fix ? { fix } : {}),
        });
      }

      return [
        `Re-synced /${outPath} (${res.seconds ? `${res.seconds} s, ` : ''}${res.size ?? 'MP4'}, model ${res.model}${res.seed !== undefined ? `, seed ${res.seed}` : ''}) from ${startLabel} + ${soundtrackLabel}.`,
        audit?.note ?? '',
      ].filter(Boolean).join('\n');
    }

    case 'video_project': {
      const action = optStr(input, 'action');
      const rawProj = optStr(input, 'project');
      if (!action || !rawProj) throw new Error('action and project are required');
      const projectPath = resolveProjectPath(rawProj);
      const dir = projectPath.includes('/') ? projectPath.slice(0, projectPath.lastIndexOf('/')) : '';

      if (action === 'init') {
        const scriptCandidate = optStr(input, 'script') ?? (dir ? `${dir}/script.md` : 'script.md');
        const normScript = normalizePath(scriptCandidate);
        const scriptMarkdown = vfs.exists(`/${normScript}`) ? vfs.readText(`/${normScript}`) : undefined;
        const proj = createVideoProject({
          dir,
          title: optStr(input, 'title'),
          premise: optStr(input, 'premise'),
          style: optStr(input, 'style'),
          fps: optNum(input, 'fps'),
          width: optNum(input, 'width'),
          height: optNum(input, 'height'),
          revisionBudget: optNum(input, 'revision_budget'),
          outputPath: optStr(input, 'output'),
          scriptPath: scriptMarkdown ? normScript : undefined,
          scriptMarkdown,
          characters: Array.isArray(input.characters) ? (input.characters as VideoProject['characters']) : undefined,
          props: Array.isArray(input.props) ? (input.props as VideoProject['props']) : undefined,
          scenes: Array.isArray(input.scenes) ? (input.scenes as ProjectScene[]) : undefined,
          audioTracks: Array.isArray(input.audio_tracks) ? (input.audio_tracks as ProjectAudioTrack[]) : undefined,
          overlays: Array.isArray(input.overlays) ? (input.overlays as ProjectOverlay[]) : undefined,
        });
        if (optStr(input, 'background')) proj.background = optStr(input, 'background');
        // Mark any clips already present on disk as generated.
        for (const sc of proj.scenes) {
          if (sc.clipPath && vfs.exists(`/${normalizePath(sc.clipPath)}`)) sc.status = 'generated';
        }
        writeVideoProject(vfs, projectPath, proj);
        return `Saved /${projectPath}${scriptMarkdown ? ` (imported from /${normScript})` : ''}.\n${formatProjectSummary(proj, projectPath)}`;
      }

      const proj = readVideoProject(vfs, projectPath);
      if (!proj) throw new Error(`/${projectPath} not found — initialize it first with action: "init"`);

      if (action === 'status') {
        return formatProjectSummary(proj, projectPath);
      }

      if (action === 'undo') {
        const restored = popProjectUndo(vfs, projectPath);
        if (!restored) throw new Error(`no undo history available for /${projectPath}`);
        return `Reverted "${restored.label}" (${restored.remaining} undo step${restored.remaining === 1 ? '' : 's'} remaining).\n${formatProjectSummary(restored.project, projectPath)}`;
      }

      if (action === 'update_meta') {
        pushProjectUndo(vfs, projectPath, 'update_meta', proj);
        if (optStr(input, 'title')) proj.title = optStr(input, 'title')!;
        if (input.premise === null) delete proj.premise;
        else if (optStr(input, 'premise')) proj.premise = optStr(input, 'premise');
        if (input.style === null) delete proj.style;
        else if (optStr(input, 'style')) proj.style = optStr(input, 'style');
        if (optNum(input, 'fps') !== undefined) proj.fps = Math.max(1, Math.min(60, Math.round(optNum(input, 'fps')!)));
        if (input.width === null) delete proj.width;
        else if (optNum(input, 'width') !== undefined) proj.width = Math.round(optNum(input, 'width')!);
        if (input.height === null) delete proj.height;
        else if (optNum(input, 'height') !== undefined) proj.height = Math.round(optNum(input, 'height')!);
        if (input.fit === 'cover' || input.fit === 'contain') proj.fit = input.fit;
        if (input.background === null) delete proj.background;
        else if (optStr(input, 'background')) proj.background = optStr(input, 'background');
        if (typeof input.keep_clip_audio === 'boolean') proj.keepClipAudio = input.keep_clip_audio;
        if (input.master_volume === null) delete proj.masterVolume;
        else if (optNum(input, 'master_volume') !== undefined) proj.masterVolume = optNum(input, 'master_volume');
        if (optNum(input, 'revision_budget') !== undefined) proj.revisionBudget = clampBudget(optNum(input, 'revision_budget'));
        if (optStr(input, 'output')) proj.outputPath = normalizePath(optStr(input, 'output')!);
        if (optStr(input, 'preview_path')) proj.previewPath = normalizePath(optStr(input, 'preview_path')!);
        if (Array.isArray(input.characters)) proj.characters = input.characters as VideoProject['characters'];
        if (Array.isArray(input.props)) proj.props = input.props as VideoProject['props'];
        writeVideoProject(vfs, projectPath, proj);
        return `Updated project metadata (/${projectPath}).\n${formatProjectSummary(proj, projectPath)}`;
      }

      if (action === 'export_subtitles') {
        const fmtRaw = optStr(input, 'format');
        const outRaw = optStr(input, 'output');
        const fmt: 'srt' | 'vtt' = fmtRaw === 'vtt' || (outRaw && /\.vtt$/i.test(outRaw)) ? 'vtt' : 'srt';
        const outPath = normalizePath(outRaw ?? (dir ? `${dir}/subtitles.${fmt}` : `subtitles.${fmt}`));
        const { content, cues } = exportProjectSubtitles(proj, fmt, input.from_dialogue === true);
        if (!cues) throw new Error('no text overlays or scene dialogue lines found to export');
        vfs.writeFile(`/${outPath}`, content, { parents: true });
        return `Exported ${cues} subtitle cue${cues === 1 ? '' : 's'} to /${outPath} (${fmt.toUpperCase()}).`;
      }

      if (action === 'edit_scene_frame') {
        const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
        if (key === undefined) throw new Error('scene_id is required for edit_scene_frame');
        const idx = findSceneIndex(proj, key);
        if (idx < 0) throw new Error(`scene "${String(key)}" not found in /${projectPath}`);
        const sc = proj.scenes[idx]!;
        const target = input.target === 'end' ? 'end' : 'start';
        const recreate = input.recreate === true;
        const frameField = target === 'end' ? sc.endImage : sc.startImage;
        let overrideSource: { bytes: Uint8Array; mime: string; name: string; pathLabel: string } | undefined;
        let sourcePath: string | undefined = frameField && vfs.exists(`/${normalizePath(frameField)}`) ? normalizePath(frameField) : undefined;
        if (!recreate && (input.from_clip === true || !sourcePath)) {
          if (!sc.clipPath || !vfs.exists(`/${normalizePath(sc.clipPath)}`)) {
            throw new Error(`scene "${sc.id}" has neither an existing ${target}_image nor a clip file to extract a frame from (pass recreate: true with prompt to generate a fresh frame)`);
          }
          const clipNorm = normalizePath(sc.clipPath);
          const edit = await import('../media/edit');
          const atSec = optNum(input, 'at');
          ctx.progress?.(`extracting frame from /${clipNorm}…`);
          const extracted = await edit.videoFrames(
            vfs.readBytes(`/${clipNorm}`),
            clipNorm,
            atSec !== undefined ? { times: [atSec] } : target === 'end' ? { last: true } : { first: true },
          );
          if (!extracted.frames.length) throw new Error(`could not extract frame from /${clipNorm}`);
          overrideSource = {
            bytes: extracted.frames[0]!.png,
            mime: 'image/png',
            name: `${sc.id}-${target}.png`,
            pathLabel: `frame of /${clipNorm}`,
          };
          sourcePath = undefined;
        }
        const defaultOut = sourcePath ?? `${dir ? `${dir}/` : ''}frames/${sc.id}-${target}.png`;
        const editInput: Record<string, unknown> = {
          ...input,
          ...(!recreate && sourcePath ? { path: sourcePath } : {}),
        };
        const willRegen = input.regenerate === true && sc.kind !== 'image';
        const edited = await executeImageEdit(vfs, editInput, ctx, overrideSource, defaultOut, {
          skipAutoReview: willRegen,
          kind: target,
          shot: sc.shot,
          recreate,
        });
        pushProjectUndo(vfs, projectPath, `edit_scene_frame:${sc.id}`, proj);
        if (target === 'end') sc.endImage = edited.outPath;
        else sc.startImage = edited.outPath;
        if (sc.kind === 'image' && target === 'start') sc.clipPath = edited.outPath;
        writeVideoProject(vfs, projectPath, proj);

        if (willRegen) {
          const regenMsg = await runVideoTool('video_project', {
            action: 'regenerate_scene',
            project: projectPath,
            scene_id: sc.id,
            ...(optStr(input, 'video_prompt') ? { prompt: optStr(input, 'video_prompt') } : {}),
            ...(optStr(input, 'video_model') ? { model: optStr(input, 'video_model') } : {}),
            ...(optStr(input, 'say') ? { say: optStr(input, 'say') } : {}),
            ...(optStr(input, 'voice') ? { voice: optStr(input, 'voice') } : {}),
            ...(optStr(input, 'dialogue_audio') ? { dialogue_audio: optStr(input, 'dialogue_audio') } : {}),
            ...(optNum(input, 'audio_offset') !== undefined ? { audio_offset: optNum(input, 'audio_offset') } : {}),
            ...(optStr(input, 'soundtrack_mode') ? { soundtrack_mode: optStr(input, 'soundtrack_mode') } : {}),
            ...(input.force === true ? { force: true } : {}),
          }, ctx);
          return `${edited.summary}\nUpdated scene "${sc.id}" ${target}_image -> /${edited.outPath}.\n${regenMsg ?? ''}`;
        }
        return `${edited.summary}\nUpdated scene "${sc.id}" ${target}_image -> /${edited.outPath}. Re-run with action "regenerate_scene" (or pass regenerate: true) to animate the updated frame.`;
      }

      if (action === 'replace_scene') {
        const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
        if (key === undefined) throw new Error('scene_id is required for replace_scene');
        const idx = findSceneIndex(proj, key);
        if (idx < 0) throw new Error(`scene "${String(key)}" not found in /${projectPath}`);
        pushProjectUndo(vfs, projectPath, `replace_scene:${proj.scenes[idx]!.id}`, proj);
        const sc = proj.scenes[idx]!;
        const prevClip = sc.clipPath;
        if (optStr(input, 'clip_path')) sc.clipPath = normalizePath(optStr(input, 'clip_path')!);
        if (optStr(input, 'start_image')) sc.startImage = normalizePath(optStr(input, 'start_image')!);
        if (optStr(input, 'end_image')) sc.endImage = normalizePath(optStr(input, 'end_image')!);
        if (optStr(input, 'prompt')) sc.prompt = optStr(input, 'prompt');
        if (optStr(input, 'model')) sc.model = optStr(input, 'model');
        if (optNum(input, 'seed') !== undefined) sc.seed = Math.round(optNum(input, 'seed')!);
        if (optNum(input, 'seconds') !== undefined) sc.seconds = optNum(input, 'seconds');
        if (typeof input.audio === 'boolean') sc.audio = input.audio;
        if (optNum(input, 'audio_offset') !== undefined) sc.audioOffset = optNum(input, 'audio_offset');
        if (parseSoundtrackMode(input.soundtrack_mode)) sc.soundtrackMode = parseSoundtrackMode(input.soundtrack_mode);
        if (optStr(input, 'say') || optStr(input, 'dialogue_audio') || optStr(input, 'voice')) {
          sc.dialogue = {
            ...(sc.dialogue ?? { text: '' }),
            ...(optStr(input, 'say') ? { text: optStr(input, 'say')! } : {}),
            ...(optStr(input, 'voice') ? { voice: optStr(input, 'voice')! } : {}),
            ...(optStr(input, 'dialogue_audio') ? { audioPath: normalizePath(optStr(input, 'dialogue_audio')!) } : {}),
          };
        }
        if (sc.clipPath && sc.clipPath !== prevClip) {
          sc.status = 'generated';
          sc.history = [...(sc.history ?? []), { at: new Date().toISOString(), clipPath: sc.clipPath, prompt: sc.prompt, seed: sc.seed, notes: `replaced ${prevClip ?? '(empty)'}` }].slice(-12);
        }
        writeVideoProject(vfs, projectPath, proj);
        return `Updated scene "${sc.id}" in /${projectPath}.\n${formatProjectSummary(proj, projectPath)}`;
      }

      if (action === 'regenerate_scene') {
        const media = ctx.media?.();
        if (!media || !mediaReady(media).video) throw new Error('no video service is set up');
        const sceneKey = optStr(input, 'scene_id') ?? optNum(input, 'scene_id');
  const key = sceneKey ?? optNum(input, 'index');
        if (key === undefined) throw new Error('scene_id is required for regenerate_scene');
        const idx = findSceneIndex(proj, key);
        if (idx < 0) throw new Error(`scene "${String(key)}" not found in /${projectPath}`);
        const sc = proj.scenes[idx]!;
        const budget = optNum(input, 'revision_budget') !== undefined ? clampBudget(optNum(input, 'revision_budget')) : proj.revisionBudget;
        proj.revisionBudget = budget;
        if (sc.revisions >= budget && input.force !== true) {
          throw new Error(
            `scene "${sc.id}" has reached its revision budget (${sc.revisions}/${budget}). ` +
            'Accept the current clip or pass force: true if the user explicitly asked for another attempt.',
          );
        }
        const prompt = optStr(input, 'prompt') ?? sc.prompt;
        if (!prompt) throw new Error(`scene "${sc.id}" has no prompt stored — pass prompt`);
        const outPath = normalizePath(optStr(input, 'clip_path') ?? sc.clipPath ?? `${dir ? `${dir}/` : ''}clips/${sc.id}.mp4`);
        const startPath = optStr(input, 'start_image') ?? sc.startImage;
        const endPath = optStr(input, 'end_image') ?? sc.endImage;
        const startImage = startPath && vfs.exists(`/${normalizePath(startPath)}`) ? asMediaFile(vfs, startPath, 'image') : undefined;
        const endImage = endPath && vfs.exists(`/${normalizePath(endPath)}`) ? asMediaFile(vfs, endPath, 'image') : undefined;
        const storyDir = storyFolder(vfs, outPath);
        const fallbackDlg =
          !sc.dialogue?.text && storyDir !== null
            ? findShotDialogue(vfs, { storyDir, path: outPath, shot: sc.shot }).dialogue
            : undefined;
        const storedDlg = sc.dialogue?.text ? sc.dialogue : fallbackDlg;
        const dlgAudioPath = optStr(input, 'dialogue_audio') ?? sc.dialogue?.audioPath;
        const sayText = optStr(input, 'say') ?? (!dlgAudioPath ? storedDlg?.text : undefined);
        const transcript = optStr(input, 'say') ?? storedDlg?.text;
        const voiceName = optStr(input, 'voice') ?? storedDlg?.voice ?? storedDlg?.speaker;
        const useAudioFile = dlgAudioPath && vfs.exists(`/${normalizePath(dlgAudioPath)}`) ? asMediaFile(vfs, dlgAudioPath, 'audio') : undefined;
        const nativeAudio = typeof input.audio === 'boolean' ? input.audio : (sayText || useAudioFile ? undefined : sc.audio);
        const audioOffset = optNum(input, 'audio_offset') ?? sc.audioOffset;
        const soundtrackMode = parseSoundtrackMode(input.soundtrack_mode) ?? sc.soundtrackMode;
        const seed = optNum(input, 'seed') !== undefined
          ? Math.round(optNum(input, 'seed')!)
          : sc.seed !== undefined
            ? sc.seed + 1
            : undefined;
        const model = optStr(input, 'model') ?? sc.model ?? defaultMediaModel(media, 'video');
        const modelInfo = media.videoModels.find((m) => m.id === model);
        // Never clamp spoken dialogue with a stale `seconds` value unless explicitly requested.
        const seconds = optNum(input, 'seconds') ?? (sayText || useAudioFile ? undefined : sc.seconds);
        const cleanRegen = applyNoSubtitleDefaults({
          prompt,
          negativePrompt: optStr(input, 'negative_prompt'),
          modelInfo,
          hasSpeech: Boolean(sayText || useAudioFile),
        });

        ctx.progress?.(`regenerating scene ${sc.id} (attempt ${sc.revisions + 1}/${budget})…`);
        const res = await generateVideo(media, {
          prompt: cleanRegen.prompt,
          model,
          seconds,
          startImage,
          endImage,
          negativePrompt: cleanRegen.negativePrompt,
          nativeAudio,
          seed,
          audioOffset,
          soundtrackMode,
          speech: !useAudioFile && sayText ? { input: sayText, voice: voiceFor(vfs, voiceName), instructions: optStr(input, 'voice_description') } : undefined,
          audio: useAudioFile,
          transcript: useAudioFile ? transcript : undefined,
        }, (m) => ctx.progress?.(m), ctx.signal);

        vfs.writeFile(`/${outPath}`, res.bytes, { parents: true });
        ctx.outFiles.push(outPath);

        const actualSecs = res.seconds ? Number(res.seconds) : undefined;
        sc.clipPath = outPath;
        sc.prompt = prompt;
        sc.model = res.model;
        sc.seed = res.seed;
        if (actualSecs && Number.isFinite(actualSecs)) sc.seconds = actualSecs;
        if (startPath) sc.startImage = normalizePath(startPath);
        if (endPath) sc.endImage = normalizePath(endPath);
        sc.audio = nativeAudio;
        sc.audioOffset = audioOffset;
        sc.soundtrackMode = soundtrackMode;
        if (sayText || useAudioFile) {
          sc.dialogue = { ...(sc.dialogue ?? { text: transcript ?? '' }), text: transcript ?? '', ...(voiceName ? { voice: voiceName } : {}), ...(dlgAudioPath ? { audioPath: normalizePath(dlgAudioPath) } : {}) };
        }
        sc.revisions += 1;
        sc.status = 'generated';
        sc.history = [...(sc.history ?? []), { at: new Date().toISOString(), clipPath: outPath, prompt, seed: res.seed, model: res.model }].slice(-12);
        pushProjectUndo(vfs, projectPath, `regenerate_scene:${sc.id}`, readVideoProject(vfs, projectPath) ?? proj);
        writeVideoProject(vfs, projectPath, proj);

        const audit = await runProgrammaticClipAudit(vfs, outPath, {
          hasSpeech: Boolean(sayText || useAudioFile),
          audioPath: dlgAudioPath ? normalizePath(dlgAudioPath) : undefined,
        });
        if (audit?.failedReason) {
          recordProgrammaticRedo(vfs, outPath, audit.failedReason, { shot: sc.shot, prompt, say: transcript, model: res.model });
        }
        if (ctx.images !== false && ctx.outVideoReview) {
          const story = storyFolder(vfs, outPath);
          const reviews = readReviews(vfs);
          const before = reviews[outPath]?.media === 'video' ? reviews[outPath] : undefined;
          const fix = before?.verdict === 'redo' ? before.notes : before?.verdict === 'waiting' ? before.fix : undefined;
          reviews[outPath] = {
            hash: contentHash(res.bytes),
            verdict: 'waiting',
            media: 'video',
            redos: before?.redos ?? 0,
            shot: sc.shot,
            prompt,
            startImage: sc.startImage,
            endImage: sc.endImage,
            say: sayText,
            soundtrack: dlgAudioPath ? normalizePath(dlgAudioPath) : undefined,
            model: res.model,
            ...(fix ? { fix } : {}),
          };
          writeReviews(vfs, reviews);
          ctx.outVideoReview.push({
            path: outPath,
            shot: sc.shot,
            prompt,
            startImage: sc.startImage,
            endImage: sc.endImage,
            say: sayText,
            soundtrack: dlgAudioPath ? normalizePath(dlgAudioPath) : undefined,
            model: res.model,
            story,
            ...(fix ? { fix } : {}),
          });
        }
        return [
          `Regenerated scene "${sc.id}" -> /${outPath} (revision ${sc.revisions}/${budget}, ${res.seconds ?? '?'} s, ${res.size ?? 'MP4'}, model ${res.model}${res.seed !== undefined ? `, seed ${res.seed}` : ''}).`,
          audit?.note ?? '',
          'Other scenes in project.json are untouched — edit/recreate the scene image anytime with `edit_scene_frame`, tweak timing with `edit_timeline`, or run `render_preview` / `render`.',
        ].filter(Boolean).join('\n');
      }

      if (action === 'edit_timeline') {
        const before = JSON.parse(JSON.stringify(proj)) as VideoProject;
        const note = applyTimelineOp(vfs, proj, input);
        pushProjectUndo(vfs, projectPath, `edit_timeline:${note}`, before);
        writeVideoProject(vfs, projectPath, proj);
        return `Timeline updated (${note}) in /${projectPath}.\n${formatProjectSummary(proj, projectPath)}`;
      }

      if (action === 'edit_audio') {
        const op = optStr(input, 'op');
        if (op === 'clear') {
          pushProjectUndo(vfs, projectPath, 'edit_audio:clear', proj);
          const count = proj.audioTracks.length;
          proj.audioTracks = [];
          writeVideoProject(vfs, projectPath, proj);
          return `Cleared ${count} audio track${count === 1 ? '' : 's'}.\n${formatProjectSummary(proj, projectPath)}`;
        }
        const trackId = optStr(input, 'track_id');
        if (input.remove === true || op === 'remove') {
          if (!trackId) throw new Error('track_id is required to remove an audio track');
          const before = proj.audioTracks.length;
          const snap = JSON.parse(JSON.stringify(proj)) as VideoProject;
          proj.audioTracks = proj.audioTracks.filter((t) => t.id.toLowerCase() !== trackId.toLowerCase());
          if (proj.audioTracks.length === before) throw new Error(`audio track "${trackId}" not found`);
          pushProjectUndo(vfs, projectPath, `edit_audio:remove:${trackId}`, snap);
          writeVideoProject(vfs, projectPath, proj);
          return `Removed audio track "${trackId}".\n${formatProjectSummary(proj, projectPath)}`;
        }
        const existing = trackId ? proj.audioTracks.find((t) => t.id.toLowerCase() === trackId.toLowerCase()) : undefined;
        const trackPath = optStr(input, 'track_path') ?? optStr(input, 'clip_path') ?? existing?.path;
        if (!trackPath) throw new Error('track_path is required to add an audio track');
        const newId = optStr(input, 'new_id');
        if (newId && existing && proj.audioTracks.some((t) => t !== existing && t.id.toLowerCase() === newId.toLowerCase())) {
          throw new Error(`audio track id "${newId}" already exists`);
        }
        const kindRaw = optStr(input, 'kind');
        const kind: ProjectAudioTrack['kind'] =
          kindRaw === 'dialogue' || kindRaw === 'music' || kindRaw === 'sfx' || kindRaw === 'ambience'
            ? kindRaw
            : (existing?.kind ?? 'sfx');
        const anchorRaw = optStr(input, 'anchor');
        const anchor: ProjectAudioTrack['anchor'] =
          anchorRaw === 'start' || anchorRaw === 'end' || anchorRaw === 'motion_peak'
            ? anchorRaw
            : existing?.anchor;
        const atClipRaw = input.at_clip !== undefined ? (typeof input.at_clip === 'number' ? input.at_clip : optStr(input, 'at_clip')) : existing?.atClip;
        const track: ProjectAudioTrack = {
          ...(existing ?? {}),
          id: newId ?? trackId ?? normalizePath(trackPath).split('/').pop()!.replace(/\.[a-z0-9]+$/i, ''),
          kind,
          path: normalizePath(trackPath),
          at: optNum(input, 'at') ?? existing?.at,
          atClip: atClipRaw,
          anchor,
          offset: optNum(input, 'offset') ?? existing?.offset,
          peakWindow: parsePeakWindow(input.peak_window) ?? existing?.peakWindow,
          alignPeak: typeof input.align_peak === 'boolean' ? input.align_peak : existing?.alignPeak,
          start: optNum(input, 'start') ?? existing?.start,
          end: optNum(input, 'end') ?? existing?.end,
          volume: optNum(input, 'volume') ?? existing?.volume,
          muted: typeof input.muted === 'boolean' ? input.muted : (typeof input.mute === 'boolean' ? input.mute : existing?.muted),
          speed: optNum(input, 'speed') !== undefined ? Math.max(0.25, Math.min(4, optNum(input, 'speed')!)) : existing?.speed,
          reverse: typeof input.reverse === 'boolean' ? input.reverse : existing?.reverse,
          pan: optNum(input, 'pan') !== undefined ? Math.max(-1, Math.min(1, optNum(input, 'pan')!)) : existing?.pan,
          fadeIn: optNum(input, 'fade_in') ?? existing?.fadeIn,
          fadeOut: optNum(input, 'fade_out') ?? existing?.fadeOut,
          loop: typeof input.loop === 'boolean' ? input.loop : existing?.loop,
          until: optNum(input, 'until') ?? existing?.until,
          duck: optNum(input, 'duck') ?? existing?.duck,
        };
        if (input.at !== undefined && input.at_clip === undefined) {
          delete track.atClip;
          delete track.anchor;
        }
        pushProjectUndo(vfs, projectPath, `edit_audio:${track.id}`, proj);
        if (newId && existing && existing.id.toLowerCase() !== newId.toLowerCase()) {
          proj.audioTracks = proj.audioTracks.filter((t) => t !== existing);
        }
        upsertAudioTrack(proj, track);
        writeVideoProject(vfs, projectPath, proj);
        return `Saved audio track "${track.id}" in /${projectPath}.\n${formatProjectSummary(proj, projectPath)}`;
      }

      if (action === 'edit_overlay') {
        const op = optStr(input, 'op') ?? 'upsert';
        if (op === 'clear') {
          pushProjectUndo(vfs, projectPath, 'edit_overlay:clear', proj);
          const count = proj.overlays.length;
          proj.overlays = [];
          writeVideoProject(vfs, projectPath, proj);
          return `Cleared ${count} overlay${count === 1 ? '' : 's'}.\n${formatProjectSummary(proj, projectPath)}`;
        }
        if (op === 'auto_captions') {
          const posRaw = optStr(input, 'position') as TextPosition | undefined;
          const animRaw = optStr(input, 'animation') as TextAnimation | undefined;
          const generated = buildAutoCaptionOverlays(proj, {
            position: posRaw && TEXT_POSITIONS.has(posRaw) ? posRaw : undefined,
            size: optNum(input, 'size'),
            color: optStr(input, 'color'),
            background: optStr(input, 'background'),
            strokeColor: optStr(input, 'stroke_color'),
            strokeWidth: optNum(input, 'stroke_width'),
            bold: typeof input.bold === 'boolean' ? input.bold : undefined,
            animation: animRaw && TEXT_ANIMS.has(animRaw) ? animRaw : undefined,
          });
          if (!generated.length) throw new Error('no enabled scenes have dialogue.text to caption');
          pushProjectUndo(vfs, projectPath, 'edit_overlay:auto_captions', proj);
          for (const cap of generated) upsertOverlay(proj, cap);
          writeVideoProject(vfs, projectPath, proj);
          return `Added/updated ${generated.length} clip-anchored dialogue caption${generated.length === 1 ? '' : 's'} in /${projectPath}.\n${formatProjectSummary(proj, projectPath)}`;
        }
        const ovId = optStr(input, 'overlay_id');
        if (input.remove === true || op === 'remove') {
          if (!ovId) throw new Error('overlay_id is required to remove an overlay');
          const snap = JSON.parse(JSON.stringify(proj)) as VideoProject;
          const before = proj.overlays.length;
          proj.overlays = proj.overlays.filter((o) => o.id.toLowerCase() !== ovId.toLowerCase());
          if (proj.overlays.length === before) throw new Error(`overlay "${ovId}" not found`);
          pushProjectUndo(vfs, projectPath, `edit_overlay:remove:${ovId}`, snap);
          writeVideoProject(vfs, projectPath, proj);
          return `Removed overlay "${ovId}".\n${formatProjectSummary(proj, projectPath)}`;
        }
        const existing = ovId ? proj.overlays.find((o) => o.id.toLowerCase() === ovId.toLowerCase()) : undefined;
        const newId = optStr(input, 'new_id');
        if (newId && existing && proj.overlays.some((o) => o !== existing && o.id.toLowerCase() === newId.toLowerCase())) {
          throw new Error(`overlay id "${newId}" already exists`);
        }
        const imgPath = optStr(input, 'image_path') ?? existing?.imagePath;
        const kind: 'text' | 'image' =
          input.kind === 'image' ? 'image'
          : input.kind === 'text' ? 'text'
          : (existing?.kind ?? (imgPath && !optStr(input, 'text') ? 'image' : 'text'));
        const textVal = typeof input.text === 'string' ? input.text : existing?.text;
        if (kind === 'text' && !textVal?.trim()) throw new Error('text is required for a text overlay');
        if (kind === 'image' && !imgPath) throw new Error('image_path is required for an image overlay');
        const posRaw = optStr(input, 'position') as TextPosition | undefined;
        const animRaw = optStr(input, 'animation') as TextAnimation | undefined;
        const alignRaw = optStr(input, 'align');
        const laRaw = optStr(input, 'layer_anchor');
        const atClipRaw = input.at_clip !== undefined ? (typeof input.at_clip === 'number' ? input.at_clip : optStr(input, 'at_clip')) : existing?.atClip;
        const overlay: ProjectOverlay = {
          ...(existing ?? {}),
          id: newId ?? ovId ?? `ov-${proj.overlays.length + 1}`,
          kind,
          start: optNum(input, 'start') ?? existing?.start,
          end: optNum(input, 'end') ?? existing?.end,
          duration: optNum(input, 'duration') ?? existing?.duration,
          atClip: atClipRaw,
          anchor: input.anchor === 'end' ? 'end' : input.anchor === 'start' ? 'start' : existing?.anchor,
          offset: optNum(input, 'offset') ?? existing?.offset,
          fadeIn: optNum(input, 'fade_in') ?? existing?.fadeIn,
          fadeOut: optNum(input, 'fade_out') ?? existing?.fadeOut,
          opacity: optNum(input, 'opacity') ?? existing?.opacity,
          disabled: typeof input.disabled === 'boolean' ? input.disabled : existing?.disabled,
          ...(kind === 'text'
            ? {
                text: textVal,
                position: posRaw && TEXT_POSITIONS.has(posRaw) ? posRaw : existing?.position,
                x: optNum(input, 'x') ?? existing?.x,
                y: optNum(input, 'y') ?? existing?.y,
                normalized: typeof input.normalized === 'boolean' ? input.normalized : existing?.normalized,
                size: optNum(input, 'size') ?? existing?.size,
                font: optStr(input, 'font') ?? existing?.font,
                bold: typeof input.bold === 'boolean' ? input.bold : existing?.bold,
                italic: typeof input.italic === 'boolean' ? input.italic : existing?.italic,
                color: optStr(input, 'color') ?? existing?.color,
                strokeColor: optStr(input, 'stroke_color') ?? existing?.strokeColor,
                strokeWidth: optNum(input, 'stroke_width') ?? existing?.strokeWidth,
                background: optStr(input, 'background') ?? existing?.background,
                padding: optNum(input, 'padding') ?? existing?.padding,
                radius: optNum(input, 'radius') ?? existing?.radius,
                align: alignRaw === 'left' || alignRaw === 'center' || alignRaw === 'right' ? alignRaw : existing?.align,
                maxWidth: optNum(input, 'max_width') ?? existing?.maxWidth,
                shadow: typeof input.shadow === 'boolean' ? input.shadow : existing?.shadow,
                animation: animRaw && TEXT_ANIMS.has(animRaw) ? animRaw : existing?.animation,
              }
            : {
                imagePath: normalizePath(imgPath!),
                x: optNum(input, 'x') ?? existing?.x,
                y: optNum(input, 'y') ?? existing?.y,
                width: optNum(input, 'width') ?? existing?.width,
                height: optNum(input, 'height') ?? existing?.height,
                normalized: typeof input.normalized === 'boolean' ? input.normalized : existing?.normalized,
                layerAnchor: laRaw && LAYER_ANCHORS.has(laRaw) ? (laRaw as ProjectOverlay['layerAnchor']) : existing?.layerAnchor,
                rotate: optNum(input, 'rotate') ?? existing?.rotate,
                flip: parseFlip(input.flip) ?? existing?.flip,
                radius: optNum(input, 'radius') ?? existing?.radius,
              }),
        };
        if (input.start !== undefined && input.at_clip === undefined) {
          delete overlay.atClip;
          delete overlay.anchor;
        }
        pushProjectUndo(vfs, projectPath, `edit_overlay:${overlay.id}`, proj);
        if (newId && existing && existing.id.toLowerCase() !== newId.toLowerCase()) {
          proj.overlays = proj.overlays.filter((o) => o !== existing);
        }
        upsertOverlay(proj, overlay);
        writeVideoProject(vfs, projectPath, proj);
        return `Saved ${kind} overlay "${overlay.id}" in /${projectPath}.\n${formatProjectSummary(proj, projectPath)}`;
      }

      if (action === 'render_preview' || action === 'render') {
        const isPreview = action === 'render_preview';
        const outPath = normalizePath(optStr(input, 'output') ?? (isPreview ? proj.previewPath : proj.outputPath));
        const ext = outPath.split('.').pop()?.toLowerCase();
        const format = ext === 'webm' ? 'webm' : 'mp4';
        const { clips, audio, overlays } = renderProjectClips(vfs, proj, isPreview || input.force === true);
        const edit = await import('../media/edit');
        ctx.progress?.(isPreview ? `rendering low-res preview /${outPath}…` : `rendering /${outPath}…`);
        const res = await edit.compose({
          clips,
          audio,
          overlays: overlays.length ? overlays : undefined,
          output: format,
          preview: isPreview,
          width: isPreview ? optNum(input, 'width') : (optNum(input, 'width') ?? proj.width),
          height: isPreview ? optNum(input, 'height') : (optNum(input, 'height') ?? proj.height),
          fps: isPreview ? optNum(input, 'fps') : (optNum(input, 'fps') ?? proj.fps),
          fit: proj.fit ?? 'contain',
          background: optStr(input, 'background') ?? proj.background,
          clipAudio: proj.keepClipAudio !== false,
          volume: optNum(input, 'volume') ?? proj.masterVolume,
        }, (m) => ctx.progress?.(m));
        vfs.writeFile(`/${outPath}`, res.bytes, { parents: true });
        ctx.outFiles.push(outPath);
        return formatComposeSummary(outPath, res, isPreview);
      }

      throw new Error(`unknown video_project action "${action}"`);
    }

    default:
      return null;
  }
}
