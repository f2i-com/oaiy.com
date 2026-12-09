/**
 * Deterministic in-browser image editing & shared text/overlay rendering via Canvas2D.
 *
 * Powers instant zero-VRAM operations in `edit_image` (create title cards, crop,
 * resize, pad/letterbox to aspect ratio, rotate, flip, color/filter adjustments,
 * vignette, rounded corners, multi-layer image compositing, and styled text
 * overlays) and shares text/filter/crop helpers with `media/edit.ts` so video
 * overlays and per-clip color/crop edits stay consistent.
 */

export interface RectInput {
  x: number;
  y: number;
  width: number;
  height: number;
  /** Treat values as normalized fractions in `[0, 1]` (auto-inferred when all values are <= 1). */
  normalized?: boolean;
}

export interface PixelRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ImageAdjust {
  /** Multiplier (`1` = unchanged, `0.5` = darker, `1.5` = brighter). */
  brightness?: number;
  /** Multiplier (`1` = unchanged, `1.3` = punchier). */
  contrast?: number;
  /** Multiplier (`1` = unchanged, `0` = desaturated, `1.6` = vivid). */
  saturation?: number;
  /** Hue rotation in degrees (`-180` to `180`). */
  hue?: number;
  /** Gaussian blur radius in pixels (`0` to `64`). */
  blur?: number;
  /** Grayscale amount (`0` to `1`, or `true` -> `1`). */
  grayscale?: number | boolean;
  /** Sepia amount (`0` to `1`, or `true` -> `1`). */
  sepia?: number | boolean;
  /** Invert amount (`0` to `1`, or `true` -> `1`). */
  invert?: number | boolean;
  /** Global opacity multiplier (`0` to `1`). */
  opacity?: number;
  /** Edge darkening vignette strength (`0` to `1`). */
  vignette?: number;
}

export type FlipMode = 'horizontal' | 'vertical' | 'both';

export interface ResizeSpec {
  width?: number;
  height?: number;
  maxSide?: number;
  scale?: number;
  fit?: 'contain' | 'cover' | 'fill';
  background?: string;
}

export interface PadSpec {
  top?: number;
  right?: number;
  bottom?: number;
  left?: number;
  /** Target aspect ratio, e.g. `"16:9"`, `"9:16"`, `"1:1"`, or numeric `1.777`. */
  aspect?: string | number;
  color?: string;
}

export interface CreateCanvasSpec {
  width: number;
  height: number;
  background?: string;
  gradient?: {
    from: string;
    to: string;
    angle?: number;
  };
}

export interface ImageLayerSpec {
  bytes: Uint8Array;
  mime: string;
  /** Position in pixels or normalized `0..1` (auto-inferred when `|v| <= 1`). */
  x?: number;
  y?: number;
  /** Size in pixels or normalized `0..1` of canvas width/height. Omit one side to preserve aspect ratio. */
  width?: number;
  height?: number;
  normalized?: boolean;
  /** Which corner/point of the layer aligns to `(x, y)` (default `'top_left'`, or `'center'`). */
  anchor?: 'top_left' | 'center' | 'top_right' | 'bottom_left' | 'bottom_right';
  opacity?: number;
  rotate?: number;
  flip?: FlipMode;
  blend?: GlobalCompositeOperation;
  /** Optional corner rounding radius in pixels. */
  radius?: number;
}

export type TextPosition =
  | 'top'
  | 'center'
  | 'bottom'
  | 'lower_third'
  | 'top_left'
  | 'top_right'
  | 'bottom_left'
  | 'bottom_right';

export type TextAnimation = 'none' | 'pop' | 'slide_up' | 'typewriter';

export interface TextOverlayStyle {
  text: string;
  position?: TextPosition;
  /** Explicit x/y in pixels or normalized `[0, 1]`. Overrides `position` when provided. */
  x?: number;
  y?: number;
  normalized?: boolean;
  /** Font size in pixels (default scales with canvas height, ~5.5% capped sensibly). */
  size?: number;
  font?: string;
  bold?: boolean;
  italic?: boolean;
  color?: string;
  strokeColor?: string;
  strokeWidth?: number;
  background?: string;
  padding?: number;
  radius?: number;
  align?: 'left' | 'center' | 'right';
  /** Max text box width in pixels or normalized `[0, 1]` (default `0.88` of canvas width). */
  maxWidth?: number;
  shadow?: boolean;
  opacity?: number;
  lineHeight?: number;
  animation?: TextAnimation;
}

export interface ImageEditOps {
  create?: CreateCanvasSpec;
  crop?: RectInput;
  rotate?: number;
  rotateBackground?: string;
  flip?: FlipMode;
  resize?: ResizeSpec;
  pad?: PadSpec;
  adjust?: ImageAdjust;
  roundCorners?: number;
  layers?: ImageLayerSpec[];
  texts?: TextOverlayStyle[];
  format?: 'png' | 'jpeg' | 'webp';
  quality?: number;
}

export interface ImageEditResult {
  bytes: Uint8Array;
  width: number;
  height: number;
  format: 'png' | 'jpeg' | 'webp';
  applied: string[];
}

const MAX_CANVAS_SIDE = 8192;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

const unitOrBool = (v: number | boolean | undefined): number => {
  if (v === true) return 1;
  if (v === false || v === undefined || !Number.isFinite(v)) return 0;
  return clamp(v, 0, 1);
};

/** Parse an aspect ratio like `"16:9"`, `"9/16"`, `"1.77"`, or numeric `1.777`. */
export function parseAspectRatio(raw: string | number | undefined): number | null {
  if (typeof raw === 'number') return Number.isFinite(raw) && raw > 0 ? raw : null;
  if (typeof raw !== 'string') return null;
  const s = raw.trim();
  if (!s) return null;
  const sep = s.match(/^(\d+(?:\.\d+)?)\s*[:/xX]\s*(\d+(?:\.\d+)?)$/);
  if (sep) {
    const a = Number(sep[1]);
    const b = Number(sep[2]);
    return a > 0 && b > 0 ? a / b : null;
  }
  const n = Number(s);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** Resolve pixel or normalized `[0, 1]` rect clamped inside `[0, sw] × [0, sh]`. */
export function resolveRect(rect: RectInput, sw: number, sh: number): PixelRect {
  const isNorm =
    rect.normalized === true ||
    (rect.normalized !== false &&
      rect.x >= 0 &&
      rect.y >= 0 &&
      rect.width > 0 &&
      rect.height > 0 &&
      rect.x <= 1 &&
      rect.y <= 1 &&
      rect.width <= 1 &&
      rect.height <= 1);
  const rx = isNorm ? rect.x * sw : rect.x;
  const ry = isNorm ? rect.y * sh : rect.y;
  const rw = isNorm ? rect.width * sw : rect.width;
  const rh = isNorm ? rect.height * sh : rect.height;
  const x = clamp(Math.round(rx), 0, Math.max(0, sw - 1));
  const y = clamp(Math.round(ry), 0, Math.max(0, sh - 1));
  const width = clamp(Math.round(rw), 1, Math.max(1, sw - x));
  const height = clamp(Math.round(rh), 1, Math.max(1, sh - y));
  return { x, y, width, height };
}

/** Build a safe Canvas2D `filter` string from an `ImageAdjust` object (`"none"` when unchanged). */
export function buildCssFilter(adjust?: ImageAdjust): string {
  if (!adjust) return 'none';
  const parts: string[] = [];
  if (adjust.brightness !== undefined && Number.isFinite(adjust.brightness) && adjust.brightness !== 1) {
    parts.push(`brightness(${clamp(adjust.brightness, 0, 5).toFixed(3)})`);
  }
  if (adjust.contrast !== undefined && Number.isFinite(adjust.contrast) && adjust.contrast !== 1) {
    parts.push(`contrast(${clamp(adjust.contrast, 0, 5).toFixed(3)})`);
  }
  if (adjust.saturation !== undefined && Number.isFinite(adjust.saturation) && adjust.saturation !== 1) {
    parts.push(`saturate(${clamp(adjust.saturation, 0, 5).toFixed(3)})`);
  }
  if (adjust.hue !== undefined && Number.isFinite(adjust.hue) && adjust.hue !== 0) {
    parts.push(`hue-rotate(${clamp(adjust.hue, -360, 360).toFixed(1)}deg)`);
  }
  const gray = unitOrBool(adjust.grayscale);
  if (gray > 0) parts.push(`grayscale(${gray.toFixed(3)})`);
  const sep = unitOrBool(adjust.sepia);
  if (sep > 0) parts.push(`sepia(${sep.toFixed(3)})`);
  const inv = unitOrBool(adjust.invert);
  if (inv > 0) parts.push(`invert(${inv.toFixed(3)})`);
  if (adjust.blur !== undefined && Number.isFinite(adjust.blur) && adjust.blur > 0) {
    parts.push(`blur(${clamp(adjust.blur, 0, 64).toFixed(2)}px)`);
  }
  return parts.length ? parts.join(' ') : 'none';
}

/** Compute destination canvas size and source/dest draw rects for `resize`. */
export function computeResizeLayout(
  sw: number,
  sh: number,
  spec: ResizeSpec,
): { outW: number; outH: number; sx: number; sy: number; sw: number; sh: number; dx: number; dy: number; dw: number; dh: number } {
  let outW = sw;
  let outH = sh;
  if (spec.scale !== undefined && Number.isFinite(spec.scale) && spec.scale > 0) {
    outW = Math.round(sw * spec.scale);
    outH = Math.round(sh * spec.scale);
  } else if (spec.width && spec.height) {
    outW = Math.round(spec.width);
    outH = Math.round(spec.height);
  } else if (spec.width) {
    outW = Math.round(spec.width);
    outH = Math.round((sh * outW) / Math.max(1, sw));
  } else if (spec.height) {
    outH = Math.round(spec.height);
    outW = Math.round((sw * outH) / Math.max(1, sh));
  }
  if (spec.maxSide && spec.maxSide > 0 && Math.max(outW, outH) > spec.maxSide) {
    const k = spec.maxSide / Math.max(outW, outH);
    outW = Math.round(outW * k);
    outH = Math.round(outH * k);
  }
  outW = clamp(outW, 1, MAX_CANVAS_SIDE);
  outH = clamp(outH, 1, MAX_CANVAS_SIDE);

  const fit = spec.fit ?? 'contain';
  if (fit === 'fill') {
    return { outW, outH, sx: 0, sy: 0, sw, sh, dx: 0, dy: 0, dw: outW, dh: outH };
  }
  if (fit === 'cover') {
    const scale = Math.max(outW / sw, outH / sh);
    const cropW = outW / scale;
    const cropH = outH / scale;
    return {
      outW,
      outH,
      sx: (sw - cropW) / 2,
      sy: (sh - cropH) / 2,
      sw: cropW,
      sh: cropH,
      dx: 0,
      dy: 0,
      dw: outW,
      dh: outH,
    };
  }
  const scale = Math.min(outW / sw, outH / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  return {
    outW,
    outH,
    sx: 0,
    sy: 0,
    sw,
    sh,
    dx: (outW - dw) / 2,
    dy: (outH - dh) / 2,
    dw,
    dh,
  };
}

/** Compute padded output size and image offset from explicit margins and/or target `aspect`. */
export function computePaddedDimensions(
  sw: number,
  sh: number,
  pad: PadSpec,
): { outW: number; outH: number; ox: number; oy: number } {
  let top = Math.max(0, Math.round(pad.top ?? 0));
  let right = Math.max(0, Math.round(pad.right ?? 0));
  let bottom = Math.max(0, Math.round(pad.bottom ?? 0));
  let left = Math.max(0, Math.round(pad.left ?? 0));
  let outW = sw + left + right;
  let outH = sh + top + bottom;

  const target = parseAspectRatio(pad.aspect);
  if (target && outW > 0 && outH > 0) {
    const current = outW / outH;
    if (current < target - 1e-4) {
      const neededW = Math.round(outH * target);
      const extra = Math.max(0, neededW - outW);
      left += Math.floor(extra / 2);
      right += Math.ceil(extra / 2);
      outW += extra;
    } else if (current > target + 1e-4) {
      const neededH = Math.round(outW / target);
      const extra = Math.max(0, neededH - outH);
      top += Math.floor(extra / 2);
      bottom += Math.ceil(extra / 2);
      outH += extra;
    }
  }
  return {
    outW: clamp(outW, 1, MAX_CANVAS_SIDE),
    outH: clamp(outH, 1, MAX_CANVAS_SIDE),
    ox: left,
    oy: top,
  };
}

/** Word-wrap multiline text using a custom width-measurement callback. */
export function wrapTextLines(
  text: string,
  maxWidth: number,
  measure: (sample: string) => number,
): string[] {
  const out: string[] = [];
  const paragraphs = text.replace(/\r\n/g, '\n').split('\n');
  for (const para of paragraphs) {
    const trimmed = para.trim();
    if (!trimmed) {
      out.push('');
      continue;
    }
    const words = trimmed.split(/\s+/);
    let line = words[0]!;
    for (let i = 1; i < words.length; i++) {
      const next = `${line} ${words[i]}`;
      if (measure(next) <= maxWidth) {
        line = next;
      } else {
        out.push(line);
        line = words[i]!;
      }
    }
    out.push(line);
  }
  return out;
}

/** Draw a subtle radial edge-darkening vignette onto `ctx`. */
export function drawVignette(
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D,
  w: number,
  h: number,
  strength: number,
): void {
  const s = clamp(strength, 0, 1);
  if (s <= 0) return;
  const cx = w / 2;
  const cy = h / 2;
  const rInner = Math.min(w, h) * 0.28;
  const rOuter = Math.hypot(cx, cy) * 1.02;
  const grad = ctx.createRadialGradient(cx, cy, rInner, cx, cy, rOuter);
  grad.addColorStop(0, 'rgba(0,0,0,0)');
  grad.addColorStop(0.65, `rgba(0,0,0,${(s * 0.28).toFixed(3)})`);
  grad.addColorStop(1, `rgba(0,0,0,${(s * 0.85).toFixed(3)})`);
  ctx.save();
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);
  ctx.restore();
}

function roundedRectPath(
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = clamp(r, 0, Math.min(w, h) / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

/**
 * Draw a styled wrapped text overlay (caption, title card, meme label, lower-third).
 * Shared by `edit_image` and `media/edit.ts` video overlays.
 * `progress` is in `[0, 1]` over the overlay's visible span (for animations).
 */
export function renderTextOverlay(
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D,
  style: TextOverlayStyle,
  w: number,
  h: number,
  progress = 1,
  extraAlpha = 1,
): void {
  const rawText = String(style.text ?? '');
  if (!rawText.trim()) return;
  const anim = style.animation ?? 'none';
  const p = clamp(progress, 0, 1);
  const shownText =
    anim === 'typewriter'
      ? rawText.slice(0, Math.max(1, Math.ceil(rawText.length * clamp(p * 1.25, 0, 1))))
      : rawText;

  const fontSize = Math.max(10, Math.round(style.size ?? clamp(h * 0.058, 18, 84)));
  const family = style.font?.trim() || 'system-ui, -apple-system, "Segoe UI", Arial, sans-serif';
  const weight = style.bold === false ? '500' : '700';
  const slant = style.italic ? 'italic ' : '';
  const lineH = Math.round(fontSize * (style.lineHeight ?? 1.24));
  const rawMax = style.maxWidth;
  const maxWidth = rawMax !== undefined && rawMax > 0
    ? (rawMax <= 1 ? w * rawMax : rawMax)
    : w * 0.88;

  ctx.save();
  ctx.font = `${slant}${weight} ${fontSize}px ${family}`;
  ctx.textBaseline = 'top';
  const lines = wrapTextLines(shownText, maxWidth, (s) => ctx.measureText(s).width);
  if (!lines.length) {
    ctx.restore();
    return;
  }
  const textW = Math.max(1, ...lines.map((l) => ctx.measureText(l).width));
  const textH = lines.length * lineH;
  const pad = style.padding !== undefined ? Math.max(0, style.padding) : (style.background ? Math.round(fontSize * 0.34) : 0);
  const boxW = textW + pad * 2;
  const boxH = textH + pad * 2;
  const marginX = Math.round(w * 0.05);
  const marginY = Math.round(h * 0.06);

  const pos = style.position ?? 'bottom';
  let align: 'left' | 'center' | 'right' = style.align ?? (
    pos === 'top_left' || pos === 'bottom_left' || pos === 'lower_third'
      ? 'left'
      : pos === 'top_right' || pos === 'bottom_right'
        ? 'right'
        : 'center'
  );

  let boxX: number;
  let boxY: number;
  if (style.x !== undefined || style.y !== undefined) {
    const normX = style.normalized === true || (style.normalized !== false && style.x !== undefined && style.x >= 0 && style.x <= 1);
    const normY = style.normalized === true || (style.normalized !== false && style.y !== undefined && style.y >= 0 && style.y <= 1);
    const ax = style.x !== undefined ? (normX ? style.x * w : style.x) : w / 2;
    const ay = style.y !== undefined ? (normY ? style.y * h : style.y) : h / 2;
    boxX = align === 'left' ? ax : align === 'right' ? ax - boxW : ax - boxW / 2;
    boxY = ay - boxH / 2;
  } else {
    switch (pos) {
      case 'top':
        boxX = (w - boxW) / 2;
        boxY = marginY;
        break;
      case 'center':
        boxX = (w - boxW) / 2;
        boxY = (h - boxH) / 2;
        break;
      case 'lower_third':
        boxX = marginX;
        boxY = h - boxH - Math.round(h * 0.14);
        break;
      case 'top_left':
        boxX = marginX;
        boxY = marginY;
        break;
      case 'top_right':
        boxX = w - boxW - marginX;
        boxY = marginY;
        break;
      case 'bottom_left':
        boxX = marginX;
        boxY = h - boxH - marginY;
        break;
      case 'bottom_right':
        boxX = w - boxW - marginX;
        boxY = h - boxH - marginY;
        break;
      case 'bottom':
      default:
        boxX = (w - boxW) / 2;
        boxY = h - boxH - marginY;
        break;
    }
  }

  let scale = 1;
  let dy = 0;
  if (anim === 'pop' && p < 0.25) {
    const u = p / 0.25;
    scale = 0.72 + 0.34 * Math.sin((u * Math.PI) / 2) - 0.06 * u * u;
  } else if (anim === 'slide_up' && p < 0.28) {
    const u = 1 - p / 0.28;
    dy = Math.round(u * u * Math.min(44, h * 0.08));
  }

  const alpha = clamp((style.opacity ?? 1) * extraAlpha, 0, 1);
  ctx.globalAlpha = alpha;
  const cx = boxX + boxW / 2;
  const cy = boxY + boxH / 2 + dy;
  ctx.translate(cx, cy);
  if (scale !== 1) ctx.scale(scale, scale);
  ctx.translate(-boxW / 2, -boxH / 2);

  if (style.background) {
    const radius = style.radius ?? Math.round(fontSize * 0.24);
    ctx.fillStyle = style.background;
    if (radius > 0) {
      roundedRectPath(ctx, 0, 0, boxW, boxH, radius);
      ctx.fill();
    } else {
      ctx.fillRect(0, 0, boxW, boxH);
    }
  }

  if (style.shadow !== false && !style.background) {
    ctx.shadowColor = 'rgba(0,0,0,0.78)';
    ctx.shadowBlur = Math.max(3, Math.round(fontSize * 0.16));
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = Math.max(1, Math.round(fontSize * 0.06));
  }

  const strokeW = style.strokeWidth ?? (style.background ? 0 : Math.max(2, Math.round(fontSize * 0.1)));
  ctx.textAlign = align;
  const tx = align === 'left' ? pad : align === 'right' ? boxW - pad : boxW / 2;
  ctx.fillStyle = style.color?.trim() || '#ffffff';
  if (strokeW > 0) {
    ctx.strokeStyle = style.strokeColor?.trim() || 'rgba(0,0,0,0.92)';
    ctx.lineWidth = strokeW;
    ctx.lineJoin = 'round';
  }
  const topOffset = pad + Math.max(0, Math.round((lineH - fontSize) / 2));
  for (let i = 0; i < lines.length; i++) {
    const ly = topOffset + i * lineH;
    const line = lines[i]!;
    if (!line) continue;
    if (strokeW > 0) ctx.strokeText(line, tx, ly);
    ctx.fillText(line, tx, ly);
  }
  ctx.restore();
}

function makeCanvas(w: number, h: number): OffscreenCanvas {
  if (typeof OffscreenCanvas === 'undefined') {
    throw new Error('in-browser image editing requires OffscreenCanvas');
  }
  return new OffscreenCanvas(clamp(Math.round(w), 1, MAX_CANVAS_SIDE), clamp(Math.round(h), 1, MAX_CANVAS_SIDE));
}

async function decodeBitmap(bytes: Uint8Array, mime: string): Promise<ImageBitmap> {
  return createImageBitmap(new Blob([bytes as BlobPart], { type: mime || 'image/png' }));
}

function resolveCoord(v: number, total: number, normalized?: boolean): number {
  const isNorm = normalized === true || (normalized !== false && Math.abs(v) <= 1);
  return isNorm ? v * total : v;
}

/** Apply a sequence of deterministic Canvas2D operations to a source image (or new blank/gradient canvas). */
export async function applyImageEdits(
  source: { bytes: Uint8Array; mime: string } | null,
  ops: ImageEditOps,
): Promise<ImageEditResult> {
  const applied: string[] = [];
  let cur: OffscreenCanvas;

  if (ops.create) {
    const w = clamp(Math.round(ops.create.width), 1, MAX_CANVAS_SIDE);
    const h = clamp(Math.round(ops.create.height), 1, MAX_CANVAS_SIDE);
    cur = makeCanvas(w, h);
    const g = cur.getContext('2d')!;
    if (ops.create.gradient) {
      const rad = ((ops.create.gradient.angle ?? 180) * Math.PI) / 180;
      const dx = Math.sin(rad) * w * 0.5;
      const dy = -Math.cos(rad) * h * 0.5;
      const grad = g.createLinearGradient(w / 2 - dx, h / 2 - dy, w / 2 + dx, h / 2 + dy);
      grad.addColorStop(0, ops.create.gradient.from);
      grad.addColorStop(1, ops.create.gradient.to);
      g.fillStyle = grad;
      g.fillRect(0, 0, w, h);
    } else if (ops.create.background && ops.create.background !== 'transparent') {
      g.fillStyle = ops.create.background;
      g.fillRect(0, 0, w, h);
    }
    applied.push(`create ${w}×${h}`);
  } else {
    if (!source) throw new Error('provide either a source image `path` or `create: { width, height }`');
    const bmp = await decodeBitmap(source.bytes, source.mime);
    try {
      cur = makeCanvas(bmp.width, bmp.height);
      cur.getContext('2d')!.drawImage(bmp, 0, 0);
    } finally {
      bmp.close();
    }
  }

  if (ops.crop) {
    const r = resolveRect(ops.crop, cur.width, cur.height);
    const next = makeCanvas(r.width, r.height);
    next.getContext('2d')!.drawImage(cur, r.x, r.y, r.width, r.height, 0, 0, r.width, r.height);
    cur = next;
    applied.push(`crop ${r.width}×${r.height}@(${r.x},${r.y})`);
  }

  if ((ops.rotate !== undefined && Number.isFinite(ops.rotate) && ops.rotate % 360 !== 0) || ops.flip) {
    const deg = ops.rotate ? ops.rotate % 360 : 0;
    const rad = (deg * Math.PI) / 180;
    const cos = Math.abs(Math.cos(rad));
    const sin = Math.abs(Math.sin(rad));
    const outW = deg ? Math.max(1, Math.round(cur.width * cos + cur.height * sin)) : cur.width;
    const outH = deg ? Math.max(1, Math.round(cur.width * sin + cur.height * cos)) : cur.height;
    const next = makeCanvas(outW, outH);
    const g = next.getContext('2d')!;
    if (ops.rotateBackground && ops.rotateBackground !== 'transparent') {
      g.fillStyle = ops.rotateBackground;
      g.fillRect(0, 0, outW, outH);
    }
    g.translate(outW / 2, outH / 2);
    if (rad) g.rotate(rad);
    const fx = ops.flip === 'horizontal' || ops.flip === 'both' ? -1 : 1;
    const fy = ops.flip === 'vertical' || ops.flip === 'both' ? -1 : 1;
    if (fx !== 1 || fy !== 1) g.scale(fx, fy);
    g.drawImage(cur, -cur.width / 2, -cur.height / 2);
    cur = next;
    if (deg) applied.push(`rotate ${deg}°`);
    if (ops.flip) applied.push(`flip ${ops.flip}`);
  }

  if (ops.resize) {
    const l = computeResizeLayout(cur.width, cur.height, ops.resize);
    const next = makeCanvas(l.outW, l.outH);
    const g = next.getContext('2d')!;
    if (ops.resize.background && ops.resize.background !== 'transparent') {
      g.fillStyle = ops.resize.background;
      g.fillRect(0, 0, l.outW, l.outH);
    }
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = 'high';
    g.drawImage(cur, l.sx, l.sy, l.sw, l.sh, l.dx, l.dy, l.dw, l.dh);
    cur = next;
    applied.push(`resize ${l.outW}×${l.outH}`);
  }

  if (ops.pad) {
    const p = computePaddedDimensions(cur.width, cur.height, ops.pad);
    const next = makeCanvas(p.outW, p.outH);
    const g = next.getContext('2d')!;
    if (ops.pad.color && ops.pad.color !== 'transparent') {
      g.fillStyle = ops.pad.color;
      g.fillRect(0, 0, p.outW, p.outH);
    }
    g.drawImage(cur, p.ox, p.oy);
    cur = next;
    applied.push(`pad ${p.outW}×${p.outH}`);
  }

  if (ops.adjust) {
    const filter = buildCssFilter(ops.adjust);
    const opacity = ops.adjust.opacity !== undefined && Number.isFinite(ops.adjust.opacity) ? clamp(ops.adjust.opacity, 0, 1) : 1;
    const vig = ops.adjust.vignette !== undefined && Number.isFinite(ops.adjust.vignette) ? clamp(ops.adjust.vignette, 0, 1) : 0;
    if (filter !== 'none' || opacity < 1 || vig > 0) {
      const next = makeCanvas(cur.width, cur.height);
      const g = next.getContext('2d')!;
      g.filter = filter;
      g.globalAlpha = opacity;
      g.drawImage(cur, 0, 0);
      g.filter = 'none';
      g.globalAlpha = 1;
      if (vig > 0) drawVignette(g, cur.width, cur.height, vig);
      cur = next;
      applied.push('adjust');
    }
  }

  if (ops.layers?.length) {
    const g = cur.getContext('2d')!;
    for (const layer of ops.layers) {
      const bmp = await decodeBitmap(layer.bytes, layer.mime);
      try {
        let dw = layer.width !== undefined ? resolveCoord(layer.width, cur.width, layer.normalized) : undefined;
        let dh = layer.height !== undefined ? resolveCoord(layer.height, cur.height, layer.normalized) : undefined;
        if (dw !== undefined && dh === undefined) dh = (bmp.height * dw) / Math.max(1, bmp.width);
        else if (dh !== undefined && dw === undefined) dw = (bmp.width * dh) / Math.max(1, bmp.height);
        else if (dw === undefined && dh === undefined) {
          dw = bmp.width;
          dh = bmp.height;
        }
        dw = Math.max(1, dw!);
        dh = Math.max(1, dh!);
        const ax = layer.x !== undefined ? resolveCoord(layer.x, cur.width, layer.normalized) : 0;
        const ay = layer.y !== undefined ? resolveCoord(layer.y, cur.height, layer.normalized) : 0;
        const anchor = layer.anchor ?? 'top_left';
        const dx =
          anchor === 'center' ? ax - dw / 2
          : anchor === 'top_right' || anchor === 'bottom_right' ? ax - dw
          : ax;
        const dy =
          anchor === 'center' ? ay - dh / 2
          : anchor === 'bottom_left' || anchor === 'bottom_right' ? ay - dh
          : ay;

        g.save();
        g.globalAlpha = clamp(layer.opacity ?? 1, 0, 1);
        if (layer.blend) g.globalCompositeOperation = layer.blend;
        g.translate(dx + dw / 2, dy + dh / 2);
        if (layer.rotate) g.rotate((layer.rotate * Math.PI) / 180);
        const fx = layer.flip === 'horizontal' || layer.flip === 'both' ? -1 : 1;
        const fy = layer.flip === 'vertical' || layer.flip === 'both' ? -1 : 1;
        if (fx !== 1 || fy !== 1) g.scale(fx, fy);
        if (layer.radius && layer.radius > 0) {
          roundedRectPath(g, -dw / 2, -dh / 2, dw, dh, layer.radius);
          g.clip();
        }
        g.imageSmoothingEnabled = true;
        g.imageSmoothingQuality = 'high';
        g.drawImage(bmp, -dw / 2, -dh / 2, dw, dh);
        g.restore();
      } finally {
        bmp.close();
      }
    }
    applied.push(`composite ${ops.layers.length} layer${ops.layers.length === 1 ? '' : 's'}`);
  }

  if (ops.texts?.length) {
    const g = cur.getContext('2d')!;
    for (const t of ops.texts) renderTextOverlay(g, t, cur.width, cur.height, 1, 1);
    applied.push(`${ops.texts.length} text overlay${ops.texts.length === 1 ? '' : 's'}`);
  }

  if (ops.roundCorners && ops.roundCorners > 0) {
    const next = makeCanvas(cur.width, cur.height);
    const g = next.getContext('2d')!;
    roundedRectPath(g, 0, 0, cur.width, cur.height, ops.roundCorners);
    g.clip();
    g.drawImage(cur, 0, 0);
    cur = next;
    applied.push(`round ${Math.round(ops.roundCorners)}px`);
  }

  const format = ops.format ?? 'png';
  const mime = format === 'jpeg' ? 'image/jpeg' : format === 'webp' ? 'image/webp' : 'image/png';
  if (format === 'jpeg') {
    const flat = makeCanvas(cur.width, cur.height);
    const fg = flat.getContext('2d')!;
    fg.fillStyle = '#000000';
    fg.fillRect(0, 0, cur.width, cur.height);
    fg.drawImage(cur, 0, 0);
    cur = flat;
  }
  const quality = ops.quality !== undefined ? clamp(ops.quality, 0.1, 1) : 0.92;
  const blob = await cur.convertToBlob({ type: mime, ...(format === 'png' ? {} : { quality }) });
  return {
    bytes: new Uint8Array(await blob.arrayBuffer()),
    width: cur.width,
    height: cur.height,
    format,
    applied,
  };
}
