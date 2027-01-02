/**
 * Images for the model's eyes. A model sees an image at a limited size (about
 * 1–1.5 megapixels, long side ~1568 px, for most vision models), so a large
 * image is shown whole but scaled down, and "zooming" means cropping a region
 * of the ORIGINAL pixels and scaling that to the same budget: a smaller
 * region shows more real detail, never an upscaled blur of a thumbnail.
 */

export interface ImagePart {
  mediaType: 'image/png' | 'image/jpeg' | 'image/webp' | 'image/gif';
  /** Base64, no data: prefix. */
  data: string;
  /** Where it came from, for the transcript. */
  label?: string;
}

export interface ImageView {
  image: ImagePart;
  /** The original image's size in pixels. */
  width: number;
  height: number;
  /** The region shown, in original pixels. */
  region: { x: number; y: number; width: number; height: number };
  /** The size the model sees. */
  shownWidth: number;
  shownHeight: number;
  /** Approximate percentage of pixels in the shown region with alpha < 255 (when alpha was inspected). */
  transparentPercent?: number;
}

const IMAGE_EXT: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp',
  bmp: 'image/bmp', svg: 'image/svg+xml', avif: 'image/avif', ico: 'image/x-icon',
};

export function imageMimeFor(path: string): string | null {
  const slash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
  const dot = path.lastIndexOf('.');
  if (dot <= slash + 1) return null;
  return IMAGE_EXT[path.slice(dot + 1).toLowerCase()] ?? null;
}

export const DEFAULT_VIEW_SIZE = 1024;
export const MAX_VIEW_SIZE = 2048;

async function decode(bytes: Uint8Array, mime: string): Promise<ImageBitmap> {
  const blob = new Blob([bytes as BlobPart], { type: mime });
  if (mime !== 'image/svg+xml') return createImageBitmap(blob);
  // SVG decodes through an <img>: createImageBitmap refuses vector images.
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const w = img.naturalWidth || 1024;
    const h = img.naturalHeight || 1024;
    return await createImageBitmap(img, { resizeWidth: w, resizeHeight: h });
  } finally {
    URL.revokeObjectURL(url);
  }
}

function toBase64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

/** Image size without keeping the decoded pixels around. */
export async function imageSize(bytes: Uint8Array, mime: string): Promise<{ width: number; height: number }> {
  const bitmap = await decode(bytes, mime);
  const size = { width: bitmap.width, height: bitmap.height };
  bitmap.close();
  return size;
}

export interface ViewOptions {
  /** Region in original pixels; defaults to the whole image. */
  x?: number;
  y?: number;
  width?: number;
  height?: number;
  /** The longest side the model sees (default 1024, at most 2048). */
  maxSize?: number;
  /** Draw a labelled coordinate grid (in original pixels) to aim the next zoom. */
  grid?: boolean;
  /** Draw thin lines every so many pixels of what is shown, with their numbers at the edges, to read a place off. */
  ruler?: number;
  /** On a square of `maxSize`, from its top left: a place on it is then the same number in pixels and, at 1000, in thousandths. */
  square?: boolean;
  label?: string;
}

/** Crop (in original pixels), scale to the budget, encode for the model. */
export async function viewImage(bytes: Uint8Array, mime: string, options: ViewOptions = {}): Promise<ImageView> {
  const bitmap = await decode(bytes, mime);
  try {
    const W = bitmap.width;
    const H = bitmap.height;
    const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
    const x = clamp(Math.round(options.x ?? 0), 0, W - 1);
    const y = clamp(Math.round(options.y ?? 0), 0, H - 1);
    const w = clamp(Math.round(options.width ?? W - x), 1, W - x);
    const h = clamp(Math.round(options.height ?? H - y), 1, H - y);
    const budget = clamp(Math.round(options.maxSize ?? DEFAULT_VIEW_SIZE), 64, MAX_VIEW_SIZE);
    // Never upscale beyond 4x: past that, a zoom shows pixels, not detail.
    const scale = Math.min(budget / Math.max(w, h), 4);
    const outW = Math.max(1, Math.round(w * scale));
    const outH = Math.max(1, Math.round(h * scale));
    const canvas = options.square ? new OffscreenCanvas(budget, budget) : new OffscreenCanvas(outW, outH);
    const ctx = canvas.getContext('2d')!;
    if (options.square) {
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, budget, budget);
    }
    ctx.imageSmoothingEnabled = scale < 1;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, x, y, w, h, 0, 0, outW, outH);
    let transparentPercent: number | undefined;
    if (mime !== 'image/jpeg') {
      let transparent = 0;
      const total = outW * outH;
      if (typeof ctx.getImageData === 'function' && total > 0) {
        const rgba = ctx.getImageData(0, 0, outW, outH).data;
        // Require genuinely transparent pixels (`alpha < 200`) so tiny 4-channel RGBA VAE quantization noise
        // on opaque images (e.g. Ming-Image alpha 221–254) does not trigger a false-positive checkerboard.
        for (let i = 3; i < rgba.length; i += 4) {
          if (rgba[i]! < 200) transparent++;
        }
      }
      ctx.save();
      ctx.globalCompositeOperation = 'destination-over';
      if (transparent / total >= 0.01) {
        transparentPercent = Math.max(1, Math.round((transparent / total) * 100));
        // Neutral checkerboard keeps both light and dark subjects legible and makes RGBA cutouts obvious.
        const cell = Math.max(8, Math.min(24, Math.round(Math.max(outW, outH) / 48)));
        ctx.fillStyle = '#e2e5ea';
        ctx.fillRect(0, 0, outW, outH);
        ctx.fillStyle = '#c5cbd4';
        for (let cy = 0; cy < outH; cy += cell) {
          for (let cx = (Math.floor(cy / cell) % 2) * cell; cx < outW; cx += cell * 2) {
            ctx.fillRect(cx, cy, cell, cell);
          }
        }
      } else {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, outW, outH);
      }
      ctx.restore();
    }
    if (options.grid) drawGrid(ctx, { x, y, w, h }, scale, outW, outH);
    if (options.ruler) drawRuler(ctx, options.ruler, outW, outH);
    // Photos as JPEG (smaller), everything else as PNG (crisp text and lines); fall back to high-quality JPEG
    // when a very large PNG exceeds 2 MB so vision payloads stay under server request-size limits.
    const photo = mime === 'image/jpeg' || mime === 'image/webp' || mime === 'image/avif';
    let mediaType: 'image/jpeg' | 'image/png' = photo ? 'image/jpeg' : 'image/png';
    let blob = await canvas.convertToBlob(photo ? { type: 'image/jpeg', quality: 0.88 } : { type: 'image/png' });
    if (!photo && blob.size > 2_000_000) {
      const jpg = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
      if (jpg.size < blob.size) {
        blob = jpg;
        mediaType = 'image/jpeg';
      }
    }
    const data = toBase64(new Uint8Array(await blob.arrayBuffer()));
    return {
      image: { mediaType, data, label: options.label },
      width: W,
      height: H,
      region: { x, y, width: w, height: h },
      shownWidth: outW,
      shownHeight: outH,
      ...(transparentPercent !== undefined ? { transparentPercent } : {}),
    };
  } finally {
    bitmap.close();
  }
}

/**
 * What a small model reads places by: asked to click 70 small things on pictures of a page, Ajax hit 45 with it and 27 with
 * nothing drawn (and on 40 of them 26, where it hit 17 with drawGrid's lines and labels).
 */
function drawRuler(ctx: OffscreenCanvasRenderingContext2D, every: number, outW: number, outH: number): void {
  ctx.save();
  ctx.font = '11px sans-serif';
  ctx.textBaseline = 'top';
  const line = (x: number, y: number, w: number, h: number) => {
    ctx.fillStyle = 'rgba(0,0,0,0.28)';
    ctx.fillRect(x, y, w, h);
  };
  const label = (n: number, x: number, y: number) => {
    const text = String(n);
    ctx.fillStyle = '#ffe600';
    ctx.fillRect(x, y, ctx.measureText(text).width + 1, 13);
    ctx.fillStyle = '#000';
    ctx.fillText(text, x, y + 1);
  };
  for (let at = every; at < Math.max(outW, outH); at += every) {
    if (at < outW) {
      line(at, 0, 1, outH);
      label(at, at + 2, 0);
    }
    if (at < outH) {
      line(0, at, outW, 1);
      label(at, 0, at + 1);
    }
  }
  ctx.restore();
}

function drawGrid(ctx: OffscreenCanvasRenderingContext2D, r: { x: number; y: number; w: number; h: number }, scale: number, outW: number, outH: number): void {
  // About eight lines across, on round numbers of original pixels.
  const raw = Math.max(r.w, r.h) / 8;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? raw;
  ctx.save();
  ctx.lineWidth = 1;
  ctx.font = `${Math.max(10, Math.round(outW / 90))}px sans-serif`;
  ctx.textBaseline = 'top';
  const label = (text: string, px: number, py: number) => {
    const m = ctx.measureText(text);
    ctx.fillStyle = 'rgba(0,0,0,0.65)';
    ctx.fillRect(px, py, m.width + 4, parseInt(ctx.font, 10) + 3);
    ctx.fillStyle = '#ffeb3b';
    ctx.fillText(text, px + 2, py + 1);
  };
  ctx.strokeStyle = 'rgba(255,0,128,0.55)';
  for (let gx = Math.ceil(r.x / step) * step; gx < r.x + r.w; gx += step) {
    const px = Math.round((gx - r.x) * scale) + 0.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, outH);
    ctx.stroke();
    label(`x=${gx}`, px + 2, 2);
  }
  for (let gy = Math.ceil(r.y / step) * step; gy < r.y + r.h; gy += step) {
    const py = Math.round((gy - r.y) * scale) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(outW, py);
    ctx.stroke();
    // The first row's label would sit on the first column's: move it down.
    label(`y=${gy}`, 2, py < parseInt(ctx.font, 10) + 6 ? py + parseInt(ctx.font, 10) + 6 : py + 2);
  }
  ctx.restore();
}

/** An uploaded image, prepared to go straight to the model with a message. */
export async function imageForMessage(bytes: Uint8Array, mime: string, label: string): Promise<{ part: ImagePart; width: number; height: number }> {
  const view = await viewImage(bytes, mime, { maxSize: 1568, label });
  return { part: view.image, width: view.width, height: view.height };
}
