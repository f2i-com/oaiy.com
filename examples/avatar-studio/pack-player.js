/**
 * Decode an OAIYAVP4 frame pool once and draw its idle and speech sequences
 * on a 2D canvas. The pack supplies the frame rate, pose anchors and mouth
 * variants. Alpha packs support background changes directly. Older opaque
 * packs can optionally use a client-side cutout.
 */

import { createSpeechMotion, planSpeech, samplePlan } from "./speech-motion.js";
import { createSpeechBlink } from "./speech-blink.js";

const MAGIC_V4 = "OAIYAVP4";
const IDLE_CYCLE_4 = [0, 1, 2, 3, 0, 2, 1, 3, 0, 3, 2, 1];
const IDLE_CYCLE_6 = [0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 5, 3, 0, 4, 2, 5, 1, 3];
const SPEAK_POSE_WALK = [0, 1, 0, 2, 0, 3, 1, 0, 2, 3];

function layerOpacity(layer, now) {
  if (layer.durMs <= 0) return 1;
  const u = Math.min(1, Math.max(0, (now - layer.bornMs) / layer.durMs));
  return u * u * u * (u * (u * 6 - 15) + 10);
}

// Legacy opaque frames contain anti-aliased hair and clothing mixed with the
// original backdrop. Estimate coverage from nearby background and foreground
// samples, then remove the old backdrop contribution before compositing.
function applyLegacyMatte(px, source, background, w, h) {
  const r = 4;
  for (let i = 0; i < background.length; i++) {
    const off = i * 4;
    if (background[i]) {
      px[off + 3] = 0;
      continue;
    }
    const x = i % w;
    let step = 0;
    if (x >= r && x + r < w) {
      if (background[i - r]) step = -r;
      else if (background[i + r]) step = r;
    }
    if (!step && i >= r * w && i < (h - r) * w) {
      if (background[i - r * w]) step = -r * w;
      else if (background[i + r * w]) step = r * w;
    }
    if (!step || background[i - step]) continue;
    const bg = (i + step) * 4, fg = (i - step) * 4;
    let distance = 0, contrast = 0, minAlpha = 0;
    for (let c = 0; c < 3; c++) {
      const b = source[bg + c], d = source[off + c] - b;
      distance += d * d;
      contrast += (source[fg + c] - b) ** 2;
      // Keep the reconstructed RGB channels within their original gamut.
      minAlpha = Math.max(minAlpha, d > 0 ? d / (255 - b) : d < 0 ? -d / b : 0);
    }
    if (contrast < 64 * 64 || distance >= contrast) continue;
    const alpha = Math.max(minAlpha, Math.sqrt(distance / contrast));
    px[off + 3] = Math.round(255 * alpha);
    if (!alpha) continue;
    for (let c = 0; c < 3; c++) {
      const b = source[bg + c];
      px[off + c] = b + (source[off + c] - b) / alpha;
    }
  }
}

export const BACKGROUND_PRESETS = {
  "studio-light": {
    label: "Studio Light",
    top: "#eef2f7",
    bot: "#cfd8e3",
    orbs: [
      { x: 0.5, y: 0.28, r: 0.52, color: "rgba(255,255,255,0.68)" },
      { x: 0.16, y: 0.85, r: 0.36, color: "rgba(186,204,226,0.35)" },
    ],
  },
  "studio-dark": {
    label: "Dark Studio",
    top: "#1e2736",
    bot: "#0d121b",
    orbs: [
      { x: 0.5, y: 0.3, r: 0.52, color: "rgba(96,130,178,0.22)" },
      { x: 0.82, y: 0.78, r: 0.34, color: "rgba(56,189,248,0.10)" },
    ],
  },
  "midnight-glow": {
    label: "Midnight Glow",
    top: "#131736",
    bot: "#080b18",
    orbs: [
      { x: 0.22, y: 0.32, r: 0.42, color: "rgba(56,189,248,0.30)" },
      { x: 0.80, y: 0.38, r: 0.44, color: "rgba(168,85,247,0.28)" },
      { x: 0.52, y: 0.88, r: 0.35, color: "rgba(14,165,233,0.18)" },
    ],
  },
  "warm-sunset": {
    label: "Warm Sunset",
    top: "#3b2338",
    bot: "#1a1322",
    orbs: [
      { x: 0.76, y: 0.28, r: 0.48, color: "rgba(251,146,60,0.42)" },
      { x: 0.24, y: 0.72, r: 0.44, color: "rgba(244,114,182,0.26)" },
      { x: 0.52, y: 0.40, r: 0.30, color: "rgba(253,224,71,0.14)" },
    ],
  },
  "cozy-office": {
    label: "Cozy Studio",
    top: "#29231f",
    bot: "#151210",
    orbs: [
      { x: 0.20, y: 0.26, r: 0.36, color: "rgba(251,191,36,0.28)" },
      { x: 0.78, y: 0.30, r: 0.32, color: "rgba(52,211,153,0.18)" },
      { x: 0.64, y: 0.76, r: 0.42, color: "rgba(217,119,6,0.20)" },
    ],
  },
  "chroma-green": {
    label: "Green Screen",
    solid: "#00b140",
  },
};

function bytesToBase64(bytes) {
  let out = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, Math.min(i + CHUNK, bytes.length));
    out += String.fromCharCode(...slice);
  }
  return btoa(out);
}

function decodeImageBlob(bytes, mime, useBitmap) {
  if (useBitmap && typeof createImageBitmap === "function") {
    return createImageBitmap(new Blob([bytes], { type: mime }));
  }
  return new Promise((resolve, reject) => {
    const img = new Image();
    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      if (ok && (img.naturalWidth > 0 || img.width > 0)) resolve(img);
      else reject(new Error(`Failed to decode ${mime} frame`));
    };
    img.addEventListener("load", () => finish(true), { once: true });
    img.addEventListener("error", () => finish(false), { once: true });
    img.src = `data:${mime};base64,${bytesToBase64(bytes)}`;
    if (img.complete && img.naturalWidth > 0) finish(true);
  });
}

function loadImageFromSrc(src, useBitmap) {
  if (!src) return Promise.resolve(null);
  if (typeof src !== "string") return Promise.resolve(src);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = async () => {
      if (useBitmap && typeof createImageBitmap === "function") {
        try {
          resolve(await createImageBitmap(img));
          return;
        } catch {}
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error("Could not decode background image"));
    img.src = src;
  });
}

/**
 * Parse a compact `OAIYAVP4` binary bundle (`ArrayBuffer` / `Uint8Array`) into structured
 * pose-graph tables + raw per-frame WebP/RGBA-WebP/JPEG byte slices.
 */
export function parseOaiyAvp4(arrayBuffer) {
  const bytes = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
  if (bytes.byteLength < 48) {
    throw new Error("Truncated OAIYAVP4 pack header");
  }
  const magic = String.fromCharCode(...bytes.subarray(0, 8));
  if (magic !== MAGIC_V4) {
    throw new Error(`Expected OAIYAVP4 pack, got ${JSON.stringify(magic)}`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8;
  const readU32 = () => {
    if (pos + 4 > bytes.byteLength) throw new Error("Truncated OAIYAVP4 data");
    const v = dv.getUint32(pos, true);
    pos += 4;
    return v;
  };

  const width = readU32();
  const height = readU32();
  const fps = readU32();
  const codecId = readU32();
  const transparent = codecId === 2;
  const codec = codecId === 2 ? "webp_alpha" : codecId === 1 ? "webp" : "jpeg";
  const mime = codecId === 1 || codecId === 2 ? "image/webp" : "image/jpeg";
  const idleLoopCount = readU32();
  const loopFrames = readU32();
  const poseCount = readU32();
  const visemeCount = readU32();
  const variantsPerViseme = readU32();
  const poolFrameCount = readU32();

  // Validate the untrusted header before allocating typed arrays or starting idle timers.
  if (!width || !height || width > 8192 || height > 8192 || !fps || fps > 120 || codecId > 2 ||
      !idleLoopCount || idleLoopCount > 32 || !loopFrames || loopFrames > 1024 ||
      !poseCount || poseCount > 32 || visemeCount < 2 || visemeCount > 32 ||
      !variantsPerViseme || variantsPerViseme > 8 || !poolFrameCount || poolFrameCount > 8192) {
    throw new Error("Invalid OAIYAVP4 dimensions or codec");
  }
  const readIndex = limit => {
    const index = readU32();
    if (index >= limit) throw new Error("Invalid OAIYAVP4 frame reference");
    return index;
  };
  const poseAnchors = [];
  for (let p = 0; p < poseCount; p++) {
    poseAnchors.push({
      loop: readIndex(idleLoopCount),
      frame: readIndex(loopFrames),
    });
  }

  const idleLoops = [];
  for (let lp = 0; lp < idleLoopCount; lp++) {
    const arr = new Uint32Array(loopFrames);
    for (let f = 0; f < loopFrames; f++) arr[f] = readIndex(poolFrameCount);
    idleLoops.push(arr);
  }

  const slotsPerPose = Math.max(0, visemeCount - 1) * variantsPerViseme;
  const poseSpeaking = [];
  for (let p = 0; p < poseCount; p++) {
    const arr = new Uint32Array(slotsPerPose);
    for (let s = 0; s < slotsPerPose; s++) arr[s] = readIndex(poolFrameCount);
    poseSpeaking.push(arr);
  }

  const rawPool = new Array(poolFrameCount);
  for (let i = 0; i < poolFrameCount; i++) {
    const len = readU32();
    if (!len || pos + len > bytes.byteLength) throw new Error(`Truncated frame #${i} in OAIYAVP4`);
    rawPool[i] = bytes.subarray(pos, pos + len);
    pos += len;
  }

  return {
    version: 4,
    width,
    height,
    fps,
    codec,
    transparent,
    mime,
    idleLoopCount,
    loopFrames,
    poseCount,
    visemeCount,
    variantsPerViseme,
    poolFrameCount,
    sizeBytes: bytes.byteLength,
    poseAnchors,
    idleLoops,
    poseSpeaking,
    rawPool,
  };
}

/**
 * Browser-resident Pose-Graph Player that renders `OAIYAVP4` full-frame packs (opaque OR true
 * transparent RGBA WebP!) directly onto a `<canvas>` element with live changeable backgrounds,
 * continuous smooth transitions, gentle mid-speech sway, and hardware-locked lip-sync.
 */
export class ClientAvatarPackPlayer {
  constructor() {
    this.pack = null;
    this.bitmaps = [];
    this.keyedBitmaps = null; // lazy client-side cutout fallback for legacy opaque packs
    this.keyingPromise = null;
    this.motion = null;
    this.blink = null;
    this.speechPlan = null;
    this.canvas = null;
    this.ctx = null;
    this.fgCanvas = null; // offscreen foreground compositor for clean alpha blending on native canvas
    this.fgCtx = null;

    // Live changeable background config
    this.background = { kind: "original", id: "studio-dark", color: "#0f172a", blurPx: 0 };
    this.bgImage = null;
    this.bgSeq = 0;

    // Pose-graph state
    this.running = false;
    this.speaking = false;
    this.idleTimer = null;
    this.idleCycleStep = 0;
    this.curIdleLoop = 0;
    this.curIdleFrame = 0;

    // Active speaking pose + gentle mid-speech sway + continuous multi-layer transition compositor
    this.activePose = 0;
    this.poseWalkIdx = 0;
    this.framesInPose = 0;
    this.justExitedSpeech = false;
    this.bridgeQueue = [];
    this.lastDrawnIdx = -1;
    this.layers = [];
    this.isNativeCanvas = false;
    this.animHandle = null;
    this.animIsRaf = false;
  }

  get loaded() {
    return Boolean(this.pack && this.bitmaps.length > 0);
  }

  get isTransparentPack() {
    return Boolean(this.pack?.transparent);
  }

  disposeBitmaps() {
    this.motion = null;
    this.blink = null;
    this.speechPlan = null;
    for (const list of [this.bitmaps, this.keyedBitmaps || []]) {
      for (const bmp of list) {
        if (bmp && typeof bmp.close === "function") {
          try {
            bmp.close();
          } catch {}
        }
      }
    }
    this.bitmaps = [];
    this.keyedBitmaps = null;
    this.keyingPromise = null;
  }

  _cancelAnim() {
    if (this.animHandle !== null) {
      if (this.animIsRaf && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(this.animHandle);
      } else {
        clearTimeout(this.animHandle);
      }
      this.animHandle = null;
      this.animIsRaf = false;
    }
  }

  stop() {
    this.speechPlan = null;
    this.running = false;
    this.speaking = false;
    this.justExitedSpeech = false;
    this.bridgeQueue = [];
    this.layers = [];
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    this._cancelAnim();
  }

  unload() {
    this.stop();
    this.disposeBitmaps();
    this.pack = null;
    this.lastDrawnIdx = -1;
  }

  /**
   * Update the live background composited behind the avatar (0% GPU, instant swap!).
   * Supports `{ kind: "original" | "transparent" | "preset" | "color" | "image", id?, color?, imageSrc?, blurPx? }`.
   */
  async setBackground(cfg) {
    const seq = ++this.bgSeq;
    const next = {
      kind: cfg?.kind || "original",
      id: cfg?.id || "studio-dark",
      color: cfg?.color || "#0f172a",
      blurPx: Math.max(0, Math.min(20, Number(cfg?.blurPx) || 0)),
      imageSrc: cfg?.imageSrc || "",
    };
    if (next.kind === "image" && next.imageSrc) {
      try {
        const decoded = await loadImageFromSrc(next.imageSrc, this.isNativeCanvas);
        if (seq !== this.bgSeq) return;
        if (this.bgImage && this.bgImage !== decoded && typeof this.bgImage.close === "function") {
          try { this.bgImage.close(); } catch {}
        }
        this.bgImage = decoded;
      } catch {
        if (seq !== this.bgSeq) return;
      }
    }
    this.background = next;

    // If user changes background on a legacy opaque pack on native canvas, lazily compute a fast
    // border-sampled client cutout so even older opaque packs support changeable backgrounds!
    if (next.kind !== "original" && this.loaded && !this.pack.transparent && this.isNativeCanvas) {
      this._ensureLegacyKeyedBitmaps().then(() => {
        if (this.loaded) this._renderComposite(performance.now());
      });
    }
    if (this.loaded) {
      this._renderComposite(performance.now());
    }
  }

  async _ensureLegacyKeyedBitmaps() {
    if (this.keyedBitmaps || !this.loaded || !this.isNativeCanvas || typeof document === "undefined") {
      return;
    }
    if (this.keyingPromise) return this.keyingPromise;
    this.keyingPromise = (async () => {
      const { width: w, height: h } = this.pack;
      const work = document.createElement("canvas");
      work.width = w;
      work.height = h;
      const wctx = work.getContext("2d", { willReadFrequently: true });
      if (!wctx) return;

      // Sample outer border median RGB from frame 0 as the studio backdrop color.
      wctx.drawImage(this.bitmaps[0], 0, 0, w, h);
      const d0 = wctx.getImageData(0, 0, w, h).data;
      const rs = [], gs = [], bs = [];
      for (let x = 0; x < w; x += 2) {
        for (let y = 0; y < Math.max(4, Math.floor(h / 14)); y += 2) {
          const i = (y * w + x) * 4;
          rs.push(d0[i]); gs.push(d0[i + 1]); bs.push(d0[i + 2]);
        }
      }
      for (let y = 0; y < Math.floor(h * 0.85); y += 2) {
        for (const x of [0, 2, w - 3, w - 1]) {
          const i = (y * w + x) * 4;
          rs.push(d0[i]); gs.push(d0[i + 1]); bs.push(d0[i + 2]);
        }
      }
      rs.sort((a, b) => a - b); gs.sort((a, b) => a - b); bs.sort((a, b) => a - b);
      const mid = rs.length >> 1;
      const br = rs[mid] ?? 180, bg = gs[mid] ?? 180, bb = bs[mid] ?? 180;

      const frames = this.bitmaps;
      const out = [];
      const visited = new Uint8Array(w * h);
      const queue = new Int32Array(w * h);
      // Reuse the flood-fill queue for unmodified RGB samples during matting.
      const source = new Uint8ClampedArray(queue.buffer);
      for (const frame of frames) {
        wctx.clearRect(0, 0, w, h);
        wctx.drawImage(frame, 0, 0, w, h);
        const imgData = wctx.getImageData(0, 0, w, h);
        const px = imgData.data;
        visited.fill(0);
        let qh = 0, qt = 0;
        const isBgPix = (i4) => {
          const dr = px[i4] - br, dg = px[i4 + 1] - bg, db = px[i4 + 2] - bb;
          return dr * dr + dg * dg + db * db < 48 * 48;
        };
        const seed = (x, y) => {
          const idx = y * w + x;
          if (!visited[idx] && isBgPix(idx * 4)) {
            visited[idx] = 1;
            queue[qt++] = idx;
          }
        };
        for (let x = 0; x < w; x++) seed(x, 0);
        for (let y = 0; y < h; y++) { seed(0, y); seed(w - 1, y); }
        while (qh < qt) {
          const cur = queue[qh++];
          const cx = cur % w;
          const cy = (cur - cx) / w;
          const ci4 = cur * 4;
          const cr = px[ci4], cg = px[ci4 + 1], cb = px[ci4 + 2];
          const tryN = (nx, ny) => {
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) return;
            const nidx = ny * w + nx;
            if (visited[nidx]) return;
            const ni4 = nidx * 4;
            const d0r = px[ni4] - br, d0g = px[ni4 + 1] - bg, d0b = px[ni4 + 2] - bb;
            const dnr = px[ni4] - cr, dng = px[ni4 + 1] - cg, dnb = px[ni4 + 2] - cb;
            if (d0r * d0r + d0g * d0g + d0b * d0b < 54 * 54 && dnr * dnr + dng * dng + dnb * dnb < 26 * 26) {
              visited[nidx] = 1;
              queue[qt++] = nidx;
            }
          };
          tryN(cx - 1, cy); tryN(cx + 1, cy); tryN(cx, cy - 1); tryN(cx, cy + 1);
        }
        source.set(px);
        applyLegacyMatte(px, source, visited, w, h);
        wctx.putImageData(imgData, 0, 0);
        out.push(await createImageBitmap(work));
        if (out.length % 24 === 0) await new Promise((r) => setTimeout(r, 0));
        if (frames !== this.bitmaps) {
          // The previous pack was replaced while its cutout was in progress.
          for (const bmp of out) bmp.close();
          return;
        }
      }
      this.keyedBitmaps = out;
    })();
    return this.keyingPromise;
  }

  /**
   * Load & decode an `OAIYAVP4` binary buffer into instant random-access browser images/bitmaps.
   */
  async loadBuffer(arrayBuffer, canvasEl, onProgress = null) {
    this.stop();
    this.disposeBitmaps();
    const parsed = parseOaiyAvp4(arrayBuffer);
    this.canvas = canvasEl;
    this.ctx = canvasEl && typeof canvasEl.getContext === "function" ? canvasEl.getContext("2d") : null;

    const isNativeCanvas =
      typeof HTMLCanvasElement !== "undefined" &&
      canvasEl instanceof HTMLCanvasElement &&
      typeof createImageBitmap === "function";
    this.isNativeCanvas = isNativeCanvas;

    if (isNativeCanvas && typeof document !== "undefined") {
      if (!this.fgCanvas) {
        this.fgCanvas = document.createElement("canvas");
      }
      this.fgCanvas.width = parsed.width;
      this.fgCanvas.height = parsed.height;
      this.fgCtx = this.fgCanvas.getContext("2d");
    } else {
      this.fgCanvas = null;
      this.fgCtx = null;
    }

    const total = parsed.rawPool.length;
    const decoded = new Array(total);
    const BATCH = 24;
    for (let i = 0; i < total; i += BATCH) {
      const end = Math.min(total, i + BATCH);
      const jobs = [];
      for (let k = i; k < end; k++) {
        jobs.push(
          decodeImageBlob(parsed.rawPool[k], parsed.mime, isNativeCanvas).then((img) => {
            decoded[k] = img;
          })
        );
      }
      await Promise.all(jobs);
      if (onProgress) onProgress(end, total);
    }

    parsed.rawPool = null;
    this.pack = parsed;
    this.bitmaps = decoded;
    if (isNativeCanvas) {
      this.motion = createSpeechMotion(parsed, decoded, canvasEl);
      this.blink = createSpeechBlink(parsed, decoded, canvasEl);
    }
    this.idleCycleStep = 0;
    this.curIdleLoop = 0;
    this.curIdleFrame = 0;
    this.activePose = 0;
    this.poseWalkIdx = 0;
    this.framesInPose = 0;
    this.justExitedSpeech = false;
    this.bridgeQueue = [];
    this.layers = [];
    this.lastDrawnIdx = -1;

    if (this.canvas) {
      if (this.canvas.width !== parsed.width || this.canvas.height !== parsed.height) {
        this.canvas.width = parsed.width;
        this.canvas.height = parsed.height;
      }
      this.canvas.hidden = false;
    }
    this.drawPoolFrame(parsed.idleLoops[0][0], { blendMs: 0 });
    return parsed;
  }

  _drawBackground(ctx, w, h) {
    const bg = this.background;
    ctx.globalAlpha = 1;
    if (bg.kind === "transparent") {
      ctx.clearRect(0, 0, w, h);
      return;
    }
    if (bg.kind === "original") {
      if (this.pack?.transparent) {
        // Default sleek dark studio backdrop behind transparent packs when "Original" is selected.
        this._drawPreset(ctx, w, h, BACKGROUND_PRESETS["studio-dark"]);
      }
      return;
    }
    if (bg.kind === "color") {
      ctx.fillStyle = bg.color || "#0f172a";
      ctx.fillRect(0, 0, w, h);
      return;
    }
    if (bg.kind === "preset") {
      this._drawPreset(ctx, w, h, BACKGROUND_PRESETS[bg.id] || BACKGROUND_PRESETS["studio-dark"]);
      return;
    }
    if (bg.kind === "image" && this.bgImage) {
      const iw = this.bgImage.naturalWidth || this.bgImage.width || w;
      const ih = this.bgImage.naturalHeight || this.bgImage.height || h;
      const scale = Math.max(w / Math.max(1, iw), h / Math.max(1, ih));
      const dw = iw * scale;
      const dh = ih * scale;
      const dx = (w - dw) * 0.5;
      const dy = (h - dh) * 0.5;
      ctx.save();
      if (bg.blurPx > 0 && "filter" in ctx) {
        ctx.filter = `blur(${bg.blurPx}px)`;
      }
      // Slightly overscan when blurred so edges never show dark vignette gaps.
      const pad = bg.blurPx > 0 ? bg.blurPx * 2 : 0;
      ctx.drawImage(this.bgImage, dx - pad, dy - pad, dw + pad * 2, dh + pad * 2);
      ctx.restore();
      return;
    }
    this._drawPreset(ctx, w, h, BACKGROUND_PRESETS["studio-dark"]);
  }

  _drawPreset(ctx, w, h, preset) {
    if (preset.solid) {
      ctx.fillStyle = preset.solid;
      ctx.fillRect(0, 0, w, h);
      return;
    }
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, preset.top);
    grad.addColorStop(1, preset.bot);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    if (Array.isArray(preset.orbs)) {
      const maxDim = Math.max(w, h);
      for (const orb of preset.orbs) {
        const cx = orb.x * w;
        const cy = orb.y * h;
        const r = orb.r * maxDim;
        const rg = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
        rg.addColorStop(0, orb.color);
        rg.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = rg;
        ctx.fillRect(0, 0, w, h);
      }
    }
  }

  _activeBitmaps() {
    if (!this.pack) return this.bitmaps;
    if (!this.pack.transparent && this.background.kind !== "original" && this.keyedBitmaps) {
      return this.keyedBitmaps;
    }
    return this.bitmaps;
  }

  _renderComposite(now) {
    if (!this.ctx || !this.pack || this.layers.length === 0) return false;
    const { width: w, height: h } = this.pack;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    let baseIdx = 0;
    for (let i = this.layers.length - 1; i >= 1; i--) {
      const L = this.layers[i];
      if (L.durMs <= 0 || now - L.bornMs >= L.durMs) {
        baseIdx = i;
        break;
      }
    }
    if (baseIdx > 0) {
      this.layers.splice(0, baseIdx);
    }

    const bmps = this._activeBitmaps();
    const useAlphaComposite = this.pack.transparent || (this.background.kind !== "original" && Boolean(this.keyedBitmaps));

    let stillAnimating = false;
    if (useAlphaComposite && this.fgCtx && this.fgCanvas) {
      // Source-over would leave the old silhouette fully visible wherever the
      // new frame is transparent. Add premultiplied colors and alpha together
      // on a clear canvas, giving older frames only the remaining weight.
      const fg = this.fgCtx;
      fg.clearRect(0, 0, w, h);
      fg.globalCompositeOperation = "lighter";
      let remaining = 1;
      for (let i = this.layers.length - 1; i >= 0; i--) {
        const layer = this.layers[i];
        const bmp = bmps[layer.idx];
        if (!bmp) continue;
        const a = i === 0 ? 1 : layerOpacity(layer, now);
        fg.globalAlpha = remaining * a;
        if (fg.globalAlpha > 0) fg.drawImage(bmp, 0, 0, w, h);
        remaining *= 1 - a;
        if (a < 1) stillAnimating = true;
      }
      fg.globalCompositeOperation = "source-over";
      fg.globalAlpha = 1;

      this._drawBackground(this.ctx, w, h);
      this.ctx.globalAlpha = 1;
      this.ctx.drawImage(this.fgCanvas, 0, 0, w, h);
      return stillAnimating;
    }

    if (useAlphaComposite) {
      this._drawBackground(this.ctx, w, h);
    }
    const baseBmp = bmps[this.layers[0].idx];
    if (baseBmp) {
      this.ctx.globalAlpha = 1;
      this.ctx.drawImage(baseBmp, 0, 0, w, h);
    }
    for (let i = 1; i < this.layers.length; i++) {
      const L = this.layers[i];
      const bmp = bmps[L.idx];
      if (!bmp) continue;
      const a = layerOpacity(L, now);
      this.ctx.globalAlpha = a;
      this.ctx.drawImage(bmp, 0, 0, w, h);
      if (a < 1) stillAnimating = true;
    }
    this.ctx.globalAlpha = 1;
    return stillAnimating;
  }

  _ensureAnimLoop() {
    if (this.animHandle !== null) return;
    const useRaf = this.isNativeCanvas && typeof requestAnimationFrame === "function";
    const tick = () => {
      this.animHandle = null;
      this.animIsRaf = false;
      const more = this._renderComposite(performance.now());
      if (more && (this.running || this.speaking)) {
        this._ensureAnimLoop();
      }
    };
    if (useRaf) {
      this.animIsRaf = true;
      this.animHandle = requestAnimationFrame(tick);
    } else {
      this.animIsRaf = false;
      this.animHandle = setTimeout(tick, 26);
    }
  }

  drawPoolFrame(poolIdx, { blendMs = 0 } = {}) {
    if (!this.ctx || !this.pack) return;
    const bmp = this.bitmaps[poolIdx];
    if (!bmp) return;

    if (poolIdx === this.lastDrawnIdx && this.layers.length > 0) {
      return;
    }
    this.lastDrawnIdx = poolIdx;
    const now = performance.now();

    if (blendMs <= 6 || this.layers.length === 0) {
      this._cancelAnim();
      this.layers = [{ idx: poolIdx, bornMs: now, durMs: 0 }];
      this._renderComposite(now);
      return;
    }

    const maxLayers = this.isNativeCanvas ? 4 : 3;
    this.layers.push({ idx: poolIdx, bornMs: now, durMs: blendMs });
    if (this.layers.length > maxLayers) {
      this.layers.splice(0, this.layers.length - maxLayers);
    }
    const more = this._renderComposite(now);
    if (more) {
      this._ensureAnimLoop();
    }
  }

  /**
   * Start autonomous 25 fps local idle swaying & blinking right in the browser (0 bytes/sec).
   */
  startIdle() {
    if (!this.loaded) return;
    this.speaking = false;
    this.running = true;
    this.bridgeQueue = [];
    this._scheduleIdleTick();
  }

  _nextIdleLoopFor(step) {
    const n = this.pack.idleLoopCount;
    if (n <= 1) return 0;
    if (n === 4) return IDLE_CYCLE_4[step % IDLE_CYCLE_4.length];
    if (n >= 6) return IDLE_CYCLE_6[step % IDLE_CYCLE_6.length] % n;
    return step % n;
  }

  _scheduleIdleTick() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    if (!this.running || this.speaking || !this.pack) return;
    const frameMs = Math.round(1000 / Math.max(12, this.pack.fps));
    const lp = this.pack.idleLoops[this.curIdleLoop] || this.pack.idleLoops[0];
    const poolIdx = lp[this.curIdleFrame % lp.length];
    const idleBlend = this.justExitedSpeech ? 160 : 65;
    this.justExitedSpeech = false;
    this.drawPoolFrame(poolIdx, { blendMs: idleBlend });

    this.curIdleFrame += 1;
    if (this.curIdleFrame >= lp.length) {
      this.curIdleFrame = 0;
      this.idleCycleStep += 1;
      this.curIdleLoop = this._nextIdleLoopFor(this.idleCycleStep);
    }
    this.idleTimer = setTimeout(() => this._scheduleIdleTick(), frameMs);
  }

  enterSpeaking() {
    if (!this.loaded) return;
    this.speechPlan = null;
    this.blink?.reset();
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    this.speaking = true;
    this.framesInPose = 0;
    this.bridgeQueue = [];

    const anchors = this.pack.poseAnchors;
    let bestPose = 0;
    const matchIdx = anchors.findIndex((a) => a.loop === this.curIdleLoop);
    if (matchIdx >= 0) {
      bestPose = matchIdx;
      const anchor = anchors[bestPose];
      const lp = this.pack.idleLoops[anchor.loop];
      const dist = anchor.frame - this.curIdleFrame;
      if (Math.abs(dist) >= 2 && Math.abs(dist) <= 10) {
        const mid = Math.round((this.curIdleFrame + anchor.frame) / 2);
        this.bridgeQueue.push(lp[mid], lp[anchor.frame]);
      }
    }
    this.activePose = bestPose;
    const wi = SPEAK_POSE_WALK.indexOf(bestPose);
    this.poseWalkIdx = wi >= 0 ? wi : 0;
  }

  exitSpeaking() {
    if (!this.loaded) return;
    this.speechPlan = null;
    this.speaking = false;
    this.justExitedSpeech = true;
    this.bridgeQueue = [];
    const anchor = this.pack.poseAnchors[this.activePose] || { loop: 0, frame: 0 };
    this.curIdleLoop = anchor.loop;
    this.curIdleFrame = (anchor.frame + 1) % this.pack.loopFrames;
    // Always replace the final interpolated frame, even if the first
    // idle image shares its pool index.
    this.lastDrawnIdx = -1;
    if (this.running) {
      this._scheduleIdleTick();
    }
  }

  _queuePoseTransition(fromPose, toPose) {
    const anchors = this.pack.poseAnchors;
    const fromA = anchors[fromPose] || { loop: 0, frame: 0 };
    const toA = anchors[toPose] || { loop: 0, frame: 0 };
    this.bridgeQueue = [];
    if (fromPose === 0 && toPose > 0) {
      const lp = this.pack.idleLoops[toA.loop];
      const mid = Math.floor(toA.frame / 2);
      this.bridgeQueue.push(lp[mid], lp[toA.frame]);
    } else if (fromPose > 0 && toPose === 0) {
      const lp = this.pack.idleLoops[fromA.loop];
      const mid = Math.min(lp.length - 1, Math.floor((fromA.frame + lp.length) / 2));
      this.bridgeQueue.push(lp[mid], this.pack.idleLoops[0][0]);
    } else {
      this.bridgeQueue.push(this.pack.idleLoops[0][0], this.pack.idleLoops[toA.loop][toA.frame]);
    }
  }

  _speechIndex(shape, variant) {
    if (!shape) {
      const anchor = this.pack.poseAnchors[this.activePose];
      return this.pack.idleLoops[anchor.loop][anchor.frame];
    }
    const slots = this.pack.poseSpeaking[this.activePose];
    const n = this.pack.variantsPerViseme;
    const frame = Math.min(n - 1, Math.max(0, variant));
    return slots[Math.min(slots.length - 1, (shape - 1) * n + frame)];
  }

  // Sample directly from the audio position on each display refresh. A
  // missed refresh cannot delay a later syllable or shorten a pause.
  renderSpeechAt(timeline, seconds) {
    if (!this.loaded || !this.speaking || !timeline?.length) return;
    const fps = this.pack.fps;
    if (this.speechPlan?.timeline !== timeline) {
      this._cancelAnim();
      this.bridgeQueue = [];
      this.speechPlan = { timeline, spans: planSpeech(timeline, fps), lastPause: null };
    }
    const plan = this.speechPlan;
    const { active, from, to, mix } = samplePlan(plan.spans, fps, seconds);
    const index = Math.min(timeline.length - 1, Math.floor(seconds * fps));
    if (index !== plan.lastIndex) {
      this.framesInPose++;
      plan.lastIndex = index;
    }
    // A new pose needs a little silence on both sides. Never switch the
    // whole head on a brief P/B/M closure in the middle of a word.
    if (this.pack.poseCount > 1 && !active.shape && this.framesInPose >= 2.3 * fps &&
        active !== plan.lastPause && seconds - active.start >= 0.055 && active.end - seconds >= 0.12) {
      plan.lastPause = active;
      this.poseWalkIdx = (this.poseWalkIdx + 1) % SPEAK_POSE_WALK.length;
      const pose = SPEAK_POSE_WALK[this.poseWalkIdx] % this.pack.poseCount;
      if (pose !== this.activePose) {
        plan.bridge = { from: this._speechIndex(0, 0), start: seconds };
        this.activePose = pose;
        this.framesInPose = 0;
      }
    }
    const target = this._speechIndex(active.shape, active.variant);
    this.lastDrawnIdx = target;
    const now = performance.now();
    const layer = { idx: target, bornMs: now, durMs: 0 };
    if (plan.bridge && !active.shape && seconds - plan.bridge.start < 0.09) {
      this.layers = [
        { idx: plan.bridge.from, bornMs: now, durMs: 0 },
        { idx: target, bornMs: now - (seconds - plan.bridge.start) * 1000, durMs: 90 },
      ];
      this._renderComposite(now);
      return;
    }
    plan.bridge = null;
    this.layers = [layer];
    this._renderComposite(now);
    if (this.motion && from !== to) {
      try {
        this.motion.draw(this.ctx, this.activePose, this._speechIndex(from.shape, from.variant),
          this._speechIndex(to.shape, to.variant), mix);
      } catch {
        // Some hosts allow image drawing but block pixel readback.
        this.motion = null;
      }
    }
    this.blink?.draw(this.ctx, this.activePose, seconds, active.shape);
  }

  // Manual frame inspection and legacy hosts without a continuous clock.
  renderSpeakingFrame(viseme, variant) {
    if (!this.loaded) return;
    this.framesInPose += 1;

    if (this.pack.poseCount > 1 && this.bridgeQueue.length === 0) {
      if (this.framesInPose >= 2.3 * this.pack.fps && viseme === 0) {
        this.poseWalkIdx = (this.poseWalkIdx + 1) % SPEAK_POSE_WALK.length;
        const nextPose = SPEAK_POSE_WALK[this.poseWalkIdx] % this.pack.poseCount;
        if (nextPose !== this.activePose) {
          this._queuePoseTransition(this.activePose, nextPose);
          this.activePose = nextPose;
          this.framesInPose = 0;
        }
      }
    }

    // A pose transition must never displace a timed phoneme frame.
    if (viseme !== 0) this.bridgeQueue = [];
    if (this.bridgeQueue.length > 0) {
      const bridgePoolIdx = this.bridgeQueue.shift();
      this.drawPoolFrame(bridgePoolIdx, { blendMs: 135 });
      return;
    }

    // Avoid displaying two sets of teeth or jaw contours for a full refresh.
    this.drawPoolFrame(this._speechIndex(viseme, variant), { blendMs: Math.min(16, 400 / this.pack.fps) });
  }
}
