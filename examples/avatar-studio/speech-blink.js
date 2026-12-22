// Reuse a short, aligned sequence from the same pose's idle loop. Only the
// eyelids move. Never substitute a whole idle frame for a timed speech frame.
const W = 160, H = 96;
const RX = 22, RY = 14;

// Find two aligned lids moving down together. At closure the skin above
// each lash line replaces a dark iris, and the lower strip darkens. Integral
// images keep the search cost independent of the size of the two strips.
function lidPair(anchor, frame, sums) {
  const pitch = W + 1;
  for (let y = 0; y < H; y++) {
    let row = 0;
    for (let x = 0; x < W; x++) {
      const p = (y * W + x) * 4;
      row += frame[p + 1] - anchor[p + 1];
      const i = (y + 1) * pitch + x + 1;
      sums[i] = sums[i - pitch] + row;
    }
  }
  const strip = i => (sums[i + 8] - sums[i - 8] - sums[i + 8 - 7 * pitch] + sums[i - 8 - 7 * pitch]) / 112;
  let best = null;
  for (let y = RY + 2; y < H - RY; y++) {
    let l = 0, r = 0, left = 0, right = 0;
    for (let x = W / 2 - 46; x <= W / 2 + 46; x++) {
      if (Math.abs(x - W / 2) < RX) continue;
      const i = y * pitch + x;
      const upper = strip(i), lower = strip(i + 7 * pitch);
      if (upper < 24 || lower > -9) continue;
      const contrast = upper - lower;
      if (x < W / 2) {
        if (contrast > l) { l = contrast; left = x; }
      } else if (contrast > r) { r = contrast; right = x; }
    }
    const score = Math.min(l, r);
    if (score > (best?.score || 0) && score >= Math.max(l, r) * 0.5 &&
        Math.abs(left + right - W) <= 18) {
      best = { left, right, y: y - 2, score };
    }
  }
  return best;
}

// Reject head movement, changing lighting, transparent cutout edges, and
// packs in which speech frames already move the eyes.
function aligned(anchor, frame, pair, speaking) {
  for (const cx of [pair.left, pair.right]) {
    let delta = 0, count = 0;
    for (let dy = -RY; dy < RY; dy++) {
      for (let dx = -RX; dx < RX; dx++) {
        const p = ((pair.y + dy) * W + cx + dx) * 4;
        if (frame[p + 3] < 245 || anchor[p + 3] < 245) return false;
        if (!speaking && (dx / RX) ** 2 + (dy / RY) ** 2 < 0.75) continue;
        for (let c = 0; c < 3; c++) delta += Math.abs(frame[p + c] - anchor[p + c]);
        count++;
      }
    }
    if (delta > count * 3 * (speaking ? 6 : 12)) return false;
  }
  return true;
}

function findBlink(pack, pose, sample) {
  const { loop, frame } = pack.poseAnchors[pose];
  const idle = pack.idleLoops[loop];
  const n = Math.min(idle.length, 36);
  if (n < 6) return null;
  const anchor = sample(idle[frame]);
  const sums = new Int32Array((W + 1) * (H + 1));
  const candidates = [];
  for (let i = 0; i < n; i++) {
    const pixels = sample(idle[i]);
    const pair = lidPair(anchor, pixels, sums);
    candidates.push(pair && aligned(anchor, pixels, pair, false) ? pair : null);
  }
  const peak = candidates.reduce((k, p, i) => (p?.score || 0) > (candidates[k]?.score || 0) ? i : k, 0);
  const pair = candidates[peak];
  if (!pair || pair.score < 70) return null;

  // Keep one contiguous close/reopen gesture. A still eye or a single
  // outlier frame cannot produce a blink.
  const nearby = p => p && Math.abs(p.y - pair.y) <= 6 &&
    Math.abs(p.left - pair.left) <= 5 && Math.abs(p.right - pair.right) <= 5;
  let first = peak, last = peak;
  while (first > 0 && nearby(candidates[first - 1])) first--;
  while (last + 1 < n && nearby(candidates[last + 1])) last++;
  if (first === 0 || last === n - 1 || last - first < 2 || last - first > 8) return null;
  for (let i = first; i <= last; i++) {
    if (!aligned(anchor, sample(idle[i]), pair, false)) return null;
  }
  const speech = pack.poseSpeaking[pose];
  for (let i = 0; i < speech.length; i += Math.max(1, pack.variantsPerViseme)) {
    const slot = i + Math.floor(pack.variantsPerViseme / 2);
    if (!aligned(anchor, sample(speech[slot]), pair, true)) return null;
  }
  return { ...pair, frames: idle.slice(first, last + 1) };
}

// Cache only the two feathered eye patches for each frame. There are no
// pixel reads, allocations or image processing in the playback loop.
function prepareBlink(pair, bitmaps, doc, scale, x0, y0) {
  const w = Math.round(RX * 2 * scale), h = Math.round(RY * 2 * scale);
  const a = Math.round(x0 + (pair.left - RX) * scale);
  const b = Math.round(x0 + (pair.right - RX) * scale);
  const y = Math.round(y0 + (pair.y - RY) * scale);
  const atlas = doc.createElement("canvas");
  atlas.width = 2 * w;
  atlas.height = h * pair.frames.length;
  const ctx = atlas.getContext("2d", { willReadFrequently: true });
  pair.frames.forEach((id, i) => {
    ctx.drawImage(bitmaps[id], a, y, w, h, 0, i * h, w, h);
    ctx.drawImage(bitmaps[id], b, y, w, h, w, i * h, w, h);
  });
  const img = ctx.getImageData(0, 0, atlas.width, atlas.height);
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const d2 = ((i + 0.5) * 2 / w - 1) ** 2 + ((j + 0.5) * 2 / h - 1) ** 2;
      const t = Math.max(0, Math.min(1, (1 - d2) / 0.50));
      const alpha = Math.round(t * t * (3 - 2 * t) * 255);
      for (let p = (j * 2 * w + i) * 4 + 3; p < img.data.length; p += 8 * w * h) {
        img.data[p] = img.data[p + w * 4] = alpha;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  const n = pair.frames.length;
  const duration = Math.min(0.26, Math.max(0.16, n * 0.035));
  return (out, elapsed) => {
    if (elapsed < 0 || elapsed >= duration) return false;
    const sourceY = Math.floor(n * elapsed / duration) * h;
    out.drawImage(atlas, 0, sourceY, w, h, a, y, w, h);
    out.drawImage(atlas, w, sourceY, w, h, b, y, w, h);
    return true;
  };
}

/** Optional CPU-only playback enhancement for stable, front-facing poses.
 * Draw once on each fresh speech composite, even when a viseme is held.
 * Return true while overlaying a blink. Reset at the next utterance.
 */
export function createSpeechBlink(pack, bitmaps, canvas) {
  if (!pack || !bitmaps?.length || typeof HTMLCanvasElement === "undefined" ||
      !(canvas instanceof HTMLCanvasElement) || !canvas.ownerDocument) return null;
  const { width, height } = pack;
  const scale = Math.min(width, height) / 256;
  if (scale < 0.5 || scale > 4 || !pack.poseAnchors?.length) return null;
  const x0 = Math.round((width - W * scale) / 2);
  const y0 = Math.round(height * 0.34 - H * scale / 2);
  const doc = canvas.ownerDocument;
  const clips = [];
  try {
    const work = doc.createElement("canvas");
    work.width = W;
    work.height = H;
    const ctx = work.getContext("2d", { willReadFrequently: true });
    const sample = index => {
      ctx.clearRect(0, 0, W, H);
      ctx.drawImage(bitmaps[index], x0, y0, W * scale, H * scale, 0, 0, W, H);
      return ctx.getImageData(0, 0, W, H).data;
    };
    for (let p = 0; p < Math.min(6, pack.poseAnchors.length); p++) {
      const pair = findBlink(pack, p, sample);
      if (pair) clips[p] = prepareBlink(pair, bitmaps, doc, scale, x0, y0);
    }
  } catch {
    // Optional readback may be unavailable on restricted canvases.
    return null;
  }
  if (!clips.length) return null;
  let earliest, deadline, started, activePose, cycle, previous;
  function reset() {
    earliest = 1.45;
    deadline = 1.88;
    started = -Infinity;
    activePose = -1;
    cycle = 0;
    previous = 0;
  }
  reset();
  return {
    reset,
    draw(ctx, poseIndex, elapsedSec, viseme) {
      if (!Number.isFinite(elapsedSec)) return false;
      if (elapsedSec < previous) reset();
      previous = elapsedSec;
      if (poseIndex !== activePose) activePose = -1;
      const clip = clips[poseIndex];
      if (!clip) return false;
      if (elapsedSec >= earliest && (viseme === 0 || elapsedSec >= deadline)) {
        started = elapsedSec;
        activePose = poseIndex;
        earliest = started + 3.1;
        deadline = started + [4.45, 3.9, 4.8][cycle++ % 3];
      }
      return activePose === poseIndex && clip(ctx, elapsedSec - started);
    },
  };
}
