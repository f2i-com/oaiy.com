// The speech clock addresses real frames in an AVP4 pack. A transition
// straddles a sound boundary, so it costs no extra audio time. Keep part of
// a short labial in full contact even between two long open vowels.
export function planSpeech(timeline, fps) {
  const spans = new Array(timeline.length);
  for (let i = 0; i < timeline.length;) {
    const [shape, variant] = timeline[i];
    let end = i + 1;
    while (end < timeline.length && timeline[end][0] === shape && timeline[end][1] === variant) end++;
    const length = (end - i) / fps;
    const contact = shape === 1 || shape === 2;
    const hold = Math.min(contact ? 0.028 : 0.012, length * (contact ? 0.60 : 0.32));
    const ramp = Math.min(0.055, (length - hold) * 0.5);
    const span = { first: i, after: end, start: i / fps, end: end / fps, ramp, shape, variant };
    spans.fill(span, i, end);
    i = end;
  }
  return spans;
}

export function samplePlan(spans, fps, seconds) {
  const index = Math.min(spans.length - 1, Math.max(0, Math.floor(seconds * fps)));
  const active = spans[index];
  if (!active) return null;
  let from = active, to = active;
  if (seconds < active.start + active.ramp && active.first > 0) from = spans[active.first - 1];
  if (seconds > active.end - active.ramp && active.after < spans.length) to = spans[active.after];
  let mix = 0;
  if (from !== to) {
    // Use one smooth curve through the boundary. Borrow more of a long
    // vowel for a short closure, rather than accelerating the jaw during
    // the last few milliseconds. Limit the midpoint shift to 16 ms.
    const dt = seconds - to.start;
    const before = Math.min(from.ramp, to.ramp + 0.032);
    const after = Math.min(to.ramp, from.ramp + 0.032);
    const u = Math.min(1, Math.max(0, (dt + before) / (before + after)));
    mix = u * u * (3 - 2 * u);
  }
  return { from, to, mix, active };
}

// A small, fixed resolution region bounds both memory and CPU time for HD
// portraits. Find it once per pose from the variation between real mouth
// shapes. Unstable, out-of-frame and low-contrast faces use ordinary frames.
const W = 120, H = 114, STEP = 6, COLS = W / STEP + 1, ROWS = H / STEP + 1;

function locate(pack, pose, frames, ctx) {
  if (pack.visemeCount < 12) return null;
  const { width, height, variantsPerViseme: variants } = pack;
  const slots = pack.poseSpeaking[pose];
  const side = Math.min(width, height);
  const left = Math.floor((width - side) / 2);
  const top = Math.floor((height - side) / 2);
  const read = shape => {
    const id = slots[(shape - 1) * variants + Math.floor(variants / 2)];
    ctx.clearRect(0, 0, 96, 96);
    ctx.drawImage(frames[id], left, top, side, side, 0, 0, 96, 96);
    return ctx.getImageData(0, 0, 96, 96).data;
  };
  const rest = read(1), open = read(9), round = read(11);
  const values = new Float32Array(96 * 96);
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    const p = 4 * i + 1;
    if (rest[p + 2] < 250 || open[p + 2] < 250 || round[p + 2] < 250) continue;
    const d = Math.abs(open[p] - rest[p]) + Math.abs(round[p] - rest[p]);
    values[i] = Math.max(0, d - 12);
    total += values[i];
  }
  let best = 0, cx = 0, cy = 0;
  for (let y = 33; y <= 75; y++) {
    for (let x = 23; x <= 73; x++) {
      let score = 0;
      for (let j = y - 4; j <= y + 4; j++) {
        for (let k = x - 10; k <= x + 10; k++) score += values[j * 96 + k];
      }
      if (score > best) { best = score; cx = x; cy = y; }
    }
  }
  if (best < 2500 || best < total * 0.12) return null;
  const scale = side / 256;
  const w = Math.round(W * scale), h = Math.round(H * scale);
  const x = Math.round(left + (cx + 0.5) * side / 96 - w / 2);
  const y = Math.round(top + (cy + 0.5) * side / 96 - 42 * scale);
  if (x < 0 || y < 0 || x + w > width || y + h > height) return null;
  return { x, y, w, h };
}

// Patch matching follows the lip and chin contours. Use a coarse search
// followed by two small refinements and a smoothed prediction from nearby
// blocks. The field is reused whenever these two frames occur again.
function flow(a, b) {
  const field = new Float32Array(COLS * ROWS * 2);
  for (let row = 1; row < ROWS - 1; row++) {
    const y = row * STEP;
    for (let col = 1; col < COLS - 1; col++) {
      const x = col * STEP;
      const index = (row * COLS + col) * 2;
      let dx = 0, dy = 0, best = Infinity;
      for (const step of [4, 2, 1]) {
        const radius = step === 4 ? 8 : step;
        const x0 = dx, y0 = dy;
        for (let v = y0 - radius; v <= y0 + radius; v += step) {
          if (y + v < 4 || y + v >= H - 4) continue;
          for (let u = x0 - radius; u <= x0 + radius; u += step) {
            if (x + u < 4 || x + u >= W - 4) continue;
            const offset = v * W + u;
            let cost = (u * u + v * v) * 1.65;
            for (let j = y - 4; j <= y + 4 && cost < best; j += 2) {
              const start = j * W + x - 4;
              for (let p = start; p <= start + 8; p += 2) {
                cost += Math.min(65, Math.abs(a[p] - b[p + offset]));
              }
            }
            if (cost < best) { dx = u; dy = v; best = cost; }
          }
        }
      }
      field[index] = dx;
      field[index + 1] = dy;
    }
  }
  const smooth = field.slice();
  for (let i = 2 * COLS + 2; i < field.length - 2 * COLS - 2; i++) {
    smooth[i] = (field[i] * 2 + field[i - 2] + field[i + 2] +
        field[i - 2 * COLS] + field[i + 2 * COLS]) / 6;
  }
  return smooth;
}

function sample(buf, i, sx, sy, c) {
  const k = i + c;
  const upper = buf[k] + sx * (buf[k + 4] - buf[k]);
  const lower = buf[k + 4 * W] + sx * (buf[k + 4 * W + 4] - buf[k + 4 * W]);
  return upper + sy * (lower - upper);
}

function interpolate(out, a, b, ab, ba, t) {
  // Both directions matter when teeth become visible or the lips close.
  // Blend along the motion field instead of superimposing two jaw lines.
  for (let y = 2; y < H - 2; y++) {
    const row = Math.floor(y / STEP), fy = y / STEP - row;
    for (let x = 2; x < W - 2; x++) {
      const pixel = (y * W + x) * 4;
      if (!out[pixel + 3]) continue;
      const col = Math.floor(x / STEP), fx = x / STEP - col;
      const k = (row * COLS + col) * 2;
      let dx = 0, dy = 0;
      for (let j = 0; j < 4; j++) {
        const q = k + 2 * ((j & 1) + (j >> 1) * COLS);
        const wt = (j & 1 ? fx : 1 - fx) * (j & 2 ? fy : 1 - fy);
        dx += wt * ((1 - t) * ab[q] - t * ba[q]);
        dy += wt * ((1 - t) * ab[q + 1] - t * ba[q + 1]);
      }
      const ax = Math.max(0, Math.min(W - 2, x - t * dx));
      const ay = Math.max(0, Math.min(H - 2, y - t * dy));
      const bx = Math.max(0, Math.min(W - 2, x + (1 - t) * dx));
      const by = Math.max(0, Math.min(H - 2, y + (1 - t) * dy));
      const ai = (Math.floor(ay) * W + Math.floor(ax)) * 4;
      const bi = (Math.floor(by) * W + Math.floor(bx)) * 4;
      for (let c = 0; c < 3; c++) {
        const av = sample(a, ai, ax % 1, ay % 1, c);
        const bv = sample(b, bi, bx % 1, by % 1, c);
        out[pixel + c] = av + (bv - av) * t;
      }
    }
  }
}

// Optional acceleration-independent path for native Canvas 2D. The frame
// scheduler also works on hosts without pixel access, including SoftN.
export function createSpeechMotion(pack, frames, canvas) {
  if (typeof document === "undefined" || !canvas || Math.min(pack.width, pack.height) < 128) return null;
  const work = document.createElement("canvas");
  work.width = W;
  work.height = H;
  const ctx = work.getContext("2d", { willReadFrequently: true });
  if (!ctx?.getImageData || !ctx.createImageData) return null;
  const output = ctx.createImageData(W, H);
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const r = Math.hypot((x - W / 2) / 58, (y - H / 2) / 55);
      output.data[4 * (y * W + x) + 3] = 255 * Math.max(0, Math.min(1, (1 - r) * 4.5));
    }
  }
  let active = -1, region;
  const crops = new Map(), motions = new Map();
  const crop = id => {
    if (crops.has(id)) return crops.get(id);
    const { x, y, w, h } = region;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(frames[id], x, y, w, h, 0, 0, W, H);
    const pixels = ctx.getImageData(0, 0, W, H).data;
    const luma = new Uint8Array(W * H);
    for (let i = 0; i < luma.length; i++) {
      const p = i * 4;
      if (pixels[p + 3] < 248 && output.data[p + 3]) return null;
      luma[i] = (pixels[p] + pixels[p + 1] * 2 + pixels[p + 2]) / 4;
    }
    const data = { pixels, luma };
    if (crops.size >= 36) crops.delete(crops.keys().next().value);
    crops.set(id, data);
    return data;
  };
  return {
    draw(dest, pose, from, to, mix) {
      if (pose !== active) {
        crops.clear();
        motions.clear();
        active = pose;
        region = locate(pack, pose, frames, ctx);
      }
      if (!region || from === to || mix <= 0.01 || mix >= 0.99) return;
      const a = crop(from), b = crop(to);
      if (!a || !b) { region = null; return; }
      const key = Math.min(from, to) * pack.poolFrameCount + Math.max(from, to);
      if (!motions.has(key)) {
        if (motions.size >= 64) motions.delete(motions.keys().next().value);
        const ab = flow(a.luma, b.luma), ba = flow(b.luma, a.luma);
        motions.set(key, from < to ? [ab, ba] : [ba, ab]);
      }
      const [ab, ba] = motions.get(key);
      interpolate(output.data, a.pixels, b.pixels, from < to ? ab : ba, from < to ? ba : ab, mix);
      ctx.putImageData(output, 0, 0);
      dest.drawImage(work, region.x, region.y, region.w, region.h);
    },
  };
}
