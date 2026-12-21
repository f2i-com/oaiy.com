// Optional WebGPU backend for STT. No imports, WASM extensions or extra weights.
// Rust owns segmentation, log-mels, retries, log-softmax, CTC and word timings.
// Each suspended inference submits one command buffer and reads back only logits.
const shaders = /* wgsl */ `
const D = 176u;
const HEADS = 4u;
const DK = D / HEADS;
const MAX_FRAMES = 640u;
struct Params {
  x: u32, y: u32, w: u32, b: u32,
  n: u32, cols: u32, rows: u32, mode: u32,
  aux: u32, key: u32, value: u32, pos: u32,
}
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

// First stride-2 convolution. The output is [time, frequency, channel].
@compute @workgroup_size(64)
fn conv0(@builtin(global_invocation_id) gid: vec3u) {
  let ch = gid.x;
  if (ch >= D) { return; }
  let t = gid.y / 40u;
  let f = gid.y % 40u;
  var s = weights[p.b + ch];
  for (var k = 0u; k < 9u; k++) {
    let tt = t * 2u + k / 3u - 1u;
    let ff = f * 2u + k % 3u - 1u;
    if (tt < p.n && ff < 80u) {
      s += weights[p.w + ch * 9u + k] * a[p.x + tt * 80u + ff];
    }
  }
  a[p.y + gid.y * D + ch] = max(0.0, s);
}

// Matrix tiles are 32 time rows by 32 output channels. Eight by eight
// threads reuse two 32 x 16 tiles, accumulating a 4 x 4 patch per thread.
var<workgroup> xs: array<vec4f, 128>;
var<workgroup> ws: array<vec4f, 128>;
fn fetchX(row: u32, col: u32) -> vec4f {
  if (row >= p.n) { return vec4f(0.0); }
  var idx = p.x + row * p.cols + col;
  if (p.mode == 1u) {
    // Fuse the 3x3 im2col gather into the second convolution. Materializing
    // all patches alone would take another 72 MiB for a 24 s pass.
    let k = col / D;
    let tt = (row / 20u) * 2u + k / 3u - 1u;
    let ff = (row % 20u) * 2u + k % 3u - 1u;
    if (tt >= p.aux || ff >= 40u) { return vec4f(0.0); }
    idx = p.x + (tt * 40u + ff) * D + col % D;
  }
  return vec4f(a[idx], a[idx+1u], a[idx+2u], a[idx+3u]);
}

@compute @workgroup_size(8, 8)
fn linear(@builtin(local_invocation_id) lid: vec3u,
          @builtin(workgroup_id) group: vec3u) {
  let i = group.y * 32u;
  let j = group.x * 32u;
  let thread = lid.y * 8u + lid.x;
  var acc: array<vec4f, 4>;
  // The encoder's inner dimensions are all multiples of 16. The number of
  // classes is not, so the last tile masks invalid rows of the weight matrix.
  for (var k = 0u; k < p.cols; k += 16u) {
    for (var z = thread; z < 128u; z += 64u) {
      let col = k + (z % 4u) * 4u;
      let row = z / 4u;
      xs[z] = fetchX(i + row, col);
      var v = vec4f(0.0);
      if (j + row < p.rows) {
        let idx = p.w + (j + row) * p.cols + col;
        v = vec4f(weights[idx], weights[idx+1u], weights[idx+2u], weights[idx+3u]);
      }
      ws[z] = v;
    }
    workgroupBarrier();
    for (var h = 0u; h < 4u; h++) {
      let q = lid.x * 16u + h;
      let w0 = ws[q];
      let w1 = ws[q + 4u];
      let w2 = ws[q + 8u];
      let w3 = ws[q + 12u];
      for (var r = 0u; r < 4u; r++) {
        let x = xs[lid.y * 16u + r * 4u + h];
        acc[r] += vec4f(dot(x,w0), dot(x,w1), dot(x,w2), dot(x,w3));
      }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < 4u; r++) {
    let row = i + lid.y * 4u + r;
    for (var c = 0u; c < 4u; c++) {
      let col = j + lid.x * 4u + c;
      if (row < p.n && col < p.rows) {
        let idx = p.y + row * p.rows + col;
        let s = acc[r][c] + weights[p.b + col];
        var y = s;
        switch (p.mode) {
          case 1u: { y = max(0.0, s); }       // second convolution + ReLU
          case 2u: { y = s * sqrt(f32(D)); }  // encoder input scale
          case 3u: { y = s / (1.0 + exp(-s)); }
          case 4u: { y = a[idx] + 0.5 * s; }
          case 5u: { y = a[idx] + s; }
          default: {}
        }
        a[idx] = y;
      }
    }
  }
}

var<workgroup> partial: array<f32, 64>;
fn reduce(v: f32, id: u32, maximum: bool) -> f32 {
  partial[id] = v;
  workgroupBarrier();
  for (var step = 32u; step > 0u; step >>= 1u) {
    if (id < step) {
      let l = partial[id];
      let r = partial[id + step];
      partial[id] = select(l + r, max(l, r), maximum);
    }
    workgroupBarrier();
  }
  let result = partial[0];
  workgroupBarrier();
  return result;
}

@compute @workgroup_size(64)
fn norm(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let start = group.x * D;
  var total = 0.0;
  for (var c = id; c < D; c += 64u) { total += a[p.x + start + c]; }
  let mean = reduce(total, id, false) / f32(D);
  var variance = 0.0;
  for (var c = id; c < D; c += 64u) {
    let delta = a[p.x + start + c] - mean;
    variance += delta * delta;
  }
  let inv = inverseSqrt(reduce(variance, id, false) / f32(D) + 1e-5);
  for (var c = id; c < D; c += 64u) {
    a[p.y + start + c] = (a[p.x + start + c] - mean) * inv * weights[p.w + c] + weights[p.b + c];
  }
}

// One workgroup per (time, head), with score scratch bounded by the Rust
// pass limit. No quadratic score buffer, including during alignment retries.
var<workgroup> scores: array<f32, MAX_FRAMES>;
@compute @workgroup_size(64)
fn attention(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let t = group.x;
  let off = group.y * DK;
  var largest = -1e30;
  for (var j = id; j < p.n; j += 64u) {
    var content = 0.0;
    var relative = 0.0;
    for (var k = off; k < off + DK; k++) {
      let qi = a[p.x + t * D + k];
      content += (qi + weights[p.w + k]) * a[p.key + j * D + k];
      relative += (qi + weights[p.b + k]) * a[p.pos + (p.n - 1u - t + j) * D + k];
    }
    let score = (content + relative) * inverseSqrt(f32(DK));
    scores[j] = score;
    largest = max(largest, score);
  }
  let peak = reduce(largest, id, true);
  var total = 0.0;
  for (var j = id; j < p.n; j += 64u) {
    let s = exp(scores[j] - peak);
    scores[j] = s;
    total += s;
  }
  let denom = reduce(total, id, false);
  if (id < DK) {
    var out = 0.0;
    for (var j = 0u; j < p.n; j++) {
      let prob = scores[j] / denom;
      if (prob > 1e-9) { out += prob * a[p.value + j * D + off + id]; }
    }
    a[p.y + t * D + off + id] = out;
  }
}

@compute @workgroup_size(64)
fn gated(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= D) { return; }
  let i = p.x + gid.y * D * 2u + gid.x;
  a[p.y + gid.y * D + gid.x] = a[i] / (1.0 + exp(-a[i + D]));
}

@compute @workgroup_size(64)
fn depthwise(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= D) { return; }
  var sum = weights[p.b + c];
  for (var k = 0u; k < 31u; k++) {
    let t = gid.y + k - 15u;
    if (t < p.n) { sum += weights[p.w + c * 31u + k] * a[p.x + t * D + c]; }
  }
  a[p.y + gid.y * D + c] = sum / (1.0 + exp(-sum));
}
`;

// One tensor pair per entry in Encoder::webgpu_layout. Preserve its shapes as
// an ABI check, before any GPU allocations or reads from the weight buffer.
const D = 176, HEADS = 4, CLASSES = 1025, MAX_FRAMES = 640;
const aligned = (n, alignment) => Math.ceil(n / alignment) * alignment;
const paramsBytes = 12 * 4;
const maxOps = 512;

function loadWeights(wasm, device, words) {
  const [dim, heads, count, classes, kernel, mels] = words;
  if (dim !== D || heads !== HEADS || classes !== CLASSES || kernel !== 31 || mels !== 80
    || count !== 16 || words.length !== 6 + 4 * (4 + count * 18)) {
    throw Error("Unsupported Conformer model");
  }
  let next = 6, size = 0;
  const tensors = [];
  function tensor(len) {
    const start = size;
    const ptr = words[next++];
    if (words[next++] !== len || ptr % 4 !== 0 || ptr + len * 4 > wasm.memory.buffer.byteLength) {
      throw Error("Unexpected model tensor");
    }
    tensors.push({ start, ptr, len });
    size += len;
    return start;
  }
  const layer = (cols = 1, rows = D) => [tensor(cols * rows), tensor(rows)];
  const first = layer(9), second = layer(D * 9), projection = layer(D * 20);
  const layers = Array.from({ length: count }, () => ({
    norm1: layer(), ff1: layer(D, D * 4), out1: layer(D * 4),
    normAtt: layer(), q: layer(D), k: layer(D), v: layer(D), pos: layer(D),
    bias: layer(), outAtt: layer(D),
    normConv: layer(), expand: layer(D, D * 2), dw: layer(31), outConv: layer(D),
    norm2: layer(), ff2: layer(D, D * 4), out2: layer(D * 4), normOut: layer(),
  }));
  const final = layer(D, CLASSES);
  const buffer = device.createBuffer({
    label: "STT Conformer weights", size: size * 4,
    usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  try {
    const dst = new Float32Array(buffer.getMappedRange());
    for (const { start, ptr, len } of tensors) {
      dst.set(new Float32Array(wasm.memory.buffer, ptr, len), start);
    }
  } finally {
    buffer.unmap();
  }
  return { buffer, first, second, projection, layers, final };
}

function plan(model, frames, stride) {
  const half = Math.ceil(frames / 2), n = Math.ceil(half / 2);
  if (!n || n > MAX_FRAMES) throw Error("Input outside WebGPU pass limits");
  const params = new Uint32Array(maxOps * stride);
  const steps = [];
  function add(kernel, gx, gy, x, y, [w, b], ...args) {
    const offset = steps.length * stride;
    params.set([x, y, w, b, ...args], offset);
    steps.push({ kernel, gx, gy, offset: offset * 4 });
  }
  function linear(weights, x, y, cols, rows, mode = 0, times = n, aux = 0) {
    add("linear", Math.ceil(rows / 32), Math.ceil(times / 32), x, y,
      weights, times, cols, rows, mode, aux);
  }
  // Reuse the subsampling workspace during the encoder stack. A and B
  // alternate for residuals, leaving all other intermediates transient.
  let size = 0;
  function alloc(len) {
    const start = size;
    size += len;
    return start;
  }
  const positions = alloc((2 * n - 1) * D);
  const span = n * D;
  let a = alloc(span);
  const free = size;
  const conv1 = alloc(half * 40 * D);
  const conv2 = alloc(n * 20 * D);
  const mel = conv2; // overwritten by conv2 after conv0
  add("conv0", Math.ceil(D / 64), half * 40, mel, conv1, model.first, frames);
  linear(model.second, conv1, conv2, D * 9, D, 1, n * 20, half);
  linear(model.projection, conv2, a, D * 20, D, 2);
  const subSize = size;
  size = free;
  let b = alloc(span);
  const norm = alloc(span);
  const q = alloc(span), k = alloc(span), v = alloc(span);
  const pos = alloc((2 * n - 1) * D);
  const tmp = alloc(4 * span);
  const context = alloc(span);
  const logits = free + span;
  for (const l of model.layers) {
    add("norm", n, 1, a, norm, l.norm1);
    linear(l.ff1, norm, tmp, D, D * 4, 3);
    linear(l.out1, tmp, a, D * 4, D, 4);
    add("norm", n, 1, a, norm, l.normAtt);
    linear(l.q, norm, q, D, D);
    linear(l.k, norm, k, D, D);
    linear(l.v, norm, v, D, D);
    linear(l.pos, positions, pos, D, D, 0, 2 * n - 1);
    add("attention", n, HEADS, q, context, l.bias, n, 0, 0, 0, 0, k, v, pos);
    linear(l.outAtt, context, a, D, D, 5);
    add("norm", n, 1, a, norm, l.normConv);
    linear(l.expand, norm, tmp, D, D * 2);
    add("gated", Math.ceil(D / 64), n, tmp, q, [0, 0]);
    add("depthwise", Math.ceil(D / 64), n, q, k, l.dw, n);
    linear(l.outConv, k, a, D, D, 5);
    add("norm", n, 1, a, norm, l.norm2);
    linear(l.ff2, norm, tmp, D, D * 4, 3);
    linear(l.out2, tmp, a, D * 4, D, 4);
    add("norm", n, 1, a, b, l.normOut);
    [a, b] = [b, a];
  }
  linear(model.final, a, logits, D, CLASSES);
  return { positions, mel, logits, n, size: Math.max(size, subSize), params, steps };
}

// Bound startup and driver stalls. A timed-out device request is destroyed
// even when the browser eventually resolves it after fallback.
function bounded(promise, milliseconds, late) {
  let timer, expired = false;
  const work = Promise.resolve(promise).then(value => {
    if (expired) late?.(value);
    return value;
  });
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      expired = true;
      reject(Error("WebGPU timed out"));
    }, milliseconds);
  });
  return Promise.race([work, timeout]).finally(() => clearTimeout(timer));
}

async function checked(device, fn) {
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  try {
    return await fn();
  } finally {
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    const error = errors.find(Boolean);
    if (error) throw Error(error.message || "GPU operation failed");
  }
}

async function makeEncoder(wasm, device, weights) {
  const strideBytes = aligned(paramsBytes, device.limits.minUniformBufferOffsetAlignment);
  const params = device.createBuffer({ label: "STT parameters", size: strideBytes * maxOps,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const groupLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
  ] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });
  const module = device.createShaderModule({ label: "STT Conformer", code: shaders });
  const pipelines = {};
  const kernels = ["linear", "conv0", "attention", "norm", "gated", "depthwise"];
  await Promise.all(kernels.map(async entryPoint => {
    pipelines[entryPoint] = await device.createComputePipelineAsync({
      label: "STT " + entryPoint, layout, compute: { module, entryPoint },
    });
  }));
  const model = loadWeights(wasm, device, weights);
  let scratch, readback, group;
  function reserve(size, length) {
    if (!scratch || scratch.size < size) {
      scratch?.destroy();
      scratch = device.createBuffer({ label: "STT activations", size: aligned(size, 256 * 1024),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      group = device.createBindGroup({ layout: groupLayout, entries: [
        { binding: 0, resource: { buffer: model.buffer } },
        { binding: 1, resource: { buffer: scratch } },
        { binding: 2, resource: { buffer: params, size: paramsBytes } },
      ] });
    }
    if (!readback || readback.size < length) {
      readback?.destroy();
      readback = device.createBuffer({ label: "STT logits", size: aligned(length, 64 * 1024),
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
  }
  return async function encode([melPtr, melLen, posPtr, posLen, dst, len]) {
    const { steps, n, size, mel, positions, logits, params: data } =
      plan(model, melLen / 80, strideBytes / 4);
    if (len !== n * CLASSES || posLen !== (2 * n - 1) * D) throw Error("Bad encoder shapes");
    reserve(size * 4, len * 4);
    device.queue.writeBuffer(params, 0, data, 0, steps.length * strideBytes / 4);
    device.queue.writeBuffer(scratch, 4 * mel, wasm.memory.buffer, melPtr, melLen * 4);
    device.queue.writeBuffer(scratch, 4 * positions, wasm.memory.buffer, posPtr, posLen * 4);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    let previous;
    for (const { kernel, gx, gy, offset } of steps) {
      if (previous !== kernel) pass.setPipeline(pipelines[kernel]);
      previous = kernel;
      pass.setBindGroup(0, group, [offset]);
      pass.dispatchWorkgroups(gx, gy);
    }
    pass.end();
    encoder.copyBufferToBuffer(scratch, logits * 4, readback, 0, len * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, len * 4);
    try {
      const output = new Float32Array(readback.getMappedRange(0, len * 4));
      let nonzero = false;
      for (let i = 0; i < output.length; i++) {
        if (!Number.isFinite(output[i])) throw Error("Invalid WebGPU logits");
        nonzero ||= output[i] !== 0;
      }
      if (!nonzero) throw Error("Empty WebGPU logits");
      // Only the caller still owning this job may write to suspended WASM
      // state. A late readback after timeout must not touch recycled memory.
      return { dst, logits: output.slice() };
    } finally {
      readback.unmap();
    }
  };
}

/**
 * Initialize one independent embedded English recognizer. Pass gpu: null to
 * force CPU or supply a WebGPU provider when navigator.gpu is unavailable.
 * transcribeWav / transcribe return the regular { text, words, ... } result.
 */
export async function createRecognizer(wasmBytes, {
  gpu = globalThis.navigator?.gpu,
  onFallback,
  timeoutMs = 15000,
} = {}) {
  const instance = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = (instance.instance ?? instance).exports;
  const decoder = new TextDecoder();
  const message = () => decoder.decode(new Uint8Array(
    wasm.memory.buffer, wasm.stt_json_ptr(), wasm.stt_json_len()));
  const words = () => new Uint32Array(wasm.memory.buffer, wasm.stt_bytes_ptr(), wasm.stt_bytes_len() / 4);
  function check(status) {
    if (status < 0) throw Error(message() || "STT failed");
    return status;
  }
  const handle = check(wasm.stt_new(0, 0, 0, 0));
  // Some native WebGPU providers tie process lifetime to the root GPU
  // object. Hold it until disposal, even when the caller passed an inline
  // provider and V8 collects during a long recording.
  const owner = { gpu };
  let encode, device, fallbackReason = null, disposed = false;
  function fallback(error) {
    if (disposed || fallbackReason) return;
    fallbackReason = String(error?.message || error || "WebGPU unavailable").slice(0, 300);
    encode = null;
    device?.destroy();
    device = null;
    owner.gpu = null;
    try { onFallback?.(fallbackReason); } catch { /* diagnostics are optional */ }
  }

  if (gpu !== null) {
    try {
      if (!gpu || !wasm.stt_gpu_weights) throw Error(!gpu ? "WebGPU unavailable" : "CPU-only STT build");
      const adapter = await bounded(owner.gpu.requestAdapter(), timeoutMs);
      if (!adapter || adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter) {
        throw Error("No hardware WebGPU adapter");
      }
      device = await bounded(adapter.requestDevice(), timeoutMs, d => d.destroy());
      device.lost.then(info => fallback(info.message || "WebGPU device lost"));
      device.addEventListener("uncapturederror", event => fallback(event.error));
      check(wasm.stt_gpu_weights());
      const run = await bounded(checked(device, () => makeEncoder(wasm, device, words())), timeoutMs);
      if (device) encode = run;
    } catch (error) {
      fallback(error);
    }
  }

  function upload(samples, rate) {
    if (rate === 0) {
      const ptr = wasm.stt_alloc(samples.length);
      new Uint8Array(wasm.memory.buffer, ptr, samples.length).set(samples);
      return ptr;
    }
    const ptr = wasm.stt_alloc_f32(samples.length);
    new Float32Array(wasm.memory.buffer, ptr, samples.length).set(samples);
    return ptr;
  }

  async function run(samples, rate) {
    if (disposed) throw Error("Recognizer disposed");
    let ptr = upload(samples, rate);
    if (encode) {
      check(wasm.stt_gpu_begin(rate));
      try {
        while (check(wasm.stt_gpu_poll())) {
          const result = await bounded(checked(device, () => encode(words())), timeoutMs);
          if (!encode) throw Error("WebGPU device lost");
          new Float32Array(wasm.memory.buffer, result.dst, result.logits.length).set(result.logits);
        }
        return JSON.parse(message());
      } catch (error) {
        wasm.stt_gpu_cancel();
        fallback(error);
        // Replay the whole job on CPU, including any passes completed before
        // the device was lost. Partial transcripts are never published.
        ptr = upload(samples, rate);
      }
    }
    if (rate === 0) check(wasm.stt_transcribe_wav(handle, ptr, samples.length));
    else check(wasm.stt_transcribe_pcm(handle, ptr, samples.length, rate));
    return JSON.parse(message());
  }

  // Own each input across awaits, and never overlap mutable WASM scratch.
  let tail = Promise.resolve();
  function enqueue(data, rate) {
    const job = tail.then(() => run(data, rate));
    tail = job.catch(() => {});
    return job;
  }
  return {
    get backend() { return encode ? "webgpu" : "cpu"; },
    get fallbackReason() { return fallbackReason; },
    async transcribeWav(bytes) {
      if (!(bytes instanceof Uint8Array || bytes instanceof ArrayBuffer)) throw TypeError("Expected WAV bytes");
      return enqueue(new Uint8Array(bytes instanceof ArrayBuffer ? bytes.slice(0) : bytes), 0);
    },
    async transcribe(samples, rate = 16000) {
      if (!(samples instanceof Float32Array) || !Number.isSafeInteger(rate) || rate < 4000 || rate > 384000) {
        throw TypeError("Expected mono Float32Array and sample rate in 4000–384000 Hz");
      }
      return enqueue(samples.slice(), rate);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      tail.then(() => {
        encode = null;
        device?.destroy();
        device = null;
        owner.gpu = null;
        wasm.stt_drop(handle);
      });
    },
  };
}
