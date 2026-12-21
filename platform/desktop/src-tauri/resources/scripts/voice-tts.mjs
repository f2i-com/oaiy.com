// Optional async host for the same zero-import tts.wasm and TTSN model as
// the synchronous CPU API. No external modules and no network access.
const common = /* wgsl */ `
struct Shape {
  inputs: u32,
  outputs: u32,
  taps: u32,
  mode: u32,
}
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> d: Shape;

// Same erf approximation as gelu_exact in src/neural.rs.
fn gelu(x: f32) -> f32 {
  let z = abs(x) * 0.7071067811865475;
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let y = 1.0 - (((((1.0614054 * t - 1.453152) * t) + 1.4214137) * t - 0.28449674) * t + 0.2548296)
          * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * y);
}
`;

// An 8x8 group writes 32 frames x 32 channels. Each invocation accumulates
// four rows and four channels. Padding the ends of each convolution in the
// tile load avoids materializing an expanded input for every convolution.
const project = common + /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;
var<workgroup> xt: array<vec4f, 256>;
var<workgroup> wt: array<vec4f, 256>;

fn dot4(v: vec4f, a: vec4f, b: vec4f, c: vec4f, e: vec4f) -> vec4f {
  return vec4f(dot(v, a), dot(v, b), dot(v, c), dot(v, e));
}

fn save(frame: u32, col: u32, frames: u32, acc: vec4f) {
  if (frame >= frames) { return; }
  for (var j = 0u; j < 4u; j++) {
    let channel = col + 8u * j;
    if (channel < d.outputs) {
      let offset = d.inputs * d.taps * d.outputs + channel;
      let index = frame * d.outputs + channel;
      var v = acc[j] + w[offset / 4u][offset % 4u];
      switch d.mode {
        case 1u: { v = gelu(v); }
        case 2u: { v += dst[index]; }
        case 3u: {
          let gamma = offset + d.outputs;
          v = dst[index] + v * w[gamma / 4u][gamma % 4u];
        }
        default: {}
      }
      dst[index] = v;
    }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let width = d.inputs / 4u;
  let frames = arrayLength(&x) / width;
  let col = g.x * 32u + l.x;
  let frame = g.y * 32u + l.y;
  var s0 = vec4f(0.0);
  var s1 = vec4f(0.0);
  var s2 = vec4f(0.0);
  var s3 = vec4f(0.0);
  for (var tap = 0u; tap < d.taps; tap++) {
    for (var start = 0u; start < width; start += 8u) {
      let k = start + l.x;
      for (var j = 0u; j < 32u; j += 8u) {
        let row = frame + j + tap - d.taps / 2u;
        let channel = g.x * 32u + l.y + j;
        let index = l.x * 32u + l.y + j;
        var input = vec4f(0.0);
        var weight = vec4f(0.0);
        if (k < width && row < frames) { input = x[row * width + k]; }
        if (k < width && channel < d.outputs) {
          weight = w[(channel * d.taps + tap) * width + k];
        }
        xt[index] = input;
        wt[index] = weight;
      }
      workgroupBarrier();
      for (var i = 0u; i < 256u; i += 32u) {
        let a = wt[i + l.x];
        let b = wt[i + l.x + 8u];
        let c = wt[i + l.x + 16u];
        let e = wt[i + l.x + 24u];
        s0 += dot4(xt[i + l.y],       a, b, c, e);
        s1 += dot4(xt[i + l.y + 8u],  a, b, c, e);
        s2 += dot4(xt[i + l.y + 16u], a, b, c, e);
        s3 += dot4(xt[i + l.y + 24u], a, b, c, e);
      }
      workgroupBarrier();
    }
  }
  save(frame,       col, frames, s0);
  save(frame + 8u,  col, frames, s1);
  save(frame + 16u, col, frames, s2);
  save(frame + 24u, col, frames, s3);
}
`;

// One workgroup per frame. Fuse the depthwise convolution and layer norm
// so ConvNeXt only writes the normalized values to device memory.
const norm = common + /* wgsl */ `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
var<workgroup> values: array<f32, 1024>;
var<workgroup> sums: array<f32, 128>;

fn sum(lane: u32, value: f32) -> f32 {
  sums[lane] = value;
  workgroupBarrier();
  for (var step = 64u; step > 0u; step >>= 1u) {
    if (lane < step) { sums[lane] += sums[lane + step]; }
    workgroupBarrier();
  }
  let result = sums[0];
  workgroupBarrier();
  return result;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
  let channels = d.inputs;
  let frames = arrayLength(&x) / channels;
  let offset = g.x * channels;
  var partial = 0.0;
  for (var c = lane; c < channels; c += 128u) {
    var v = x[offset + c];
    if (d.taps > 0u) {
      v = w[d.taps * channels + c];
      for (var k = 0u; k < d.taps; k++) {
        let t = g.x + k - d.taps / 2u;
        if (t < frames) { v += x[t * channels + c] * w[k * channels + c]; }
      }
    }
    values[c] = v;
    partial += v;
  }
  let mean = sum(lane, partial) / f32(channels);
  var variance = 0.0;
  for (var c = lane; c < channels; c += 128u) {
    let diff = values[c] - mean;
    variance += diff * diff;
  }
  let scale = inverseSqrt(sum(lane, variance) / f32(channels) + 1e-6);
  let base = select(0u, (d.taps + 1u) * channels, d.taps > 0u);
  for (var c = lane; c < channels; c += 128u) {
    var v = (values[c] - mean) * scale * w[base + c] + w[base + channels + c];
    if (d.mode == 1u) { v = gelu(v); }
    dst[offset + c] = v;
  }
}
`;

// Standard GPUBufferUsage / GPUMapMode flag values. A Node host can inject
// just a GPU object without installing browser globals.
const usage = { read: 1, copySrc: 4, copyDst: 8, uniform: 64, storage: 128 };
const mapRead = 1;
const MiB = 1024 * 1024;

async function checked(device, run) {
  const scopes = ["validation", "internal", "out-of-memory"];
  for (const type of scopes) device.pushErrorScope(type);
  try {
    return await run();
  } finally {
    const errors = await Promise.all(scopes.map(() => device.popErrorScope()));
    const error = errors.find(Boolean);
    if (error) throw new Error(error.message || "WebGPU operation failed");
  }
}

function upload(device, values, flags) {
  // Projection weights are read as vec4f. The final bias has 1026 channels.
  const size = Math.ceil(values.byteLength / 16) * 16;
  const buffer = device.createBuffer({ size, usage: flags, mappedAtCreation: true });
  try {
    new values.constructor(buffer.getMappedRange()).set(values);
  } finally {
    buffer.unmap();
  }
  return buffer;
}

async function buildDecoder(device, wasm, handle, tensor, check, readJson, isActive) {
  const [projection, normalization] = await Promise.all([project, norm].map(code =>
    device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
    })
  ));
  if (!isActive()) throw new Error("WebGPU setup cancelled");
  const layers = [];
  // Hidden state, two scratch buffers, Mel features, then the final spectrum.
  const widths = [0, 0, 0, 0, 0];
  let weightBytes = 0;
  for (let i = 0; check(wasm.tts_gpu_layer(handle, i)); ++i) {
    const [op, from, to, inputs, outputs, taps, mode] = JSON.parse(readJson());
    const data = tensor();
    weightBytes += data.byteLength;
    if (inputs % 4 || (op === "norm" && inputs > 1024) || weightBytes > 64 * MiB) {
      throw new Error("Model exceeds the WebGPU decoder's supported shape or weight budget");
    }
    widths[from] = Math.max(widths[from], inputs);
    widths[to] = Math.max(widths[to], outputs);
    const shape = new Uint32Array([inputs, outputs, taps, mode]);
    const pipeline = op === "project" ? projection : normalization;
    layers.push({
      from, to, inputs, outputs, pipeline,
      layout: pipeline.getBindGroupLayout(0),
      weights: upload(device, data, usage.storage),
      uniform: upload(device, shape, usage.uniform),
    });
  }
  const spectrum = widths[4];
  const floatsPerFrame = widths.reduce((a, b) => a + b) + spectrum;
  return async input => {
    const frames = input.length / layers[0].inputs;
    if (!Number.isInteger(frames) || frames < 1 || frames * floatsPerFrame * 4 > 48 * MiB) {
      throw new Error("Phrase exceeds the WebGPU decoder's scratch space");
    }
    const buffer = (channels, flags) => device.createBuffer({ size: frames * channels * 4, usage: flags });
    const buffers = [];
    let readback;
    try {
      for (const width of widths) buffers.push(buffer(width, usage.storage | usage.copySrc | usage.copyDst));
      readback = buffer(spectrum, usage.read | usage.copyDst);
      device.queue.writeBuffer(buffers[0], 0, input);
      const commands = device.createCommandEncoder();
      const pass = commands.beginComputePass();
      for (const layer of layers) {
        const { from, to, inputs, outputs, layout, pipeline, weights, uniform } = layer;
        const bindings = device.createBindGroup({ layout, entries: [
          { binding: 0, resource: { buffer: buffers[from], size: frames * inputs * 4 } },
          { binding: 1, resource: { buffer: weights } },
          { binding: 2, resource: { buffer: buffers[to], size: frames * outputs * 4 } },
          { binding: 3, resource: { buffer: uniform } },
        ] });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindings);
        if (pipeline === projection) pass.dispatchWorkgroups(Math.ceil(outputs / 32), Math.ceil(frames / 32));
        else pass.dispatchWorkgroups(frames);
      }
      pass.end();
      commands.copyBufferToBuffer(buffers[4], 0, readback, 0, frames * spectrum * 4);
      device.queue.submit([commands.finish()]);
      await readback.mapAsync(mapRead);
      try {
        // Never hold a mapped range or WASM pointer across an await. An
        // unrelated synchronous SDK call may grow memory, even in the Studio.
        return new Float32Array(readback.getMappedRange()).slice();
      } finally {
        readback.unmap();
      }
    } finally {
      readback?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

// The zero-import ABI holds one pending phrase at a time. Different voices
// using the same SDK instance must take turns, including across GPU waits.
const queues = new WeakMap();

function bindings(wasm) {
  const decoder = new TextDecoder();
  const readJson = () => decoder.decode(new Uint8Array(wasm.memory.buffer, wasm.tts_json_ptr(), wasm.tts_json_len()));
  function check(status) {
    if (status < 0) throw new Error(readJson());
    return status;
  }
  function put(bytes) {
    const ptr = wasm.tts_alloc(bytes.byteLength);
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    new Uint8Array(wasm.memory.buffer, ptr, bytes.byteLength).set(view);
    return [ptr, bytes.byteLength];
  }
  return { readJson, check, put };
}

async function bounded(work, timeoutMs, stage, lateCleanup) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error("WebGPU " + stage + " timed out")), timeoutMs);
  });
  try {
    return await Promise.race([work, timeout]);
  } catch (error) {
    if (lateCleanup) work.then(lateCleanup, () => {});
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

/** Used by TTS.enableWebGPU with an already loaded neural overlay. */
export async function createSpeechRenderer(wasm, handle, readSpeech, {
  gpu = globalThis.navigator?.gpu,
  onFallback,
  timeoutMs = 10000,
} = {}) {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2147483647) {
    throw new RangeError("timeoutMs must be a positive timer interval");
  }
  const { check, put, readJson } = bindings(wasm);
  const encoder = new TextEncoder();
  const tensor = () => new Float32Array(wasm.memory.buffer, wasm.tts_samples_ptr(), wasm.tts_samples_len());
  // Native hosts such as Dawn need the GPU owner kept alive for the device's
  // full lifetime. Keeping just the device can crash the process during GC.
  const runtime = { gpu, device: null, decode: null };
  let fallbackReason = null;
  let closed = false;
  let pending = Promise.resolve();

  function stop() {
    runtime.decode = null;
    const device = runtime.device;
    runtime.device = null;
    device?.destroy();
    runtime.gpu = null;
  }

  function fallback(reason) {
    if (fallbackReason !== null || closed) return;
    fallbackReason = reason?.message || String(reason || "WebGPU unavailable");
    stop();
    onFallback?.(fallbackReason);
  }

  if (gpu !== null) {
    try {
      if (!gpu) throw new Error("WebGPU is unavailable");
      if (!wasm.tts_gpu_layer) throw new Error("This tts.wasm predates WebGPU");
      const adapter = await bounded(gpu.requestAdapter(), timeoutMs, "adapter selection");
      if (!adapter || adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter) {
        throw new Error("No hardware WebGPU adapter");
      }
      const device = await bounded(adapter.requestDevice(), timeoutMs, "device creation", late => late.destroy());
      runtime.device = device;
      const active = () => device === runtime.device;
      device.lost.then(info => {
        if (active()) fallback(info.message || "WebGPU device lost");
      });
      device.addEventListener("uncapturederror", event => {
        if (active()) fallback(event.error || "Uncaptured WebGPU error");
      });
      const graph = await bounded(checked(device, () =>
        buildDecoder(device, wasm, handle, tensor, check, readJson, active)
      ), timeoutMs, "decoder setup");
      if (active()) runtime.decode = graph;
    } catch (error) {
      fallback(error);
    }
  }

  async function render(text) {
    if (closed) throw new Error("Synthesizer disposed");
    const bytes = encoder.encode(text);
    if (runtime.decode) {
      // Input validation errors are separate from GPU failures.
      let next = check(wasm.tts_gpu_start(handle, ...put(bytes), Boolean(readSpeech)));
      try {
        while (next) {
          const spectrum = await bounded(checked(runtime.device, () => runtime.decode(tensor())),
            timeoutMs, "inference");
          if (!runtime.decode) throw new Error("WebGPU device lost");
          const ptr = wasm.tts_alloc_f32(spectrum.length);
          new Float32Array(wasm.memory.buffer, ptr, spectrum.length).set(spectrum);
          next = check(wasm.tts_gpu_next());
        }
      } catch (error) {
        // Restart from the original text. Never splice partial GPU output to
        // a differently seeded CPU continuation.
        wasm.tts_gpu_cancel();
        if (closed) throw error;
        fallback(error);
      }
    }
    if (!runtime.decode) {
      if (closed) throw new Error("Synthesizer disposed");
      const speak = readSpeech ? wasm.tts_speak : wasm.tts_speak_wav;
      check(speak(handle, ...put(bytes)));
    }
    if (readSpeech) return readSpeech();
    return new Uint8Array(wasm.memory.buffer, wasm.tts_bytes_ptr(), wasm.tts_bytes_len()).slice();
  }

  return {
    get backend() { return runtime.decode ? "webgpu" : "cpu"; },
    get fallbackReason() { return fallbackReason; },
    speak(text) {
      if (closed) return Promise.reject(new Error("Synthesizer disposed"));
      if (typeof text !== "string") return Promise.reject(new TypeError("Expected text"));
      const result = (queues.get(wasm) ?? Promise.resolve()).then(() => render(text));
      pending = result.catch(() => {});
      queues.set(wasm, pending);
      return result;
    },
    async dispose() {
      if (!closed) {
        closed = true;
        await pending;
        stop();
      }
    },
  };
}

/**
 * Load a TTSN voice from bytes. In a secure browser context the default is
 * navigator.gpu. Pass gpu: null to skip adapter discovery, or inject the GPU
 * from a Node WebGPU implementation. Each instance serializes its renders.
 */
export async function createSynthesizer(wasmBytes, neuralSpeechTtsnBytes, { voice = "female", ...options } = {}) {
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(wasmBytes, {});
  const { put, check } = bindings(wasm);
  const handle = check(wasm.tts_new(...put(new TextEncoder().encode(JSON.stringify(voice)))));
  check(wasm.tts_load_overlay(handle, ...put(neuralSpeechTtsnBytes)));
  check(wasm.tts_get_settings(handle));
  if (JSON.parse(bindings(wasm).readJson()).whisper) options.gpu = null;
  const renderer = await createSpeechRenderer(wasm, handle, null, options);
  let closing;
  return {
    get backend() { return renderer.backend; },
    get fallbackReason() { return renderer.fallbackReason; },
    speakWav: renderer.speak,
    dispose() {
      return closing ??= renderer.dispose().then(() => { wasm.tts_drop(handle); });
    },
  };
}
