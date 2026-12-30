// One private process per GPU model. The parent retains each pending
// request until it succeeds and can retry on the original CPU-only build.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { made, runtime } from './voice-assets.mjs';
import { performer } from './voice-effects.mjs';
import { spelled } from './voice-engines.mjs';

async function webgpu(dir) {
  if (globalThis.navigator?.gpu) return globalThis.navigator.gpu;
  // Resolve the exact verified native file, never search NODE_PATH or a
  // local npm project. Both hosts unmap their buffers before destroying them.
  const { create, globals } = createRequire(import.meta.url)(resolve(await runtime(dir)));
  Object.assign(globalThis, globals);
  // Dawn's native lifetime follows the GPU object. Keeping only the
  // device can let GC destroy the native instance while it is in use.
  const gpu = create([]);
  Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu });
  return gpu;
}

// tts.computer's createSynthesizer, whose voice can be changed between phrases.
// The parent sends one phrase at a time, so none is changed while it is made.
async function synthesizer(wasmBytes, model, options) {
  const { createSpeechRenderer } = await import('./voice-tts.mjs');
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes, {});
  const put = data => {
    const ptr = w.tts_alloc(data.length);
    new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  };
  const check = result => {
    if (result < 0) throw new Error('tts could not process the input');
    return result;
  };
  const handle = check(w.tts_new(...put(Buffer.from(JSON.stringify('female')))));
  check(w.tts_load_overlay(handle, ...put(model)));
  const renderer = await createSpeechRenderer(w, handle, null, options);
  const perform = performer(w, handle, put, check);
  let voice;
  return {
    get backend() { return renderer.backend; },
    get fallbackReason() { return renderer.fallbackReason; },
    async speak({ text, script, settings }) {
      if (settings !== voice) {
        check(w.tts_configure(handle, ...put(Buffer.from(settings))));
        voice = settings;
      }
      if (script) return perform(text);
      const wav = Buffer.from(await renderer.speak(text));
      if (wav.length <= 44 || wav.readUInt32LE(24) !== 24000 || wav.toString('ascii', 36, 40) !== 'data') {
        throw new Error('Invalid speech audio');
      }
      return wav.subarray(44);
    },
  };
}

let failed = false;
function fallback(reason) {
  if (failed) return;
  failed = true;
  process.send({ fallback: reason || 'WebGPU unavailable' }, () => process.exit(1));
}

async function serve(dir, kind) {
  process.on('disconnect', () => process.exit(0));
  if (kind !== 'stt' && kind !== 'tts') throw new Error('Invalid speech engine');
  const gpu = await webgpu(dir);
  const options = { gpu, onFallback: fallback };
  const stt = kind === 'stt';
  const model = await made(dir, kind, async ([wasm, overlay]) => stt
    ? (await import('./voice-stt.mjs')).createRecognizer(wasm, options)
    : synthesizer(wasm, overlay, options), { gpu: true });
  if (model.backend !== 'webgpu') return fallback(model.fallbackReason);
  process.on('message', async input => {
    try {
      let result;
      if (stt) {
        const { text } = await model.transcribeWav(input);
        if (typeof text !== 'string') throw new Error('Invalid transcript');
        result = spelled(text);
      } else {
        result = await model.speak(input);
      }
      if (model.backend !== 'webgpu') return fallback(model.fallbackReason);
      if (!failed) process.send(result);
    } catch (error) {
      // The hosts signal device and shader failures via onFallback.
      // A bad recording must not switch every future call to CPU.
      if (error instanceof WebAssembly.RuntimeError || model.backend !== 'webgpu') {
        fallback('WebGPU inference failed');
      } else if (!failed) process.send(null);
    }
  });
  if (!failed) process.send('ready');
}

if (process.send) serve(process.argv[2], process.argv[3]).catch(error => fallback(error.message));
