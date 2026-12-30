// Lightweight OAIY Voice. Only the installer needs a network connection.
// Keep the original CPU-only mode available independently of WebGPU.
import { fork } from 'node:child_process';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { isMainThread, parentPort, workerData, Worker } from 'node:worker_threads';
import util from 'node:util';
import { asset, assets, runtime } from './voice-assets.mjs';

// The voices of tts.computer, the first of them spoken in unless another is
// asked for. The desktop reads the same file to list them.
const voices = JSON.parse(readFileSync(new URL('./voice-presets.json', import.meta.url), 'utf8'));
// What a request may change of a voice (`voice_settings`): the settings its
// neural voice follows. The engine keeps each to what it can speak.
const adjustable = ['pitchHz', 'tractLengthCm', 'speed', 'expressiveness', 'pauses', 'brightness', 'neuralWeight'];
const sttModel = 'conformer-small-en';
const ttsModel = 'tts.computer-neural';
const rate = 24000;

// The short words of a conversation, said alone, are the hardest to hear: with
// nothing around them the recogniser tries eight more ways, up to a second or
// two, and a caller's "yeah" over a reply waits for it. Told to expect them it
// settles at once (typically 0.1 s). Words that sound like others a caller may
// say ("right" and "wait", "great" and "three") are left out on purpose.
const expected = ['okay', 'yeah', 'yep', 'yup', 'oh', 'mhm', 'mm', 'hmm', 'uhhuh', 'um', 'uh', 'wait', 'stop',
  'no', 'hello', 'hang', 'hold', 'sorry', 'actually', 'what', 'excuse'];
// An expected word heard less surely than this may be another one ("stop" on a
// noisy line): the recording is heard again without the list.
const unsure = 0.1;

// The voice a request asks for. A name that is not one of them (a clip's, from
// Standard) is never used to read a file: the first voice speaks. Its settings
// are whole, so nothing of the voice before it is left in the engine.
function spokenIn(name, changes) {
  const asked = typeof name === 'string' ? name.trim().toLowerCase() : '';
  const known = voices.find(voice => voice.name.toLowerCase() === asked) ?? voices[0];
  const settings = { ...known.settings };
  for (const key of adjustable) {
    if (Number.isFinite(changes?.[key])) settings[key] = changes[key];
  }
  return {
    name: known.name,
    settings: JSON.stringify({ preset: known.gender, volume: 1, variation: 0.5, folds: false, seed: 0, ...settings }),
  };
}

async function engine(dir, kind) {
  const stt = kind === 'stt';
  const bytes = await asset(dir, assets[stt ? 0 : 1], false, true);
  const { instance: { exports: w } } = await WebAssembly.instantiate(bytes, {});
  const put = data => {
    const ptr = w[kind + '_alloc'](data.length);
    new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  };
  const take = field => Buffer.from(new Uint8Array(w.memory.buffer, w[field + '_ptr'](), w[field + '_len']()));
  const check = result => {
    if (result < 0) throw new Error(kind + ' could not process the input');
    return result;
  };
  if (stt) {
    const plain = check(w.stt_new(0, 0, 0, 0));
    const told = check(w.stt_new(0, 0, 0, 0));
    check(w.stt_set_word_hints(told, ...put(Buffer.from(JSON.stringify(expected)))));
    const hear = (handle, wav) => {
      check(w.stt_transcribe_wav(handle, ...put(wav)));
      const heard = JSON.parse(take('stt_json').toString('utf8'));
      if (typeof heard.text !== 'string') throw new Error('Invalid transcript');
      return heard;
    };
    return wav => {
      const heard = hear(told, wav);
      const doubtful = heard.words?.some(({ word, confidence }) => confidence < unsure && expected.includes(word));
      return (doubtful ? hear(plain, wav) : heard).text;
    };
  }
  const handle = check(w.tts_new(...put(Buffer.from(JSON.stringify('female')))));
  check(w.tts_load_overlay(handle, ...put(await asset(dir, assets[2]))));
  let voice;
  return ({ text, settings }) => {
    if (settings !== voice) {
      check(w.tts_configure(handle, ...put(Buffer.from(settings))));
      voice = settings;
    }
    check(w.tts_speak_wav(handle, ...put(Buffer.from(text))));
    const wav = take('tts_bytes');
    if (wav.length <= 44 || wav.readUInt32LE(24) !== rate || wav.toString('ascii', 36, 40) !== 'data') {
      throw new Error('Invalid speech audio');
    }
    return wav.subarray(44);
  };
}

// The recogniser spells by sound: "o okay great", "o k", "m mm", "uhhuh". Write
// these as people do. A call goes on over an "okay" or "mm-hmm", and OAIY, the
// phone plugin and the transcript all know them by their usual spelling.
function spelled(text) {
  if (/^m+(?: m+)+$/.test(text)) return 'mm-hmm';
  return text.replace(/\bo o?k(?:ay)?\b/g, 'okay').replace(/\b(?:uhhuh|uh huh)(?: huh)?\b/g, 'uh-huh');
}

// Serialize each model's requests. A GPU device loss, hung shader or even a
// native driver crash must leave the HTTP service and the other model alive.
// Keep the first input queued until we have a complete result so CPU can
// replay it exactly once without repeating audio already sent to a caller.
// What waits behind it is let go when its asker is (a caller who spoke on, a
// reply they cut off): on a slow computer it would hold up what is wanted now.
async function lane(dir, kind, webgpu) {
  const pending = [];
  let current, timer, ready = false, started;
  const initialized = new Promise(resolve => { started = resolve; });
  const state = {
    device: webgpu ? 'webgpu' : 'cpu',
    run(input, gone) {
      return new Promise((resolve, reject) => {
        if (gone.aborted) return reject(failure(499, 'No longer wanted'));
        if (pending.length >= 8) return reject(failure(503, 'Speech engine busy'));
        const job = { input, resolve, reject };
        gone.addEventListener('abort', () => {
          const at = pending.indexOf(job);
          if (at < 1) return;
          pending.splice(at, 1);
          reject(failure(499, 'No longer wanted'));
        }, { once: true });
        pending.push(job);
        if (pending.length === 1) dispatch();
      });
    },
  };

  function dispatch() {
    if (!ready || !pending.length) return;
    if (state.device === 'cpu') {
      current.postMessage(pending[0].input);
      return;
    }
    const child = current;
    timer = setTimeout(() => unavailable(child, 'GPU request timed out'), 60000);
    try {
      child.send(pending[0].input, error => { if (error) unavailable(child, 'GPU connection closed'); });
    } catch {
      unavailable(child, 'GPU connection closed');
    }
  }

  function unavailable(worker, reason) {
    if (worker !== current) return;
    if (state.device === 'cpu') {
      console.error(kind.toUpperCase() + ' CPU worker stopped:', reason);
      process.exit(1);
    }
    clearTimeout(timer);
    current = null;
    worker?.kill();
    console.warn(kind.toUpperCase() + ' switched to CPU:', reason);
    ready = false;
    state.device = 'cpu';
    start();
  }

  function start() {
    const gpu = state.device === 'webgpu';
    try {
      current = gpu
        ? fork(new URL('./voice-webgpu.mjs', import.meta.url), [dir, kind], {
          windowsHide: true, serialization: 'advanced', stdio: ['ignore', 'inherit', 'inherit', 'ipc'],
        })
        : new Worker(new URL(import.meta.url), { workerData: { dir, kind } });
    } catch (error) {
      return unavailable(current, error.message);
    }
    const worker = current;
    if (gpu) timer = setTimeout(() => unavailable(worker, 'GPU initialization timed out'), 15000);
    worker.on('error', error => unavailable(worker, error.message));
    worker.on('exit', code => unavailable(worker, 'worker exited (' + code + ')'));
    worker.on('message', result => {
      if (current !== worker) return;
      clearTimeout(timer);
      if (gpu && result?.fallback) return unavailable(worker, result.fallback);
      if (!ready) {
        if (result !== 'ready') return unavailable(worker, 'invalid startup response');
        ready = true;
        started();
      } else {
        const job = pending.shift();
        if (result === null) job.reject(new Error('Inference failed'));
        else job.resolve(result);
      }
      dispatch();
    });
  }

  start();
  await initialized;
  return state;
}

function failure(status, message) {
  return Object.assign(new Error(message), { status });
}

async function body(req, limit) {
  if (req.headers['content-type']?.split(';')[0] !== 'application/json') throw failure(415, 'Expected JSON');
  if (Number(req.headers['content-length']) > limit) throw failure(413, 'Request too large');
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw failure(413, 'Request too large');
    chunks.push(chunk);
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8')) ?? {}; }
  catch { throw failure(400, 'Invalid JSON'); }
}

// A WAV may have metadata before its format chunk. Follow the same padded
// RIFF chunks as the desktop recorder and leave decoding to stt.computer.
function isRecording(wav) {
  if (wav.length <= 44 || wav.length > (8 << 20) || wav.toString('ascii', 0, 4) !== 'RIFF'
      || wav.toString('ascii', 8, 12) !== 'WAVE') return false;
  let at = 12;
  let format = false;
  while (at + 8 <= wav.length) {
    const size = wav.readUInt32LE(at + 4);
    const start = at + 8;
    if (start + size > wav.length) return false;
    if (wav.toString('ascii', at, at + 4) === 'fmt ') {
      format = size >= 16 && [1, 65534].includes(wav.readUInt16LE(start))
        && wav.readUInt16LE(start + 2) === 1 && wav.readUInt32LE(start + 4) === 16000
        && wav.readUInt16LE(start + 14) === 16;
    }
    if (wav.toString('ascii', at, at + 4) === 'data') return format && size > 0 && size % 2 === 0;
    at = start + size + (size & 1);
  }
  return false;
}

function wavHeader(length) {
  const header = Buffer.alloc(44);
  header.write('RIFF');
  header.writeUInt32LE(length + 36, 4);
  header.write('WAVEfmt ', 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(length, 40);
  return header;
}

// Bound the synthesis work left when a caller interrupts. Strip script controls
// such as extended pauses from user/agent text before handing it to the synth.
// The first sentence goes on its own, to be heard while the rest is made (not
// at the dot of "Dr." or "p.m.").
function* phrases(text) {
  let line = text.replace(/\[[^\]]*\]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!line) throw failure(400, 'Supply words to speak');
  const opening = /^.{20,235}?[a-z]{4}[.?!](?= [A-Z])/.exec(line)?.[0];
  if (opening) {
    yield opening;
    line = line.slice(opening.length).trimStart();
  }
  while (line.length > 240) {
    const first = line.slice(0, 240);
    const end = Math.max(first.lastIndexOf('. '), first.lastIndexOf('? '), first.lastIndexOf('! '));
    const cut = end >= 40 ? end + 1 : first.lastIndexOf(' ') > 0 ? first.lastIndexOf(' ') : 240;
    yield line.slice(0, cut);
    line = line.slice(cut).trimStart();
  }
  if (line) yield line;
}

async function serve(dir, port, webgpu) {
  const [stt, tts] = await Promise.all([lane(dir, 'stt', webgpu), lane(dir, 'tts', webgpu)]);
  let greeting;
  const server = createServer({ requestTimeout: 30000 }, async (req, res) => {
    // The asker went away: what it still waits for is not made.
    const gone = new AbortController();
    res.once('close', () => gone.abort());
    function json(value, status = 200) {
      res.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
      res.end(JSON.stringify(value));
    }
    try {
      if (req.headers.origin !== undefined || req.headers['sec-fetch-site'] === 'cross-site'
          || req.headers.host !== '127.0.0.1:' + req.socket.localPort) {
        throw failure(403, 'Local desktop only');
      }
      switch (req.method + ' ' + req.url) {
        case 'GET /v1/models':
          // Older peers use "cpu" to suppress uploads of reference clips.
          // Both lightweight modes have voices of their own and must send it.
          res.setHeader('x-oaiy-voice-backend', 'cpu');
          res.setHeader('x-oaiy-voice-stt', stt.device);
          res.setHeader('x-oaiy-voice-tts', tts.device);
          return json({ object: 'list', data: [sttModel, ttsModel].map(id => ({ id, object: 'model', owned_by: 'f2i-com' })) });
        case 'GET /health':
          return json({
            status: 'ok', device: stt.device === tts.device ? stt.device : 'mixed',
            devices: { stt: stt.device, tts: tts.device }, mode: 'both',
            stt: true, tts: true, model: sttModel, voice: ttsModel,
          });
        case 'GET /v1/audio/voices':
          return json({ voices: voices.map(voice => voice.name), default: voices[0].name });
        case 'POST /v1/audio/transcriptions': {
          const { audio, file, response_format: format = 'json' } = await body(req, 12 << 20);
          if (typeof (audio ?? file) !== 'string') throw failure(400, 'Supply a base64 WAV');
          const wav = Buffer.from(audio ?? file, 'base64');
          if (!isRecording(wav)) {
            throw failure(400, 'Send a 16 kHz mono 16-bit WAV');
          }
          const text = spelled(await stt.run(wav, gone.signal));
          if (format === 'text') return res.end(text);
          return json({ text });
        }
        case 'POST /v1/audio/speech': {
          const { input, voice, voice_settings: changes, response_format: format = 'wav', prepare } = await body(req, 64 << 10);
          if (typeof input !== 'string' || !input.trim() || input.length > 4096 || !['pcm', 'wav'].includes(format)) {
            throw failure(400, 'Supply up to 4096 characters and choose pcm or wav');
          }
          const { name, settings } = spokenIn(voice, changes);
          const stream = !prepare && format === 'pcm';
          const chunks = [];
          const cached = greeting?.input === input && greeting.settings === settings;
          for (const part of cached ? [input] : phrases(input)) {
            if (res.destroyed) return;
            const pcm = cached ? greeting.pcm : await tts.run({ text: part, settings }, gone.signal);
            if (res.destroyed) return;
            if (stream) {
              if (!res.headersSent) res.writeHead(200, { 'content-type': 'audio/pcm', 'x-sample-rate': rate });
              if (!res.write(pcm)) {
                const cancel = new AbortController();
                try {
                  await Promise.race(['drain', 'close'].map(event => once(res, event, { signal: cancel.signal })));
                } finally { cancel.abort(); }
              }
            } else chunks.push(pcm);
          }
          if (stream) return res.end();
          const pcm = Buffer.concat(chunks);
          if (prepare) {
            greeting = { input, settings, pcm };
            return json({ prepared: true, voice: name });
          }
          res.writeHead(200, { 'content-type': 'audio/wav', 'x-sample-rate': rate });
          return res.end(Buffer.concat([wavHeader(pcm.length), pcm]));
        }
        default: throw failure(404, 'Unknown route');
      }
    } catch (err) {
      if (res.headersSent || res.destroyed) return res.destroy();
      json({ error: { message: err.status ? err.message : 'Could not process this speech request' } }, err.status ?? 400);
    }
  });
  server.maxConnections = 16;
  server.listen(port, '127.0.0.1');
  await once(server, 'listening');
  const label = webgpu ? 'Lightweight voice (STT ' + stt.device + ', TTS ' + tts.device + ')' : 'Lightweight CPU voice';
  console.log(label + ' ready on 127.0.0.1:' + server.address().port);
}

async function main() {
  if (Number(process.versions.node.split('.')[0]) < 22) {
    throw new Error('Lightweight voice needs Node 22 or newer. Update Node and restart OAIY, then try again.');
  }
  const { values: args } = util.parseArgs({ options: {
    install: { type: 'boolean' }, port: { type: 'string' }, models: { type: 'string' }, 'watch-stdin': { type: 'boolean' },
    webgpu: { type: 'boolean', default: false },
  } });
  const dir = args.models ?? join(process.env.OAIY_MODELS_DIR, 'oaiy-voice-cpu');
  if (args.install) {
    await mkdir(dir, { recursive: true });
    for (const spec of assets) await asset(dir, spec, true);
    await Promise.all([engine(dir, 'stt'), engine(dir, 'tts')]);
    console.log('STT and TTS verified and loaded on CPU.');
    if (args.webgpu && !globalThis.navigator?.gpu) {
      try {
        await runtime(dir, true);
        console.log('WebGPU runtime verified. The service will check each engine at startup.');
      } catch (error) {
        console.warn('WebGPU runtime unavailable. Voice will use CPU. Reinstall to retry.', error.message);
      }
    }
    return;
  }
  if (args['watch-stdin']) process.stdin.resume().on('end', () => process.exit(0));
  await serve(dir, Number(args.port ?? 8783), args.webgpu);
}

if (isMainThread) {
  main().catch(err => { console.error(err.message); process.exit(1); });
} else {
  const run = await engine(workerData.dir, workerData.kind);
  parentPort.on('message', input => {
    try { parentPort.postMessage(run(input)); }
    catch (err) {
      if (err instanceof WebAssembly.RuntimeError) throw err;
      parentPort.postMessage(null);
    }
  });
  parentPort.postMessage('ready');
}
