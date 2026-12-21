// Lightweight OAIY Voice. The installer alone needs a network connection.
// These are the projects' release builds, not the mutable contents of a checkout.
// Use their zero-import WASM interfaces directly. No downloaded JS runs in Node.
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { isMainThread, parentPort, workerData, Worker } from 'node:worker_threads';
import util from 'node:util';

const assets = [
  ['stt/v1.1.0', 'stt-small.wasm', 10481345, 'f8d037eb73a96d553529e965287f4c95eb11f83139012bf1ca23a4b06281707f'],
  ['tts/v1.7.0', 'tts.wasm', 2341838, 'affb01cc88c5138fc75e63a95610b2a2b2f94ab9e4c39730ed77d3b2b8fa579e'],
  ['tts/v1.7.0', 'neural-speech.ttsn', 4506483, '07c23404e72f83e9e80b2688d8ca1193081857bc75349d56e2723b27c5811710'],
];
const voice = 'Serena';
const sttModel = 'conformer-small-en';
const ttsModel = 'tts.computer-neural';
const rate = 24000;

async function asset(dir, spec, install = false) {
  const [release, file, size, digest] = spec;
  const path = join(dir, file);
  const verified = bytes => bytes.length === size && createHash('sha256').update(bytes).digest('hex') === digest;
  if ((await stat(path).catch(() => null))?.size === size) {
    const bytes = await readFile(path);
    if (verified(bytes)) return bytes;
  }
  if (!install) throw new Error(file + ' is missing or damaged. Reinstall Lightweight CPU in Services.');
  console.log('Downloading ' + file + ' (' + size + ' bytes)…');
  const [project, tag] = release.split('/');
  const url = 'https://github.com/f2i-com/' + project + '/releases/download/' + tag + '/' + file;
  const response = await fetch(url, { signal: AbortSignal.timeout(120000) });
  if (!response.ok) throw new Error(file + ' download failed (HTTP ' + response.status + ')');
  const bytes = Buffer.alloc(size);
  let offset = 0;
  for await (const chunk of response.body) {
    if (offset + chunk.length > size) throw new Error(file + ' exceeds its expected size');
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  if (offset !== size || !verified(bytes)) throw new Error(file + ' failed verification. Try installing again.');
  const temp = path + '.' + process.pid + '.part';
  await writeFile(temp, bytes, { flag: 'wx' });
  try { await rename(temp, path); } finally { await rm(temp, { force: true }); }
  return bytes;
}

async function engine(dir, kind) {
  const stt = kind === 'stt';
  const bytes = await asset(dir, assets[stt ? 0 : 1]);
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
    const handle = check(w.stt_new(0, 0, 0, 0));
    return wav => {
      check(w.stt_transcribe_wav(handle, ...put(wav)));
      const { text } = JSON.parse(take('stt_json').toString('utf8'));
      if (typeof text !== 'string') throw new Error('Invalid transcript');
      return text;
    };
  }
  const handle = check(w.tts_new(...put(Buffer.from(JSON.stringify('female')))));
  check(w.tts_load_overlay(handle, ...put(await asset(dir, assets[2]))));
  return text => {
    check(w.tts_speak_wav(handle, ...put(Buffer.from(text))));
    const wav = take('tts_bytes');
    if (wav.length <= 44 || wav.readUInt32LE(24) !== rate || wav.toString('ascii', 36, 40) !== 'data') {
      throw new Error('Invalid speech audio');
    }
    return wav.subarray(44);
  };
}

// Long recordings must not block health probes, the stdin watchdog or speech.
// One model instance per lane, reused across calls with a bounded backlog.
async function lane(dir, kind) {
  const worker = new Worker(new URL(import.meta.url), { workerData: { dir, kind } });
  worker.on('error', err => { console.error(err.message); process.exit(1); });
  worker.on('exit', () => process.exit(1));
  await once(worker, 'message');
  const pending = [];
  worker.on('message', result => {
    const job = pending.shift();
    if (result === null) job.reject(new Error('Inference failed'));
    else job.resolve(result);
  });
  return input => new Promise((resolve, reject) => {
    if (pending.length >= 4) return reject(failure(503, 'Speech engine busy'));
    pending.push({ resolve, reject });
    worker.postMessage(input);
  });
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
  while (at + 8 <= wav.length) {
    const size = wav.readUInt32LE(at + 4);
    const start = at + 8;
    if (start + size > wav.length) return false;
    if (wav.toString('ascii', at, at + 4) === 'fmt ') {
      return size >= 16 && [1, 65534].includes(wav.readUInt16LE(start))
        && wav.readUInt16LE(start + 2) === 1 && wav.readUInt32LE(start + 4) === 16000
        && wav.readUInt16LE(start + 14) === 16;
    }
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
function* phrases(text) {
  let line = text.replace(/\[[^\]]*\]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!line) throw failure(400, 'Supply words to speak');
  while (line.length > 240) {
    const first = line.slice(0, 240);
    const end = Math.max(first.lastIndexOf('. '), first.lastIndexOf('? '), first.lastIndexOf('! '));
    const cut = end >= 40 ? end + 1 : first.lastIndexOf(' ') > 0 ? first.lastIndexOf(' ') : 240;
    yield line.slice(0, cut);
    line = line.slice(cut).trimStart();
  }
  if (line) yield line;
}

async function serve(dir, port) {
  const [transcribe, speak] = await Promise.all([lane(dir, 'stt'), lane(dir, 'tts')]);
  let greeting;
  const server = createServer({ requestTimeout: 30000 }, async (req, res) => {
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
          res.setHeader('x-oaiy-voice-backend', 'cpu');
          return json({ object: 'list', data: [sttModel, ttsModel].map(id => ({ id, object: 'model', owned_by: 'f2i-com' })) });
        case 'GET /health':
          return json({ status: 'ok', device: 'cpu', mode: 'both', stt: true, tts: true, model: sttModel, voice: ttsModel });
        case 'GET /v1/audio/voices':
          return json({ voices: [voice], default: voice });
        case 'POST /v1/audio/transcriptions': {
          const { audio, file, response_format: format = 'json' } = await body(req, 12 << 20);
          if (typeof (audio ?? file) !== 'string') throw failure(400, 'Supply a base64 WAV');
          const wav = Buffer.from(audio ?? file, 'base64');
          if (!isRecording(wav)) {
            throw failure(400, 'Send a 16 kHz mono 16-bit WAV');
          }
          const text = await transcribe(wav);
          if (format === 'text') return res.end(text);
          return json({ text });
        }
        case 'POST /v1/audio/speech': {
          const { input, response_format: format = 'wav', prepare } = await body(req, 64 << 10);
          if (typeof input !== 'string' || !input.trim() || input.length > 4096 || !['pcm', 'wav'].includes(format)) {
            throw failure(400, 'Supply up to 4096 characters and choose pcm or wav');
          }
          // A clip name from Standard is never used to read a file.
          const stream = !prepare && format === 'pcm';
          const chunks = [];
          const cached = greeting?.input === input;
          for (const part of cached ? [input] : phrases(input)) {
            if (res.destroyed) return;
            const pcm = cached ? greeting.pcm : await speak(part);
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
            greeting = { input, pcm };
            return json({ prepared: true, voice });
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
  console.log('Lightweight CPU voice ready on 127.0.0.1:' + server.address().port);
}

async function main() {
  if (Number(process.versions.node.split('.')[0]) < 22) {
    throw new Error('Lightweight CPU needs Node 22 or newer. Update Node and restart OAIY, then try again.');
  }
  const { values: args } = util.parseArgs({ options: {
    install: { type: 'boolean' }, port: { type: 'string' }, models: { type: 'string' }, 'watch-stdin': { type: 'boolean' },
  } });
  const dir = args.models ?? join(process.env.OAIY_MODELS_DIR, 'oaiy-voice-cpu');
  if (args.install) {
    await mkdir(dir, { recursive: true });
    for (const spec of assets) await asset(dir, spec, true);
    await Promise.all([engine(dir, 'stt'), engine(dir, 'tts')]);
    console.log('STT and TTS verified and loaded on CPU.');
    return;
  }
  if (args['watch-stdin']) process.stdin.resume().on('end', () => process.exit(0));
  await serve(dir, Number(args.port ?? 8783));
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
