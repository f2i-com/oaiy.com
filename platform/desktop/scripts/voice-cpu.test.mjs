import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../src-tauri/resources/scripts/voice-cpu.mjs', import.meta.url));
const models = process.env.OAIY_CPU_TEST_MODELS;

function run(dir, ...args) {
  const child = spawn(process.execPath, [script, '--models', dir, ...args], { windowsHide: true });
  let log = '';
  for (const stream of [child.stdout, child.stderr]) stream.on('data', chunk => { log += chunk; });
  const done = once(child, 'close').then(([code]) => ({ code, log }));
  return { child, done };
}

test('CPU service refuses missing or damaged models without making a network request', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'voice-cpu-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await writeFile(join(dir, 'stt-small.wasm'), Buffer.alloc(10481345));
  const { code, log } = await run(dir, '--port', '0').done;
  assert.equal(code, 1);
  assert.match(log, /missing or damaged/);
  assert.doesNotMatch(log, /Downloading|ready/);
});

test('CPU voice runs the desktop endpoints with the real STT and neural TTS releases', {
  skip: !models && 'Set OAIY_CPU_TEST_MODELS to a directory for the verified release files',
  timeout: 180000,
}, async t => {
  const install = await run(models, '--install').done;
  assert.equal(install.code, 0, install.log);
  const { child, done } = run(models, '--port', '0', '--watch-stdin');
  t.after(() => child.kill());
  const line = await Promise.race([
    once(child.stdout, 'data').then(([data]) => data.toString()),
    done.then(({ log }) => log),
  ]);
  assert.match(line, /ready on 127\.0\.0\.1:\d+/);
  const base = 'http://' + line.trim().split(' ').at(-1);
  const post = (path, data, headers) => fetch(base + '/v1/audio/' + path, {
    method: 'POST', body: JSON.stringify(data), headers: { 'content-type': 'application/json', ...headers },
  });
  const speech = { input: 'And Henry might return to England at any moment.', voice: 'receptionist', response_format: 'pcm' };

  const discovery = await fetch(base + '/v1/models');
  assert.equal(discovery.headers.get('x-oaiy-voice-backend'), 'cpu');
  assert.equal((await discovery.json()).data.length, 2);
  const health = await fetch(base + '/health').then(r => r.json());
  assert.deepEqual([health.status, health.device, health.stt, health.tts], ['ok', 'cpu', true, true]);
  const voices = await fetch(base + '/v1/audio/voices').then(r => r.json());
  assert.ok(voices.voices.includes(voices.default));
  assert.equal((await post('speech', speech, { origin: 'https://other.example' })).status, 403);
  assert.equal((await post('speech', speech, { 'sec-fetch-site': 'cross-site' })).status, 403);
  assert.equal((await post('speech', { ...speech, input: '' })).status, 400);
  assert.equal((await post('transcriptions', { audio: 'bad' })).status, 400);
  assert.equal((await post('speech', { ...speech, prepare: true }).then(r => r.json())).prepared, true);
  const response = await post('speech', speech);
  assert.equal(response.headers.get('x-sample-rate'), '24000');
  assert.equal(response.headers.get('content-type'), 'audio/pcm');
  const pcm = Buffer.from(await response.arrayBuffer());
  assert.ok(pcm.length > 48000 && pcm.length % 2 === 0 && pcm.some(Boolean));
  const wav = Buffer.from(await (await post('speech', { ...speech, response_format: 'wav' })).arrayBuffer());
  assert.equal(wav.readUInt32LE(24), 24000);
  assert.deepEqual(wav.subarray(44), pcm);
  const long = await post('speech', { ...speech, input: speech.input.repeat(6) });
  assert.ok((await long.arrayBuffer()).byteLength > pcm.length * 3);

  // Use a human recording when supplied. The fallback exercises both engines
  // together by converting the speech to the 16 kHz WAV used by OAIY.
  const audio = Buffer.alloc(44 + Math.floor(pcm.length / 6) * 4);
  wav.copy(audio, 0, 0, 44);
  audio.writeUInt32LE(audio.length - 8, 4);
  audio.writeUInt32LE(16000, 24);
  audio.writeUInt32LE(32000, 28);
  audio.writeUInt32LE(audio.length - 44, 40);
  for (let i = 0; i < audio.length - 44; i += 2) audio.writeInt16LE(pcm.readInt16LE(2 * Math.floor(i * 0.75)), 44 + i);
  const padded = Buffer.concat([audio.subarray(0, 12), Buffer.from('JUNK\x01\x00\x00\x00x\x00'), audio.subarray(12)]);
  padded.writeUInt32LE(padded.length - 8, 4);
  for (const clip of [audio, padded, ...(process.env.OAIY_CPU_TEST_HENRY ? [await readFile(process.env.OAIY_CPU_TEST_HENRY)] : [])]) {
    const result = await post('transcriptions', { audio: clip.toString('base64'), response_format: 'json' }).then(r => r.json());
    t.diagnostic('STT heard “' + result.text + '”');
    assert.match(result.text, /return to england/i);
  }
  child.stdin.end();
  assert.equal((await done).code, 0);
});
