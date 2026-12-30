import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { copyFile, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../src-tauri/resources/scripts/voice-cpu.mjs', import.meta.url));
const presets = JSON.parse(readFileSync(join(dirname(script), 'voice-presets.json'), 'utf8'));
const models = process.env.OAIY_CPU_TEST_MODELS;
const gpuModels = process.env.OAIY_WEBGPU_TEST_MODELS;

function run(dir, ...args) {
  return launch(script, dir, ...args);
}

function launch(entry, dir, ...args) {
  const child = spawn(process.execPath, [entry, '--models', dir, ...args], { windowsHide: true });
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

for (const [device, dir, flags, hears = 'stt'] of [['cpu', models, [], 'tinyasr'], ['cpu', models, ['--hears', 'stt']], ['webgpu', gpuModels, ['--webgpu', '--hears', 'stt']]]) {
  test(device + ' voice runs the desktop endpoints with the real STT and neural TTS releases, ' + hears + ' hearing', {
    skip: !dir && 'Set OAIY_' + device.toUpperCase() + '_TEST_MODELS to a directory for the verified release files',
    timeout: 180000,
  }, async t => {
    const install = await run(dir, '--install', ...flags.filter(flag => flag === '--webgpu')).done;
    assert.equal(install.code, 0, install.log);
    const { child, done } = run(dir, '--port', '0', '--watch-stdin', ...flags);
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
    assert.equal(discovery.headers.get('x-oaiy-voice-stt'), device, line);
    assert.equal(discovery.headers.get('x-oaiy-voice-tts'), device, line);
    assert.equal(discovery.headers.get('x-oaiy-voice-hears'), hears);
    assert.equal((await discovery.json()).data.length, 2);
    const health = await fetch(base + '/health').then(r => r.json());
    assert.deepEqual([health.status, health.device, health.stt, health.tts], ['ok', device, true, true]);
    assert.deepEqual(health.devices, { stt: device, tts: device });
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
    const heardAs = (pcm) => {
      const audio = Buffer.alloc(44 + Math.floor(pcm.length / 6) * 4);
      wav.copy(audio, 0, 0, 44);
      audio.writeUInt32LE(audio.length - 8, 4);
      audio.writeUInt32LE(16000, 24);
      audio.writeUInt32LE(32000, 28);
      audio.writeUInt32LE(audio.length - 44, 40);
      // (three samples in, two out: the middle one of the pair is between its neighbours, not one of them)
      for (let i = 0; i < audio.length - 44; i += 2) {
        const at = i * 0.75;
        const [a, b] = [Math.floor(at), Math.min(Math.ceil(at), pcm.length / 2 - 1)].map(n => pcm.readInt16LE(2 * n));
        audio.writeInt16LE(Math.round(a + (b - a) * (at % 1)), 44 + i);
      }
      return audio;
    };
    const audio = heardAs(pcm);
    const padded = Buffer.concat([audio.subarray(0, 12), Buffer.from('JUNK\x01\x00\x00\x00x\x00'), audio.subarray(12)]);
    padded.writeUInt32LE(padded.length - 8, 4);
    for (const clip of [audio, padded, ...(process.env.OAIY_CPU_TEST_HENRY ? [await readFile(process.env.OAIY_CPU_TEST_HENRY)] : [])]) {
      const result = await post('transcriptions', { audio: clip.toString('base64'), response_format: 'json' }).then(r => r.json());
      t.diagnostic('STT heard “' + result.text + '”');
      assert.match(result.text, /return to england/i);
    }
    // The words a call goes on over, in the spelling OAIY and the phone plugin know (the recogniser's own: "o okay great").
    for (const [said, words] of [['Okay, great.', /^okay great$/], ['Yeah, sure.', /^(yeah|yes|yup) sure$/]]) {
      const spoken = Buffer.from(await (await post('speech', { input: said, response_format: 'pcm' })).arrayBuffer());
      const { text } = await post('transcriptions', { audio: heardAs(spoken).toString('base64') }).then(r => r.json());
      t.diagnostic('“' + said + '” heard as “' + text + '”');
      if (device === 'cpu') assert.match(text.toLowerCase().replace(/[,.!]/g, ''), words);
    }
    assert.equal((await fetch(base + '/health').then(r => r.json())).device, device);

    // A caller who speaks on, or cuts a reply off, leaves requests nobody waits for. They are let go: more of them than
    // the service queues do not make it refuse, or keep waiting, what is asked for next.
    const waste = Buffer.concat([audio, ...Array(4).fill(audio.subarray(44))]);
    waste.writeUInt32LE(waste.length - 8, 4);
    waste.writeUInt32LE(waste.length - 44, 40);
    for (let round = 0; round < 4; round++) {
      const gone = new AbortController();
      const given = Array.from({ length: 5 }, () => fetch(base + '/v1/audio/transcriptions', {
        method: 'POST', signal: gone.signal, headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ audio: waste.toString('base64') }),
      }).then(r => r.status, () => 'let go'));
      await new Promise(resolve => setTimeout(resolve, 60));
      gone.abort();
      assert.ok((await Promise.all(given)).every(answer => answer === 'let go' || answer === 200));
    }
    const wanted = await post('transcriptions', { audio: audio.toString('base64') });
    assert.equal(wanted.status, 200);
    assert.match((await wanted.json()).text, /return to england/i);
    child.stdin.end();
    assert.equal((await done).code, 0);
  });
}

for (const [device, dir, flags] of [['cpu', models, []], ['webgpu', gpuModels, ['--webgpu']]]) {
  test(device + ' voice speaks in each of its voices, changed as asked and none left in the next', {
    skip: !dir && 'Set OAIY_' + device.toUpperCase() + '_TEST_MODELS to a directory for the verified release files',
    timeout: 180000,
  }, async t => {
    const base = await listen(t, dir, script, ...flags);
    const input = 'Hi, thanks for calling.';
    const speak = async (more = {}) => {
      const response = await fetch(base + '/v1/audio/speech', {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ input, response_format: 'pcm', ...more }),
      });
      assert.equal(response.status, 200);
      return Buffer.from(await response.arrayBuffer());
    };
    const listed = await fetch(base + '/v1/audio/voices').then(r => r.json());
    assert.deepEqual(listed.voices, presets.map(voice => voice.name));
    assert.equal(listed.default, 'Serena');

    const serena = await speak();
    const spoken = new Map([['Serena', serena]]);
    for (const voice of listed.voices.slice(1)) spoken.set(voice, await speak({ voice }));
    assert.equal(new Set([...spoken.values()].map(pcm => pcm.toString('base64'))).size, presets.length);
    // After every other voice, she is as she was. A clip's name, from Standard, is no voice here.
    for (const voice of ['Serena', ' serena ', 'receptionist', '../voices/receptionist', 7, null]) {
      assert.deepEqual(await speak({ voice }), serena, String(voice));
    }

    const seconds = pcm => pcm.length / 48000;
    const quick = await speak({ voice: 'Basil', voice_settings: { speed: 1.35 } });
    assert.ok(seconds(quick) < 0.8 * seconds(spoken.get('Basil')));
    // (a pause is between phrases: two of them)
    const two = { input: 'Hi there, thanks for calling.' };
    const plain = await speak(two);
    for (const [key, value] of Object.entries({ pitchHz: 220, tractLengthCm: 13, expressiveness: 0.3, pauses: 2.5, brightness: 6, neuralWeight: 0.8 })) {
      assert.notDeepEqual(await speak({ ...two, voice_settings: { [key]: value } }), plain, key);
    }
    // What is not a number, or not one of these settings, changes nothing.
    assert.deepEqual(await speak({ voice_settings: { pitchHz: 'high', speed: null, volume: 4, whisper: true, preset: 'male', seed: 9 } }), serena);
    assert.deepEqual(await speak({ voice_settings: 'loud' }), serena);

    // A greeting made ahead is said in the voice it was made in, not to a caller who is to hear another.
    const prepared = await fetch(base + '/v1/audio/speech', {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ input, voice: 'Cedar', prepare: true }),
    }).then(r => r.json());
    assert.deepEqual(prepared, { prepared: true, voice: 'Cedar' });
    assert.deepEqual(await speak(), serena);
    assert.deepEqual(await speak({ voice: 'Cedar' }), spoken.get('Cedar'));
    const { devices } = await fetch(base + '/health').then(r => r.json());
    assert.equal(devices.tts, device);
  });
}

async function temporaryModels(t) {
  const dir = await mkdtemp(join(tmpdir(), 'voice-fallback-'));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 3 }));
  // (not TinyASR's: stt.computer hears, as for an OAIY that was installed before it)
  for (const name of ['stt-small.wasm', 'tts.wasm', 'neural-speech.ttsn']) {
    await copyFile(join(models, name), join(dir, name));
  }
  return dir;
}

const fallback = { skip: !models && 'Set OAIY_CPU_TEST_MODELS to test fallback', timeout: 30000 };

async function listen(t, dir, entry = script, ...flags) {
  const { child, done } = launch(entry, dir, '--port', '0', '--watch-stdin', ...flags);
  t.after(async () => { child.stdin.end(); await done; });
  const ready = await Promise.race([
    once(child.stdout, 'data').then(([b]) => b.toString()),
    done.then(({ log }) => log),
  ]);
  assert.match(ready, /ready on 127\.0\.0\.1:\d+/);
  return 'http://' + ready.trim().split(' ').at(-1);
}

test('WebGPU mode starts offline on CPU without the optional runtime', fallback, async t => {
  const base = await listen(t, await temporaryModels(t), script, '--webgpu');
  const health = await fetch(base + '/health').then(r => r.json());
  assert.deepEqual(health.devices, { stt: 'cpu', tts: 'cpu' });
  const speech = await fetch(base + '/v1/audio/speech', {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ input: 'No GPU required.' }),
  });
  assert.equal(speech.status, 200);
  assert.ok((await speech.arrayBuffer()).byteLength > 10000);
});

test('a lost GPU worker replays pending requests on CPU without restarting the other engine', fallback, async t => {
  const dir = await temporaryModels(t);
  for (const name of ['voice-cpu.mjs', 'voice-assets.mjs', 'voice-engines.mjs', 'voice-presets.json', 'voice-effects.mjs', 'voice-effects.json']) {
    await copyFile(join(dirname(script), name), join(dir, name));
  }
  // Simulate a native crash on the first synthesis, leaving STT healthy.
  await writeFile(join(dir, 'voice-webgpu.mjs'), `
    process.on('disconnect', () => process.exit(0));
    process.on('message', () => setTimeout(() => process.exit(1), 100));
    process.send('ready');
  `);
  const base = await listen(t, dir, join(dir, 'voice-cpu.mjs'), '--webgpu');
  const health = () => fetch(base + '/health').then(r => r.json());
  assert.equal((await health()).device, 'webgpu');
  const [short, long] = await Promise.all(['Hello.', 'Your booking has been confirmed for Friday morning.'].map(async input => {
    const response = await fetch(base + '/v1/audio/speech', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ input }),
    });
    assert.equal(response.status, 200);
    return (await response.arrayBuffer()).byteLength;
  }));
  assert.ok(short > 10000 && long > 2 * short);
  assert.equal((await health()).device, 'mixed');
  const headers = (await fetch(base + '/v1/models')).headers;
  assert.equal(headers.get('x-oaiy-voice-stt'), 'webgpu');
  assert.equal(headers.get('x-oaiy-voice-tts'), 'cpu');
  assert.equal(headers.get('x-oaiy-voice-backend'), 'cpu');
});
