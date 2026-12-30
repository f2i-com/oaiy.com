import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { phrases } from '../src-tauri/resources/scripts/voice-effects.mjs';

const script = fileURLToPath(new URL('../src-tauri/resources/scripts/voice-cpu.mjs', import.meta.url));
const effects = JSON.parse(readFileSync(join(dirname(script), 'voice-effects.json'), 'utf8'));
const said = text => phrases(text).map(({ text: line, script: tagged }) => (tagged ? '~' : '') + line);

test('what is said is cut into short phrases, performed only where it has tags', () => {
  assert.deepEqual(said('We are open until half past five. Come by any time.'), ['We are open until half past five.', 'Come by any time.']);
  assert.deepEqual(said('That is the best one I have heard! [laugh] Okay, what day suits you?'), ['That is the best one I have heard!', '~[laugh] Okay, what day suits you?']);
  assert.ok(said('word [hum] '.repeat(300)).every(line => line.length < 300));
});

test('a tag reaches the engine in its own words and within limits, and any other is not read out', () => {
  assert.deepEqual(said('[Laughs softly]'), ['~[laugh,intensity=soft]']);
  assert.deepEqual(said('[giggle intensity=0.9 length=2] [uh huh] [snore=600s] [sigh 1.5s]'),
    ['~[giggle,intensity=0.9,length=2] [uh-huh] [snore,duration=6000ms] [sigh,duration=1500ms]']);
  assert.deepEqual(said('Hold on [pause=10m] there [pause=9999s] now [pause 250ms] go'), ['~Hold on there [pause=2000ms] now [pause=250ms] go']);
  // Nothing changes who is speaking, or how loud the call is.
  assert.deepEqual(said('[they laugh at this] Hello [deep] there [voice=man_a] you [volume=4]'), ['Hello there you']);
  for (const nothing of ['', '  ', '[nonsense]', '[whisper]', '[reset]', '...']) assert.deepEqual(said(nothing), [], nothing);
  // Together they last no longer than half a minute, in however many tags they are.
  assert.equal(said('[scream]'.repeat(500)).join('').match(/scream/g).length, 20);
  assert.deepEqual(said('[snore=6s] '.repeat(9) + 'Morning.'), ['~' + '[snore,duration=6000ms] '.repeat(5) + 'Morning.']);
  assert.deepEqual(said('Oh [' + 'laugh '.repeat(100) + '] dear. [' + 'laugh '.repeat(15) + 'sigh sigh sigh] [gasp=long] Hm.'), ['~Oh dear. [' + 'laugh,'.repeat(15) + 'sigh,sigh,sigh] [gasp,length=long] Hm.']);
  for (const { name, also } of effects.sounds) {
    for (const other of also) assert.deepEqual(said('[' + other + ']'), ['~[' + name + ']'], other);
  }
});

test('a delivery lasts until it is ended, over every phrase it covers', () => {
  const long = 'This is a sentence of some length that goes on for a while, and then a little more. ';
  const whispered = said('[whispering] ' + long.repeat(4) + '[/whisper] And back to normal.');
  assert.ok(whispered.length > 2 && whispered.every(line => line.startsWith('~[whisper]')), whispered.join('\n'));
  assert.match(whispered.at(-1), /\[reset\] And back to normal\.$/);
  assert.deepEqual(said('[excited, speed=1.1] Hello! [laughing] Oh dear. [/laughing] Right.'),
    ['~[excited,speed=1.1] Hello!', '~[excited,speed=1.1] [laughing] Oh dear. [reset,excited,speed=1.1] Right.']);
});

test('a song is sung whole or not at all, and is no longer than a verse', () => {
  assert.deepEqual(said('Here goes. [sing bpm=9999] C#4:1=Hap- C4:1000000=py [/sing] Ta da.'),
    ['Here goes.', '~[sing,bpm=240] C#4:1=Hap- C4:8=py [/sing]', 'Ta da.']);
  assert.equal(said('[sing] ' + 'A4:8=la '.repeat(50))[0].split('A4').length - 1, 6);
  assert.deepEqual(said('[sing] A4:8=la A4:8=la A4:8=la A4:8=la A4:8=la A4:8=la A4:8=la A4:1=la [/sing] Phew.'), ['~[sing,bpm=100] ' + 'A4:8=la '.repeat(6) + '[/sing]', 'Phew.']);
});

test('words around, in and after a song are said, and its notes are never read out', () => {
  const notes = '[sing,bpm=100] C4:1=Hap- C4:1=py [/sing]';
  // A tag among the notes, or after them.
  assert.deepEqual(said('[sing] C4:1=Hap- [laugh] C4:1=py [/sing] What day suits you?'), ['~' + notes, 'What day suits you?']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py [laugh] [/sing] There.'), ['~' + notes, '~[laugh] There.']);
  // Never ended: it ends where the notes do.
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py A happy birthday to you! What day?'), ['~' + notes, 'A happy birthday to you! What day?']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py [chuckle] That was fun.'), ['~' + notes, '~[chuckle] That was fun.']);
  // No notes at all, some that are not, or a second song begun inside the first.
  assert.deepEqual(said('Well. [sing] la la la [/sing] Sorry.'), ['Well. ', 'la la la Sorry.'].map(line => line.trim()));
  assert.deepEqual(said('[sing] We are open until nine tonight.'), ['We are open until nine tonight.']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py oh dear D4:2=birth- [/sing] I take B12.'), ['~' + notes, 'oh dear I take B12.']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py [sing] C4:1=Hap- C4:1=py [/sing] Done [/sing].'), ['~' + notes, '~' + notes, 'Done .']);
  assert.deepEqual(said('[sing] C4:1=la R C4:1=la [/sing]'), ['~[sing,bpm=100] C4:1=la R:1 C4:1=la [/sing]']);
  // What stands between notes does not end them, and a syllable is its letters.
  assert.deepEqual(said('[sing] C4:1=Hap- | "C4:1=py;" - 🎵 [/sing] There.'), ['~' + notes, 'There.']);
  assert.deepEqual(said('[sing] C4:1=2 C4:1=la.la! [/sing]'), ['~[sing,bpm=100] C4:1 C4:1=lala! [/sing]']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py[/sing] That was plan A: mowing, or plan B: trimming.'), ['~' + notes, 'That was plan A: mowing, or plan B: trimming.']);
  assert.deepEqual(said('[sing] C4:1=Hap- C4:1=py That was plan A: mowing.'), ['~' + notes, 'That was plan A: mowing.']);
});

async function listen(t, dir, ...flags) {
  const child = spawn(process.execPath, [script, '--models', dir, '--port', '0', '--watch-stdin', ...flags], { windowsHide: true });
  let log = '';
  for (const stream of [child.stdout, child.stderr]) stream.on('data', chunk => { log += chunk; });
  const done = once(child, 'close');
  t.after(async () => { child.stdin.end(); await done; });
  await Promise.race([once(child.stdout, 'data'), done]);
  assert.match(log, /ready on 127\.0\.0\.1:\d+/);
  return 'http://' + /127\.0\.0\.1:\d+/.exec(log)[0];
}

// Speech at 24 kHz as the recogniser takes it: a WAV at 16 kHz.
function wav(pcm) {
  const count = Math.floor(pcm.length / 3);
  const out = Buffer.alloc(44 + count * 2);
  out.write('RIFF'); out.writeUInt32LE(36 + count * 2, 4); out.write('WAVEfmt ', 8); out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(16000, 24); out.writeUInt32LE(32000, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write('data', 36); out.writeUInt32LE(count * 2, 40);
  const sample = at => pcm.readInt16LE(Math.min(pcm.length - 2, at * 2));
  for (let i = 0; i < count; i++) {
    const at = Math.floor(i * 1.5);
    out.writeInt16LE(i % 2 ? Math.round((sample(at) + sample(at + 1)) / 2) : sample(at), 44 + i * 2);
  }
  return out;
}

for (const [device, dir, flags] of [['cpu', process.env.OAIY_CPU_TEST_MODELS, []], ['webgpu', process.env.OAIY_WEBGPU_TEST_MODELS, ['--webgpu']]]) {
  test(device + ' voice laughs, sighs, whispers and sings as itself, as loud as it speaks', {
    skip: !dir && 'Set OAIY_' + device.toUpperCase() + '_TEST_MODELS to a directory for the verified release files',
    timeout: 180000,
  }, async t => {
    const base = await listen(t, dir, ...flags);
    const post = (path, body) => fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const say = async (input, voice = 'Serena') => {
      const response = await post('/v1/audio/speech', { input, voice, response_format: 'pcm' });
      assert.equal(response.status, 200, input);
      const pcm = Buffer.from(await response.arrayBuffer());
      let power = 0;
      for (let i = 0; i < pcm.length; i += 2) power += (pcm.readInt16LE(i) / 32768) ** 2;
      return { seconds: pcm.length / 48000, loudness: Math.sqrt(power / (pcm.length / 2)), pcm };
    };
    const hear = async pcm => (await (await post('/v1/audio/transcriptions', { audio: wav(pcm).toString('base64') })).json()).text.toLowerCase();
    const line = 'What day would suit you best this week?';
    const plain = await say(line);

    for (const { name } of effects.sounds) {
      const { seconds, loudness } = await say('[' + name + ']');
      assert.ok(seconds > 0.1 && seconds < 4 && loudness > 0.002, name + ': ' + seconds + ' s at ' + loudness);
    }
    const laugh = await say(line + ' [laugh]');
    assert.ok(laugh.seconds > plain.seconds + 0.8, 'the laugh comes after the words');
    assert.match(await hear(laugh.pcm), /^what day would suit you best this week/);
    // Each delivery says the same words, as loud as the voice speaks unless that is what it changes.
    for (const { name } of effects.deliveries) {
      const { pcm, loudness } = await say('[' + name + '] ' + line);
      // (the recogniser makes out a whisper less well than a person does)
      if (name !== 'whisper') assert.match(await hear(pcm), /what day would suit you best this week/, name);
      const by = loudness / plain.loudness;
      if (!['whisper', 'softer', 'louder', 'sad'].includes(name)) assert.ok(by > 0.8 && by < 1.25, name + ' is ' + by + ' as loud');
    }
    const quiet = await say('[whisper] ' + line, 'Ryan');
    assert.ok(quiet.loudness > 0.035 && quiet.loudness < 0.06, 'a whisper is heard on a phone line: ' + quiet.loudness);
    assert.ok((await say('[sing bpm=100] C4:1=Twin- C4:1=kle G4:1=twin- G4:1=kle A4:1=lit- A4:1=tle G4:2=star [/sing]')).seconds > 4);
    // Nothing of it is left in the next line.
    assert.ok((await say(line)).pcm.equals(plain.pcm));
    assert.equal((await say('[whisper]')).pcm.length, 0);
    assert.equal((await post('/v1/audio/speech', { input: ' ' })).status, 400);
  });
}
