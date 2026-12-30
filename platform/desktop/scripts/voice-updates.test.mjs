// Newer speech engines from their repositories: what is found, what is refused, and what is used in the end. The
// repositories are stood in for (`fetch`); the engines are the real ones where OAIY_CPU_TEST_MODELS names their files.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { access, copyFile, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { made, newer, shipped, updates, versions } from '../src-tauri/resources/scripts/voice-assets.mjs';
import { check, restore, update } from '../src-tauri/resources/scripts/voice-updates.mjs';

const models = process.env.OAIY_CPU_TEST_MODELS;
const real = { skip: !models && 'Set OAIY_CPU_TEST_MODELS to a directory for the verified release files', timeout: 120000 };
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const engineFiles = kind => shipped[kind].files.map(([, file]) => file);

// Files of one byte, taken for an engine's own while the test runs.
function stoodIn(t, kind) {
  const { files } = shipped[kind];
  shipped[kind].files = files.map(([base, file, , , remote]) => [base, file, 1, sha256('x'), remote]);
  t.after(() => { shipped[kind].files = files; });
}

async function folder(t, kinds, from) {
  const dir = await mkdtemp(join(tmpdir(), 'voice-updates-'));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 3 }));
  for (const kind of kinds) {
    if (!from) stoodIn(t, kind);
    for (const file of engineFiles(kind)) await (from ? copyFile(join(from, file), join(dir, file)) : writeFile(join(dir, file), 'x'));
  }
  return dir;
}

// The repositories, as `answers` has them: by the end of an address, an object (as JSON), bytes, or a status.
function repositories(t, answers) {
  const asked = [], before = globalThis.fetch;
  t.after(() => { globalThis.fetch = before; });
  globalThis.fetch = async url => {
    asked.push(String(url));
    const [, given] = Object.entries(answers).find(([end]) => String(url).includes(end)) ?? [];
    if (given === undefined) throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ENOTFOUND' } });
    if (typeof given === 'number') return new Response('no', { status: given });
    return new Response(given instanceof Uint8Array ? given : JSON.stringify(given));
  };
  return asked;
}

// A release of tts.computer's, of the files given.
const release = (version, files) => ({
  'tts/releases/latest': { tag_name: 'v' + version, assets: Object.entries(files).map(([name, bytes]) => ({ name, size: bytes.length, digest: 'sha256:' + sha256(bytes) })) },
  ...Object.fromEntries(Object.entries(files).map(([name, bytes]) => ['v' + version + '/' + name, bytes])),
});

test('versions are compared by their numbers', () => {
  for (const [a, b, later] of [['1.10.0', '1.9.1', true], ['1.9.1', '1.9.1', false], ['1.9', '1.9.0', false], ['1.9.0.1', '1.9', true], ['2026.12.29', '2027.01.02', false]]) {
    assert.equal(newer(a, b), later, a + ' after ' + b);
  }
});

test('what there is of each engine is said without asking anyone', async t => {
  const dir = await folder(t, ['stt', 'tts']);
  const asked = repositories(t, {});
  const said = await check(dir, false);
  assert.deepEqual(said.map(({ kind, version, updated, missing }) => [kind, version, updated, !!missing]), [
    ['stt', shipped.stt.version, false, false], ['tts', shipped.tts.version, false, false], ['tinyasr', shipped.tinyasr.version, false, true],
  ]);
  assert.equal(said[2].bytes, 36218997);
  assert.deepEqual(asked, []);
});

test('an installation from an earlier OAIY is offered what this one ships, and one that is damaged is not taken for whole', real, async t => {
  const dir = await folder(t, ['stt', 'tts'], models);
  const say = async () => (await check(dir, false)).map(({ missing, older }) => (missing ? 'missing' : older ? 'older' : 'shipped'));
  assert.deepEqual(await say(), ['shipped', 'shipped', 'missing']);
  // (the module of 1.3.0, where the tests' folder has kept it)
  const before = await readFile(join(models, 'earlier', 'stt-small.wasm')).catch(() => null);
  if (before) {
    await writeFile(join(dir, 'stt-small.wasm'), before);
    assert.deepEqual(await say(), ['older', 'shipped', 'missing']);
    const asked = repositories(t, { 'v1.4.0/stt-small-webgpu.wasm': await readFile(join(models, 'stt-small.wasm')) });
    await update(dir, 'stt');
    assert.equal(asked.length, 1, 'only the file itself');
    assert.deepEqual(await say(), ['shipped', 'shipped', 'missing']);
  } else t.diagnostic('no earlier/stt-small.wasm to try');
  await writeFile(join(dir, 'tts.wasm'), 'broken');
  assert.deepEqual(await say(), ['shipped', 'missing', 'missing']);
});

test('a repository that cannot be asked, or says what cannot be trusted, is said to and changes nothing', async t => {
  const dir = await folder(t, ['stt', 'tts', 'tinyasr']);
  const good = release('9.0.0', { 'tts.wasm': Buffer.from('a'), 'neural-speech.ttsn': Buffer.from('b') });
  const asset = (name, more) => ({ name, size: 1, digest: 'sha256:' + 'a'.repeat(64), ...more });
  const latest = (tag_name, assets) => ({ 'tts/releases/latest': { tag_name, assets } });
  const both = [asset('tts.wasm'), asset('neural-speech.ttsn')];
  const say = async answers => {
    repositories(t, answers);
    const { latest, error } = (await check(dir)).find(({ kind }) => kind === 'tts');
    return latest ?? error;
  };
  assert.equal(await say(good), '9.0.0');
  assert.equal(await say(latest('v' + shipped.tts.version, both)), undefined, 'the version there is');
  assert.equal(await say(latest('v0.9.0', both)), undefined, 'an older one');
  assert.match(await say({}), /could not be reached \(ENOTFOUND\)/);
  assert.match(await say({ 'tts/releases/latest': 403 }), /asked too often/);
  assert.match(await say({ 'tts/releases/latest': 500 }), /HTTP 500/);
  assert.match(await say(latest('v9/../../x', both)), /no release that can be read/);
  assert.match(await say(latest('nightly', both)), /no release that can be read/);
  for (const assets of [[asset('tts.wasm')], [asset('tts.wasm', { digest: null }), both[1]], [asset('tts.wasm', { digest: 'sha256:../x' }), both[1]], [asset('tts.wasm', { size: 1e12 }), both[1]]]) {
    assert.match(await say(latest('v9.0.0', assets)), /does not have the files/);
    await assert.rejects(update(dir, 'tts'), /does not have the files/);
  }
  assert.deepEqual((await readdir(dir)).filter(name => /update|trial/.test(name)), []);
});

test('TinyASR’s version is the day its models or its library last changed', async t => {
  const dir = await folder(t, ['stt', 'tts', 'tinyasr']);
  const commit = 'c'.repeat(40);
  const model = (file, date) => ({ path: 'models/' + file, size: 5, lfs: { oid: 'd'.repeat(64) }, lastCommit: { date } });
  const answers = {
    'tree/main/models': [model('en-ru-uk.tzf.gz', '2027-02-03T01:00:00.000Z'), model('silero_vad.onnx.gz', '2026-12-17T14:54:31.000Z')],
    'api/models/TelegramMessenger/TinyASR': { sha: 'e'.repeat(40) },
    'commits?path=': [{ sha: commit, commit: { committer: { date: '2027-01-01T00:00:00Z' } } }],
    'contents/web': { size: 7, sha: 'f'.repeat(40) },
  };
  repositories(t, answers);
  const found = (await check(dir)).find(({ kind }) => kind === 'tinyasr');
  assert.deepEqual([found.latest, found.bytes, found.error], ['2027.02.03', 17, undefined]);
for (const date of ['../../../x', undefined, '2027']) {
    answers['tree/main/models'][0].lastCommit.date = date;
    assert.match((await check(dir)).find(({ kind }) => kind === 'tinyasr').error, /no version that can be read/, date);
  }
});

test('an update is used once it is checked and has been tried, and what is wrong with one leaves what was used', real, async t => {
  const dir = await folder(t, ['stt', 'tts'], models);
  const [wasm, voice] = await Promise.all(engineFiles('tts').map(file => readFile(join(models, file))));
  const kept = async () => [(await versions(dir, 'tts'))[0].version, (await readdir(dir)).filter(name => /update-|trial/.test(name))];
  const offer = (version, files) => repositories(t, release(version, files));

  // Not what the repository says it is.
  const altered = release('1.9.2', { 'tts.wasm': wasm, 'neural-speech.ttsn': voice });
  altered['v1.9.2/tts.wasm'] = Buffer.from(wasm).fill(0, 100, 200);
  repositories(t, altered);
  await assert.rejects(update(dir, 'tts'), /failed verification/);
  assert.deepEqual(await kept(), [shipped.tts.version, []]);

  // What it says it is, and does not work.
  offer('1.9.2', { 'tts.wasm': wasm.subarray(0, wasm.length >> 1), 'neural-speech.ttsn': voice });
  await assert.rejects(update(dir, 'tts'), /1\.9\.2 did not pass its trial .*1\.9\.1 stays in use/);
  offer('1.9.2', { 'tts.wasm': wasm, 'neural-speech.ttsn': Buffer.alloc(1000) });
  await assert.rejects(update(dir, 'tts'), /did not pass its trial/);
  assert.deepEqual(await kept(), [shipped.tts.version, []]);

  // Good: used, and the one before it is not kept beside it.
  for (const version of ['1.9.2', '1.10.0']) {
    offer(version, { 'tts.wasm': wasm, 'neural-speech.ttsn': voice });
    await update(dir, 'tts');
    assert.deepEqual(await kept(), [version, ['update-tts-' + version]]);
  }
  assert.deepEqual((await check(dir, false)).map(({ version, updated }) => [version, updated]), [[shipped.stt.version, false], ['1.10.0', true], [shipped.tinyasr.version, false]]);
  // (its WebGPU code is not known to be OAIY's: the GPU keeps to the shipped one)
  assert.deepEqual((await versions(dir, 'tts', { gpu: true })).map(({ version }) => version), [shipped.tts.version]);
  assert.equal((await updates(dir)).tts.webgpu, false);

  // Damaged on this computer since: the shipped one speaks.
  const use = () => made(dir, 'tts', async ([bytes]) => bytes.length);
  await writeFile(join(dir, 'update-tts-1.10.0', 'tts.wasm'), 'broken');
  assert.equal(await use(), wasm.length);
  // Back to it by choice, and a folder nobody made here is left alone.
  await mkdir(join(dir, 'update-notes'));
  await restore(dir, 'tts');
  assert.deepEqual(await kept(), [shipped.tts.version, ['update-notes']]);
  // An updates.json that cannot be read is none.
  for (const text of ['{', '[]', '{"tts":{"version":"../x","files":[]}}', '{"tts":{"version":"9.0"}}', '{"other":{"version":"1"}}']) {
    await writeFile(join(dir, 'updates.json'), text);
    assert.deepEqual(await updates(dir), {}, text);
  }
  await assert.rejects(access(join(dir, 'trial-tts')));
});
