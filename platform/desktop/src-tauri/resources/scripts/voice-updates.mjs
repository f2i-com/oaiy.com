// Newer speech engines from their own repositories, without a new OAIY. What is taken is a WebAssembly module and the data
// it reads, never a script or a program: a module can reach nothing but what it is handed (voice-engines.mjs). Each file
// is checked against the digest its repository publishes, the new engine is tried with the one it works beside, and only
// then is it written down as the one to use. The version OAIY came with stays, to go back to.
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { isMainThread, parentPort, workerData, Worker } from 'node:worker_threads';
import { asset, installed, newer, sha256, shipped, updateFolder, updates, updatesFile, versions } from './voice-assets.mjs';
import { engine, rate } from './voice-engines.mjs';

const largest = 256 << 20;
const githubApi = 'https://api.github.com/repos/';
const tinyasrModel = 'https://huggingface.co/api/models/TelegramMessenger/TinyASR';
const tinyasrLibrary = githubApi + 'dkaraush/tinyasr/';

async function ask(url) {
  const response = await fetch(url, { headers: { accept: 'application/json', 'user-agent': 'oaiy' }, signal: AbortSignal.timeout(20000) })
    .catch(error => { throw new Error(new URL(url).host + ' could not be reached (' + (error.cause?.code ?? error.name) + ')'); });
  if (response.status === 403 || response.status === 429) throw new Error(new URL(url).host + ' has been asked too often for now. Try again in an hour.');
  if (!response.ok) throw new Error(new URL(url).host + ' answered HTTP ' + response.status);
  return response.json();
}

// The latest release of one of our own engines. `scripts` is the digest of the WebGPU part that OAIY's own was taken
// from: a release with another one runs on the CPU where the two no longer fit.
async function release(repo, kind, scripts) {
  const { tag_name: tag, assets } = await ask(githubApi + 'f2i-com/' + repo + '/releases/latest');
  if (!/^v\d+(\.\d+){1,3}$/.test(tag)) throw new Error(shipped[kind].name + ' has no release that can be read');
  const digest = name => assets.find(asset => asset.name === name)?.digest?.replace('sha256:', '');
  return {
    version: tag.slice(1),
    files: shipped[kind].files.map(([, file, , , remote = file]) =>
      ['https://github.com/f2i-com/' + repo + '/releases/download/' + tag, file, assets.find(asset => asset.name === remote)?.size, digest(remote), remote]),
    webgpu: digest('webgpu.mjs') === scripts,
  };
}

const repositories = {
  stt: () => release('stt', 'stt', '5c28cbb8ca87a0b0413436c33bcc28eaa6cb6eeee294b6873dc9877785fb8264'),
  tts: () => release('tts', 'tts', 'e10f064535a51ab263c35284aafe6a0efe47a17e617d0312b861eef12db910c9'),
  // Its models are on Hugging Face, with their digests, and its library on GitHub, whose digest is git's. It has no
  // releases: its version is the day the last of the three changed.
  async tinyasr() {
    const [{ sha }, models, [commit]] = await Promise.all([
      ask(tinyasrModel), ask(tinyasrModel + '/tree/main/models?expand=true'), ask(tinyasrLibrary + 'commits?path=web/tinyasr-relaxed.wasm&per_page=1'),
    ]);
    if (![sha, commit?.sha].every(id => /^[0-9a-f]{40}$/.test(id))) throw new Error('TinyASR has no version that can be read');
    const library = await ask(tinyasrLibrary + 'contents/web/tinyasr-relaxed.wasm?ref=' + commit.sha);
    const days = [commit.commit.committer.date];
    const files = shipped.tinyasr.files.map(([, file]) => {
      if (file.endsWith('.wasm')) {
        return ['https://raw.githubusercontent.com/dkaraush/tinyasr/' + commit.sha + '/web', file, library.size, 'git:' + library.sha];
      }
      const model = models.find(({ path }) => path === 'models/' + file);
      days.push(model?.lastCommit?.date);
      return ['https://huggingface.co/TelegramMessenger/TinyASR/resolve/' + sha + '/models', file, model?.size, model?.lfs?.oid];
    });
    if (!days.every(day => /^\d{4}-\d\d-\d\dT/.test(day))) throw new Error('TinyASR has no version that can be read');
    return { version: days.sort().at(-1).slice(0, 10).replaceAll('-', '.'), files, webgpu: true };
  },
};

// The latest version of an engine, everything about it read and within bounds (its version becomes a folder's name).
async function latestOf(kind) {
  const found = await repositories[kind]();
  const readable = ([, , size, digest]) => Number.isSafeInteger(size) && size > 0 && size <= largest && /^([0-9a-f]{64}|git:[0-9a-f]{40})$/.test(digest);
  if (!/^\d{1,5}(\.\d{1,5}){1,3}$/.test(found.version) || !found.files.every(readable)) {
    throw new Error(shipped[kind].name + '’s latest version does not have the files OAIY uses');
  }
  return found;
}

// What there is of an engine: the version used, and a later one where its repository has one.
async function state(dir, kind, online) {
  const [first, own] = await versions(dir, kind);
  const { name, files } = shipped[kind];
  const answer = { kind, name, version: first.version, shipped: shipped[kind].version, updated: !!own };
  // An earlier OAIY's installation has none of TinyASR, and may have earlier files of the others, which go on working:
  // what this one ships is offered first, and is there to be had without asking what is newest.
  const here = await installed(dir, kind);
  if (!here || (here === 'older' && !own)) {
    return Object.assign(answer, here ? { older: true } : { missing: true }, { bytes: files.reduce((sum, [, , size]) => sum + size, 0) });
  }
  if (!online) return answer;
  try {
    const found = await latestOf(kind);
    if (newer(found.version, first.version)) {
      // (nothing it is made of has changed: it is the same engine under another day's name)
      const used = own ? (await updates(dir))[kind].files.map(([, , digest]) => digest) : files.map(([, , , digest]) => digest);
      const changed = found.files.some(([, , , digest]) => digest.startsWith('git:') || !used.includes(digest));
      if (changed) Object.assign(answer, { latest: found.version, bytes: found.files.reduce((sum, [, , size]) => sum + size, 0), webgpu: found.webgpu });
    }
  } catch (error) { answer.error = error.message; }
  return answer;
}

export async function check(dir, online = true) {
  return Promise.all(Object.keys(shipped).map(kind => state(dir, kind, online)));
}

async function download(folder, [base, file, size, digest, remote = file]) {
  if (!digest.startsWith('git:')) {
    await asset(folder, [base, file, size, digest, remote], true);
    return [file, size, digest];
  }
  const response = await fetch(base + '/' + remote, { signal: AbortSignal.timeout(120000) });
  if (!response.ok) throw new Error(file + ' download failed (HTTP ' + response.status + ')');
  const bytes = Buffer.from(await response.arrayBuffer());
  const git = createHash('sha1').update('blob ' + bytes.length + '\0').update(bytes).digest('hex');
  if (bytes.length !== size || 'git:' + git !== digest) throw new Error(file + ' failed verification. Try again.');
  await writeFile(join(folder, file), bytes);
  return [file, size, sha256(bytes)];
}

async function keep(dir, all) {
  const temp = updatesFile(dir) + '.' + process.pid + '.part';
  await writeFile(temp, JSON.stringify(all, null, 1));
  await rename(temp, updatesFile(dir));
}

// What the engines say to each other as one of them is tried, and the words that must be heard of it.
const lines = [
  ['Can I book lawn mowing for Wednesday the sixth of January?', ['book', 'mowing', 'wednesday', 'january']],
  ['Yes, that would be perfect. Thank you for your help.', ['yes', 'perfect', 'thank', 'help']],
];

// 24 kHz speech as the 16 kHz WAV a recogniser is given.
function recording(pcm) {
  const wav = Buffer.alloc(44 + Math.floor(pcm.length / 6) * 4);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(32000, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(wav.length - 44, 40);
  for (let i = 0; i < wav.length - 44; i += 2) {
    const at = i * 0.75;
    const [a, b] = [Math.floor(at), Math.min(Math.ceil(at), pcm.length / 2 - 1)].map(n => pcm.readInt16LE(2 * n));
    wav.writeInt16LE(Math.round(a + (b - a) * (at % 1)), 44 + i);
  }
  return wav;
}

async function converse(dir, kind) {
  const speak = await engine(dir, 'tts');
  const hear = await engine(dir, kind === 'tts' ? 'stt' : kind);
  const settings = JSON.stringify({ preset: 'female', volume: 1, variation: 0.5, folds: false, seed: 0 });
  let missed = 0;
  for (const [text, words] of lines) {
    const pcm = speak({ text, settings });
    const seconds = pcm.length / 2 / rate;
    if (seconds < 1 || seconds > 15) throw new Error('it spoke for ' + seconds.toFixed(1) + ' s');
    const heard = hear(recording(pcm)).toLowerCase();
    missed += words.filter(word => !heard.includes(word)).length;
  }
  if (missed > 2) throw new Error(missed + ' of 8 words were not understood');
}

// A new engine speaks to, or hears, the one it works beside: in a thread of its own, which one that hangs is stopped with.
function tried(dir, kind) {
  const worker = new Worker(new URL(import.meta.url), { workerData: { dir, trying: kind } });
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('it did not answer in time')), 90000);
    worker.once('message', why => { clearTimeout(timer); why ? reject(new Error(why)) : resolve(); });
    worker.once('error', error => { clearTimeout(timer); reject(error); });
  }).finally(() => worker.terminate());
}

export async function update(dir, kind) {
  const { name } = shipped[kind];
  // (what OAIY ships of it comes first, where it is not here: it is what an update that fails goes back to)
  if ((({ missing, older }) => missing || older)(await state(dir, kind))) {
    await mkdir(dir, { recursive: true });
    for (const spec of shipped[kind].files) await asset(dir, spec, true);
    return;
  }
  const [used] = await versions(dir, kind);
  const latest = await latestOf(kind);
  if (!newer(latest.version, used.version)) return;
  // Laid out as it will be used, in a folder nothing uses, and tried there.
  const trial = join(dir, 'trial-' + kind);
  await rm(trial, { recursive: true, force: true });
  const folder = updateFolder(trial, kind, latest.version);
  try {
    await mkdir(folder, { recursive: true });
    const files = [];
    for (const spec of latest.files) files.push(await download(folder, spec));
    const entry = { version: latest.version, files, webgpu: latest.webgpu };
    await keep(trial, { [kind]: entry });
    for (const other of ['stt', 'tts']) {
      if (other === kind) continue;
      for (const [, file] of shipped[other].files) await writeFile(join(trial, file), await readFile(join(dir, file)));
    }
    console.log('Trying ' + name + ' ' + latest.version + '…');
    await tried(trial, kind).catch(error => { throw new Error(name + ' ' + latest.version + ' did not pass its trial (' + error.message + '). ' + used.version + ' stays in use.'); });
    const place = updateFolder(dir, kind, latest.version);
    await rm(place, { recursive: true, force: true });
    await rename(folder, place);
    await keep(dir, { ...await updates(dir), [kind]: entry });
    await tidy(dir);
  } finally {
    await rm(trial, { recursive: true, force: true });
  }
}

// Back to the version OAIY came with.
export async function restore(dir, kind) {
  const { [kind]: gone, ...rest } = await updates(dir);
  await keep(dir, rest);
  await tidy(dir);
}

// Only what is used is kept: earlier updates' folders go, and nothing else.
async function tidy(dir) {
  const used = Object.entries(await updates(dir)).map(([kind, { version }]) => updateFolder(dir, kind, version));
  for (const name of await readdir(dir)) {
    const known = Object.keys(shipped).some(kind => name.startsWith('update-' + kind + '-'));
    if (known && !used.includes(join(dir, name))) await rm(join(dir, name), { recursive: true, force: true });
  }
}

if (!isMainThread && workerData?.trying) {
  await converse(workerData.dir, workerData.trying).then(() => parentPort.postMessage(null), error => parentPort.postMessage(error.message));
}
