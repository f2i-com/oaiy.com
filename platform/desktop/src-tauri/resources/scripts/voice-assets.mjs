// Download only during installation. Every model and native runtime file
// must also match its pinned length and digest before an offline start.
import { createHash } from 'node:crypto';
import { lstat, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const github = 'https://github.com/f2i-com/';
const tinyasr = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models';

// What each engine is made of, in the versions this OAIY ships: [address, file, bytes, sha256, name there]. A newer
// version from its own repository can take the place of one (voice-updates.mjs); these stay to go back to.
export const shipped = {
  stt: { name: 'STT.computer', version: '1.4.0', files: [
    [github + 'stt/releases/download/v1.4.0', 'stt-small.wasm', 10597536, '5dd89ce52cc76744e6fa52a423531416e3b4e0fa1077391bd71530e25692acb9', 'stt-small-webgpu.wasm'],
  ] },
  tts: { name: 'TTS.computer', version: '1.9.1', files: [
    [github + 'tts/releases/download/v1.9.1', 'tts.wasm', 2350748, '027fa135d7b5aa4e1f9d2ec1fac461b54f57b12d2578052ebe91bf1ca256bbfb'],
    [github + 'tts/releases/download/v1.9.1', 'neural-speech.ttsn', 4506483, '07c23404e72f83e9e80b2688d8ca1193081857bc75349d56e2723b27c5811710'],
  ] },
  tinyasr: { name: 'TinyASR', version: '2026.12.23', files: [
    ['https://raw.githubusercontent.com/dkaraush/tinyasr/39021c5372df3d311c9968583c60331e03ab097b/web', 'tinyasr-relaxed.wasm', 881201, '02f5b68c069a71596817992adfdfeb1657e979b39fdb9463c48ecbef7acf1e1d'],
    [tinyasr, 'en-ru-uk.tzf.gz', 33400935, '5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53'],
    [tinyasr, 'silero_vad.onnx.gz', 1936861, '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13'],
  ] },
};

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

// An installation made by an earlier OAIY must keep working on an offline
// upgrade, so its exact files are accepted too. Install always fetches the
// newest. The files marked true predate the WebGPU ABI: CPU workers only.
const previous = {
  'stt-small.wasm': [
    [10568203, '165e29c2945b447cd08b21355c3fdfc4fed6c7be4d3f8ab6c4a1428559064267'], // v1.3.0
    [10568203, 'd1c92606beba28d9f4858664d4b82573f7cd0f3a1040eb065bbd41d125668fdd'], // v1.2.0
    [10481345, 'f8d037eb73a96d553529e965287f4c95eb11f83139012bf1ca23a4b06281707f', true], // OAIY 0.1.35
  ],
  'tts.wasm': [
    [2351039, 'aacff659f01175f5e2a3f935db72f3236f914bbfe5682db312e23deb995ea39c'], // v1.8.0
    [2341838, 'affb01cc88c5138fc75e63a95610b2a2b2f94ab9e4c39730ed77d3b2b8fa579e', true], // OAIY 0.1.35
  ],
};

export async function asset(dir, [base, file, size, digest, remote = file], install = false, cpu = false) {
  const path = join(dir, file);
  const verified = bytes => bytes.length === size && sha256(bytes) === digest;
  const existing = await lstat(path).catch(() => null);
  const older = install ? [] : (previous[file] ?? []).filter(([, , cpuOnly]) => cpu || !cpuOnly);
  if (existing?.isFile() && [size, ...older.map(([length]) => length)].includes(existing.size)) {
    const bytes = await readFile(path);
    if (verified(bytes)) return bytes;
    const found = sha256(bytes);
    if (older.some(([length, known]) => bytes.length === length && found === known)) return bytes;
  }
  if (!install) throw new Error(file + ' is missing or damaged. Reinstall lightweight voice in Services.');
  console.log('Downloading ' + file + ' (' + size + ' bytes)…');
  // (a slow line gets the time its size takes at 50 KB a second)
  const response = await fetch(base + '/' + remote, { signal: AbortSignal.timeout(Math.max(120000, Math.ceil(size / 50))) });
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

// Which of two versions is the later ("1.10.0" after "1.9.1", "2027.01.02" after "2026.12.29").
export function newer(a, b) {
  const [x, y] = [a, b].map(version => version.split('.').map(Number));
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) > (y[i] ?? 0);
  }
  return false;
}

export const updatesFile = dir => join(dir, 'updates.json');
export const updateFolder = (dir, kind, version) => join(dir, 'update-' + kind + '-' + version);

// The updates there are, as they were checked and written down when they came. What does not read as one is none.
export async function updates(dir) {
  const kept = await readFile(updatesFile(dir), 'utf8').then(JSON.parse).catch(() => null);
  const good = ([kind, update]) => shipped[kind] && /^\d+(\.\d+)*$/.test(update?.version)
    && shipped[kind].files.every(([, file]) => update.files?.some(([name, size, digest]) =>
      name === file && Number.isSafeInteger(size) && /^[0-9a-f]{64}$/.test(digest)));
  return Object.fromEntries(Object.entries(kept ?? {}).filter(good));
}

// Whether the shipped files of an engine are here: 'shipped', 'older' (an earlier OAIY's, which work as well) or not.
export async function installed(dir, kind) {
  let all = 'shipped';
  for (const [, file, size, digest] of shipped[kind].files) {
    const bytes = await readFile(join(dir, file)).catch(() => null);
    const is = bytes && sha256(bytes);
    if (bytes?.length === size && is === digest) continue;
    if (!previous[file]?.some(([, before]) => before === is)) return null;
    all = 'older';
  }
  return all;
}

// The versions an engine can be made from, the one to use first: its update, where this OAIY does not ship a later one,
// and the shipped one. Each gives its files' bytes, whole and as they were checked, or fails. On WebGPU (`gpu`) an update
// is used only where its release has the same WebGPU code as OAIY's own: that reads the model's weights by their places.
export async function versions(dir, kind, { cpu = false, gpu = false } = {}) {
  const own = shipped[kind];
  const read = (folder, files) => async () => {
    const all = [];
    for (const spec of files) all.push(await asset(folder, spec, false, cpu));
    return all;
  };
  const from = [{ version: own.version, files: read(dir, own.files) }];
  const update = (await updates(dir))[kind];
  if (update && newer(update.version, own.version) && (!gpu || update.webgpu === true)) {
    const files = own.files.map(([, file]) => ['', ...update.files.find(([name]) => name === file)]);
    from.unshift({ version: update.version, files: read(updateFolder(dir, kind, update.version), files), update: true });
  }
  return from;
}

// `make` an engine from the first of its versions that works.
export async function made(dir, kind, make, on) {
  const from = await versions(dir, kind, on);
  for (const { version, files, update } of from) {
    try { return await make(await files()); } catch (error) {
      if (!update) throw error;
      console.warn(shipped[kind].name + ' ' + version + ' cannot be used, so the version OAIY came with is: ' + error.message);
    }
  }
}

// Pinned to npm webgpu@0.6.2 (Dawn). Fetch only the current platform's
// native binding and notices. Never run package scripts or downloaded JS.
const version = '0.6.2';
const base = 'https://cdn.jsdelivr.net/npm/webgpu@' + version;
const platform = process.platform + '-' + (process.platform === 'darwin' ? 'universal' : process.arch);
const binaries = {
  'darwin-universal': [
    ['dawn.node', 21881112, 'f5b278f3dc65276bf1f8a667f91650d32585431d5b2d148ca729f67924c574a3'],
  ],
  'linux-arm64': [
    ['dawn.node', 19643120, '474a272ac9be570b04fa3791576d32e56f574818e60190c6788a83be90233980'],
  ],
  'linux-x64': [
    ['dawn.node', 21526416, 'ab18a659f8325e874ea45c80347b64336d7f748601102753d2bc669fdecfd710'],
  ],
  'win32-arm64': [
    ['dawn.node', 13224960, 'd0ef6fe1551cd08fb0fee2a8281d38008434697e5d9a6f3bfdcbb9ab00755672'],
    ['d3dcompiler_47.dll', 8140752, '3cdd009ee909bb2e5123990f7d4ea690a1e968202c3adba861eda69f5e672752'],
    ['dxcompiler.dll', 18763776, 'ed294f011f57eb8cfef061c2d91e56c1c192ca1a6ddaa315ccab7c2900029e6e'],
  ],
  'win32-x64': [
    ['dawn.node', 12177408, '75fff5db8a7541ad7a2d22c468e6f8bc3614b87c3b649c8ce712f7f5148ef338'],
    ['d3dcompiler_47.dll', 4916728, '289767b49dc8525bce262ea06fee4ef9fced2e131a55b25654ce871c1f0498b2'],
    ['dxcompiler.dll', 17099776, '04cf618004bf19f789f54e8931c7f7106223bccd354b093c4ff725c748512602'],
  ],
};
const notices = [
  ['dxcompiler-LICENSE.TXT', 29842, '05f32c081b3c75cd2cc2a0655b571ba94ebcfc64e9ccca6e5a9e36d6cb67e540'],
  ['dxcompiler-ThirdPartyNotices.txt', 11504, '87539fdc00b6350520942dbb0683c56acba5e38f5ddbcded046a6958a1386188'],
];

export async function runtime(dir, install = false) {
  const files = binaries[platform];
  if (!files) throw new Error('No WebGPU runtime for ' + platform);
  const folder = join(dir, 'webgpu-' + version + '-' + platform);
  if (install) await mkdir(folder, { recursive: true });
  if (!(await lstat(folder)).isDirectory()) throw new Error('Invalid WebGPU runtime folder');
  const url = base + '/dist/' + platform;
  if (install) {
    await asset(folder, [base, 'LICENSE.md', 1488, '12b5a762d9f74ebc820c9ff13a79fd5108525c1fda37c5ab4fd924f89484aba2'], true);
    if (process.platform === 'win32') {
      for (const file of notices) await asset(folder, [url, ...file], true);
    }
  }
  for (const file of files) await asset(folder, [url, ...file], install);
  return join(folder, 'dawn.node');
}
