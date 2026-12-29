// Download only during installation. Every model and native runtime file
// must also match its pinned length and digest before an offline start.
import { createHash } from 'node:crypto';
import { lstat, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const github = 'https://github.com/f2i-com/';
export const assets = [
  [github + 'stt/releases/download/v1.3.0', 'stt-small.wasm', 10568203, '165e29c2945b447cd08b21355c3fdfc4fed6c7be4d3f8ab6c4a1428559064267', 'stt-small-webgpu.wasm'],
  [github + 'tts/releases/download/v1.9.1', 'tts.wasm', 2350748, '027fa135d7b5aa4e1f9d2ec1fac461b54f57b12d2578052ebe91bf1ca256bbfb'],
  [github + 'tts/releases/download/v1.9.1', 'neural-speech.ttsn', 4506483, '07c23404e72f83e9e80b2688d8ca1193081857bc75349d56e2723b27c5811710'],
];

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

// An installation made by an earlier OAIY must keep working on an offline
// upgrade, so its exact files are accepted too. Install always fetches the
// newest. The files marked true predate the WebGPU ABI: CPU workers only.
const previous = {
  'stt-small.wasm': [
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
  const response = await fetch(base + '/' + remote, { signal: AbortSignal.timeout(120000) });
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
