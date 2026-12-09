#!/usr/bin/env node
/**
 * Install SoftN's hosted app runtime (the sandboxed shell that renders a SoftN
 * app in an opaque-origin iframe) from a published softn.com release into
 * public/softn/. Optional: without it, OAIY still writes, checks and
 * exports SoftN apps, and only the live preview is unavailable.
 *
 *   node scripts/fetch-softn.mjs               install the pinned release + signed ZIPP runtime extensions
 *   node scripts/fetch-softn.mjs --ensure      install unless it is already there
 *   node scripts/fetch-softn.mjs --core-only   install Apache-2.0 core SoftN runtime only (no proprietary extensions)
 *
 * The release zip must match its published SHA-256, pinned here. Its
 * hosted-runtime/ folder is installed whole: from v0.0.25 it carries no ONNX
 * or speech payloads (a SoftN app's local AI runs GGUF models on ZIPP).
 * Unless --core-only (or SOFTN_CORE_ONLY=1) is set, the 6 Ed25519-signed ZIPP
 * runtime extensions pinned in scripts/softn-extensions.lock.json are verified
 * and embedded into public/softn/assets/container-runtime/<digest>/extensions/.
 * SOFTN_RELEASE_DIR=<dir> reads the zip from a folder instead of GitHub.
 * SOFTN_EXTENSIONS_DIR=<dir> reads extension packs from a local cache folder. From
 * GitHub, the zip is asked of its API's asset address first and the plain
 * download address second (release-download.mjs); a GITHUB_TOKEN or GH_TOKEN
 * goes to the API alone.
 */
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { bridgeCurrent, installBridge } from './softn-bridge/install.mjs';
import { downloadReleaseFile } from './release-download.mjs';
import { DEFAULT_LOCK_PATH, embedSoftnExtensions, extensionsCurrent, removeEmbeddedExtensions } from './fetch-softn-extensions.mjs';
import { unzipSync } from 'fflate';

const RELEASE = 'v0.0.58';
const ZIP = `softn-formlogic-runtime-${RELEASE}.zip`;
const ZIP_SHA256 = process.env.SOFTN_ZIP_SHA256 || '962ce5aede005444089cad7e464dd3b4ca8181fd9a7a87a64bdb83a22e85052d';
const PREFIX = 'hosted-runtime/';
const CORE_ONLY = process.argv.includes('--core-only') || process.env.SOFTN_CORE_ONLY === '1';
const LOCK_PATH = process.env.SOFTN_EXTENSIONS_LOCK || DEFAULT_LOCK_PATH;
const OFFLINE_EXTENSIONS = process.argv.includes('--offline-extensions') || process.env.SOFTN_EXTENSIONS_OFFLINE === '1';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'public', 'softn');
const stamp = join(out, 'SOURCE.json');
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

function installed() {
  try {
    const source = JSON.parse(readFileSync(stamp, 'utf8'));
    return source.release === RELEASE && source.zip_sha256 === ZIP_SHA256 && existsSync(join(out, 'index.html'));
  } catch {
    return false;
  }
}

function extractRuntime(zip, stage) {
  const norm = (name) => name.replaceAll('\\', '/');
  // SoftN v0.0.53+ (formatVersion 2) stores shared files once in the archive and records duplicate
  // paths in softn-release.json `copies`; expand any `hosted-runtime/` copies from their source.
  const metaOnly = unzipSync(zip, { filter: ({ name }) => norm(name) === 'softn-release.json' });
  const rawMeta = Object.values(metaOnly)[0];
  const copies = [];
  const copySources = new Set();
  if (rawMeta) {
    const releaseMeta = JSON.parse(Buffer.from(rawMeta).toString('utf8'));
    if (releaseMeta?.copies && typeof releaseMeta.copies === 'object') {
      for (const [dstRaw, srcRaw] of Object.entries(releaseMeta.copies)) {
        const dst = norm(dstRaw);
        const src = norm(String(srcRaw));
        if (!dst.startsWith(PREFIX)) continue;
        copies.push([dst, src]);
        copySources.add(src);
      }
    }
  }
  const entries = unzipSync(zip, {
    filter: ({ name }) => {
      const p = norm(name);
      return p.startsWith(PREFIX) || copySources.has(p);
    },
  });
  const byPath = new Map();
  for (const [name, data] of Object.entries(entries)) byPath.set(norm(name), data);
  const digests = new Map();
  let bytes = 0;
  const writeEntry = (fullName, data) => {
    const rel = fullName.slice(PREFIX.length);
    if (!rel || rel.endsWith('/')) return;
    if (rel.split('/').some(part => !part || /[. ]$|[<>:"|?*\x00-\x1f]/.test(part) || /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(part))) {
      throw new Error(`invalid hosted runtime path ${fullName}`);
    }
    const target = join(stage, rel);
    mkdirSync(dirname(target), { recursive: true });
    writeFileSync(target, data, { flag: 'wx' });
    digests.set(rel, sha256(data));
    bytes += data.byteLength;
  };
  for (const [name, data] of byPath) {
    if (name.startsWith(PREFIX)) writeEntry(name, data);
  }
  for (const [dst, src] of copies) {
    if (byPath.has(dst)) continue;
    const data = byPath.get(src);
    if (!data) throw new Error(`the hosted runtime copy ${dst} references missing source ${src}`);
    writeEntry(dst, data);
  }
  const manifest = JSON.parse(readFileSync(join(stage, 'runtime-manifest.json'), 'utf8'));
  if (!manifest.files?.['index.html']) throw new Error('the hosted runtime manifest names no index.html');
  for (const [name, digest] of Object.entries(manifest.files)) {
    if (digests.get(name) !== digest) throw new Error(`the hosted runtime is missing or does not match its manifest: ${name}`);
  }
  return { files: digests.size, bytes };
}

// Keep the last working preview until all files, the bridge, extensions and the stamp are ready.
async function replaceRuntime(prepare) {
  const stage = mkdtempSync(join(root, '.softn-install-'));
  const previous = `${stage}.previous`;
  try {
    const result = await prepare(stage);
    if (!installBridge(stage, RELEASE) || !bridgeCurrent(stage)) throw new Error('the hosted runtime index could not load the preview bridge');
    mkdirSync(dirname(out), { recursive: true });
    const hadPrevious = existsSync(out);
    if (hadPrevious) renameSync(out, previous);
    try {
      renameSync(stage, out);
    } catch (error) {
      if (hadPrevious) renameSync(previous, out);
      throw error;
    }
    if (hadPrevious) rmSync(previous, { recursive: true, force: true });
    return result;
  } finally {
    rmSync(stage, { recursive: true, force: true });
  }
}

async function maybeEmbedExtensions(stage) {
  if (CORE_ONLY) {
    removeEmbeddedExtensions(stage);
    return null;
  }
  const cacheDirs = process.env.SOFTN_EXTENSIONS_DIR ? [process.env.SOFTN_EXTENSIONS_DIR] : [];
  return embedSoftnExtensions(stage, {
    lockPath: LOCK_PATH,
    cacheDirs,
    offlineOnly: OFFLINE_EXTENSIONS,
  });
}

async function main() {
  if (process.argv.includes('--ensure') && installed()) {
    const needsBridge = !bridgeCurrent(out);
    const needsExtensions = !extensionsCurrent(out, { lockPath: LOCK_PATH, coreOnly: CORE_ONLY });
    if (needsBridge || needsExtensions) {
      await replaceRuntime(async stage => {
        cpSync(out, stage, { recursive: true });
        if (needsExtensions) {
          const ext = await maybeEmbedExtensions(stage);
          try {
            const source = JSON.parse(readFileSync(join(stage, 'SOURCE.json'), 'utf8'));
            if (ext) source.extensions = ext;
            else delete source.extensions;
            writeFileSync(join(stage, 'SOURCE.json'), JSON.stringify(source, null, 2));
          } catch {
            /* keep existing stamp */
          }
        }
      });
    }
    console.log(`SoftN runtime ${RELEASE} is installed in public/softn/`);
    return;
  }
  let zip;
  if (process.env.SOFTN_RELEASE_DIR) {
    zip = readFileSync(join(process.env.SOFTN_RELEASE_DIR, ZIP));
  } else {
    console.log(`fetching ${ZIP} from the softn.com ${RELEASE} release ...`);
    // GitHub's API asset address first, the plain download address second; the digest below holds either way.
    zip = await downloadReleaseFile({ repository: 'f2i-com/softn.com', tag: RELEASE, name: ZIP });
  }
  if (sha256(zip) !== ZIP_SHA256) throw new Error(`${ZIP} does not match its pinned SHA-256`);
  const inventory = await replaceRuntime(async stage => {
    const base = extractRuntime(zip, stage);
    const ext = await maybeEmbedExtensions(stage);
    const record = { release: RELEASE, zip: ZIP, zip_sha256: ZIP_SHA256, ...base, ...(ext ? { extensions: ext } : {}) };
    writeFileSync(join(stage, 'SOURCE.json'), JSON.stringify(record, null, 2));
    return { ...base, extensions: ext };
  });
  const extNote = inventory.extensions
    ? ` + ${inventory.extensions.count} signed ZIPP runtime extensions (${(inventory.extensions.bytes / 1e6).toFixed(1)} MB)`
    : '';
  console.log(`installed the SoftN runtime ${RELEASE} into public/softn/ (${inventory.files} files, ${(inventory.bytes / 1e6).toFixed(1)} MB${extNote})`);
}

main().catch((error) => {
  console.error(`fetch-softn: ${error.message}`);
  process.exit(1);
});
