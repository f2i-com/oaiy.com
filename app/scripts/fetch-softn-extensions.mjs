#!/usr/bin/env node
/**
 * Verifier and embedder for signed ZIPP Runtime Extension packs pinned in
 * `scripts/softn-extensions.lock.json` (`https://github.com/f2i-com/zipp-extensions`).
 *
 * Mirrors SoftN's `packages/@softn/container/scripts/sync-extension-assets.mjs`
 * security contract:
 *  - Verifies exact SHA-256 digests (`archiveSha256`, `manifestSha256`, `sumsSha256`),
 *    detached Ed25519 signature (`runtime-manifest.sig`) over raw UTF-8
 *    `runtime-manifest.json` bytes BEFORE JSON.parse, safe ZIP paths, case
 *    collisions, symlinks, size/bomb limits, CRC-32, forbidden files/secrets,
 *    `LicenseRef-ZIPP-Runtime-Proprietary` metadata, and bidirectional file inventory.
 *  - Stages all verified packs, `catalogue.json`, and `LICENSE-RUNTIMES.txt` directly
 *    inside SoftN's container runtime directory (`assets/container-runtime/<digest>/extensions/`),
 *    where `@softn/container`'s `ExtensionRuntimeRegistry` discovers them automatically
 *    under the existing `/softn/` CORS/CORP/CSP boundary.
 *  - Also supports pre-bundled `extensions/` inside a `--with-extensions` SoftN
 *    release archive (re-verified against the lockfile).
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { downloadReleaseFile } from './release-download.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(__dirname, '..');

export const DEFAULT_LOCK_PATH = path.join(__dirname, 'softn-extensions.lock.json');
export const DEFAULT_CACHE_DIR = path.join(APP_ROOT, '.zipp-extensions-release');
export const PINNED_EXTENSION_REPO_URL = 'https://github.com/f2i-com/zipp-extensions';
export const PINNED_EXTENSION_REPO = 'f2i-com/zipp-extensions';
export const PROPRIETARY_LICENSE = 'LicenseRef-ZIPP-Runtime-Proprietary';

export const ALLOWLISTED_RUNTIMES = new Set([
  'zipp-dotnet',
  'zipp-flash',
  'zipp-android',
  'zipp-ios',
  'zipp-bi',
  'zipp-office',
]);

const SPKI_ED25519_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');
const HEX64_RE = /^[0-9a-f]{64}$/;
const SAFE_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const UNSAFE_SEGMENTS = new Set(['', '.', '..', '__proto__', 'constructor', 'prototype']);
const LIMITS = Object.freeze({
  maxEntries: 256,
  maxSingleFileBytes: 64 * 1024 * 1024,
  maxTotalExpandedBytes: 128 * 1024 * 1024,
  maxCompressionRatio: 200,
});

const FORBIDDEN_PATTERNS = [
  /(?:^|\/)\.(?:git|github)(?:\/|$)/i,
  /(?:^|\/)(?:src|crates|target|node_modules|fixtures|third-party-(?:apps|apks)|pkg-compiler|pkg-decompiler|pkg-build|toolchain)(?:\/|$)/i,
  /\.(?:rs|map|pdb|dwp|pem|key|priv|p12|pfx|exe|dll|apk|dex|ipa|swf|abf|pbix|pbit|mdb|accdb|xlsx|xlsm|xlsb|xls)$/i,
  /(?:^|\/)Cargo\.(?:toml|lock)$/i,
  /(?:^|\/)\.env(?:\.|$)/i,
];

const SECRET_PATTERNS = [
  /-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----/,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b/,
  /\bgithub_pat_[A-Za-z0-9_]{30,}\b/,
  /\bAKIA[0-9A-Z]{16}\b/,
];

export const sha256Hex = (bytes) => crypto.createHash('sha256').update(bytes).digest('hex');

function assertSafeSegment(value, label) {
  if (typeof value !== 'string' || !SAFE_SEGMENT_RE.test(value) || value === '.' || value === '..' || value.includes('..')) {
    throw new Error(`Unsafe ${label}: "${String(value ?? '')}"`);
  }
  return value;
}

function assertInsideRoot(root, candidate, label) {
  const resolvedRoot = path.resolve(root);
  const resolvedCandidate = path.resolve(candidate);
  const sep = resolvedRoot.endsWith(path.sep) ? '' : path.sep;
  if (resolvedCandidate !== resolvedRoot && !resolvedCandidate.startsWith(resolvedRoot + sep)) {
    throw new Error(`Path traversal refused for ${label}: "${candidate}"`);
  }
  return resolvedCandidate;
}

export function validatePackPath(name) {
  if (typeof name !== 'string' || !name) return 'empty entry path';
  if (name.startsWith('/') || name.includes('\\') || name.includes(':')) {
    return `unsafe non-normalized path "${name}"`;
  }
  if (/[\u0000-\u001f\u007f]/.test(name)) return `control character in path "${name}"`;
  if (name.length > 512) return 'path exceeds 512 chars';
  for (const seg of name.split('/')) {
    if (UNSAFE_SEGMENTS.has(seg)) return `unsafe path segment "${seg}" in "${name}"`;
    if (/[. ]$|[<>:"|?*]/.test(seg) || /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(seg)) {
      return `invalid Windows path segment "${seg}" in "${name}"`;
    }
  }
  return null;
}

export function verifyDetachedEd25519(rawBytes, sigEnvelope, trustedKeys = [], revokedKeyIds = []) {
  if (!sigEnvelope || typeof sigEnvelope !== 'object') {
    return { valid: false, reason: 'signature envelope is not an object' };
  }
  if (sigEnvelope.formatVersion !== 1 || sigEnvelope.algorithm !== 'Ed25519' || sigEnvelope.encoding !== 'base64url-nopad') {
    return { valid: false, reason: 'unsupported signature header' };
  }
  const keyId = String(sigEnvelope.keyId ?? '').trim();
  if (!keyId) return { valid: false, reason: 'missing keyId' };
  if (new Set(revokedKeyIds).has(keyId)) return { valid: false, reason: `keyId "${keyId}" is revoked` };
  const rec = trustedKeys.find((k) => k && k.keyId === keyId && k.algorithm === 'Ed25519');
  if (!rec || rec.status !== 'active' || !rec.publicKeyBase64Url) {
    return { valid: false, reason: `keyId "${keyId}" is unknown, revoked, or inactive` };
  }
  const actualSha = sha256Hex(rawBytes);
  if (sigEnvelope.payloadSha256 !== actualSha) {
    return { valid: false, reason: `payloadSha256 mismatch (expected ${sigEnvelope.payloadSha256}, got ${actualSha})` };
  }
  if (!/^[A-Za-z0-9_-]+$/.test(String(sigEnvelope.signature ?? '')) || !/^[A-Za-z0-9_-]{43}$/.test(rec.publicKeyBase64Url)) {
    return { valid: false, reason: 'malformed base64url key or signature' };
  }
  const rawPub = Buffer.from(rec.publicKeyBase64Url, 'base64url');
  const sig = Buffer.from(sigEnvelope.signature, 'base64url');
  if (rawPub.length !== 32 || sig.length !== 64) {
    return { valid: false, reason: 'invalid Ed25519 key or signature byte length' };
  }
  const pubKey = crypto.createPublicKey({ key: Buffer.concat([SPKI_ED25519_PREFIX, rawPub]), format: 'der', type: 'spki' });
  const ok = crypto.verify(null, Buffer.from(rawBytes), pubKey, sig);
  return ok ? { valid: true, reason: 'verified', keyId } : { valid: false, reason: 'Ed25519 signature mismatch' };
}

export function extractZipSafely(zipBuffer) {
  const buf = Buffer.isBuffer(zipBuffer) ? zipBuffer : Buffer.from(zipBuffer);
  if (buf.length < 22) throw new Error('Archive too small to be a ZIP');
  const minOff = Math.max(0, buf.length - 65557);
  let eocd = -1;
  for (let i = buf.length - 22; i >= minOff; i -= 1) {
    if (buf.readUInt32LE(i) === 0x06054b50 && i + 22 + buf.readUInt16LE(i + 20) === buf.length) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('ZIP End of Central Directory missing');
  if (buf.readUInt16LE(eocd + 4) !== 0 || buf.readUInt16LE(eocd + 6) !== 0) {
    throw new Error('Multi-disk ZIP archives are rejected');
  }
  const totalEntries = buf.readUInt16LE(eocd + 10);
  const cdSize = buf.readUInt32LE(eocd + 12);
  const cdOffset = buf.readUInt32LE(eocd + 16);
  if (totalEntries === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    throw new Error('ZIP64 archives are rejected');
  }
  if (totalEntries > LIMITS.maxEntries) {
    throw new Error(`Archive entry count ${totalEntries} exceeds limit ${LIMITS.maxEntries}`);
  }
  if (cdOffset + cdSize > eocd) throw new Error('ZIP Central Directory out of bounds');

  const files = new Map();
  const seenLower = new Map();
  let expanded = 0;
  let pos = cdOffset;
  for (let i = 0; i < totalEntries; i += 1) {
    if (pos + 46 > cdOffset + cdSize || buf.readUInt32LE(pos) !== 0x02014b50) {
      throw new Error(`Corrupt ZIP central directory entry ${i}`);
    }
    const verMade = buf.readUInt16LE(pos + 4);
    const flags = buf.readUInt16LE(pos + 8);
    const method = buf.readUInt16LE(pos + 10);
    const crc = buf.readUInt32LE(pos + 16);
    const compSize = buf.readUInt32LE(pos + 20);
    const uncompSize = buf.readUInt32LE(pos + 24);
    const nameLen = buf.readUInt16LE(pos + 28);
    const extraLen = buf.readUInt16LE(pos + 30);
    const commentLen = buf.readUInt16LE(pos + 32);
    const extAttrs = buf.readUInt32LE(pos + 38);
    const localOffset = buf.readUInt32LE(pos + 42);
    if ((flags & 0x01) !== 0) throw new Error('Encrypted ZIP entries are forbidden');
    const nameEnd = pos + 46 + nameLen;
    if (nameEnd + extraLen + commentLen > cdOffset + cdSize) throw new Error(`Truncated ZIP entry ${i}`);
    const name = new TextDecoder('utf-8', { fatal: true }).decode(buf.subarray(pos + 46, nameEnd));
    pos = nameEnd + extraLen + commentLen;

    const hostOs = verMade >> 8;
    const unixMode = (hostOs === 3 || hostOs === 19) ? (extAttrs >>> 16) & 0o170000 : 0;
    if (unixMode === 0o120000) throw new Error(`Symlink entry forbidden: "${name}"`);
    if ((extAttrs & 0x0400) !== 0) throw new Error(`Reparse-point/symlink entry forbidden: "${name}"`);
    if (name.endsWith('/')) continue;

    const pathErr = validatePackPath(name);
    if (pathErr) throw new Error(pathErr);
    if (files.has(name)) throw new Error(`Duplicate ZIP entry "${name}"`);
    const lower = name.toLowerCase();
    if (seenLower.has(lower)) throw new Error(`Case collision: "${name}" vs "${seenLower.get(lower)}"`);
    seenLower.set(lower, name);

    if (uncompSize > LIMITS.maxSingleFileBytes) throw new Error(`Entry "${name}" exceeds per-file size limit`);
    if (expanded + uncompSize > LIMITS.maxTotalExpandedBytes) throw new Error('Archive exceeds total expanded size limit');
    if (compSize > 0 && uncompSize > 1024 * 1024 && uncompSize / compSize > LIMITS.maxCompressionRatio) {
      throw new Error(`Compression bomb threshold exceeded on "${name}"`);
    }
    if (localOffset + 30 > cdOffset || buf.readUInt32LE(localOffset) !== 0x04034b50) {
      throw new Error(`Corrupt local header for "${name}"`);
    }
    const dataStart = localOffset + 30 + buf.readUInt16LE(localOffset + 26) + buf.readUInt16LE(localOffset + 28);
    if (dataStart + compSize > cdOffset) throw new Error(`Truncated payload for "${name}"`);
    const payload = buf.subarray(dataStart, dataStart + compSize);
    const inflated = method === 0
      ? Buffer.from(payload)
      : method === 8
        ? zlib.inflateRawSync(payload, { maxOutputLength: LIMITS.maxSingleFileBytes })
        : (() => { throw new Error(`Unsupported ZIP compression method ${method}`); })();
    if (inflated.length !== uncompSize) throw new Error(`Inflated length mismatch for "${name}"`);
    if ((zlib.crc32(inflated) >>> 0) !== crc) throw new Error(`CRC-32 mismatch for "${name}"`);
    expanded += inflated.length;
    if (expanded > LIMITS.maxTotalExpandedBytes) throw new Error('Actual expanded size exceeds limit');
    files.set(name, inflated);
  }
  return files;
}

function parseSums(text) {
  const out = new Map();
  for (const line of String(text).split(/\r?\n/)) {
    const m = /^([0-9a-f]{64})\s+\*?(.+?)\s*$/i.exec(line.trim());
    if (m) out.set(m[2], m[1].toLowerCase());
  }
  return out;
}

function writeFileAtomic(dest, bytes) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const tmp = `${dest}.partial-${process.pid}-${crypto.randomBytes(4).toString('hex')}`;
  try {
    fs.writeFileSync(tmp, bytes);
    fs.renameSync(tmp, dest);
  } catch (err) {
    fs.rmSync(tmp, { force: true });
    throw err;
  }
}

function findCachedPack(dirs, tag, runtimeId, archiveFile) {
  assertSafeSegment(tag, 'lock tag');
  assertSafeSegment(runtimeId, 'runtimeId');
  assertSafeSegment(archiveFile, 'archiveFile');
  for (const dir of dirs) {
    if (!dir) continue;
    for (const base of [path.join(dir, tag), path.join(dir, runtimeId), dir]) {
      const candidate = assertInsideRoot(dir, path.join(base, archiveFile), 'cached archive');
      if (fs.existsSync(candidate) && !fs.lstatSync(candidate).isSymbolicLink() && fs.statSync(candidate).isFile()) {
        const readOpt = (name) => {
          const f = assertInsideRoot(dir, path.join(base, name), name);
          return fs.existsSync(f) && !fs.lstatSync(f).isSymbolicLink() && fs.statSync(f).isFile()
            ? fs.readFileSync(f)
            : null;
        };
        return {
          archiveBytes: fs.readFileSync(candidate),
          sumsBytes: readOpt('SHA256SUMS'),
          sigBytes: readOpt('runtime-manifest.sig'),
        };
      }
    }
  }
  return null;
}

export function verifyAndUnpackLockedPack({
  runtimeId,
  lockEntry,
  archiveBytes,
  signatureEnvelope = null,
  sumsBytes = null,
  trustedKeys = [],
  revokedKeyIds = [],
  requireSignature = true,
}) {
  if (!ALLOWLISTED_RUNTIMES.has(runtimeId)) {
    throw new Error(`Runtime "${runtimeId}" is not in the host allowlist`);
  }
  if (!HEX64_RE.test(String(lockEntry.archiveSha256 ?? '')) || !HEX64_RE.test(String(lockEntry.manifestSha256 ?? ''))) {
    throw new Error(`${runtimeId}: lock entry missing valid 64-hex archiveSha256 or manifestSha256`);
  }
  if (typeof lockEntry.archiveBytes === 'number' && Number.isFinite(lockEntry.archiveBytes) && archiveBytes.length !== lockEntry.archiveBytes) {
    throw new Error(`${runtimeId}: archive byte length mismatch (lock=${lockEntry.archiveBytes}, actual=${archiveBytes.length})`);
  }
  const actualArchiveSha = sha256Hex(archiveBytes);
  if (actualArchiveSha !== lockEntry.archiveSha256.toLowerCase()) {
    throw new Error(`${runtimeId}: archive SHA-256 mismatch (lock=${lockEntry.archiveSha256}, actual=${actualArchiveSha})`);
  }
  if (lockEntry.sumsSha256 && !sumsBytes) {
    throw new Error(`${runtimeId}: SHA256SUMS is pinned in lockfile but missing`);
  }
  if (sumsBytes) {
    if (lockEntry.sumsSha256 && sha256Hex(sumsBytes) !== lockEntry.sumsSha256.toLowerCase()) {
      throw new Error(`${runtimeId}: SHA256SUMS digest mismatch against lockfile`);
    }
    const sums = parseSums(sumsBytes);
    if (sums.get(lockEntry.archiveFile) !== actualArchiveSha) {
      throw new Error(`${runtimeId}: SHA256SUMS entry for ${lockEntry.archiveFile} does not match archive`);
    }
  }

  const files = extractZipSafely(archiveBytes);
  for (const [rel, buf] of files) {
    for (const pat of FORBIDDEN_PATTERNS) {
      if (pat.test(rel)) throw new Error(`${runtimeId}: forbidden file in archive: "${rel}"`);
    }
    if (/\.(?:js|mjs|css|json|txt|ts)$/i.test(rel) && buf.length <= 8 * 1024 * 1024) {
      const txt = buf.toString('utf8');
      for (const sec of SECRET_PATTERNS) {
        if (sec.test(txt)) throw new Error(`${runtimeId}: potential secret detected in "${rel}"`);
      }
    }
  }

  const manifestBytes = files.get('runtime-manifest.json');
  if (!manifestBytes) throw new Error(`${runtimeId}: archive missing runtime-manifest.json`);
  const actualManifestSha = sha256Hex(manifestBytes);
  if (actualManifestSha !== lockEntry.manifestSha256.toLowerCase()) {
    throw new Error(`${runtimeId}: runtime-manifest.json SHA-256 mismatch (lock=${lockEntry.manifestSha256}, actual=${actualManifestSha})`);
  }

  if (signatureEnvelope) {
    if (lockEntry.signatureKeyId !== undefined && signatureEnvelope.keyId !== lockEntry.signatureKeyId) {
      throw new Error(`${runtimeId}: runtime-manifest.sig signing key does not match lock signatureKeyId`);
    }
    const sigRes = verifyDetachedEd25519(manifestBytes, signatureEnvelope, trustedKeys, revokedKeyIds);
    if (!sigRes.valid) throw new Error(`${runtimeId}: runtime-manifest.sig invalid: ${sigRes.reason}`);
  } else if (requireSignature || lockEntry.signatureKeyId !== undefined) {
    throw new Error(`${runtimeId}: runtime-manifest.sig required but missing`);
  }

  const manifest = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes));
  if (manifest.manifestSchemaVersion !== 1) throw new Error(`${runtimeId}: unsupported manifestSchemaVersion`);
  if (manifest.runtimeId !== runtimeId) throw new Error(`${runtimeId}: manifest runtimeId mismatch (${manifest.runtimeId})`);
  if (manifest.runtimeVersion !== lockEntry.version) {
    throw new Error(`${runtimeId}: manifest version ${manifest.runtimeVersion} != lock ${lockEntry.version}`);
  }
  if (lockEntry.licenseVersion !== undefined && manifest.licenseVersion !== lockEntry.licenseVersion) {
    throw new Error(`${runtimeId}: signed manifest licenseVersion does not match lock licenseVersion`);
  }
  if (manifest.adapterApiVersion !== lockEntry.adapterApiVersion || manifest.adapterApiVersion !== 1) {
    throw new Error(`${runtimeId}: adapterApiVersion mismatch (${manifest.adapterApiVersion})`);
  }
  if (manifest.license !== PROPRIETARY_LICENSE) {
    throw new Error(`${runtimeId}: manifest license must be ${PROPRIETARY_LICENSE}`);
  }
  if (manifest.licensing?.sourceAvailable !== false || manifest.licensing?.commercialLicenseRequired !== true) {
    throw new Error(`${runtimeId}: manifest licensing policy is incomplete`);
  }
  if (runtimeId === 'zipp-ios' && manifest.experimental !== true) {
    throw new Error('zipp-ios manifest must declare experimental=true');
  }
  if (!Array.isArray(manifest.capabilities?.defaultGranted) || manifest.capabilities.defaultGranted.length !== 0) {
    throw new Error(`${runtimeId}: manifest must declare empty defaultGranted capabilities`);
  }

  const listed = new Set();
  for (const item of manifest.files ?? []) {
    if (item.path === 'runtime-manifest.json' || item.path === 'runtime-manifest.sig') {
      throw new Error(`${runtimeId}: self-referential hash for ${item.path}`);
    }
    const content = files.get(item.path);
    if (!content) throw new Error(`${runtimeId}: missing inventoried file "${item.path}"`);
    if (content.length !== item.bytes) throw new Error(`${runtimeId}: byte length mismatch for "${item.path}"`);
    if (sha256Hex(content) !== item.sha256) throw new Error(`${runtimeId}: SHA-256 mismatch for "${item.path}"`);
    listed.add(item.path);
  }
  for (const rel of files.keys()) {
    if (rel === 'runtime-manifest.json') continue;
    if (!listed.has(rel)) throw new Error(`${runtimeId}: unexpected unlisted file "${rel}"`);
  }
  if (!listed.has('LICENSE.txt') || !listed.has('THIRD-PARTY-NOTICES.txt') || !listed.has(manifest.entry)) {
    throw new Error(`${runtimeId}: archive missing required LICENSE.txt, THIRD-PARTY-NOTICES.txt, or entry module`);
  }
  const actualLicenseSha256 = sha256Hex(files.get('LICENSE.txt'));
  if (manifest.licenseSha256 !== undefined && manifest.licenseSha256 !== actualLicenseSha256) {
    throw new Error(`${runtimeId}: manifest.licenseSha256 mismatch`);
  }
  if (lockEntry.licenseSha256 && String(lockEntry.licenseSha256).toLowerCase() !== actualLicenseSha256) {
    throw new Error(`${runtimeId}: LICENSE.txt SHA-256 mismatch against lockfile`);
  }

  return { files, manifest, archiveSha256: actualArchiveSha, manifestSha256: actualManifestSha, licenseSha256: actualLicenseSha256 };
}

/**
 * Find the container runtime directory prefix inside an extracted SoftN hosted runtime
 * (e.g. `assets/container-runtime/0123456789ab/`), or `null` if the archive has none.
 */
export function findContainerRuntimePrefix(softnDir) {
  const manifestPath = path.join(softnDir, 'runtime-manifest.json');
  if (!fs.existsSync(manifestPath)) return null;
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  for (const key of Object.keys(manifest.files ?? {})) {
    const m = /^(assets\/container-runtime\/[A-Za-z0-9._-]+\/)/.exec(key);
    if (m) return m[1];
  }
  return null;
}

/**
 * Download (or read from local cache), cryptographically verify, and embed all enabled
 * ZIPP runtime extension packs into `<softnDir>/<containerRuntimePrefix>/extensions/`.
 */
export async function embedSoftnExtensions(
  softnDir,
  {
    lockPath = DEFAULT_LOCK_PATH,
    cacheDirs = [],
    downloadCacheDir = DEFAULT_CACHE_DIR,
    offlineOnly = false,
    log = console.log,
  } = {},
) {
  const runtimePrefix = findContainerRuntimePrefix(softnDir);
  if (!runtimePrefix) return null;

  const lockBytes = fs.readFileSync(lockPath);
  const lock = JSON.parse(lockBytes.toString('utf8'));
  if (lock.lockVersion !== 1) throw new Error(`Unsupported extensions lockVersion ${lock.lockVersion}`);
  if (lock.registry?.repository !== PINNED_EXTENSION_REPO_URL) {
    throw new Error(`Lockfile registry.repository must be ${PINNED_EXTENSION_REPO_URL}`);
  }

  const trustedKeys = Array.isArray(lock.trustedKeys) ? lock.trustedKeys : [];
  const revokedKeyIds = Array.isArray(lock.revokedKeyIds) ? lock.revokedKeyIds : [];
  const enforceSig = trustedKeys.some((k) => k?.status === 'active' && k?.publicKeyBase64Url);

  const selectedIds = [];
  for (const [id, entry] of Object.entries(lock.runtimes ?? {})) {
    if (!ALLOWLISTED_RUNTIMES.has(id)) throw new Error(`Non-allowlisted runtime "${id}" in lockfile`);
    if (entry?.enabled !== false) selectedIds.push(id);
  }
  if (!selectedIds.length) return null;

  const searchDirs = [
    ...cacheDirs.filter(Boolean).map((d) => path.resolve(d)),
    path.resolve(downloadCacheDir),
  ];

  const outDir = assertInsideRoot(softnDir, path.join(softnDir, ...runtimePrefix.split('/').filter(Boolean), 'extensions'), 'extensions dir');
  fs.mkdirSync(outDir, { recursive: true });

  const staged = [];
  let totalFiles = 0;
  let totalBytes = 0;
  let sampleLicenseBytes = null;

  for (const runtimeId of selectedIds) {
    const entry = lock.runtimes[runtimeId];
    assertSafeSegment(entry.tag, `${runtimeId}.tag`);
    assertSafeSegment(entry.version, `${runtimeId}.version`);
    assertSafeSegment(entry.archiveFile, `${runtimeId}.archiveFile`);

    const cached = findCachedPack(searchDirs, entry.tag, runtimeId, entry.archiveFile);
    let archiveBytes = cached?.archiveBytes ?? null;
    let sumsBytes = cached?.sumsBytes ?? null;
    let sigBytes = cached?.sigBytes ?? null;
    let downloadedFromRemote = false;

    if (!archiveBytes) {
      if (offlineOnly) {
        throw new Error(`${runtimeId}: ${entry.archiveFile} not found in offline cache dir(s): ${searchDirs.join(', ')}`);
      }
      log(`fetching ${runtimeId} ${entry.version} (${entry.archiveFile}) from ${PINNED_EXTENSION_REPO} ...`);
      archiveBytes = Buffer.from(await downloadReleaseFile({ repository: PINNED_EXTENSION_REPO, tag: entry.tag, name: entry.archiveFile }));
      downloadedFromRemote = true;
    }
    if (!offlineOnly) {
      if (!sumsBytes && entry.sumsSha256) {
        sumsBytes = Buffer.from(await downloadReleaseFile({ repository: PINNED_EXTENSION_REPO, tag: entry.tag, name: 'SHA256SUMS' }));
        downloadedFromRemote = true;
      }
      if (!sigBytes && enforceSig) {
        sigBytes = Buffer.from(await downloadReleaseFile({ repository: PINNED_EXTENSION_REPO, tag: entry.tag, name: 'runtime-manifest.sig' }));
        downloadedFromRemote = true;
      }
    }

    let signatureEnvelope = null;
    if (sigBytes) {
      try {
        signatureEnvelope = JSON.parse(Buffer.from(sigBytes).toString('utf8'));
      } catch (err) {
        throw new Error(`${runtimeId}: malformed runtime-manifest.sig JSON (${err instanceof Error ? err.message : String(err)})`);
      }
    }

    const verified = verifyAndUnpackLockedPack({
      runtimeId,
      lockEntry: entry,
      archiveBytes: Buffer.from(archiveBytes),
      signatureEnvelope,
      sumsBytes: sumsBytes ? Buffer.from(sumsBytes) : null,
      trustedKeys,
      revokedKeyIds,
      requireSignature: enforceSig,
    });

    if (downloadedFromRemote) {
      const tagCache = assertInsideRoot(downloadCacheDir, path.join(downloadCacheDir, entry.tag), 'tag cache');
      writeFileAtomic(assertInsideRoot(tagCache, path.join(tagCache, entry.archiveFile), 'cached archive'), archiveBytes);
      if (sumsBytes) writeFileAtomic(path.join(tagCache, 'SHA256SUMS'), sumsBytes);
      if (sigBytes) writeFileAtomic(path.join(tagCache, 'runtime-manifest.sig'), sigBytes);
    }

    assertSafeSegment(verified.manifest.runtimeVersion, `${runtimeId}.manifest.runtimeVersion`);
    const prefix = `${runtimeId}/${verified.manifest.runtimeVersion}/`;
    for (const [rel, buf] of verified.files) {
      const dest = assertInsideRoot(outDir, path.join(outDir, ...`${prefix}${rel}`.split('/')), `${runtimeId}/${rel}`);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, buf);
      totalFiles += 1;
      totalBytes += buf.byteLength;
    }
    if (!sampleLicenseBytes && verified.files.has('LICENSE.txt')) {
      sampleLicenseBytes = verified.files.get('LICENSE.txt');
    }

    staged.push({
      runtimeId,
      displayName: verified.manifest.displayName,
      version: verified.manifest.runtimeVersion,
      adapterApiVersion: verified.manifest.adapterApiVersion,
      tag: entry.tag,
      basePath: prefix,
      entry: verified.manifest.entry,
      manifestPath: `${prefix}runtime-manifest.json`,
      licensePath: `${prefix}LICENSE.txt`,
      noticesPath: `${prefix}THIRD-PARTY-NOTICES.txt`,
      archiveSha256: verified.archiveSha256,
      manifestSha256: verified.manifestSha256,
      signed: Boolean(signatureEnvelope),
      experimental: verified.manifest.experimental === true,
      experimentalNotice: verified.manifest.experimentalNotice ?? null,
      executionModel: verified.manifest.executionModel ?? 'dedicated-worker',
      formats: verified.manifest.supportedInputKinds,
      optionalModules: verified.manifest.optionalModules ? Object.keys(verified.manifest.optionalModules).sort() : [],
      capabilities: verified.manifest.capabilities,
      resourceDefaults: verified.manifest.resourceDefaults,
      sizes: verified.manifest.sizes ?? {},
      license: verified.manifest.license,
      ...(typeof verified.manifest.licenseVersion === 'string'
        ? { licenseVersion: verified.manifest.licenseVersion }
        : {}),
      licenseSha256: verified.licenseSha256,
      licensing: verified.manifest.licensing,
    });
  }

  if (sampleLicenseBytes) {
    const licDest = path.join(outDir, 'LICENSE-RUNTIMES.txt');
    fs.writeFileSync(licDest, sampleLicenseBytes);
    totalFiles += 1;
    totalBytes += sampleLicenseBytes.byteLength;
  }

  const catalogue = {
    catalogueSchemaVersion: 1,
    generatedAt: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
    repository: PINNED_EXTENSION_REPO_URL,
    license: PROPRIETARY_LICENSE,
    runtimes: Object.fromEntries(staged.map((s) => [s.runtimeId, s])),
  };
  const catBytes = Buffer.from(`${JSON.stringify(catalogue, null, 2)}\n`, 'utf8');
  fs.writeFileSync(path.join(outDir, 'catalogue.json'), catBytes);
  totalFiles += 1;
  totalBytes += catBytes.byteLength;

  return {
    profile: 'extended',
    path: `${runtimePrefix}extensions/`,
    count: staged.length,
    files: totalFiles,
    bytes: totalBytes,
    lock_sha256: sha256Hex(lockBytes),
    catalogue_sha256: sha256Hex(catBytes),
    runtimes: Object.fromEntries(
      staged.map((s) => [
        s.runtimeId,
        { version: s.version, tag: s.tag, archive_sha256: s.archiveSha256, manifest_sha256: s.manifestSha256, signed: s.signed, experimental: s.experimental },
      ]),
    ),
  };
}

/** Remove any embedded proprietary extensions folder from `softnDir` (returns to pure Apache-2.0 core). */
export function removeEmbeddedExtensions(softnDir) {
  const runtimePrefix = findContainerRuntimePrefix(softnDir);
  if (!runtimePrefix) return;
  const extDir = assertInsideRoot(softnDir, path.join(softnDir, ...runtimePrefix.split('/').filter(Boolean), 'extensions'), 'extensions dir');
  fs.rmSync(extDir, { recursive: true, force: true });
}

/** Whether `softnDir` already has the exact pinned extensions embedded (or needs none if core-only). */
export function extensionsCurrent(softnDir, { lockPath = DEFAULT_LOCK_PATH, coreOnly = false } = {}) {
  const runtimePrefix = findContainerRuntimePrefix(softnDir);
  if (!runtimePrefix) return true;
  const extDir = path.join(softnDir, ...runtimePrefix.split('/').filter(Boolean), 'extensions');
  const catPath = path.join(extDir, 'catalogue.json');
  if (coreOnly) return !fs.existsSync(extDir);
  if (!fs.existsSync(catPath)) return false;
  try {
    // Reverify even identical archives if the approved signer or licence has changed.
    const stamp = JSON.parse(fs.readFileSync(path.join(softnDir, 'SOURCE.json'), 'utf8')).extensions;
    const lockBytes = fs.readFileSync(lockPath);
    const catBytes = fs.readFileSync(catPath);
    if (stamp?.lock_sha256 !== sha256Hex(lockBytes) || stamp.catalogue_sha256 !== sha256Hex(catBytes)) return false;
    const lock = JSON.parse(lockBytes.toString('utf8'));
    const cat = JSON.parse(catBytes.toString('utf8'));
    const expected = Object.entries(lock.runtimes ?? {}).filter(([, e]) => e?.enabled !== false);
    const actualKeys = Object.keys(cat.runtimes ?? {});
    if (actualKeys.length !== expected.length) return false;
    for (const [id, entry] of expected) {
      const staged = cat.runtimes?.[id];
      if (!staged) return false;
      if (staged.version !== entry.version) return false;
      if (String(staged.archiveSha256 ?? '').toLowerCase() !== String(entry.archiveSha256 ?? '').toLowerCase()) return false;
      if (String(staged.manifestSha256 ?? '').toLowerCase() !== String(entry.manifestSha256 ?? '').toLowerCase()) return false;
      const manifestFile = path.join(extDir, ...staged.manifestPath.split('/'));
      if (!fs.existsSync(manifestFile)) return false;
      if (sha256Hex(fs.readFileSync(manifestFile)) !== String(entry.manifestSha256).toLowerCase()) return false;
    }
    return true;
  } catch {
    return false;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const softnDir = path.join(APP_ROOT, 'public', 'softn');
  const cacheDirs = process.env.SOFTN_EXTENSIONS_DIR ? [process.env.SOFTN_EXTENSIONS_DIR] : [];
  const offlineOnly = process.argv.includes('--offline');
  embedSoftnExtensions(softnDir, { cacheDirs, offlineOnly })
    .then((summary) => {
      if (!summary) {
        console.log('fetch-softn-extensions: no container runtime directory found in public/softn/ (run npm run fetch:softn first)');
        return;
      }
      console.log(`embedded ${summary.count} signed ZIPP runtime extensions into public/softn/${summary.path} (${summary.files} files, ${(summary.bytes / 1e6).toFixed(1)} MB)`);
    })
    .catch((err) => {
      console.error(`fetch-softn-extensions: ${err.message}`);
      process.exit(1);
    });
}
