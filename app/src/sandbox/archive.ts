/**
 * Archives for the sandbox shell's zip, unzip, tar, gzip and gunzip: the
 * page does the (de)compression with fflate, over the project's files, and
 * answers the guest's `fs.archive` host call. Paths never leave the project
 * (the VFS normalises every one), and unpacking is checked against the
 * import limits before anything is inflated.
 */
import { Gunzip, gzipSync, strFromU8, strToU8, zipSync } from 'fflate';
import { unzipChecked } from '../vfs/transfer';
import { normalizePath, type Vfs } from '../vfs/vfs';

const MAX_INFLATED_BYTES = 512 << 20;

/**
 * Streaming gzip decompression that aborts immediately once cumulative inflated
 * bytes exceed `maxBytes` (preventing gzip bombs from exhausting memory).
 */
export function gunzipChecked(bytes: Uint8Array, maxBytes = MAX_INFLATED_BYTES): Uint8Array {
  const limitLabel = maxBytes % (1 << 20) === 0 ? `${maxBytes >> 20} MB` : `${maxBytes} bytes`;
  const chunks: Uint8Array[] = [];
  let total = 0;
  const gz = new Gunzip((chunk) => {
    total += chunk.byteLength;
    if (total > maxBytes) throw new Error(`the file unpacks to more than ${limitLabel}`);
    chunks.push(chunk.slice());
  });
  const STEP = 16 * 1024;
  if (bytes.byteLength === 0) {
    gz.push(bytes, true);
  } else {
    for (let offset = 0; offset < bytes.byteLength; offset += STEP) {
      const end = Math.min(offset + STEP, bytes.byteLength);
      gz.push(bytes.subarray(offset, end), end >= bytes.byteLength);
    }
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.byteLength;
  }
  return out;
}

export interface ArchiveRequest {
  op: 'zip' | 'unzip' | 'tar' | 'untar' | 'gzip' | 'gunzip';
  /** The archive (or the file to compress), absolute in the project. */
  file: string;
  /** zip and tar: what to pack, relative to `base` (a folder in the project). */
  paths?: string[];
  base?: string;
  /** unzip and untar: where to unpack. */
  dest?: string;
  /** unzip, untar: only list; unzip: only these entries. */
  list?: boolean;
  only?: string[];
  /** unzip, untar, gzip, gunzip: false leaves a file that is there already as it is. */
  overwrite?: boolean;
  /** zip, tar, untar: patterns (regular expressions) of the names to leave out. */
  exclude?: string[];
  /** untar: how many leading folders to take off each name (tar --strip-components). */
  strip?: number;
  /** tar: gzip it too (tar -z), or detect on untar. */
  gzip?: boolean;
  /** gzip/gunzip: keep the input. */
  keep?: boolean;
  /** gzip/gunzip: the result as text (to stdout), nothing written. */
  stdout?: boolean;
  /** zip, tar: follow folders (always, here). */
  recursive?: boolean;
}

export interface ArchiveResult {
  files: Array<{ path: string; size: number }>;
  /** gzip/gunzip -c: the result as base64. */
  data?: string;
  skipped?: string[];
  /** unzip, untar: names that were asked for and are not in the archive. */
  missing?: string[];
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

type Entries = Array<[string, Uint8Array]>;

/** The entries that no pattern of `exclude` fits. */
function without(entries: Entries, exclude: string[] = []): Entries {
  const res = exclude.map((source) => new RegExp(source, 's'));
  return res.length ? entries.filter(([name]) => !res.some((re) => re.test(name.replace(/\/$/, '')))) : entries;
}

/** The files under `paths` (each a file or folder, relative to `base`), keyed as given; not the archive being made. */
function collect(vfs: Vfs, base: string, paths: string[], archiveFile: string): Entries {
  const out: Entries = [];
  const self = normalizePath(archiveFile);
  for (const raw of paths) {
    const rel = raw.replace(/\/+$/, '');
    const abs = `/${normalizePath(`${base}/${rel}`)}`;
    const st = vfs.stat(abs);
    if (!st) throw new Error(`${raw}: No such file or directory`);
    if (st.type === 'file') {
      if (normalizePath(abs) !== self) out.push([normalizePath(rel), vfs.readBytes(abs)]);
      continue;
    }
    const prefix = normalizePath(rel);
    // (the folder itself too: an empty one would be lost)
    if (prefix) out.push([`${prefix}/`, new Uint8Array(0)]);
    for (const e of vfs.walk(abs, { includeIgnored: true }).entries) {
      const inside = e.path.slice(normalizePath(abs).length).replace(/^\//, '');
      const key = prefix ? `${prefix}/${inside}` : inside;
      if (e.path === self) continue;
      if (e.type === 'file') out.push([key, vfs.readBytes(`/${e.path}`)]);
      else out.push([`${key}/`, new Uint8Array(0)]);
    }
  }
  return out;
}

/* ---------- tar (ustar) ---------- */

function tarPack(entries: Array<[string, Uint8Array]>): Uint8Array {
  const blocks: Uint8Array[] = [];
  const now = Math.floor(Date.now() / 1000);
  for (const [name, data] of entries) {
    const dir = name.endsWith('/');
    const header = new Uint8Array(512);
    const put = (text: string, at: number, len: number) => header.set(strToU8(text).subarray(0, len), at);
    let path = name;
    let prefix = '';
    if (strToU8(path).byteLength > 100) {
      const cut = path.lastIndexOf('/', Math.min(155, path.length - 1));
      if (cut <= 0 || path.length - cut - 1 > 100) {
        throw new Error(`tar path is too long for ustar header: ${name}`);
      }
      prefix = path.slice(0, cut);
      path = path.slice(cut + 1);
      if (strToU8(prefix).byteLength > 155 || strToU8(path).byteLength > 100) {
        throw new Error(`tar path is too long for ustar header: ${name}`);
      }
    }
    put(path, 0, 100);
    put(dir ? '0000755\0' : '0000644\0', 100, 8);
    put('0001750\0', 108, 8);
    put('0001750\0', 116, 8);
    put(`${(dir ? 0 : data.byteLength).toString(8).padStart(11, '0')}\0`, 124, 12);
    put(`${now.toString(8).padStart(11, '0')}\0`, 136, 12);
    put('        ', 148, 8);
    header[156] = dir ? 53 : 48;
    put('ustar\0', 257, 6);
    put('00', 263, 2);
    put('sandbox', 265, 32);
    put('sandbox', 297, 32);
    put(prefix, 345, 155);
    let sum = 0;
    for (const b of header) sum += b;
    put(`${sum.toString(8).padStart(6, '0')}\0 `, 148, 8);
    blocks.push(header);
    if (!dir) {
      blocks.push(data);
      const pad = (512 - (data.byteLength % 512)) % 512;
      if (pad) blocks.push(new Uint8Array(pad));
    }
  }
  blocks.push(new Uint8Array(1024));
  const total = blocks.reduce((n, b) => n + b.byteLength, 0);
  const out = new Uint8Array(total);
  let at = 0;
  for (const b of blocks) {
    out.set(b, at);
    at += b.byteLength;
  }
  return out;
}

function tarUnpack(bytes: Uint8Array): Array<[string, Uint8Array]> {
  const out: Array<[string, Uint8Array]> = [];
  const text = (at: number, len: number) => strFromU8(bytes.subarray(at, at + len)).replace(/\0.*$/s, '');
  let at = 0;
  let longName: string | null = null;
  let total = 0;
  while (at + 512 <= bytes.byteLength) {
    const name = text(at, 100);
    if (!name && bytes[at] === 0) break;
    const size = parseInt(text(at + 124, 12).trim() || '0', 8);
    if (!Number.isFinite(size) || size < 0 || at + 512 + size > bytes.byteLength) {
      throw new Error('corrupt tar archive: invalid entry size');
    }
    const type = String.fromCharCode(bytes[at + 156] || 48);
    const prefix = text(at + 345, 155);
    const data = bytes.subarray(at + 512, at + 512 + size);
    total += size;
    if (total > 512 << 20) throw new Error('the archive unpacks to more than 512 MB');
    let full = longName ?? (prefix ? `${prefix}/${name}` : name);
    longName = null;
    if (type === 'L') longName = strFromU8(data).replace(/\0.*$/s, '');
    else if (type === '5') out.push([full.endsWith('/') ? full : `${full}/`, new Uint8Array(0)]);
    else if (type === '0' || type === '\0' || type === '7') out.push([full, data.slice()]);
    full = '';
    at += 512 + Math.ceil(size / 512) * 512;
  }
  return out;
}

function safe(path: string): string | null {
  const clean = path.replace(/\\/g, '/').replace(/^(?:\.\/)+/, '');
  if (!clean || clean.split('/').includes('..') || clean.startsWith('/')) return null;
  return clean;
}

function extract(vfs: Vfs, entries: Entries, dest: string, overwrite: boolean, only: string[] = [], strip = 0): ArchiveResult {
  const files: ArchiveResult['files'] = [];
  const skipped: string[] = [];
  const wanted = only.map((o) => o.replace(/^(?:\.\/)+|\/+$/g, ''));
  const found = new Set<string>();
  for (const [raw, data] of entries) {
    const full = safe(raw);
    if (!full) {
      skipped.push(raw);
      continue;
    }
    if (wanted.length) {
      const asked = wanted.filter((o) => full === o || full.startsWith(`${o}/`));
      if (!asked.length) continue;
      for (const o of asked) found.add(o);
    }
    const name = strip ? full.split('/').slice(strip).join('/') : full;
    if (!name) continue;
    const target = `/${normalizePath(`${dest}/${name}`)}`;
    if (name.endsWith('/')) {
      vfs.mkdir(target, true);
      continue;
    }
    if (!overwrite && vfs.exists(target)) {
      skipped.push(name);
      continue;
    }
    vfs.writeFile(target, data, { parents: true });
    files.push({ path: target, size: data.byteLength });
  }
  const missing = only.filter((_, i) => !found.has(wanted[i]));
  return missing.length ? { files, skipped, missing } : { files, skipped };
}

export function archive(vfs: Vfs, req: ArchiveRequest): ArchiveResult {
  const base = req.base ?? '/';
  switch (req.op) {
    case 'zip': {
      const entries = without(collect(vfs, base, req.paths ?? [], req.file), req.exclude);
      // (an archive that is there already keeps what it holds, as zip does)
      const tree: Record<string, Uint8Array> = vfs.exists(req.file) ? unzipChecked(vfs.readBytes(req.file)) : {};
      for (const [name, data] of entries) tree[name] = data;
      vfs.writeFile(req.file, zipSync(tree, { level: 6 }), { parents: true });
      return { files: entries.filter(([n]) => !n.endsWith('/')).map(([path, data]) => ({ path, size: data.byteLength })) };
    }
    case 'unzip': {
      const entries = Object.entries(unzipChecked(vfs.readBytes(req.file)));
      if (req.list) return { files: entries.map(([path, data]) => ({ path, size: data.byteLength })) };
      return extract(vfs, entries, req.dest ?? base, req.overwrite !== false, req.only);
    }
    case 'tar': {
      const entries = without(collect(vfs, base, req.paths ?? [], req.file), req.exclude);
      const tar = tarPack(entries);
      vfs.writeFile(req.file, req.gzip ? gzipSync(tar) : tar, { parents: true });
      return { files: entries.map(([path, data]) => ({ path, size: data.byteLength })) };
    }
    case 'untar': {
      let bytes = vfs.readBytes(req.file);
      if (req.gzip || (bytes[0] === 0x1f && bytes[1] === 0x8b)) bytes = gunzipChecked(bytes);
      const entries = without(tarUnpack(bytes), req.exclude);
      if (req.list) return { files: entries.map(([path, data]) => ({ path, size: data.byteLength })) };
      return extract(vfs, entries, req.dest ?? base, req.overwrite !== false, req.only, req.strip);
    }
    case 'gzip': {
      const data = gzipSync(vfs.readBytes(req.file), { level: 6, filename: req.file.split('/').pop() });
      if (req.stdout) return { files: [], data: bytesToBase64(data) };
      const target = `${req.file}.gz`;
      if (vfs.exists(target) && req.overwrite === false) throw new Error(`${target} already exists`);
      vfs.writeFile(target, data);
      if (!req.keep) vfs.remove(req.file);
      return { files: [{ path: target, size: data.byteLength }] };
    }
    case 'gunzip': {
      const data = gunzipChecked(vfs.readBytes(req.file));
      if (req.stdout) return { files: [], data: bytesToBase64(data) };
      const target = req.file.replace(/\.(gz|tgz|z)$/i, (m) => (m.toLowerCase() === '.tgz' ? '.tar' : ''));
      if (target === req.file) throw new Error(`${req.file}: unknown suffix -- ignored`);
      if (vfs.exists(target) && req.overwrite === false) throw new Error(`${target} already exists`);
      vfs.writeFile(target, data);
      if (!req.keep) vfs.remove(req.file);
      return { files: [{ path: target, size: data.byteLength }] };
    }
    default:
      throw new Error(`unknown archive operation ${(req as { op: string }).op}`);
  }
}
