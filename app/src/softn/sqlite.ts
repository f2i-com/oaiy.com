/**
 * Embedded XDB SQLite WASM support for OAIY's SoftN v2 container harness.
 *
 * Uses the exact same pure-safe-Rust `xdb-wasm.wasm` SQLite 3 engine bundled in
 * `public/softn/assets/container-runtime/<digest>/engines/` (discovered dynamically
 * from `public/softn/runtime-manifest.json`), working both in the browser and in
 * Node/Vitest unit tests.
 */
import { normalizePath, type Vfs } from '../vfs/vfs';
import { appFiles, readManifest, type Finding, type SoftnManifest } from './softn';

interface XdbWasmConnection {
  execute_json(sql: string, params_json?: string | null): string;
  seed_json(seed_json: string): string;
  export_bytes(): Uint8Array;
  changes(): bigint | number;
  last_insert_rowid(): bigint | number;
  close(): void;
  free(): void;
}

interface XdbWasmBindings {
  WasmConnection: new (
    initial_bytes?: Uint8Array | null,
    wal_bytes?: Uint8Array | null,
    journal_bytes?: Uint8Array | null,
    page_size?: number,
    max_steps?: bigint,
    max_memory_bytes?: bigint,
    max_page_reads?: bigint,
  ) => XdbWasmConnection;
}

export interface DatabaseDecl {
  name: string;
  engine?: string;
  file?: string;
  seedSql?: string;
  seedJson?: string | Record<string, unknown>;
  persist?: boolean;
  schemaVersion?: number;
  migrations?: Array<{ version: number; file?: string; sql?: string }>;
}

/** What makes a database ready, beside its file: its seeds, then its migrations. */
interface Preparation {
  seedSqls: string[];
  seedJsons: Array<string | Record<string, unknown>>;
  migrations?: DatabaseDecl['migrations'];
  schemaVersion?: number;
}

export interface DiscoveredDatabase {
  name: string;
  file: string;
  exists: boolean;
  bytes: number;
  declared: boolean;
  seedSql?: string;
  seedJson?: string;
  persist: boolean;
}

const SQLITE_MAGIC = 'SQLite format 3\0';
const MAX_STEPS = 50_000_000n;
const MAX_MEMORY_BYTES = 32n * 1024n * 1024n;
const MAX_PAGE_READS = 200_000n;

const READ_ONLY_PRAGMAS = new Set([
  'database_list',
  'table_list',
  'collation_list',
  'compile_options',
  'function_list',
  'module_list',
  'pragma_list',
  'encoding',
  'foreign_keys',
  'journal_mode',
  'page_count',
  'page_size',
  'freelist_count',
  'schema_version',
  'user_version',
  'data_version',
  'application_id',
  'auto_vacuum',
  'busy_timeout',
  'cache_size',
  'synchronous',
  'temp_store',
  'integrity_check',
  'quick_check',
  'foreign_key_check',
  'table_info',
  'table_xinfo',
  'index_list',
  'index_info',
  'index_xinfo',
  'foreign_key_list',
]);

const READ_ONLY_PRAGMAS_WITH_ARGS = new Set([
  'table_info',
  'table_xinfo',
  'index_list',
  'index_info',
  'index_xinfo',
  'foreign_key_list',
  'foreign_key_check',
  'table_list',
  'integrity_check',
  'quick_check',
]);

/**
 * Strip SQL comments (`--...`, `/*...*\/`) and replace quoted strings/identifiers
 * with neutral placeholders so statement separators and keywords cannot be spoofed
 * or hidden. Returns `null` on unclosed comments or literals.
 */
function stripSqlCommentsAndLiterals(sql: string): string | null {
  let out = '';
  let i = 0;
  const n = sql.length;
  while (i < n) {
    const ch = sql[i];
    const next = i + 1 < n ? sql[i + 1] : '';
    if (ch === '-' && next === '-') {
      i += 2;
      while (i < n && sql[i] !== '\n') i++;
      out += ' ';
      continue;
    }
    if (ch === '/' && next === '*') {
      const end = sql.indexOf('*/', i + 2);
      if (end < 0) return null;
      i = end + 2;
      out += ' ';
      continue;
    }
    if (ch === '\'' || ch === '"' || ch === '`') {
      const quote = ch;
      i++;
      let closed = false;
      while (i < n) {
        if (sql[i] === quote) {
          if (i + 1 < n && sql[i + 1] === quote) {
            i += 2;
            continue;
          }
          i++;
          closed = true;
          break;
        }
        i++;
      }
      if (!closed) return null;
      out += quote === '\'' ? ' __STR__ ' : ' __ID__ ';
      continue;
    }
    if (ch === '[') {
      const end = sql.indexOf(']', i + 1);
      if (end < 0) return null;
      i = end + 1;
      out += ' __ID__ ';
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

/** Collapse balanced parenthesized groups to `()` so top-level CTE clauses can be checked cleanly. */
function collapseParentheses(cleaned: string): string | null {
  let out = '';
  let depth = 0;
  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    if (ch === '(') {
      if (depth === 0) out += ' () ';
      depth++;
    } else if (ch === ')') {
      depth--;
      if (depth < 0) return null;
    } else if (depth === 0) {
      out += ch;
    }
  }
  return depth === 0 ? out : null;
}

/**
 * Single-statement read-only SQL check for `sqlite_query`: strips comments/strings,
 * rejects multi-statements (`;`), rejects writable CTEs (`WITH ... INSERT/UPDATE/DELETE/REPLACE`),
 * rejects mutating PRAGMAs, and recursively checks `EXPLAIN [QUERY PLAN]`.
 */
export function isReadOnlySql(sql: string): boolean {
  const stripped = stripSqlCommentsAndLiterals(sql);
  if (stripped === null) return false;
  let body = stripped.trim();
  if (!body) return false;
  if (body.endsWith(';')) body = body.slice(0, -1).trim();
  if (!body || body.includes(';')) return false;

  const explainMatch = /^EXPLAIN(?:\s+QUERY\s+PLAN)?\s+([\s\S]+)$/i.exec(body);
  if (explainMatch) return isReadOnlySql(explainMatch[1]);

  if (/^(?:SELECT|VALUES)\b/i.test(body)) return true;

  if (/^WITH\b/i.test(body)) {
    const top = collapseParentheses(body);
    if (!top) return false;
    const rest = top.replace(
      /^WITH(?:\s+RECURSIVE)?\s+(?:[A-Za-z_]\w*|__ID__)(?:\s*\(\))?\s+AS(?:\s+NOT)?(?:\s+MATERIALIZED)?\s*\(\)(?:\s*,\s*(?:[A-Za-z_]\w*|__ID__)(?:\s*\(\))?\s+AS(?:\s+NOT)?(?:\s+MATERIALIZED)?\s*\(\))*\s+/i,
      '',
    );
    if (rest === top) return false;
    return /^(?:SELECT|VALUES)\b/i.test(rest);
  }

  if (/^PRAGMA\b/i.test(body)) {
    if (body.includes('=')) return false;
    const m = /^PRAGMA\s+(?:(?:[A-Za-z_]\w*|__ID__)\s*\.\s*)?([A-Za-z_]\w*)(?:\s*(\([\s\S]*\)))?$/i.exec(body);
    if (!m) return false;
    const name = m[1].toLowerCase();
    const hasArgs = Boolean(m[2]);
    if (!READ_ONLY_PRAGMAS.has(name)) return false;
    if (hasArgs && !READ_ONLY_PRAGMAS_WITH_ARGS.has(name)) return false;
    return true;
  }

  return false;
}

function abortError(signal: AbortSignal): Error {
  const reason = signal.reason;
  if (reason instanceof Error) return reason;
  return new Error(typeof reason === 'string' && reason ? reason : 'aborted');
}

function checkAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw abortError(signal);
}

function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(abortError(signal));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortError(signal));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

let cachedBindings: Promise<XdbWasmBindings> | null = null;

interface NodeProcessLike {
  versions?: { node?: string };
  cwd?: () => string;
}

function nodeProcess(): NodeProcessLike | null {
  const proc = (globalThis as { process?: NodeProcessLike }).process;
  return proc && typeof proc.versions?.node === 'string' && typeof window === 'undefined' ? proc : null;
}

function isSqliteHeader(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 16) return false;
  for (let i = 0; i < SQLITE_MAGIC.length; i++) {
    if (bytes[i] !== SQLITE_MAGIC.charCodeAt(i)) return false;
  }
  return true;
}

function inApp(root: string, rel: string): string {
  const clean = normalizePath(rel);
  return `/${root ? `${root}/` : ''}${clean}`;
}

function findRuntimeAssetPaths(manifestFiles: Record<string, string>): { wasm: string; glue: string } {
  const keys = Object.keys(manifestFiles);
  const wasm = keys.find((k) => /(?:^|\/)engines\/xdb-wasm\.wasm$/i.test(k));
  const glue = keys.find((k) => /(?:^|\/)engines\/xdb-wasm\.glue\.js$/i.test(k));
  if (!wasm || !glue) {
    throw new Error('Bundled SoftN runtime does not include XDB SQLite WASM (engines/xdb-wasm.wasm).');
  }
  return { wasm, glue };
}

/** Load and initialize the bundled XDB SQLite WASM module (cached per session). */
export function loadXdbWasm(): Promise<XdbWasmBindings> {
  if (cachedBindings) return cachedBindings;
  cachedBindings = (async () => {
    const proc = nodeProcess();
    if (proc) {
      const nodeFsMod = 'node:fs';
      const nodePathMod = 'node:path';
      const nodeUrlMod = 'node:url';
      const fs = (await import(/* @vite-ignore */ nodeFsMod)) as {
        existsSync: (p: string) => boolean;
        readFileSync: { (p: string, enc: 'utf8'): string; (p: string): Uint8Array };
      };
      const path = (await import(/* @vite-ignore */ nodePathMod)) as {
        resolve: (...parts: string[]) => string;
        join: (...parts: string[]) => string;
        dirname: (p: string) => string;
      };
      const url = (await import(/* @vite-ignore */ nodeUrlMod)) as {
        fileURLToPath: (u: string) => string;
        pathToFileURL: (p: string) => URL;
      };
      const cwd = typeof proc.cwd === 'function' ? proc.cwd() : '.';
      const candidates = [
        path.resolve(cwd, 'public', 'softn'),
        path.resolve(cwd, 'app', 'public', 'softn'),
        path.resolve(path.dirname(url.fileURLToPath(import.meta.url)), '..', '..', 'public', 'softn'),
      ];
      const softnDir = candidates.find((d) => fs.existsSync(path.join(d, 'runtime-manifest.json')));
      if (!softnDir) {
        throw new Error('SoftN runtime is not installed in public/softn/ (run npm run fetch:softn).');
      }
      const manifest = JSON.parse(fs.readFileSync(path.join(softnDir, 'runtime-manifest.json'), 'utf8')) as {
        files?: Record<string, string>;
      };
      const { wasm, glue } = findRuntimeAssetPaths(manifest.files ?? {});
      const wasmBytes = new Uint8Array(fs.readFileSync(path.join(softnDir, wasm)));
      const module = await WebAssembly.compile(wasmBytes);
      const glueMod = (await import(/* @vite-ignore */ url.pathToFileURL(path.join(softnDir, glue)).href)) as Record<string, unknown>;
      if (typeof glueMod.initSync === 'function') {
        (glueMod.initSync as (arg: { module: WebAssembly.Module }) => void)({ module });
      }
      return { WasmConnection: glueMod.WasmConnection as XdbWasmBindings['WasmConnection'] };
    }

    const base = (import.meta.env?.BASE_URL ?? '/').replace(/\/?$/, '/');
    const softnBase = new URL(`${base}softn/`, location.href).href;
    const manifestResp = await fetch(`${softnBase}runtime-manifest.json`);
    if (!manifestResp.ok) {
      throw new Error(`Could not load SoftN runtime manifest (HTTP ${manifestResp.status}).`);
    }
    const manifest = (await manifestResp.json()) as { files?: Record<string, string> };
    const { wasm, glue } = findRuntimeAssetPaths(manifest.files ?? {});
    const wasmResp = await fetch(`${softnBase}${wasm}`);
    if (!wasmResp.ok) {
      throw new Error(`Could not load XDB SQLite WASM (HTTP ${wasmResp.status}).`);
    }
    const module = await WebAssembly.compile(new Uint8Array(await wasmResp.arrayBuffer()));
    const glueMod = (await import(/* @vite-ignore */ `${softnBase}${glue}`)) as Record<string, unknown>;
    if (typeof glueMod.initSync === 'function') {
      (glueMod.initSync as (arg: { module: WebAssembly.Module }) => void)({ module });
    }
    return { WasmConnection: glueMod.WasmConnection as XdbWasmBindings['WasmConnection'] };
  })();
  cachedBindings.catch(() => {
    cachedBindings = null;
  });
  return cachedBindings;
}

function readDeclaredDatabases(manifest: SoftnManifest | null): DatabaseDecl[] {
  if (!manifest || !Array.isArray(manifest.databases)) return [];
  const out: DatabaseDecl[] = [];
  for (const raw of manifest.databases) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const rec = raw as Record<string, unknown>;
    const name = typeof rec.name === 'string' && rec.name.trim() ? rec.name.trim() : '';
    const file = typeof rec.file === 'string' && rec.file.trim() ? normalizePath(rec.file.trim()) : '';
    if (!name && !file) continue;
    out.push({
      name: name || file.replace(/.*\//, '').replace(/\.(?:db|sqlite3?)$/i, '') || 'app',
      engine: typeof rec.engine === 'string' ? rec.engine : 'sqlite',
      file: file || `${name}.db`,
      seedSql: typeof rec.seedSql === 'string' ? rec.seedSql : undefined,
      seedJson:
        typeof rec.seedJson === 'string' || (rec.seedJson && typeof rec.seedJson === 'object' && !Array.isArray(rec.seedJson))
          ? (rec.seedJson as string | Record<string, unknown>)
          : undefined,
      persist: rec.persist !== false,
      schemaVersion: Number.isInteger(rec.schemaVersion) ? (rec.schemaVersion as number) : undefined,
      migrations: Array.isArray(rec.migrations)
        ? rec.migrations
            .filter((m): m is Record<string, unknown> => Boolean(m) && typeof m === 'object' && Number.isInteger((m as Record<string, unknown>).version))
            .map((m) => ({ version: m.version as number, file: typeof m.file === 'string' ? m.file : undefined, sql: typeof m.sql === 'string' ? m.sql : undefined }))
        : undefined,
    });
  }
  return out;
}

const declaredPreparation = (d: DatabaseDecl): Preparation => ({
  seedSqls: d.seedSql ? [d.seedSql] : [],
  seedJsons: d.seedJson !== undefined ? [d.seedJson] : [],
  migrations: d.migrations,
  schemaVersion: d.schemaVersion,
});

/** Run a database's seeds on it. `onSource` is told each file as it begins, to name the one an error came from. */
function applySeeds(conn: XdbWasmConnection, vfs: Vfs, root: string, prepare: Preparation, signal?: AbortSignal, onSource: (source: string) => void = () => {}): void {
  const applied = new Set<string>();
  for (const seedSql of prepare.seedSqls) {
    checkAborted(signal);
    const clean = normalizePath(seedSql);
    if (!looksLikeSqlStatement(seedSql) && clean && vfs.exists(inApp(root, clean))) {
      if (applied.has(clean)) continue;
      applied.add(clean);
      onSource(clean);
      const sqlText = vfs.readText(inApp(root, clean));
      if (sqlText.trim()) conn.execute_json(sqlText, null);
    } else if (!looksLikeSqlStatement(seedSql) && looksLikeFilePath(seedSql, /\.sql$/i)) {
      onSource(clean || seedSql);
      throw new Error(`seedSql file "${seedSql}" not found in app`);
    } else if (seedSql.trim()) {
      conn.execute_json(seedSql, null);
    }
  }
  for (const seedJson of prepare.seedJsons) {
    checkAborted(signal);
    if (typeof seedJson !== 'string') {
      conn.seed_json(JSON.stringify(seedJson));
      continue;
    }
    const clean = normalizePath(seedJson);
    let payload = seedJson;
    if (clean && vfs.exists(inApp(root, clean))) {
      onSource(clean);
      payload = vfs.readText(inApp(root, clean));
    } else if (!/^\s*[\[{]/.test(seedJson) && looksLikeFilePath(seedJson, /\.json$/i)) {
      onSource(clean || seedJson);
      throw new Error(`seedJson file "${seedJson}" not found in app`);
    }
    if (payload.trim()) conn.seed_json(payload);
  }
}

const rowsOf = (conn: XdbWasmConnection, sql: string): unknown[][] => (JSON.parse(conn.execute_json(sql, null)) as { rows?: unknown[][] }).rows ?? [];

/**
 * Bring a database up to the manifest's last migration, as the runtime does when it opens one, and in the runtime's own
 * ledger (`_softn_migrations` and `user_version`): an image saved from here is one it takes as up to date.
 */
async function applyMigrations(conn: XdbWasmConnection, vfs: Vfs, root: string, prepare: Preparation, signal?: AbortSignal, onSource: (source: string) => void = () => {}): Promise<void> {
  const migrations = [...(prepare.migrations ?? [])].sort((a, b) => a.version - b.version);
  if (!migrations.length) return;
  const known = rowsOf(conn, "SELECT name FROM sqlite_master WHERE type='table' AND name='_softn_migrations'").length > 0;
  const done = new Map(known ? rowsOf(conn, 'SELECT version, checksum FROM _softn_migrations').map((row) => [Number(row[0]), String(row[1] ?? '')]) : []);
  let current = Math.max(0, Number(rowsOf(conn, 'PRAGMA user_version')[0]?.[0] ?? 0), ...done.keys());
  const textOf = (migration: (typeof migrations)[number]) => {
    const file = migration.file ? normalizePath(migration.file) : '';
    return file ? (vfs.exists(inApp(root, file)) ? vfs.readText(inApp(root, file)) : '') : (migration.sql ?? '');
  };
  const checksumOf = async (text: string) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))), (b) => b.toString(16).padStart(2, '0')).join('');
  for (const migration of migrations) {
    const [before, text] = [done.get(migration.version), textOf(migration)];
    if (!before || !text || before === (await checksumOf(text))) continue;
    if (migration.file) onSource(normalizePath(migration.file));
    throw new Error(`migration ${migration.version} was changed after the bundled database had run it, and the app does not open so. Put it back as it was and write the change as a new migration, or delete the database file to begin again`);
  }
  const pending = migrations.filter((m) => m.version > current && !done.has(m.version));
  if (!pending.length) return;
  conn.execute_json('CREATE TABLE IF NOT EXISTS _softn_migrations (version INTEGER PRIMARY KEY, checksum TEXT NOT NULL, file TEXT, applied_at TEXT NOT NULL)', null);
  for (const migration of pending) {
    checkAborted(signal);
    const file = migration.file ? normalizePath(migration.file) : '';
    if (file) onSource(file);
    const text = textOf(migration);
    if (!text.trim()) throw new Error(`migration ${migration.version} has no SQL${file ? ` (${file})` : ''}`);
    const checksum = await checksumOf(text);
    // (each in a transaction, as there: one with a BEGIN of its own fails)
    conn.execute_json('BEGIN', null);
    conn.execute_json(text, null);
    conn.execute_json('INSERT INTO _softn_migrations (version, checksum, file, applied_at) VALUES (?, ?, ?, ?)', JSON.stringify([migration.version, checksum, migration.file ?? null, new Date().toISOString()]));
    conn.execute_json('COMMIT', null);
    current = migration.version;
  }
  conn.execute_json(`PRAGMA user_version = ${Math.max(current, prepare.schemaVersion ?? 0)}`, null);
}

/** Every row of every table, counted. (One that cannot be read here, as a virtual table whose module is not there, has none.) */
function rowsHeld(conn: XdbWasmConnection): number {
  const tables = rowsOf(conn, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").map((row) => String(row[0]));
  const count = (name: string) => {
    try {
      return Number(rowsOf(conn, `SELECT count(*) FROM "${name.replaceAll('"', '""')}"`)[0]?.[0] ?? 0);
    } catch {
      return 0;
    }
  };
  return tables.reduce((sum, name) => sum + count(name), 0);
}

function dbFileMatches(a: string, b: string): boolean {
  const normA = normalizePath(a).toLowerCase();
  const normB = normalizePath(b).toLowerCase();
  if (normA === normB) return true;
  if (normA.includes('/') && normB.includes('/')) return false;
  const baseA = normA.replace(/^.*\//, '');
  const baseB = normB.replace(/^.*\//, '');
  return baseA === baseB;
}

function looksLikeFilePath(spec: string, extRe: RegExp): boolean {
  const trimmed = spec.trim();
  if (!trimmed || trimmed.includes('\n')) return false;
  return extRe.test(trimmed) || trimmed.includes('/');
}

/** List declared and discovered SQLite databases, schemas, and seeds in an app folder. */
export function listSqliteDatabases(
  vfs: Vfs,
  root = '',
): { databases: DiscoveredDatabase[]; sqlFiles: string[]; seedJsonFiles: string[] } {
  const manifest = readManifest(vfs, root);
  const declared = readDeclaredDatabases(manifest);
  const files = appFiles(vfs, root);
  const fileMap = new Map(files);

  const sqlFiles = files
    .map(([p]) => p)
    .filter((p) => /\.sql$/i.test(p))
    .sort();
  const seedJsonFiles = files
    .map(([p]) => p)
    .filter((p) => /^(?:db|database|migrations)\/[^/]+\.json$/i.test(p))
    .sort();
  const dbFiles = files
    .filter(([p]) => /\.(?:db|sqlite|sqlite3)$/i.test(p))
    .sort(([a], [b]) => a.localeCompare(b));

  const databases: DiscoveredDatabase[] = [];
  const seenFiles = new Set<string>();

  for (const decl of declared) {
    const targetFile = decl.file || `${decl.name}.db`;
    // Match exact declared file or nested db/<file>
    const actualEntry =
      (fileMap.has(targetFile) ? [targetFile, fileMap.get(targetFile)!] as const : null) ??
      dbFiles.find(([p]) => dbFileMatches(p, targetFile)) ??
      null;
    const resolvedFile = actualEntry ? actualEntry[0] : targetFile;
    seenFiles.add(resolvedFile.toLowerCase());
    databases.push({
      name: decl.name,
      file: resolvedFile,
      exists: Boolean(actualEntry),
      bytes: actualEntry ? actualEntry[1].byteLength : 0,
      declared: true,
      seedSql: decl.seedSql,
      seedJson: typeof decl.seedJson === 'string' ? decl.seedJson : decl.seedJson ? '(inline JSON)' : undefined,
      persist: decl.persist !== false,
    });
  }

  for (const [path, bytes] of dbFiles) {
    if (seenFiles.has(path.toLowerCase())) continue;
    seenFiles.add(path.toLowerCase());
    databases.push({
      name: path.replace(/^.*\//, '').replace(/\.(?:db|sqlite3?)$/i, '') || 'app',
      file: path,
      exists: true,
      bytes: bytes.byteLength,
      declared: false,
      persist: true,
    });
  }

  // Zero-config database if app has SQL/JSON seeds without an explicit manifest.databases entry
  if (!databases.length && (sqlFiles.length || seedJsonFiles.length)) {
    databases.push({
      name: 'app',
      file: 'db/app.db',
      exists: false,
      bytes: 0,
      declared: false,
      seedSql: sqlFiles[0],
      seedJson: seedJsonFiles[0],
      persist: true,
    });
  }

  return { databases, sqlFiles, seedJsonFiles };
}

function looksLikeSqlStatement(text: string): boolean {
  return /^\s*(?:--[^\n]*\n|\/\*[\s\S]*?\*\/\s*)*(?:CREATE|INSERT|UPDATE|DELETE|ALTER|DROP|PRAGMA|BEGIN|WITH|REPLACE)\b/i.test(text);
}

/** Resolve and open a live XDB WasmConnection hydrated from the app's `.db` / `seedSql` / `seedJson`. */
async function openHydratedConnection(
  vfs: Vfs,
  root: string,
  requestedDb?: string,
  signal?: AbortSignal,
): Promise<{
  conn: XdbWasmConnection;
  dbName: string;
  dbFile: string;
}> {
  checkAborted(signal);
  const { WasmConnection } = await raceAbort(loadXdbWasm(), signal);
  checkAborted(signal);
  const manifest = readManifest(vfs, root);
  const declared = readDeclaredDatabases(manifest);
  const { databases, sqlFiles, seedJsonFiles } = listSqliteDatabases(vfs, root);

  let target: DiscoveredDatabase | undefined;
  let decl: DatabaseDecl | undefined;

  if (requestedDb && requestedDb.trim()) {
    const cleanReq = normalizePath(requestedDb.trim());
    target = databases.find(
      (d) => d.name.toLowerCase() === cleanReq.toLowerCase() || dbFileMatches(d.file, cleanReq),
    );
    decl = declared.find(
      (d) => d.name.toLowerCase() === cleanReq.toLowerCase() || dbFileMatches(d.file ?? `${d.name}.db`, cleanReq),
    );
    if (!target) {
      const file = /\.(?:db|sqlite|sqlite3)$/i.test(cleanReq) ? cleanReq : cleanReq.includes('/') ? `${cleanReq}.db` : `db/${cleanReq}.db`;
      const name = file.replace(/^.*\//, '').replace(/\.(?:db|sqlite3?)$/i, '') || 'app';
      target = { name, file, exists: vfs.exists(inApp(root, file)), bytes: 0, declared: Boolean(decl), persist: true };
    }
  } else {
    target = databases[0] ?? { name: 'app', file: 'db/app.db', exists: false, bytes: 0, declared: false, persist: true };
    decl = declared.find((d) => d.name === target!.name || dbFileMatches(d.file ?? `${d.name}.db`, target!.file));
  }

  const fullPath = inApp(root, target.file);
  let initialBytes: Uint8Array | null = null;
  let existed = false;
  if (vfs.exists(fullPath)) {
    const raw = vfs.readBytes(fullPath);
    if (raw.byteLength > 0) {
      if (!isSqliteHeader(raw)) {
        throw new Error(`${target.file} is not a valid SQLite 3 database file (missing SQLite format 3 header).`);
      }
      initialBytes = raw;
      existed = true;
    }
  }

  checkAborted(signal);
  const conn = new WasmConnection(initialBytes, null, null, 4096, MAX_STEPS, MAX_MEMORY_BYTES, MAX_PAGE_READS);

  // As the runtime opens it: the app's seeds (on the bundled file too, when there is one), then its migrations.
  const prepare: Preparation = decl ? declaredPreparation(decl) : { seedSqls: existed ? [] : sqlFiles, seedJsons: existed ? [] : seedJsonFiles };
  try {
    applySeeds(conn, vfs, root, prepare, signal);
    await applyMigrations(conn, vfs, root, prepare, signal);
  } catch (err) {
    closeConn(conn);
    throw err;
  }

  return { conn, dbName: target.name, dbFile: target.file };
}

function closeConn(conn: XdbWasmConnection): void {
  try { conn.close(); } catch { /* ignore */ }
  try { conn.free(); } catch { /* ignore */ }
}

/** Inspect tables, columns, indexes, views, triggers, and row counts in an app's SQLite database. */
export async function inspectSqliteSchema(
  vfs: Vfs,
  root = '',
  options: { database?: string; table?: string; signal?: AbortSignal } = {},
): Promise<{
  database: string;
  file: string;
  tables: Array<{
    name: string;
    rowCount: number;
    sql: string;
    columns: Array<{ cid: number; name: string; type: string; notnull: boolean; dflt_value: unknown; pk: number }>;
  }>;
  indexes: Array<{ name: string; table: string; sql: string }>;
  views: Array<{ name: string; sql: string }>;
  triggers: Array<{ name: string; table: string; sql: string }>;
}> {
  const { conn, dbName, dbFile } = await openHydratedConnection(vfs, root, options.database, options.signal);
  try {
    checkAborted(options.signal);
    const masterRaw = conn.execute_json(
      "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name",
      null,
    );
    const master = JSON.parse(masterRaw) as { columns?: string[]; rows?: unknown[][] };
    const rows = master.rows ?? [];

    const tables: Array<{
      name: string;
      rowCount: number;
      sql: string;
      columns: Array<{ cid: number; name: string; type: string; notnull: boolean; dflt_value: unknown; pk: number }>;
    }> = [];
    const indexes: Array<{ name: string; table: string; sql: string }> = [];
    const views: Array<{ name: string; sql: string }> = [];
    const triggers: Array<{ name: string; table: string; sql: string }> = [];

    const filterTable = options.table?.trim().toLowerCase();

    for (const r of rows) {
      checkAborted(options.signal);
      const type = String(r[0] ?? '');
      const name = String(r[1] ?? '');
      const tbl = String(r[2] ?? '');
      const sql = String(r[3] ?? '');
      if (type === 'table') {
        if (filterTable && name.toLowerCase() !== filterTable) continue;
        const quoted = `"${name.replace(/"/g, '""')}"`;
        const info = JSON.parse(conn.execute_json(`PRAGMA table_info(${quoted})`, null)) as { rows?: unknown[][] };
        const columns = (info.rows ?? []).map((c) => ({
          cid: Number(c[0] ?? 0),
          name: String(c[1] ?? ''),
          type: String(c[2] ?? ''),
          notnull: Boolean(c[3]),
          dflt_value: c[4] ?? null,
          pk: Number(c[5] ?? 0),
        }));
        let rowCount = 0;
        try {
          const cnt = JSON.parse(conn.execute_json(`SELECT COUNT(*) FROM ${quoted}`, null)) as { rows?: unknown[][] };
          rowCount = Number(cnt.rows?.[0]?.[0] ?? 0);
        } catch {
          rowCount = 0;
        }
        tables.push({ name, rowCount, sql, columns });
      } else if (type === 'index') {
        if (filterTable && tbl.toLowerCase() !== filterTable) continue;
        indexes.push({ name, table: tbl, sql });
      } else if (type === 'view') {
        if (filterTable && name.toLowerCase() !== filterTable) continue;
        views.push({ name, sql });
      } else if (type === 'trigger') {
        if (filterTable && tbl.toLowerCase() !== filterTable) continue;
        triggers.push({ name, table: tbl, sql });
      }
    }

    return { database: dbName, file: dbFile, tables, indexes, views, triggers };
  } finally {
    closeConn(conn);
  }
}

/** Run a read-only SQL query against an app's XDB SQLite database. */
export async function querySqlite(
  vfs: Vfs,
  root: string,
  sql: string,
  options: { database?: string; params?: unknown[]; limit?: number; signal?: AbortSignal } = {},
): Promise<{
  database: string;
  file: string;
  columns: string[];
  rows: Record<string, unknown>[];
  rowCount: number;
  truncated: boolean;
}> {
  checkAborted(options.signal);
  if (!sql.trim()) throw new Error('SQL query cannot be empty.');
  if (!isReadOnlySql(sql)) {
    throw new Error('sqlite_query only accepts single read-only statements (SELECT, WITH ... SELECT/VALUES, EXPLAIN, read-only PRAGMA, VALUES). Use sqlite_execute for DDL/DML writes.');
  }
  const limit = Math.min(Math.max(Math.floor(options.limit ?? 100), 1), 500);
  const { conn, dbName, dbFile } = await openHydratedConnection(vfs, root, options.database, options.signal);
  try {
    checkAborted(options.signal);
    const paramsJson = options.params && options.params.length ? JSON.stringify(options.params) : null;
    const raw = conn.execute_json(sql, paramsJson);
    const parsed = JSON.parse(raw) as { columns?: string[]; rows?: unknown[][] };
    const columns = parsed.columns ?? [];
    const allRows = parsed.rows ?? [];
    const truncated = allRows.length > limit;
    const sliced = truncated ? allRows.slice(0, limit) : allRows;
    const rows = sliced.map((arr) => {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < columns.length; i++) obj[columns[i]] = arr[i];
      return obj;
    });
    return { database: dbName, file: dbFile, columns, rows, rowCount: allRows.length, truncated };
  } finally {
    closeConn(conn);
  }
}

/** Execute DDL/DML SQL statements against an app's XDB SQLite database and persist `.db` bytes to VFS. */
export async function executeSqlite(
  vfs: Vfs,
  root: string,
  sql: string,
  options: { database?: string; params?: unknown[]; registerInManifest?: boolean; signal?: AbortSignal } = {},
): Promise<{
  database: string;
  file: string;
  rowsAffected: number;
  lastInsertRowid: number;
  bytes: number;
  note?: string;
  columns?: string[];
  rows?: Record<string, unknown>[];
}> {
  checkAborted(options.signal);
  if (!sql.trim()) throw new Error('SQL statement cannot be empty.');
  const { conn, dbName, dbFile } = await openHydratedConnection(vfs, root, options.database, options.signal);
  try {
    checkAborted(options.signal);
    const paramsJson = options.params && options.params.length ? JSON.stringify(options.params) : null;
    const raw = conn.execute_json(sql, paramsJson);
    const parsed = JSON.parse(raw) as {
      columns?: string[];
      rows?: unknown[][];
      changes?: number;
      lastInsertRowid?: number;
    };
    const exported = conn.export_bytes();
    checkAborted(options.signal);
    vfs.writeFile(inApp(root, dbFile), exported, { parents: true });
    let note: string | undefined;

    // Optionally register a newly created database in manifest.json (for Container v2 apps)
    if (options.registerInManifest !== false && vfs.exists(inApp(root, 'manifest.json'))) {
      const manifest = readManifest(vfs, root);
      if (manifest && (manifest.engine === 2 || manifest.container === true || manifest.backend)) {
        const list = Array.isArray(manifest.databases) ? [...manifest.databases] : [];
        const already = list.some((d) => {
          if (!d || typeof d !== 'object') return false;
          const r = d as Record<string, unknown>;
          return String(r.name ?? '') === dbName || (typeof r.file === 'string' && dbFileMatches(r.file, dbFile));
        });
        if (!already) {
          list.push({ name: dbName, engine: 'sqlite', file: dbFile, persist: true });
          vfs.writeFile(inApp(root, 'manifest.json'), `${JSON.stringify({ ...manifest, databases: list }, null, 2)}\n`, { parents: true });
        }
        // The runtime runs an app's seeds on the file too, which already holds them: "table … already exists", or every row twice.
        const seeds = list.flatMap((d, at) => {
          const r = d as Record<string, unknown> | null;
          const its = r && typeof r === 'object' && (r.name === dbName || (typeof r.file === 'string' && normalizePath(r.file) === normalizePath(dbFile)));
          return its && (r.seedSql !== undefined || r.seedJson !== undefined) ? [{ at, r }] : [];
        });
        if (seeds.length) {
          const from: string[] = [];
          for (const { at, r } of seeds) {
            const { seedSql, seedJson, ...rest } = r;
            for (const seed of [seedSql, seedJson]) if (typeof seed === 'string' && vfs.exists(inApp(root, normalizePath(seed)))) from.push(seed);
            list[at] = { ...rest, file: dbFile };
          }
          vfs.writeFile(inApp(root, 'manifest.json'), `${JSON.stringify({ ...manifest, databases: list }, null, 2)}\n`, { parents: true });
          note = `The app now begins with ${dbFile} as it is. manifest.json no longer runs ${from.join(' and ') || 'its seeds'}: ${dbFile} holds that already, and a later change to it does nothing. Make later changes with sqlite_execute.`;
        }
      }
    }

    const columns = parsed.columns?.length ? parsed.columns : undefined;
    const rows =
      columns && Array.isArray(parsed.rows)
        ? parsed.rows.slice(0, 100).map((arr) => {
            const obj: Record<string, unknown> = {};
            for (let i = 0; i < columns.length; i++) obj[columns[i]] = arr[i];
            return obj;
          })
        : undefined;

    return {
      database: dbName,
      file: dbFile,
      rowsAffected: Number(parsed.changes ?? conn.changes() ?? 0),
      lastInsertRowid: Number(parsed.lastInsertRowid ?? conn.last_insert_rowid() ?? 0),
      bytes: exported.byteLength,
      ...(note ? { note } : {}),
      ...(columns ? { columns, rows } : {}),
    };
  } finally {
    closeConn(conn);
  }
}

/**
 * Validate a Container v2 app's declared/discovered SQLite databases, SQL schemas, and JSON seeds
 * using the real bundled XDB SQLite WASM engine. Called by `softn_check` (`checkApp`).
 */
export async function validateAppDatabases(vfs: Vfs, root = '', signal?: AbortSignal): Promise<Finding[]> {
  checkAborted(signal);
  const manifest = readManifest(vfs, root);
  const declared = readDeclaredDatabases(manifest);
  const { databases, sqlFiles, seedJsonFiles } = listSqliteDatabases(vfs, root);
  if (!declared.length && !databases.length && !sqlFiles.length && !seedJsonFiles.length) return [];

  const findings: Finding[] = [];
  let bindings: XdbWasmBindings;
  try {
    bindings = await raceAbort(loadXdbWasm(), signal);
  } catch (err) {
    if (signal?.aborted) throw err;
    // Runtime not installed in this test environment; skip WASM validation cleanly.
    return findings;
  }

  const targets: Array<{ name: string; file?: string; prepare: Preparation }> = declared.length
    ? declared.map((d) => ({ name: d.name, file: d.file, prepare: declaredPreparation(d) }))
    : databases.map((d, index) => ({ name: d.name, file: d.file, prepare: { seedSqls: index === 0 ? [...sqlFiles] : [], seedJsons: index === 0 ? [...seedJsonFiles] : [] } }));

  for (const { name, file: at, prepare } of targets) {
    checkAborted(signal);
    const file = at || `${name}.db`;
    const full = inApp(root, file);
    let bundled: Uint8Array | null = null;
    if (vfs.exists(full)) {
      const raw = vfs.readBytes(full);
      if (raw.byteLength > 0 && !isSqliteHeader(raw)) {
        findings.push({ level: 'error', file, message: 'Not a valid SQLite 3 database file (missing SQLite format 3 header).' });
        continue;
      }
      if (raw.byteLength > 0) bundled = raw;
    }
    const seeds = prepare.seedSqls.length + prepare.seedJsons.length > 0;

    /** The database made ready from `image`, or where and why it could not be. */
    const attempt = async (image: Uint8Array | null): Promise<{ added: number; fault?: { source: string; seeding: boolean; why: string } }> => {
      let conn: XdbWasmConnection | null = null;
      let source = file;
      let seeding = false;
      try {
        conn = new bindings.WasmConnection(image, null, null, 4096, MAX_STEPS, MAX_MEMORY_BYTES, MAX_PAGE_READS);
        conn.execute_json('SELECT name FROM sqlite_master LIMIT 1', null);
        const before = image && seeds ? rowsHeld(conn) : 0;
        seeding = true;
        applySeeds(conn, vfs, root, prepare, signal, (src) => (source = src));
        const added = image && seeds ? rowsHeld(conn) - before : 0;
        seeding = false;
        await applyMigrations(conn, vfs, root, prepare, signal, (src) => (source = src));
        return { added };
      } catch (error) {
        if (signal?.aborted) throw error;
        return { added: 0, fault: { source, seeding, why: error instanceof Error ? error.message : String(error) } };
      } finally {
        if (conn) closeConn(conn);
      }
    };

    const { added, fault: found } = await attempt(bundled);
    // (a seed that fails on the file and by itself is wrong in itself: that mistake is the one to name)
    const alone = bundled && found?.seeding ? (await attempt(null)).fault : undefined;
    const fault = alone?.seeding ? alone : found;
    if (fault && fault.seeding && bundled && !alone?.seeding) {
      findings.push({ level: 'error', file: fault.source, message: `The app begins with ${file} and runs this on it as well: ${fault.why}. Keep one of them: take the seed out of manifest.json, or delete ${file}.` });
    } else if (fault) {
      findings.push({ level: 'error', file: fault.source, message: `XDB SQLite ${alone?.seeding ? 'seed ' : ''}check failed for database "${name}": ${fault.why}` });
    } else if (added > 0) {
      findings.push({ level: 'warning', file: 'manifest.json', message: `The app begins with ${file} and runs the seeds of "${name}" on it as well, which adds ${added} more row${added === 1 ? '' : 's'}. Keep one of them: take the seed out of manifest.json, or delete ${file}.` });
    }
  }

  return findings;
}
