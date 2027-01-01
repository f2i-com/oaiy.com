/**
 * The sandbox's host: every file and network operation a guest program asks
 * for is decided here, on the page. Files live in the project's virtual
 * filesystem, which has no outside to escape to; network requests pass the
 * network gate first. The same host calls coder-cli's runner answers, so the
 * guest scripts (prelude.js, shell.js) are shared between the two.
 */
import type { NetGate } from '../gate/netgate';
import { IGNORED_DIRS, baseName, normalizePath, type Vfs } from '../vfs/vfs';
import { archive, type ArchiveRequest } from './archive';
import type { GrepReply, GrepRequest, Lang, RunRequest } from './protocol';
import { runInSandbox, type HostHandler, type RunOutcome } from './runner';

const MAX_FETCH_BYTES = 8 << 20;
const MAX_DOWNLOAD_BYTES = 128 << 20;
const MAX_GREP_FILE_BYTES = 4 << 20;
const MAX_NESTING = 3;
const MAX_SLEEP_MS = 10_000;
const PRELOAD_FILES = 1_500;
const PRELOAD_FILE_BYTES = 2 << 20;
const PRELOAD_TOTAL_BYTES = 16 << 20;
/** Zipp takes 256 modules with a program: each .py file is one, and each file at the root with no extension. */
const PRELOAD_MODULES = 250;
export const DEFAULT_MAX_STEPS = 2_000_000_000;

const FORBIDDEN_HEADERS = new Set(['host', 'connection', 'content-length', 'transfer-encoding', 'cookie', 'origin', 'referer', 'proxy-authorization', 'upgrade']);

function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

function base64ToBytes(text: string): Uint8Array {
  const binary = atob(text);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}

/** A host as the gate compares it: lower case, IPv6 without brackets, no trailing DNS root dot. */
function hostKey(host: string): string {
  return host.toLowerCase().replace(/^\[|\]$/g, '').replace(/\.+$/, '');
}

/**
 * An IPv6 address that carries an IPv4 one (::ffff:7f00:1, ::ffff:127.0.0.1,
 * ::127.0.0.1) as the IPv4 address, so it is judged as what it reaches.
 */
function embeddedIPv4(h: string): string | null {
  const dotted = /^::(?:ffff:(?:0:)?)?(\d+\.\d+\.\d+\.\d+)$/.exec(h);
  if (dotted) return dotted[1];
  const hex = /^::(?:ffff:(?:0:)?)?([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(h);
  if (!hex) return null;
  const hi = parseInt(hex[1], 16);
  const lo = parseInt(hex[2], 16);
  return `${hi >> 8}.${hi & 255}.${lo >> 8}.${lo & 255}`;
}

/** Hosts that name this machine or its network: reachable only when allowed by name. */
export function isLocalHost(host: string): boolean {
  let h = hostKey(host);
  const v4 = h.includes(':') ? embeddedIPv4(h) : null;
  if (v4) h = v4;
  if (h === 'localhost' || h.endsWith('.localhost') || h.endsWith('.local') || h.endsWith('.internal') || h === 'metadata.google.internal') return true;
  if (h.includes(':')) return /^[0-9a-f:.]+$/.test(h) && (h === '::1' || h === '::' || /^fe[89ab]/.test(h) || /^f[cd]/.test(h));
  const m = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(h);
  if (!m) return false;
  const [a, b] = [Number(m[1]), Number(m[2])];
  return a === 127 || a === 10 || a === 0 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127);
}

export interface ChangeLog {
  written: Set<string>;
  deleted: Set<string>;
  /** What a program deleted that it had not made itself, as it was: one deleted by mistake can be put back. */
  gone: Map<string, Uint8Array>;
}

/** The most that is held of what one run deletes. */
const MOST_GONE = { files: 50, bytes: 10 << 20 };

export class SandboxHost implements HostHandler {
  readonly changes: ChangeLog = { written: new Set(), deleted: new Set(), gone: new Map() };
  /** Stop: ends every program this host (and its nested ones) runs. */
  signal?: AbortSignal;
  private readonly deadline: number;

  constructor(
    private readonly vfs: Vfs,
    private readonly gate: NetGate,
    private readonly via: string,
    timeoutMs: number,
    private readonly depth = 0,
    changes?: ChangeLog,
    deadline?: number,
  ) {
    this.deadline = deadline ?? Date.now() + timeoutMs;
    if (changes) this.changes = changes;
  }

  remainingMs(): number {
    return Math.max(0, this.deadline - Date.now());
  }

  private nested(): SandboxHost {
    const nested = new SandboxHost(this.vfs, this.gate, this.via, 0, this.depth + 1, this.changes, this.deadline);
    nested.signal = this.signal;
    return nested;
  }

  private wrote(path: string): void {
    const key = normalizePath(path);
    this.changes.deleted.delete(key);
    this.changes.written.add(key);
  }

  /** Hold what is about to be deleted at `path`, a file or a folder, where there is not too much of it. */
  private removing(path: string): void {
    const { gone, written } = this.changes;
    const there = this.vfs.stat(path);
    const files = there?.type === 'dir' ? this.vfs.walk(path, { limit: MOST_GONE.files * 4 }).entries.filter((e) => e.type === 'file').map((e) => e.path) : there ? [normalizePath(path)] : [];
    let bytes = [...gone.values()].reduce((n, b) => n + b.length, 0);
    for (const file of files) {
      const key = normalizePath(file);
      if (written.has(key) || key.startsWith('.oaiy/')) continue;
      const size = this.vfs.stat(`/${key}`)?.size ?? 0;
      if (gone.size >= MOST_GONE.files || bytes + size > MOST_GONE.bytes) return;
      gone.set(key, this.vfs.readBytes(`/${key}`));
      bytes += size;
    }
  }

  private removed(path: string): void {
    const key = normalizePath(path);
    this.changes.written.delete(key);
    this.changes.deleted.add(key);
  }

  async call(kind: string, args: string[]): Promise<string> {
    const arg = (i: number, what: string): string => {
      if (args[i] === undefined) throw new TypeError(`missing ${what}`);
      return args[i];
    };
    const flag = (i: number) => args[i] === 'true' || args[i] === '1';
    const vfs = this.vfs;
    switch (kind) {
      case 'fs.read':
        return vfs.readText(arg(0, 'path'));
      case 'fs.readb64':
        return bytesToBase64(vfs.readBytes(arg(0, 'path')));
      case 'fs.write':
        vfs.writeFile(arg(0, 'path'), arg(1, 'data'));
        this.wrote(args[0]);
        return '';
      case 'fs.append':
        vfs.writeFile(arg(0, 'path'), arg(1, 'data'), { append: true });
        this.wrote(args[0]);
        return '';
      case 'fs.writeb64':
        vfs.writeFile(arg(0, 'path'), base64ToBytes(arg(1, 'data')));
        this.wrote(args[0]);
        return '';
      case 'fs.stat': {
        const st = vfs.stat(arg(0, 'path'));
        return st ? JSON.stringify({ type: st.type, size: st.size, mtime_ms: st.mtimeMs }) : 'null';
      }
      case 'fs.list':
        return JSON.stringify(vfs.list(arg(0, 'path')).map((e) => ({ name: e.name, type: e.type, size: e.size, mtime_ms: e.mtimeMs })));
      case 'fs.walk': {
        let includeIgnored = false;
        try {
          includeIgnored = !!JSON.parse(args[1] ?? '{}')?.include_ignored;
        } catch {
          /* default */
        }
        const walked = vfs.walk(arg(0, 'path'), { includeIgnored });
        return JSON.stringify({ entries: walked.entries.map((e) => ({ path: e.path, type: e.type, size: e.size, mtime_ms: e.mtimeMs })), truncated: walked.truncated });
      }
      case 'fs.grep':
        return JSON.stringify(this.grep(JSON.parse(arg(0, 'request'))));
      case 'fs.mkdir':
        vfs.mkdir(arg(0, 'path'), flag(1));
        return '';
      case 'fs.remove':
        this.removing(arg(0, 'path'));
        vfs.remove(arg(0, 'path'), flag(1));
        this.removed(args[0]);
        return '';
      case 'fs.rename':
        vfs.rename(arg(0, 'source'), arg(1, 'target'));
        this.removed(args[0]);
        this.wrote(args[1]);
        return '';
      case 'fs.copy':
        vfs.copy(arg(0, 'source'), arg(1, 'target'));
        this.wrote(args[1]);
        return '';
      case 'fs.archive': {
        const req = JSON.parse(arg(0, 'request')) as ArchiveRequest;
        const result = archive(vfs, req);
        for (const f of result.files) if (f.path.startsWith('/')) this.wrote(f.path);
        if (req.op === 'zip' || req.op === 'tar') this.wrote(req.file);
        if ((req.op === 'gzip' || req.op === 'gunzip') && !req.keep && !req.stdout) this.removed(req.file);
        return JSON.stringify(result);
      }
      case 'net.fetch':
        return JSON.stringify(await this.fetch(JSON.parse(arg(0, 'request'))));
      case 'proc.run':
        return JSON.stringify(await this.procRun(JSON.parse(arg(0, 'request'))));
      case 'sys.sleep': {
        const ms = Math.min(Number(args[0]) || 0, MAX_SLEEP_MS, this.remainingMs());
        await new Promise((r) => setTimeout(r, ms));
        return '';
      }
      default:
        throw new TypeError(`\`${kind}\` is not available in the OAIY sandbox`);
    }
  }

  private grep(req: GrepRequest): GrepReply {
    let regex: RegExp;
    // The search runs on the page's thread: a long pattern or a huge line is where a regex can hang it.
    if (!req.pattern) throw new SyntaxError('pattern must not be empty');
    if (req.pattern.length > 1000) throw new SyntaxError('the pattern is too long (at most 1000 characters)');
    const source = req.literal ? req.pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') : req.pattern;
    try {
      regex = new RegExp(source, req.ignore_case ? 'is' : 's');
    } catch (error) {
      throw new SyntaxError(`invalid regular expression: ${(error as Error).message}`);
    }
    const globs = (value: string | string[] | null | undefined) => (Array.isArray(value) ? value : value ? [value] : []).map((g) => globRegex(g));
    const named = (list: RegExp[], path: string) => list.some((g) => g.test(baseName(path)) || g.test(path));
    const include = globs(req.glob);
    const exclude = globs(req.exclude);
    const excludeDirs = globs(req.exclude_dir);
    // Folders are left out below where the search starts: `grep --exclude-dir=src x src` still searches src.
    const root = normalizePath(req.path ?? '/');
    const above = root ? root.split('/').length : 0;
    const max = Math.min(Math.max(req.max_results ?? 500, 1), 20_000);
    const context = typeof req.context === 'number' && Number.isFinite(req.context) ? Math.min(Math.max(Math.floor(req.context), 0), 5) : 0;
    const walked = this.vfs.walk(req.path ?? '/');
    const matches: Array<{ path: string; line: number; text: string; isContext?: boolean }> = [];
    const files: string[] = [];
    let matchCount = 0;
    let scanned = 0;
    let truncated = walked.truncated;
    // Files it was asked to search and did not, so that "no matches" is not taken to mean the text is nowhere.
    const skipped: GrepReply['skipped'] = [];
    outer: for (const entry of walked.entries) {
      if (entry.type !== 'file') continue;
      if ((include.length && !named(include, entry.path)) || named(exclude, entry.path)) continue;
      if (excludeDirs.length && entry.path.split('/').slice(above, -1).some((dir) => excludeDirs.some((g) => g.test(dir)))) continue;
      if (entry.size > MAX_GREP_FILE_BYTES) {
        // (a big picture or archive is not text: no one looks for words in it)
        if (entry.path === root || !this.isBinary(entry.path)) skipped.push({ path: entry.path, why: `too big: ${sizeText(entry.size)}` });
        continue;
      }
      let text: string;
      try {
        text = this.vfs.readText(`/${entry.path}`);
      } catch {
        if (entry.path === root || !this.isBinary(entry.path)) skipped.push({ path: entry.path, why: 'not UTF-8 text' });
        continue;
      }
      scanned++;
      const lines = text.split('\n');
      if (req.files_only) {
        for (let n = 0; n < lines.length; n++) {
          if (!regex.test(lines[n])) continue;
          files.push(entry.path);
          if (files.length >= max) {
            truncated = true;
            break outer;
          }
          continue outer;
        }
        continue;
      }
      if (context === 0) {
        for (let n = 0; n < lines.length; n++) {
          if (!regex.test(lines[n])) continue;
          matches.push({ path: entry.path, line: n + 1, text: lines[n].replace(/\r$/, '').slice(0, 1000) });
          matchCount++;
          if (matchCount >= max) {
            truncated = true;
            break outer;
          }
        }
      } else {
        const hitSet = new Set<number>();
        const emitSet = new Set<number>();
        for (let n = 0; n < lines.length; n++) {
          if (!regex.test(lines[n])) continue;
          hitSet.add(n);
          const from = Math.max(0, n - context);
          const to = Math.min(lines.length - 1, n + context);
          for (let j = from; j <= to; j++) emitSet.add(j);
          matchCount++;
          if (matchCount >= max) {
            truncated = true;
            break;
          }
        }
        if (emitSet.size) {
          for (const idx of [...emitSet].sort((a, b) => a - b)) {
            matches.push({
              path: entry.path,
              line: idx + 1,
              text: lines[idx]!.replace(/\r$/, '').slice(0, 1000),
              ...(hitSet.has(idx) ? {} : { isContext: true }),
            });
          }
        }
        if (truncated) break outer;
      }
    }
    return { matches, files, truncated, files_scanned: scanned, ...(skipped.length ? { skipped } : {}) };
  }

  /** Whether a file is a picture, an archive or a program rather than text: text has no NUL near its start. */
  private isBinary(path: string): boolean {
    return this.vfs.readBytes(`/${path}`).subarray(0, 8192).includes(0);
  }

  private async fetch(req: { url: string; method?: string; headers?: Record<string, string>; body?: string | null; save_to?: string; ok_only?: boolean }) {
    let url: URL;
    try {
      url = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(req.url) ? req.url : `https://${req.url}`);
    } catch {
      throw new TypeError(`fetch failed: invalid URL ${req.url}`);
    }
    if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new TypeError('fetch failed: only http and https URLs are allowed');
    const host = url.hostname;
    const settings = this.gate.getSettings();
    if (isLocalHost(host) && !settings.allow.some((h) => hostKey(h) === hostKey(host))) {
      this.gate.check(host, this.via);
      throw new TypeError(`fetch failed: \`${host}\` is on this machine or its local network; the user can allow it with \`/internet allow ${host}\``);
    }
    const decision = this.gate.check(host, this.via);
    if (!decision.ok) throw new TypeError(`fetch failed: ${decision.reason}`);
    const method = (req.method ?? 'GET').toUpperCase();
    const headers = new Headers();
    let hasSensitiveHeader = false;
    for (const [name, value] of Object.entries(req.headers ?? {})) {
      const lower = name.toLowerCase();
      if (lower === 'authorization' || lower === 'cookie' || lower === 'x-api-key') {
        hasSensitiveHeader = true;
      }
      if (!FORBIDDEN_HEADERS.has(lower)) headers.set(name, String(value));
    }
    // Only an open gate may follow redirects, and only for safe GET/HEAD requests without
    // sensitive auth headers: the browser cannot let the gate inspect a redirect's new host
    // before sending the request, so mutating or credentialed requests must not auto-follow.
    const open = settings.mode === 'open' && settings.deny.length === 0;
    const canFollowRedirect = open && (method === 'GET' || method === 'HEAD') && !hasSensitiveHeader;
    const controller = new AbortController();
    let timedOut = false;
    const onUpstreamAbort = () => controller.abort(this.signal?.reason);
    if (this.signal?.aborted) {
      throw new TypeError('fetch failed: cancelled');
    }
    this.signal?.addEventListener('abort', onUpstreamAbort, { once: true });
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, Math.max(1000, Math.min(this.remainingMs(), 120_000)));
    const cleanup = () => {
      clearTimeout(timer);
      this.signal?.removeEventListener('abort', onUpstreamAbort);
    };
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers,
        body: req.body ?? undefined,
        redirect: canFollowRedirect ? 'follow' : 'error',
        credentials: 'omit',
        signal: controller.signal,
      });
      // A redirect the gate did not see: judge where it ended up before anything is read.
      if (response.redirected && response.url) {
        const final = new URL(response.url).hostname;
        if (isLocalHost(final) && !settings.allow.some((h) => hostKey(h) === hostKey(final))) {
          cleanup();
          void response.body?.cancel().catch(() => {});
          throw new TypeError(`fetch failed: ${host} redirected to \`${final}\`, which is on this machine or its local network; not followed`);
        }
        const after = this.gate.check(final, this.via);
        if (!after.ok) {
          cleanup();
          void response.body?.cancel().catch(() => {});
          throw new TypeError(`fetch failed: ${host} redirected to ${final}: ${after.reason}`);
        }
      }
    } catch (error) {
      cleanup();
      if (error instanceof TypeError && error.message.startsWith('fetch failed:')) throw error;
      const why = this.signal?.aborted
        ? 'cancelled'
        : timedOut || controller.signal.aborted
          ? 'timed out'
          : `${(error as Error).message}. From a browser this usually means the site does not allow cross-origin requests (CORS)${canFollowRedirect ? '' : ', or it redirected while redirects are restricted'}`;
      throw new TypeError(`fetch failed: ${why}`);
    }
    const limit = req.save_to ? MAX_DOWNLOAD_BYTES : MAX_FETCH_BYTES;
    const reader = response.body?.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    let truncated = false;
    try {
      if (reader) {
        for (;;) {
          if (this.signal?.aborted) {
            await reader.cancel().catch(() => {});
            throw new TypeError('fetch failed: cancelled');
          }
          const { done, value } = await reader.read();
          if (done) break;
          if (total + value.byteLength > limit) {
            chunks.push(value.subarray(0, limit - total));
            total = limit;
            truncated = true;
            await reader.cancel();
            break;
          }
          chunks.push(value);
          total += value.byteLength;
        }
      }
    } catch (error) {
      if (error instanceof TypeError && error.message.startsWith('fetch failed:')) throw error;
      const why = this.signal?.aborted ? 'cancelled' : timedOut || controller.signal.aborted ? 'timed out' : (error as Error).message;
      throw new TypeError(`fetch failed: ${why}`);
    } finally {
      cleanup();
    }
    if (this.signal?.aborted) {
      throw new TypeError('fetch failed: cancelled');
    }
    const bytes = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
    const outHeaders: Record<string, string> = {};
    response.headers.forEach((value, name) => {
      outHeaders[name] = value;
    });
    const out: Record<string, unknown> = {
      status: response.status,
      status_text: response.statusText,
      url: response.url || url.href,
      redirected: response.redirected,
      headers: outHeaders,
      truncated,
    };
    if (req.save_to) {
      if (truncated) throw new RangeError(`EFBIG: download exceeds ${MAX_DOWNLOAD_BYTES} bytes`);
      // (`ok_only`, for curl -f and wget: an error's page is not written over the file)
      const saves = !req.ok_only || response.status < 400;
      if (saves) {
        this.vfs.writeFile(req.save_to, bytes);
        this.wrote(req.save_to);
      }
      out.saved_bytes = saves ? bytes.byteLength : 0;
      out.body = '';
    } else {
      out.body = new TextDecoder().decode(bytes);
    }
    return out;
  }

  private async procRun(req: { lang: string; file?: string; source?: string; argv?: string[]; stdin?: string; cwd?: string; env?: Record<string, string> }) {
    if (this.depth >= MAX_NESTING) throw new Error('programs may only be nested three deep in the sandbox');
    const lang: Lang = /^py/.test(req.lang) ? 'python' : 'js';
    const cwd = `/${normalizePath(req.cwd ?? '/')}`;
    let source = req.source ?? '';
    let fileName: string | undefined;
    let entryPath: string | undefined;
    if (req.file !== undefined) {
      source = this.vfs.readText(req.file);
      fileName = relativeTo(cwd, req.file);
      entryPath = normalizePath(req.file);
    }
    const outcome = await this.nested().runProgram({ lang, source, fileName, entryPath, argv: req.argv ?? [], stdin: req.stdin ?? '', cwd, env: req.env });
    const { stdout, stderr, exitCode } = summarize(outcome);
    return { stdout, stderr, exit_code: exitCode };
  }

  /**
   * Run a JS or Python program; Python's writes come back into the project.
   *
   * A Python program's files are the whole project ("/" its root), with the
   * run's settings under `.oaiy/` (the working folder, environment,
   * stdin, argv[0]) for OAIY's runtime additions (pystd/runtime.js),
   * which resolve relative paths against the working folder. Modules beside
   * the script are also placed at the root, where Zipp looks for imports, so
   * `import helper` finds scripts/helper.py as CPython's sys.path[0] would;
   * listings leave those copies out, and writes to them are not kept.
   */
  async runProgram(request: Omit<RunRequest, 'limits' | 'files'> & { preload?: string[]; entryPath?: string }): Promise<RunOutcome> {
    const remaining = this.remainingMs();
    if (remaining < 200) throw new Error('the sandbox time budget is spent');
    const cwd = `/${normalizePath(request.cwd ?? '/')}`;
    const { preload, entryPath, ...rest } = request;
    const full: RunRequest = { ...rest, cwd, limits: { maxSteps: DEFAULT_MAX_STEPS } };
    let skip = (_path: string) => false;
    // The project's files the program has: those handed over with it, then the ones it asks for as it runs. `looked`
    // are the ones it only knows to be there: it asks for one's bytes before it replaces it, so where it did not, it
    // had deleted it first.
    const given = new Set<string>();
    const looked = new Set<string>();
    if (request.lang === 'python') {
      const cwdRel = normalizePath(cwd);
      const scriptDir = entryPath ? (normalizePath(entryPath).includes('/') ? normalizePath(entryPath).slice(0, normalizePath(entryPath).lastIndexOf('/')) : '') : cwdRel;
      const { files, left, dirs, more } = this.preload(cwdRel, scriptDir, preload);
      for (const path of Object.keys(files)) given.add(path);
      const aliases = scriptDir ? this.aliasModules(scriptDir, files) : [];
      // Code given as text (python -c, a pipe, code_run) runs as a module at the root, kept out of listings.
      const entry = entryPath ? normalizePath(entryPath) : files['__main__.py'] === undefined ? '__main__.py' : '__oaiy_main__.py';
      if (!entryPath) aliases.push(entry);
      files['.oaiy/run.json'] = JSON.stringify({
        cwd: cwdRel,
        scriptDir,
        env: request.env ?? {},
        argv0: request.fileName ?? (entryPath ? relativeTo(cwd, `/${entry}`) : '-c'),
        hide: aliases,
        // The files that are there and were not handed over (see runtime.js). With `files` naming what the program
        // needs, the others stay out of its listings.
        left,
        dirs: preload ? [] : dirs,
        unlisted: !!preload,
        apart: [...IGNORED_DIRS],
        more,
      });
      files['.oaiy/stdin'] = request.stdin ?? '';
      full.files = files;
      full.fileName = entry;
      skip = (path) => path === '.oaiy' || path.startsWith('.oaiy/') || aliases.some((a) => path === a || path.startsWith(`${a}/`));
    } else if (request.lang === 'js') {
      // The script's absolute path, as Node has it: require() resolves from its folder; code with no file runs in the working folder.
      full.fileName = entryPath ? `/${normalizePath(entryPath)}` : `${cwd === '/' ? '' : cwd}/${request.fileName ?? '[eval]'}`;
    }
    let changing = false; // a Python program began to change files (runtime.js says so, once)
    const handler: HostHandler = {
      call: async (kind, args) => {
        if (kind === 'fs.stat' && normalizePath(args[0]) === '.oaiy/changing') changing = true;
        const answer = await this.call(kind, args);
        if (kind === 'fs.readb64' || kind === 'fs.read') given.add(normalizePath(args[0]));
        if (kind === 'fs.stat' && answer !== 'null') looked.add(normalizePath(args[0]));
        return answer;
      },
    };
    const outcome = await runInSandbox(full, handler, { timeoutMs: remaining, signal: this.signal });
    if (request.lang === 'python' && outcome.result?.vfsChanges) {
      const kept: string[] = [];
      const made: string[] = [];
      const gone: string[] = [];
      for (const change of outcome.result.vfsChanges) {
        const target = `/${normalizePath(change.path)}`;
        // (a folder, as runtime.js names those the program made or removed)
        const folder = /^\/\.oaiy\/(made|gone)\/(.+)$/.exec(target);
        if (folder && change.deleted) {
          if (!skip(folder[2])) (folder[1] === 'made' ? made : gone).push(`/${folder[2]}`);
          continue;
        }
        if (skip(target.slice(1))) continue;
        // A file the program did not know of is never replaced by what it wrote under that name: it may hold more than
        // a program that found nothing there would think.
        const there = this.vfs.stat(target);
        if (there?.type === 'file' && !given.has(target.slice(1)) && !looked.has(target.slice(1))) {
          kept.push(`${target.slice(1)} (${sizeText(there.size)})`);
          continue;
        }
        if (change.deleted) {
          if (this.vfs.exists(target)) {
            this.removing(target);
            this.vfs.remove(target, false);
            this.removed(target);
          }
        } else if (change.base64 !== undefined) {
          this.vfs.writeFile(target, base64ToBytes(change.base64), { parents: true });
          this.wrote(target);
        }
      }
      for (const dir of made) if (!this.vfs.exists(dir)) this.vfs.mkdir(dir, true);
      // (deepest first, and only what is empty here too: the project may hold files in it the program did not see)
      for (const dir of gone.sort((a, b) => b.length - a.length)) {
        if (this.vfs.stat(dir)?.type === 'dir' && !this.vfs.list(dir).length) this.vfs.remove(dir, false);
      }
      if (kept.length) {
        const result = outcome.result;
        const names = `${kept.slice(0, 10).join(', ')}${kept.length > 10 ? ` and ${kept.length - 10} more` : ''}`;
        const text = `[not saved: ${names}. The project already had ${kept.length > 1 ? 'these files' : 'this file'} and the program was not given ${kept.length > 1 ? 'them' : 'it'}, so nothing was replaced. Name ${kept.length > 1 ? 'them' : 'it'} in \`files\`, or write to another name]`;
        result.console = [...(result.console ?? []), { err: true, text }];
        if (!result.error && !result.exit) result.exit = 1;
      }
    } else if (request.lang === 'python' && outcome.result?.error && changing) {
      // (the engine is gone with the error, and what the program had changed with it)
      const text = '[the program ended in an error, so files it had written or removed by then were not saved]';
      // The error itself is what is read first. (Of a SystemExit only the code is kept, see summarize.)
      if (outcome.result.error.startsWith('SystemExit')) outcome.result.console = [...(outcome.result.console ?? []), { err: true, text }];
      else outcome.result.error += `\n${text}`;
    }
    return outcome;
  }

  /**
   * The files a Python program sees: the project, keyed from its root. When
   * there are more than the limits allow, the working folder and the
   * script's folder come first. `patterns` (relative to the working folder)
   * pick files instead. `left` has the sizes of the files that were not
   * loaded: the program fetches one when it opens it. `more`: there are files
   * past the ones counted here.
   */
  private preload(cwdRel: string, scriptDir: string, patterns?: string[]): { files: Record<string, string | { base64: string }>; left: Record<string, number>; dirs: string[]; more: boolean } {
    const under = (path: string, dir: string) => dir === '' || path === dir || path.startsWith(`${dir}/`);
    const matchers = patterns?.map((p) => {
      const clean = p.trim().replace(/^\.?\//, '');
      return /[*?[{]/.test(clean) ? globRegex(clean, true) : new RegExp(`^${escapeRegex(clean.replace(/\/$/, ''))}(/.*)?$`);
    });
    const files: Record<string, string | { base64: string }> = {};
    const left: Record<string, number> = {};
    let count = 0;
    let total = 0;
    let modules = 0;
    const walked = this.vfs.walk('/', { includeIgnored: !!patterns });
    const rank = (path: string) => (under(path, scriptDir) ? 0 : under(path, cwdRel) ? 1 : 2);
    const entries = walked.entries.filter((e) => e.type === 'file').sort((a, b) => rank(a.path) - rank(b.path));
    for (const entry of entries) {
      if (entry.path === '.oaiy' || entry.path.startsWith('.oaiy/')) continue;
      const inside = cwdRel ? (under(entry.path, cwdRel) ? entry.path.slice(cwdRel.length + 1) : null) : entry.path;
      // (one beside the script is there twice, see aliasModules)
      const isModule = /\.py$|^[^./]+$/.test(entry.path) ? (scriptDir && under(entry.path, scriptDir) ? 2 : 1) : 0;
      const wanted = matchers ? inside !== null && matchers.some((m) => m.test(inside)) : entry.size <= PRELOAD_FILE_BYTES && count < PRELOAD_FILES && total + entry.size <= PRELOAD_TOTAL_BYTES;
      // (an empty file is handed over, as an empty module can be imported, and named here too: the engine does not keep it)
      if (wanted && entry.size === 0) left[entry.path] = 0;
      if (!wanted || (isModule && modules + isModule > PRELOAD_MODULES)) {
        // (runtime.js asks about the folders listings leave out as it comes to them: node_modules can hold thousands)
        if (!entry.path.split('/').slice(0, -1).some((dir) => IGNORED_DIRS.has(dir))) left[entry.path] = entry.size;
        continue;
      }
      const key = entry.path;
      const bytes = this.vfs.readBytes(`/${entry.path}`);
      total += bytes.byteLength;
      count++;
      modules += isModule;
      let text: string | null = null;
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      } catch {
        text = null;
      }
      files[key] = text !== null ? text : { base64: bytesToBase64(bytes) };
    }
    // The folders with no file in them, which the files' own paths do not name.
    const holding = new Set<string>();
    for (const { path } of entries) for (let i = path.lastIndexOf('/'); i > 0 && !holding.has(path.slice(0, i)); i = path.lastIndexOf('/', i - 1)) holding.add(path.slice(0, i));
    const dirs = walked.entries.filter((e) => e.type === 'dir' && !holding.has(e.path) && !under(e.path, '.oaiy')).map((e) => e.path);
    return { files, left, dirs, more: walked.truncated };
  }

  /**
   * Put the modules in `dir` (its .py files and packages) at the root of the
   * file map too, unless the root has something of that name: Zipp finds
   * imports from the root. Returns the top-level names added.
   */
  private aliasModules(dir: string, files: Record<string, string | { base64: string }>): string[] {
    const added: string[] = [];
    const taken = (name: string) => Object.keys(files).some((k) => k === name || k.startsWith(`${name}/`));
    let entries;
    try {
      entries = this.vfs.list(`/${dir}`);
    } catch {
      return added;
    }
    for (const e of entries) {
      const src = `${dir}/${e.name}`;
      if (e.type === 'file' && e.name.endsWith('.py') && !taken(e.name) && files[src] !== undefined) {
        files[e.name] = files[src];
        added.push(e.name);
      } else if (e.type === 'dir' && files[`${src}/__init__.py`] !== undefined && !taken(e.name)) {
        for (const k of Object.keys(files)) if (k.startsWith(`${src}/`)) files[`${e.name}/${k.slice(src.length + 1)}`] = files[k];
        added.push(e.name);
      }
    }
    return added;
  }
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
}

function sizeText(bytes: number): string {
  return bytes < 1024 ? `${bytes} bytes` : bytes < 1 << 20 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / (1 << 20)).toFixed(1)} MB`;
}

/**
 * A shell-style glob as a RegExp: `*`, `?`, `[ab]` (`[!ab]` for the others)
 * and `{ts,tsx}`; `**` crosses directories when `paths`. A bracket or a brace
 * that is never closed is itself, and `[id]` also matches a folder of that
 * very name, as Next.js names its routes.
 */
export function globRegex(glob: string, paths = false): RegExp {
  return new RegExp(`^${globSource(glob, paths, { n: 0 })}$`);
}

/** `stars` numbers the stars of the whole glob, those inside its braces too. */
function globSource(glob: string, paths: boolean, stars: { n: number }): string {
  let re = '';
  // The last star, where it began, and whether what came after it always has the same length.
  const star = { any: '', at: 0, fixed: false };
  // A star that has another after it takes the first place where what stands between them fits, and keeps it: a later one
  // would leave the next star less. Trying them all is what makes *a*a*a*a*a*b on a long name take hours.
  const begin = (any: string): void => {
    if (star.fixed && (star.any === any || any === '.*')) {
      const name = `star${stars.n++}`;
      re = `${re.slice(0, star.at)}(?=(?<${name}>${star.any}?${re.slice(star.at + star.any.length)}))\\k<${name}>`;
    }
    Object.assign(star, { any, at: re.length, fixed: true });
    re += any;
  };
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === '{') {
      const choices = braceChoices(glob, i);
      if (choices) {
        re += `(?:${choices.list.map((g) => globSource(g, paths, stars)).join('|')})`;
        star.fixed = false;
        i = choices.end;
        continue;
      }
    }
    if (c === '[') {
      const end = glob.indexOf(']', i + (/[!^]/.test(glob[i + 1] ?? '') ? 3 : 2));
      const inner = end < 0 ? '' : glob.slice(i + 1, end);
      if (inner && !inner.includes('/')) {
        const not = /^[!^]/.test(inner);
        const set = `${paths && not ? '(?!/)' : ''}[${not ? '^' : ''}${(not ? inner.slice(1) : inner).replace(/[\\\]^[]/g, '\\$&')}]`;
        try {
          new RegExp(set);
          re += `(?:${set}|${escapeRegex(`[${inner}]`)})`;
          star.fixed = false;
          i = end;
          continue;
        } catch {
          /* [z-a] is no set: it is what it says */
        }
      }
    }
    if (c === '*') {
      if (glob[i + 1] === '*') {
        i++;
        if (glob[i + 1] === '/') {
          // (only at the start of a name, so not every place will do for it)
          re += '(?:.*/)?';
          star.fixed = false;
          i++;
        } else begin('.*');
      } else begin(paths ? '[^/]*' : '.*');
    } else if (c === '?') re += paths ? '[^/]' : '.';
    else re += escapeRegex(c);
  }
  return re;
}

/** The choices of the `{a,b}` that opens at `start`, and where it closes; null when it never does, or has no comma. */
function braceChoices(glob: string, start: number): { list: string[]; end: number } | null {
  const list: string[] = [];
  let depth = 0;
  let from = start + 1;
  for (let i = start; i < glob.length; i++) {
    const c = glob[i];
    if (c === '{') depth++;
    else if (c === ',' && depth === 1) {
      list.push(glob.slice(from, i));
      from = i + 1;
    } else if (c === '}' && --depth === 0) {
      if (!list.length) return null;
      list.push(glob.slice(from, i));
      return { list, end: i };
    }
  }
  return null;
}

export function relativeTo(cwd: string, file: string): string {
  const abs = normalizePath(file, cwd);
  const base = normalizePath(cwd);
  return base && abs.startsWith(`${base}/`) ? abs.slice(base.length + 1) : abs;
}

/** stdout, stderr and an exit code from a finished (or failed) run. */
export function summarize(outcome: RunOutcome): { stdout: string; stderr: string; exitCode: number } {
  const lines = outcome.result?.console ?? [];
  let stdout = lines.filter((l) => !l.err).map((l) => `${l.text}\n`).join('');
  let stderr = lines.filter((l) => l.err).map((l) => `${l.text}\n`).join('');
  let exitCode = 0;
  const result = outcome.result;
  if (outcome.timedOut) {
    stderr += '[stopped: the sandbox time limit was reached]\n';
    exitCode = 124;
  }
  if (outcome.failure) {
    stderr += `[sandbox failed: ${outcome.failure}]\n`;
    exitCode = 125;
  }
  if (result) {
    const exit = result.error ? /^SystemExit(?::\s*([\s\S]*?))?\s*$/.exec(result.error.split('\n')[0].trim()) : null;
    if (exit && !/\n\s*File /.test(result.error ?? '')) {
      const arg = (exit[1] ?? '').trim();
      if (arg === '' || arg === 'None') exitCode = 0;
      else if (/^-?\d+$/.test(arg)) exitCode = ((Number(arg) % 256) + 256) % 256;
      else {
        stderr += `${arg.replace(/^['"]|['"]$/g, '')}\n`;
        exitCode = 1;
      }
    } else if (result.error) {
      stderr += `${result.error}\n`;
      exitCode = 1;
    }
    if (result.limit) {
      stderr += `[stopped: ${result.limit}]\n`;
      exitCode = 137;
    }
    if (typeof result.exit === 'number') exitCode = result.exit;
    else if (typeof result.exit === 'string' && result.exit) {
      stderr += `${result.exit}\n`;
      exitCode = 1;
    }
  } else if (exitCode === 0) {
    exitCode = 1;
  }
  stdout = stdout.replace(/\n$/, '\n');
  return { stdout, stderr, exitCode };
}

export { IGNORED_DIRS };
