/**
 * Shared Node-host state: where files live on a real disk, how the runtime's
 * virtual paths map onto it, and a tiny secrets store.
 *
 * The browser host keeps everything in an in-memory VFS / OPFS; the Node host
 * uses the actual filesystem. Runtime code addresses files with a handful of
 * virtual roots (`/oaiy`, `/tmp`, `/downloads`) plus genuine absolute paths, so
 * `resolvePath` is the single place that maps those onto real directories.
 */
import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs';
import { randomBytes } from 'node:crypto';

/** Root for app data (databases, app-state). `OAIY_DATA_DIR` overrides. */
export const DATA_DIR = path.resolve(
  process.env.OAIY_DATA_DIR || path.join(os.homedir(), '.oaiy'),
);

/** Scratch space for intermediate flow artifacts (frames, transcodes, …). */
export const TMP_ROOT = path.resolve(
  process.env.OAIY_TMP_DIR || path.join(DATA_DIR, 'tmp'),
);

/** Where user-facing outputs that the web build would "download" land. */
export const DOWNLOADS_DIR = path.resolve(
  process.env.OAIY_DOWNLOADS_DIR || path.join(DATA_DIR, 'downloads'),
);

export function ensureDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
}

const stripLead = (s: string) => s.replace(/^[/\\]+/, '');

/**
 * Join `rel` under `root` and assert the result stays inside `root` — blocks
 * `..` traversal out of a virtual sandbox (the desktop Rust host validates
 * paths the same way; without this the Node adapter would be strictly weaker).
 * `path.join` collapses `..`, so we canonicalise and check the prefix with a
 * trailing separator (so a sibling dir sharing the name prefix can't match).
 */
/**
 * Resolve `p` against the real path of its deepest existing ancestor so non-existent
 * paths inside a symlinked root (e.g. macOS `/var` -> `/private/var`) compare consistently.
 */
function resolveRealBase(p: string): string {
  let cur = path.resolve(p);
  const tail: string[] = [];
  while (true) {
    try {
      const real = fs.realpathSync(cur);
      return tail.length ? path.join(real, ...tail.reverse()) : real;
    } catch (e) {
      const code = (e as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT' || code === 'ENOTDIR') {
        const parent = path.dirname(cur);
        if (parent === cur) return path.resolve(p);
        tail.push(path.basename(cur));
        cur = parent;
        continue;
      }
      return path.resolve(p);
    }
  }
}

/**
 * Resolve the deepest existing ancestor (and any dangling symlinks along the path) of
 * `target` and ensure the resolved real target stays inside `allowedRoots` (closing both
 * live and dangling symlink escapes under confinement). Returns the symlink-resolved path.
 */
function assertNoSymlinkEscape(target: string, allowedRoots: string[], depth = 0): string {
  if (depth > 16) {
    throw new Error(`symlink target escapes the server fs sandbox (nesting limit): ${target}`);
  }
  const realRoots = allowedRoots.map(resolveRealBase);
  let probe = path.resolve(target);
  const tail: string[] = [];
  while (true) {
    try {
      const real = fs.realpathSync(probe);
      const resolved = tail.length ? path.join(real, ...tail.reverse()) : real;
      if (realRoots.some((root) => resolved === root || resolved.startsWith(root + path.sep))) {
        return resolved;
      }
      throw new Error(`symlink target escapes the server fs sandbox: ${target}`);
    } catch (e) {
      const code = (e as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT' || code === 'ENOTDIR') {
        // Handle dangling symlinks: realpathSync throws ENOENT when the symlink's target
        // does not exist yet, which would otherwise walk up to the parent dir and let an
        // output write create a file outside allowedRoots.
        try {
          const lst = fs.lstatSync(probe);
          if (lst.isSymbolicLink()) {
            const linkDest = fs.readlinkSync(probe);
            const resolvedLink = path.resolve(path.dirname(probe), linkDest);
            const reattached = tail.length ? path.join(resolvedLink, ...tail.reverse()) : resolvedLink;
            return assertNoSymlinkEscape(reattached, allowedRoots, depth + 1);
          }
        } catch (lstatErr) {
          const lcode = (lstatErr as NodeJS.ErrnoException)?.code;
          if (lcode !== 'ENOENT' && lcode !== 'ENOTDIR') {
            throw lstatErr;
          }
        }
        const parent = path.dirname(probe);
        if (parent === probe) {
          throw new Error(`symlink target escapes the server fs sandbox: ${target}`);
        }
        tail.push(path.basename(probe));
        probe = parent;
        continue;
      }
      throw e;
    }
  }
}

export function within(root: string, rel: string): string {
  const base = path.resolve(root);
  const real = path.resolve(path.join(base, rel));
  if (real !== base && !real.startsWith(base + path.sep)) {
    throw new Error(`path escapes the sandbox root (${root}): ${rel}`);
  }
  // Under worker confinement, never let a flow fs op reach the secret store — it lives inside
  // DATA_DIR (an allowed root), so `/oaiy/secrets.json` would otherwise resolve here and leak
  // every stored API key. get_secret/store_secret read it DIRECTLY (not via this), so app-level
  // secret access is unaffected; desktop / `oaiy run` (not confined) is unchanged.
  if (confineEnabled()) {
    const resolvedReal = assertNoSymlinkEscape(real, [base]);
    refuseSecretStore(real);
    refuseSecretStore(resolvedReal);
  }
  return real;
}

/**
 * Whether `real` (an absolute path) names the secret store `secret`. By the file itself when both
 * exist, as the same volume and file id: on Windows `SECRETS.JSON`, `secrets.json.` (Windows drops a
 * trailing dot or space), its 8.3 short name and a hard link all open the one file, and the paths
 * were compared as text, so each of them handed a confined run every stored key. Else by name:
 * without case where the file system has none (Windows, and a Mac's default volume), and on Windows
 * without the trailing dots and spaces it drops.
 */
export function isSecretStore(real: string, secret: string = SECRETS_FILE, platform: NodeJS.Platform = process.platform): boolean {
  try {
    const a = fs.statSync(real, { bigint: true });
    const b = fs.statSync(secret, { bigint: true });
    // (a file system without file ids answers 0 for every file: no proof of anything)
    if (a.ino !== 0n && a.dev === b.dev && a.ino === b.ino) return true;
  } catch {
    /* one of them is not there: compared by name */
  }
  const fold = platform === 'win32' || platform === 'darwin';
  const norm = (p: string) => {
    const resolved = path.resolve(p);
    const named = platform === 'win32' ? resolved.split(/[\\/]/).map((part) => part.replace(/[. ]+$/, '')).join('\\') : resolved;
    return fold ? named.toLowerCase() : named;
  };
  return norm(real) === norm(secret) || norm(resolveRealBase(real)) === norm(resolveRealBase(secret));
}

/**
 * Whether `real` names a stream of a file: on Windows a `:` past the drive (`C:`) does
 * (`secrets.json::$DATA` is the file's own data, `notes.txt:hidden` another stream of it).
 */
export function namesStream(real: string, platform: NodeJS.Platform = process.platform): boolean {
  return platform === 'win32' && real.indexOf(':', 2) !== -1;
}

/** A confined run's path: refused when it names a stream, or the secret store by any of its names. */
function refuseSecretStore(real: string): void {
  if (namesStream(real)) {
    throw new Error(`a path naming a file's stream is not allowed: ${real}`);
  }
  if (isSecretStore(real)) {
    throw new Error('access to the secret store is not allowed');
  }
}

const ALLOWED_ROOTS = [DATA_DIR, TMP_ROOT, DOWNLOADS_DIR].map((r) => path.resolve(r));

/**
 * Server-mode confinement for ABSOLUTE paths. When `oaiy worker` drives an
 * untrusted run queue, a flow input carrying an absolute path would otherwise read
 * any file the process can (e.g. /etc/shadow, SSH keys), overwrite a cron/startup
 * file (→ RCE), or delete arbitrary data — `resolvePath` confines only the virtual
 * roots, not absolute paths. When confinement is on, reject absolute paths outside
 * the allowed roots. OFF by default so single-user `oaiy run` keeps full-disk parity
 * with the desktop host; `oaiy worker` sets OAIY_FS_CONFINE=1, and OAIY_FS_ALLOW_ABSOLUTE=1
 * overrides. Read from env at call time so the CLI can set it before any fs op runs.
 */
function confineEnabled(): boolean {
  return process.env.OAIY_FS_CONFINE === '1' && process.env.OAIY_FS_ALLOW_ABSOLUTE !== '1';
}

export function confineAbsolute(p: string): string {
  if (!confineEnabled()) return p; // desktop / `oaiy run` parity unchanged
  const real = path.resolve(p);
  // An absolute path to the secret store (e.g. ffmpeg `-i /home/u/.oaiy/secrets.json`) is inside
  // an allowed root, so block it here too — same reason as `within`.
  refuseSecretStore(real);
  if (ALLOWED_ROOTS.some((root) => real === root || real.startsWith(root + path.sep))) {
    const resolvedReal = assertNoSymlinkEscape(real, ALLOWED_ROOTS);
    refuseSecretStore(resolvedReal);
    return real;
  }
  // (the person reads this, or the Agent does: what the run may use, and what to do about it, which is not the Flows
  // page: its runs are the page's own, and a page reads no file by its path; and whoever outside sent the run, so the
  // home folder, with the account's name in it, is `~`)
  const home = os.homedir() + path.sep;
  const own = ALLOWED_ROOTS.filter((root, i) => !ALLOWED_ROOTS.some((other, j) => i !== j && root.startsWith(other + path.sep)));
  throw new Error(
    `This run may only use the flow's own files, in ${[...new Set(own)].map((root) => (root.startsWith(home) ? `~${path.sep}${root.slice(home.length)}` : root)).join(' or ')}. It was refused ${p} ` +
      `(outside the server fs sandbox). To use files from elsewhere, copy them there, or run the flow with the oaiy command.`,
  );
}

/**
 * Whether a run may reach `hostPort` on this computer or its network. A run with
 * outside input (`oaiy worker`'s queue, the Desktop's runs for webhooks, plugins
 * and apps: OAIY_FS_CONFINE=1) reaches only the Desktop that started it, its
 * engines, voice and flows, at OAIY_SERVER_URL: a URL an outside caller gave
 * could otherwise reach the cloud's metadata address, a router, or another
 * program's port of this computer. `OAIY_HTTP_ALLOW_LOCAL=1` is the operator's
 * way out. An unconfined run (`oaiy run` of the person's own flow) reaches all.
 */
export function localNetworkAllowed(hostPort: string, env: NodeJS.ProcessEnv = process.env): boolean {
  if (!desktopApiConfined(env)) return true;
  return isDesktopApi(hostPort, env);
}

/** Whether a run is confined in what it reaches on this computer (see `localNetworkAllowed`). */
export function desktopApiConfined(env: NodeJS.ProcessEnv = process.env): boolean {
  const confined = env.OAIY_FS_CONFINE === '1' && env.OAIY_FS_ALLOW_ABSOLUTE !== '1';
  return confined && env.OAIY_HTTP_ALLOW_LOCAL !== '1';
}

/** Whether `hostPort` is the Desktop that started this run, at OAIY_SERVER_URL. */
export function isDesktopApi(hostPort: string, env: NodeJS.ProcessEnv = process.env): boolean {
  let desktop: URL;
  try {
    desktop = new URL(env.OAIY_SERVER_URL || '');
  } catch {
    return false;
  }
  const loopback = (h: string) => ['127.0.0.1', 'localhost', '[::1]', '::1'].includes(h.toLowerCase());
  const at = hostPort.lastIndexOf(':');
  const host = at > 0 ? hostPort.slice(0, at) : hostPort;
  const port = at > 0 ? hostPort.slice(at + 1) : '';
  const desktopPort = desktop.port || (desktop.protocol === 'https:' ? '443' : '80');
  if (port !== desktopPort) return false;
  return host.toLowerCase() === desktop.hostname.toLowerCase() || (loopback(host) && loopback(desktop.hostname));
}

/**
 * The routes of the Desktop's API a confined run may call, with its credential or without: the AI
 * gateway's models and chat, the engines', a paired computer's language model and media, speech to
 * text, a plugin's connector commands, a task for the Agent, the list of services, and discovery.
 * The rest of the API is the person's. A confined run reached all of it at the Desktop's address,
 * the one address of this computer it may reach, and a mutation with no Origin and no token is let
 * through there unless it is privileged: an HTTP Request node given an address by a text or a
 * webhook could stop the voice server mid-call or start any service the person defined.
 */
const CONFINED_DESKTOP_ROUTES: ReadonlyArray<[methods: string | null, route: RegExp]> = [
  [null, /^\/api\/ai\/v1\//],
  [null, /^\/api\/ai\/providers\/[^/]+\/v1\//],
  [null, /^\/api\/ai\/engine\//],
  [null, /^\/api\/network\/nodes\/[^/]+\/gateway\//],
  ['POST', /^\/api\/network\/nodes\/[^/]+\/v1\/chat\/completions$/],
  ['POST', /^\/api\/voice\/transcribe$/],
  ['POST', /^\/api\/bridge\/connectors\/[^/]+\/request$/],
  ['POST', /^\/api\/agent\/tasks$/],
  ['GET', /^\/api\/agent\/tasks\/[^/]+$/],
  ['GET', /^\/api\/services$/],
  ['GET', /^\/api\/health$/],
  ['GET', /^\/api\/bridge\/capabilities$/],
];

/** Whether a confined run may call `method` `url` on the Desktop's API (`CONFINED_DESKTOP_ROUTES`). */
export function desktopRouteAllowed(method: string, url: string): boolean {
  let pathname: string;
  try {
    pathname = new URL(url).pathname;
  } catch {
    return false;
  }
  // (`..` and `%2e%2e` are taken out by the URL parser; an encoded slash would be a segment of its own to the desktop)
  if (/%2f|%5c/i.test(pathname)) return false;
  const verb = method.toUpperCase() === 'HEAD' ? 'GET' : method.toUpperCase();
  return CONFINED_DESKTOP_ROUTES.some(([methods, route]) => (methods === null || methods === verb) && route.test(pathname));
}

/** True when remote-protocol media args (ffmpeg `-i http://…`) should be blocked. */
export function fsConfinementOn(): boolean {
  return confineEnabled();
}

/**
 * Map a runtime/virtual path to a real filesystem path, confined to its root.
 *   /oaiy, /oaiy/…          → DATA_DIR/…       (traversal-checked)
 *   /tmp, /tmp/…, tmp/…   → TMP_ROOT/…       (traversal-checked)
 *   /downloads, …         → DOWNLOADS_DIR/…  (traversal-checked)
 *   absolute real path    → unchanged (or root-confined under `oaiy worker`)
 *   anything else (rel)   → under TMP_ROOT    (traversal-checked)
 */
export function resolvePath(p: string): string {
  if (!p) return TMP_ROOT;
  // On POSIX hosts (e.g. Linux CI where os.tmpdir() === '/tmp'), an already-resolved
  // absolute path inside ALLOWED_ROOTS (such as `/tmp/oaiy-cli-.../tmp/clip.mp4`) also
  // starts with `/tmp/`. Recognize genuine paths already inside ALLOWED_ROOTS first so
  // we don't re-apply the `/tmp` virtual-root prefix and double-prepend TMP_ROOT.
  if (path.isAbsolute(p)) {
    const resolved = path.resolve(p);
    if (ALLOWED_ROOTS.some((root) => resolved === root || resolved.startsWith(root + path.sep))) {
      return confineAbsolute(p);
    }
  }
  const norm = p.replace(/\\/g, '/');
  if (norm === '/oaiy' || norm.startsWith('/oaiy/')) {
    return within(DATA_DIR, stripLead(norm.slice('/oaiy'.length)));
  }
  if (norm === '/tmp' || norm.startsWith('/tmp/')) {
    return within(TMP_ROOT, stripLead(norm.slice('/tmp'.length)));
  }
  if (norm.startsWith('tmp/')) {
    return within(TMP_ROOT, stripLead(norm.slice('tmp'.length)));
  }
  if (norm === '/downloads' || norm.startsWith('/downloads/')) {
    return within(DOWNLOADS_DIR, stripLead(norm.slice('/downloads'.length)));
  }
  if (path.isAbsolute(p)) return confineAbsolute(p);
  return within(TMP_ROOT, stripLead(norm));
}

// --- Secrets -------------------------------------------------------------
// Engine API-key resolution normally flows through `projectConstants`
// (passed to createEngine). These helpers back the `get_secrets`/`store_secret`
// app-level commands for parity; sources are env first, then a JSON file.

const SECRETS_FILE = path.join(DATA_DIR, 'secrets.json');

/**
 * A store an older CLI left readable by others is narrowed as it is read, where it is this account's: only `storeSecret`
 * makes a private one, and an install that is already set up may never store again. By the handle it reads, so what is
 * narrowed is what holds the secrets. (Windows has no such modes, and no uid: nothing happens there.)
 */
function narrow(file: number): void {
  try {
    const { uid, mode } = fs.fstatSync(file);
    if (uid === process.getuid?.() && mode & 0o077) fs.fchmodSync(file, 0o600);
  } catch {
    // (a file that cannot be narrowed can still be read: a read-only disk, a folder of another kind)
  }
}

function readSecretsFile(): Record<string, string> {
  let file: number;
  try {
    file = fs.openSync(SECRETS_FILE, 'r');
  } catch {
    return {};
  }
  try {
    narrow(file);
    return JSON.parse(fs.readFileSync(file, 'utf-8')) as Record<string, string>;
  } catch {
    return {};
  } finally {
    fs.closeSync(file);
  }
}

export function getSecret(key: string): string | undefined {
  if (process.env[key]) return process.env[key];
  return readSecretsFile()[key];
}

/**
 * As the desktop's stores are written (`secret_file.rs`): to a new file beside the store, owner-only from the call that
 * creates it (`wx` also refuses a name that is there, a planted link included), then renamed over it, so a crash leaves
 * the old file or the new one, never half of either, which `readSecretsFile` would take for no secrets at all. A folder
 * made for it is owner-only too; one that is there already is left as it is: `OAIY_DATA_DIR` can be the person's.
 */
export function storeSecret(key: string, value: string): void {
  const all = readSecretsFile();
  if (value) all[key] = value;
  else delete all[key];
  fs.mkdirSync(DATA_DIR, { recursive: true, mode: 0o700 });
  const staging = `${SECRETS_FILE}.${process.pid}.${randomBytes(8).toString('hex')}.tmp`;
  try {
    const file = fs.openSync(staging, 'wx', 0o600);
    try {
      fs.writeFileSync(file, JSON.stringify(all, null, 2), 'utf-8');
      fs.fsyncSync(file);
    } finally {
      fs.closeSync(file);
    }
    fs.renameSync(staging, SECRETS_FILE);
  } catch (error) {
    fs.rmSync(staging, { force: true });
    throw error;
  }
}
