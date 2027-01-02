/**
 * SoftN apps in an OAIY project: finding them, starting one, checking
 * one, importing a .softn, and bundling one as a .softn file.
 *
 * A SoftN app is a folder of text files — manifest.json, its pages, its logic,
 * xdb/*.xdb seed records, assets/ — and a .softn file is that folder zipped
 * flat, manifest.json at the root. A new app is written as HTML: `index.html`
 * (and `pages/*.html`) naming its code with `<script src="main.js">` (or
 * `main.py`). An app made before has `ui/*.ui` pages and `logic/*.logic` (or
 * `.py`) files, and runs the same: the runtime finds a page or its logic by
 * what names it (`main`, `<import from>`, `<script src>`), not by its
 * extension. A project may hold several apps, each in its own folder (the
 * project root is a folder too): any folder whose manifest.json's `main` is a
 * page. Paths inside an app are relative to its folder. The rules here follow
 * softn.com's Studio (exportBundle.ts planBundle, sourceKinds.ts, validator.ts)
 * and core's composer (source-composer.ts, module-syntax.ts), Apache-2.0.
 */
import { zipSync } from 'fflate';
import { unzipChecked } from '../vfs/transfer';
import { IGNORED_DIRS, normalizePath, parentOf, type Vfs } from '../vfs/vfs';
import { SOFTN_GUIDE_JAVASCRIPT, SOFTN_GUIDE_PYTHON } from './guide.generated';
import webGuide from './web-starters.md?raw';
import { NetGate } from '../gate/netgate';
import { SandboxHost } from '../sandbox/host';
import { runInSandbox } from '../sandbox/runner';
import { backendHabits, givesAll, jsxHabits, missingIds, neverSaved, notImported, pageGivesAll, pageHabits, pageIsCut, scriptHabits, sqlClock, unknownField, wipesSaved, unsetData } from './webHabits';

export interface SoftnManifest {
  name?: unknown;
  version?: unknown;
  main?: unknown;
  entry?: unknown;
  files?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Finding {
  level: 'error' | 'warning';
  file: string;
  message: string;
}

const TEXT_EXT = /\.(ui|html?|logic|js|py|xdb|json|md|txt|css|csv|svg|bas|cls|frm|vba)$/i;
const CAPABILITIES = [
  'net',
  'camera',
  'mic',
  'files',
  'qr',
  'ai',
  'gpu',
  'sync',
  'storage',
  'accel',
  'bluetooth',
  'location',
  'haptics',
  'notifications',
  'sqlite-workspace',
  'app-preview',
  'app-deploy',
];

/** Allowlisted sibling ZIPP runtime extension identifiers (resolved only via host lock). */
export const EXTENSION_RUNTIME_IDS = [
  'zipp-dotnet',
  'zipp-flash',
  'zipp-android',
  'zipp-ios',
  'zipp-bi',
  'zipp-office',
] as const;
export type ExtensionRuntimeId = (typeof EXTENSION_RUNTIME_IDS)[number];

export const EXTENSION_RUNTIME_FORMATS = new Set([
  'pe-managed',
  'vb6',
  'swf',
  'zbc',
  'apk',
  'dex',
  'jar',
  'ipa',
  'macho-arm64',
  'pbip-zip',
  'bi-native',
  'pbix',
  'pbit',
  'vba-source',
  'vba-project',
  'vba-project-bin',
  'access-bundle',
  'mdb',
  'accdb',
  'xlsx',
  'xlsm',
  'xlsb',
  'xls',
]);

const EXTENSION_RUNTIME_ALLOWED_KEYS = new Set([
  'id',
  'adapterApiVersion',
  'entry',
  'runtimeVersion',
  'format',
  'optionalModules',
  'args',
  'display',
  'experimentalAcknowledged',
]);

const EXTENSION_DISPLAY_ALLOWED_KEYS = new Set(['width', 'height', 'scale', 'density', 'darkMode', 'fitViewport']);

export interface ApplicationRuntimeInfo {
  id: ExtensionRuntimeId;
  adapterApiVersion: 1;
  entry: string;
  format?: string;
  runtimeVersion?: string;
  optionalModules?: string[];
  experimental: boolean;
}

function isUnsafeArchiveRelPath(raw: string): boolean {
  if (!raw || raw.includes('\\') || /^[a-zA-Z]:/.test(raw) || raw.startsWith('/') || raw.startsWith('//')) return true;
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(raw)) return true;
  const segs = raw.split('/');
  return segs.some((s) => !s || s === '.' || s === '..' || s === '__proto__' || s === 'constructor' || s === 'prototype');
}

/**
 * Validate an optional `manifest.applicationRuntime` declaration matching
 * `@softn/bundle-format`'s `readApplicationRuntime` contract.
 */
export function readApplicationRuntime(
  manifest: unknown,
  present?: ReadonlySet<string>,
): { runtime: ApplicationRuntimeInfo | null; errors: string[]; warnings: string[] } {
  const raw = isRecord(manifest) ? manifest.applicationRuntime : undefined;
  if (raw === undefined) return { runtime: null, errors: [], warnings: [] };
  if (!isRecord(raw)) {
    return { runtime: null, errors: ['manifest.applicationRuntime must be an object.'], warnings: [] };
  }
  const errors: string[] = [];
  const warnings: string[] = [];

  for (const key of Object.keys(raw)) {
    if (!EXTENSION_RUNTIME_ALLOWED_KEYS.has(key)) {
      errors.push(`manifest.applicationRuntime contains disallowed field "${key}" (guest archives cannot supply custom adapter URLs or extra hooks).`);
    }
  }

  const id = typeof raw.id === 'string' ? raw.id : '';
  if (!(EXTENSION_RUNTIME_IDS as readonly string[]).includes(id)) {
    errors.push(`manifest.applicationRuntime.id "${String(raw.id ?? '')}" is not an allowlisted runtime (${EXTENSION_RUNTIME_IDS.join(', ')}).`);
  }

  if (raw.adapterApiVersion !== 1) {
    errors.push(`manifest.applicationRuntime.adapterApiVersion must be 1 (got ${JSON.stringify(raw.adapterApiVersion)}).`);
  }

  const rawEntry = typeof raw.entry === 'string' ? raw.entry.trim() : '';
  const entry = rawEntry.replace(/^\/+/, '');
  const hasControlChar = [...rawEntry].some((ch) => {
    const code = ch.charCodeAt(0);
    return code <= 0x1f || code === 0x7f;
  });
  if (!rawEntry) {
    errors.push('manifest.applicationRuntime.entry must name a file inside the bundle.');
  } else if (rawEntry.length > 1024 || hasControlChar) {
    errors.push('manifest.applicationRuntime.entry exceeds max length or contains control characters.');
  } else if (isUnsafeArchiveRelPath(rawEntry)) {
    errors.push(`manifest.applicationRuntime.entry "${rawEntry}" must be a safe relative path inside the archive, never a URL or absolute path.`);
  } else if (present && !present.has(entry)) {
    errors.push(`manifest.applicationRuntime.entry "${entry}" is not present in the app.`);
  }

  let format: string | undefined;
  if (raw.format !== undefined) {
    if (typeof raw.format !== 'string' || !EXTENSION_RUNTIME_FORMATS.has(raw.format)) {
      errors.push(`manifest.applicationRuntime.format "${String(raw.format)}" is not supported.`);
    } else {
      format = raw.format;
    }
  }

  let runtimeVersion: string | undefined;
  if (raw.runtimeVersion !== undefined) {
    if (typeof raw.runtimeVersion !== 'string' || !/^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$/.test(raw.runtimeVersion)) {
      errors.push('manifest.applicationRuntime.runtimeVersion must be a valid SemVer string.');
    } else {
      runtimeVersion = raw.runtimeVersion;
    }
  }

  let optionalModules: string[] | undefined;
  if (raw.optionalModules !== undefined) {
    if (
      !Array.isArray(raw.optionalModules) ||
      raw.optionalModules.length > 16 ||
      raw.optionalModules.some((m) => typeof m !== 'string' || !/^[a-z0-9][a-z0-9-]{0,31}$/.test(m))
    ) {
      errors.push('manifest.applicationRuntime.optionalModules must be an array of at most 16 lowercase module identifiers.');
    } else {
      optionalModules = [...new Set(raw.optionalModules as string[])];
    }
  }

  if (raw.args !== undefined) {
    if (!Array.isArray(raw.args) || raw.args.length > 64 || raw.args.some((a) => typeof a !== 'string' || a.length > 1024)) {
      errors.push('manifest.applicationRuntime.args must be an array of at most 64 short strings.');
    }
  }

  if (raw.experimentalAcknowledged !== undefined && typeof raw.experimentalAcknowledged !== 'boolean') {
    errors.push('manifest.applicationRuntime.experimentalAcknowledged must be a boolean.');
  }

  if (raw.display !== undefined) {
    if (!isRecord(raw.display)) {
      errors.push('manifest.applicationRuntime.display must be an object.');
    } else {
      for (const dk of Object.keys(raw.display)) {
        if (!EXTENSION_DISPLAY_ALLOWED_KEYS.has(dk)) {
          errors.push(`manifest.applicationRuntime.display contains unknown key "${dk}".`);
        }
      }
      const d = raw.display;
      if (d.width !== undefined && (typeof d.width !== 'number' || !Number.isFinite(d.width) || d.width < 1 || d.width > 8192)) {
        errors.push('manifest.applicationRuntime.display.width must be a number between 1 and 8192.');
      }
      if (d.height !== undefined && (typeof d.height !== 'number' || !Number.isFinite(d.height) || d.height < 1 || d.height > 8192)) {
        errors.push('manifest.applicationRuntime.display.height must be a number between 1 and 8192.');
      }
      if (d.scale !== undefined && (typeof d.scale !== 'number' || !Number.isFinite(d.scale) || d.scale <= 0 || d.scale > 8)) {
        errors.push('manifest.applicationRuntime.display.scale must be a number in (0, 8].');
      }
      if (d.density !== undefined && (typeof d.density !== 'number' || !Number.isFinite(d.density) || d.density <= 0 || d.density > 8)) {
        errors.push('manifest.applicationRuntime.display.density must be a number in (0, 8].');
      }
      if (d.darkMode !== undefined && typeof d.darkMode !== 'boolean') {
        errors.push('manifest.applicationRuntime.display.darkMode must be a boolean.');
      }
      if (d.fitViewport !== undefined && typeof d.fitViewport !== 'boolean') {
        errors.push('manifest.applicationRuntime.display.fitViewport must be a boolean.');
      }
    }
  }

  const experimental = id === 'zipp-ios';
  if (errors.length === 0) {
    warnings.push(
      `Uses proprietary ZIPP runtime extension "${id}" (LicenseRef-ZIPP-Runtime-Proprietary, Website Live Pty Ltd): free for non-commercial development/testing in SoftN & OAIY, up to 30 days internal non-production commercial evaluation; commercial use or public hosting requires a licence (https://formlogic.com).`,
    );
    if (experimental) {
      warnings.push('zipp-ios is an EXPERIMENTAL research runtime supporting only authorised, unencrypted ARM64 binaries.');
    }
  }

  return {
    runtime:
      errors.length === 0
        ? {
            id: id as ExtensionRuntimeId,
            adapterApiVersion: 1,
            entry,
            ...(format ? { format } : {}),
            ...(runtimeVersion ? { runtimeVersion } : {}),
            ...(optionalModules ? { optionalModules } : {}),
            experimental,
          }
        : null,
    errors,
    warnings,
  };
}

/** A new app's main page, where a site's first page is (`ui/main.ui` in an app made before). */
export const MAIN_PAGE = 'index.html';

/**
 * A page of an app: `.ui`, or `.html` / `.htm` as a page written the way an HTML page is written, outside `assets/`
 * (a file there is one the app shows or serves, so `assets/help.html` is no page).
 */
export function isAppPagePath(path: string): boolean {
  return /\.(ui|html?)$/i.test(path) && !/^assets\//i.test(path);
}

/** A `<script type>` that is the app's code: none, or JavaScript's or Python's (core's scriptLanguage). */
const CODE_TYPES = new Set(['', 'module', 'javascript', 'text/javascript', 'application/javascript', 'text/ecmascript', 'application/ecmascript', 'python', 'text/python', 'text/x-python', 'application/python', 'application/x-python']);

/** An attribute's value in a tag's attribute text, quoted or not; undefined when it is not written. */
function attributeValue(attributes: string, name: string): string | undefined {
  const m = new RegExp(String.raw`(?:^|\s)${name}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>\x60]+))`, 'i').exec(attributes);
  return m ? (m[1] ?? m[2] ?? m[3]) : undefined;
}

/**
 * The files of code a page names, as written, in order: `<script src="main.js">`, and `<logic src>` as a page made
 * before writes it. Passed over: what is in an HTML comment, a script that is data (`type="application/json"`), one
 * from another site, and the runtime's own loader (`softn.js`).
 */
export function pageLogicSources(page: string): string[] {
  const out: string[] = [];
  const text = page.replace(/<!--[\s\S]*?(?:-->|$)/g, '');
  for (const m of text.matchAll(/<(script|logic)(?=[\s/>])((?:[^>"']|"[^"]*"|'[^']*')*)>/gi)) {
    const src = attributeValue(m[2], 'src')?.trim();
    if (!src) continue;
    if (m[1].toLowerCase() === 'script' && (!CODE_TYPES.has((attributeValue(m[2], 'type') ?? '').trim().toLowerCase()) || /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(src) || /(?:^|\/)softn\.js$/i.test(src.split(/[?#]/)[0]))) continue;
    out.push(src);
  }
  return out;
}

/** `relative` from the file at `base`, as a path of the app; null when it would leave the app or names none. */
function resolveInApp(base: string, relative: string): string | null {
  const rel = relative.replace(/\\/g, '/');
  if (rel.startsWith('/') || /^[A-Za-z]:\//.test(rel)) return null;
  const parts = base.split('/').slice(0, -1);
  for (const part of rel.split('/')) {
    if (!part || part === '.') continue;
    if (part === '..') {
      if (!parts.length) return null;
      parts.pop();
    } else parts.push(part);
  }
  return parts.length ? parts.join('/') : null;
}

/**
 * Logic written as a JavaScript module, read as the script SoftN runs (core's moduleSyntaxAsScript): an app's logic is
 * one script, so `export` before a declaration is dropped, `export { a }` is nothing, and `import { a } from "./b.js"`
 * is `import "./b.js"`, which places that file's code. Line for line, so a line is still the author's.
 */
export function moduleSyntaxAsScript(code: string): string {
  if (!/\b(?:export|import)\b/.test(code)) return code;
  return code
    .replace(/^([ \t]*)export[ \t]+default[ \t]+(?=(?:async[ \t]+)?function[ \t]*\*?[ \t]*[A-Za-z_$]|class[ \t]+[A-Za-z_$])/gm, '$1')
    .replace(/^([ \t]*)export[ \t]+(?=(?:async[ \t]+)?function\b|class\b|const\b|let\b|var\b)/gm, '$1')
    .replace(/^([ \t]*)export[ \t]+default[ \t]+[A-Za-z_$][\w$]*[ \t]*;?[ \t]*$/gm, '$1')
    .replace(/^([ \t]*)export[ \t]*\{[^}\n]*\}[ \t]*;?[ \t]*$/gm, '$1')
    .replace(/^([ \t]*)(?:import|export)[ \t]*\{([^}\n]*)\}[ \t]*from[ \t]*(["'])((?:\.{1,2})?\/[^"'\n]+)\3[ \t]*;?[ \t]*$/gm, (line, indent: string, names: string, quote: string, path: string) =>
      /\bas\b/.test(names) ? line : `${indent}import ${quote}${path}${quote}`,
    );
}

/** A whole-file `import "./x.js"` line of logic; group 2 is the path as written. */
const LOGIC_IMPORT_LINE = /^[ \t]*import[ \t]+(["'])([^"'\r\n]+)\1[ \t]*;?[ \t]*\r?$/gm;

/** The app paths the logic file at `path` imports: from that file for `./` and `../`, from the app's root otherwise. */
export function logicImportPaths(source: string, path: string): string[] {
  const out: string[] = [];
  for (const m of moduleSyntaxAsScript(source).matchAll(LOGIC_IMPORT_LINE)) {
    const raw = m[2];
    if (/^https?:\/\//i.test(raw)) continue;
    const resolved = raw.startsWith('./') || raw.startsWith('../') ? resolveInApp(path, raw) : resolveInApp('x', raw);
    if (resolved) out.push(resolved);
  }
  return out;
}

/**
 * The `.js` files that are the app's code: those its pages link with `<script src>` or `<logic src>`, and what those
 * import, followed. A `.js` nothing links is one the app carries (a library a page loads for itself, a service worker),
 * not code it runs (Studio's linkedScripts).
 */
export function linkedScripts(texts: ReadonlyMap<string, string>): Set<string> {
  const linked = new Set<string>();
  const follow = (path: string): void => {
    if (linked.has(path) || !/\.js$/i.test(path)) return;
    const text = texts.get(path);
    if (text === undefined) return;
    linked.add(path);
    for (const imported of logicImportPaths(text, path)) follow(imported);
  };
  for (const [path, text] of texts) {
    if (!isAppPagePath(path)) continue;
    for (const src of pageLogicSources(text)) {
      const resolved = resolveInApp(path, src);
      if (resolved) follow(resolved);
    }
  }
  return linked;
}

/** The app's pages and `.js` files as text, keyed by their path in the app (what linkedScripts reads). */
function scriptTexts(files: Array<[string, Uint8Array]>): Map<string, string> {
  const texts = new Map<string, string>();
  const decoder = new TextDecoder();
  for (const [path, data] of files) if (isAppPagePath(path) || /\.js$/i.test(path)) texts.set(path, decoder.decode(data));
  return texts;
}

/** The manifest's paths under `group`, as strings. */
function listedIn(manifest: SoftnManifest | null, group: string): string[] {
  const list = manifest?.files?.[group];
  return Array.isArray(list) ? list.filter((p): p is string => typeof p === 'string') : [];
}

type Group = 'ui' | 'logic' | 'server' | 'xdb' | 'assets';

/**
 * Each file's group in the manifest, as Studio's export files it: a page is `ui` (unless the manifest lists it under
 * `assets`); `.logic` and `.py` are `logic`, and a `.js` when a page links it, logic imports it or the manifest lists
 * it there; server logic is `server`; seed records `xdb`; and `assets` is the assets/ folder and what the manifest
 * lists there. Anything else is in no group.
 */
function fileGroups(files: Array<[string, Uint8Array]>, manifest: SoftnManifest | null): Map<string, Group> {
  const linked = linkedScripts(scriptTexts(files));
  const listedAssets = new Set(listedIn(manifest, 'assets'));
  const listedLogic = new Set(listedIn(manifest, 'logic'));
  const groups = new Map<string, Group>();
  for (const [path] of files) {
    const server = path.startsWith('server/');
    let group: Group | null = null;
    if (server && /\.(logic|py)$/i.test(path)) group = 'server';
    else if (isAppPagePath(path) && !listedAssets.has(path)) group = 'ui';
    else if (!server && (linked.has(path) || (!listedAssets.has(path) && (/\.(logic|py)$/i.test(path) || (/\.js$/i.test(path) && listedLogic.has(path)))))) group = 'logic';
    else if (/\.xdb$/i.test(path)) group = 'xdb';
    else if (path.startsWith('assets/') || listedAssets.has(path)) group = 'assets';
    if (group) groups.set(path, group);
  }
  return groups;
}

/** An app folder as a key: '' is the project root, else `a/b` (no slashes at the ends). */
export function appKey(folder: string | undefined | null): string {
  return normalizePath(folder ?? '/');
}

/** Check every destination before installing the first starter file. An existing folder may contain unrelated work. */
export function starterFolderProblem(vfs: Vfs, folder: string, files: readonly string[]): string | null {
  const root = appKey(folder);
  if (!root || folder.split(/[\\/]/).includes('..')) return 'Choose a folder inside the project.';
  if (vfs.exists(`${root}/manifest.json`)) return `${root}/ already holds an app (it has a manifest.json).`;
  for (const file of files) {
    const path = `${root}/${file}`;
    if (vfs.exists(path)) return `${path} already exists. Choose another folder to keep your work.`;
    for (let dir = parentOf(path); dir; dir = parentOf(dir)) {
      if (vfs.stat(dir)?.type === 'file') return `${dir} is a file. Choose another folder.`;
    }
  }
  return null;
}

function inApp(root: string, rel: string): string {
  return `/${root ? `${root}/` : ''}${rel}`;
}

/** How an app folder reads in messages. */
export function appLabel(root: string): string {
  return root ? `${root}/` : 'the project root';
}

export function readManifest(vfs: Vfs, root = ''): SoftnManifest | null {
  try {
    const parsed = JSON.parse(vfs.readText(inApp(root, 'manifest.json'))) as unknown;
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as SoftnManifest) : null;
  } catch {
    return null;
  }
}

/** Whether `value` is a plain JSON object (not null, not an array). */
function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/** Valid embedded backend runtimes supported by SoftN Container v2. */
const BACKEND_RUNTIMES = new Set(['javascript', 'typescript', 'php', 'rust', 'python']);
const SQLITE_MAGIC = 'SQLite format 3\0';

function isSqliteHeader(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 16) return false;
  for (let i = 0; i < SQLITE_MAGIC.length; i++) {
    if (bytes[i] !== SQLITE_MAGIC.charCodeAt(i)) return false;
  }
  return true;
}

/** Is this folder a SoftN app? (A manifest.json whose `main` is a page, a v2 SSR entry with `backend`, or a sibling `applicationRuntime` extension app.) */
export function isSoftnApp(vfs: Vfs, root = ''): boolean {
  const manifest = readManifest(vfs, root);
  if (!manifest) return false;
  if (isRecord(manifest.applicationRuntime)) return true;
  if (typeof manifest.main !== 'string' || !manifest.main.trim()) return false;
  if (isAppPagePath(manifest.main)) return true;
  if ((manifest.engine === 2 || manifest.container === true || isRecord(manifest.backend)) && isRecord(manifest.backend)) {
    return !/\.ui$/i.test(manifest.main);
  }
  return false;
}

/** SoftN's manifest-based Container v2 selection (includes sibling `applicationRuntime` extension apps). */
export function isWebApp(vfs: Vfs, root = ''): boolean {
  const manifest = readManifest(vfs, root);
  if (!manifest) return false;
  if (isRecord(manifest.applicationRuntime)) return true;
  if (typeof manifest.main !== 'string') return false;
  if (/\.ui$/i.test(manifest.main)) return false;
  if (manifest.engine === 2 || manifest.container === true) {
    return /\.html?$/i.test(manifest.main) || isRecord(manifest.backend);
  }
  if (isRecord(manifest.backend)) return true;
  return false;
}

/** Every SoftN app folder in the project, the root first. */
export function findApps(vfs: Vfs): string[] {
  const roots: string[] = [];
  if (isSoftnApp(vfs, '')) roots.push('');
  for (const entry of vfs.walk('/', { limit: 20_000 }).entries) {
    if (entry.type !== 'file' || !entry.path.endsWith('/manifest.json')) continue;
    const root = entry.path.slice(0, -'/manifest.json'.length);
    if (isSoftnApp(vfs, root)) roots.push(root);
  }
  return roots;
}

/**
 * The apps a project has, for the model, each by its name and folder: "my shopping list app" is none of the file names it
 * is shown, and a small model asked to change one made another instead. Empty where there are none.
 */
export function appsMade(vfs: Vfs, most = 12): string {
  const apps = findApps(vfs);
  if (!apps.length) return '';
  const named = apps.slice(0, most).map((root) => {
    const name = readManifest(vfs, root)?.name;
    return `"${typeof name === 'string' && name.trim() ? name.trim().slice(0, 80) : root.split('/').pop()}" in ${appLabel(root)}`;
  });
  return `SoftN apps made already: ${named.join(', ')}${apps.length > most ? `, and ${apps.length - most} more` : ''}. To change or fix one of them, read its own files and edit those: no example is needed.`;
}

/** The app a folder is, or is inside of; null for a folder of no app (the project root's own app holds every other). */
export function appHolding(vfs: Vfs, folder: string): string | null {
  const parts = appKey(folder).split('/').filter(Boolean);
  for (let n = parts.length; n > 0; n--) if (isSoftnApp(vfs, parts.slice(0, n).join('/'))) return parts.slice(0, n).join('/');
  return null;
}

export function isSoftnProject(vfs: Vfs): boolean {
  return findApps(vfs).length > 0;
}

/**
 * The innermost SoftN app folder that owns the project file at `path` (no leading slash), or null.
 * Unlike [`softnAppOf`], this matches any file belonging to the app (such as `manifest.json`, `.sql`,
 * `.db`, `db/*.json`, scripts, or assets), while still excluding `builder/` and the root `uploads/`.
 */
export function softnOwnerApp(vfs: Vfs, path: string, apps = findApps(vfs)): string | null {
  const file = path.replace(/^\/+/, '');
  const root = apps.filter((r) => r === '' || file.startsWith(`${r}/`)).sort((a, b) => b.length - a.length)[0];
  if (root === undefined) return null;
  const rel = root ? file.slice(root.length + 1) : file;
  const first = rel.split('/')[0];
  if (first === 'builder' || (root === '' && first === 'uploads')) return null;
  return root;
}

/**
 * The app whose page the project file at `path` is (no leading slash), or null: an app's `index.html` is a page of the
 * app, shown as the app, not a web page of the project. The innermost app holding the file is its app, and a file it
 * keeps out of itself (assets/, builder/, the project's uploads/) is no page of it.
 */
export function softnAppOf(vfs: Vfs, path: string, apps = findApps(vfs)): string | null {
  const root = softnOwnerApp(vfs, path, apps);
  if (root === null) return null;
  const file = path.replace(/^\/+/, '');
  const rel = root ? file.slice(root.length + 1) : file;
  return isAppPagePath(rel) ? root : null;
}

/** `text` as a sentence starts: its first letter a capital. */
const sentence = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/**
 * The app a request means: the one named, or the only one there is. Why there is none is a sentence of its own, as the
 * chat shows it after /softn or Export .softn (and a tool's error says it).
 */
export function resolveApp(vfs: Vfs, requested?: unknown): { ok: true; root: string } | { ok: false; reason: string } {
  const apps = findApps(vfs);
  if (typeof requested === 'string' && requested.trim()) {
    const root = appKey(requested.replace(/\/manifest\.json$/i, ''));
    if (isSoftnApp(vfs, root)) return { ok: true, root };
    return { ok: false, reason: sentence(`${appLabel(root)} is not a SoftN app (it needs a manifest.json whose "main" is its main page, such as "index.html"). Apps here: ${apps.length ? apps.map(appLabel).join(', ') : 'none'}`) };
  }
  if (apps.length === 1) return { ok: true, root: apps[0] };
  if (!apps.length) return { ok: false, reason: 'There is no SoftN app in this project yet (a folder whose manifest.json names its main page, such as "index.html", as "main")' };
  return { ok: false, reason: `This project has several SoftN apps; say which with \`app\`: ${apps.map(appLabel).join(', ')}` };
}

/** Python logic or JavaScript logic: one app is one or the other. */
export function usesPython(vfs: Vfs, root = ''): boolean {
  return appFiles(vfs, root).some(([p]) => /\.py$/i.test(p) && !p.startsWith('server/'));
}

/**
 * The writing guide for the app at `root`: Python's where it is an app whose logic is Python, else JavaScript's. With no
 * app there yet, a new one is written in JavaScript (Python only where the person asks for it, as the Agent's
 * instructions say): a project's own .py files had chosen it before there was an app, and every new project has one (the
 * starter's hello.py), so the first app of each was given the Python guide ("this project's logic language"), and a model
 * wrote its game's logic in main.py and tested it in code_run's Python.
 */
export function guideFor(vfs: Vfs, root = ''): string {
  if (isWebApp(vfs, root)) return webGuide;
  return findApps(vfs).includes(root) && usesPython(vfs, root) ? SOFTN_GUIDE_PYTHON : SOFTN_GUIDE_JAVASCRIPT;
}

/**
 * The app's files, relative to its folder: everything below it but editor
 * state, dependency folders, dotfiles, and other apps nested inside it.
 */
export function appFiles(vfs: Vfs, root = ''): Array<[string, Uint8Array]> {
  const prefix = root ? `${root}/` : '';
  const nested = findApps(vfs).filter((r) => r !== root && (root === '' || r.startsWith(prefix)));
  return vfs
    .files()
    .filter(([path]) => path.startsWith(prefix) && !nested.some((n) => path.startsWith(`${n}/`)))
    .map(([path, data]) => [path.slice(prefix.length), data] as [string, Uint8Array])
    .filter(([path]) => {
      const segs = path.split('/');
      if (segs[0] === 'builder') return false;
      // Uploads to the project are not the app's (an app at the root would otherwise ship them).
      if (root === '' && segs[0] === 'uploads') return false;
      return !segs.some((s, i) => s.startsWith('.') || (i < segs.length - 1 && IGNORED_DIRS.has(s)));
    });
}

/** The manifest as a bundle carries it: `main`, `version` and `files` made true. */
export function normalizedManifest(vfs: Vfs, root = ''): SoftnManifest {
  const read = readManifest(vfs, root);
  const manifest: SoftnManifest = { ...(read ?? {}) };
  const appFileList = appFiles(vfs, root);
  const files = appFileList.map(([p]) => p);
  if (typeof manifest.main !== 'string' || !manifest.main) {
    const extEntry =
      isRecord(manifest.applicationRuntime) && typeof manifest.applicationRuntime.entry === 'string'
        ? manifest.applicationRuntime.entry.trim()
        : '';
    manifest.main =
      extEntry ||
      (typeof manifest.entry === 'string' && manifest.entry
        ? manifest.entry
        : ([MAIN_PAGE, 'ui/main.ui'].find((p) => files.includes(p)) ?? files.find(isAppPagePath) ?? MAIN_PAGE));
  }
  delete manifest.entry;
  if (typeof manifest.version !== 'string' || !manifest.version) manifest.version = '1.0.0';
  if (typeof manifest.name !== 'string' || !manifest.name.trim()) manifest.name = root ? root.split('/').pop()! : 'SoftN app';
  // A web bundle carries its original module graph and any prepared component source.
  // Its optional files index is author metadata, not the classic renderer's file groups.
  if (isWebApp(vfs, root)) return manifest;
  const groups: Record<string, string[]> = { ui: [], logic: [], xdb: [], assets: [] };
  const listedLogic = listedIn(read, 'logic');
  for (const [path, group] of fileGroups(appFileList, read)) (groups[group] ??= []).push(path);
  // Logic keeps the order the author gave it (helpers before the entry).
  groups.logic.sort((a, b) => {
    const ia = listedLogic.indexOf(a);
    const ib = listedLogic.indexOf(b);
    return (ia < 0 ? Infinity : ia) - (ib < 0 ? Infinity : ib) || (a < b ? -1 : 1);
  });
  if (!groups.server?.length) delete groups.server;
  manifest.files = { ...(typeof manifest.files === 'object' && manifest.files ? manifest.files : {}), ...groups };
  return manifest;
}

/** The .softn bytes: a flat zip, manifest.json at the root. */
export function buildSoftn(vfs: Vfs, root = ''): Uint8Array {
  const tree: Record<string, Uint8Array> = {};
  for (const [path, data] of appFiles(vfs, root)) tree[path] = data;
  tree['manifest.json'] = new TextEncoder().encode(`${JSON.stringify(normalizedManifest(vfs, root), null, 2)}\n`);
  return zipSync(tree, { level: 6 });
}

export function softnFileName(vfs: Vfs, root: string, fallback: string): string {
  const manifest = normalizedManifest(vfs, root);
  return `${String(manifest.name || fallback).replace(/[^\w.-]+/g, '-').replace(/^-+|-+$/g, '') || 'app'}.softn`;
}

export function downloadSoftn(vfs: Vfs, root: string, fallbackName: string): string {
  const name = softnFileName(vfs, root, fallbackName);
  const url = URL.createObjectURL(new Blob([buildSoftn(vfs, root) as BlobPart], { type: 'application/zip' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return name;
}

/** The starters' own titles (knowledge.ts), which a page made from one may keep by oversight. */
const STARTER_TITLES = ['Kept list', 'Work it out', 'Tea timer', 'Trail log', 'Practice set', 'Reading log', 'SQLite Tracker', 'Repair Desk', 'Rock Paper Scissors'];

const pageHeads = (html: string) => [...html.matchAll(/<(title|h1)\b[^>]*>([^<]{1,60})<\/\1>/gi)].map((m) => m[2].trim().toLowerCase());

/** The starter's title a page still has in its <title> or <h1>, where the app is called something else. */
function starterTitle(html: string, name: string): string | null {
  const heads = pageHeads(html);
  return STARTER_TITLES.find((title) => !name.toLowerCase().includes(title.toLowerCase()) && heads.includes(title.toLowerCase())) ?? null;
}

/**
 * Unpack a .softn into a new folder of the project and return that folder.
 * A bundle is flat (manifest.json at its root); one wrapped in a single
 * folder is accepted too. Paths that would leave the folder are dropped.
 */
/**
 * What an app has left of the example it was copied from: its `name`, though its page has another heading; the heading
 * of its `page`; or both, as it came (`copy`). Half of the apps Ajax made of a starter stood in the list of apps as
 * "Trail log", their page headed rightly.
 */
export function leftOfExample(vfs: Vfs, root: string): { title: string; left: 'name' | 'page' | 'copy' } | null {
  const manifest = readManifest(vfs, root);
  const name = typeof manifest?.name === 'string' ? manifest.name.trim() : '';
  const main = typeof manifest?.main === 'string' ? inApp(root, normalizePath(manifest.main)) : '';
  const html = /\.html?$/i.test(main) && vfs.exists(main) ? vfs.readText(main) : '';
  const named = STARTER_TITLES.find((title) => title.toLowerCase() === name.toLowerCase());
  const title = named ?? starterTitle(html, name);
  if (!title) return null;
  return { title, left: !named ? 'page' : pageHeads(html).some((head) => head && head !== named.toLowerCase()) ? 'name' : 'copy' };
}

export function importSoftn(vfs: Vfs, bytes: Uint8Array, fileName: string, parent = '', own = false): { root: string; files: number; name: string } {
  let entries: Record<string, Uint8Array>;
  try {
    entries = unzipChecked(bytes);
  } catch (error) {
    throw new Error(`${fileName} is not a .softn (zip) file: ${(error as Error).message}`);
  }
  const names = Object.keys(entries).filter((n) => !n.endsWith('/'));
  let prefix = '';
  if (!names.includes('manifest.json')) {
    const wrapped = names.find((n) => /^[^/]+\/manifest\.json$/.test(n));
    if (!wrapped) throw new Error(`${fileName} has no manifest.json: it is not a SoftN app`);
    prefix = wrapped.slice(0, -'manifest.json'.length);
  }
  let manifestName = '';
  try {
    manifestName = String((JSON.parse(new TextDecoder().decode(entries[`${prefix}manifest.json`])) as SoftnManifest).name ?? '');
  } catch {
    throw new Error(`${fileName}: manifest.json is not valid JSON`);
  }
  const cleaned = (manifestName || fileName.replace(/\.softn$/i, '')).replace(/[^\w.-]+/g, '-').replace(/^[.-]+|[.-]+$/g, '');
  const base = !cleaned || cleaned === '.' || cleaned === '..' ? 'app' : cleaned;
  const parentKey = appKey(parent);
  // (`own`: the folder named is to be the app's own, not one to put it in; there already, it goes inside)
  let root = own && parentKey && !vfs.exists(`/${parentKey}`) ? parentKey : parentKey ? `${parentKey}/${base}` : base;
  for (let n = 2; vfs.exists(`/${root}`); n++) root = parentKey ? `${parentKey}/${base}-${n}` : `${base}-${n}`;
  let count = 0;
  for (const name of names) {
    if (!name.startsWith(prefix)) continue;
    const rawRel = name.slice(prefix.length);
    if (rawRel.split(/[\\/]/).includes('..')) continue;
    const rel = normalizePath(rawRel);
    if (!rel) continue;
    vfs.writeFile(`/${root}/${rel}`, entries[name], { parents: true });
    count++;
  }
  return { root, files: count, name: manifestName || base };
}

/**
 * A short account of an app for the agent: its name, main page and files,
 * so it can decide what to read before changing or recreating it.
 */
export function describeApp(vfs: Vfs, root: string): string {
  const manifest = readManifest(vfs, root);
  const files = appFiles(vfs, root);
  const shown = files.slice(0, 60).map(([path, data]) => `  ${path} (${data.byteLength.toLocaleString()} bytes)`);
  if (files.length > shown.length) shown.push(`  … and ${files.length - shown.length} more`);
  const name = typeof manifest?.name === 'string' ? manifest.name : appLabel(root);
  const extRt = isRecord(manifest?.applicationRuntime) ? manifest.applicationRuntime : null;
  const main =
    typeof manifest?.main === 'string' && manifest.main
      ? manifest.main
      : typeof extRt?.entry === 'string' && extRt.entry
        ? extRt.entry
        : '(none)';
  const rtTag = typeof extRt?.id === 'string' && extRt.id ? `, runtime ${extRt.id}` : '';
  return [`SoftN app "${name}" in ${appLabel(root)}: main ${main}${rtTag}, ${files.length} files`, ...shown].join('\n');
}

/** What Studio's validator would say before the app is even rendered. Paths are the app's own. */
export function checkProject(vfs: Vfs, root = ''): Finding[] {
  const out: Finding[] = [];
  const err = (file: string, message: string) => out.push({ level: 'error', file, message });
  const warn = (file: string, message: string) => out.push({ level: 'warning', file, message });
  let manifest: SoftnManifest | null = null;
  if (!vfs.exists(inApp(root, 'manifest.json'))) {
    err('manifest.json', `missing: a SoftN app needs manifest.json at the root of ${appLabel(root)}`);
  } else {
    try {
      manifest = JSON.parse(vfs.readText(inApp(root, 'manifest.json'))) as SoftnManifest;
    } catch (error) {
      err('manifest.json', `not valid JSON: ${(error as Error).message}`);
    }
  }
  const files = appFiles(vfs, root);
  const present = new Set(files.map(([p]) => p));
  if (manifest && isWebApp(vfs, root)) {
    const appRuntime = readApplicationRuntime(manifest, present);
    for (const msg of appRuntime.errors) err('manifest.json', msg);
    for (const msg of appRuntime.warnings) warn('manifest.json', msg);

    let frontendRoot = '';
    if (manifest.frontendRoot !== undefined && manifest.frontendRoot !== null) {
      if (typeof manifest.frontendRoot !== 'string') {
        err('manifest.json', '`frontendRoot` must be a string path.');
      } else {
        const cleanFe = manifest.frontendRoot.trim().replace(/^\/+|\/+$/g, '');
        if (cleanFe) {
          if (isUnsafeArchiveRelPath(cleanFe)) err('manifest.json', `\`frontendRoot\` is not a safe relative folder path: ${manifest.frontendRoot}`);
          else frontendRoot = cleanFe;
        }
      }
    }
    const rawMain = typeof manifest.main === 'string' ? manifest.main.trim() : '';
    const mainPath = rawMain ? normalizePath(rawMain) : appRuntime.runtime?.entry ?? '';
    const mainUnderFeRoot = frontendRoot && mainPath ? normalizePath(`${frontendRoot}/${mainPath}`) : '';
    if (!mainPath && manifest.applicationRuntime === undefined) {
      err('manifest.json', `Entry page ${manifest.main} is missing.`);
    } else if (mainPath && !present.has(mainPath) && !(mainUnderFeRoot && present.has(mainUnderFeRoot))) {
      err('manifest.json', `Entry ${manifest.applicationRuntime !== undefined ? 'file' : 'page'} ${manifest.main ?? mainPath} is missing.`);
    }
    if (typeof manifest.name !== 'string' || !manifest.name.trim()) warn('manifest.json', 'Give this app a name for the library.');
    // Validate optional embedded Container v2 backend configuration
    if (manifest.backend !== undefined) {
      if (!isRecord(manifest.backend)) {
        err('manifest.json', '`backend` must be an object with `runtime` and `entry`.');
      } else {
        const runtime = typeof manifest.backend.runtime === 'string' ? manifest.backend.runtime.toLowerCase() : '';
        if (!BACKEND_RUNTIMES.has(runtime)) {
          err('manifest.json', `\`backend.runtime\` must be one of: ${[...BACKEND_RUNTIMES].join(', ')}.`);
        }
        const entry = typeof manifest.backend.entry === 'string' ? normalizePath(manifest.backend.entry) : '';
        if (!entry) {
          err('manifest.json', '`backend.entry` must name the backend entry file (e.g. "backend/server.js").');
        } else if (!present.has(entry)) {
          err('manifest.json', `\`backend.entry\` names ${entry}, which does not exist in the app.`);
        }
        if (manifest.backend.routes !== undefined && (!Array.isArray(manifest.backend.routes) || !manifest.backend.routes.every((r) => typeof r === 'string'))) {
          err('manifest.json', '`backend.routes` must be an array of route prefixes (e.g. ["/api/"]).');
        }
      }
    }
    // Validate optional XDB SQLite databases configuration
    if (manifest.databases !== undefined) {
      if (!Array.isArray(manifest.databases)) {
        err('manifest.json', '`databases` must be an array of SQLite database definitions.');
      } else {
        for (const entry of manifest.databases) {
          if (!isRecord(entry)) {
            err('manifest.json', 'Each item in `databases` must be an object (e.g. { "name": "app", "engine": "sqlite", "file": "app.db" }).');
            continue;
          }
          const name = typeof entry.name === 'string' ? entry.name.trim() : '';
          const file = typeof entry.file === 'string' ? normalizePath(entry.file) : '';
          if (!name && !file) {
            err('manifest.json', 'Each database entry needs a `name` (e.g. "app") or `file` (e.g. "app.db").');
          }
          if (typeof entry.seedSql === 'string' && entry.seedSql.trim()) {
            const sqlSpec = entry.seedSql.trim();
            const looksInline = /^\s*(?:--[^\n]*\n|\/\*[\s\S]*?\*\/\s*)*(?:CREATE|INSERT|UPDATE|DELETE|ALTER|DROP|PRAGMA|BEGIN|WITH|REPLACE)\b/i.test(sqlSpec);
            if (!looksInline && !present.has(normalizePath(sqlSpec))) {
              err('manifest.json', `\`databases[].seedSql\` names ${sqlSpec}, which does not exist in the app.`);
            }
          }
          if (typeof entry.seedJson === 'string' && entry.seedJson.trim()) {
            const seedPath = normalizePath(entry.seedJson.trim());
            if (!present.has(seedPath)) {
              err('manifest.json', `\`databases[].seedJson\` names ${seedPath}, which does not exist in the app.`);
            } else {
              try {
                JSON.parse(vfs.readText(inApp(root, seedPath)));
              } catch (error) {
                err(seedPath, `not valid JSON: ${(error as Error).message}`);
              }
            }
          }
          if (entry.migrations !== undefined) {
            if (!Array.isArray(entry.migrations)) {
              err('manifest.json', '`databases[].migrations` must be an array.');
            } else {
              const seenVersions = new Set<number>();
              let prevVersion = 0;
              let maxVersion = 0;
              for (const mig of entry.migrations) {
                if (!isRecord(mig)) {
                  err('manifest.json', 'Each item in `databases[].migrations` must be an object.');
                  continue;
                }
                const ver = mig.version;
                if (typeof ver !== 'number' || !Number.isInteger(ver) || ver < 1) {
                  err('manifest.json', '`databases[].migrations[].version` must be a positive integer.');
                } else {
                  if (seenVersions.has(ver)) err('manifest.json', `\`databases[].migrations\` contains duplicate version ${ver}.`);
                  if (ver < prevVersion) err('manifest.json', `\`databases[].migrations\` must be ordered by ascending version (found ${ver} after ${prevVersion}).`);
                  seenVersions.add(ver);
                  prevVersion = ver;
                  if (ver > maxVersion) maxVersion = ver;
                }
                const hasFile = typeof mig.file === 'string' && mig.file.trim().length > 0;
                const hasSql = typeof mig.sql === 'string' && mig.sql.trim().length > 0;
                if (!hasFile && !hasSql) err('manifest.json', 'Each migration must specify a `file` or inline `sql`.');
                if (hasFile) {
                  const migFile = normalizePath((mig.file as string).trim());
                  if (!present.has(migFile)) err('manifest.json', `\`databases[].migrations[].file\` names ${migFile}, which does not exist in the app.`);
                }
              }
              if (typeof entry.schemaVersion === 'number' && Number.isInteger(entry.schemaVersion) && maxVersion > entry.schemaVersion) {
                err('manifest.json', `\`databases[].schemaVersion\` (${entry.schemaVersion}) is lower than highest migration version (${maxVersion}).`);
              }
            }
          }
        }
      }
    }
    const runtimeVue = present.has('vendor/vue.js');
    // (The app's own code: a library's is as its authors wrote it, and is not the agent's to change.)
    const ownCode = (path: string, bytes: Uint8Array): boolean =>
      /\.(?:m?[jt]s|[jt]sx|html?)$/i.test(path) && !/^(?:server|backend|private|__softn_generated__)\/|(?:^|\/)(?:vendors?|node_modules)\/|\.min\.m?js$/i.test(path) && bytes.byteLength <= 300_000;
    const given = [...files].filter(([path, bytes]) => ownCode(path, bytes)).flatMap(([path]) => (/\.html?$/i.test(path) ? pageGivesAll : givesAll)(vfs.readText(inApp(root, path))));
    const texts = [...files].filter(([path, bytes]) => /\.(?:m?[jt]sx?|html?|vue|css|json|php|py|rs)$/i.test(path) && bytes.byteLength <= 300_000).map(([path, bytes]) => [path, vfs.readText(inApp(root, path)), ownCode(path, bytes)] as const);
    const example = leftOfExample(vfs, root);
    if (example?.left === 'name') warn('manifest.json', `the app is still named "${example.title}", after the example it was made from, and the user's list of apps shows it so: give it its own "name" and "description".`);
    const own = texts.filter(([, , mine]) => mine).map(([path, text]): [string, string] => [path, text]);
    const all = texts.map(([, text]) => text);
    for (const { path, line, message } of [...notImported(own), ...missingIds(own, all), ...neverSaved(own, all), ...unsetData(own, all), ...unknownField(own, all), ...wipesSaved(own)]) warn(path, `line ${line}: ${message}`);
    const backendEntry = isRecord(manifest.backend) && typeof manifest.backend.entry === 'string' ? normalizePath(manifest.backend.entry) : null;
    for (const [path, bytes] of files) {
      if (/\.(?:db|sqlite|sqlite3)$/i.test(path) && bytes.byteLength > 0 && !isSqliteHeader(bytes)) {
        err(path, 'Not a valid SQLite 3 database file (missing SQLite format 3 header).');
      }
      if (/\.(?:sql|php|rs|py|m?[jt]sx?)$/i.test(path) && !/(?:^|\/)(?:vendors?|node_modules)\//i.test(path) && bytes.byteLength <= 300_000) {
        const kind = /\.(sql|php|rs|py)$/i.exec(path)?.[1].toLowerCase() as 'sql' | 'php' | 'rs' | 'py' | undefined;
        const clock = sqlClock(vfs.readText(inApp(root, path)), kind ?? 'js');
        if (clock) warn(path, `line ${clock.line}: ${clock.message}`);
      }
      if (path === backendEntry && /\.(?:py|m?[jt]s)$/i.test(path) && bytes.byteLength <= 300_000) {
        const python = /\.py$/i.test(path);
        const folder = path.slice(0, path.lastIndexOf('/') + 1);
        const beside = new Set([...present].filter((p) => p !== path && p.startsWith(folder) && /\.py$/i.test(p)).map((p) => p.slice(folder.length).split('/')[0].replace(/\.py$/i, '')));
        for (const { line, message } of backendHabits(vfs.readText(inApp(root, path)), python ? 'python' : 'script', beside)) err(path, `line ${line}: ${message}`);
      }
      if (/^(?:server|backend|private|__softn_generated__)\//i.test(path)) continue;
      if (/\.vue$/i.test(path) && !present.has(`__softn_generated__/${path}.js`)) {
        err(path, 'This component needs its prepared JavaScript module. Export it from SoftN Studio or Builder, or write it as a .js module (h(…) for its template).');
      }
      if (ownCode(path, bytes)) {
        const text = vfs.readText(inApp(root, path));
        const habits = /\.html?$/i.test(path) ? pageHabits(text, runtimeVue, given) : [...scriptHabits(text, runtimeVue, given), ...(/x$/i.test(path) ? jsxHabits(text) : [])];
        for (const { line, message } of habits) warn(path, `line ${line}: ${message}`);
        const cut = /\.html?$/i.test(path) ? pageIsCut(text) : null;
        if (cut) err(path, cut);
      }
      if (/\.html?$/i.test(path)) {
        const title = starterTitle(vfs.readText(inApp(root, path)), typeof manifest.name === 'string' ? manifest.name : '');
        if (title) warn(path, `the page is still headed "${title}", the title of the example it was made from: give it this app's own title, and its first lines of text with it.`);
        for (const src of pageLogicSources(vfs.readText(inApp(root, path)))) {
          const url = src.split(/[?#]/)[0];
          // (from the site's root: the app's own, or its `frontendRoot`)
          const places = url.startsWith('/') ? ['', frontendRoot && `${frontendRoot}/`].map((folder) => resolveInApp('index.html', folder + url.slice(1))) : [resolveInApp(path, url)];
          if (url && !places.some((script) => script && present.has(script))) err(path, `Script ${src} is missing from the app.`);
        }
      }
    }
    return out;
  }
  const groups = fileGroups(files, manifest && typeof manifest === 'object' ? manifest : null);
  if (manifest) {
    if (typeof manifest.name !== 'string' || !manifest.name.trim()) err('manifest.json', '`name` must be a non-empty string');
    if (typeof manifest.version !== 'string') warn('manifest.json', '`version` is missing; export will use "1.0.0"');
    if ('entry' in manifest) warn('manifest.json', 'remove `entry`: the runtime reads `main`, never `entry`');
    if (typeof manifest.main !== 'string') err('manifest.json', `\`main\` must name the app's main page, e.g. "${MAIN_PAGE}"`);
    else if (!present.has(manifest.main)) err('manifest.json', `\`main\` names ${manifest.main}, which does not exist`);
    else if (!isAppPagePath(manifest.main)) err('manifest.json', `\`main\` names ${manifest.main}, which is not a page: it names the app's main page, e.g. "${MAIN_PAGE}" (or a .ui page)`);
    const listed = new Set<string>();
    // (a list of files was told "files.0 must be an array of paths", and what it should be took three more tries)
    if (Array.isArray(manifest.files)) err('manifest.json', '`files` is a list: give the files by group instead, { "ui": ["index.html"], "logic": ["app.js"], "assets": ["styles.css"] }');
    else if (manifest.files && typeof manifest.files === 'object') {
      for (const [group, list] of Object.entries(manifest.files)) {
        if (!Array.isArray(list)) {
          err('manifest.json', `\`files.${group}\` must be an array of paths`);
          continue;
        }
        for (const path of list) {
          if (typeof path !== 'string') continue;
          listed.add(path);
          if (!present.has(path)) err('manifest.json', `\`files.${group}\` lists ${path}, which does not exist`);
        }
      }
    } else {
      err('manifest.json', '`files` must list the app\'s files by group: { "ui": [...], "logic": [...] }');
    }
    for (const [path, group] of groups) {
      if (group !== 'assets' && !listed.has(path)) warn(path, `not listed in manifest.json \`files.${group}\` (export adds it)`);
    }
  }
  const logic = [...groups].filter(([, group]) => group === 'logic').map(([path]) => path);
  const js = logic.some((p) => /\.(logic|js)$/i.test(p));
  const py = logic.some((p) => /\.py$/i.test(p));
  if (js && py) err(logic.find((p) => /\.py$/i.test(p))!, 'an app\'s logic is JavaScript (.js or .logic) or Python (.py), never both');
  for (const path of present) {
    if (/\.(json|xdb)$/i.test(path) && path !== 'manifest.json') {
      try {
        JSON.parse(vfs.readText(inApp(root, path)));
      } catch (error) {
        err(path, `not valid JSON: ${(error as Error).message}`);
      }
    }
    if (TEXT_EXT.test(path) && vfs.stat(inApp(root, path))?.size === 0) warn(path, 'empty file');
    // A page's value in quotes is text: `content="Best {best}"` shows "Best {best}" as it is written. A model's snake
    // game showed "Best {best}" and "Speed {level}/10", and it played the game again and again to see them change.
    if (/\.html$/i.test(path)) {
      const text = vfs.readText(inApp(root, path));
      for (const m of text.matchAll(/\s([A-Za-z_@:][\w:.-]*)="([^"\n]*\{\s*[A-Za-z_$][\w$.]*\s*\}[^"\n]*)"/g)) {
        const [, attr, value] = m;
        const line = text.slice(0, m.index).split('\n').length;
        const expr = value
          .split(/(\{\s*[A-Za-z_$][\w$.]*\s*\})/)
          .filter((p) => p !== '')
          .map((p) => (/^\{[\s\S]*\}$/.test(p) ? p.slice(1, -1).trim() : JSON.stringify(p)))
          .join(' + ');
        err(path, `line ${line}: ${attr}="${value}" is shown as it is written: a value in quotes is text, and {…} is read only outside quotes. Write ${attr}={${expr}}`);
      }
    }
  }
  if (present.has('permission.json')) {
    try {
      const perms = (JSON.parse(vfs.readText(inApp(root, 'permission.json'))) as { permissions?: Record<string, { enabled?: unknown }> }).permissions ?? {};
      for (const [cap, value] of Object.entries(perms)) {
        if (!CAPABILITIES.includes(cap)) warn('permission.json', `unknown capability \`${cap}\` (known: ${CAPABILITIES.join(', ')})`);
        else if (value && value.enabled !== undefined && value.enabled !== true && value.enabled !== false) err('permission.json', `\`${cap}.enabled\` must be the boolean true or false`);
      }
    } catch {
      /* reported above */
    }
  }
  return out;
}

/** An event handler written on a component in a page: `<Text @click={…}>` is Text, click, and its line. */
export interface Handler {
  tag: string;
  event: string;
  line: number;
}

/**
 * The event handlers a page writes on its components (tags that begin with a
 * capital): each `@name` among an opening tag's attributes, outside its strings and
 * its `{…}` values.
 */
export function handlersIn(source: string): Handler[] {
  const out: Handler[] = [];
  const open = /<([A-Z][A-Za-z0-9]*)(?=[\s/>])/g;
  for (let m = open.exec(source); m; m = open.exec(source)) {
    const line = source.slice(0, m.index).split('\n').length;
    let depth = 0;
    let quote = '';
    let i = open.lastIndex;
    for (; i < source.length; i++) {
      const c = source[i];
      if (quote) {
        if (c === '\\') i++;
        else if (c === quote) quote = '';
      } else if (c === '"' || c === "'" || c === '`') quote = c;
      else if (c === '{') depth++;
      else if (c === '}') depth = Math.max(0, depth - 1);
      else if (depth === 0 && c === '>') break;
      else if (depth === 0 && c === '@') {
        const name = /^[A-Za-z][A-Za-z0-9]*/.exec(source.slice(i + 1));
        if (name) out.push({ tag: m[1], event: name[0], line });
      }
    }
    open.lastIndex = i;
  }
  return out;
}

/**
 * Syntax errors in the app's JavaScript logic, found by compiling each logic
 * file (`.logic`, and each `.js` the app's pages link) on the Zipp sandbox
 * (the same engine the app runs on). Each is read as the runtime reads it: as a
 * script, its module syntax as what it means there, and its whole-file imports,
 * which the runtime replaces with the files they name, left out (each of those
 * is compiled as a file of its own); line for line, so a line is the author's.
 * The hosted runtime shows such an error inside the preview without reporting
 * it, so this is how the page and the agent learn of it.
 */
export async function checkLogicSyntax(vfs: Vfs, root: string, run: (source: string) => Promise<string | undefined>): Promise<Finding[]> {
  if (isWebApp(vfs, root)) {
    // ESM is linked by the container. Function() below only accepts classic scripts.
    const findings: Finding[] = [];
    for (const [path] of appFiles(vfs, root)) {
      if (!/\.(jsx|vue)$/i.test(path) || /^(?:server|backend|private|__softn_generated__)\//i.test(path)) continue;
      const output = inApp(root, `__softn_generated__/${path}.js`);
      if (!vfs.exists(output)) continue;
      const header = /^\/\/ Generated by SoftN from component source\.\n\/\/ SoftN source SHA-256: ([a-f0-9]{64})\n/.exec(vfs.readText(output));
      if (!header) continue;
      const source = vfs.readText(inApp(root, path)).replace(/^\uFEFF/, '');
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(path + '\0' + source));
      const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
      if (hash !== header[1]) findings.push({ level: 'error', file: path, message: 'The component changed after its JavaScript was generated. Export it again from SoftN Studio or Builder.' });
    }
    // Syntax-check embedded JS backend entry (classic script with handleRequest(req)) if present.
    const manifest = readManifest(vfs, root);
    if (manifest && isRecord(manifest.backend) && String(manifest.backend.runtime ?? '').toLowerCase() === 'javascript' && typeof manifest.backend.entry === 'string') {
      const entry = normalizePath(manifest.backend.entry);
      if (vfs.exists(inApp(root, entry))) {
        try {
          const code = vfs.readText(inApp(root, entry));
          const program = `var src = ${JSON.stringify(code)}; try { Function(src); ""; } catch (e) { String(e && e.message ? e.message : e); }`;
          const errMsg = await run(program);
          // (checkProject says what an import or an export is to be instead, with its line)
          if (errMsg && errMsg.trim() && !backendHabits(code, 'script').length) {
            findings.push({ level: 'error', file: entry, message: `syntax error: ${errMsg.trim()}` });
          }
        } catch {
          /* ignore */
        }
      }
    }
    return findings;
  }
  const sources: Record<string, string> = {};
  const files = appFiles(vfs, root);
  const linked = linkedScripts(scriptTexts(files));
  for (const [path, data] of files) {
    if (!/\.logic$/i.test(path) && !linked.has(path)) continue;
    try {
      sources[path] = moduleSyntaxAsScript(new TextDecoder('utf-8', { fatal: true }).decode(data)).replace(LOGIC_IMPORT_LINE, '');
    } catch {
      /* not text: reported elsewhere */
    }
  }
  if (!Object.keys(sources).length) return [];
  const program = `var sources = ${JSON.stringify(sources)}; var out = {};
for (var path in sources) { try { Function(sources[path]); } catch (e) { out[path] = String(e && e.message ? e.message : e); } }
JSON.stringify(out)`;
  const value = await run(program);
  let failures: Record<string, string> = {};
  try {
    failures = JSON.parse(value ?? '{}');
  } catch {
    return [];
  }
  return Object.entries(failures).map(([file, message]) => ({ level: 'error' as const, file, message: `syntax error: ${message}` }));
}

/** Compile-check the app's logic on the Zipp sandbox (no network, no writes). */
export function logicSyntax(vfs: Vfs, root = '', signal?: AbortSignal): Promise<Finding[]> {
  return checkLogicSyntax(vfs, root, async (source) => {
    if (signal?.aborted) throw signal.reason ?? new Error('aborted');
    const host = new SandboxHost(vfs, new NetGate({ mode: 'blocked' }), 'softn_check', 15_000);
    host.signal = signal;
    const outcome = await runInSandbox({ lang: 'js', source, limits: { maxSteps: 500_000_000 } }, host, { timeoutMs: 15_000, signal });
    if (signal?.aborted) throw signal.reason ?? new Error('aborted');
    return outcome.result?.value;
  });
}

export function formatFindings(findings: Finding[]): string {
  if (!findings.length) return 'no problems found in the files';
  return findings.map((f) => `${f.level === 'error' ? 'ERROR' : 'warning'} ${f.file}: ${f.message}`).join('\n');
}

/**
 * The smallest SoftN app: a page, its logic, and a manifest that lists them. Neither starter names a theme: an app
 * that names none takes the theme of where it is shown, which in the preview is OAIY's own (a starter that said
 * "dark" was a black app in a light window).
 */
export const SOFTN_BLANK: Array<[string, string]> = [
  ['manifest.json', `${JSON.stringify({ name: 'App', version: '1.0.0', main: MAIN_PAGE, files: { ui: [MAIN_PAGE], logic: ['main.js'] } }, null, 2)}\n`],
  [
    MAIN_PAGE,
    `<script src="main.js"></script>

<App>
  <Container size="md">
    <Stack direction="vertical" gap="lg" padding="xl">
      <Heading level={1}>{title}</Heading>
      <Text variant="muted">Ask the agent what to build here.</Text>
    </Stack>
  </Container>
</App>
`,
  ],
  ['main.js', 'let title = "Hello"\n'],
];

export const SOFTN_STARTER: Array<[string, string]> = [
  ['manifest.json', `${JSON.stringify({ name: 'Tasks', version: '1.0.0', main: MAIN_PAGE, files: { ui: [MAIN_PAGE], logic: ['main.js'] } }, null, 2)}\n`],
  [
    MAIN_PAGE,
    `<script src="main.js"></script>

<App>
  <Container size="sm">
    <Stack direction="vertical" gap="lg" padding="xl">
      <Heading level={1}>Tasks</Heading>

      <Stack direction="horizontal" gap="sm">
        <Input :bind={newTask} placeholder="What needs to be done?" />
        <Button variant="primary" @click={() => addTask()}>Add</Button>
      </Stack>

      #each (task in tasks)
        <Card>
          <Stack direction="horizontal" gap="md" align="center">
            <Checkbox checked={task.done} @change={() => toggleTask(task.id)} />
            <Text style={{ flex: 1, textDecoration: task.done ? "line-through" : "none" }}>{task.title}</Text>
            <Button variant="ghost" size="sm" @click={() => deleteTask(task.id)}>Delete</Button>
          </Stack>
        </Card>
      #empty
        <EmptyState title="No tasks" description="Add a task to get started" />
      #end

      <Text size="sm" variant="muted">{remaining() + " remaining"}</Text>
    </Stack>
  </Container>
</App>
`,
  ],
  [
    'main.js',
    `let tasks = []
let newTask = ""
let nextId = 1

function addTask() {
  const title = newTask.trim()
  if (title === "") return
  tasks = tasks.concat([{ id: String(nextId), title: title, done: false }])
  nextId = nextId + 1
  newTask = ""
}

function toggleTask(id) {
  tasks = tasks.map((t) => (t.id === id ? { id: t.id, title: t.title, done: !t.done } : t))
}

function deleteTask(id) {
  tasks = tasks.filter((t) => t.id !== id)
}

function remaining() {
  return tasks.filter((t) => !t.done).length
}
`,
  ],
];

/**
 * Full-Stack Container v2 + XDB SQLite starter:
 * - Vanilla JS frontend (`index.html`, `app.js`, `styles.css`) talking to `/api/items`
 * - Embedded sandboxed JS backend (`backend/server.js`) using XDB SQLite (`sqlite.open('app.db')`)
 * - Declarative SQLite schema & initial seed (`db/schema.sql`)
 */
export const SOFTN_FULLSTACK_SQLITE: Array<[string, string]> = [
  [
    'manifest.json',
    `${JSON.stringify(
      {
        name: 'SQLite Tracker',
        version: '1.0.0',
        engine: 2,
        main: 'index.html',
        backend: {
          runtime: 'javascript',
          entry: 'backend/server.js',
          routes: ['/api/'],
        },
        databases: [
          {
            name: 'app',
            engine: 'sqlite',
            file: 'app.db',
            seedSql: 'db/schema.sql',
            persist: true,
          },
        ],
      },
      null,
      2,
    )}\n`,
  ],
  [
    'db/schema.sql',
    `CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  done INTEGER NOT NULL DEFAULT 0,
  created_at TEXT
);

INSERT INTO items (title, done, created_at) VALUES
  ('Explore embedded XDB SQLite backend', 0, '2026-11-30T09:30:00.000Z'),
  ('Add or toggle an item and reload to verify persistence', 0, '2026-11-30T09:31:00.000Z');
`,
  ],
  [
    'backend/server.js',
    `function json(status, data) {
  return { status: status, json: data };
}

function handleRequest(req) {
  const db = sqlite.open('app.db');
  const method = (req.method || 'GET').toUpperCase();
  const path = req.path || '/';

  if (method === 'GET' && path === '/api/items') {
    const items = db.all('SELECT id, title, done, created_at FROM items ORDER BY id DESC');
    return json(200, { items: items });
  }

  if (method === 'POST' && path === '/api/items') {
    const body = JSON.parse(req.body || '{}');
    const title = String(body.title || '').trim();
    if (!title) return json(400, { error: 'Title is required.' });
    const res = db.run('INSERT INTO items (title, done, created_at) VALUES (?, 0, ?)', [title, new Date().toISOString()]);
    const item = db.first('SELECT id, title, done, created_at FROM items WHERE id = ?', [res.last_insert_rowid]);
    return json(201, { item: item });
  }

  const match = /^\\/api\\/items\\/(\\d+)$/.exec(path);
  if (match) {
    const id = Number(match[1]);
    if (method === 'PATCH') {
      const existing = db.first('SELECT id, done FROM items WHERE id = ?', [id]);
      if (!existing) return json(404, { error: 'Item not found.' });
      const nextDone = existing.done ? 0 : 1;
      db.run('UPDATE items SET done = ? WHERE id = ?', [nextDone, id]);
      const item = db.first('SELECT id, title, done, created_at FROM items WHERE id = ?', [id]);
      return json(200, { item: item });
    }
    if (method === 'DELETE') {
      db.run('DELETE FROM items WHERE id = ?', [id]);
      return json(200, { deleted: id });
    }
  }

  return json(404, { error: 'Not found: ' + method + ' ' + path });
}
`,
  ],
  [
    'index.html',
    `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SQLite Tracker</title>
  <link rel="stylesheet" href="./styles.css" />
</head>
<body>
  <main class="shell">
    <header class="head">
      <h1>SQLite Tracker</h1>
      <p id="summary" class="muted">Loading from XDB SQLite…</p>
    </header>
    <form id="add-form" class="row">
      <input id="title-input" type="text" placeholder="Add a new item…" aria-label="New item" autocomplete="off" />
      <button type="submit">Add</button>
    </form>
    <p id="error" class="error" hidden></p>
    <ul id="list" class="list"></ul>
  </main>
  <script type="module" src="./app.js"></script>
</body>
</html>
`,
  ],
  [
    'styles.css',
    `:root { color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: Canvas; color: CanvasText; }
.shell { max-width: 560px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
.head h1 { margin: 0 0 4px; font-size: 1.5rem; }
.muted { margin: 0; opacity: 0.7; font-size: 0.9rem; }
.row { display: flex; gap: 8px; }
.row input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid color-mix(in srgb, CanvasText 22%, transparent); background: transparent; color: inherit; font: inherit; }
.row button, .item button { padding: 8px 14px; border-radius: 8px; border: 1px solid color-mix(in srgb, CanvasText 22%, transparent); background: color-mix(in srgb, CanvasText 8%, transparent); color: inherit; font: inherit; cursor: pointer; }
.row button { font-weight: 600; }
.error { margin: 0; padding: 10px 12px; border-radius: 8px; background: color-mix(in srgb, crimson 16%, transparent); }
.list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }
.item { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: 10px; border: 1px solid color-mix(in srgb, CanvasText 14%, transparent); }
.item label { flex: 1; display: flex; align-items: center; gap: 10px; cursor: pointer; }
.item.done .title { text-decoration: line-through; opacity: 0.6; }
`,
  ],
  [
    'app.js',
    `const listEl = document.getElementById('list');
const summaryEl = document.getElementById('summary');
const errorEl = document.getElementById('error');
const formEl = document.getElementById('add-form');
const inputEl = document.getElementById('title-input');

function showError(msg) {
  errorEl.textContent = msg || '';
  errorEl.hidden = !msg;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}

function render(items) {
  const remaining = items.filter((i) => !i.done).length;
  summaryEl.textContent = items.length ? \`\${remaining} open of \${items.length} in SQLite\` : 'No items yet';
  listEl.innerHTML = '';
  for (const item of items) {
    const li = document.createElement('li');
    li.className = 'item' + (item.done ? ' done' : '');

    const label = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = Boolean(item.done);
    cb.setAttribute('aria-label', item.title);
    cb.addEventListener('change', async () => {
      try {
        showError('');
        await api(\`/api/items/\${item.id}\`, { method: 'PATCH' });
        await load();
      } catch (err) {
        showError(err.message);
      }
    });

    const span = document.createElement('span');
    span.className = 'title';
    span.textContent = item.title;
    label.append(cb, span);

    const del = document.createElement('button');
    del.type = 'button';
    del.textContent = 'Delete';
    del.setAttribute('aria-label', \`Delete \${item.title}\`);
    del.addEventListener('click', async () => {
      try {
        showError('');
        await api(\`/api/items/\${item.id}\`, { method: 'DELETE' });
        await load();
      } catch (err) {
        showError(err.message);
      }
    });

    li.append(label, del);
    listEl.appendChild(li);
  }
}

async function load() {
  try {
    showError('');
    const { items } = await api('/api/items');
    render(items);
  } catch (err) {
    showError(err.message);
  }
}

formEl.addEventListener('submit', async (event) => {
  event.preventDefault();
  const title = inputEl.value.trim();
  if (!title) return;
  try {
    showError('');
    await api('/api/items', { method: 'POST', body: JSON.stringify({ title }) });
    inputEl.value = '';
    await load();
  } catch (err) {
    showError(err.message);
  }
});

void load();
`,
  ],
];
