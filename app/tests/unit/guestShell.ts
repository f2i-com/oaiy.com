// The sandbox's shell (src/sandbox/guest/shell.js and shell-tools.js) over an in-memory project, with no Worker and no
// page: its host calls are answered here from a Vfs, as src/sandbox/host.ts answers them. A command runs in this
// process's JavaScript, or on Zipp's own engine (public/zipp, from `npm install`), which is what the app runs it on.
import SHELL from '../../src/sandbox/guest/shell.js?raw';
import TOOLS from '../../src/sandbox/guest/shell-tools.js?raw';
import { NetGate } from '../../src/gate/netgate';
import { archive } from '../../src/sandbox/archive';
import { SandboxHost } from '../../src/sandbox/host';
import { Vfs } from '../../src/vfs/vfs';
import { clockSource, zoneOf } from '../../src/sandbox/guest-clock';

export interface ShellReport {
  stdout: string;
  stderr: string;
  exit_code: number;
  cwd: string;
  env: Record<string, string>;
}

export interface ShellOptions {
  cwd?: string;
  stdin?: string;
  env?: Record<string, string>;
  /** Run it on Zipp rather than on Node's JavaScript. */
  zipp?: boolean;
  /** On Zipp: how many minutes ahead of UTC the person's clock is, at a minute since 1970 (as worker.ts gives it theirs). */
  ahead?: (minute: number) => number;
  /** On Zipp: a program to run ahead of the shell's. */
  before?: string;
  /** Answers net.fetch, which there is none of without it. */
  fetch?: (request: { url: string; method: string; headers: Record<string, string>; body: string | null; save_to?: string; ok_only?: boolean }) => object;
}

/** A project holding these files (a path ending in "/" is an empty folder). */
export function project(files: Record<string, string | Uint8Array> = {}): Vfs {
  const vfs = new Vfs();
  for (const [path, data] of Object.entries(files)) {
    if (path.endsWith('/')) vfs.mkdir(`/${path}`, true);
    else vfs.writeFile(`/${path}`, data, { parents: true });
  }
  return vfs;
}

/** Every file's path, and its text. */
export function filesOf(vfs: Vfs): Record<string, string> {
  return Object.fromEntries(vfs.files().map(([path, bytes]) => [path, new TextDecoder().decode(bytes)]));
}

const base64 = (bytes: Uint8Array): string => btoa(Array.from(bytes, (b) => String.fromCharCode(b)).join(''));
const unbase64 = (text: string): Uint8Array => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

/** Host calls answered in place: SandboxHost.call answers the same ones, but as promises, which a guest cannot wait for here. */
export function hostCalls(vfs: Vfs): (kind: string, args: string[]) => string {
  const host = new SandboxHost(vfs, new NetGate(), 'test', 60_000) as unknown as { grep(request: unknown): unknown };
  const yes = (v: string | undefined) => v === 'true' || v === '1';
  const entry = (e: { type: string; size: number; mtimeMs: number }) => ({ type: e.type, size: e.size, mtime_ms: e.mtimeMs });
  return (kind, a) => {
    switch (kind) {
      case 'fs.read': return vfs.readText(a[0]);
      case 'fs.readb64': return base64(vfs.readBytes(a[0]));
      case 'fs.write': vfs.writeFile(a[0], a[1]); return '';
      case 'fs.append': vfs.writeFile(a[0], a[1], { append: true }); return '';
      case 'fs.writeb64': vfs.writeFile(a[0], unbase64(a[1])); return '';
      case 'fs.stat': { const st = vfs.stat(a[0]); return st ? JSON.stringify(entry(st)) : 'null'; }
      case 'fs.list': return JSON.stringify(vfs.list(a[0]).map((e) => ({ name: e.name, ...entry(e) })));
      case 'fs.walk': {
        const walked = vfs.walk(a[0], { includeIgnored: !!JSON.parse(a[1] ?? '{}').include_ignored });
        return JSON.stringify({ entries: walked.entries.map((e) => ({ path: e.path, ...entry(e) })), truncated: walked.truncated });
      }
      case 'fs.grep': return JSON.stringify(host.grep(JSON.parse(a[0])));
      case 'fs.mkdir': vfs.mkdir(a[0], yes(a[1])); return '';
      case 'fs.remove': vfs.remove(a[0], yes(a[1])); return '';
      case 'fs.rename': vfs.rename(a[0], a[1]); return '';
      case 'fs.copy': vfs.copy(a[0], a[1]); return '';
      case 'fs.archive': return JSON.stringify(archive(vfs, JSON.parse(a[0])));
      case 'sys.sleep': return '';
      default: throw new TypeError(`\`${kind}\` is not available in this test`);
    }
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Zipp's engine, in this process
// ---------------------------------------------------------------------------------------------------------------------

// (by a name in a variable: Node's fs has no types in this project, and Zipp's script is not one of its modules)
const load = (specifier: string): Promise<unknown> => import(/* @vite-ignore */ specifier);
const fs = (await load('node:fs')) as { existsSync(path: URL): boolean; readFileSync(path: URL): Uint8Array };
const vm = (await load('node:vm')) as { runInNewContext(source: string, globals: object, options: { timeout: number }): unknown };
const ZIPP = new URL('../../public/zipp/', import.meta.url);
export const HAVE_ZIPP = fs.existsSync(new URL('zipp_wasm_bg.wasm', ZIPP));

export interface ZippEngine {
  setAppBridge(bridge: { call(kind: string, args: string[]): unknown }): void;
  setSyncHostCapabilities(ops: string[]): void;
  setInstructionBudget(steps: number): boolean;
  initScript(source: string): unknown;
  evalInContext(expr: string): unknown;
  initPythonProject(files: unknown, entry: string, argv: unknown): unknown;
  pythonCall(name: string, args: unknown): unknown;
  takeConsole(): unknown;
  takeFailedConsole(): unknown;
  dispose(): void;
  free(): void;
}
export interface ZippGlue {
  initSync(module: { module: Uint8Array }): unknown;
  Engine: new () => ZippEngine;
  addPythonPackage(archive: Uint8Array, kernels: unknown): string;
  pythonPackages(): string;
}

let glue: Promise<ZippGlue> | null = null;
export function zipp(): Promise<ZippGlue> {
  glue ??= (async () => {
    const g = (await load(new URL('zipp_wasm.js', ZIPP).href)) as ZippGlue;
    g.initSync({ module: fs.readFileSync(new URL('zipp_wasm_bg.wasm', ZIPP)) });
    return g;
  })();
  return glue;
}

/** The kinds a guest may ask for (worker.ts's HOST_KINDS), as the engine is granted them. */
const KINDS = ['fs.read', 'fs.readb64', 'fs.write', 'fs.append', 'fs.writeb64', 'fs.stat', 'fs.list', 'fs.walk', 'fs.grep', 'fs.mkdir', 'fs.remove', 'fs.rename', 'fs.copy', 'net.fetch', 'proc.run', 'sys.sleep', 'fs.archive'];

/** An engine whose guest reaches `answer` through Zipp's app bridge, as worker.ts sets one up. */
export async function bridgedEngine(answer: (kind: string, args: string[]) => string): Promise<ZippEngine> {
  const engine = new (await zipp()).Engine();
  engine.setAppBridge({
    call(kind, args) {
      try {
        return { ok: answer(kind, Array.from(args, String)) };
      } catch (error) {
        return { err: error instanceof Error ? error.message : String(error) };
      }
    },
  });
  engine.setSyncHostCapabilities(KINDS.map((k) => `app.${k}`));
  engine.setInstructionBudget(2_000_000_000);
  return engine;
}

/** A guest's host calls as the page's worker.ts gives them, over a `host` that answers { ok } or { err }. */
const SHIM = `var __coderHostCall = (function (channel) {
  return function (kind) {
    var args = [];
    for (var i = 1; i < arguments.length; i++) args.push(String(arguments[i]));
    var reply = channel.callSync.apply(channel, [String(kind)].concat(args));
    if (typeof reply.err === "string") throw new Error(reply.err);
    return String(reply.ok === undefined ? "" : reply.ok);
  };
})(host);
`;

/** Run a command line in the shell; its writes land in `vfs`. */
export async function shell(vfs: Vfs, command: string, options: ShellOptions = {}): Promise<ShellReport> {
  const calls = hostCalls(vfs);
  const answer = (kind: string, args: string[]) => (kind === 'net.fetch' && options.fetch ? JSON.stringify(options.fetch(JSON.parse(args[0]))) : calls(kind, args));
  const input = { command, cwd: options.cwd ?? '/', env: options.env ?? {}, stdin: options.stdin ?? '' };
  const program = `${SHIM}var __coder_input = ${JSON.stringify(input)};\nvar __shell_tools = ${TOOLS};\nvar __shell_result = ${SHELL}\n`;
  if (!options.zipp) {
    const callSync = (kind: string, ...args: string[]) => {
      try {
        return { ok: answer(kind, args) };
      } catch (error) {
        return { err: error instanceof Error ? error.message : String(error) };
      }
    };
    // (a time limit, so that a command that never ends fails its test instead of holding up all of them)
    return JSON.parse(String(vm.runInNewContext(`${program}__shell_result`, { host: { callSync } }, { timeout: 20_000 })));
  }
  const engine = await bridgedEngine(answer);
  try {
    engine.initScript(`${options.ahead ? clockSource(zoneOf(options.ahead, 'Test/Zone')) : ''}\n${options.before ?? ''}\n${program}`);
    return JSON.parse(String(engine.evalInContext('__shell_result')));
  } finally {
    engine.dispose();
    engine.free();
  }
}
