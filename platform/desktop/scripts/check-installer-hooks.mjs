// The Windows installer's hooks (src-tauri/windows/hooks.nsh), tried with programs that are running.
//
//   node scripts/check-installer-hooks.mjs
//
// Makes a small installer around the hooks, in the order of Tauri's own (hook, files, hook), and runs it over folders
// whose programs are in use. It touches nothing but a folder of its own under the temporary one: no registry, no
// shortcuts, no OAIY. It needs makensis, which `tauri build` leaves in %LOCALAPPDATA%\tauri, or MAKENSIS=<path>.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';

if (process.platform !== 'win32') { console.log('The installer hooks are for Windows: nothing to check here'); process.exit(0); }
// Tauri 2.13 keeps it in a folder with its version in the name (NSIS-3.13), and before that in NSIS, which stays where it was: the newest is the one that builds the installer.
const tools = path.join(process.env.LOCALAPPDATA ?? '', 'tauri');
const nsis = (fs.existsSync(tools) ? fs.readdirSync(tools) : []).filter(name => /^NSIS(-[\d.]+)?$/.test(name) && fs.existsSync(path.join(tools, name, 'makensis.exe')))
  .sort((a, b) => b.localeCompare(a, 'en', { numeric: true }))[0];
const makensis = process.env.MAKENSIS ?? path.join(tools, nsis ?? 'NSIS', 'makensis.exe');
console.log(`makensis: ${makensis}`);
assert.ok(fs.existsSync(makensis), `no makensis at ${makensis}: run a Tauri build once, or set MAKENSIS`);
const hooks = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'src-tauri', 'windows', 'hooks.nsh');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-hooks-'));
const programs = ['oaiy-desktop.exe', 'oaiy-server.exe', 'resources\\engines\\oaiy-voice.exe', 'resources\\engines\\oaiy-media.exe'];
const wait = 12; // half-seconds, where OAIY's own installer waits 60
const running = new Set();

function build(name, withHooks) {
  const fresh = path.join(work, 'new.bin');
  fs.writeFileSync(fresh, 'new');
  const hook = which => (withHooks ? `!insertmacro ${which}` : '');
  const script = path.join(work, `${name}.nsi`);
  // A BOM, so that makensis reads a path with letters beyond ASCII (a person's name in it) as what it is.
  fs.writeFileSync(script, `\uFEFFUnicode true
!include LogicLib.nsh
!include FileFunc.nsh
!define OAIY_ENGINES_WAIT_STEPS ${wait}
!include "${hooks}"
Var UpdateMode
Name "${name}"
OutFile "${path.join(work, `${name}.exe`)}"
RequestExecutionLevel user
SilentInstall silent
SilentUnInstall silent
InstallDir "${path.join(work, 'nowhere')}"
Function .onInit
  \${GetOptions} $CMDLINE "/UPDATE" $UpdateMode
  \${IfNot} \${Errors}
    StrCpy $UpdateMode 1
  \${EndIf}
FunctionEnd
Section Install
  SetOutPath $INSTDIR
  ${hook('NSIS_HOOK_PREINSTALL')}
  CreateDirectory "$INSTDIR\\resources\\engines"
${programs.map(p => `  File "/oname=${p}" "${fresh}"`).join('\n')}
  WriteUninstaller "$INSTDIR\\uninstall.exe"
  ${hook('NSIS_HOOK_POSTINSTALL')}
SectionEnd
Section Uninstall
  ${hook('NSIS_HOOK_PREUNINSTALL')}
${programs.map(p => `  Delete "$INSTDIR\\${p}"`).join('\n')}
SectionEnd
`);
  const made = spawnSync(makensis, ['/V2', '/WX', script], { encoding: 'utf8' });
  assert.equal(made.status, 0, `makensis: ${made.stdout}${made.stderr}`);
  return path.join(work, `${name}.exe`);
}

// A program that goes on until it is told to end: Windows' own sort, waiting for its input.
const filler = path.join(process.env.SystemRoot, 'System32', 'sort.exe');
function folder(name) {
  const dir = path.join(work, name);
  fs.mkdirSync(path.join(dir, 'resources', 'engines'), { recursive: true });
  for (const p of programs) fs.copyFileSync(filler, path.join(dir, p));
  return dir;
}
async function start(dir, program) {
  const child = spawn(path.join(dir, program), [], { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true });
  await once(child, 'spawn');
  running.add(child);
  return child;
}
async function end(child) {
  const gone = child.exitCode === null && child.signalCode === null ? once(child, 'exit') : null;
  child.kill();
  await gone;
  running.delete(child);
}
const alive = child => child.exitCode === null && child.signalCode === null;
async function run(exe, dir, ...args) {
  const from = Date.now();
  // /D= is read to the end of the line and takes no quotes.
  const child = spawn(exe, [...args, `/D=${dir}`], { windowsVerbatimArguments: true, windowsHide: true });
  running.add(child);
  const [code] = await once(child, 'exit');
  running.delete(child);
  return { code, seconds: (Date.now() - from) / 1000 };
}
const isNew = (dir, program) => fs.statSync(path.join(dir, program)).size === 3;
const aside = dir => [dir, path.join(dir, 'resources', 'engines')].flatMap(d => fs.readdirSync(d)).filter(n => n.includes('.in-use-')).sort();
const allNew = dir => programs.forEach(p => assert.ok(isNew(dir, p), `${p} is still the old one`));

const checks = {
  async 'the fault itself: with no hooks, a server that is running keeps its old file'(_, plain) {
    const dir = folder('plain');
    const server = await start(dir, 'oaiy-server.exe');
    await run(plain, dir, '/UPDATE');
    assert.ok(!isNew(dir, 'oaiy-server.exe'), 'the plain installer replaced a running program: this check sees nothing');
    await end(server);
  },
  async 'nothing in use: every file is replaced and nothing is moved'(setup) {
    const dir = folder('quiet');
    const { code, seconds } = await run(setup, dir, '/UPDATE');
    assert.equal(code, 0); allNew(dir); assert.deepEqual(aside(dir), []);
    assert.ok(seconds < wait / 2, `waited ${seconds} s for nothing`);
  },
  async 'an update while a server runs: replaced at once, the server goes on, and its old file goes with the next update'(setup) {
    const dir = folder('server');
    const server = await start(dir, 'oaiy-server.exe');
    const { code, seconds } = await run(setup, dir, '/UPDATE');
    assert.equal(code, 0); allNew(dir); assert.ok(alive(server), 'the server was ended');
    assert.deepEqual(aside(dir), ['oaiy-server.exe.in-use-1']);
    assert.ok(seconds < wait / 2, `waited ${seconds} s for a server`);
    await run(setup, dir, '/UPDATE');
    assert.ok(alive(server)); assert.deepEqual(aside(dir), ['oaiy-server.exe.in-use-1']);
    await end(server);
    await run(setup, dir, '/UPDATE');
    allNew(dir); assert.deepEqual(aside(dir), []);
  },
  async 'a second server, started from the new file: each old file has a name of its own'(setup) {
    const dir = folder('two');
    const first = await start(dir, 'oaiy-server.exe');
    await run(setup, dir, '/UPDATE');
    fs.copyFileSync(filler, path.join(dir, 'oaiy-server.exe'));
    const second = await start(dir, 'oaiy-server.exe');
    await run(setup, dir, '/UPDATE');
    allNew(dir); assert.ok(alive(first) && alive(second));
    assert.deepEqual(aside(dir), ['oaiy-server.exe.in-use-1', 'oaiy-server.exe.in-use-2']);
    await end(first); await end(second);
  },
  async 'an engine that is still exiting is waited for, and not moved'(setup) {
    const dir = folder('exiting');
    const voice = await start(dir, 'resources\\engines\\oaiy-voice.exe');
    const ended = new Promise(r => setTimeout(r, 1000)).then(() => end(voice));
    const { code } = await run(setup, dir, '/UPDATE');
    await ended;
    assert.equal(code, 0); allNew(dir); assert.deepEqual(aside(dir), []);
  },
  async 'engines that go on (another server runs them): moved aside after one wait for them all'(setup) {
    const dir = folder('engines');
    const both = [await start(dir, 'resources\\engines\\oaiy-voice.exe'), await start(dir, 'resources\\engines\\oaiy-media.exe')];
    const { code, seconds } = await run(setup, dir, '/UPDATE');
    assert.equal(code, 0); allNew(dir); assert.ok(both.every(alive));
    assert.deepEqual(aside(dir), ['oaiy-media.exe.in-use-1', 'oaiy-voice.exe.in-use-1']);
    assert.ok(seconds >= wait / 2 && seconds < wait, `waited ${seconds} s`);
    const again = await run(setup, dir, '/UPDATE');
    assert.ok(again.seconds < wait / 2, `the next update waited ${again.seconds} s for files that are in nobody's way`);
    for (const c of both) await end(c);
  },
  async 'run by hand: no wait'(setup) {
    const dir = folder('hand');
    const all = [await start(dir, 'oaiy-server.exe'), await start(dir, 'resources\\engines\\oaiy-voice.exe')];
    const { code, seconds } = await run(setup, dir);
    assert.equal(code, 0); allNew(dir); assert.ok(all.every(alive));
    assert.ok(seconds < wait / 2, `waited ${seconds} s`);
    for (const c of all) await end(c);
  },
  async 'removing OAIY takes the old files along'(setup) {
    const dir = folder('removed');
    const server = await start(dir, 'oaiy-server.exe');
    await run(setup, dir, '/UPDATE');
    await end(server);
    assert.equal(aside(dir).length, 1);
    // _?= keeps the remover in this process, so that its end can be waited for.
    const remover = spawn(path.join(dir, 'uninstall.exe'), ['/S', `_?=${dir}`], { windowsVerbatimArguments: true });
    await once(remover, 'exit');
    assert.deepEqual(aside(dir), []); assert.ok(!fs.existsSync(path.join(dir, 'oaiy-server.exe')));
  },
};

let failed = 0;
try {
  const setup = build('with-hooks', true), plain = build('without-hooks', false);
  await Promise.all(Object.entries(checks).map(async ([name, check]) => {
    try { await check(setup, plain); console.log(`ok   ${name}`); }
    catch (error) { failed++; console.log(`FAIL ${name}\n     ${error.message}`); }
  }));
} finally {
  for (const child of running) child.kill();
  await new Promise(r => setTimeout(r, 300));
  fs.rmSync(work, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
}
console.log(failed ? `${failed} failed` : 'The installer hooks hold');
process.exitCode = failed ? 1 : 0;
