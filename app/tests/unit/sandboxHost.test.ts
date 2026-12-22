// The page's side of the sandbox (src/sandbox/host.ts): what its file search answers, and which of the project's files a
// Python program has. A program's own run is stood in for here, or done on Zipp's engine (public/zipp, from `npm
// install`) with its calls to the page answered in this process.
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ConsoleLine, GrepReply, GrepRequest, RunRequest, RunResult } from '../../src/sandbox/protocol';
import type { HostHandler, RunOutcome } from '../../src/sandbox/runner';

const sandbox = vi.hoisted(() => ({ answer: null as null | ((request: RunRequest, handler: HostHandler) => RunOutcome | Promise<RunOutcome>) }));
vi.mock('../../src/sandbox/runner', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../src/sandbox/runner')>()),
  runInSandbox: async (request: RunRequest, handler: HostHandler) => {
    if (!sandbox.answer) throw new Error('the test gave the sandbox no answer');
    return sandbox.answer(request, handler);
  },
}));

import { NetGate } from '../../src/gate/netgate';
import { SandboxHost, globRegex, summarize } from '../../src/sandbox/host';
import { installPythonPackage } from '../../src/sandbox/pystd/package';
import type { Vfs } from '../../src/vfs/vfs';
import { HAVE_ZIPP, bridgedEngine, filesOf, hostCalls, project, zipp } from './guestShell';

afterEach(() => {
  sandbox.answer = null;
});

const hostOf = (vfs: Vfs) => new SandboxHost(vfs, new NetGate(), 'code_run', 60_000);

describe('a glob', () => {
  const cases: Array<[string, boolean, string[], string[]]> = [
    ['src/**/*.{ts,tsx}', true, ['src/a.ts', 'src/ui/b.tsx'], ['src/a.js', 'lib/a.ts']],
    ['*.{ts,tsx}', false, ['a.ts', 'b.tsx'], ['a.js', 'a.{ts,tsx}']],
    ['{src,app}/{a,b{1,2}}.ts', true, ['src/a.ts', 'app/b2.ts'], ['app/b.ts', 'lib/a.ts']],
    ['a.{ts', false, ['a.{ts'], ['a.ts']],
    ['a{b}c', false, ['a{b}c'], ['abc']],
    ['file[0-9].txt', true, ['file3.txt', 'file[0-9].txt'], ['filex.txt', 'file12.txt']],
    ['[!a]*.js', true, ['b.js'], ['a.js']],
    ['a[!x]b', true, ['acb'], ['a/b', 'axb']],
    ['app/[id]/page.tsx', true, ['app/[id]/page.tsx', 'app/i/page.tsx'], ['app/id/page.tsx']],
    ['app/[...slug]/page.tsx', true, ['app/[...slug]/page.tsx'], ['app/slug/page.tsx']],
    ['a[b', false, ['a[b'], ['ab']],
    ['a[z-a]', false, ['a[z-a]'], ['az']],
    ['src/**/*.ts', true, ['src/a/b/c.ts', 'src/c.ts'], ['src/c.js']],
    ['*.min.js', true, ['a.min.js'], ['a.js', 'lib/a.min.js']],
  ];
  it.each(cases)('%s', (glob, paths, yes, no) => {
    const re = globRegex(glob, paths);
    for (const path of yes) expect(re.test(path), `${path} matches`).toBe(true);
    for (const path of no) expect(re.test(path), `${path} does not match`).toBe(false);
  });

  // (each star tried every length it could have: on a name like this that is hours, not milliseconds)
  it('of many stars is soon done with a long name', () => {
    const name = 'a'.repeat(200);
    const started = performance.now();
    expect(globRegex('*a*a*a*a*a*a*a*a*b', false).test(name)).toBe(false);
    expect(globRegex('**/*a*a*a*a*a*a*a*a*b', true).test(`src/${name}`)).toBe(false);
    expect(globRegex('*a*a*{b,*c*c*c}*d', false).test(name)).toBe(false);
    expect(globRegex('*a*a*a*a*a*a*a*a', false).test(name)).toBe(true);
    expect(globRegex('*a*b*{c,d}*', true).test('xaxbxdx')).toBe(true);
    expect(performance.now() - started).toBeLessThan(5000);
  });
});

describe('a download', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('is not written over a file when the server only sent an error, if that was asked for', async () => {
    vi.stubGlobal('fetch', async () => new Response('Not Found', { status: 404 }));
    const vfs = project({ 'data.json': 'mine' });
    const get = async (request: object) => JSON.parse(await hostOf(vfs).call('net.fetch', [JSON.stringify({ url: 'https://example.com/data.json', save_to: '/data.json', ...request })])) as object;
    expect(await get({ ok_only: true })).toMatchObject({ status: 404, saved_bytes: 0 });
    expect(filesOf(vfs)).toEqual({ 'data.json': 'mine' });
    expect(await get({})).toMatchObject({ status: 404, saved_bytes: 9 });
    expect(filesOf(vfs)).toEqual({ 'data.json': 'Not Found' });
  });
});

describe('a search', () => {
  const grep = async (vfs: Vfs, request: GrepRequest) => JSON.parse(await hostOf(vfs).call('fs.grep', [JSON.stringify(request)])) as GrepReply;
  const found = (reply: GrepReply) => reply.matches.map((m) => m.path);
  const big = `${'x'.repeat(99)}\n`.repeat(45_000);
  const vfs = project({
    'a.ts': 'needle\n',
    'b.tsx': 'needle\n',
    'c.js': 'needle\n',
    'c.min.js': 'needle\n',
    'dist2/d.ts': 'needle\n',
    'vendor/e.ts': 'needle\n',
    'vendor/src/f.ts': 'needle\n',
    'big.log': `${big}needle\n`,
    'old.txt': Uint8Array.from([0x63, 0x61, 0x66, 0xe9, 0x20, 0x6e]),
    'photo.png': Uint8Array.from([0x89, 0x50, 0, 0, 0xff]),
  });

  it('takes several file patterns, and {a,b}', async () => {
    expect(found(await grep(vfs, { pattern: 'needle', glob: '*.{ts,tsx}', exclude_dir: ['vendor', 'dist*'] }))).toEqual(['a.ts', 'b.tsx']);
    expect(found(await grep(vfs, { pattern: 'needle', glob: ['*.js', '*.tsx'], exclude: '*.min.js' }))).toEqual(['b.tsx', 'c.js']);
    // (a folder is left out below where the search starts, not when it is where it starts)
    expect(found(await grep(vfs, { pattern: 'needle', path: '/vendor', exclude_dir: 'vendor' }))).toEqual(['vendor/e.ts', 'vendor/src/f.ts']);
  });

  it('names the files it did not search', async () => {
    expect((await grep(vfs, { pattern: 'needle' })).skipped).toEqual([{ path: 'big.log', why: 'too big: 4.3 MB' }, { path: 'old.txt', why: 'not UTF-8 text' }]);
    expect(await grep(vfs, { pattern: 'needle', path: '/big.log' })).toMatchObject({ matches: [], skipped: [{ path: 'big.log', why: 'too big: 4.3 MB' }] });
    // A picture is only worth a word when it is what was asked for, and a file the pattern leaves out never is.
    expect((await grep(vfs, { pattern: 'needle', path: '/photo.png' })).skipped).toEqual([{ path: 'photo.png', why: 'not UTF-8 text' }]);
    expect(await grep(vfs, { pattern: 'needle', glob: '*.ts' })).not.toHaveProperty('skipped');
  });
});

describe("a Python program's changes", () => {
  const LOG = 'an old line\n'.repeat(260_000); // 3 MB: more than is handed over with a program
  const change = (path: string, text: string) => ({ path, base64: btoa(text) });
  const finish = (result: Partial<RunResult>): RunOutcome => ({ timedOut: false, elapsedMs: 0, hostCalls: 0, result: { console: [], ...result } });

  it('never replace a file it was not given', async () => {
    const vfs = project({ 'log.txt': LOG, 'small.txt': 'old\n', 'dist/out.js': 'built\n' });
    sandbox.answer = () => finish({ vfsChanges: [change('log.txt', 'new entry\n'), change('small.txt', 'new\n'), change('dist/out.js', 'x'), change('made.txt', 'made\n')] });
    const outcome = await hostOf(vfs).runProgram({ lang: 'python', source: 'pass' });
    expect(filesOf(vfs)).toEqual({ 'log.txt': LOG, 'small.txt': 'new\n', 'dist/out.js': 'built\n', 'made.txt': 'made\n' });
    const { stderr, exitCode } = summarize(outcome);
    expect(exitCode).toBe(1);
    expect(stderr).toContain('not saved: log.txt (3.0 MB), dist/out.js (6 bytes).');
  });

  it('never delete one either', async () => {
    const vfs = project({ 'log.txt': LOG });
    sandbox.answer = () => finish({ vfsChanges: [{ path: 'log.txt', deleted: true }] });
    const outcome = await hostOf(vfs).runProgram({ lang: 'python', source: 'pass', preload: ['*.csv'] });
    expect(filesOf(vfs)).toEqual({ 'log.txt': LOG });
    expect(summarize(outcome)).toMatchObject({ exitCode: 1, stderr: expect.stringContaining('log.txt (3.0 MB)') });
  });

  it('are kept for a file it read from the page', async () => {
    const vfs = project({ 'log.txt': LOG });
    sandbox.answer = async (_request, handler) => {
      expect(atob(await handler.call('fs.readb64', ['/log.txt']))).toBe(LOG);
      return finish({ vfsChanges: [change('log.txt', 'short\n')] });
    };
    expect(summarize(await hostOf(vfs).runProgram({ lang: 'python', source: 'pass' }))).toMatchObject({ exitCode: 0, stderr: '' });
    expect(filesOf(vfs)).toEqual({ 'log.txt': 'short\n' });
  });
});

// (each run makes an engine: well past vitest's five seconds on a machine that is also doing something else)
describe.runIf(HAVE_ZIPP)("a Python program's files, on Zipp", { timeout: 60_000 }, () => {
  const LOG = 'an old line\n'.repeat(260_000);

  /** What the sandbox's Worker does with a Python program, in this process. */
  async function python(vfs: Vfs, source: string, options: { cwd?: string; preload?: string[] } = {}): Promise<{ stdout: string; stderr: string; exitCode: number }> {
    const glue = await zipp();
    if (!glue.pythonPackages().includes('oaiy-stdlib')) await installPythonPackage(glue);
    const answer = hostCalls(vfs);
    sandbox.answer = async (request, handler) => {
      const asked: Array<Promise<unknown>> = [];
      const engine = await bridgedEngine((kind, args) => {
        // (the page's answer comes as a promise; the program here cannot wait for one, so it has the same answer from the test)
        asked.push(handler.call(kind, args).catch(() => undefined));
        return answer(kind, args);
      });
      const result: RunResult = { console: [] };
      const said = (raw: unknown) => (raw as Array<{ stream?: string; text?: string }>).map((l): ConsoleLine => ({ err: l.stream === 'stderr', text: String(l.text) }));
      try {
        try {
          engine.initPythonProject({ ...request.files, [request.fileName!]: request.source }, request.fileName!, request.argv ?? []);
          result.console = said(engine.takeConsole());
        } catch (error) {
          result.error = String(error);
          result.console = said(engine.takeFailedConsole());
        }
        // (an engine whose program ended in an error has nothing more to say)
        if (!result.error) result.vfsChanges = JSON.parse(String(engine.pythonCall('__zipp_py_vfs_changed', []))).changes;
      } finally {
        engine.dispose();
        engine.free();
      }
      await Promise.all(asked);
      return { timedOut: false, elapsedMs: 0, hostCalls: asked.length, result };
    };
    return summarize(await hostOf(vfs).runProgram({ lang: 'python', source, ...options }));
  }

  it('hold a big file it adds to', async () => {
    const vfs = project({ 'data/log.txt': LOG });
    const run = await python(vfs, "with open('data/log.txt', 'a') as f:\n    f.write('new entry\\n')\nprint(len(open('data/log.txt').read()))\n");
    expect(run).toEqual({ stdout: `${LOG.length + 10}\n`, stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'data/log.txt': `${LOG}new entry\n` });
  });

  it('show a big file in listings, with its size', async () => {
    const vfs = project({ 'data/log.txt': LOG, 'data/a.txt': 'a', 'big.csv': LOG });
    const run = await python(vfs, "import os, glob\nprint(os.listdir('.'), os.listdir('data'), os.path.isdir('data'), os.path.exists('big.csv'), os.path.getsize('big.csv'), os.stat('data/log.txt').st_size)\nprint(sorted(glob.glob('**/*.*', recursive=True)))\n");
    expect(run).toEqual({ stdout: `['big.csv', 'data'] ['a.txt', 'log.txt'] True True ${LOG.length} ${LOG.length}\n['big.csv', 'data/a.txt', 'data/log.txt']\n`, stderr: '', exitCode: 0 });
    expect(vfs.stat('/big.csv')?.size).toBe(LOG.length);
  });

  it('can be replaced, moved and deleted by name', async () => {
    const vfs = project({ 'a.log': LOG, 'b.log': LOG, 'c.log': LOG, 'dist/out.js': 'old build', 'dist/keep.js': 'kept' });
    const run = await python(vfs, "import os\nopen('a.log', 'w').write('fresh')\nos.remove('b.log')\nos.replace('c.log', 'd.log')\nopen('dist/out.js', 'w').write('new build')\nopen('dist/keep.js', 'a').write(' and more')\nprint(os.path.exists('b.log'), sorted(os.listdir('.')))\n");
    expect(run).toEqual({ stdout: "False ['a.log', 'd.log', 'dist']\n", stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'a.log': 'fresh', 'd.log': LOG, 'dist/out.js': 'new build', 'dist/keep.js': 'kept and more' });
  });

  it('are the ones named, and any other it opens by name', async () => {
    const vfs = project({ 'in.csv': '1,2\n', 'out.csv': 'from last time\n', 'notes.txt': 'n' });
    const run = await python(vfs, "import os\nprint(os.listdir('.'))\nopen('out.csv', 'a').write(open('in.csv').read())\n", { preload: ['{in,none}.csv'] });
    expect(run).toEqual({ stdout: "['in.csv']\n", stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'in.csv': '1,2\n', 'out.csv': 'from last time\n1,2\n', 'notes.txt': 'n' });
  });

  it('hold what a very big project has past the files that are counted', async () => {
    const many = Object.fromEntries(Array.from({ length: 50_000 }, (_, n) => [`f${String(n).padStart(5, '0')}.txt`, '']));
    const vfs = project({ ...many, 'zz.log': 'kept\n' });
    const run = await python(vfs, "open('zz.log', 'a').write('more\\n')\n");
    expect(run).toEqual({ stdout: '', stderr: '', exitCode: 0 });
    expect(vfs.readText('/zz.log')).toBe('kept\nmore\n');
  });

  it('do not stop it by being many: Zipp takes 256 modules with a program', async () => {
    const many = Object.fromEntries(Array.from({ length: 300 }, (_, n) => [`lib/m${n}.py`, `N = ${n}\n`]));
    const vfs = project({ ...many, Makefile: 'all:\n', 'app/main.py': 'import helper\nprint(helper.N, len(open("/lib/m299.py").read()))\n', 'app/helper.py': 'N = 7\n' });
    expect(await python(vfs, vfs.readText('/app/main.py'), { cwd: '/app' })).toEqual({ stdout: '7 8\n', stderr: '', exitCode: 0 });
  });

  it('are found from the folder it runs in, and a missing one is missing', async () => {
    const vfs = project({ 'sub/big.log': LOG, 'sub/x.txt': 'x' });
    const run = await python(vfs, "import os\nprint(len(open('big.log').read()), len(open('/sub/big.log').read()))\nos.mkdir('d')\nos.rmdir('d')\nprint(sorted(os.listdir('.')))\ntry:\n    open('dist/none.js')\nexcept FileNotFoundError as e:\n    print('missing')\n", { cwd: '/sub' });
    expect(run).toEqual({ stdout: `${LOG.length} ${LOG.length}\n['big.log', 'x.txt']\nmissing\n`, stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'sub/big.log': LOG, 'sub/x.txt': 'x' });
  });

  it('are saved from the folder it runs in, by the name each has in the project', async () => {
    const vfs = project({ 'sub/x.txt': 'x', 'sub/big.log': LOG, 'top.txt': 'top', 'sub/old.txt': 'old' });
    const run = await python(vfs, "import os\nopen('x.txt', 'a').write('+')\nopen('new.txt', 'w').write('n')\nopen('../top.txt', 'a').write('+')\nopen('big.log', 'w').write('short')\nos.rename('old.txt', 'moved.txt')\n", { cwd: '/sub' });
    expect(run).toEqual({ stdout: '', stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'sub/x.txt': 'x+', 'sub/new.txt': 'n', 'top.txt': 'top+', 'sub/big.log': 'short', 'sub/moved.txt': 'old' });
  });

  it('can be deleted and written again, and a file left open is not in the way', async () => {
    const vfs = project({ 'a.log': LOG, 'b.log': LOG, 'dist/out.js': 'built' });
    const source = "import os\nos.remove('a.log')\nopen('a.log', 'a').write('new')\nos.remove('b.log')\nopen('b.log', 'w').write('x')\nos.remove('b.log')\nopen('dist/out.js', 'a').write('+')\nprint(open('dist/out.js').read())\nopen('t.tmp', 'w').write('x')\nos.remove('t.tmp')\n";
    expect(await python(vfs, source)).toEqual({ stdout: 'built+\n', stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'a.log': 'new', 'dist/out.js': 'built+' });
  });

  it('go with their folder, and an empty one is a file too', async () => {
    const vfs = project({ 'out/a.txt': 'a', 'out/deep/b.log': LOG, 'data/c.txt': 'c', 'mark': '' });
    const run = await python(vfs, "import os, shutil\nshutil.rmtree('out')\nshutil.move('data', 'moved')\nprint(os.path.exists('out'), os.path.exists('data'), os.path.exists('mark'), sorted(os.listdir('.')))\nopen('mark', 'a').write('now')\n");
    expect(run).toEqual({ stdout: "False False True ['mark', 'moved']\n", stderr: '', exitCode: 0 });
    expect(filesOf(vfs)).toEqual({ 'moved/c.txt': 'c', mark: 'now' });
  });

  it('are walked a folder at a time, and not where the program will not go', async () => {
    const vfs = project({ 'a.txt': 'a', 'skip/b.txt': 'b', 'sub/c.txt': 'c', 'sub/skip/d.txt': 'd', 'sub/x/e.txt': 'e' });
    const run = await python(vfs, "import os\nfor root, dirs, files in os.walk('.'):\n    if 'skip' in dirs: dirs.remove('skip')\n    print(root, dirs, files)\nfor root, dirs, files in os.walk('sub', topdown=False): print(root, end=' ')\nw = os.walk('sub')\nprint(next(w)[0], len(list(w)), list(os.walk('none')))\n");
    expect(run).toEqual({ stdout: ". ['sub'] ['a.txt']\n./sub ['x'] ['c.txt']\n./sub/x [] ['e.txt']\nsub/skip sub/x sub sub 2 []\n", stderr: '', exitCode: 0 });
  });

  it('have the time they were last written, and folders are made and removed', async () => {
    const vfs = project({ 'new.txt': 'n', 'old.txt': 'o', 'out/a.txt': 'a', 'empty/': '' });
    const at = (path: string) => vfs.stat(path)!.mtimeMs;
    const time = vi.spyOn(Date, 'now').mockReturnValue(1_700_000_000_000);
    vfs.writeFile('/old.txt', 'old');
    time.mockRestore();
    const run = await python(vfs, "import os\nprint(max(['new.txt', 'old.txt'], key=os.path.getmtime), os.path.getmtime('old.txt'), os.stat('old.txt').st_mtime)\nopen('old.txt', 'a').write('+')\nprint(os.path.getmtime('old.txt') >= os.path.getmtime('new.txt'))\nos.makedirs('made/deep')\nprint(os.listdir('made'), os.path.isdir('made'))\nos.rmdir('empty')\nos.remove('out/a.txt')\nos.rmdir('out')\ntry:\n    os.mkdir('no/such')\nexcept FileNotFoundError:\n    print('no parent')\n");
    expect(run).toEqual({ stdout: `new.txt 1700000000.0 1700000000.0\nTrue\n['deep'] True\nno parent\n`, stderr: '', exitCode: 0 });
    expect(at('/old.txt')).toBeGreaterThan(1_700_000_000_000);
    expect(vfs.walk('/').entries.filter((e) => e.type === 'dir').map((e) => e.path)).toEqual(['made', 'made/deep']);
  });

  it('are as they were when it ends in an error, and that is said', async () => {
    const vfs = project({ 'a.txt': 'a' });
    const run = await python(vfs, "import sys\nopen('a.txt', 'w').write('b')\nsys.exit(3)\n");
    expect(run).toEqual({ stdout: '', stderr: '[the program ended in an error, so files it had written or removed by then were not saved]\n', exitCode: 3 });
    expect(filesOf(vfs)).toEqual({ 'a.txt': 'a' });
    // (after the error itself, which is what whoever ran it looks for first)
    expect((await python(vfs, "open('a.txt', 'w').write('b')\nint('x')\n")).stderr).toMatch(/^ValueError: [^\n]*\nTraceback [\s\S]*\n\[the program ended in an error, [^\n]*\]\n$/);
  });

  it('are not said to be lost by a program that changed none: its errors are its own', async () => {
    const vfs = project({ 'a.txt': 'a' });
    expect(await python(vfs, "import sys\nprint(open('a.txt').read())\nsys.exit(4)\n")).toEqual({ stdout: 'a\n', stderr: '', exitCode: 4 });
    expect((await python(vfs, 'print(nope)\n')).stderr).not.toContain('not saved');
    for (const change of ["f = open('b.txt', 'w'); f.write('x')", "open('a.txt', 'a').write('+')", "import os; os.remove('a.txt')", "import os; os.rename('a.txt', 'c.txt')", "import os; os.makedirs('d/e')", "import pathlib; pathlib.Path('p.txt').write_text('p')"]) {
      expect((await python(vfs, `${change}\nraise ValueError('x')\n`)).stderr, change).toContain('were not saved');
    }
    expect(filesOf(vfs)).toEqual({ 'a.txt': 'a' });
  });

  it('leave out what OAIY keeps for itself in .oaiy', async () => {
    const vfs = project({ '.oaiy/reviews.json': '{}', 'sub/a.txt': 'a' });
    const run = await python(vfs, "import os\nprint([os.path.exists(p) for p in ('/.oaiy/reviews.json', '../.oaiy/reviews.json', '../sub/../.oaiy/./reviews.json')])\nopen('/.oaiy/reviews.json', 'w').write('mine')\nopen('../.oaiy/new.json', 'w').write('mine')\n", { cwd: '/sub' });
    expect(run).toEqual({ stdout: '[False, False, False]\n', stderr: '', exitCode: 0 });
    expect(vfs.readText('/.oaiy/reviews.json')).toBe('{}');
    expect(vfs.exists('/.oaiy/new.json')).toBe(false);
  });
});
