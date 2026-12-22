import { afterEach, describe, expect, it, vi } from 'vitest';
import { runTool, type ToolContext } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import { SandboxHost } from '../../src/sandbox/host';
import { Vfs } from '../../src/vfs/vfs';

function project(files: Record<string, string>): ToolContext {
  const vfs = new Vfs();
  for (const [path, text] of Object.entries(files)) vfs.writeFile(`/${path}`, text, { parents: true });
  return { vfs, rawVfs: vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, spoken: new Map() };
}

const ask = async (ctx: ToolContext, name: string, input: Record<string, unknown>) => (await runTool({ id: 't', name, input }, ctx)).content;

afterEach(() => void vi.restoreAllMocks());

describe('search_file', () => {
  const ctx = project({ 'a.ts': "import x from 'x';\n\nexport function b() {}\nconst c = {};\n  export function d() {}\n" });

  it('takes ^ and $ as the start and end of a line, as grep does', async () => {
    const start = await ask(ctx, 'search_file', { path: 'a.ts', pattern: '^export function' });
    expect(start).toContain('1 match in /a.ts');
    expect(start).toContain('match 1: line 3, column 1');
    expect(await ask(ctx, 'search_file', { path: 'a.ts', pattern: '^EXPORT', ignore_case: true })).toContain('line 3');
    const end = await ask(ctx, 'search_file', { path: 'a.ts', pattern: '\\{\\}$' });
    expect(end).toContain('2 matches');
    expect(end).toContain('line 3');
    expect(end).toContain('line 5');
  });

  it('still finds a pattern that goes over several lines', async () => {
    expect(await ask(ctx, 'search_file', { path: 'a.ts', pattern: '\\{\\}\\nconst c' })).toContain('match 1: line 3');
  });
});

describe('glob', () => {
  const ctx = project({ 'a.ts': '', 'src/b.ts': '', 'src/ui/c.ts': '', 'src/ui/d.css': '', 'lib/e.ts': '' });

  it('looks in the folder it is given, from there or from the project', async () => {
    expect(await ask(ctx, 'glob', { pattern: '**/*.ts', path: 'src' })).toBe('src/b.ts\nsrc/ui/c.ts');
    expect(await ask(ctx, 'glob', { pattern: '*.ts', path: '/src/ui/' })).toBe('src/ui/c.ts');
    expect(await ask(ctx, 'glob', { pattern: 'src/ui/*.css', path: 'src' })).toBe('src/ui/d.css');
    expect(await ask(ctx, 'glob', { pattern: '*.md', path: 'src' })).toBe('no files match in /src');
    expect(await ask(ctx, 'glob', { pattern: '*.ts', path: 'nowhere' })).toContain('no such file or directory');
    // (with none, the whole project, as before)
    expect(await ask(ctx, 'glob', { pattern: '*.ts' })).toBe('a.ts');
    expect(await ask(ctx, 'glob', { pattern: '*.md' })).toBe('no files match');
  });
});

describe('grep', () => {
  it('names the files it could not search, whatever it found', async () => {
    const ctx = project({ 'a.ts': 'needle\n' });
    const answer = (found: Record<string, unknown>) => vi.spyOn(SandboxHost.prototype, 'call').mockResolvedValue(JSON.stringify({ matches: [], files: [], truncated: false, ...found }));
    const skipped = [{ path: 'big.log', why: '4.5 MB' }, { path: 'old.txt', why: 'not UTF-8 text' }];
    const said = '[2 files were not searched: big.log (4.5 MB), old.txt (not UTF-8 text)]';
    answer({ skipped });
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toBe(`no matches\n${said}`);
    expect(await ask(ctx, 'grep', { pattern: 'needle', files_only: true })).toBe(`no matches\n${said}`);
    answer({ skipped, matches: [{ path: 'a.ts', line: 1, text: 'needle' }] });
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toBe(`a.ts\n  1: needle\n${said}`);
    answer({ skipped: Array.from({ length: 7 }, (_, i) => ({ path: `p${i}`, why: 'not UTF-8 text' })) });
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toContain('[7 files were not searched: p0 (not UTF-8 text)');
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toContain(', and 2 more]');
    answer({ skipped: [skipped[0]] });
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toBe('no matches\n[1 file was not searched: big.log (4.5 MB)]');
    // (none passed over, or a host that does not say: nothing is added)
    answer({});
    expect(await ask(ctx, 'grep', { pattern: 'needle' })).toBe('no matches');
  });
});
