import { describe, expect, it } from 'vitest';
import { readPlan, runTool } from '../../src/agent/tools';
import { deleteMoved, newFields, listsBack, pageMoved, asItIs, keysGone, asSavedBefore, leftBehind, stylesForAll, wordsGone, wordsOf, worksOtherwise } from '../../src/agent/changedApp';
import { NetGate } from '../../src/gate/netgate';
import { appHolding, appsMade } from '../../src/softn/softn';
import { Vfs } from '../../src/vfs/vfs';

const manifest = (name: string) => JSON.stringify({ engine: 2, name, version: '1.0.0', main: 'index.html', files: { ui: ['index.html'], logic: ['app.js'] } });
function project() {
  const vfs = new Vfs();
  vfs.writeFile('/apps/shopping/manifest.json', manifest('Shopping List'), { parents: true });
  vfs.writeFile('/apps/shopping/index.html', '<form id="new"></form><script type="module" src="./app.js"></script>');
  vfs.writeFile('/apps/shopping/app.js', "const mine = 'my own list';");
  return vfs;
}
const context = (vfs: Vfs) => ({ vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} } });
const callTool = (c: ReturnType<typeof context>, name: string, input: Record<string, unknown>) => runTool({ id: 'c', name, input }, c);

describe('changing an app that is there', () => {
  it('says which apps a project has, by name', () => {
    expect(appsMade(new Vfs())).toBe('');
    expect(appsMade(project())).toContain('"Shopping List" in apps/shopping/');
  });

  it('knows the app a folder is, or is in', () => {
    const vfs = project();
    expect(appHolding(vfs, 'apps/shopping')).toBe('apps/shopping');
    expect(appHolding(vfs, '/apps/shopping/new/')).toBe('apps/shopping');
    expect(appHolding(vfs, 'apps')).toBeNull();
    expect(appHolding(vfs, 'apps/shopping-2')).toBeNull();
  });

  it('copies no example into it, and shows its own files to be edited', async () => {
    const vfs = project();
    const c = context(vfs);
    for (const install_to of ['apps/shopping', 'apps/shopping/new']) {
      const result = await callTool(c, 'softn_examples', { name: 'kept-list', install_to });
      expect(result.isError).toBe(true);
      expect(result.content).toContain('"Shopping List"');
      expect(result.content).toContain("const mine = 'my own list';");
    }
    expect(vfs.files().map(([path]) => path).sort()).toEqual(['apps/shopping/app.js', 'apps/shopping/index.html', 'apps/shopping/manifest.json']);
    // (shown in full, they are read: the next call may be the edit)
    expect((await callTool(c, 'edit_file', { path: 'apps/shopping/app.js', old_string: 'my own list', new_string: 'our list' })).isError).toBe(false);
    // A new app beside it is made as ever.
    expect((await callTool(c, 'softn_examples', { name: 'kept-list', install_to: 'apps/guests' })).isError).toBe(false);
  });

  it('names the files of a larger app', async () => {
    const vfs = project();
    vfs.writeFile('/apps/shopping/more.js', `// ${'x'.repeat(20_000)}`);
    const { content } = await callTool(context(vfs), 'softn_examples', { name: 'kept-list', install_to: 'apps/shopping' });
    expect(content).toContain('more.js');
    expect(content.length).toBeLessThan(3000);
  });
});

describe('a plan whose steps begin with how they stand', () => {
  it('takes the word for the mark', () => {
    const want = [{ text: 'Read the page', status: 'done' }, { text: 'Add the field', status: 'active' }, { text: 'Try it', status: 'pending' }];
    expect(readPlan({ plan: '- [DONE] Read the page\n- [IN PROGRESS] Add the field\n- [TODO] Try it' }).items).toEqual(want);
    expect(readPlan({ items: ['[done] Read the page', '[active]: Add the field', '[ pending ] Try it'] }).items).toEqual(want);
  });

  it('leaves any other word in brackets', () => {
    expect(readPlan({ items: ['[Settings] Add a page', '[x] is a name'] }).items.map((i) => i.text)).toEqual(['[Settings] Add a page', '[x] is a name']);
  });
});

describe('what a change did to an app', () => {
  const changed = (edit: (vfs: Vfs) => void) => {
    const vfs = project();
    vfs.writeFile('/apps/shopping/index.html', '<h1 class="big">Guess from 1 to 100</h1>\n<style>h1 { width: 100%; }</style>\n<input max="100">');
    vfs.writeFile('/apps/shopping/app.js', 'let secret = Math.random() * 100;\nif (guess > 100) say("From 1 to 100, please");\nconst width = 7;');
    vfs.writeFile('/apps/shopping/styles.css', 'h1 { width: 100%; }');
    const was = asItIs(vfs, 'apps/shopping');
    edit(vfs);
    return [was, asItIs(vfs, 'apps/shopping')] as const;
  };
  const replace = (path: string, a: string, b: string) => (vfs: Vfs) => vfs.writeFile(path, vfs.readText(path).replace(a, b));

  it('tells a change of what it does from one of its look', () => {
    expect(worksOtherwise(...changed(() => {}))).toBe(false);
    expect(worksOtherwise(...changed(replace('/apps/shopping/styles.css', '100%', '50%')))).toBe(false);
    expect(worksOtherwise(...changed(replace('/apps/shopping/index.html', 'class="big"', 'class="bigger"')))).toBe(false);
    expect(worksOtherwise(...changed(replace('/apps/shopping/index.html', ' class="big"', '')))).toBe(false);
    expect(worksOtherwise(...changed(replace('/apps/shopping/index.html', 'width: 100%', 'width: 90%')))).toBe(false);
    expect(worksOtherwise(...changed(replace('/apps/shopping/index.html', 'max="100"', 'max="20"')))).toBe(true);
    expect(worksOtherwise(...changed(replace('/apps/shopping/app.js', '* 100', '* 20')))).toBe(true);
    expect(worksOtherwise(...changed((vfs) => vfs.writeFile('/apps/shopping/more.js', '1')))).toBe(true);
  });

  it('finds what was changed in one place and stands in others', () => {
    const [found, ...more] = leftBehind(...changed(replace('/apps/shopping/app.js', '* 100', '* 20')));
    expect(more).toEqual([]);
    expect(found).toMatchObject({ old: '100', now: '20' });
    expect(found!.lines.filter((l) => l.startsWith('app.js'))).toEqual(['app.js:2: if (guess > 100) say("From 1 to 100, please");']);
    expect(found!.lines.some((l) => l.includes('max="100"'))).toBe(true);
  });

  it('says nothing where all of it was changed, or a line is new', () => {
    expect(leftBehind(...changed(replace('/apps/shopping/app.js', 'width = 7', 'width = 9')))).toEqual([]);
    expect(leftBehind(...changed(replace('/apps/shopping/app.js', 'const width', 'const more = 12;\nconst width')))).toEqual([]);
  });
});

describe('what an app saved, as it was saved before a change', () => {
  const knew = wordsOf(new Map([['app.js', new TextEncoder().encode('rows.push({ id, name, price: Number(price) })')], ['styles.css', new TextEncoder().encode('.shop {}')]]));
  it('leaves out of each entry what the app did not know', () => {
    const rows = JSON.stringify([{ id: 1, name: 'Milk', price: 4, shop: 'Aldi' }]);
    expect(asSavedBefore([{}, { 'shopping-list': rows, sort: 'shop' }], knew)).toEqual([{}, { 'shopping-list': '[{"id":1,"name":"Milk","price":4}]', sort: 'shop' }]);
    // (a store kept as one text of all its keys)
    expect(asSavedBefore([{ local: JSON.stringify({ 'shopping-list': rows }) }], knew)).toEqual([{ local: JSON.stringify({ 'shopping-list': '[{"id":1,"name":"Milk","price":4}]' }) }]);
  });
  it('is nothing where no entry has anything new', () => {
    expect(asSavedBefore([{ list: '[{"name":"Milk"}]', best: '{"shop":"Aldi"}', odd: '[not json' }], knew)).toBeNull();
  });
});

describe('a look given to every element of a kind', () => {
  const bytes = (files: Record<string, string>) => new Map(Object.entries(files).map(([path, text]) => [path, new TextEncoder().encode(text)]));
  const page = { 'index.html': '<h1>Mine</h1><button id="add">Add</button>', 'app.js': "const del = document.createElement('button');" };
  const was = bytes({ ...page, 'styles.css': 'h1 { font-size: 1rem; }\nbutton { color: #fff; background: #444; }' });
  const after = (css: string) => stylesForAll(was, bytes({ ...page, 'styles.css': css })).map(({ tag, path, rule }) => `${path}: ${tag}, was ${rule}`);
  it('is named where the app has several of them', () => {
    expect(after('h1 { font-size: 1rem; }\nbutton { color: #fff; background: green; }')).toEqual(['styles.css: button, was button { color: #fff; background: #444; }']);
    expect(after('h1 { font-size: 1rem; }\nbutton { color: #fff; background: #444; }\nbutton, a { background: green; }')).toEqual(['styles.css: button, was button { color: #fff; background: #444; }']);
  });
  it('is not where one was given a look, or there is one of it, or only the spacing is another', () => {
    expect(after('h1 { font-size: 3rem; }\nbutton { color: #fff; background: #444; }\n#add { background: green; }')).toEqual([]);
    expect(after('h1 { font-size: 1rem; }\nbutton {\n  color: #fff;\n  background: #444;\n}')).toEqual([]);
  });
});

describe('the words an app shows no more', () => {
  const bytes = (files: Record<string, string>) => new Map(Object.entries(files).map(([path, text]) => [path, new TextEncoder().encode(text)]));
  const was = bytes({ 'index.html': '<title>Pay</title><style>p > b { color: red }</style><h1>Pay Calc</h1><button>Calculate</button>', 'app.js': 'const gross = h * r;\nif (a < b) go();\nout.innerHTML = `<p><strong>Gross pay:</strong> <span>${gross}</span></p>\n<p><strong>Tax amount:</strong> ${tax}</p>`;\nhead.textContent = "Your pay";' });
  it('are those it had in its page and its drawing, and has nowhere now', () => {
    expect(wordsGone(was, was)).toEqual([]);
    expect(wordsGone(was, bytes({ 'index.html': '<h1>Pay Calc</h1><button>Calculate</button>', 'app.js': 'out.innerHTML = `<p>Regular pay: ${gross}</p>`; head.textContent = "Your pay";' }))).toEqual(['Gross pay:', 'Tax amount:']);
  });
  it('are not those that were moved', () => {
    expect(wordsGone(was, bytes({ 'index.html': '<h1>Pay Calc</h1><button>Calculate</button><p>Gross pay:</p>', 'app.js': "line('Tax amount:'); head.textContent = 'Your pay';" }))).toEqual([]);
  });
});

describe('the name an app keeps things under', () => {
  const app = (js: string) => new Map([['app.js', new TextEncoder().encode(js)]]);
  const was = app("const KEY = 'habits';\nlet all = JSON.parse(localStorage.getItem(KEY) ?? '[]');\nlocalStorage.setItem('theme', 'dark');");
  it('is missed where it was changed, and not where it is still there', () => {
    expect(keysGone(was, was)).toEqual([]);
    expect(keysGone(was, app("const KEY = 'chores';\nlet all = JSON.parse(localStorage.getItem(KEY) ?? '[]');\nlocalStorage.setItem('theme', 'dark');"))).toEqual([{ key: 'habits', to: 'chores' }]);
    // (moved to another name by the app itself)
    expect(keysGone(was, app("const KEY = 'chores';\nlet all = JSON.parse(localStorage.getItem(KEY) ?? localStorage.getItem('habits') ?? '[]');\nlocalStorage.setItem(\"theme\", 'dark');"))).toEqual([]);
  });
});

describe('watching an app', () => {
  it('is cut short after twenty seconds, until the app is changed', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/apps/t/manifest.json', '{"name":"T","engine":2,"version":"1.0.0","main":"index.html"}', { parents: true });
    vfs.writeFile('/apps/t/index.html', '<button>Start</button>');
    const done: unknown[] = [];
    const preview = { act: async (_: unknown, actions: unknown[]) => { done.push(actions); return { ok: true, page: '09:42', problems: [], done: ['waited'] }; } };
    const ctx = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, preview, watched: new Map() } as never;
    const use = async (...actions: unknown[]) => (await runTool({ id: 'c', name: 'softn_interact', input: { app: 'apps/t', actions } }, ctx)).content;
    expect(await use({ click: 'Start' }, { wait: 3000 })).not.toContain('OAIY waited no longer');
    expect(await use(...Array.from({ length: 5 }, () => ({ wait: 4000 })))).toContain('OAIY waited no longer');
    expect(await use({ wait: 5000 })).toContain('09:42');
    expect(done).toEqual([[{ click: 'Start' }, { wait: 3000 }], [{ wait: 4000 }, { wait: 4000 }, { wait: 4000 }, { wait: 4000 }, { wait: 1000 }], [{ wait: 100 }]]);
    vfs.writeFile('/apps/t/index.html', '<button>Begin</button>');
    expect(await use({ wait: 5000 })).not.toContain('OAIY waited no longer');
  });
});

describe('what a change did to entries', () => {
  const app = (js: string) => new Map([['app.js', new TextEncoder().encode(js)]]);
  it('finds the fields that are new, and what they were given', () => {
    expect([...newFields([{ list: JSON.stringify([{ name: 'Soap', qty: 2 }]), at: '3' }], new Set(['name', 'list']))]).toEqual([['qty', 2]]);
  });
  it('sees that Delete was put elsewhere', () => {
    const was = "  const gone = make('button', 'Delete');\n  li.append(gone);";
    expect(deleteMoved(app(was), app(`${was}\n  const edit = make('button', 'Edit');`))).toBe(false);
    expect(deleteMoved(app(was), app("  edit.onclick = () => {\n    const gone = make('button', 'Delete');\n  };"))).toBe(true);
  });
});

describe('the page an app opens with', () => {
  const app = (main: string, name: string, ...pages: string[]) => new Map([['manifest.json', JSON.stringify({ name, main })], ...pages.map((p) => [p, '<p>'])].map(([path, text]) => [path!, new TextEncoder().encode(text)] as const));
  it('is missed where a change put another in its place', () => {
    const was = app('index.html', 'Guests', 'index.html');
    expect(pageMoved(was, app('debug.html', 'Debug', 'index.html', 'debug.html'))).toContain('Put "main": "index.html" and "name": "Guests" back');
    expect(pageMoved(was, app('index.html', 'Guest list', 'index.html'))).toBeNull();
    expect(pageMoved(was, app('home.html', 'Guests', 'home.html'))).toBeNull();
  });
});

describe('what a person had saved in an app that is changed', () => {
  const list = '[{"name":"Walk"}]';
  it('is brought back where a list is gone or empty', () => {
    expect(listsBack([{ habits: list, last: '3' }, {}], [{ last: '4' }, {}])).toEqual([{ habits: list, last: '4' }, {}]);
    expect(listsBack([{ habits: list }], [{ habits: '[]' }])).toEqual([{ habits: list }]);
    expect(listsBack([{ local: JSON.stringify({ habits: list }) }], [{ local: '{}' }])).toEqual([{ local: JSON.stringify({ habits: list }) }]);
  });
  it('is left alone where entries are still there', () => {
    expect(listsBack([{ habits: list }], [{ habits: '[{"name":"Run"}]' }])).toBeNull();
    expect(listsBack([{ habits: '[]', note: 'x' }], [{}])).toBeNull();
    expect(listsBack([], [{ a: list }])).toBeNull();
  });
});
