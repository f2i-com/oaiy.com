import { describe, expect, it } from 'vitest';
import { checkProject } from '../../src/softn/softn';
import { WEB_STARTER_EXAMPLES } from '../../src/softn/knowledge/web-starters.generated';
import { backendHabits, codeOnly, faultIsAt, missingIds, pageIsCut, neverSaved, notImported, pageGivesAll, pageHabits, scriptHabits, jsxHabits, sqlClock, unknownField, unsetData, wipesSaved } from '../../src/softn/webHabits';
import { Vfs } from '../../src/vfs/vfs';

const said = (source: string, vue = false) => scriptHabits(source, vue).map((h) => `${h.line}: ${h.message.split(' ')[0]}`);

describe('the data of an element that is read', () => {
  const found = (files: Record<string, string>) => unsetData(Object.entries(files), Object.values(files)).map((h) => `${h.path}:${h.line} ${h.message.split(':')[0]}`);

  it('is warned of where nothing in the app gives it', () => {
    const list = "list.innerHTML = rows.map((r) => `<li><button class=\"del\">Delete</button></li>`).join('');\nlist.onclick = (e) => {\n  remove(e.target.dataset.id, e.target.dataset.rowId);\n  remove(e.target.dataset.id);\n};";
    expect(found({ 'app.js': list })).toEqual(['app.js:3 dataset.id is read here, and nothing in the app gives an element data-id', 'app.js:3 dataset.rowId is read here, and nothing in the app gives an element data-row-id']);
    expect(found({ 'index.html': `<ul></ul>\n<script>\n${list}\n</script>` })).toEqual([expect.stringContaining('index.html:5 dataset.id'), expect.stringContaining('index.html:5 dataset.rowId')]);
  });

  it('is left alone where it is given, or may be', () => {
    const read = 'go(row.dataset.rowId);';
    for (const given of ['<li data-row-id="1">', 'li.dataset.rowId = row.id;', "li.setAttribute('data-row-id', row.id);", 'li.dataset.rowId ??= 1;', 'li.dataset[key] = 1;', "h('li', { dataset: { rowId } });", 'Object.assign(li.dataset, row);', '`<li data-${key}="1">`', "li.setAttribute('data-' + key, 1);"]) expect(found({ 'app.js': read, 'rows.js': given }), given).toEqual([]);
    expect(found({ 'app.js': 'row.dataset.rowId = 1; // row.dataset.other\nsay("row.dataset.third");' })).toEqual([]);
  });
});

describe('the ids a script looks up', () => {
  const found = (files: Record<string, string>) => missingIds(Object.entries(files), Object.values(files)).map((h) => `${h.path}:${h.line} ${/has: ([^.]*)\./.exec(h.message)?.[1]}`);

  it('are named where no element has them', () => {
    const script = "const app = document.getElementById('app');\nconst total = document.getElementById('total');\nconst send = document.querySelector('#send');\nsend.addEventListener('click', () => { app.textContent = total.value; });";
    expect(found({ 'index.html': `<div id="app"></div>\n<script>\n${script}\n</script>` })).toEqual(['index.html:4 "total", "send"']);
    expect(found({ 'index.html': '<div id=app></div>', 'app.js': script })).toEqual(['app.js:2 "total", "send"']);
  });

  it('are left alone where they are given, may be, or need not be there', () => {
    const read = "const row = document.getElementById('row-1');\nrow.remove();";
    for (const given of ['<li id="row-1">', "<li id='row-1'>", '<li id=row-1>', 'el.innerHTML = `<li id="row-${n}">`;', "el.innerHTML = '<li id=\"' + name + '\">';", 'li.id = `row-${n}`;', "li.id = 'row-' + n;", 'li.id = name;', "li.id = 'row-1';", "li.setAttribute('id', 'row-1');", "li.setAttribute('id', name);", 'return <li id={name} />;', "return <li id={'row-1'} />;", "h('li', { id: 'row-1' });", '<li :id="name">', 'say("<li id=\\"row-1\\">")']) expect(found({ 'app.js': read, 'rows.js': given }), given).toEqual([]);
    expect(found({ 'app.js': read, 'rows.js': '<li id="cell-${n}"><li data-id="row-1">' })).toEqual(['app.js:1 "row-1"']);
    for (const ready of ["document.getElementById('x')?.remove();", "if (document.getElementById('x')) go();", "const x = document.getElementById('x'); if (x) x.remove();", "const x = document.getElementById('x'); if (!x) return;", "const x = document.getElementById('x'); x?.remove();", "const x = document.getElementById('x') || make();", "// document.getElementById('x')", "document.querySelector('#x .y');", 'document.getElementById(name);']) expect(found({ 'app.js': ready }), ready).toEqual([]);
  });
});

describe('what an app keeps', () => {
  const found = (files: Record<string, string>) => neverSaved(Object.entries(files), Object.values(files)).map((h) => `${h.path}:${h.line} ${h.message.slice(0, 34)}`);
  const read = "let tasks = JSON.parse(localStorage.getItem('tasks') || '[]');\n";

  it('is missed where it is read and never written, or by a function nobody calls', () => {
    expect(found({ 'app.js': `\n${read}` })).toEqual(['app.js:2 this reads what localStorage kept,']);
    expect(found({ 'app.js': `${read}function save() {\n  if (tasks) { localStorage.setItem('tasks', JSON.stringify(tasks)); }\n}` })).toEqual(['app.js:2 save() is never called, and only i']);
    expect(found({ 'app.js': `${read}const keep = () => {\n  localStorage.tasks = JSON.stringify(tasks);\n};` })).toEqual(['app.js:2 keep() is never called, and only i']);
  });

  it('is left alone where it is written', () => {
    for (const write of ["function save() { localStorage.setItem('tasks', '[]'); }\nsave();", "function unused() { go(); }\nlocalStorage.setItem('tasks', '[]');", "localStorage['tasks'] = '[]';", 'const store = localStorage;', "store(localStorage, 'tasks');"]) expect(found({ 'app.js': read + write }), write).toEqual([]);
    expect(found({ 'app.js': `${read}function save() { localStorage.setItem('tasks', '[]'); }`, 'index.html': '<button onclick="save()">' })).toEqual([]);
    expect(found({ 'app.js': read, 'keep.js': "export const save = (v) => localStorage.setItem('tasks', v);\nsave(1);" })).toEqual([]);
    expect(found({ 'app.js': "localStorage.setItem('a', 1);" })).toEqual([]);
  });
});

describe('what is code in a script', () => {
  it('blanks comments, strings, templates and regular expressions, each character in its place', () => {
    const source = "a('confirm(1)'); // confirm(2)\n/* confirm(3) */ b(`x ${confirm(4)} confirm(5)`); c = /[\"'/]confirm(6)/.test(s); d = 1 / confirm(7) / 2;";
    const code = codeOnly(source);
    expect(code).toHaveLength(source.length);
    expect(code.match(/confirm\(\d\)/g)).toEqual(['confirm(4)', 'confirm(7)']);
    expect(code.indexOf('confirm(7)')).toBe(source.indexOf('confirm(7)'));
  });

  it('knows a regular expression from a division', () => {
    const calls = (source: string) => codeOnly(source).match(/go\(\d\)/g) ?? [];
    expect(calls('return `${/[",\\n]/.test(v) ? go(1) : v}`; go(2); say("go(3)")')).toEqual(['go(1)', 'go(2)']);
    expect(calls('if (a) /"go(1)/.test(b); go(2); while (x()) /`/g.exec(y); go(3)')).toEqual(['go(2)', 'go(3)']);
    expect(calls('n! / 60; go(1); f()! / 2; go(2); return!/"/.test(s) || go(3)')).toEqual(['go(1)', 'go(2)', 'go(3)']);
    expect(calls('k++ / 10; go(1); a = b / c; go(2)')).toEqual(['go(1)', 'go(2)']);
    expect(calls("f(a) / 2; go(1); '/'; go(2); (a + b) / go(3) / 4")).toEqual(['go(1)', 'go(2)', 'go(3)']);
    expect(calls('a[0] / 2; go(1); x = !/"/.test(s); go(2); [/\'/, /[/"]/].some(go(3))')).toEqual(['go(1)', 'go(2)', 'go(3)']);
  });

  it('comes to its end whatever is left open', () => {
    for (const source of ['`${', '`${`', "'", '/*', '/[', '`a\\', '}', '`${ { } `', '//', '😀 `😀${"😀"}`']) expect(codeOnly(source)).toHaveLength(source.length);
  });
});

describe("habits SoftN's web runtime does not have", () => {
  it('names each with its line, the same one once a file', () => {
    expect(said("if (confirm('Delete?')) go();\nconst n = window.prompt('Name');")).toEqual(['1: confirm()', '2: prompt()']);
    expect(said("if (!confirm('Sure?')) return;\nconst ok = quiet ? confirm('A') : true;")).toEqual(['1: confirm()']);
    expect(said("const ok = quiet ? confirm('A') : true;")).toEqual(['1: confirm()']);
    expect(said("createApp({ template: '<b>{{ n }}</b>' })", true)).toEqual(['1: this']);
  });

  it('leaves alone what works, and what is the app\'s own', () => {
    for (const fine of [
      "window.onload = () => {}; window.onload = go; window.addEventListener('load', go); img.onload = go; window.onerror = log; window.onresize = fit; window.onkeydown = key; document.onkeydown = key;",
      "await navigator.clipboard.writeText(t); document.execCommand('copy'); await crypto.subtle.digest('SHA-256', b); menu.showPopover();",
      "d.toLocaleDateString('en-AU'); new Intl.NumberFormat('de-DE', {}); n.toLocaleString('en-GB', { style: 'currency', currency: 'GBP' });",
      "function confirm(text) { return ask(text); }\nconfirm('Delete?').then(go);",
      "import { confirm } from './ask.js';\nconfirm('Delete?').then(go);",
      "function Row({ confirm }) { return () => confirm('x'); }",
      "const go = (confirm) => confirm('x');",
      "class Ask { confirm(text) { return text; } }\nnew Ask().confirm('x'); dialog.confirm('x');",
      "alert('Saved'); softn.device.clipboardWrite(t); crypto.randomUUID(); d.toLocaleDateString(); d.toLocaleString('en-US'); n.toLocaleString('en', {}); n.toLocaleString(undefined, {});",
      "const help = 'press confirm() to go on';",
      "const card = { template: 'plain' };",
      'async function load() {\n  draw(await get());\n}\nawait load();\nload().catch(show);\nbutton.onclick = () => {\n  load();\n};',
      "import confirm from './confirm.js';\nconfirm('x');",
      "import * as confirm from './confirm.js';\nconfirm('x');",
      "const [dialog, confirm] = useConfirm();\nconfirm('x');",
      'interface Ask {\n  confirm(text: string): Promise<boolean>;\n  prompt(): Promise<void>\n}',
      "class Ask { confirm(text, onYes = () => {}) { onYes(); } }",
      "window.confirm = showDialog;\nconfirm('x');\nwindow.confirm('y');",
      "const later = confirm; ",
      'var self = this;\nself.onclick = go; self.onload = go;',
      'async function load() {\n  draw(await get());\n}\nload()\n  .then(render)\n  .catch(showError);',
      'async function loop() {\n  while (true) {\n    await tick();\n  }\n}\nloop();',
      // (a failure in one of these is reported since SoftN v0.0.70)
      "async function load() {\n  draw(await get());\n}\nwindow.onload = load;\nwindow.addEventListener('load', load);\nqueueMicrotask(load);\nconst loading = load();",
      'window.onload = async () => {\n  await go();\n};\nrows.forEach(async (row) => {\n  await send(row);\n});',
      'async function load() {\n  try {\n    draw(await get());\n  } catch (e) {\n    show(e);\n  }\n}\nload();',
    ])
      expect(said(fine), fine).toEqual([]);
    expect(said("createApp({ data: () => ({ mails: [{ name: 'Welcome', template: 'Dear …' }] }) })", true)).toEqual([]);
  });

  it('takes a moment at most over a long file, whatever is in it', () => {
    for (const long of [`f()${' '.repeat(200_000)}x`, 'window.onload = load\n'.repeat(40_000), 'confirm('.repeat(30_000), '`${'.repeat(60_000), "async function a() {\n}\n".repeat(12_000)]) {
      const from = performance.now();
      scriptHabits(long, true);
      expect(performance.now() - from, long.slice(0, 20)).toBeLessThan(3000);
    }
    const from = performance.now();
    for (const long of ['<<<A\n', '\n\n', '"\\', "'", 'r#"', '<select {', '<select {...a} ', '/* ', '-- ', "new  datetime('", "strftime('a' ", ' '.repeat(10)]) {
      jsxHabits(long.repeat(30_000));
      sqlClock(long.repeat(30_000));
      for (const language of ['js', 'php', 'py', 'rs'] as const) sqlClock(long.repeat(30_000), language);
    }
    pageHabits('<script'.repeat(40_000), true);
    pageHabits('<body '.repeat(40_000), true);
    pageHabits('<!-- '.repeat(40_000), true);
    expect(performance.now() - from).toBeLessThan(3000);
  });

  it('names a <select> of JSX that will show its last option, and reads the rest of JSX as code', () => {
    const lines = (jsx: string) => jsxHabits(jsx).map((h) => h.line);
    expect(lines("export const A = ({ v, set }) => (\n  <p>\n    Don't <b>stop</b>\n    <select value={v} onChange={(e) => { if (e.target.value > 'a') set(e); }}>\n")).toEqual([4]);
    expect(lines('<select>{options}</select>')).toEqual([1]);
    for (const fine of ['<select value={v} ref={(el) => { if (el) el.value = v; }}>', '<select multiple value={many}>', '<select {...field}>', '<Select value={v}>', "const s = '<select>';", '// <select>', '<selected />'])
      expect(lines(fine), fine).toEqual([]);
    // (words between tags are not calls)
    for (const words of ['<p>Press Enter to confirm (Esc cancels)</p>', '<label>Your prompt (max 500 characters)</label>', '<label>Write a new prompt (max 500)</label>', '<p>The default prompt(s)</p>', '<p>{n} prompt(s)</p>']) expect(scriptHabits(`const A = () => ${words};`), words).toEqual([]);
    expect(scriptHabits("async function a() { if (b) return confirm('x'); else confirm('y'); }").length).toBe(1);
    expect(scriptHabits("const A = () => <p>Don't</p>;\nconst B = () => <button onClick={() => confirm('Sure?')}>x</button>;").map((h) => h.line)).toEqual([2]);
  });

  it('names what stops a backend of one script before its first answer', () => {
    const script = (text: string) => backendHabits(text, 'script').map((h) => `${h.line} ${h.message.split(':')[0]}`);
    expect(script("// import a\nimport { a } from './a.js';\nexport async function handleRequest(req) {}\nconst b = require('./b');")).toEqual([
      '2 the backend is one script here, and cannot import',
      '3 the backend is one script here, with no exports',
      '4 the backend is one script here, with no require() or module.exports',
      '3 handleRequest must answer at once here',
    ]);
    for (const fine of ["import type { Row } from './types';\nexport interface A { a: 1 }\nfunction handleRequest(req: A) {}", "const s = `\nimport x\nexport y\n`;", 'const later = async () => 1;', 'loader.require(1); this.module.exports;', 'function handleRequest(req) { return { status: 200 }; }',
      'const routes = {\n  export: exportCsv,\n  import: importCsv,\n};', 'class A {\n  export(req) { return 1; }\n}', "if (typeof module !== 'undefined') module.exports = { handleRequest };"])
      expect(script(fine), fine).toEqual([]);
    const python = (text: string) => backendHabits(text, 'python', new Set(['store', 'lib'])).map((h) => `${h.line} ${h.message}`);
    expect(python('import json, sqlite3\nfrom lib.store import name\nimport store as s\nfrom datetime import datetime\n')).toEqual([
      expect.stringMatching(/^1 the backend's Python has no sqlite3 module\. The database is the built-in/),
      expect.stringMatching(/^2 .* cannot import lib from the app/),
      expect.stringMatching(/^3 .* cannot import store from the app/),
    ]);
    expect(python('import json, re\nfrom datetime import datetime\nimported = "import csv"\n# import csv\nimport os.path')).toEqual([]);
    for (const fine of ['q = """\nselect id\n from calendar\n  from store\n"""', 'try:\n    import json\n    import uuid\nexcept ImportError:\n    import secrets\n'])
      expect(python(fine), fine).toEqual([]);
    expect(python('def make():\n    import uuid\n')).toHaveLength(1);
  });

  it("names what asks SQLite's clock, in SQL and in a backend's code", () => {
    const line = (text: string, language?: Parameters<typeof sqlClock>[1]) => sqlClock(text, language)?.line ?? null;
    expect(line('CREATE TABLE a (\n  at TEXT DEFAULT CURRENT_TIMESTAMP\n);')).toBe(2);
    expect(line("create table a (at text default current_timestamp)")).toBe(1);
    expect(line("-- CURRENT_TIMESTAMP\n/* datetime('now') */\nINSERT INTO a VALUES (strftime('%s', 'now'));")).toBe(3);
    expect(line("$db->exec(\"DELETE FROM a WHERE at < datetime('now', '-1 day')\");", 'php')).toBe(1);
    expect(line('$db->exec(<<<SQL\n  UPDATE a SET at = CURRENT_TIMESTAMP\n  SQL);', 'php')).toBe(2);
    expect(line('db.run("""\nINSERT INTO a VALUES (CURRENT_TIMESTAMP)\n""")', 'py')).toBe(2);
    expect(line("fn a<'a>(b: &'a str) {\n  sqlx::query(r#\"SELECT datetime('now')\"#);\n}", 'rs')).toBe(2);
    expect(line("db.run('UPDATE a SET at = datetime(\\'now\\')');", 'js')).toBe(1);
    for (const [fine, language] of [
      ["$at = new DateTime('now');", 'php'], ["$at = new \\DateTime('now');", 'php'], ['$current_time = time();', 'php'], ["$clock->date('now');", 'php'],
      ['const current_date = new Date();', 'js'], ["say('now');", 'js'], ['const CURRENT_TIME = performance.now();', 'js'], ['CURRENT_DATE = date.today()', 'py'],
      // (what is written after following the advice)
      ["define('CURRENT_DATE', gmdate('Y-m-d'));", 'php'], ["const token = { type: 'CURRENT_TIME' };", 'js'],
      ["// SQLite's CURRENT_TIMESTAMP stands still here, so PHP gives the time.\n$a = 1;", 'php'], ["# datetime('now') is frozen in this runtime", 'py'], ["/* datetime('now') */ const u = 'http://a/b';", 'js'],
    ] as const)
      expect(line(fine, language), fine).toBeNull();
    for (const fine of ["INSERT INTO a (at) VALUES ('2026-12-30');", 'SELECT date(at) FROM a;', '-- the time now']) expect(line(fine), fine).toBeNull();
  });

  it('says when rows are used before they are there', () => {
    const from = "import sqlite from 'softn:sqlite';\nconst db = await sqlite.open('app.db');\n";
    expect(said(`${from}function render() {\n  const rows = db.all('SELECT 1');\n  rows.forEach(draw);\n}`)).toEqual(['4: db.all()']);
    expect(said(`${from}let one = db.get('SELECT 1');`)).toEqual(['3: db.get()']);
    for (const fine of ["const rows = await db.all('SELECT 1');", "const p = db.all('SELECT 1');\nconst rows = await p;", "const p = db.all('a'), q = 1;\np.then(draw);", "const a = db.all('a');\nconst b = await Promise.all([a, 2]);", "const all = () => db.all('SELECT 1');", "db.run('DELETE FROM n');"]) expect(said(from + fine), fine).toEqual([]);
    expect(said("const db = open();\nconst rows = db.all('SELECT 1');")).toEqual([]);
  });

  it('says when one id is on two elements', () => {
    expect(pageHabits('<body>\n<label id="total">\n<input name="total" id="total">\n</label></body>')).toEqual([{ line: 3, message: expect.stringMatching(/^the id "total" is on 2 elements \(<label>, <input>\).*the <label>/) }]);
    expect(pageHabits('<svg><defs><g id="a"/></defs></svg><svg><g id="a"/></svg><template><i id="b"></i></template><i id="b"></i><!-- <i id="c"> --><i id=c></i><script>x = `<i id="c">`</script>')).toEqual([]);
    pageHabits('<a id="'.repeat(20_000));
  });

  it('says what is used from another file and not imported, and what a file is asked for and does not give', () => {
    const list = ['list.js', 'export const sum = (rows) => 0;\nexport function keptList(o) {}\nconst inner = () => 1;\nexport { inner as money };'] as [string, string];
    const said = (code: string, path = 'app.js', ...more: Array<[string, string]>) => notImported([list, [path, code], ...more]).map((h) => `${h.path}:${h.line} ${h.message}`);
    expect(said("import { keptList } from './list.js';\nkeptList({\n  summary: (rows) => [money(sum(rows))],\n});")).toEqual([
      'app.js:3 sum() is given by list.js, and this file does not import it: it stops here with "sum is not defined". Write import { keptList, sum } from that file.',
      'app.js:3 money() is given by list.js, and this file does not import it: it stops here with "money is not defined". Write import { keptList, money } from that file.',
    ]);
    expect(said("import { keptList, date } from './list.js';")).toEqual(['app.js:1 list.js gives no "date": it gives sum, keptList, money.']);
    expect(said("import { sum, total } from '../list.js';", 'src/app.js')).toEqual(['src/app.js:1 list.js gives no "total": it gives sum, keptList, money.']);
    for (const fine of [
      "import { sum as add, money } from './list.js'; add([]); money(1);", "import * as list from './list.js'; list.sum([]);", "const sum = (a) => a; sum(1);", "function money(n) { return n; }\nmoney(1);",
      "const { sum } = tools; sum(1);", "function show({ money }) { money(1); }", "[1].map((sum) => sum(1));", "class A { sum() { return 1; } }", "'sum(1)'; // money(1)", "import { sum } from './other.js'; sum(1);", "rows.sum(1);", "import x, { sum } from './list.js'; sum(1);",
    ]) expect(said(fine), fine).toEqual([]);
    expect(said('sum(1);', 'app.js', ['tools.js', 'window.sum = (a) => a;'])).toEqual([]);
    expect(notImported([['a.js', 'export const { one } = x;'], ['b.js', "import { two } from './a.js'; one(1);"]])).toEqual([]);
  });

  it('says where a fault is when the line named is only that of the call', () => {
    const own: Array<[string, string]> = [['lib.js', 'export const run = (f) => {\n  show([f(1)]);\n};'], ['app.js', "import { run } from './lib.js';\n// e.slice()\nrun(() => {\n  const e = {};\n  return e.slice();\n});\nrun(() => nothere(1));"], ['index.html', '<p>slice</p>']];
    expect(faultIsAt('[SoftN event] lib.js:2:9 — undefined is not a function (property "slice")', own)).toBe(' (That line has no .slice: it calls the code where this happened. .slice is in app.js:5.)');
    expect(faultIsAt("lib.js:2:9 — Cannot read properties of null (reading 'slice') (in <anonymous>)", own)).toContain('.slice is in app.js:5.');
    expect(faultIsAt('lib.js:2:9 — nothere is not defined (in <anonymous>)', own)).toBe(' (That line has no nothere: it calls the code where this happened. nothere is in app.js:7.)');
    // the right line, a statement that goes on below it, what is nowhere, another file, and words with no place
    for (const fine of ['app.js:5:10 — undefined is not a function (property "slice")', 'app.js:3:1 — undefined is not a function (property "slice")', 'lib.js:2:9 — x is not defined', 'other.js:2:9 — nothere is not defined', 'nothere is not defined', 'app.js:5:1 — Failed to fetch']) expect(faultIsAt(fine, own), fine).toBe('');
  });

  it('says that the fields of a FormData are not its properties', () => {
    const said = (code: string) => scriptHabits(code).map((h) => `${h.line} ${h.message}`);
    expect(said('form.onsubmit = (e) => {\n  const { date, weight } = new FormData(form);\n};')).toEqual([expect.stringMatching(/^2 the fields of a FormData .*Object\.fromEntries\(new FormData/)]);
    for (const fine of ['const { date } = Object.fromEntries(new FormData(form));', 'const data = new FormData(form); const { get } = data;', 'const [a] = new FormData(form);']) expect(said(fine), fine).toEqual([]);
  });

  it('reads a page: its own scripts and its Vue marks', () => {
    const page = '<!doctype html>\n<body onload="go()">\n<p title="{{ a }}">{{ n }}</p>\n<script>\n  confirm("a");\n</script>\n<script src="a.js"></script>\n<script type="application/json">{"a": "confirm(1)"}</script></body>';
    expect(pageHabits(page).map((h) => h.line)).toEqual([5]);
    expect(pageHabits(page, true).map((h) => h.line)).toEqual([5, 3]);
    // What is not the page: a comment, and text in a script. A script written in from the page's edge is read as one that is not.
    expect(pageHabits('<!-- <body onload="a()"> <script>confirm(1)</script> {{ a }} -->\n<body>\n<script>const w = \'<body onload="print()">\';</script>', true)).toEqual([]);
    expect(pageGivesAll('<body>\n  <script>\n    function prompt(text) {\n      return ask(text);\n    }\n  </script>')).toEqual(['prompt']);
    expect(pageHabits('<main><img src="a.png" onload="fit(this)"><a href="mailto:me@example.com">me@x</a></main>', true)).toEqual([]);
  });

  it('is part of the check of a web app, not of its libraries or its backend, and the starters have none', () => {
    const vfs = new Vfs();
    const files: Record<string, string> = {
      'manifest.json': JSON.stringify({ name: 'A', version: '1.0.0', engine: 2, main: 'index.html' }),
      'index.html': '<script type="module" src="./app.js"></script>',
      'app.js': "if (confirm('Sure?')) go();",
      'vendor/big.js': "confirm('x');",
      'lib/chart.min.js': "confirm('x');",
      'backend/server.js': "confirm('x');",
      // (one script's own prompt is every script's of its page)
      'ask.js': 'function prompt(text) { return ask(text); }',
      'use.js': "prompt('Name');",
    };
    for (const [path, text] of Object.entries(files)) vfs.writeFile(`/a/${path}`, text, { parents: true });
    const found = checkProject(vfs, 'a');
    expect(found.map((f) => `${f.level} ${f.file}`)).toEqual(['warning app.js']);
    for (const example of WEB_STARTER_EXAMPLES) {
      const own = new Vfs();
      for (const [path, text] of Object.entries(example.files)) if (typeof text === 'string') own.writeFile(`/s/${path}`, text, { parents: true });
      expect(checkProject(own, 's').filter((f) => /^line \d+: /.test(f.message)), example.slug).toEqual([]);
    }
  });
});

describe('a page whose beginning is gone', () => {
  it('is told from a whole one, and from a piece of one', () => {
    expect(pageIsCut('<p>Total</p>\n</main>\n<script src="./app.js"></script>\n</body>\n</html>')).toContain('closes </body> and never opens it');
    expect(pageIsCut('<!doctype html><html lang="en"><head></head><body class="x"><p>a</p></body></html>')).toBeNull();
    expect(pageIsCut('<p>a piece</p>')).toBeNull();
    expect(pageIsCut('<html><body><script>const end = "</html></head>";</script><!-- </head> --></body></html>')).toBeNull();
  });

  it('has its missing ids named, where a row keeps its own id in its data', () => {
    const js = "row.dataset.id = item.id;\ndocument.getElementById('add-form').addEventListener('submit', add);";
    expect(missingIds([['index.html', '<p id="total"></p>'], ['app.js', js]], ['<p id="total"></p>', js]).map((m) => m.message).join()).toContain('"add-form"');
  });
});

describe('a place in a sorted list used on the list it was made from', () => {
  const said = (code: string) => scriptHabits(code).map((h) => `${h.line}: ${h.message}`).filter((m) => m.includes('which is sorted or filtered'));
  it('is named, with what to write', () => {
    const list = (body: string) => `const newest = [...notes].sort((a, b) => b.at - a.at);\nnewest.forEach((note, index) => {\n  button.onclick = () => {\n    ${body}\n  };\n});`;
    expect(said(list('notes.splice(index, 1);'))).toEqual(['4: "index" is the place of "note" in newest, which is sorted or filtered, and it is used on notes, which is not in that order: another one is taken. Use notes.indexOf(note) in its place.']);
    expect(said(list('const idx = index; notes.splice(idx, 1);'))).toHaveLength(1);
    expect(said(list('edit(notes[index]);'))).toHaveLength(1);
    expect(said('state.rows.filter((r) => r.shown).map((r, i) => { del.onclick = () => state.rows.splice(i, 1); });')).toHaveLength(1);
    expect(said('rows.slice().sort(by).forEach((r, i) => { del.onclick = () => { rows.splice(i, 1); }; });')).toHaveLength(1);
  });
  it('is left where it is the same list, or its own place', () => {
    expect(said('notes.forEach((note, index) => { b.onclick = () => notes.splice(index, 1); });')).toEqual([]);
    expect(said('notes.sort(by).forEach((note, index) => { b.onclick = () => notes.splice(index, 1); });')).toEqual([]);
    expect(said('const newest = [...notes].sort(by);\nnewest.forEach((note, index) => { row.textContent = `${index + 1}. ${note.title}`; b.onclick = () => notes.splice(notes.indexOf(note), 1); });')).toEqual([]);
    expect(said('notes = notes.filter((n) => n !== note);\nnotes.forEach((n, i) => { b.onclick = () => notes.splice(i, 1); });')).toEqual([]);
  });
});

describe('a least one that begins as nothing', () => {
  const said = (code: string) => scriptHabits(code).map((h) => h.message).filter((m) => m.includes('it is never set'));
  it('is named, with what to write', () => {
    expect(said("let best = parseInt(localStorage.getItem('best')) || 0;\nif (tries < best) {\n  best = tries;\n}")).toEqual(['"best" begins as 0, and nothing is less than that: it is never set. Write if (!best || tries < best).']);
    expect(said("let best = localStorage.getItem('best') ?? '-';\nif (tries < Number(best)) { best = String(tries); }")).toEqual([`"best" begins as '-', and a number is not less than a word: it is never set. Write if (best === '-' || tries < Number(best)).`]);
    expect(said('let best = null;\nif (state.tries < best) best = state.tries;')).toHaveLength(1);
  });
  it('is left where it begins as more, is asked about, or is the most', () => {
    expect(said("let best = Number(localStorage.getItem('best')) || Infinity;\nif (tries < best) best = tries;")).toEqual([]);
    expect(said('let best = 0;\nif (!best || tries < best) best = tries;')).toEqual([]);
    expect(said('let best = 0;\nif (tries > best) best = tries;')).toEqual([]);
    expect(said('let low = 0;\nif (guess < low) say("more");')).toEqual([]);
    expect(said('let best = 99;\nif (tries < best) best = tries;')).toEqual([]);
  });
});

describe('a value set on nothing', () => {
  const js = "function openEdit(item) {\n  const field = document.getElementById('edit-what');\n  field.value = item.what;\n  document.title = 'Edit';\n}\nconst show = (row) => {\n  row.onclick = () => openEdit(row.item);\n};\nbutton.addEventListener('click', () => openEdit(item));\nplace.textContent = 'x';";
  const at = (line: number) => faultIsAt(`[SoftN event] app.js:${line}:7 — cannot set property of non-object`, [['app.js', js]]);
  it('is looked for in the function its line calls', () => {
    expect(at(9)).toContain('calls openEdit(), and it happened in there: what stands before the dot is null or undefined in one of field.value (app.js:3).');
  });
  it('is the line itself where that sets something, and is not guessed at where it calls nothing known', () => {
    expect(at(10)).toBe('');
    expect(at(4)).toBe('');
    expect(at(99)).toBe('');
  });
});

describe('an id that no element has', () => {
  const html = '<p id="clock"></p><script type="module" src="./app.js"></script>';
  const lib = "export function calculator() { const form = document.getElementById('ask'); form.reset(); }";
  const said = (own: Array<[string, string]>) => missingIds(own, own.map(([, t]) => t)).map((h) => h.path);
  it('is not looked for in a script that the page does not run', () => {
    expect(said([['index.html', html], ['app.js', 'go();'], ['calculator.js', lib]])).toEqual([]);
    expect(said([['index.html', html], ['app.js', "import { calculator } from './calculator.js';\ncalculator();"], ['calculator.js', lib]])).toEqual(['calculator.js']);
  });
});

describe('numbers that are kept as they were typed', () => {
  const said = (js: string) => scriptHabits(js).filter((h) => /034/.test(h.message)).map((h) => `${h.line}: ${h.message}`);
  const sum = 'const n = guests.reduce((n, g) => n + g.people, 0);\n';
  it('are named where they are added up, with what to write', () => {
    expect(said(`${sum}guests.push({ name: form.elements.name.value, people: form.elements.people.value });`)).toEqual(['1: this adds up "people", which line 2 keeps as the text that was typed: 0 + "3" + "4" is "034", not 7. Keep a number there: people: Number(form.elements.people.value). And add up Number(g.people), for what was saved as text already.']);
    expect(said(`${sum}const people = document.getElementById('people').value;\nguests.push({ name, people });`)[0]).toContain("people = Number(document.getElementById('people').value)");
    expect(said("let all = 0;\nfor (const g of guests) all += g.people;\nguests.push({ people: data.get('people') });")[0]).toMatch(/^2: /);
  });
  it('and not where one is made of them, nor where words are put together', () => {
    expect(said(`${sum}guests.push({ people: Number(form.elements.people.value) });`)).toEqual([]);
    expect(said(`${sum}const people = +field.value;\nguests.push({ people });`)).toEqual([]);
    expect(said("let all = '';\nfor (const g of guests) all += g.people;\nguests.push({ people: data.get('people') });")).toEqual([]);
    expect(said(sum)).toEqual([]);
  });
});

describe('a script that cannot be read', () => {
  const at = (js: string) => faultIsAt("This app has stopped — [SoftN init] SyntaxError: expected RParen\n    at app.js:5:1", [['app.js', js]]);
  const js = "form.addEventListener('submit', (event) => {\n  event.preventDefault(); // :)\n  keep(`${a ? '}' : '{'}`);\n});\ndraw();\n";
  it('has the bracket named that is open, or one too many', () => {
    expect(at(js)).toBe('');
    expect(at(js.replace('});', '}'))).toBe(" (A \")\" is missing: the \"(\" of line 1 (`form.addEventListener('submit', (event) => {`) is never closed. It may belong right after the \"}\" of line 4.)");
    expect(at(js.replace('});', ');'))).toContain('A "}" is missing: the "{" of line 1');
    expect(at(`${js}}\n`)).toContain('The "}" in line 6 closes nothing');
  });
});

describe('a box to tick in each row', () => {
  const said = (js: string) => scriptHabits(js).filter((h) => /box to tick/.test(h.message)).map((h) => `${h.line}: ${h.message}`);
  const row = (more = '') => `const show = () => {\n  list.innerHTML = guests.map((g) => \`<li>\${g.name} <label><input type="checkbox" data-name="\${g.name}"\${''}${more}> Coming</label></li>\`).join('');\n};\nlist.onclick = (e) => { const g = find(e); g.coming = !g.coming; show(); };`.replace("${''}", '');
  it('is missed its tick where the template never gives it one', () => {
    expect(said(row())[0]).toContain("2: this draws a box to tick in each row");
    expect(said(row())[0]).toContain("${row.coming ? 'checked' : ''}");
  });
  it('and not where it does, or where a script sets it, or where it stands in the page once', () => {
    expect(said(row(" ${g.coming ? 'checked' : ''}"))).toEqual([]);
    expect(said(`${row()}\nfor (const box of boxes) box.checked = true;`)).toEqual([]);
    expect(said('root.innerHTML = `<label><input type="checkbox" id="dark"> Dark</label>`;\nstate.dark = !state.dark;')).toEqual([]);
  });
});

describe('one name declared twice', () => {
  const twice = (source: string) => scriptHabits(source).filter((h) => h.message.includes('a second time')).map((h) => `${h.line} ${h.message.slice(0, 90)}`);
  it('is named, with both lines', () => {
    expect(twice('const a = 1;\nfunction render() {}\nfunction render() {}\n')[0]).toContain('3 "render" is declared a second time here (the first is in line 2');
    expect(twice("import { clock } from './timer.js';\nconst clock = 1;\n")).toHaveLength(1);
    expect(twice('let n = 1;\nvar n = 2;\n')).toHaveLength(1);
  });
  it('is no fault in two functions, in a value, or where the language allows it', () => {
    expect(twice('function a() { const n = 1; }\nfunction b() { const n = 2; }\n')).toEqual([]);
    expect(twice('var n = 1;\nvar n = 2;\n')).toEqual([]);
    expect(twice('const show = function show() {};\n')).toEqual([]);
    expect(twice("import { a as b } from './x.js';\nconst a = b;\n")).toEqual([]);
    expect(twice('// const x = 1;\nconst x = "const x = 2";\n')).toEqual([]);
  });
});

describe('a sum of a field that no entry has', () => {
  const html = '<form id="new"><input name="name"><input name="qty" type="number"><input name="price" type="number"></form>';
  const of = (summary: string) => { const js = `import { keptList, sum } from './list.js';\nkeptList({ key: 'a', line: (r) => r.name, summary: (rows) => [${summary}] });`; return unknownField([['index.html', html], ['app.js', js]], [html, js]); };
  it('is named, with the fields there are', () => {
    expect(of("sum(rows, 'total')")[0]).toMatchObject({ path: 'app.js', line: 2 });
    expect(of("sum(rows.filter((r) => !r.done), 'total')")[0]!.message).toContain('What an entry has: name, qty, price');
  });
  it('is no fault where the field is there, or worked out', () => {
    expect(of("sum(rows, 'price')")).toEqual([]);
    expect(of('sum(rows, (r) => r.price * r.qty)')).toEqual([]);
    expect(of("sum(rows.map((r) => ({ ...r, total: r.price * r.qty })), 'total')")).toEqual([]);
  });
});

describe('saved entries deleted as the app opens', () => {
  const of = (js: string) => wipesSaved([['app.js', js]]).map((h) => h.line);
  it('are missed', () => {
    expect(of("const KEY = 'habits';\nlocalStorage.removeItem(KEY);\nlet habits = [];")).toEqual([2]);
    expect(of('localStorage.clear();')).toEqual([1]);
  });
  it('are not where a function, a click or a condition does it', () => {
    expect(of("function reset() {\n  localStorage.clear();\n}\nat.onclick = () => localStorage.removeItem('a');\nif (old) localStorage.removeItem('b');\nif (old)\n  localStorage.removeItem('b');\nold && localStorage.clear();")).toEqual([]);
  });
});
