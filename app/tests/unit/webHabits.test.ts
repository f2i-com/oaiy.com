import { describe, expect, it } from 'vitest';
import { checkProject } from '../../src/softn/softn';
import { WEB_STARTER_EXAMPLES } from '../../src/softn/knowledge/web-starters.generated';
import { backendHabits, codeOnly, pageGivesAll, pageHabits, scriptHabits, jsxHabits, sqlClock } from '../../src/softn/webHabits';
import { Vfs } from '../../src/vfs/vfs';

const said = (source: string, vue = false) => scriptHabits(source, vue).map((h) => `${h.line}: ${h.message.split(' ')[0]}`);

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
