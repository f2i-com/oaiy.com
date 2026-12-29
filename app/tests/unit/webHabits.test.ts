import { describe, expect, it } from 'vitest';
import { checkProject } from '../../src/softn/softn';
import { WEB_STARTER_EXAMPLES } from '../../src/softn/knowledge/web-starters.generated';
import { codeOnly, pageHabits, scriptHabits } from '../../src/softn/webHabits';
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

  it('names an async function the load event runs, whose failure is lost', () => {
    const load = 'async function load() {\n  draw(await get());\n}\n';
    for (const lost of ['window.onload = load;', 'window.onload = load', "window.addEventListener('load', load);", 'addEventListener("load", load, { once: true })', "globalThis.addEventListener( 'load' , load )"]) {
      const [habit, ...more] = scriptHabits(load + lost);
      expect(habit?.line, lost).toBe(4);
      expect(habit.message, lost).toContain('if load() fails as the app starts, nothing reports it');
      expect(habit.message, lost).toContain('`load();`');
      expect(more).toEqual([]);
    }
    expect(said('const start = async () => {\n  await go();\n}\nwindow.onload = start;')).toEqual(['4: if']);
    for (const lost of ['window.onload = async () => {\n  await go();\n};', "window.addEventListener('load', async function () {\n  await go();\n});", 'window.onload = async (): Promise<void> => {\n  await go();\n};']) {
      expect(scriptHabits(lost).map((h) => h.message.split(' as ')[0]), lost).toEqual(['if this async function fails']);
    }
    for (const heard of [
      'load();',
      'load().catch(show);',
      'await load();',
      "window.addEventListener('load', () => { load(); });",
      "document.addEventListener('DOMContentLoaded', load);",
      "button.addEventListener('click', load);",
      "image.addEventListener('load', load); image.onload = load; frame.onload = async () => { await go(); };",
      'window.onload = load();',
      'window.onload = later;',
      'if (window.onload === load) go();',
      'setTimeout(load, 10);',
    ])
      expect(said(load + heard), heard).toEqual([]);
    // One that hears its own failures, and one that never ends.
    expect(said('window.onload = async () => {\n  try {\n    await go();\n  } catch (e) {\n    show(e);\n  }\n};')).toEqual([]);
    expect(said('async function loop() {\n  while (true) {\n    await tick();\n  }\n}\nwindow.onload = loop;')).toEqual([]);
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
    pageHabits('<script'.repeat(40_000), true);
    pageHabits('<body '.repeat(40_000), true);
    pageHabits('<!-- '.repeat(40_000), true);
    expect(performance.now() - from).toBeLessThan(3000);
  });

  it('reads a page: its own scripts and its Vue marks', () => {
    const page = '<!doctype html>\n<body onload="go()">\n<p title="{{ a }}">{{ n }}</p>\n<script>\n  confirm("a");\n</script>\n<script src="a.js"></script>\n<script type="application/json">{"a": "confirm(1)"}</script></body>';
    expect(pageHabits(page).map((h) => h.line)).toEqual([5]);
    expect(pageHabits(page, true).map((h) => h.line)).toEqual([5, 3]);
    // What is not the page: a comment, and text in a script. A script written in from the page's edge is read as one that is not.
    expect(pageHabits('<!-- <body onload="a()"> <script>confirm(1)</script> {{ a }} -->\n<body>\n<script>const w = \'<body onload="print()">\';</script>', true)).toEqual([]);
    expect(pageHabits('<body>\n  <script type="module">\n    async function load() {\n      await go();\n    }\n    window.onload = load;\n  </script>').map((h) => h.line)).toEqual([6]);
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
