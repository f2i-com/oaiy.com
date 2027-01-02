// Web apps (SoftN engine 2) as models write them, in the real preview: what softn_check warns of really does not
// work in the installed runtime, and what it says to write instead does; a page that shows nothing is said to be
// empty; and the agent can tell the page's controls apart.   node tests/e2e/webapps.mjs
//
// A SoftN update that makes a habit work fails its line here: take the habit out of src/softn/webHabits.ts and
// src/softn/web-starters.md then.
import { existsSync } from 'node:fs';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

if (!existsSync('public/softn/index.html')) {
  console.log('skipped: the SoftN runtime is not installed (npm run fetch:softn)');
  process.exit(0);
}
const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));
const server = await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
const browser = await puppeteer.launch({ executablePath, headless: true });
// This page may read the clipboard, to see what an app put there. Nothing is granted for writing it: an app copies with
// what a person's browser gives it. (`overridePermissions` would refuse everything it does not name.)
await (await browser.target().createCDPSession()).send('Browser.setPermission', { permission: { name: 'clipboard-read' }, setting: 'granted', origin: base });
let failures = 0;
// (node tests/e2e/webapps.mjs timer: only those with that in their name; 1/3: every third, to run them side by side)
const [, part, parts] = /^(\d+)\/(\d+)$/.exec(process.argv[2] ?? '') ?? [];
let at = 0;
const check = async (name, fn) => {
  if (parts ? at++ % parts !== part - 1 : process.argv[2] && !name.includes(process.argv[2])) return;
  try {
    await fn();
    console.log(`ok   ${name}`);
  } catch (error) {
    failures++;
    console.log(`FAIL ${name}\n     ${String(error.message).split('\n').join('\n     ')}`);
  }
};
const expect = (cond, msg) => {
  if (!cond) throw new Error(msg);
};

const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 820 });
await page.goto(`${base}/tests/e2e/preview-harness.html`);
await page.waitForFunction(() => document.title === 'ready', { timeout: 30_000 });
const tool = (name, input = {}) => page.evaluate((n, i) => window.harness.tool(n, i), name, input);
/** A web app of these files (its manifest and an empty style are given). */
const app = (root, files) =>
  page.evaluate((r, all) => { for (const [path, text] of all) window.harness.write(`${r}/${path}`, text); }, root, Object.entries({
    'manifest.json': JSON.stringify({ name: root, version: '1.0.0', engine: 2, main: 'index.html' }),
    ...files,
  }));
const html = (body, tag = '<body>') => `<!doctype html><html lang="en"><head><title>App</title></head>${tag}${body}</body></html>`;
const frame = async () => (await page.evaluateHandle(() => window.harness.frame())).asElement().contentFrame();
/** A press of the button by this name, as a person's: a real click, which the browser counts as theirs. */
const press = async (name) => (await frame()).locator(`::-p-aria([name="${name}"][role="button"])`).setTimeout(10_000).click();
const shown = async (root) => (await tool('softn_inspect', { app: root })).content;
const until = async (root, words) => {
  let content = '';
  for (let i = 0; i < 40 && !content.includes(words); i++) {
    if (i) await new Promise((r) => setTimeout(r, 200));
    content = await shown(root);
  }
  expect(content.includes(words), `never showed "${words}":\n${content}`);
  return content;
};

try {
  // [the habit, code that says "works" when it does, what the check says of it]
  const habits = [
    ['confirm', "try { confirm('Sure?'); say('works'); } catch { say('fails'); }", 'confirm() throws here'],
    ['prompt', "try { prompt('Name'); say('works'); } catch { say('fails'); }", 'prompt() throws here'],
  ];
  /** An app with a button for each: a press runs its code, which says its name and how it went. */
  const buttons = (root, all, first = '') =>
    app(root, {
      'index.html': html(`${all.map(([name]) => `<button id="${name}">${name}</button>`).join('')}<ul></ul><div id="menu" popover>The menu</div><input id="field" value="from the field"><script type="module" src="./app.js"></script>`),
      'app.js': `${first}\n` + all.map(([name, code]) => `document.getElementById('${name}').onclick = () => { const say = (t) => document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>${name} ' + t + '</li>'); ${code} };`).join('\n'),
    });
  await check('each habit the check warns of does not work in this runtime, and the check names it', async () => {
    await buttons('habits', habits);
    const checked = await tool('softn_check', { app: 'habits' });
    for (const [name, , words] of habits) expect(checked.content.includes(words), `${name} was not named:\n${checked.content}`);
    for (const [name] of habits) {
      await press(name);
      await until('habits', `${name} `);
    }
    const page = await shown('habits');
    for (const [name] of habits) expect(page.includes(`${name} fails`), `${name} works now: take it out of webHabits.ts and web-starters.md`);
  });

  await check('a <select> in JSX and the time in SQL are wrong in this runtime, the check names both, and what it says to write instead works', async () => {
    await app('react-habits', {
      'index.html': html('<div id="root"></div><script type="module" src="./main.jsx"></script>'),
      'main.jsx': `import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import sqlite from 'softn:sqlite';
const db = await sqlite.open('a.db');
const { at } = await db.first('SELECT CURRENT_TIMESTAMP AS at');
const options = ['one', 'two', 'three'].map((v) => <option key={v} value={v}>{v}</option>);
function App() {
  const [choice, setChoice] = useState('two');
  return <main>
    <select aria-label="bare" value={choice} onChange={(e) => setChoice(e.target.value)}>{options}</select>
    <select aria-label="with ref" value={choice} onChange={(e) => setChoice(e.target.value)} ref={(el) => { if (el) el.value = choice; }}>{options}</select>
    <p>{\`chosen: \${choice}\`}</p><p>{\`sql: \${at}\`}</p>
  </main>;
}
createRoot(document.getElementById('root')).render(<App />);`,
    });
    const checked = await tool('softn_check', { app: 'react-habits' });
    expect(!checked.isError && checked.content.includes('line 10: a <select> shows its last option') && checked.content.includes("line 5: SQLite's clock stands still"), checked.content);
    const page = await until('react-habits', 'sql: ');
    expect(page.includes('[select "bare" = "three"'), `a <select> begins with its value now: take it out of webHabits.ts and web-starters.md\n${page}`);
    expect(page.includes('sql: 2026-01-01 00:00:00'), `SQLite tells the time now: take it out of webHabits.ts and web-starters.md\n${page}`);
    expect(page.includes('[select "with ref" = "two"'), page);
    const chosen = await tool('softn_interact', { app: 'react-habits', actions: [{ select: 'with ref', value: 'one' }] });
    expect(chosen.content.includes('chosen: one') && chosen.content.includes('[select "with ref" = "one"'), chosen.content);
  });

  await check("the agent's keys go where a person's would: Enter sends a form once, a game hears its keys, and a form the browser refuses says why", async () => {
    const say = "const say = (t) => document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>' + t + '</li>');";
    await app('keys', {
      'index.html': html('<form><input aria-label="Name" required><input aria-label="Price" type="number" min="0"><textarea aria-label="Note"></textarea><button>Save</button></form><ul></ul><script type="module" src="./app.js"></script>'),
      'app.js': `${say}\ndocument.querySelector('form').addEventListener('submit', (e) => { e.preventDefault(); say('sent'); });\nwindow.addEventListener('keydown', (e) => say('down ' + e.code));\ndocument.addEventListener('keyup', (e) => say('up ' + e.code));`,
    });
    const held = await tool('softn_interact', { app: 'keys', actions: [{ key: 'ArrowRight', hold: 200 }, { key: 'Space' }, { key: '7' }, { key: 'w' }] });
    for (const code of ['ArrowRight', 'Space', 'Digit7', 'KeyW']) expect(held.content.includes(`down ${code}`) && held.content.includes(`up ${code}`), `${code}:\n${held.content}`);
    const refused = await tool('softn_interact', { app: 'keys', actions: [{ fill: 'Price', value: '1.5' }, { click: 'Save' }] });
    expect(/clicked \[button "Save"\], but the browser did not send the form\. "Name": .+ "Price": /.test(refused.content) && !refused.content.includes('sent\n'), refused.content);
    const sent = await tool('softn_interact', { app: 'keys', actions: [{ fill: 'Price', value: '1' }, { fill: 'Note', value: 'a' }, { key: 'Enter' }, { fill: 'Name', value: 'Ana' }, { key: 'Enter' }] });
    expect(!sent.content.includes('did not send') && (sent.content.match(/^\s*sent$/gm) ?? []).length === 1, sent.content);
  });

  await check('a key goes to what has the focus: Enter presses a button, a start button that hid itself is out of the way, and a page asking whether its fields are right is no refusal', async () => {
    const say = "const said = []; const say = (t) => { said.push(t); document.querySelector('p').textContent = said.join(', '); };";
    const body = '<form><input aria-label="Name" required><input aria-label="Email" required><button id="save">Save</button></form><button id="start">Start</button><button id="more">More</button><input type="checkbox" aria-label="Sound"><p></p>';
    const code = `${say}
const form = document.querySelector('form'), save = document.getElementById('save');
form.addEventListener('input', () => { save.disabled = !form.checkValidity(); });
form.addEventListener('submit', (e) => { e.preventDefault(); say('sent'); });
document.getElementById('start').onclick = (e) => { e.target.hidden = true; say('begun'); };
document.getElementById('more').onclick = () => say('more');
document.querySelector('[type=checkbox]').onchange = (e) => say('sound ' + e.target.checked);
document.querySelector('[aria-label=Name]').addEventListener('keypress', (e) => { if (e.keyCode === 13) say('keypress'); });
window.addEventListener('keydown', (e) => { if (!e.target.closest || !e.target.closest('button, input')) say('game ' + e.code); });`;
    await app('focus', { 'index.html': html(`${body}<script type="module" src="./app.js"></script>`), 'app.js': code });
    // (the same as a plain web page, whose fields and forms the bridge sees to by itself)
    await page.evaluate((text) => window.harness.write('plain/index.html', text), html(`${body}<script>${code}</script>`));
    const steps = [{ click: 'Start' }, { key: 'ArrowRight' }, { click: 'More' }, { key: 'Enter' }, { key: 'Space' }, { click: 'Sound' }, { key: 'Space' }, { fill: 'Name', value: 'Ann' }, { key: 'Enter' }, { fill: 'Email', value: 'a@b' }, { key: 'Enter' }];
    for (const [name, input] of [['softn_interact', { app: 'focus', actions: steps }], ['page_interact', { path: 'plain/index.html', actions: steps }]]) {
      if (name === 'page_interact') await tool('page_check', { path: 'plain/index.html' });
      const { content } = await tool(name, input);
      // (in a web app the runtime takes Enter in a form's field for itself, so no keypress follows)
      expect(content.includes(`begun, game ArrowRight, more, more, more, sound true, sound false,${name === 'page_interact' ? ' keypress,' : ''} sent`) && !content.includes('did not send'), `${name}:\n${content}`);
    }
  });

  await check('keys reach what a page made to catch them, a button that goes is pressed once, and Enter sends a form with one field to type in', async () => {
    const page1 = `<button id="go">Go</button><form id="one"><input aria-label="Find"><input type="button" value="Clear"><input type="range"></form>
<div contenteditable aria-label="Note" id="note">x</div><textarea aria-hidden="true" id="catch" style="position:absolute;opacity:0;width:1px;height:1px"></textarea><p></p>`;
    const code = `const said = []; const say = (t) => { said.push(t); document.querySelector('p').textContent = said.join(', '); };
document.getElementById('go').onclick = (e) => { e.target.hidden = true; say('go'); };
document.getElementById('one').addEventListener('submit', (e) => { e.preventDefault(); say('sent'); document.getElementById('note').focus(); });
document.getElementById('note').addEventListener('keydown', (e) => { say('note ' + e.key); document.getElementById('catch').focus(); });
document.getElementById('catch').addEventListener('keydown', (e) => say('catch ' + e.key));
document.body.addEventListener('keydown', (e) => { if (e.target === document.body) say('page ' + e.key); });`;
    await page.evaluate((text) => window.harness.write('catch/index.html', text), html(`${page1}<script>${code}</script>`));
    await tool('page_check', { path: 'catch/index.html' });
    const { content } = await tool('page_interact', { path: 'catch/index.html', actions: [{ click: 'Go' }, { key: 'x' }, { fill: 'Find', value: 'a' }, { key: 'Enter' }, { key: 'a' }, { key: 'b' }] });
    expect(content.includes('go, page x, sent, note a, catch b'), content);
    await page.evaluate((text) => window.harness.write('catch/index.html', text), html(`${page1}<script>${code}\ndocument.getElementById('go').focus();</script>`));
    await tool('page_check', { path: 'catch/index.html' });
    const times = await tool('page_interact', { path: 'catch/index.html', actions: [{ key: 'Enter', times: 3 }] });
    expect(times.content.includes('go, page Enter, page Enter'), times.content);
  });

  await check('what pages commonly do works, and the check says nothing of it: copying, popovers, crypto.subtle, dates and money', async () => {
    const works = [
      ['copy', "navigator.clipboard.writeText('copied by the app').then(() => say('works'), (e) => say(e.message));"],
      ['execute', "const f = document.getElementById('field'); f.focus(); f.select(); say(document.execCommand('copy') ? 'works' : 'fails');"],
      ['subtle', "crypto.subtle.digest('SHA-256', new TextEncoder().encode('a')).then((b) => say(new Uint8Array(b)[0] === 202 ? 'works' : 'is wrong'), (e) => say(e.message));"],
      ['popover', "const m = document.getElementById('menu'); m.showPopover(); say(m.matches(':popover-open') ? 'works' : 'fails'); m.hidePopover();"],
      ['date', "say(new Date(2027, 1, 1).toLocaleDateString('en-GB') === '01/02/2027' && new Date(2027, 1, 1).toLocaleDateString('de-DE') === '1.2.2027' ? 'works' : 'fails');"],
      ['money', "say((1234.5).toLocaleString('en-AU', { style: 'currency', currency: 'AUD' }) === '$1,234.50' ? 'works' : 'fails');"],
      ['read', "navigator.clipboard.readText().then(() => say('reads what the person copied'), () => say('works'));"],
    ];
    // Without a click, the clipboard is not the app's to write.
    await buttons('works', works, "navigator.clipboard.writeText('taken unasked').then(() => document.body.append('took the clipboard'), () => document.body.append('asked in vain'));");
    const checked = await tool('softn_check', { app: 'works' });
    expect(!checked.isError && checked.content.includes('no problems found in the files'), checked.content);
    await until('works', 'asked in vain');
    const held = () => page.evaluate(async () => { window.focus(); return navigator.clipboard.readText(); });
    for (const [name] of works) {
      await press(name);
      const said = (await until('works', `\n${name} `)).split('\n').find((line) => line.startsWith(`${name} `));
      expect(said === `${name} works`, said);
      if (name === 'copy') expect((await held()) === 'copied by the app', `the clipboard holds: ${await held()}`);
      if (name === 'execute') expect((await held()) === 'from the field', `the clipboard holds: ${await held()}`);
    }
  });

  await check("the window's own handlers are called, as its listeners are", async () => {
    const events = ['load', 'resize', 'scroll', 'keydown', 'keyup', 'click', 'mousemove', 'pointerdown'];
    await app('handlers', {
      'index.html': html('<button>Go</button><ul></ul><div style="height:3000px"></div><script type="module" src="./app.js"></script>'),
      'app.js': `const seen = new Set();
const say = (t) => { if (!seen.has(t)) { seen.add(t); document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>' + t + '</li>'); } };
${events.map((e) => `window.on${e} = () => say('handler ${e}'); window.addEventListener('${e}', () => say('listener ${e}'));`).join('\n')}`,
    });
    const checked = await tool('softn_check', { app: 'handlers' });
    expect(!checked.isError && checked.content.includes('no problems found in the files'), checked.content);
    await press('Go');
    await page.keyboard.press('k');
    const box = await page.evaluate(() => { const r = window.harness.frame().getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; });
    await page.mouse.move(...box);
    await page.mouse.move(box[0] + 20, box[1] + 20);
    await page.mouse.wheel({ deltaY: 200 });
    await page.setViewport({ width: 1100, height: 800 });
    for (const e of events) for (const kind of ['listener', 'handler']) await until('handlers', `${kind} ${e}`);
  });

  await check('a failure as the app starts is in the check, wherever the async function is called from', async () => {
    const load = "async function load() {\n  const r = await fetch('./none.json');\n  if (!r.ok) throw new Error('no such file');\n}\n";
    const calls = {
      called: 'load();',
      awaited: 'await load();',
      ready: "document.addEventListener('DOMContentLoaded', load);",
      given: "window.addEventListener('load', load);",
      onload: 'window.onload = async () => {\n  await load();\n};',
      microtask: 'queueMicrotask(load);',
      each: '[1].forEach(async () => {\n  await load();\n});',
      kept: 'const loading = load();',
    };
    for (const [name, call] of Object.entries({ ...calls, caught: 'load().catch(() => {});' })) {
      await app(name, { 'index.html': html('<p>Page</p><script type="module" src="./app.js"></script>'), 'app.js': `${load}${call}` });
      const { content } = await tool('softn_check', { app: name });
      expect(!content.includes('warning') && (name in calls ? content.includes('Render errors:') && content.includes('no such file') : !content.includes('no such file')), `${call}\n${content}`);
    }
  });

  await check('a page whose code never ran is said to show nothing; one that begins with its body, or shows something late, is not', async () => {
    const start = '<div id="app"></div><script>function start() { document.getElementById("app").textContent = "Started"; }</script>';
    await app('empty', { 'index.html': html(start) });
    const empty = await tool('softn_check', { app: 'empty' });
    expect(empty.content.includes('But the page has no text, control or picture on it'), empty.content);
    await app('body', { 'index.html': html(start, '<body onload="start()">') });
    await app('late', { 'index.html': html('<div id="app"></div><script>window.addEventListener("load", () => setTimeout(() => { document.getElementById("app").textContent = "Started"; }, 300));</script>') });
    for (const name of ['body', 'late']) {
      const { isError, content } = await tool('softn_check', { app: name });
      expect(!isError && !content.includes('no text, control or picture') && !content.includes('warning'), content);
      await until(name, 'Started');
    }
  });

  await check('what the guide says of asking and of sizes is so', async () => {
    await app('instead', {
      'index.html': html('<div id="box" style="width:300px;height:20px"></div><div id="above"></div><div id="below" style="width:200px;height:20px"></div><button id="ask">Ask</button><button id="move">Move</button><dialog id="d" style="width:240px;padding:0;border:0"><p>Delete it?</p><button id="yes">Delete</button></dialog><ul></ul><script type="module" src="./app.js"></script>'),
      'app.js': `const $ = (id) => document.getElementById(id);
const say = (t) => document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>' + t + '</li>');
say('first line ' + $('box').offsetWidth);
const made = document.createElement('div');
made.style.cssText = 'width:120px;height:10px';
document.body.append(made);
requestAnimationFrame(() => say('made ' + made.offsetWidth));
new ResizeObserver(([entry]) => say('box ' + entry.contentRect.width)).observe($('box'));
$('ask').onclick = () => { $('d').showModal(); requestAnimationFrame(() => say('dialog ' + $('d').getBoundingClientRect().width)); };
$('yes').onclick = () => { $('d').close(); $('box').style.width = '310px'; say('deleted'); };
let told = 0;
new ResizeObserver(() => told++).observe($('below'));
$('move').onclick = async () => {
  const before = told;
  for (let i = 1; i <= 20; i++) { $('above').style.height = i + 'px'; await new Promise(requestAnimationFrame); }
  setTimeout(() => say('told of ' + (told - before) + ' moves at ' + $('below').getBoundingClientRect().top), 200);
};`,
    });
    const checked = await tool('softn_check', { app: 'instead' });
    expect(!checked.isError && checked.content.includes('no problems found in the files'), checked.content);
    for (const words of ['first line 300', 'made 120']) await until('instead', words);
    await press('Ask');
    await until('instead', 'dialog 240');
    await press('Delete');
    for (const words of ['deleted', 'box 310']) await until('instead', words);
    // An observer of sizes is not told of a move: an app that draws again as it is told would never end.
    await press('Move');
    await until('instead', 'told of 0 moves at 4');
  });

  await check("a Vue template is named, as the starter's Vue shows nothing for it", async () => {
    const made = await tool('softn_examples', { name: 'vue', install_to: 'vue' });
    expect(made.content.startsWith('Copied the example into vue/ ('), made.content);
    const root = 'vue';
    await page.evaluate((path) => window.harness.write(path, "import { createApp } from './vendor/vue.js';\ncreateApp({ template: '<b>From a template</b>' }).mount('#app');\n"), `${root}/app.js`);
    const checked = await tool('softn_check', { app: root });
    expect(checked.content.includes('no template compiler'), checked.content);
    expect(!(await shown(root)).includes('From a template'), "the starter's Vue compiles templates now: take it out of webHabits.ts and web-starters.md");
  });

  await check('controls are told apart: a select by its label alone, icon buttons by their names', async () => {
    await app('names', { 'index.html': html('<label>Status <select><option>Open</option><option>Paid</option></select></label><button aria-label="Delete Ada">✕</button><button aria-label="Delete Bob" onclick="this.remove()">✕</button><button aria-label="Save">Save</button>') });
    await tool('softn_check', { app: 'names' });
    const before = await shown('names');
    expect(before.includes('[select "Status" = "Open"') && before.includes('[button "✕" named "Delete Ada"]') && before.includes('[button "Save"]'), before);
    const used = await tool('softn_interact', { app: 'names', actions: [{ select: 'Status', value: 'Paid' }, { click: 'Delete Bob' }] });
    expect(!used.isError && used.content.includes('[select "Status" = "Paid"') && used.content.includes('Delete Ada') && !used.content.split('now shows:')[1].includes('Delete Bob'), used.content);
  });
  await check('an input in a group keeps what it says of itself, and is found by it; one typed in stays an input', async () => {
    await app('groups', {
      'index.html': html(`<div role="group" aria-label="Filters"><input placeholder="Search tasks"><button>Go</button></div>
<div role="group" aria-labelledby="none"><input name="town"></div>
<div role="group" aria-labelledby="mail"><span id="mail">Send me mail</span><input type="checkbox" name="email"></div>
<div role="group" aria-labelledby="count"><span id="count">Guests</span><button>-</button><input type="number" value="2"><button>+</button></div>
<label><select name="status"><option>Open</option><option>Paid</option></select></label>
<div role="combobox" aria-label="City"><input value="Perth"></div>
<div role="combobox" aria-label="Sort" aria-expanded="false" aria-controls="list" id="sort">By name</div><div role="listbox" id="list" hidden><div role="option">By name</div><div role="option" aria-disabled="true">By date</div><div role="option">By amount</div></div>
<script type="module" src="./app.js"></script>`),
      'app.js': `const sort = document.getElementById('sort'), list = document.getElementById('list');
const open = (on) => { list.hidden = !on; sort.setAttribute('aria-expanded', String(on)); };
sort.addEventListener('click', () => open(list.hidden));
for (const option of list.children) option.addEventListener('click', () => { if (option.getAttribute('aria-disabled')) return; sort.textContent = option.textContent; open(false); });`,
    });
    await tool('softn_check', { app: 'groups' });
    const before = await shown('groups');
    for (const line of ['[text input "Search tasks" = ""]', '[text input "town" = ""]', '[ ] checkbox "Send me mail"', '[number input "Guests" = "2"]', '[select "status" = "Open"', '[text input "City" = "Perth"]', '[select "Sort" = "By name"]']) expect(before.includes(line), `${line} in\n${before}`);
    const used = await tool('softn_interact', { app: 'groups', actions: [{ fill: 'Search tasks', value: 'tax' }, { click: 'email' }, { fill: 'City', value: 'Hobart' }, { select: 'Sort', value: 'By amount' }] });
    for (const line of ['[text input "Search tasks" = "tax"]', '[x] checkbox "Send me mail"', '[text input "City" = "Hobart"]', '[select "Sort" = "By amount"]']) expect(!used.isError && used.content.includes(line), `${line} in\n${used.content}`);
    const none = await tool('softn_interact', { app: 'groups', actions: [{ select: 'Sort' }] });
    expect(none.isError && none.content.includes('nothing chosen: give "value" one of its options: By name | By date | By amount'), none.content);
    const off = await tool('softn_interact', { app: 'groups', actions: [{ select: 'Sort', value: 'By date' }] });
    expect(off.isError && off.content.includes('does not let "By date" be chosen: it is disabled') && off.content.includes('[select "Sort" = "By amount"]'), off.content);
  });
  await check("a classic app's fields and selects are found by their labels, and chosen in like the browser's own", async () => {
    await page.evaluate((all) => { for (const [path, text] of all) window.harness.write(`classic/${path}`, text); }, Object.entries({
      'manifest.json': JSON.stringify({ name: 'Classic', version: '1.0.0', main: 'index.html', files: { ui: ['index.html'], logic: ['main.js'] } }),
      'main.js': "let name = ''\nlet owed = ''\nlet sort = 'name'\nlet tags = ['r']\n",
      'index.html': `<script src="main.js"></script>
<App>
  <Field label="Name"><Input :bind={name} /></Field>
  <Field label="Owed"><Input type="number" :bind={owed} /></Field>
  <Select label="Sort" :bind={sort} options={[{ label: "By name", value: "name" }, { label: "By amount", value: "owed" }]} />
  <Select multiple label="Tags" :bind={tags} options={[{ label: "Red", value: "r" }, { label: "Blue", value: "b" }, { label: "Green", value: "g" }]} />
  <Text>{name + " owes " + owed + ", sorted by " + sort + ", tagged " + tags.slice().sort().join("+")}</Text>
</App>
`,
    }));
    const checked = await tool('softn_check', { app: 'classic' });
    expect(!checked.isError, checked.content);
    const before = await shown('classic');
    expect(before.includes('[text input "Name" = ""]') && before.includes('[number input "Owed" = ""]') && before.includes('[select "Sort" = "By name"]'), before);
    const used = await tool('softn_interact', { app: 'classic', actions: [{ fill: 'Name', value: 'Cy' }, { fill: 'Owed', value: '75' }, { select: 'Sort', value: 'By amount' }, { select: 'Tags', value: ['Blue', 'Green'] }, { wait: 200 }] });
    expect(!used.isError && used.content.includes('Cy owes 75, sorted by owed, tagged b+g') && used.content.includes('chose "By amount" in "Sort"') && !used.content.includes('(open)'), used.content);
    const wrong = await tool('softn_interact', { app: 'classic', actions: [{ select: 'Sort', value: 'By date' }] });
    expect(wrong.isError && wrong.content.includes('has no option "By date"; its options: By name | By amount') && !wrong.content.includes('(open)'), wrong.content);
  });

  /** OAIY's own try of an app (src/agent/tryApp.ts). */
  const tried = (root) => page.evaluate(async (r) => (await import('/src/agent/tryApp.ts')).tryApp(window.harness.preview, r, true), root);
  /** A file of an example in the guide for web apps: the nth block of its kind under "Small apps". */
  const guide = async (kind, nth) => [...(await tool('softn_docs', { topic: 'web-starters#Small apps' })).content.matchAll(/```(\w+)\r?\n([\s\S]*?)```/g)].filter((m) => m[1] === kind)[nth][2];

  await check('the small apps to start from work, as they stand and changed as the guide says, when OAIY uses them', async () => {
    for (const name of ['kept-list', 'calculator']) {
      const copied = await tool('softn_examples', { name, install_to: `small/${name}` });
      expect(!copied.isError && copied.content.includes('It works as it stands'), copied.content);
      const trial = await tried(`small/${name}`);
      expect(trial.wrong?.length === 0 && trial.did.length === (name === 'calculator' ? 3 : 8), JSON.stringify(trial));
    }
    const text = (path) => page.evaluate((p) => new TextDecoder().decode(window.harness.read(p)), path);
    const put = async (root, form, script) => {
      const old = await text(`${root}/index.html`);
      await page.evaluate((files) => { for (const [path, words] of files) window.harness.write(path, words); }, [[`${root}/index.html`, old.replace(/<form[\s\S]*<\/form>/, () => form)], [`${root}/app.js`, script]]);
    };
    await put('small/kept-list', await guide('html', 0), await guide('js', 0));
    const runs = await tried('small/kept-list');
    expect(runs.wrong?.length === 0 && ['In all: 230 km', 'Trail: 150 km', 'Road: 80 km', '2027-01-01: 60 km, Trail'].every((line) => runs.page.includes(line)), JSON.stringify(runs));
    await put('small/calculator', `<form id="ask">${['width', 'height', 'coats'].map((n) => `<label>${n} <input name="${n}" type="number"></label>`).join('')}<button>Work it out</button></form>`, await guide('js', 2));
    const paint = await tried('small/calculator');
    expect(paint.wrong?.length === 0 && paint.page.includes('108 litres of paint'), JSON.stringify(paint));
    // and with a place for the rows, the sums or the answer taken out of the page
    for (const [name, drop] of [['kept-list', /<ul id="rows">[\s\S]*<ul id="summary"><\/ul>/], ['calculator', /<(\w+) id="answer"[\s\S]*?<\/\1>/]]) {
      const old = await text(`small/${name}/index.html`);
      expect(drop.test(old), `${name} has no such place: ${old}`);
      await page.evaluate(([path, words]) => window.harness.write(path, words), [`small/${name}/index.html`, old.replace(drop, '')]);
      const bare = await tried(`small/${name}`);
      expect(bare.wrong?.length === 0 && bare.page.includes(name === 'calculator' ? 'litres of paint' : 'Trail: 150 km'), JSON.stringify(bare));
      await page.evaluate(([path, words]) => window.harness.write(path, words), [`small/${name}/index.html`, old]);
    }
    // nothing of the try is left for the person
    expect((await shown('small/kept-list')).includes('Nothing here yet.'), await shown('small/kept-list'));
    // (an app that was there and was changed: what the person has in it is put back as it was, once OAIY has tried it)
    const mine = () => page.evaluate(async () => { const { preview } = window.harness; const aside = preview.setAside({ kind: 'app', root: 'small/kept-list' }); aside.putBack(); await preview.check({ kind: 'app', root: 'small/kept-list' }); return aside.had; });
    expect(!(await mine()), 'nothing is saved in it yet');
    const added = await tool('softn_interact', { app: 'small/kept-list', actions: [{ fill: 'Date', value: '2027-01-05' }, { fill: 'Kilometres', value: '42' }, { click: 'Add' }] });
    expect(added.content.includes('2027-01-05: 42 km'), added.content);
    const changed = await page.evaluate(async () => (await import('/src/agent/tryApp.ts')).tryApp(window.harness.preview, 'small/kept-list', true, undefined, { knew: new Set() }));
    expect(typeof changed === 'object' && !changed.wrong.length && !changed.page.includes('42 km') && changed.did.at(-1).startsWith('looked at it with what had been saved'), JSON.stringify(changed));
    await new Promise((done) => setTimeout(done, 400));
    expect(await mine(), 'what the person had is kept');
    const back = await shown('small/kept-list');
    expect(back.includes('2027-01-05: 42 km') && back.split('km').length === (await shown('small/kept-list')).split('km').length && !back.includes('Maple') && !back.includes('60 km'), back);
    await page.evaluate(() => window.harness.preview.forget({ kind: 'app', root: 'small/kept-list' }));
    // (and where they have nothing in it, entries are made as the app saved them before its new field)
    const older = async (words) => { const line = await text('small/kept-list/app.js'); await page.evaluate(([path, script]) => window.harness.write(path, script), ['small/kept-list/app.js', line.replace('${run.shoes}', () => words)]);
      return page.evaluate(async () => (await import('/src/agent/tryApp.ts')).tryApp(window.harness.preview, 'small/kept-list', true, undefined, { knew: new Set(['id', 'done', 'date', 'km']) })); };
    const bare = await older('${run.shoes}');
    expect(bare.wrong?.some((w) => w.startsWith('Started with entries as the app saved them before the change, the page shows "undefined" in')), JSON.stringify(bare));
  });

  await check('the list to start from takes an edit, a search, a choice, a question and buttons, each as a line in app.js', async () => {
    const copied = await tool('softn_examples', { name: 'kept-list', install_to: 'small/more' });
    expect(!copied.isError && copied.content.includes('edit: true'), copied.content);
    const at = (file) => `small/more/${file}`;
    const old = await page.evaluate((p) => new TextDecoder().decode(window.harness.read(p)), at('index.html'));
    const js = (await guide('js', 0)).replace('tick: false,', `tick: true,\n${(await guide('js', 1)).trimEnd()}`);
    await page.evaluate((all) => { for (const [path, words] of all) window.harness.write(path, words); }, [[at('index.html'), old.replace(/<form[\s\S]*<\/form>/, `<form id="new"><label>Route <input name="route" required></label>${(await guide('html', 0)).replace(/<\/?form[^>]*>/g, '')}</form>`)], [at('app.js'), js.replace('${run.date}:', '${run.route} ${run.date}:')]]);
    const trial = await tried('small/more');
    expect(trial.wrong?.length === 0, JSON.stringify(trial));
    for (const part of ['in "Show shoes"', 'into "Search"', 'to "Walnut" in "Route", and pressed "Save"']) expect(trial.did.some((d) => d.includes(part)), `${part}: ${JSON.stringify(trial.did)}`);
    const use = async (...actions) => (await tool('softn_interact', { app: 'small/more', actions })).content;
    const put = (route, km, shoes, date) => [{ fill: 'Route', value: route }, { fill: 'Date', value: date }, { fill: 'Kilometres', value: km }, { select: 'Shoes', value: shoes }, { click: 'Add' }];
    const two = await use(...put('Lake', '7', 'Trail', '2027-01-02'), ...put('Hill', '5', 'Road', '2027-01-01'));
    expect(two.indexOf('Hill 2027') < two.indexOf('Lake 2027') && two.includes('In all: 12 km'), two);
    const road = await use({ select: 'Show shoes', value: 'Road' });
    expect(road.includes('In all: 5 km') && !road.includes('Lake 2027'), road);
    const changed = await use({ select: 'Show shoes', value: 'All' }, { click: 'Edit', nth: 2 }, { fill: 'Kilometres', value: '8' }, { click: 'Save' }, { click: 'Lake 2027-01-02: 8 km, Trail' });
    expect(changed.includes('In all: 13 km') && changed.includes('[button "Add"]') && !changed.includes('"Cancel"') && /\[x\] checkbox "Lake/.test(changed), changed);
    const cleared = await use({ click: 'Remove what is done' });
    expect(!cleared.includes('Lake') && cleared.includes('In all: 5 km'), cleared);
    await tool('softn_check', { app: 'small/more' });
    const again = await shown('small/more');
    expect(again.includes('Hill 2027') && !again.includes('Lake'), again);
    const no = await use({ click: 'Delete' }, { click: 'No' });
    expect(no.includes('Hill 2027') && !no.includes('Are you sure?'), no);
    const yes = await use({ click: 'Delete' }, { click: 'Yes' });
    expect(!yes.includes('Hill 2027') && yes.includes('Nothing here yet'), yes);
  });

  await check('the timer to start from runs down, holds, goes on and takes its stages in turn, and is a stopwatch without them', async () => {
    const copied = await tool('softn_examples', { name: 'timer', install_to: 'small/timer' });
    expect(!copied.isError && copied.content.includes('It works as it stands'), copied.content);
    const trial = await tried('small/timer');
    expect(trial.wrong?.length === 0 && trial.did.some((d) => d.includes('to go on')), JSON.stringify(trial));
    const at = (file) => `small/timer/${file}`;
    const old = await page.evaluate((p) => new TextDecoder().decode(window.harness.read(p)), at('index.html'));
    const write = async (files) => {
      await page.evaluate((all) => { for (const [path, words] of all) window.harness.write(path, words); }, files);
      await tool('softn_check', { app: 'small/timer' });
    };
    const use = async (...actions) => (await tool('softn_interact', { app: 'small/timer', actions })).content;
    // work and breaks in turns, each of them counted, and the time that ran while the app was shut with them
    await write([[at('index.html'), old.replace(/<form[\s\S]*<\/form>/, '<form id="settings"><label>Work <input name="work" type="number" step="any" value="0.02"></label><label>Rest <input name="rest" type="number" step="any" value="0.02"></label></form>')], [at('app.js'), (await guide('js', 3)).replace('rounds: 8', 'rounds: 2')]]);
    const turns = await use({ click: 'Start' }, { wait: 1500 });
    expect(turns.includes('Break') && turns.includes('Done today: 1') && turns.includes('"Pause"'), turns);
    await new Promise((done) => setTimeout(done, 4500));
    const over = await shown('small/timer');
    expect(over.includes('That was the day') && over.includes('Done today: 2') && over.includes('00:00') && over.includes('"Start"'), over);
    await tool('softn_check', { app: 'small/timer' });
    const again = await shown('small/timer');
    expect(again.includes('That was the day') && again.includes('Done today: 2'), again);
    const anew = await use({ click: 'Start' }, { wait: 300 }, { click: 'Pause' });
    expect(anew.includes('Work') && anew.includes('Round 1') && anew.includes('"Continue"'), anew);
    // and a stopwatch, with no form, no Lap and no list in the page
    await write([[at('index.html'), old.replace(/<form[\s\S]*<\/form>/, '')], [at('app.js'), await guide('js', 4)]]);
    const laps = await use({ click: 'Start' }, { wait: 1200 }, { click: 'Lap' }, { wait: 700 }, { click: 'Lap' }, { click: 'Pause' });
    expect(/00:01\.[2-9] \(00:01\.[2-9]\)/.test(laps) && /00:0[01]\.\d \(00:0[12]\.\d\)/.test(laps) && laps.includes('Paused') && laps.includes('Fastest: lap 2, 00:0'), laps);
    const held = /00:0\d\.\d(?! ?\()/.exec(laps.split('Paused')[1])?.[0];
    await tool('softn_check', { app: 'small/timer' });
    const kept = await shown('small/timer');
    expect(held && kept.includes(held) && kept.includes('"Continue"'), `${held}: ${kept}`);
    const cleared = await use({ click: 'Reset' });
    expect(cleared.includes('00:00.0') && cleared.includes('Ready') && !/\(00:0/.test(cleared), cleared);
  });

  await check('a box for the answer is said to be read-only, is not typed in, and its answer counts when OAIY uses the app', async () => {
    await app('miles', {
      'index.html': html('<label>Kilometres <input id="km" type="number"></label><label>Miles <input id="mi" type="number" readonly></label><button id="go">Convert</button><script type="module" src="./app.js"></script>'),
      'app.js': "document.getElementById('go').addEventListener('click', () => { document.getElementById('mi').value = String(Math.round(Number(document.getElementById('km').value) * 0.621371)); });",
    });
    const before = await shown('miles');
    expect(before.includes('[number input "Miles" = ""] (read-only)') && !before.includes('[number input "Kilometres" = ""] (read-only)'), before);
    const typed = await tool('softn_interact', { app: 'miles', actions: [{ fill: 'Miles', value: '5' }] });
    expect(typed.isError && typed.content.includes('"Miles" is read-only'), typed.content);
    const trial = await tried('miles');
    expect(trial.wrong?.length === 0 && trial.did[0] === 'put in Kilometres: 60, and pressed "Convert"' && trial.page.includes('[number input "Miles" = "56"] (read-only)'), JSON.stringify(trial));
  });

  await check('OAIY changes an entry with its Edit, and uses the search, when it tries an app', async () => {
    const js = (saves) => `let notes = JSON.parse(localStorage.getItem('n') ?? '[]'); const at = (id) => document.getElementById(id); let held = null;
const show = () => { localStorage.setItem('n', JSON.stringify(notes)); at('list').replaceChildren(...notes.filter((n) => n.title.includes(at('find').value)).map((n) => { const li = document.createElement('li'); li.append(n.title); for (const [t, f] of [['Edit', () => { held = n; at('change').hidden = false; at('changed').value = n.title; }], ['Delete', () => { notes = notes.filter((x) => x !== n); show(); }]]) { const b = document.createElement('button'); b.textContent = t; b.onclick = f; li.append(' ', b); } return li; })); };
at('new').onsubmit = (e) => { e.preventDefault(); notes.push({ title: at('title').value }); e.target.reset(); show(); };
at('find').oninput = show;${saves ? " at('ok').onclick = () => { held.title = at('changed').value; at('change').hidden = true; show(); };" : ''} show();`;
    const page = html('<form id="new"><label>Title <input id="title" required></label><button>Save</button></form><div id="change" hidden><label>Title <input id="changed"></label><button id="ok">Save</button></div><label>Search <input id="find"></label><ul id="list"></ul><script type="module" src="./app.js"></script>');
    await app('edits', { 'index.html': page, 'app.js': js(true) });
    const good = await tried('edits');
    expect(good.wrong?.length === 0 && good.did.some((d) => d.includes('to "Walnut"')) && good.did.some((d) => d.includes('into "Search"')), JSON.stringify(good));
    await app('deaf', { 'index.html': page, 'app.js': js(false) });
    const deaf = await tried('deaf');
    expect(deaf.wrong?.join().includes('"Walnut" is not in the list'), JSON.stringify(deaf));
  });

  await check('a box that is drawn again without its tick is said to be, and one that keeps it is not', async () => {
    const rows = (tick) => `const rows = [{ n: 'Ann' }, { n: 'Bob' }]; const list = document.getElementById('list'); const show = () => { list.innerHTML = rows.map((r) => \`<li><label><input type="checkbox" data-n="\${r.n}"${tick}> \${r.n}</label></li>\`).join('') + rows.filter((r) => r.on).length; }; list.addEventListener('change', (e) => { const r = rows.find((x) => x.n === e.target.dataset.n); r.on = !r.on; show(); }); show();`;
    for (const [root, tick, forgets] of [['boxes', '', true], ['ticks', " \${r.on ? 'checked' : ''}", false]]) {
      await app(root, { 'index.html': html('<ul id="list"></ul><script type="module" src="./app.js"></script>'), 'app.js': rows(tick) });
      const said = (await tool('softn_interact', { app: root, actions: [{ click: 'Bob' }] })).content;
      expect(said.includes('drew that box again without its tick') === forgets && said.includes('checkbox "Bob"'), said);
      expect((await tool('softn_check', { app: root })).content.includes('box to tick in each row') === forgets, tick);
    }
  });

  await check('OAIY chooses past the name of a list, presses what is for the whole list, and sees a tick that deletes', async () => {
    const wrong = async (name, form, js) => {
      await app(name, { 'index.html': html(`<form id="new"><label>Name <input id="name" required></label>${form}<button>Add</button></form><ul id="list"></ul><button id="clear">Clear all</button><script type="module" src="./app.js"></script>`), 'app.js': js });
      const t = await tried(name);
      return typeof t === 'string' ? t : t.wrong.join() || t.did.join('; ');
    };
    const js = (row, list, clear) => `let rows = JSON.parse(localStorage.getItem('rows') ?? '[]');\nconst at = (id) => document.getElementById(id);\nconst keep = () => { localStorage.setItem('rows', JSON.stringify(rows)); draw(); };\nconst draw = () => { at('list').innerHTML = rows.map((r) => \`<li><label><input type="checkbox" \${r.done ? 'checked' : ''}> \${r.name} ${row}</label> <button>Delete</button></li>\`).join(''); };\nat('new').addEventListener('submit', (e) => { e.preventDefault(); rows.push({ name: at('name').value, day: at('day')?.value }); e.target.reset(); keep(); });\nat('list').addEventListener('click', (e) => { const i = [...at('list').children].indexOf(e.target.closest('li')); ${list} });\nat('clear').addEventListener('click', () => { ${clear} });\ndraw();`;
    const good = "if (e.target.closest('button')) { rows.splice(i, 1); keep(); } else if (e.target.matches('input')) { rows[i].done = e.target.checked; keep(); }";
    const day = ' <label>Day <select id="day" required><option value="">Day</option><option>Sunday</option><option>Monday</option></select></label>';
    let said = await wrong('whole', day, js('${r.day}', good, 'rows = []; keep();'));
    expect(said.includes('Day: Sunday') && said.includes('pressed "Clear all"'), said);
    said = await wrong('whole4', day, js('', good, 'rows = []; keep();').replace(', day: at(\'day\')?.value', ''));
    expect(said.includes('"Sunday" was put in "Day", and it is neither on the page nor in what the app saves'), said);
    said = await wrong('whole2', '', js('', good, 'change([]);'));
    expect(said.includes('Pressing "Clear all" raised an error') && said.includes('change'), said);
    said = await wrong('whole3', '', js('', "if (e.target.matches('input, button')) { rows.splice(i, 1); keep(); }", 'rows = []; keep();'));
    expect(said.includes('the entry was deleted'), said);
  });
  await check('words are put in the field that takes them, not in the box to tick that is called as the field reads now', async () => {
    await app('rename', {
      'index.html': html('<ul id="l"></ul><script type="module" src="./app.js"></script>'),
      'app.js': "let name = 'Meditate';\nconst l = document.getElementById('l');\nfunction draw() { l.innerHTML = `<li><label><input type=\"checkbox\"> ${name}</label> <button>Edit</button></li>`; l.querySelector('button').onclick = () => { const f = document.createElement('input'); f.value = name; f.onchange = () => { name = f.value; draw(); }; l.firstChild.append(f); }; }\ndraw();",
    });
    const use = async (...actions) => (await tool('softn_interact', { app: 'rename', actions })).content;
    const said = await use({ click: 'Edit' }, { fill: 'Meditate', value: 'Swim' });
    expect(said.includes('checkbox "Swim"') && !said.includes('Meditate"]'), said);
    const box = await use({ fill: 'Swim', value: 'true' });
    expect(box.includes('[x] checkbox "Swim"'), box);
  });
  await check('of two buttons with one name, the one beside the field that was just filled is clicked', async () => {
    await app('two', {
      'index.html': html('<form id="a"><label>Kilometres <input id="km" type="number" required></label><button>Convert</button></form><form id="b"><label>Miles <input id="mi" type="number" required></label><button>Convert</button></form><ul><li><input aria-label="Points"><button class="give">Give</button></li><li><input aria-label="Bonus"><button class="give">Give</button></li></ul><p id="out"></p><script type="module" src="./app.js"></script>'),
      'app.js': "const say = (t) => { document.getElementById('out').textContent = t; };\nfor (const id of ['a', 'b']) document.getElementById(id).addEventListener('submit', (e) => { e.preventDefault(); say(`form ${id}`); });\ndocument.querySelectorAll('.give').forEach((b, i) => b.addEventListener('click', () => say(`row ${i + 1}`)));",
    });
    const use = async (...actions) => (await tool('softn_interact', { app: 'two', actions })).content;
    let said = await use({ fill: 'Miles', value: '10' }, { click: 'Convert' });
    expect(said.includes('form b') && !said.includes('did not send'), said);
    said = await use({ fill: 'Kilometres', value: '10' }, { click: 'Convert' });
    expect(said.includes('form a'), said);
    said = await use({ fill: 'Bonus', value: '1' }, { click: 'Give' });
    expect(said.includes('row 2'), said);
    // (said which, it is that one)
    said = await use({ fill: 'Miles', value: '10' }, { click: 'Convert', nth: 1 });
    expect(said.includes('form a'), said);
  });

  await check('a click by a name that a field and a button share is on the button', async () => {
    await app('guess', {
      'index.html': html('<label for="g">Guess</label> <input id="g" type="number" placeholder="Guess"><button id="go">Guess</button><label>Name <input id="n"></label><p id="said"></p><script type="module" src="./app.js"></script>'),
      'app.js': "const at = (id) => document.getElementById(id); let n = 0; at('go').onclick = () => { at('said').textContent = `${at('g').value} is too low, try ${++n}`; }; at('n').onfocus = () => { at('said').textContent += ', named'; };",
    });
    const used = await tool('softn_interact', { app: 'guess', actions: [{ fill: 'Guess', value: '40' }, { click: 'Guess' }, { click: 'Guess', nth: 2 }, { click: 'Name' }] });
    expect(!used.isError && used.content.includes('clicked [button "Guess"]') && used.content.includes('40 is too low, try 2, named'), used.content);
    const trial = await tried('guess');
    expect(trial.wrong?.length === 0 && trial.did.length === 3, JSON.stringify(trial));
  });

  await check('a choice or a box that is filled is chosen or ticked', async () => {
    await app('jar', {
      'index.html': html('<form id="f"><label><input type="radio" name="action" value="in" checked> Put in</label><label><input type="radio" name="action" value="out"> Take out</label><label><input type="checkbox" name="late"> Late</label><button>Add</button></form><p id="said"></p><script type="module" src="./app.js"></script>'),
      'app.js': "let changes = 0; const form = document.getElementById('f'); form.onchange = () => { changes++; }; form.onsubmit = (e) => { e.preventDefault(); const d = new FormData(form); document.getElementById('said').textContent = `${d.get('action')}, ${d.get('late') ?? 'in time'}, ${changes} changes`; };",
    });
    const used = async (...actions) => (await tool('softn_interact', { app: 'jar', actions: [...actions, { click: 'Add' }] })).content;
    const out = await used({ fill: 'action', value: 'out' }, { fill: 'Late', value: 'true' });
    expect(out.includes('chose "Take out"; ticked "Late"') && out.includes('out, on, 2 changes'), out);
    // (said again, nothing is pressed; by its words; and a box is unticked)
    const back = await used({ fill: 'action', value: 'out' }, { fill: 'Late', value: 'true' }, { select: 'action', value: 'Put in' }, { fill: 'Late', value: 'false' });
    expect(back.includes('chose "Put in"; unticked "Late"') && back.includes('in, in time, 4 changes'), back);
    const wrong = await tool('softn_interact', { app: 'jar', actions: [{ fill: 'action', value: 'borrow' }] });
    expect(wrong.isError && wrong.content.includes('"action" has no choice "borrow": its choices are "Put in", "Take out"'), wrong.content);
  });

  await check('a fault in a function that another file calls is told with the place it is in', async () => {
    await app('called', {
      'index.html': html('<button id="go">Go</button><p id="said"></p><script type="module" src="./app.js"></script>'),
      'lib.js': "export const run = (f) => {\n  document.getElementById('said').textContent = [f(1)].join();\n};",
      'app.js': "import { run } from './lib.js';\ndocument.getElementById('go').onclick = () => run(() => {\n  const kept = { one: 1 };\n  return kept.slice();\n});",
    });
    const used = await tool('softn_interact', { app: 'called', actions: [{ click: 'Go' }] });
    // (when SoftN names app.js:4 itself, the sentence goes, and this with it)
    expect(used.isError && used.content.includes('lib.js:2:') && used.content.includes('.slice is in app.js:4.'), used.content);
  });

  await check('an example asked for by the name of the new app is told which name is which', async () => {
    const asked = await tool('softn_examples', { name: 'owed-list', install_to: 'small/owed-list' });
    expect(asked.isError && asked.content.includes('{"name":"kept-list","install_to":"small/owed-list"}') && asked.content.includes('There is no example "owed-list"'), asked.content);
  });

  await check('OAIY starts a timer, pauses it and lets it go on', async () => {
    const timer = (pause) => ({
      'index.html': html('<label>Minutes <input id="m" type="number" value="5"></label><output id="clock">05:00</output><button id="start">Start</button><button id="pause">Pause</button><script type="module" src="./app.js"></script>'),
      'app.js': `const at = (id) => document.getElementById(id); let left = 0; let timer = null;
const show = () => { at('clock').textContent = [Math.floor(left / 60), left % 60].map((n) => String(n).padStart(2, '0')).join(':'); };
at('start').onclick = () => { if (timer) return; left ||= Number(at('m').value) * 60; show(); timer = setInterval(() => { left--; show(); }, 1000); };
at('pause').onclick = () => { ${pause} };`,
    });
    await app('timer', timer('clearInterval(timer); timer = null;'));
    const good = await tried('timer');
    expect(good.wrong?.length === 0 && good.did.length === 4 && /^saw it go from 05:00 to 04:5\d$/.test(good.did[1]), JSON.stringify(good));
    await app('timer', timer("at('pause').title = 'paused';"));
    const bad = await tried('timer');
    expect(bad.wrong?.length === 1 && bad.wrong[0].startsWith('"Pause" was pressed, and the time goes on: 04:'), JSON.stringify(bad));
  });

  await check('OAIY using an app finds what does not work in it', async () => {
    const list = ({ keep = true, drop = 'rows.filter((r) => r !== row)' } = {}) => ({
      'index.html': html('<h1>Jobs</h1><form id="new"><label>Job <input name="job" required></label><button>Add</button></form><ul id="rows"></ul><script type="module" src="./app.js"></script>'),
      'app.js': `let rows = JSON.parse(localStorage.getItem('jobs') ?? '[]');
const change = (next) => { rows = next; ${keep ? "localStorage.setItem('jobs', JSON.stringify(rows));" : ''} show(); };
function show() {
  document.getElementById('rows').replaceChildren(...rows.map((row) => { const li = document.createElement('li'); li.textContent = row; const b = document.createElement('button'); b.textContent = 'Delete'; b.onclick = () => change(${drop}); li.append(b); return li; }));
}
document.getElementById('new').addEventListener('submit', (e) => { e.preventDefault(); change([...rows, new FormData(e.target).get('job')]); e.target.reset(); });
show();`,
    });
    const said = async (root, files) => { await app(root, files); const trial = await tried(root); return trial.wrong?.join('\n') ?? String(trial); };
    const all = [await said('jobs-good', list()), await said('jobs-lost', list({ keep: false })), await said('jobs-stay', list({ drop: 'rows' })), await said('jobs-gone', list({ drop: '[]' }))];
    expect(all[0] === '', all[0]);
    expect(all[1].includes('Started again, it no longer has "Maple", "Birch", "Cedar"'), all[1]);
    expect(all[2] === '"Delete" was pressed, and nothing was deleted.', all[2]);
    expect(all[3] === '"Delete" was pressed on one, and 3 went.', all[3]);
  });
} finally {
  await browser.close();
  await server.close();
}
console.log(failures ? `${failures} failed` : 'all passed');
process.exit(failures ? 1 : 0);
