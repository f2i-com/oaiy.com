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
const check = async (name, fn) => {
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
    ['clipboard', "(async () => { try { await navigator.clipboard.writeText('x'); say('works'); } catch { say('fails'); } })();", 'copying this way is refused'],
    ['execCommand', "say(document.execCommand('copy') ? 'works' : 'fails');", 'copying this way is refused'],
    ['subtle', "Promise.resolve().then(() => crypto.subtle.digest('SHA-256', new Uint8Array(1))).then(() => say('works'), () => say('fails'));", 'crypto.subtle is not here'],
    ['popover', "try { document.querySelector('ul').showPopover(); say('works'); } catch { say('fails'); }", 'popovers are not here'],
    ['date', "say(new Date(2027, 1, 1).toLocaleDateString('en-GB') === '01/02/2027' ? 'works' : 'fails');", '"en-GB" is formatted as US English'],
    ['money', "say(new Intl.NumberFormat('en-AU', { style: 'currency', currency: 'AUD' }).format(5) === '$5.00' ? 'works' : 'fails');", '"en-AU" is formatted as US English'],
  ];
  await check('each habit the check warns of does not work in this runtime, and the check names it', async () => {
    await app('habits', {
      'index.html': html(`${habits.map(([name]) => `<button id="${name}">${name}</button>`).join('')}<ul></ul><script type="module" src="./app.js"></script>`),
      'app.js': habits.map(([name, code]) => `document.getElementById('${name}').onclick = () => { const say = (t) => document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>${name} ' + t + '</li>'); ${code} };`).join('\n'),
    });
    const checked = await tool('softn_check', { app: 'habits' });
    for (const [name, , words] of habits) expect(checked.content.includes(words), `${name} was not named:\n${checked.content}`);
    for (const [name] of habits) {
      await press(name);
      await until('habits', `${name} `);
    }
    const page = await shown('habits');
    for (const [name] of habits) expect(page.includes(`${name} fails`), `${name} works now: take it out of webHabits.ts and web-starters.md`);
  });

  await check("the window's own handlers are never called, and the listeners the check names instead are", async () => {
    const events = ['load', 'resize', 'scroll', 'keydown', 'keyup', 'click', 'mousemove', 'pointerdown'];
    await app('handlers', {
      'index.html': html('<button>Go</button><ul></ul><div style="height:3000px"></div><script type="module" src="./app.js"></script>'),
      'app.js': `const seen = new Set();
const say = (t) => { if (!seen.has(t)) { seen.add(t); document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>' + t + '</li>'); } };
${events.map((e) => `window.on${e} = () => say('handler ${e}'); window.addEventListener('${e}', () => say('listener ${e}'));`).join('\n')}`,
    });
    const checked = await tool('softn_check', { app: 'handlers' });
    for (const e of events) expect(checked.content.includes(`window.on${e} is never called`), `${e} was not named:\n${checked.content}`);
    await press('Go');
    await page.keyboard.press('k');
    const box = await page.evaluate(() => { const r = window.harness.frame().getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; });
    await page.mouse.move(...box);
    await page.mouse.move(box[0] + 20, box[1] + 20);
    await page.mouse.wheel({ deltaY: 200 });
    await page.setViewport({ width: 1100, height: 800 });
    for (const e of events) await until('handlers', `listener ${e}`);
    const worked = (await shown('handlers')).match(/handler \w+/g) ?? [];
    expect(!worked.length, `these work now, take them out of webHabits.ts and web-starters.md: ${worked.join(', ')}`);
  });

  await check('a failure as the app starts is told to nobody, unless it is awaited, as the check says', async () => {
    const load = "async function load() {\n  const r = await fetch('./none.json');\n  if (!r.ok) throw new Error('no such file');\n}\n";
    const files = (call) => ({ 'index.html': html('<p>Page</p><script type="module" src="./app.js"></script>'), 'app.js': `${load}${call}` });
    await app('unheard', files('load();'));
    const unheard = await tool('softn_check', { app: 'unheard' });
    expect(unheard.content.includes('if load() fails as the app starts, nothing reports it'), unheard.content);
    await new Promise((r) => setTimeout(r, 500));
    expect(!(await shown('unheard')).includes('no such file'), 'the runtime reports it now: take it out of webHabits.ts and web-starters.md');
    await app('heard', files('await load();'));
    const heard = await tool('softn_check', { app: 'heard' });
    expect(heard.content.includes('Render errors:') && heard.content.includes('no such file') && !heard.content.includes('warning'), heard.content);
  });

  await check('a page whose code never ran is said to show nothing, with the reason; one that shows something late is not', async () => {
    await app('empty', { 'index.html': html('<div id="app"></div><script>function start() { document.getElementById("app").textContent = "Started"; }</script>', '<body onload="start()">') });
    const empty = await tool('softn_check', { app: 'empty' });
    expect(empty.content.includes("the body's onload is never called") && empty.content.includes('But the page has no text, control or picture on it'), empty.content);
    await app('late', { 'index.html': html('<div id="app"></div><script>window.addEventListener("load", () => setTimeout(() => { document.getElementById("app").textContent = "Started"; }, 300));</script>') });
    const late = await tool('softn_check', { app: 'late' });
    expect(!late.isError && !late.content.includes('no text, control or picture') && !late.content.includes('warning'), late.content);
  });

  await check('what the guide says to write instead works: copying, asking, sizes, dates and money', async () => {
    await app('instead', {
      'index.html': html('<div id="box" style="width:300px;height:20px"></div><button id="copy">Copy</button><button id="ask">Ask</button><dialog id="d"><p>Delete it?</p><button id="yes">Delete</button></dialog><ul></ul><script type="module" src="./app.js"></script>'),
      'app.js': `const $ = (id) => document.getElementById(id);
const say = (t) => document.querySelector('ul').insertAdjacentHTML('beforeend', '<li>' + t + '</li>');
$('copy').onclick = async () => { await softn.device.clipboardWrite('copied in the app'); say('copied'); };
softn.device.clipboardWrite('taken unasked').then((r) => say(r?.ok ? 'took the clipboard' : 'not unasked'), () => say('not unasked'));
$('ask').onclick = () => { say('box ' + $('box').offsetWidth); $('d').showModal(); };
$('yes').onclick = () => { $('d').close(); say('deleted'); };
new ResizeObserver(() => say('width ' + $('box').getBoundingClientRect().width)).observe($('box'));
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const day = (d) => \`\${d.getDate()} \${months[d.getMonth()]} \${d.getFullYear()}\`;
const money = (n) => \`\${n < 0 ? '-' : ''}$\${Math.abs(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}\`;
say(day(new Date(2027, 1, 1)) + ' ' + money(1234.5) + ' ' + money(-2));`,
    });
    const checked = await tool('softn_check', { app: 'instead' });
    expect(!checked.isError && checked.content.includes('no problems found in the files'), checked.content);
    await until('instead', 'width 300');
    await until('instead', '1 Feb 2027 $1,234.50 -$2.00');
    // Without a click, the clipboard is not the app's to write.
    await until('instead', 'not unasked');
    await press('Copy');
    await until('instead', 'copied');
    const held = await page.evaluate(async () => { window.focus(); return navigator.clipboard.readText(); });
    expect(held === 'copied in the app', `the clipboard holds: ${held}`);
    await press('Ask');
    await until('instead', 'box 300');
    await press('Delete');
    await until('instead', 'deleted');
  });

  await check("a Vue template is named, as the starter's Vue shows nothing for it", async () => {
    const made = await tool('softn_examples', { name: 'vue', install_to: 'vue' });
    const root = made.content.match(/vue\/[\w-]+/)[0];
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
} finally {
  await browser.close();
  await server.close();
}
console.log(failures ? `${failures} failed` : 'all passed');
process.exit(failures ? 1 : 0);
