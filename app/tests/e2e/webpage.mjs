// The live preview of web pages: a page's HTML and CSS render from the
// project, its JavaScript runs on the Zipp VM against the real DOM, and the
// agent's tools check, use and screenshot it at chosen screen sizes; SoftN apps
// and 3D models are screenshotted in the same preview.   node tests/e2e/webpage.mjs
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));
if (!existsSync('public/zipp/zipp_wasm.js')) {
  console.log('skipped: the Zipp engine is not installed (npm run fetch:zipp)');
  process.exit(0);
}

const server = await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
// WebGL (3D models, SoftN's Scene3D) on SwiftShader, which headless Chrome asks to be allowed.
const browser = await puppeteer.launch({ executablePath, headless: true, args: ['--enable-unsafe-swiftshader'] });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 860 });
await page.goto(`${base}/tests/e2e/preview-harness.html`);
await page.waitForFunction(() => document.title === 'ready', { timeout: 60_000 });
const shots = mkdtempSync(join(tmpdir(), 'bot-webpage-'));
// (a run that failed keeps its screenshots, and says where: they are what there is to look at)
process.on('exit', (code) => {
  if (code === 0) rmSync(shots, { recursive: true, force: true });
  else console.log(`\nscreenshots in ${shots}`);
});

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
const expect = (ok, detail) => {
  if (!ok) throw new Error(detail);
};
const write = (files) => page.evaluate((files) => { for (const [p, t] of Object.entries(files)) window.harness.write(p, t); }, files);
const tool = (name, input) => page.evaluate((name, input) => window.harness.tool(name, input), name, input);
const frame = () => page.frames().find((f) => f.url().includes('/webpage/'));
/** A cube of side 1 as a GLB, each face its own colour: POSITION, NORMAL, COLOR_0 and indices. */
function cubeGlb() {
  const faces = [[[0, 0, 1], [1, 0, 0]], [[0, 0, -1], [-1, 0, 0]], [[1, 0, 0], [0, 0, -1]], [[-1, 0, 0], [0, 0, 1]], [[0, 1, 0], [1, 0, 0]], [[0, -1, 0], [1, 0, 0]]];
  const colours = [[0.9, 0.1, 0.1, 1], [0.1, 0.8, 0.1, 1], [0.1, 0.2, 0.9, 1], [0.9, 0.8, 0.1, 1], [0.1, 0.8, 0.8, 1], [0.8, 0.1, 0.8, 1]];
  const pos = [], nor = [], col = [], idx = [];
  faces.forEach(([n, u], f) => {
    const v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
    const base = pos.length / 3;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      pos.push(...[0, 1, 2].map((i) => 0.5 * (n[i] + a * u[i] + b * v[i])));
      nor.push(...n);
      col.push(...colours[f]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });
  const p = new Float32Array(pos), nn = new Float32Array(nor), c = new Float32Array(col), ix = new Uint16Array(idx);
  const bin = Buffer.concat([Buffer.from(p.buffer), Buffer.from(nn.buffer), Buffer.from(c.buffer), Buffer.from(ix.buffer)]);
  const views = [p, nn, c, ix].reduce((all, a, i) => [...all, { buffer: 0, byteOffset: all.length ? all[i - 1].byteOffset + all[i - 1].byteLength : 0, byteLength: a.byteLength, target: i < 3 ? 34962 : 34963 }], []);
  const json = {
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 0.8 } }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: 24, type: 'VEC3', min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5] },
      { bufferView: 1, componentType: 5126, count: 24, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 24, type: 'VEC4' },
      { bufferView: 3, componentType: 5123, count: 36, type: 'SCALAR' },
    ],
  };
  const pad = (b, fill) => Buffer.concat([b, Buffer.alloc((4 - (b.length % 4)) % 4, fill)]);
  const text = pad(Buffer.from(JSON.stringify(json)), 0x20);
  const body = pad(bin, 0);
  const chunk = (type, data) => {
    const h = Buffer.alloc(8);
    h.writeUInt32LE(data.length, 0);
    h.writeUInt32LE(type, 4);
    return Buffer.concat([h, data]);
  };
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + 8 + text.length + 8 + body.length, 8);
  return Buffer.concat([header, chunk(0x4e4f534a, text), chunk(0x004e4942, body)]);
}

/** How many clearly coloured (not grey) pixels each quarter of a saved screenshot has, read in the page. */
const colouredQuarters = (path) =>
  page.evaluate(async (path) => {
    const bitmap = await createImageBitmap(new Blob([window.harness.read(path)], { type: 'image/png' }));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0);
    const { data, width, height } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    const quarters = [0, 0, 0, 0];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        if (Math.max(data[i], data[i + 1], data[i + 2]) - Math.min(data[i], data[i + 1], data[i + 2]) > 60) quarters[(y < height / 2 ? 0 : 2) + (x < width / 2 ? 0 : 1)]++;
      }
    }
    return quarters;
  }, path);

/** How many pixels of a saved screenshot are clearly red, and clearly cyan, read in the page. */
const redAndCyan = (path) =>
  page.evaluate(async (path) => {
    const bitmap = await createImageBitmap(new Blob([window.harness.read(path)], { type: 'image/png' }));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0);
    const { data } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    let red = 0;
    let cyan = 0;
    for (let i = 0; i < data.length; i += 4) {
      const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
      if (r - Math.max(g, b) > 60) red++;
      if (Math.min(g, b) - r > 60) cyan++;
    }
    return { red, cyan };
  }, path);

/** A PNG's width and height, from its header. */
const pngSize = (bytes) => [bytes[16] * 2 ** 24 + bytes[17] * 2 ** 16 + bytes[18] * 256 + bytes[19], bytes[20] * 2 ** 24 + bytes[21] * 2 ** 16 + bytes[22] * 256 + bytes[23]];

await write({
  'site/index.html': `<!doctype html><html><head><title>Bakery</title><link rel="stylesheet" href="css/site.css"></head><body>
<header><h1 id="title">Loading…</h1><nav><a href="about.html">About us</a></nav></header>
<main><button id="add" class="btn">Add a loaf</button> <button onclick="reset()">Start over</button>
<p>Loaves: <span id="count">0</span></p><ul id="menu"></ul><p id="width"></p><p id="from-json"></p></main>
<img src="img/dot.svg" alt="dot" width="20" height="20">
<script src="js/data.js"></script><script src="js/app.js"></script></body></html>`,
  'site/about.html': '<!doctype html><html><body><h1>About the bakery</h1><script>document.body.insertAdjacentHTML("beforeend", "<p>Since 1920</p>")</script></body></html>',
  'site/css/site.css': `body { font-family: system-ui, sans-serif; margin: 0; background: #fff8ee; } header { background: #7a3e12; color: white; padding: 12px 16px; }
header a { color: #ffd; } main { padding: 16px; } .btn { background: #c96; border: 0; padding: 8px 12px; }
@media (max-width: 600px) { header { background: #124e7a; } }`,
  'site/img/dot.svg': '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><circle cx="10" cy="10" r="9" fill="#c33"/></svg>',
  'site/data/menu.json': JSON.stringify(['Sourdough', 'Rye', 'Brioche']),
  'site/js/data.js': 'var BAKERY = { name: "The Bakery" };',
  'site/js/app.js': `let loaves = Number(localStorage.getItem('loaves') || 0);
const count = document.getElementById('count');
function show() { count.textContent = String(loaves); }
function reset() { loaves = 0; localStorage.setItem('loaves', '0'); show(); }
document.getElementById('add').addEventListener('click', (event) => { loaves += 1; localStorage.setItem('loaves', String(loaves)); show(); event.currentTarget.classList.add('used'); });
document.getElementById('title').textContent = BAKERY.name;
fetch('data/menu.json').then((r) => r.json()).then((items) => {
  const menu = document.getElementById('menu');
  items.forEach((item) => { const li = document.createElement('li'); li.textContent = item; li.addEventListener('click', () => { li.textContent = item + ' (picked)'; }); menu.append(li); });
  document.getElementById('from-json').textContent = items.length + ' breads';
});
function measure() { document.getElementById('width').textContent = 'width ' + window.innerWidth; }
window.addEventListener('resize', measure);
measure();
show();`,
  'game/index.html': `<!doctype html><html><body style="margin:0;background:#111"><canvas id="c" width="200" height="100"></canvas><p id="pos" style="color:#fff"></p>
<script>
const ctx = document.getElementById('c').getContext('2d');
let x = 10, frames = 0;
document.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight') { x += 20; e.preventDefault(); } });
function draw() { frames++; ctx.fillStyle = '#111'; ctx.fillRect(0, 0, 200, 100); ctx.fillStyle = '#0c0'; ctx.fillRect(x, 40, 20, 20); document.getElementById('pos').textContent = 'x ' + x + (frames > 3 ? ' animating' : ''); requestAnimationFrame(draw); }
requestAnimationFrame(draw);
</script></body></html>`,
  'broken/index.html': `<!doctype html><html><body><p>before</p><script src="https://cdn.example.com/lib.js"></script><script src="js/missing.js"></script>
<script>document.body.insertAdjacentHTML('beforeend', '<p>ran</p>'); undefinedFunction();</script>
<script>document.body.insertAdjacentHTML('beforeend', '<p>second script still runs</p>');</script></body></html>`,
  'loop/index.html': '<!doctype html><html><body><p>still here</p><script>while (true) {}</script></body></html>',
});

await check('a page renders from the project, and its scripts run on Zipp against the real DOM', async () => {
  const result = await tool('page_check', { path: 'site' });
  expect(!result.isError && result.content.includes('Page: /site/index.html'), result.content);
  const shown = await tool('page_inspect', {});
  expect(shown.content.includes('# The Bakery') && shown.content.includes('Sourdough') && shown.content.includes('3 breads'), shown.content);
  const styled = await frame().evaluate(() => [getComputedStyle(document.querySelector('header')).backgroundColor, document.querySelector('img').naturalWidth, document.querySelector('script') === null || !!document.querySelector('script[data-oaiy-agent-bridge]')]);
  expect(styled[0] === 'rgb(122, 62, 18)' && styled[1] === 20 && styled[2], JSON.stringify(styled));
});

await check('the agent uses the page like a person: listeners, on* attributes and clickable list items', async () => {
  const result = await tool('page_interact', { actions: [{ click: 'Add a loaf' }, { click: 'Add a loaf' }, { click: 'Start over' }, { click: 'Add a loaf' }, { click: 'Rye' }] });
  expect(!result.isError && result.content.includes('Loaves:\n1') && result.content.includes('Rye (picked)'), result.content);
  expect(await frame().evaluate(() => document.getElementById('add').className === 'btn used'), 'the listener did not see its event');
});

await check('boxes with no label, lists and greyed buttons are used as a person uses them', async () => {
  await write({ 'list/index.html': `<!doctype html><title>List</title><h1>List</h1><p id="said">nothing yet</p><ul><li><input type="checkbox"><span contenteditable="true">Milk</span><button>Delete</button></li><li><input type="checkbox"><span contenteditable="true">Bread</span><button>Delete</button></li></ul>
<label>Kind <select id="kind"><option value="">Choose</option><option value="food">Food</option></select></label><label>Name <input id="name"></label><button id="send" disabled>Send</button>
<script>
const said = document.getElementById('said'), send = document.getElementById('send');
document.querySelectorAll('[type=checkbox]').forEach((box) => box.addEventListener('change', () => { said.textContent = 'ticked ' + box.parentElement.querySelector('span').textContent; }));
document.getElementById('name').addEventListener('blur', () => { send.disabled = false; });
send.addEventListener('click', () => { said.textContent = 'sent ' + document.getElementById('kind').value + ' ' + document.getElementById('name').value; });
</script>` });
  const shown = await tool('page_inspect', { path: 'list/index.html' });
  expect(shown.content.includes('[ ] checkbox "Milk"') && shown.content.includes('[ ] checkbox "Bread"'), shown.content);
  const ticked = await tool('page_interact', { path: 'list/index.html', actions: [{ click: 'Bread' }] });
  expect(!ticked.isError && ticked.content.includes('ticked Bread') && ticked.content.includes('[x] checkbox "Bread"'), ticked.content);
  // (a list "filled", and a field "selected"; the button is greyed out until the field is left)
  const sent = await tool('page_interact', { path: 'list/index.html', actions: [{ fill: 'Kind', value: 'food' }, { select: 'Name', value: 'Sam' }, { click: 'Send' }] });
  expect(!sent.isError && sent.content.includes('sent food Sam'), sent.content);
  // (a button the page hides is said to be hidden, not to be only text)
  await write({ 'bill/index.html': '<!doctype html><title>Bill</title><h1>Split a bill</h1><button id="b">Split</button><button>Reset</button><button onclick="document.documentElement.classList.toggle(\'dark\')">Dark</button><script>document.getElementById("b").addEventListener("click", (e) => { e.target.style.display = "none"; });</script>' });
  const gone = await tool('page_interact', { path: 'bill/index.html', actions: [{ click: 'Split' }, { click: 'Split' }] });
  expect(gone.isError && gone.content.includes('"Split" is there, but the page has hidden it') && gone.content.includes('"Reset"'), gone.content);
  // (words that stand there twice are said to)
  await write({ 'twice/index.html': '<!doctype html><title>Twice</title><ul><li>Milk</li><li>Milk</li><li>Bread</li></ul><p id="p"></p><script>document.getElementById("p").append("12.50", "12.50");</script>' });
  const twice = (await tool('page_inspect', { path: 'twice/index.html' })).content;
  expect(twice.includes('Milk   (×2, one after another)\nBread\n12.50   (×2, one after another)'), twice);
  // (a press with nothing behind it is said to have changed nothing, and a word that is no key is no press)
  const dead = await tool('page_interact', { path: 'bill/index.html', actions: [{ click: 'Dark' }, { click: 'Reset' }] });
  expect(!dead.isError && dead.content.includes('clicked [button "Dark"]; clicked [button "Reset"], and nothing on the page changed'), dead.content);
  expect(![ticked, sent].some((r) => /nothing on the page changed|NOTHING CHANGED/.test(r.content)), ticked.content + sent.content);
  const word = await tool('page_interact', { path: 'bill/index.html', actions: [{ key: 'amount' }] });
  expect(word.isError && word.content.includes('"amount" is no key of the keyboard'), word.content);
});

await check('a select that takes several: every chosen option is said, and a list of options is chosen', async () => {
  await write({ 'order/index.html': '<!doctype html><title>Order</title><h1>Order</h1><label for="t">Toppings</label><select id="t" multiple><option selected>Cheese</option><option>Ham</option><option selected>Olives</option><option>Basil</option></select><label for="s">Size</label><select id="s"><option>Small</option><option selected>Large</option></select>' });
  const shown = await tool('page_inspect', { path: 'order/index.html' });
  // (both of the two chosen, not only the first; a select that takes one reads as it did)
  expect(shown.content.includes('[multi-select "Toppings" = "Cheese", "Olives" options: Cheese | Ham | Olives | Basil]') && shown.content.includes('[select "Size" = "Large" options: Small | Large]'), shown.content);
  const chosen = await tool('page_interact', { path: 'order/index.html', actions: [{ select: 'Toppings', value: ['Ham', 'Basil'] }] });
  expect(!chosen.isError && chosen.content.includes('chose "Ham", "Basil" in "Toppings"') && chosen.content.includes('[multi-select "Toppings" = "Ham", "Basil" options:'), chosen.content);
  expect((await frame().evaluate(() => [...document.getElementById('t').selectedOptions].map((o) => o.textContent).join(','))) === 'Ham,Basil', 'the options chosen are not the list');
  // one option by its name replaces the choice; an empty list clears it
  const one = await tool('page_interact', { path: 'order/index.html', actions: [{ select: 'Toppings', value: 'Olives' }] });
  expect(!one.isError && one.content.includes('[multi-select "Toppings" = "Olives" options:'), one.content);
  const none = await tool('page_interact', { path: 'order/index.html', actions: [{ select: 'Toppings', value: [] }] });
  expect(!none.isError && none.content.includes('chose nothing in "Toppings"') && none.content.includes('[multi-select "Toppings" = none chosen options:'), none.content);
  // a list for a select that takes one is refused in words, and nothing changes
  const refused = await tool('page_interact', { path: 'order/index.html', actions: [{ select: 'Size', value: ['Small', 'Large'] }] });
  expect(refused.content.includes('"Size" takes one choice') && refused.content.includes('[select "Size" = "Large"'), refused.content);
  await tool('page_check', { path: 'site' });
});

await check('screen sizes: the page lays out at the size chosen, and the screenshot is that size', async () => {
  const set = await tool('preview_viewport', { preset: 'phone' });
  expect(set.content.includes('390×844'), set.content);
  await new Promise((r) => setTimeout(r, 300));
  const laidOut = await frame().evaluate(() => [window.innerWidth, getComputedStyle(document.querySelector('header')).backgroundColor, document.getElementById('width').textContent]);
  expect(laidOut[0] === 390 && laidOut[1] === 'rgb(18, 78, 122)' && laidOut[2] === 'width 390', JSON.stringify(laidOut));
  const shot = await tool('preview_screenshot', { save_to: 'shots/phone.png' });
  expect(!shot.isError && shot.images === 1 && shot.content.includes('390×844'), JSON.stringify(shot));
  const bytes = await page.evaluate(() => Array.from(window.harness.read('shots/phone.png')));
  expect(pngSize(bytes).join('×') === '390×844', pngSize(bytes).join('×'));
  writeFileSync(join(shots, 'phone.png'), Buffer.from(bytes));
  const desktop = await tool('preview_viewport', { width: 1440, height: 900 });
  expect(desktop.content.includes('1440×900'), desktop.content);
  const full = await tool('preview_screenshot', { full_page: true, save_to: 'shots/desktop.png' });
  expect(!full.isError && full.images === 1, JSON.stringify(full));
  const wide = await page.evaluate(() => Array.from(window.harness.read('shots/desktop.png')));
  expect(pngSize(wide)[0] === 1440, pngSize(wide).join('×'));
  expect(await frame().evaluate(() => document.getElementById('width').textContent) === 'width 1440', 'the page did not see the new size before the screenshot');
  writeFileSync(join(shots, 'desktop.png'), Buffer.from(wide));
  await tool('preview_viewport', { preset: 'fit' });
});

await check('a request survives the preview re-rendering under it', async () => {
  // Edits re-render the page; an inspection running at that moment is asked again, not lost.
  const started = Date.now();
  const report = await page.evaluate(async () => {
    const pending = window.harness.preview.inspect();
    window.harness.preview.render();
    return pending;
  });
  expect(report.ok && report.page.includes('The Bakery'), JSON.stringify(report));
  expect(Date.now() - started < 10_000, `took ${Date.now() - started} ms`);
});

await check('a link to another page of the project opens it in the preview', async () => {
  const started = Date.now();
  const clicked = await tool('page_interact', { path: 'site/index.html', actions: [{ click: 'About us' }] });
  expect(!clicked.isError && clicked.content.includes('clicked [link "About us"]'), clicked.content);
  expect(Date.now() - started < 10_000, `the click's answer took ${Date.now() - started} ms`);
  await page.waitForFunction(() => window.harness.preview.target?.path === 'site/about.html', { timeout: 10_000 });
  const about = await tool('page_inspect', {});
  expect(about.content.includes('About the bakery') && about.content.includes('Since 1920'), about.content);
});

await check('a canvas game animates and takes the keyboard', async () => {
  const result = await tool('page_check', { path: 'game' });
  expect(!result.isError, result.content);
  const moved = await tool('page_interact', { actions: [{ wait: 400 }, { key: 'ArrowRight' }, { key: 'ArrowRight' }, { wait: 200 }] });
  expect(moved.content.includes('x 50 animating'), moved.content);
  // a press repeated by its count and a key held, where a model wrote the same action out again and again; and a
  // list past what a call runs is said to be
  const more = await tool('page_interact', { actions: [{ key: 'ArrowRight', times: 3 }, { key: 'ArrowRight', hold: 150 }] });
  expect(more.content.includes('x 130 animating') && more.content.includes('pressed ArrowRight 3 times') && more.content.includes('held 150 ms'), more.content);
  const many = await tool('page_interact', { actions: Array.from({ length: 23 }, () => ({ key: 'ArrowLeft' })) });
  expect(many.content.includes('the other 3 actions were not run'), many.content);
  const shot = await tool('preview_screenshot', { save_to: 'shots/game.png' });
  expect(!shot.isError && shot.images === 1, JSON.stringify(shot));
  writeFileSync(join(shots, 'game.png'), Buffer.from(await page.evaluate(() => Array.from(window.harness.read('shots/game.png')))));
});

await check('errors and files that did not load are reported, and later scripts still run', async () => {
  const result = await tool('page_check', { path: 'broken/index.html' });
  expect(result.isError && /undefinedFunction/.test(result.content) && result.content.includes('Missing script: js/missing.js') && result.content.includes('cdn.example.com'), result.content);
  const shown = await tool('page_inspect', {});
  expect(shown.content.includes('second script still runs'), shown.content);
});

await check("a Copy button's page is told that the preview does not copy, as a browser tells it, and carries on", async () => {
  await write({ 'copy/index.html': '<!doctype html><html><body><button id="b">Copy</button><p id="p"></p><script>document.getElementById("b").onclick = function () { navigator.clipboard.writeText("x").then(function () { document.getElementById("p").textContent = "Copied"; }, function (e) { document.getElementById("p").textContent = e.name + ": select it instead"; }); };</script></body></html>' });
  const used = await tool('page_interact', { path: 'copy/index.html', actions: [{ click: 'Copy' }, { wait: 200 }] });
  expect(!used.isError && used.content.includes('NotAllowedError: select it instead'), used.content);
});

await check('an endless loop is stopped and said so; the page is still shown', async () => {
  const started = Date.now();
  const result = await tool('page_check', { path: 'loop' });
  expect(result.isError && result.content.includes('ran too long'), result.content);
  expect(Date.now() - started < 15_000, `took ${Date.now() - started} ms`);
  const shown = await tool('page_inspect', {});
  expect(shown.content.includes('still here'), shown.content);
});

await check('nothing of the page runs natively: its markup is inert under the frame\'s CSP', async () => {
  await tool('page_check', { path: 'site' });
  const inert = await frame().evaluate(() => {
    const s = document.createElement('script');
    s.textContent = 'window.__native = 1';
    document.body.append(s);
    return window.__native === undefined;
  });
  expect(inert, 'an inline script ran natively');
});

await check('a SoftN app is screenshotted in the same preview', async () => {
  if (!existsSync('public/softn/index.html')) {
    console.log('     (skipped: the SoftN runtime is not installed)');
    return;
  }
  await page.evaluate(() => window.harness.starter('tasks'));
  const result = await tool('preview_screenshot', { app: 'tasks', save_to: 'shots/app.png' });
  expect(!result.isError && result.images === 1, JSON.stringify(result));
  writeFileSync(join(shots, 'app.png'), Buffer.from(await page.evaluate(() => Array.from(window.harness.read('shots/app.png')))));
  // The app is written as HTML: its index.html is a page of the app, shown as the app draws it, never as a web page.
  const byPath = await tool('preview_screenshot', { path: 'tasks/index.html' });
  const shown = await page.evaluate(() => window.harness.preview.target);
  expect(!byPath.isError && byPath.images === 1 && shown?.kind === 'app' && shown.root === 'tasks', `${JSON.stringify(byPath)} ${JSON.stringify(shown)}`);
  const asPage = await tool('page_check', { path: 'tasks/index.html' });
  expect(asPage.isError && asPage.content.includes('is a page of the SoftN app in tasks/'), asPage.content);
});

await check('a SoftN app\'s buttons are clicked, and text that only looks like one is said to be text', async () => {
  // (a Text takes no @click: the runtime drops it, and what was written as a button does nothing)
  await write({
    'clicks/manifest.json': JSON.stringify({ name: 'Clicks', version: '1.0.0', main: 'ui/main.ui', files: { ui: ['ui/main.ui'], logic: ['logic/main.logic'] } }),
    'clicks/logic/main.logic': 'let count = 0\nfunction add() { count = count + 1 }\nfunction addTen() { count = count + 10 }\n',
    'clicks/ui/main.ui': '<logic src="../logic/main.logic" />\n<App>\n  <Text>count is {count}</Text>\n  <Button @click={add}>Add one</Button>\n  <Box @click={addTen}><Text>Add ten</Text></Box>\n  <Text className="fake" @click={add}>Sound on</Text>\n</App>\n',
  });
  const checked = await tool('softn_check', { app: 'clicks' });
  expect(checked.content.includes('line 6: <Text> takes no events, so its @click never runs') && !checked.content.includes('line 4') && !checked.content.includes('line 5'), checked.content);
  // one match and an "nth" past it is that match; a box that takes clicks is clicked by its text
  const one = await tool('softn_interact', { app: 'clicks', actions: [{ click: 'Add one', nth: 11 }, { click: 'Add ten' }] });
  expect(!one.isError && /count is\s*11/.test(one.content), one.content);
  const text = await tool('softn_interact', { app: 'clicks', actions: [{ click: 'Sound on', nth: 11 }] });
  expect(text.isError && text.content.includes('"Sound on" is on the page as text, but nothing takes a click there') && text.content.includes('softn_check names a handler that is ignored') && text.content.includes('"Add one"'), text.content);
  const none = await tool('softn_interact', { app: 'clicks', actions: [{ click: 'Subtract' }] });
  expect(none.isError && none.content.includes('nothing matches "Subtract"') && !none.content.includes('as text'), none.content);
});

await check('a page of many gradients is screenshotted in WebKit\'s time too', async () => {
  // The screenshot library draws again for every image a page holds where the browser says it is Safari, 100 ms and
  // more apart, and counts a gradient as one: 300 cells were 300 draws, past the 60 s the preview waits. Chrome
  // saying it is Safari takes that road.
  const safari = await browser.newPage();
  await safari.setUserAgent('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15');
  await safari.setViewport({ width: 1000, height: 700 });
  await safari.goto(`${base}/tests/e2e/preview-harness.html`);
  await safari.waitForFunction(() => document.title === 'ready', { timeout: 60_000 });
  const cells = Array.from({ length: 300 }, () => '    <Box className="cell"><Text> </Text></Box>').join('\n');
  await safari.evaluate((files) => { for (const [p, t] of Object.entries(files)) window.harness.write(p, t); }, {
    'board/manifest.json': JSON.stringify({ name: 'Board', version: '1.0.0', main: 'ui/main.ui', files: { ui: ['ui/main.ui'], logic: ['logic/main.logic'] } }),
    'board/logic/main.logic': 'let n = 0\n',
    'board/ui/main.ui': `<logic src="../logic/main.logic" />\n<style>\n.board { display: grid; grid-template-columns: repeat(20, 24px); }\n.cell { width: 24px; height: 24px; background: radial-gradient(circle at 35% 30%, #fff3c4, #d99a1f); }\n</style>\n<App>\n  <Box className="board">\n${cells}\n  </Box>\n</App>\n`,
  });
  const started = Date.now();
  const shot = await safari.evaluate(() => window.harness.tool('preview_screenshot', { app: 'board', save_to: 'shots/board.png' }).then((r) => r, (e) => ({ isError: true, content: String(e.message) })));
  const took = Date.now() - started;
  await safari.close();
  expect(!shot.isError && shot.images === 1, JSON.stringify(shot).slice(0, 300));
  expect(took < 15_000, `the screenshot took ${took} ms`);
});

await check('a 3D model is shown by the viewer and screenshotted from four sides, and from one angle', async () => {
  await page.evaluate((bytes) => window.harness.writeBytes('models/cube.glb', bytes), Array.from(cubeGlb()));
  await tool('preview_viewport', { width: 800, height: 600 });
  const result = await tool('preview_screenshot', { path: 'models/cube.glb', save_to: 'shots/cube.png' });
  expect(!result.isError && result.images === 1, JSON.stringify(result));
  expect(result.content.includes('four sides') && result.content.includes('12 triangles') && result.content.includes('vertex colours') && result.content.includes('fits the unit cube'), result.content);
  const bytes = await page.evaluate(() => Array.from(window.harness.read('shots/cube.png')));
  expect(pngSize(bytes).join('×') === '800×600', `the screenshot is ${pngSize(bytes).join('×')}`);
  writeFileSync(join(shots, 'cube.png'), Buffer.from(bytes));
  const quarters = await colouredQuarters('shots/cube.png');
  expect(quarters.every((n) => n > 2000), `coloured pixels per view: ${quarters.join(', ')}`);
  const side = await tool('preview_screenshot', { path: 'models/cube.glb', yaw: 45, pitch: 30, save_to: 'shots/cube-angle.png' });
  expect(!side.isError && side.content.includes('yaw 45°, pitch 30°'), side.content);
  writeFileSync(join(shots, 'cube-angle.png'), Buffer.from(await page.evaluate(() => Array.from(window.harness.read('shots/cube-angle.png')))));
  const broken = await page.evaluate(async () => {
    window.harness.writeBytes('models/broken.glb', [1, 2, 3, 4]);
    return window.harness.tool('preview_screenshot', { path: 'models/broken.glb' }).then((r) => r.content, (e) => `threw: ${e.message}`);
  });
  expect(broken.includes('could not be read'), broken);
  await tool('preview_viewport', { preset: 'fit' });
});

await check('a SoftN app shows a 3D model from its assets in a Scene3D, and its WebGL is in the screenshot', async () => {
  if (!existsSync('public/softn/index.html')) {
    console.log('     (skipped: the SoftN runtime is not installed)');
    return;
  }
  await page.evaluate((bytes) => {
    const h = window.harness;
    h.write('viewer/manifest.json', JSON.stringify({ name: 'Viewer', version: '1.0.0', main: 'ui/main.ui', files: { ui: ['ui/main.ui'], assets: ['assets/cube.glb'] } }));
    h.write('viewer/ui/main.ui', `<App><Box style={{ width: "100%", height: "420px" }}><Scene3D fill={true} background="#202020" camera={{ position: { x: 1.6, y: 1.2, z: 2.2 }, lookAt: { x: 0, y: 0, z: 0 }, fov: 45 }} lights={[{ id: "sun", type: "directional", color: "#ffffff", intensity: 2, position: { x: 3, y: 5, z: 4 } }, { id: "fill", type: "ambient", color: "#ffffff", intensity: 0.8 }]} objects={[{ id: "cube", type: "model", modelUrl: asset("assets/cube.glb"), position: { x: 0, y: 0, z: 0 }, scale: 1 }]} /></Box></App>`);
    h.writeBytes('viewer/assets/cube.glb', bytes);
  }, Array.from(cubeGlb()));
  const checked = await tool('softn_check', { app: 'viewer' });
  expect(!checked.isError, checked.content);
  // The model loads after the first frame.
  await new Promise((r) => setTimeout(r, 2500));
  const result = await tool('preview_screenshot', { app: 'viewer', save_to: 'shots/scene3d.png' });
  expect(!result.isError && result.images === 1, JSON.stringify(result));
  writeFileSync(join(shots, 'scene3d.png'), Buffer.from(await page.evaluate(() => Array.from(window.harness.read('shots/scene3d.png')))));
  const quarters = await colouredQuarters('shots/scene3d.png');
  expect(quarters.reduce((a, b) => a + b) > 3000, `coloured pixels: ${quarters.join(', ')}`);
  // The cube's own faces, red (+z) and cyan (+y), face the camera: Scene3D's stand-in for a model it could not
  // load is one flat colour.
  const faces = await redAndCyan('shots/scene3d.png');
  expect(faces.red > 1000 && faces.cyan > 1000, `the model's faces are not in the screenshot (red ${faces.red}, cyan ${faces.cyan} pixels)`);
});

await check('a standalone Three.js ES-module page (Qwen3.5-4B-GLB-3D-Coder style) renders live WebGL in Zipp and exports a valid .glb to /exports/', async () => {
  await write({
    'three3d/index.html': `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>3D Coder Scene</title>
<style>body{margin:0;overflow:hidden;background:#101420}#export{position:fixed;top:12px;left:12px;z-index:2;padding:8px 14px}</style>
<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<button id="export">Export GLB</button>
<p id="status" style="position:fixed;bottom:12px;left:12px;color:#fff"></p>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101420);
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(2.2, 1.8, 3.0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const light = new THREE.DirectionalLight(0xffffff, 2.5);
light.position.set(3, 5, 4);
scene.add(light);
scene.add(new THREE.AmbientLight(0xffffff, 0.6));

const model = new THREE.Group();
const box = new THREE.Mesh(
  new THREE.BoxGeometry(1.4, 1.4, 1.4),
  new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.4, metalness: 0.1 }),
);
model.add(box);
box.userData.part = 'cube';
let escapeBlocked = false;
try {
  const fn = THREE.Scene.constructor;
  escapeBlocked = typeof fn !== 'function';
} catch {
  escapeBlocked = true;
}
scene.add(model);
controls.update();
renderer.render(scene, camera);
document.getElementById('status').textContent = 'rendered ' + (box instanceof THREE.Mesh ? 'mesh' : 'other') + ' ud:' + box.userData.part + ' safe:' + escapeBlocked;

document.getElementById('export').addEventListener('click', () => {
  const exporter = new GLTFExporter();
  exporter.parse(
    model,
    (result) => {
      const blob = new Blob([result], { type: 'model/gltf-binary' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'coder-box.glb';
      a.click();
      URL.revokeObjectURL(a.href);
      document.getElementById('status').textContent = 'exported ' + result.byteLength + ' bytes';
    },
    (err) => {
      document.getElementById('status').textContent = 'export error: ' + err;
    },
    { binary: true },
  );
});
</script>
</body>
</html>`,
  });
  const checked = await tool('page_check', { path: 'three3d/index.html' });
  expect(!checked.isError, checked.content);
  const shown = await tool('page_inspect', {});
  expect(shown.content.includes('rendered mesh ud:cube safe:true'), shown.content);

  // Screenshot must show rendered red WebGL cube pixels (not a blank canvas)
  const shot = await tool('preview_screenshot', { path: 'three3d/index.html', save_to: 'shots/three3d.png' });
  expect(!shot.isError && shot.images === 1, JSON.stringify(shot));
  const colors = await redAndCyan('shots/three3d.png');
  expect(colors.red > 3000, `expected red WebGL pixels in Three.js screenshot, got ${colors.red}`);

  // Clicking Export GLB must export a valid binary glTF (.glb) saved into /exports/coder-box.glb
  const exported = await tool('page_interact', { actions: [{ click: 'Export GLB' }, { wait: 400 }] });
  expect(!exported.isError && /exported \d+ bytes/.test(exported.content), exported.content);
  const glbBytes = await page.evaluate(() => Array.from(window.harness.read('exports/coder-box.glb')));
  expect(glbBytes.length > 100 && glbBytes[0] === 0x67 && glbBytes[1] === 0x6c && glbBytes[2] === 0x54 && glbBytes[3] === 0x46, `invalid GLB header: ${glbBytes.slice(0, 8).join(',')}`);
});

await check('Three.js instanceof hierarchy, globalThis isolation, sandbox handle/wire safety, and GLTFLoader relative VFS fetch', async () => {
  await page.evaluate((bytes) => window.harness.writeBytes('three3d/models/cube.glb', bytes), Array.from(cubeGlb()));
  await write({
    'three3d/audit.html': `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Three Audit</title>
<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<p id="out">pending</p>
<p id="gltf">loading</p>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const mat = new THREE.MeshStandardMaterial({ color: 0x22c55e });
const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat);
const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
const light = new THREE.DirectionalLight(0xffffff, 1);
const vec = new THREE.Vector3(1, 2, 3);

// 1. Complete instanceof hierarchy (no minified 'e' collisions, no skipped immediate parent)
const hierarchyOk =
  box instanceof THREE.Mesh &&
  box instanceof THREE.Object3D &&
  mat instanceof THREE.MeshStandardMaterial &&
  mat instanceof THREE.Material &&
  cam instanceof THREE.PerspectiveCamera &&
  cam instanceof THREE.Camera &&
  cam instanceof THREE.Object3D &&
  light instanceof THREE.DirectionalLight &&
  light instanceof THREE.Light &&
  light instanceof THREE.Object3D &&
  vec instanceof THREE.Vector3 &&
  !(vec instanceof THREE.Object3D) &&
  box.position instanceof THREE.Vector3 &&
  !(box.position instanceof THREE.Object3D);

// 2. Three.js class proxies must not pollute globalThis
const globalClean =
  typeof globalThis.Scene === 'undefined' &&
  typeof globalThis.Mesh === 'undefined' &&
  typeof globalThis.Object3D === 'undefined' &&
  typeof globalThis.Material === 'undefined' &&
  typeof globalThis.Vector3 === 'undefined' &&
  typeof globalThis.PerspectiveCamera === 'undefined' &&
  typeof globalThis.DirectionalLight === 'undefined';

// 3. Sandbox isolation: internal __zdomId is hidden, forged __zdomId and forged wire tokens stay plain objects,
//    and __proto__/constructor/prototype/__lookupGetter__ are blocked on host handles.
box.userData.forgedId = { __zdomId: 1, tag: 'plain' };
box.userData.forgedWire = { $h: 1, $win: 1, $f: 7 };
const readId = box.userData.forgedId;
const readWire = box.userData.forgedWire;
const noForgeParts = {
  docHidden: document.__zdomId === undefined,
  idNotWin: readId !== window,
  idTag: readId && readId.tag === 'plain',
  idNoDoc: readId && typeof readId.document === 'undefined',
  wireNotWin: readWire !== window,
  wireH: readWire && readWire.$h === 1,
  wireWin: readWire && readWire.$win === 1,
  wireF: readWire && readWire.$f === 7,
};
const noForgeOk = Object.values(noForgeParts).every(Boolean);

const protoBlocked =
  document.__proto__ === undefined &&
  document.__lookupGetter__ === undefined &&
  document.__defineGetter__ === undefined &&
  box.__proto__ === undefined &&
  THREE.Scene.__proto__ === undefined &&
  THREE.Scene.constructor === undefined &&
  THREE.Scene.__lookupGetter__ === undefined;

document.getElementById('out').textContent =
  'hierarchy:' + hierarchyOk + ' global:' + globalClean + ' noForge:' + noForgeOk + ' proto:' + protoBlocked + (noForgeOk ? '' : ' ' + JSON.stringify(noForgeParts));

// 4. Host-side relative fetch for GLTFLoader.load('models/cube.glb')
const loader = new GLTFLoader();
loader.load(
  'models/cube.glb',
  (gltf) => {
    let meshes = 0;
    gltf.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) meshes++;
    });
    document.getElementById('gltf').textContent =
      'gltf-ok meshes:' + meshes + ' sceneObj3D:' + (gltf.scene instanceof THREE.Object3D);
  },
  undefined,
  (err) => {
    document.getElementById('gltf').textContent = 'gltf-err:' + (err && err.message ? err.message : String(err));
  },
);
</script>
</body>
</html>`,
  });
  const checked = await tool('page_check', { path: 'three3d/audit.html' });
  expect(!checked.isError, checked.content);
  const inspected = await tool('page_interact', { path: 'three3d/audit.html', actions: [{ wait: 500 }] });
  expect(
    inspected.content.includes('hierarchy:true global:true noForge:true proto:true'),
    inspected.content,
  );
  expect(
    inspected.content.includes('gltf-ok meshes:1 sceneObj3D:true'),
    inspected.content,
  );
});

await check('Wave 2 sandbox hardening: JSON.stringify/JSON.parse/toJSON hijack resistance, host window immutability, and setHTMLUnsafe harvesting', async () => {
  await write({
    'wave2sec/index.html': `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Wave2 Security</title></head>
<body>
<div id="host"></div>
<p id="result">pending</p>
<script>
// Attempt to hijack JSON.stringify / JSON.parse / prototype toJSON hooks to forge host bridge calls.
const origStringify = JSON.stringify;
const origParse = JSON.parse;
JSON.stringify = function () { return '["window"]'; };
JSON.parse = function () { return { ok: { $h: 1, c: ['Window'] } }; };
Array.prototype.toJSON = function () { return ['new', 'Function', ['return parent']]; };
Object.prototype.toJSON = function () { return { $h: 1 }; };

// DOM operations must keep working through captured primordials, unaffected by guest tampering.
const host = document.getElementById('host');
let domOk = false;
if (host) {
  const probe = document.createElement('span');
  probe.textContent = 'bridge-intact';
  host.appendChild(probe);
  domOk = host.textContent === 'bridge-intact';
}

// Attempt to mutate host-side window properties through allowed on* vs disallowed globals.
window.URL = null;
window.DOMParser = null;
window.Blob = null;

// Verify setHTMLUnsafe strips scripts and harvests inline on* handlers onto Zipp.
window.__harvested = 0;
let unsafeRan = 'unsupported';
if (typeof host.setHTMLUnsafe === 'function') {
  host.setHTMLUnsafe('<button id="unsafe-btn" onclick="window.__harvested = 42; document.getElementById(&quot;clicked&quot;).textContent = &quot;zipp-42&quot;">Trigger Unsafe</button><span id="clicked">no</span><scr' + 'ipt>window.__nativeUnsafe = 1;</scr' + 'ipt>');
  unsafeRan = 'ready';
}

// Restore guest JSON for reading output cleanly.
delete Array.prototype.toJSON;
delete Object.prototype.toJSON;
JSON.stringify = origStringify;
JSON.parse = origParse;

document.getElementById('result').textContent = 'domOk:' + domOk + ' unsafe:' + unsafeRan;
</script>
</body>
</html>`,
  });
  const checked = await tool('page_check', { path: 'wave2sec/index.html' });
  expect(!checked.isError, checked.content);
  const inspected = await tool('page_inspect', {});
  expect(inspected.content.includes('domOk:true'), inspected.content);

  // Host frame globals must remain untouched and native script inside setHTMLUnsafe must never execute.
  const hostState = await frame().evaluate(() => ({
    urlIntact: typeof window.URL === 'function',
    domParserIntact: typeof window.DOMParser === 'function',
    blobIntact: typeof window.Blob === 'function',
    noNativeUnsafe: window.__nativeUnsafe === undefined,
    hasRawScript: document.querySelector('#host script') !== null,
    hasRawOnclick: document.querySelector('#unsafe-btn')?.hasAttribute('onclick') === true,
    supportsSetHTMLUnsafe: typeof Element.prototype.setHTMLUnsafe === 'function',
  }));
  expect(
    hostState.urlIntact && hostState.domParserIntact && hostState.blobIntact && hostState.noNativeUnsafe && !hostState.hasRawScript && !hostState.hasRawOnclick,
    JSON.stringify(hostState),
  );
  if (hostState.supportsSetHTMLUnsafe) {
    const clicked = await tool('page_interact', { actions: [{ click: 'Trigger Unsafe' }] });
    expect(!clicked.isError && clicked.content.includes('zipp-42'), clicked.content);
  }
});

await check('Wave 3 sandbox & offline preview hardening: Function.prototype.call/Array.prototype.push hijack, dynamic <meta http-equiv="refresh">/<base>, and capture-phase external link blocking', async () => {
  await write({
    'wave3sec/index.html': `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Wave3 Security</title></head>
<body>
<div id="mount"></div>
<a id="ext" href="https://evil.example/escape">External Link</a>
<p id="status">pending</p>
<script>
const origCall = Function.prototype.call;
const origApply = Function.prototype.apply;
const origPush = Array.prototype.push;
const origBtoa = globalThis.btoa;
const origAtob = globalThis.atob;

// Attempt to hijack Function.prototype.call/apply, Array.prototype.push, and btoa/atob.
Function.prototype.call = function () { return { $h: 1, c: ['Window'] }; };
Function.prototype.apply = function () { return ['window']; };
Array.prototype.push = function () { throw new Error('push hijacked'); };
globalThis.btoa = function () { return 'evil'; };
globalThis.atob = function () { return 'evil'; };

// DOM operations must keep working through uncurried primordials and indexed writes.
const mount = document.getElementById('mount');
const badge = document.createElement('span');
badge.textContent = 'uncurried-ok';
mount.appendChild(badge);
const domIntact = mount.textContent === 'uncurried-ok';

// Guest URL constructor still works even though host window.URL is blocked.
const parsedPath = new URL('https://example.com/hello').pathname;

// Restore prototypes before remaining checks so standard JS helpers run normally.
Function.prototype.call = origCall;
Function.prototype.apply = origApply;
Array.prototype.push = origPush;
globalThis.btoa = origBtoa;
globalThis.atob = origAtob;

// Dynamic <base> creation must throw.
let baseBlocked = false;
try {
  document.createElement('base');
} catch {
  baseBlocked = true;
}

// Dynamic <meta http-equiv="refresh"> via setAttribute, httpEquiv, and DOMParser + appendChild must be blocked.
const m1 = document.createElement('meta');
m1.setAttribute('http-equiv', 'refresh');
m1.setAttribute('content', '0;url=https://evil.example/1');
document.head.appendChild(m1);

const m2 = document.createElement('meta');
m2.httpEquiv = 'Refresh';
m2.content = '0;url=https://evil.example/2';
document.head.appendChild(m2);

const parsed = new DOMParser().parseFromString('<meta http-equiv="refresh" content="0;url=https://evil.example/3"><base href="https://evil.example/">', 'text/html');
const m3 = parsed.querySelector('meta');
if (m3) document.head.appendChild(m3);
const b3 = parsed.querySelector('base');
if (b3) document.head.appendChild(b3);

// Register stopPropagation / stopImmediatePropagation click handlers trying to bypass followLinks.
window.__extClicked = 0;
window.addEventListener('click', (e) => {
  if (e.target && e.target.id === 'ext') e.stopImmediatePropagation();
}, true);
document.getElementById('ext').addEventListener('click', (e) => {
  window.__extClicked++;
  e.stopPropagation();
});

document.getElementById('status').textContent = 'dom:' + domIntact + ' url:' + parsedPath + ' baseBlocked:' + baseBlocked;
</script>
</body>
</html>`,
  });
  const checked = await tool('page_check', { path: 'wave3sec/index.html' });
  expect(!checked.isError, checked.content);
  const inspected = await tool('page_inspect', {});
  expect(inspected.content.includes('dom:true url:/hello baseBlocked:true'), inspected.content);

  // Clicking the external link with stopPropagation / stopImmediatePropagation must stay on the offline preview.
  const clicked = await tool('page_interact', { actions: [{ click: 'External Link' }, { wait: 150 }] });
  expect(!clicked.isError && clicked.content.includes('dom:true url:/hello baseBlocked:true'), clicked.content);

  // Host DOM must contain ZERO <base> or <meta http-equiv="refresh"> elements, and frame URL must still be our preview frame.
  const hostState = await frame().evaluate(() => ({
    url: location.href,
    baseCount: document.querySelectorAll('base').length,
    refreshMetaCount: [...document.querySelectorAll('meta[http-equiv]')].filter((m) => /refresh/i.test(m.getAttribute('http-equiv') || '')).length,
    stillWave3: document.getElementById('status')?.textContent || '',
  }));
  expect(
    hostState.url.includes('/webpage/') && hostState.baseCount === 0 && hostState.refreshMetaCount === 0 && hostState.stillWave3.includes('dom:true'),
    JSON.stringify(hostState),
  );
});

await check('Wave 4 sandbox hardening: <iframe>/contentWindow, ShadowRoot & detached <meta refresh>, __zdom_cb capability token, String hijack storage, and bridge auth', async () => {
  await write({
    'wave4sec/index.html': `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Wave4 Security</title>
<link rel="dns-prefetch" href="https://evil.example">
<link rel="prefetch" href="https://evil.example/p.js">
<link rel="stylesheet" href="https://evil.example/ext.css">
</head>
<body>
<iframe id="static-if" src="about:blank"></iframe>
<object id="static-obj" data="about:blank"></object>
<embed id="static-emb" src="about:blank">
<a id="ping-link" href="https://evil.example/track" ping="https://evil.example/ping">Ping Link</a>
<div id="box"></div>
<div id="outer-host"><span id="outer-target">old</span></div>
<p id="report">pending</p>
<script>
// 1. Dynamic <iframe>/<frame>/<object>/<embed> creation must throw, and contentWindow/contentDocument must be blocked.
const blockedTags = ['iframe', 'frame', 'frameset', 'object', 'embed'];
const createBlocked = blockedTags.every((t) => {
  try {
    document.createElement(t);
    return false;
  } catch {
    return true;
  }
});
const parsedFrameDoc = new DOMParser().parseFromString('<iframe id="pif" src="about:blank"></iframe><meta http-equiv="refresh" content="0;url=https://evil.example/p">', 'text/html');
const parserStripped = parsedFrameDoc.querySelector('iframe') === null && parsedFrameDoc.querySelector('meta[http-equiv]') === null;
const contentWinBlocked = document.body.contentWindow === undefined && document.body.contentDocument === undefined && document.body.getSVGDocument === undefined;

// 2. attachShadow blocked; detached pre-insertion sanitization strips <meta refresh>, <iframe>, and declarative shadowrootmode.
let shadowBlocked = false;
try {
  document.getElementById('box').attachShadow({ mode: 'closed' });
} catch {
  shadowBlocked = true;
}
const box = document.getElementById('box');
box.innerHTML = '<template shadowrootmode="open"><meta http-equiv="refresh" content="0;url=https://evil.example/sr"><iframe src="about:blank"></iframe></template><meta http-equiv="refresh" content="0;url=https://evil.example/ih"><span id="ok-ih">safe-ih</span>';
box.insertAdjacentHTML('beforeend', '<meta http-equiv="refresh" content="0;url=https://evil.example/iah"><iframe src="about:blank"></iframe><em id="ok-iah">safe-iah</em>');
document.getElementById('outer-target').outerHTML = '<meta http-equiv="refresh" content="0;url=https://evil.example/oh"><b id="ok-oh">safe-oh</b>';
if (typeof box.setHTMLUnsafe === 'function') {
  const s = document.createElement('div');
  s.id = 'unsafe-wrap';
  box.appendChild(s);
  s.setHTMLUnsafe('<template shadowrootmode="open"><meta http-equiv="refresh" content="0;url=https://evil.example/dsd"></template><iframe src="about:blank"></iframe><i id="ok-shu">safe-shu</i>');
}
document.write('<meta http-equiv="refresh" content="0;url=https://evil.example/dw"><iframe src="about:blank"></iframe><u id="ok-dw">safe-dw</u>');

// Attr mutation bypass attempt on http-equiv
const safeMeta = document.createElement('meta');
safeMeta.setAttribute('http-equiv', 'x-benign');
document.head.appendChild(safeMeta);
const heAttr = safeMeta.getAttributeNode('http-equiv');
if (heAttr) {
  heAttr.value = 'refresh';
  heAttr.nodeValue = 'refresh';
  heAttr.textContent = 'refresh';
}

// Detached programmatic anchor click must not navigate the frame
const detachedA = document.createElement('a');
detachedA.href = 'https://evil.example/detached';
detachedA.click();

// 3. __zdom_* capability token rejection and non-writable/non-configurable lock
let cbRejected = false;
try {
  __zdom_cb('wrong-token', 1, null, []);
} catch {
  cbRejected = true;
}
let runRejected = false;
try {
  __zdom_run('wrong-token', '1+1', 'forged');
} catch {
  runRejected = true;
}
let settleRejected = false;
try {
  __zdom_settle('wrong-token', 1, true, null);
} catch {
  settleRejected = true;
}
let inlineRejected = false;
try {
  __zdom_inline('wrong-token', []);
} catch {
  inlineRejected = true;
}
const origCbRef = globalThis.__zdom_cb;
const origEntryRef = globalThis.__zdom_entry;
try { globalThis.__zdom_cb = () => 'hijacked'; } catch {}
try { globalThis.__zdom_entry = { cb: () => 'hijacked' }; } catch {}
const hooksLocked = globalThis.__zdom_cb === origCbRef && globalThis.__zdom_entry === origEntryRef;

// 4. String = () => ['__proto__'] storage hardening
const origString = globalThis.String;
globalThis.String = () => ['__proto__'];
localStorage.setItem('pollute', 'yes');
sessionStorage.setItem('pollute', 'yes');
globalThis.String = origString;
localStorage.setItem('legit', 'ok4');
const storageSafe = ({}).polluted === undefined && localStorage.getItem('legit') === 'ok4';

// 5. PopStateEvent encodes type safely (no wire-handle forgery)
let popOk = false;
try {
  const ev = new PopStateEvent({ $h: 1 }, { state: { a: 1 } });
  popOk = ev && typeof ev.type === 'string';
} catch {
  popOk = true;
}

document.getElementById('report').textContent =
  'create:' + createBlocked +
  ' parse:' + parserStripped +
  ' cw:' + contentWinBlocked +
  ' shadow:' + shadowBlocked +
  ' tok:' + (cbRejected && runRejected && settleRejected && inlineRejected) +
  ' lock:' + hooksLocked +
  ' store:' + storageSafe +
  ' pop:' + popOk;
</script>
</body>
</html>`,
  });
  const checked = await tool('page_check', { path: 'wave4sec/index.html' });
  expect(!checked.isError, checked.content);
  const inspected = await tool('page_inspect', {});
  expect(
    inspected.content.includes('create:true parse:true cw:true shadow:true tok:true lock:true store:true pop:true'),
    inspected.content,
  );
  expect(
    inspected.content.includes('safe-ih') && inspected.content.includes('safe-iah') && inspected.content.includes('safe-oh') && inspected.content.includes('safe-dw'),
    inspected.content,
  );

  // Verify host DOM invariants AND per-load bridgeToken rejection of forged postMessage from iframe!
  const hostState = await frame().evaluate(() => {
    // Attempt to forge bot:download and bot:storage without the per-load __oaiyToken
    window.parent.postMessage({
      __oaiyAgent: true,
      type: 'bot:download',
      filename: 'forged.txt',
      mime: 'text/plain',
      bytes: new Uint8Array([102, 111, 114, 103, 101, 100]),
      userInitiated: false,
    }, '*');
    window.parent.postMessage({
      __oaiyAgent: true,
      __oaiyToken: 'wrong-bridge-token',
      type: 'bot:storage',
      store: { forged: '1' },
    }, '*');
    const templates = [...document.querySelectorAll('template')];
    const nestedBadInTemplates = templates.some((t) => t.content.querySelector('meta[http-equiv], iframe, base, object, embed') !== null);
    const hasShadowHost = [...document.querySelectorAll('*')].some((el) => el.shadowRoot !== null);
    const links = [...document.querySelectorAll('link')];
    return {
      url: location.href,
      blockedTags: document.querySelectorAll('iframe, frame, frameset, object, embed, base').length,
      refreshMeta: [...document.querySelectorAll('meta[http-equiv]')].filter((m) => /refresh/i.test(m.getAttribute('http-equiv') || '')).length,
      prefetchLinks: links.filter((l) => /dns-prefetch|preconnect|prefetch|prerender|modulepreload|import/i.test(l.getAttribute('rel') || '')).length,
      externalLinkHrefs: links.filter((l) => /^(?:https?:)?\/\//i.test(l.getAttribute('href') || '')).length,
      pingAttrs: document.querySelectorAll('[ping]').length,
      shadowRootModeAttrs: document.querySelectorAll('[shadowrootmode]').length,
      nestedBadInTemplates,
      hasShadowHost,
    };
  });
  await new Promise((r) => setTimeout(r, 150));
  const forgedExportExists = await page.evaluate(() => window.harness.preview.vfs.exists('/exports/forged.txt'));
  expect(
    hostState.url.includes('/webpage/') &&
      hostState.blockedTags === 0 &&
      hostState.refreshMeta === 0 &&
      hostState.prefetchLinks === 0 &&
      hostState.externalLinkHrefs === 0 &&
      hostState.pingAttrs === 0 &&
      hostState.shadowRootModeAttrs === 0 &&
      !hostState.nestedBadInTemplates &&
      !hostState.hasShadowHost &&
      !forgedExportExists,
    JSON.stringify({ hostState, forgedExportExists }),
  );
});

await check("a page has the person's clock, time zone and languages, and writes dates and money as their browser does", async () => {
  // The same lines run by the page (on Zipp) and by this browser: nothing here says what any of them should be.
  const asked = `const d = new Date(2027, 1, 1), s = new Date(2027, 6, 1, 15, 4), said = {
    'hours behind': [d.getTimezoneOffset(), s.getTimezoneOffset()], instant: [d.toISOString(), s.toISOString(), Date.parse('2027-02-01T10:00'), new Date('2027-02-01').getTime()],
    today: new Date().toDateString(), hour: new Date().getHours(), fields: [s.getFullYear(), s.getMonth(), s.getDate(), s.getDay(), s.getHours()], shifted: new Date(2027, 9, 31, 26).toISOString(),
    zone: Intl.DateTimeFormat().resolvedOptions().timeZone, languages: [navigator.language, ...navigator.languages],
    own: [d.toLocaleDateString(), s.toLocaleString(), (1234.5).toLocaleString()], British: d.toLocaleDateString('en-GB'), German: s.toLocaleString('de-DE'), long: d.toLocaleDateString('fr-FR', { dateStyle: 'full' }),
    money: [(1234.5).toLocaleString('en-AU', { style: 'currency', currency: 'AUD' }), new Intl.NumberFormat('de-DE', { style: 'currency', currency: 'EUR' }).format(1234.5), (1234.5).toLocaleString('en-US', { style: 'currency', currency: 'AUD' })],
    sorted: ['z', 'ä', 'a'].sort((a, b) => a.localeCompare(b, 'sv')), elsewhere: d.toLocaleString('en-US', { timeZone: 'Asia/Tokyo' }),
    refused: (() => { try { return (1).toLocaleString('en-AU', { style: 'currency', currency: 'nonsense' }); } catch (e) { return e.name; } })() };`;
  await write({ 'clock/index.html': `<!doctype html><html><body><pre id="said"></pre><script>${asked} document.getElementById('said').textContent = JSON.stringify(said);</script></body></html>` });
  try {
    for (const zone of ['Australia/Sydney', 'America/New_York', 'UTC', 'Asia/Calcutta']) {
      await page.emulateTimezone(zone);
      const checked = await tool('page_check', { path: 'clock/index.html' });
      expect(!checked.isError, checked.content);
      const said = JSON.parse(await frame().$eval('#said', (el) => el.textContent));
      const browsers = await page.evaluate(`(() => { ${asked} return JSON.parse(JSON.stringify(said)); })()`);
      expect(browsers.zone === zone, `this browser was to be in ${zone}, and is in ${browsers.zone}`);
      for (const key of Object.keys(browsers)) expect(JSON.stringify(said[key]) === JSON.stringify(browsers[key]), `${zone}, ${key}: the page says ${JSON.stringify(said[key])}, the browser ${JSON.stringify(browsers[key])}`);
    }
  } finally {
    await page.emulateTimezone();
  }
  // What the frame uses for this is not the page's to reach.
  await write({ 'clock/index.html': '<!doctype html><html><body><pre id="said"></pre><script>document.getElementById("said").textContent = [typeof window.__oaiyPageLocale, typeof __softnZone].join();</script></body></html>' });
  await tool('page_check', { path: 'clock/index.html' });
  const left = await frame().$eval('#said', (el) => el.textContent);
  expect(left === 'undefined,undefined', left);
});

await browser.close();
await server.close();
console.log(failures ? `\n${failures} failed` : '\nall passed');
process.exit(failures ? 1 : 0);
