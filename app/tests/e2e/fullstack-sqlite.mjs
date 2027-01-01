// Full-stack SoftN Container v2 + XDB SQLite + Agent Harness E2E verification.
// Proves inside real Chromium + opaque-origin sandboxed iframe:
//   1. Creating a full-stack Container v2 app (JS backend + XDB SQLite) via OAIY harness tools
//   2. Direct XDB SQLite WASM tools (sqlite_list_databases, sqlite_schema, sqlite_query, sqlite_execute)
//   3. softn_check, softn_inspect, softn_interact CRUD over /api/* -> backend-worker.js -> xdb-wasm.wasm
//   4. XDB SQLite persistence across full preview frame reload inside opaque-origin sandbox
//   5. preview_screenshot rendering a real non-blank PNG from Container v2 closed ShadowRoot
//   6. Full-stack Python backend + XDB SQLite inside Container v2
//   7. Zero-config frontend softn:sqlite lazy XDB SQLite boot
//   8. fullstack-sqlite starter installation + .softn archive export integrity
//   9. The React (TSX) + PHP starter: its screens, its API, what it refuses, and its database over a reload
//  10. Each backend as src/softn/web-starters.md shows it: PHP, JavaScript, TypeScript, Python and Rust
//  11. The limits the guide names of each backend are there, and the check says them first
//  12. What a PHP backend could not do is in softn_check, with its line
//
// Run: node tests/e2e/fullstack-sqlite.mjs
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { unzipSync } from 'fflate';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

if (!existsSync('public/softn/index.html')) {
  console.log('skipped: the SoftN runtime is not installed (npm run fetch:softn)');
  process.exit(0);
}
const executablePath = [
  process.env.CHROME,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
]
  .filter(Boolean)
  .find((p) => existsSync(p));

const server = await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
const browser = await puppeteer.launch({ executablePath, headless: true });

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

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 820 });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  await page.goto(`${base}/tests/e2e/preview-harness.html`);
  await page.waitForFunction(() => document.title === 'ready', { timeout: 30_000 });

  const tool = (name, input = {}) => page.evaluate((n, i) => window.harness.tool(n, i), name, input);

  // 1. Install fullstack-sqlite starter via softn_examples & verify XDB SQLite tools in browser
  await check('fullstack-sqlite starter installs via softn_examples and passes XDB SQLite inspection in browser', async () => {
    const inst = await tool('softn_examples', { name: 'fullstack-sqlite', install_to: 'apps' });
    expect(!inst.isError, inst.content);

    const listed = await tool('sqlite_list_databases', { app: 'apps/SQLite-Tracker' });
    expect(!listed.isError, listed.content);
    const listData = JSON.parse(listed.content);
    expect(listData.databases.some((d) => d.name === 'app'), listed.content);

    const schema = await tool('sqlite_schema', { app: 'apps/SQLite-Tracker' });
    expect(!schema.isError, schema.content);
    const schemaData = JSON.parse(schema.content);
    expect(schemaData.tables.some((t) => t.name === 'items' && t.rowCount === 2), schema.content);

    const queried = await tool('sqlite_query', {
      app: 'apps/SQLite-Tracker',
      sql: 'SELECT id, title, done FROM items ORDER BY id',
    });
    expect(!queried.isError, queried.content);
    expect(JSON.parse(queried.content).rows.length === 2, queried.content);
  });

  // 2. Boot fullstack-sqlite in Container v2 sandboxed iframe & inspect live UI
  await check('softn_check boots Container v2 + JS backend + XDB SQLite cleanly and softn_inspect reads live shadow DOM', async () => {
    const checked = await tool('softn_check', { app: 'apps/SQLite-Tracker' });
    expect(!checked.isError, checked.content);
    expect(checked.content.includes('rendered without reported errors'), checked.content);

    // Verify sandbox iframe is opaque-origin AND uses format=web (Container v2)
    const frameInfo = await page.evaluate(() => {
      const f = window.harness.frame();
      return { src: f?.getAttribute('src') ?? '', sandbox: f?.getAttribute('sandbox') ?? '' };
    });
    expect(frameInfo.src.includes('format=web'), `expected format=web: ${frameInfo.src}`);
    expect(!frameInfo.sandbox.includes('allow-same-origin'), `sandbox must be opaque: ${frameInfo.sandbox}`);

    // Wait briefly for initial async /api/items fetch from backend worker
    await new Promise((r) => setTimeout(r, 400));
    const inspected = await tool('softn_inspect', { app: 'apps/SQLite-Tracker' });
    expect(!inspected.isError, inspected.content);
    expect(inspected.content.includes('# SQLite Tracker'), inspected.content);
    expect(inspected.content.includes('Explore embedded XDB SQLite backend'), inspected.content);
    expect(inspected.content.includes('2 open of 2 in SQLite'), inspected.content);
  });

  // 3. Exercise CRUD via softn_interact -> Backend Worker -> XDB SQLite + persist across reload!
  await check('softn_interact executes full-stack /api/items CRUD and persists XDB SQLite state across preview reload', async () => {
    const added = await tool('softn_interact', {
      app: 'apps/SQLite-Tracker',
      actions: [
        { fill: 'New item', value: 'Persisted in XDB SQLite' },
        { click: 'Add' },
        { wait: 350 },
      ],
    });
    expect(!added.isError, added.content);
    expect(added.content.includes('Persisted in XDB SQLite'), added.content);
    expect(added.content.includes('3 open of 3 in SQLite'), added.content);

    // Toggle the newly added item via PATCH /api/items/:id
    const toggled = await tool('softn_interact', {
      app: 'apps/SQLite-Tracker',
      actions: [
        { click: 'Persisted in XDB SQLite' },
        { wait: 350 },
      ],
    });
    expect(!toggled.isError, toggled.content);
    expect(toggled.content.includes('2 open of 3 in SQLite'), toggled.content);
    expect(toggled.content.includes('[x] checkbox "Persisted in XDB SQLite"'), toggled.content);

    // Force a full fresh iframe reload of the Container v2 app and verify XDB SQLite state survived!
    const reloaded = await page.evaluate(async () => {
      window.harness.preview.render();
      return window.harness.preview.check({ kind: 'app', root: 'apps/SQLite-Tracker' });
    });
    expect(reloaded.ok, `reload failed: ${reloaded.errors.join('; ')}`);
    await new Promise((r) => setTimeout(r, 450));

    const afterReload = await tool('softn_inspect', { app: 'apps/SQLite-Tracker' });
    expect(!afterReload.isError, afterReload.content);
    expect(afterReload.content.includes('Persisted in XDB SQLite'), `lost row across reload:\n${afterReload.content}`);
    expect(afterReload.content.includes('2 open of 3 in SQLite'), `lost toggle state across reload:\n${afterReload.content}`);
    expect(afterReload.content.includes('[x] checkbox "Persisted in XDB SQLite"'), afterReload.content);
  });

  // 4. preview_screenshot captures non-blank PNG of Container v2 closed ShadowRoot!
  await check('preview_screenshot captures a crisp non-blank PNG from Container v2 closed ShadowRoot', async () => {
    const shot = await tool('preview_screenshot', {
      app: 'apps/SQLite-Tracker',
      save_to: 'shots/fullstack-v2.png',
    });
    expect(!shot.isError, shot.content);
    expect(shot.images === 1, `expected 1 image, got ${shot.images}`);

    // Decode saved PNG on a canvas inside Chromium and verify pixels are NOT a single uniform blank color!
    const pixelStats = await page.evaluate(async () => {
      const bytes = window.harness.read('shots/fullstack-v2.png');
      const blob = new Blob([bytes], { type: 'image/png' });
      const bmp = await createImageBitmap(blob);
      const canvas = document.createElement('canvas');
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(bmp, 0, 0);
      const data = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
      const bg = `${data[0]},${data[1]},${data[2]}`;
      let nonBg = 0;
      for (let i = 0; i < data.length; i += 16) {
        if (`${data[i]},${data[i + 1]},${data[i + 2]}` !== bg) nonBg++;
      }
      return { width: bmp.width, height: bmp.height, byteLength: bytes.byteLength, nonBg, raw: Array.from(bytes) };
    });
    if (process.env.SHOT) writeFileSync(process.env.SHOT, new Uint8Array(pixelStats.raw));
    expect(pixelStats.width > 100 && pixelStats.height > 100, JSON.stringify({ ...pixelStats, raw: undefined }));
    expect(pixelStats.nonBg > 200, `screenshot appears blank: ${JSON.stringify({ ...pixelStats, raw: undefined })}`);
  });

  // 5. Build a custom Full-Stack Python + XDB SQLite Container v2 app from scratch using harness write_file + sqlite_execute!
  await check('full-stack Python backend + XDB SQLite Container v2 app created via harness runs end-to-end', async () => {
    const files = {
      'apps/py-ledger/manifest.json': JSON.stringify({
        name: 'Python SQLite Ledger',
        version: '1.0.0',
        engine: 2,
        main: 'index.html',
        backend: { runtime: 'python', entry: 'backend/server.py', routes: ['/api/'] },
        databases: [{ name: 'ledger', engine: 'sqlite', file: 'db/ledger.db', persist: true }],
      }, null, 2),
      'apps/py-ledger/backend/server.py': `
import json

def handle_request(req):
    db = sqlite.open("db/ledger.db")
    method = req.get("method", "GET").upper()
    path = req.get("path", "/")
    if method == "GET" and path == "/api/entries":
        rows = db.all("SELECT id, label, amount FROM entries ORDER BY id")
        total = db.first("SELECT COALESCE(SUM(amount), 0) AS total FROM entries")["total"]
        return {"status": 200, "json": {"entries": rows, "total": total}}
    if method == "POST" and path == "/api/entries":
        body = json.loads(req.get("body") or "{}")
        db.run("INSERT INTO entries (label, amount) VALUES (?, ?)", [body["label"], int(body["amount"])])
        return {"status": 201, "json": {"ok": True}}
    return {"status": 404, "json": {"error": "not found"}}
`,
      'apps/py-ledger/index.html': `<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Python Ledger</title></head>
<body>
  <h1>Python SQLite Ledger</h1>
  <p id="total">Loading…</p>
  <button id="add-btn" type="button">Add Bonus</button>
  <ul id="entries"></ul>
  <script type="module" src="./app.js"></script>
</body>
</html>`,
      'apps/py-ledger/app.js': `
async function refresh() {
  const res = await fetch('/api/entries');
  const data = await res.json();
  document.getElementById('total').textContent = 'Total: $' + data.total;
  const ul = document.getElementById('entries');
  ul.innerHTML = '';
  for (const e of data.entries) {
    const li = document.createElement('li');
    li.textContent = e.label + ': $' + e.amount;
    ul.appendChild(li);
  }
}
document.getElementById('add-btn').addEventListener('click', async () => {
  await fetch('/api/entries', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ label: 'Bonus', amount: 25 }),
  });
  await refresh();
});
void refresh();
`,
    };
    for (const [p, content] of Object.entries(files)) {
      const w = await tool('write_file', { path: p, content });
      expect(!w.isError, `${p}: ${w.content}`);
    }

    // Seed the binary SQLite .db file directly with OAIY's sqlite_execute tool!
    const ddl = await tool('sqlite_execute', {
      app: 'apps/py-ledger',
      database: 'db/ledger.db',
      sql: 'CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, amount INTEGER NOT NULL)',
    });
    expect(!ddl.isError, ddl.content);
    const seed = await tool('sqlite_execute', {
      app: 'apps/py-ledger',
      database: 'db/ledger.db',
      sql: 'INSERT INTO entries (label, amount) VALUES (?, ?)',
      params: ['Opening Balance', 100],
    });
    expect(!seed.isError, seed.content);

    // Boot Python backend + binary db/ledger.db inside Container v2!
    const checked = await tool('softn_check', { app: 'apps/py-ledger' });
    expect(!checked.isError, checked.content);
    expect(checked.content.includes('rendered without reported errors'), checked.content);

    await new Promise((r) => setTimeout(r, 450));
    const before = await tool('softn_inspect', { app: 'apps/py-ledger' });
    expect(!before.isError, before.content);
    expect(before.content.includes('Total: $100'), before.content);
    expect(before.content.includes('Opening Balance: $100'), before.content);

    const after = await tool('softn_interact', {
      app: 'apps/py-ledger',
      actions: [{ click: 'Add Bonus' }, { wait: 400 }],
    });
    expect(!after.isError, after.content);
    expect(after.content.includes('Total: $125'), after.content);
    expect(after.content.includes('Bonus: $25'), after.content);

    // Verify .softn archive export preserves Python backend + binary XDB SQLite .db!
    const exportedBytes = await page.evaluate(async () => {
      const { buildSoftn } = await import('/src/softn/softn.ts');
      const vfs = window.harness.preview.vfs;
      return Array.from(buildSoftn(vfs, 'apps/py-ledger'));
    });
    const unzipped = unzipSync(new Uint8Array(exportedBytes));
    expect(Boolean(unzipped['manifest.json']), 'missing manifest.json');
    expect(Boolean(unzipped['backend/server.py']), 'missing backend/server.py');
    expect(Boolean(unzipped['db/ledger.db']) && unzipped['db/ledger.db'].byteLength >= 4096, 'missing binary db/ledger.db');
    expect(new TextDecoder().decode(unzipped['db/ledger.db'].slice(0, 15)) === 'SQLite format 3', 'corrupted SQLite header in .softn export');
  });

  // 6. Zero-config frontend softn:sqlite (lazy XDB SQLite boot without manifest.databases or backend)
  await check('zero-config frontend softn:sqlite works inside OAIY Container v2 sandbox', async () => {
    await tool('write_file', {
      path: 'apps/client-sql/manifest.json',
      content: JSON.stringify({ name: 'Client SQL', version: '1.0.0', engine: 2, main: 'index.html' }, null, 2),
    });
    await tool('write_file', {
      path: 'apps/client-sql/index.html',
      content: `<!DOCTYPE html><html><body>
        <h1>Client SQLite</h1>
        <p id="status">Booting…</p>
        <script type="module" src="./app.js"></script>
      </body></html>`,
    });
    await tool('write_file', {
      path: 'apps/client-sql/app.js',
      content: `
import sqlite from 'softn:sqlite';
const db = await sqlite.open('client.db');
await db.run('CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT)');
await db.run('INSERT INTO notes (body) VALUES (?)', ['Hello from browser softn:sqlite']);
const row = await db.first('SELECT body FROM notes ORDER BY id DESC LIMIT 1');
document.getElementById('status').textContent = row.body;
`,
    });

    const checked = await tool('softn_check', { app: 'apps/client-sql' });
    expect(!checked.isError, checked.content);
    await new Promise((r) => setTimeout(r, 500));
    const inspected = await tool('softn_inspect', { app: 'apps/client-sql' });
    expect(!inspected.isError, inspected.content);
    expect(inspected.content.includes('Hello from browser softn:sqlite'), inspected.content);
  });

  await check('the React + PHP starter shows, saves, refuses and finds jobs, and keeps them over a reload', async () => {
    const root = 'apps/Repair-Desk';
    const installed = await tool('softn_examples', { name: 'react-php', install_to: 'apps' });
    expect(!installed.isError && installed.content.includes(root), installed.content);
    // (the check waits for PHP to start and answer: what it says of the page needs no wait after it)
    const checked = await tool('softn_check', { app: root });
    expect(!checked.isError && checked.content.includes('no problems found in the files') && checked.content.includes('rendered without reported errors'), checked.content);
    const first = await tool('softn_inspect', { app: root });
    expect(first.content.includes('2 open, worth $65.50') && first.content.includes('Kettle: leaks at the base'), first.content);

    const refused = await tool('softn_interact', { app: root, actions: [{ click: 'Add job' }] });
    expect(refused.content.includes('Enter the customer and the item.'), refused.content);
    const added = await tool('softn_interact', { app: root, actions: [
      { fill: 'Customer', value: "Zoë O'Neil 🚲" }, { fill: 'Item', value: "Laptop'; DROP TABLE jobs" }, { fill: 'Price', value: '120.50' }, { key: 'Enter' },
      { click: 'Finish Road bike: new chain' },
    ] });
    expect(!added.isError && added.content.includes('2 open, worth $140.50') && added.content.includes("Laptop'; DROP TABLE jobs") && added.content.includes('named "Reopen Road bike: new chain"'), added.content);
    const today = new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    expect(added.content.includes(`Zoë O'Neil 🚲 · added ${today}`), `the job's date is not today's (${today}):\n${added.content}`);
    const none = await tool('softn_interact', { app: root, actions: [{ fill: 'Search jobs', value: '_' }] });
    expect(none.content.includes('No job matches.'), none.content);
    const found = await tool('softn_interact', { app: root, actions: [{ fill: 'Search jobs', value: "o'neil" }] });
    expect(found.content.includes('Laptop') && !found.content.includes('Kettle'), found.content);

    await page.evaluate(async (app) => { void window.harness.preview.render(true); await window.harness.preview.check({ kind: 'app', root: app }); }, root);
    const again = await tool('softn_inspect', { app: root });
    expect(again.content.includes('2 open, worth $140.50') && again.content.includes("Laptop'; DROP TABLE jobs"), again.content);
    const names = await page.evaluate(async (app) => { const { buildSoftn } = await import('/src/softn/softn.ts'); return Array.from(buildSoftn(window.harness.preview.vfs, app)); }, root).then((bytes) => Object.keys(unzipSync(new Uint8Array(bytes))));
    for (const name of ['manifest.json', 'index.html', 'src/App.tsx', 'backend/index.php', 'db/schema.sql']) expect(names.includes(name), `the export has no ${name}: ${names.join(', ')}`);
  });

  await check("an app opens with what the agent's SQL left, a new column in its schema is there, and other edits keep what was entered", async () => {
    const root = 'apps/Repair-Desk';
    const write = (path, from, to) => page.evaluate((p, a, b) => { const { vfs } = window.harness.preview; const text = vfs.readText(`/${p}`); if (!text.includes(a)) throw new Error(`${p} has no ${a}`); window.harness.write(p, text.replace(a, () => b)); window.harness.preview.changed(p); }, `${root}/${path}`, from, to);
    const opens = async () => { const { content } = await tool('softn_check', { app: root }); expect(content.includes('no problems found in the files') && content.includes('rendered without reported errors'), content); return (await tool('softn_inspect', { app: root })).content; };
    await write('src/App.tsx', '<h1>Repair Desk</h1>', '<h1>Repair Bench</h1>');
    const kept = await opens();
    expect(kept.includes('# Repair Bench') && kept.includes('2 open, worth $140.50'), kept);

    await write('db/schema.sql', '  item TEXT NOT NULL,', "  item TEXT NOT NULL,\n  note TEXT NOT NULL DEFAULT 'ring first',");
    await write('backend/index.php', 'item, price, status, created_at', "item || ' (' || note || ')' AS item, price, status, created_at");
    const column = await opens();
    expect(column.includes('Kettle: leaks at the base (ring first)'), column);

    const run = await tool('sqlite_execute', { app: root, sql: "UPDATE jobs SET note = 'no hurry' WHERE item LIKE 'Kettle%'" });
    expect(!run.isError && run.content.includes('manifest.json no longer runs db/schema.sql'), run.content);
    await page.evaluate((r) => { window.harness.preview.changed(`${r}/desk.db`); window.harness.preview.changed(`${r}/manifest.json`); }, root);
    const changed = await opens();
    expect(changed.includes('Kettle: leaks at the base (no hurry)') && changed.includes('2 open, worth $65.50'), changed);
  });

  const guide = readFileSync('src/softn/web-starters.md', 'utf8').replaceAll('\r\n', '\n');
  /** The guide's code of this language that has `words` in it. */
  const shown = (language, words) => [...guide.matchAll(new RegExp(`\`\`\`${language}\\n([\\s\\S]*?)\`\`\``, 'g'))].map((m) => m[1]).find((code) => code.includes(words)) ?? '';
  const js = shown('js', 'function handleRequest');
  const backends = [
    ['php', 'backend/index.php', shown('php', '<?php')],
    ['javascript', 'backend/server.js', js],
    ['typescript', 'backend/server.ts', js.replace('(req)', '(req: { method: string; path: string; body: string })')],
    ['python', 'backend/server.py', shown('python', 'def handle_request')],
    ['rust', 'backend/src/main.rs', shown('rust', 'Router::new()')],
  ];
  const notesApp = (root, runtime, entry, code) => page.evaluate((r, files) => { for (const [path, text] of files) window.harness.write(`${r}/${path}`, text); }, root, Object.entries({
    'manifest.json': JSON.stringify({ name: root, version: '1.0.0', engine: 2, main: 'index.html', backend: { runtime, entry, routes: ['/api/'] }, databases: [{ name: 'app', engine: 'sqlite', file: 'app.db', seedSql: 'db/schema.sql', persist: true }] }),
    'index.html': '<!DOCTYPE html><html><body><p>…</p><script type="module" src="./app.js"></script></body></html>',
    'app.js': `const say = [];
for (const [method, path, body] of [['POST', '/api/notes', { title: "Zoë's 🚲" }], ['GET', '/api/notes'], ['GET', '/api/none']]) {
  const response = await fetch(path, { method, headers: { 'Content-Type': 'application/json' }, body: body && JSON.stringify(body) });
  const text = await response.text();
  say.push(method + ' ' + response.status + ' ' + (/^[[{]/.test(text) ? JSON.stringify(JSON.parse(text)) : text));
}
document.querySelector('p').textContent = say.join(' | ');`,
    'db/schema.sql': "CREATE TABLE notes (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL);\nINSERT INTO notes (title) VALUES ('First');",
    [entry]: code,
  }));
  for (const [runtime, entry, code] of backends) {
    await check(`the guide's ${runtime} backend runs as it is written there`, async () => {
      expect(code.length > 100, 'the guide shows none');
      const root = `apps/notes-${runtime}`;
      await notesApp(root, runtime, entry, code);
      const checked = await tool('softn_check', { app: root });
      expect(!checked.isError && checked.content.includes('rendered without reported errors'), checked.content);
      const { content } = await tool('softn_inspect', { app: root });
      // (the guide's Python answers GET alone)
      if (runtime !== 'python') expect(/POST 201 .*Zoë's 🚲|POST 201 .*"id":2/.test(content) && content.includes("Zoë's 🚲"), content);
      expect(/GET 200 .*First/.test(content) && content.includes('GET 404'), content);
    });
  }

  await check("what the guide says of each backend's limits is so, and the check says it before the app runs", async () => {
    const says = async (runtime, entry, code, more = {}) => {
      const root = `apps/limits-${runtime}`;
      await notesApp(root, runtime, entry, code);
      await page.evaluate((r, files) => { for (const [path, text] of files) window.harness.write(`${r}/${path}`, text); }, root, Object.entries(more));
      const checked = (await tool('softn_check', { app: root })).content;
      // (what the runtime itself makes of it, as a person who opens the app sees it)
      await page.evaluate(async (app) => { void window.harness.preview.render(true); await window.harness.preview.check({ kind: 'app', root: app }); }, root).catch(() => {});
      return [checked, (await tool('softn_inspect', { app: root })).content];
    };
    const [imports, ran] = await says('javascript', 'backend/server.js', "import { a } from './a.js';\n" + js, { 'backend/a.js': 'export const a = 1;' });
    expect(imports.includes('ERROR backend/server.js: line 1: the backend is one script here, and cannot import'), imports);
    expect(ran.includes('Cannot use import statement'), `a JavaScript backend can import now: take it out of webHabits.ts and web-starters.md\n${ran}`);
    const [missing, python] = await says('python', 'backend/server.py', 'import sqlite3\n' + backends[3][2]);
    expect(missing.includes("line 1: the backend's Python has no sqlite3 module") && python.includes("No module named 'sqlite3'"), `${missing}\n${python}`);
    const [, php] = await says('php', 'backend/index.php', "<?php require __DIR__ . '/src/Say.php'; session_start(); header('Content-Type: application/json'); echo json_encode(['files' => count($_FILES), 'raw' => strlen(file_get_contents('php://input')), 'said' => App\\Say::it(), 'ok' => password_verify('a', password_hash('a', PASSWORD_DEFAULT))]);", {
      'backend/src/Say.php': "<?php namespace App; final class Say { public static function it(): string { return 'from another file'; } }",
      'app.js': "const f = new FormData(); f.append('file', new File(['hello'], 'a.txt')); const say = [];\nfor (const [path, init] of [['/api/up', { method: 'POST', body: f }], ['/api/up?name=a.txt', { method: 'POST', body: new File(['hello'], 'a.txt') }], ['/api/export.csv'], ['/api/export?format=csv']]) { const r = await fetch(path, init); say.push(r.status + ' ' + await r.text()); }\ndocument.querySelector('p').textContent = say.join(' | ');",
    });
    expect(php.includes('"files":0') && php.includes('404 Not Found: /api/export.csv'), `PHP takes uploads or file-like paths now: say so in web-starters.md\n${php}`);
    expect(php.includes('"files":0,"raw":5,"said":"from another file","ok":true') && !php.includes('404 Not Found: /api/export?'), php);
  });

  await check('what a PHP backend could not do is in softn_check with its line, and a page that asks without end is still checked', async () => {
    const root = 'apps/notes-php';
    const php = backends[0][2];
    const broken = async (code) => { await page.evaluate((path, text) => window.harness.write(path, text), `${root}/backend/index.php`, code); return (await tool('softn_check', { app: root })).content; };
    // (a page that reads every answer as JSON: its own error is there too, and does not hide the cause)
    await page.evaluate(() => window.harness.write('apps/notes-php/app.js', "const r = await fetch('/api/notes'); document.querySelector('p').textContent = (await r.json()).notes.length;"));
    const at = php.split('\n').findIndex((line) => line.startsWith('$path'));
    const fatal = await broken(php.replace('$path = ', 'frobnicate();\n$path = '));
    expect(fatal.includes('Unexpected token in JSON') && fatal.includes('undefined function frobnicate()') && fatal.includes(`line ${at + 1}`), fatal);
    const sql = await broken(php.replaceAll('FROM notes', 'FROM note'));
    expect(sql.includes('no such table: note'), sql);
    const said = await broken("<?php http_response_code(503); echo 'The shop is shut';");
    expect(said.includes("The app's backend answered 503 to GET /api/notes: The shop is shut"), said);
    // (the runtime reports a PHP fault itself: once is enough)
    expect(!sql.includes("The app's backend answered"), `the fault is said twice:\n${sql}`);
    expect((await broken(php)).includes('rendered without reported errors'), 'the mended app is not clean');

    await notesApp('apps/asks', 'php', 'backend/index.php', "<?php echo '1';");
    await page.evaluate(() => window.harness.write('apps/asks/app.js', "let n = 0; const ask = async () => { await (await fetch('/api/n')).text(); document.querySelector('p').textContent = 'asked ' + ++n; void ask(); }; for (let i = 0; i < 4; i++) ask();"));
    const from = Date.now();
    const checked = await tool('softn_check', { app: 'apps/asks' });
    expect(checked.content.includes('rendered without reported errors') && Date.now() - from < 6000, `${Date.now() - from} ms:\n${checked.content}`);
    // (one of its questions is always open: it was asked only just now, and is not one the backend leaves unanswered)
    expect(!checked.content.includes("The app's backend has not"), checked.content);
  });

  await check('a backend that never answers is in softn_check, and in what an action did', async () => {
    // (the runtime stops a backend that loops for ever, and says so: what stays silent is one that is slow, or lost. Here
    // the question is lost on its way to the backend's worker.)
    await page.evaluateOnNewDocument(() => {
      const post = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function (message, ...rest) {
        return message?.type === 'fetch' && message.path === '/api/slow' ? undefined : post.call(this, message, ...rest);
      };
    });
    await notesApp('apps/silent', 'php', 'backend/index.php', "<?php echo 'here';");
    const app = (first) => page.evaluate((path) => window.harness.write('apps/silent/app.js', `const ask = async (path) => { document.querySelector('p').textContent = await (await fetch(path)).text(); };\nconst b = document.createElement('button'); b.textContent = 'More'; b.onclick = () => ask('/api/slow'); document.body.append(b);\nask('${path}');`), first);
    await app('/api/slow');
    const silent = (await tool('softn_check', { app: 'apps/silent' })).content;
    expect(silent.includes("The app's backend has not answered GET /api/slow yet"), silent);
    await app('/api/quick');
    const quick = (await tool('softn_check', { app: 'apps/silent' })).content;
    expect(quick.includes('rendered without reported errors') && !quick.includes("The app's backend has not"), quick);
    const clicked = (await tool('softn_interact', { app: 'apps/silent', actions: [{ click: 'More' }] })).content;
    expect(clicked.includes("but the app's backend has not answered GET /api/slow yet"), clicked);
  });

  expect(pageErrors.length === 0, `unexpected host pageerrors: ${pageErrors.join('; ')}`);
} finally {
  await browser.close();
  await server.close();
}

console.log(failures ? `\n${failures} failed` : '\nall passed');
process.exit(failures ? 1 : 0);
