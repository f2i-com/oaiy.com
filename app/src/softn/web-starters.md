# Build a SoftN Container v2 app in OAIY

Choose the stack the user asks for. Vanilla JavaScript is the smallest starting point. React and Vue use the same HTML, CSS and JavaScript project layout. For apps that need a server API and relational database, use the **Full-Stack SQLite** starter (`fullstack-sqlite`), which runs an embedded backend and **XDB SQLite** completely offline inside the sandboxed Container v2 runtime.

## Start a project

Call `softn_examples` with `name` set to `vanilla-js`, `react`, `vue`, or `fullstack-sqlite` and `install_to` set to a project folder. The tool returns the new app's path. Read its `app.js`, `index.html`, `manifest.json` (and `backend/server.js` / `db/schema.sql` for full-stack apps) before editing. For example, to build a full-stack SQLite app or a React tracker in the workspace:

```json
{"name":"fullstack-sqlite","install_to":"apps"}
```

```json
{"name":"react","install_to":"apps"}
```

Each starter has `"engine": 2` and `"main": "index.html"` in its manifest. Keep these fields when changing the app's name or adding files. Load code with `<script type="module" src="./app.js"></script>` and place a `<div id="app"></div>` before it. Relative imports resolve to files inside the project.

## Vanilla JavaScript

Edit the DOM with browser APIs. For example, this entry creates a button and counts clicks:

```js
const button = document.createElement('button');
let count = 0;
button.textContent = 'Count 0';
button.addEventListener('click', () => {
  button.textContent = `Count ${++count}`;
});
document.getElementById('app').appendChild(button);
```

## React

The React starter includes React and its DOM renderer in `vendor/react.js`. Edit components and hooks directly in `app.js`. This form runs without a JSX transform:

```js
import { React, createRoot } from './vendor/react.js';

function Counter() {
  const [count, setCount] = React.useState(0);
  return React.createElement('button', {
    onClick: () => setCount(value => value + 1)
  }, `Count ${count}`);
}

createRoot(document.getElementById('app')).render(React.createElement(Counter));
```

## Vue

The Vue starter includes its runtime in `vendor/vue.js`. Edit its component or add more JavaScript modules using `ref` and `h`:

```js
import { createApp, h, ref } from './vendor/vue.js';

createApp({
  setup() {
    const count = ref(0);
    return () => h('button', {
      onClick: () => { count.value += 1; }
    }, `Count ${count.value}`);
  }
}).mount('#app');
```

## Full-Stack Backends & XDB SQLite

SoftN Container v2 supports embedded full-stack backends (`javascript`, `typescript`, `python`, `php`, `rust`) and pure-Rust **XDB SQLite** (`xdb-wasm.wasm`) right inside OAIY's sandboxed preview — no external server required!

Declare `backend` and `databases` in `manifest.json`:

```json
{
  "name": "My App",
  "version": "1.0.0",
  "engine": 2,
  "main": "index.html",
  "backend": {
    "runtime": "javascript",
    "entry": "backend/server.js",
    "routes": ["/api/"]
  },
  "databases": [
    {
      "name": "app",
      "engine": "sqlite",
      "file": "app.db",
      "seedSql": "db/schema.sql",
      "persist": true
    }
  ]
}
```

### Embedded JavaScript / TypeScript backend (`backend/server.js`)

Define a synchronous `handleRequest(req)` (where `req` has `method`, `path`, `query`, `headers`, `body`) and return `{ status, headers?, json? | body? }`. Use the built-in `sqlite.open('app.db')` handle (`query`, `execute`, `all`, `first`, `get`, `run`, `seedJson`, `close`):

```js
function handleRequest(req) {
  const db = sqlite.open('app.db');
  if (req.method === 'GET' && req.path === '/api/notes') {
    return { status: 200, json: { notes: db.all('SELECT id, title FROM notes ORDER BY id DESC') } };
  }
  if (req.method === 'POST' && req.path === '/api/notes') {
    const { title } = JSON.parse(req.body || '{}');
    const res = db.run('INSERT INTO notes (title) VALUES (?)', [title]);
    const note = db.first('SELECT id, title FROM notes WHERE id = ?', [res.last_insert_rowid]);
    return { status: 201, json: { note } };
  }
  return { status: 404, json: { error: 'Not found' } };
}
```

### Embedded Python backend (`backend/server.py`)

Set `"runtime": "python"` and `"entry": "backend/server.py"`, define `handle_request(req)`, and call `sqlite.open("app.db")` (`all`, `first`, `get`, `run`, `query`, `execute`, `seed_json`, `close`):

```python
def handle_request(req):
    db = sqlite.open("app.db")
    if req["method"] == "GET" and req["path"] == "/api/notes":
        return {"status": 200, "json": {"notes": db.all("SELECT id, title FROM notes ORDER BY id DESC")}}
    return {"status": 404, "json": {"error": "Not found"}}
```

### Frontend-only XDB SQLite (`softn:sqlite`)

Even without a backend, any Container v2 frontend module can import `softn:sqlite` directly:

```js
import sqlite from 'softn:sqlite';
const db = await sqlite.open('app.db');
await db.run('CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL)');
await db.run('INSERT INTO notes (title) VALUES (?)', ['Hello XDB SQLite']);
const rows = await db.all('SELECT id, title FROM notes ORDER BY id');
```

### SQLite Agent Tools

Use OAIY's direct XDB SQLite tools to inspect and manage app databases without guessing schemas:
- `sqlite_list_databases` — list `.db` files, `manifest.databases` entries, and `.sql` / `.json` seeds in an app
- `sqlite_schema` — inspect tables, columns, constraints, indexes, and row counts via XDB SQLite WASM
- `sqlite_query` — run read-only `SELECT` / `PRAGMA` / `EXPLAIN` queries against an app's database
- `sqlite_execute` — run DDL/DML (`CREATE`, `ALTER`, `INSERT`, `UPDATE`, `DELETE`) and persist updated `.db` bytes in the app

These tools read and change the database file (or its seeds) in the project. The running preview works on a copy of its own: what is entered there is seen with `softn_inspect`, not with `sqlite_query`. Changing the database file, a `.sql` file or the manifest starts the preview again from the project's.

## What differs from a browser

An engine 2 app runs in SoftN's own sandbox. Nearly all of the browser's names work as they do on a web site: ES modules, `fetch` of the app's own files, `localStorage`, `sessionStorage`, IndexedDB, workers, canvas, SVG, forms, `<dialog>`, `history`, observers, `structuredClone`, downloads from a `Blob`, `window.print()`, and links to other pages of the app. TypeScript files run as they are, and `import React from 'react'` works. `softn_check` names the habits below where it finds them. Write these instead:

- **Starting up:** `window.onload = …` and `<body onload>` are never called. Run the code at the end of a module script, or use `window.addEventListener('load', …)`. The same goes for `window.onresize`, `window.onscroll`, `window.onkeydown` and the mouse and touch ones: use `addEventListener`.
- **Failing at the start:** when `load();` at the end of a script fails, nothing reports it. Write `load().catch(showError)` with the error put on the page, or `await load();` as the last line of a module script.
- **Asking:** `confirm()` and `prompt()` throw. Show your own `<dialog>` (`showModal()`, `close()`) and carry on from its buttons. `alert()` works.
- **Copying:** `navigator.clipboard.writeText()` is refused. In the click handler, `await softn.device.clipboardWrite(text)`.
- **Sizes:** `getBoundingClientRect()`, `offsetWidth` and `clientWidth` are 0 while the app starts, in its first `requestAnimationFrame` too. Take the size a `ResizeObserver` gives, which comes once the page is drawn and whenever it changes. In a click or key handler they are right.
- **Dates and money:** every locale is formatted as US English, `'en-AU'` and `'en-GB'` too: 1 February comes out as 2/1/2027. For a person elsewhere, put the parts together:

```js
const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const day = (d) => `${d.getDate()} ${months[d.getMonth()]} ${d.getFullYear()}`; // 1 Feb 2027
const money = (n) => `${n < 0 ? '-' : ''}$${Math.abs(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`; // $1,234.50
```

- **Not there:** `crypto.subtle` (`crypto.randomUUID()` and `getRandomValues()` are), popovers, cookies, `speechSynthesis`, `Notification`, and other sites unless `permission.json` allows them.
- **Vue:** the starter's Vue has no template compiler. Return `h(…)` from `setup()`; a `template` string or `{{ }}` in the page shows nothing.

## Sound, mouse, gamepads and WebAssembly

An engine 2 app uses the browser's own names for these. None needs a permission in the manifest.

- **Sound:** `new Audio('./assets/hit.mp3')`, `<audio>` and `<video>` elements, and Web Audio (`AudioContext`, oscillators, gains, filters, `decodeAudioData`). It is heard from the person's first click or key on, so start or `resume()` it in that handler. There is no `AudioWorklet`. Howler.js and Tone.js run as they are.
- **Mouse look:** call `canvas.requestPointerLock()` in a click handler, then read `movementX` and `movementY`. Escape always gives the mouse back, and only a new click takes it again. Tell the person to click to play, and pause on `pointerlockchange` when `document.pointerLockElement` is null.
- **Gamepads:** read `navigator.getGamepads()` once a frame. It answers only while the person is using the app: at other times buttons read as up and sticks as centred. Keep keyboard and touch controls too.
- **WebAssembly:** put the `.wasm` file in the app and use `softn.wasm`; its calls answer promises. A failure is `{ error }`, not a rejection.

```js
const m = await softn.wasm.load('assets/calc.wasm');
if (m.error) throw new Error(m.error);
const { value, error } = await softn.wasm.call(m.handle, 'add', [2, 40]);
```

`softn_docs` has more: `web-containers`, `audio-media`, `webassembly` and `threejs-games`.

## ZIPP Runtime Extensions (SoftN v0.0.58+)

SoftN Container v2 embeds six Ed25519-signed sibling ZIPP runtime extensions inside the container runtime (`extensions/catalogue.json`) for running legacy and multi-platform applications inside isolated Web Workers (`LicenseRef-ZIPP-Runtime-Proprietary`, free for personal/educational/non-commercial local development in SoftN & OAIY and up to 30 days internal non-production commercial evaluation):

- `zipp-dotnet` — managed `.NET` WinForms/CIL (`pe-managed`) and lazy Classic `VB6` (`vb6`, `optionalModules: ["vb6"]`)
- `zipp-flash` — player-only Flash `.swf` (AVM1/AVM2) & `.zbc`
- `zipp-android` — `.apk`, `.dex`, and `.jar` applications
- `zipp-ios` — **experimental** runtime for authorised, unencrypted ARM64 `.ipa` / Mach-O binaries
- `zipp-office` — VBA (`vba-source`, `vba-project`, `vba-project-bin`), lazy Access (`access-bundle`, `.mdb`, `.accdb` backed by XDB SQLite), and lazy Excel (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`)
- `zipp-bi` — PBIP/PBIR/TMDL (`pbip-zip`) and FormLogic native (`bi-native`, `.bi.json`) analytics dashboards with DAX, Power Query M, and SVG visuals (`.pbix`/`.pbit` inspect-only)

### Standalone extension bundle (`manifest.json`)

```json
{
  "engine": 2,
  "name": "Inventory Management",
  "version": "1.0.0",
  "main": "app/Inventory.exe",
  "applicationRuntime": {
    "id": "zipp-dotnet",
    "adapterApiVersion": 1,
    "entry": "app/Inventory.exe",
    "format": "pe-managed"
  }
}
```

### Embedding inside a Container v2 web app

Container v2 web pages can embed archive-local binaries or nested `.softn` extension bundles directly with `<softn-app>` (and archive-local `.swf` `<embed>` / `<object>` tags):

```html
<softn-app src="games/vector_clock.swf" width="600" height="450"></softn-app>
<softn-app src="workbooks/invoice.xlsx" style="display:block;height:560px"></softn-app>
<softn-app src="reports/sales.bi.json" style="display:block;height:560px"></softn-app>
<softn-app src="apps/counter-winforms.softn" style="display:block;height:420px"></softn-app>
```

Only archive-local paths are permitted (never remote URLs, `data:`, `blob:`, or `private/`).

## Preview, verify, and share

Keep the framework module and its notices with the project. Use `softn_check` with the app folder to validate files, backend config, SQLite schemas/seeds, and live rendering. Use `softn_inspect` to read the live UI, `softn_interact` to click buttons, fill forms, and test real backend/SQLite CRUD flows, `preview_viewport` for responsive sizing, and `preview_screenshot` to visually verify the rendered app! Export the folder as a `.softn` archive to reopen it in SoftN Runtime, Studio or Builder.

SoftN Studio and Builder also support JSX and Vue single-file components. Their exports carry both the original files and prepared JavaScript. Keep both when importing one into OAIY. After editing a `.jsx` or `.vue` file, reopen the source in Studio or Builder and export again to refresh the prepared modules. The OAIY starters above use plain `app.js`, so edits preview immediately.

For an existing classic app, keep its manifest and component syntax. Its JavaScript or Python writing guide is available through `softn_docs` with the app's folder.
