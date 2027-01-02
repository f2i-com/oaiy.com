# Build a SoftN Container v2 app in OAIY

Choose the stack the user asks for. Where they ask for none, a small app starts from `kept-list`, `calculator` or `timer` (see "Small apps"), and any other from Vanilla JavaScript. React and Vue use the same HTML, CSS and JavaScript project layout. For an app that needs a server and a database, use **React + PHP** (`react-php`: React in TSX, a PHP API) or **Full-Stack SQLite** (`fullstack-sqlite`: plain JavaScript, a JavaScript API). Both keep their data in **XDB SQLite**, and run whole and offline inside the sandboxed Container v2 runtime. The backend can be PHP, JavaScript, TypeScript, Python or Rust, with any frontend.

## Start a project

Call `softn_examples` with `name` set to `kept-list`, `calculator`, `timer`, `vanilla-js`, `react`, `vue`, `react-php`, `fullstack-sqlite` or `two-agents` (an app whose agents are AI models: see "AI agents in an app") and `install_to` set to the new app's own folder, such as `apps/shopping`. The tool returns the new app's path and files. Read its scripts, `index.html`, `manifest.json` (and `backend/` and `db/schema.sql` for full-stack apps) before editing. For example, to build a React app with a PHP API or a React tracker in the workspace:

```json
{"name":"react-php","install_to":"apps/shopping"}
```

```json
{"name":"react","install_to":"apps/tracker"}
```

Each starter has `"engine": 2` and `"main": "index.html"` in its manifest. Keep these fields when changing the app's name or adding files. Load code with `<script type="module" src="./app.js"></script>` and place a `<div id="app"></div>` before it. Relative imports resolve to files inside the project.

## Small apps: a list that is kept, something worked out, or a time that runs

Most small apps are one of three things, and all are there to copy. They work as they stand: change what is particular to yours, and leave the rest.

- `kept-list`: a form and the list it adds to, kept between visits, with a box to tick, Delete, and a summary. A to-do list, expenses, a guest list.
- `calculator`: fields, a button and the answer. A bill to share, a loan, paint for a wall.
- `timer`: a time that runs, with Start, Pause and Reset. A countdown, work and breaks in turns, a stopwatch with laps.

```json
{"name":"kept-list","install_to":"apps/runs"}
```

The tool gives back the three files to change. A record of runs, with the distance for each pair of shoes, is these changes to `kept-list`. In `index.html`, the title and the words, and a field for each thing:

```html
<form id="new">
  <label>Date <input name="date" type="date" required></label>
  <label>Kilometres <input name="km" type="number" min="0" step="any" required></label>
  <label>Shoes <select name="shoes"><option>Trail</option><option>Road</option></select></label>
  <button>Add</button>
</form>
```

And the whole of `app.js`:

```js
import { keptList, sum, totals } from './list.js';

keptList({
  key: 'runs',
  tick: false,
  line: (run) => `${run.date}: ${run.km} km, ${run.shoes}`,
  summary: (runs) => [
    `In all: ${sum(runs, 'km')} km`,
    ...totals(runs, 'shoes', 'km').map(([shoes, km]) => `${shoes}: ${km} km`),
  ],
});
```

To add up what is worked out for each, give `sum` a function: `sum(rows, (row) => row.price * row.count)`. `totals` without a third argument counts: how many each shoe still has to do is `totals(runs.filter((run) => !run.done), 'shoes')`.

What else a list is often asked for is a line in the same call, and nothing in `list.js` has to change for it:

```js
  sort: (a, b) => a.date.localeCompare(b.date),
  edit: true,
  search: true,
  only: 'shoes',
  ask: 'Are you sure?',
  buttons: { 'Remove what is done': (rows) => rows.filter((row) => !row.done) },
```

`edit` gives each row an Edit, `only` a choice to show one value of a field (the summary is then of the rows shown; all of them are its second argument), `ask` a question before one is deleted, and each of `buttons` gives the rows that are to be there after it is pressed: `(rows) => rows.map((row) => ({ ...row, done: false }))` unticks all.

Then the `name` and `description` in `manifest.json`. A `calculator` is changed the same way: the fields in `index.html`, and `answer` in `app.js`, which gets them by name and gives back the lines to show:

```js
import { calculator, round } from './calculator.js';

calculator({
  answer: ({ width, height, coats }) => [`${round((width * height * coats) / 10)} litres of paint`],
});
```

Something that is worked out both ways has one number field, and a `<select name="to">` for which way: `` answer: ({ amount, to }) => [to === 'gallons' ? `${round(amount / 4.546)} gallons` : `${round(amount * 4.546)} litres`] ``. With a field for each, a person would have to fill in both.

A `timer` has its stages in `app.js`, one after the other, and the fields of its form set how long each takes. Work and breaks in turns, eight times, with what was done today:

```js
import { timer } from './timer.js';

timer({
  key: 'focus',
  stages: ({ work, rest }) => [{ name: 'Work', seconds: work * 60 }, { name: 'Break', seconds: rest * 60 }],
  rounds: 8,
  over: 'That was the day',
  summary: ({ today, round }) => [`Round ${round}`, `Done today: ${today.Work ?? 0}`],
});
```

A stopwatch counts up: leave `stages` and `rounds` out (`timer({ key: 'run' })`), and the form out of `index.html`. It has a Lap button and a list of the laps then. `laps` in its summary is how long each lap took, in seconds:

```js
import { clock, timer } from './timer.js';

timer({
  key: 'run',
  summary: ({ laps }) => laps.length ? [`Fastest: lap ${laps.indexOf(Math.min(...laps)) + 1}, ${clock(Math.min(...laps), 1)}`] : [],
});
```

A yes-or-no field is an `<input type="checkbox">`, and a choice a `<select>`. Styles go in `styles.css`.

## Vanilla JavaScript

For anything else, `vanilla-js` is an example to take apart. Edit the DOM with browser APIs, and keep this shape: one place for what the app holds, one function that every change goes through (it keeps it, then shows it), and one that shows it.

```js
let state = JSON.parse(localStorage.getItem('quiz') ?? '{"at":0,"right":0}');

// Every change goes through here: it is kept, then shown.
function change(next) {
  state = next;
  localStorage.setItem('quiz', JSON.stringify(state));
  show();
}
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

JSX works too, with no build step and no `vendor/react.js`: SoftN brings a React of its own for `.tsx` and `.jsx` files. The `react-php` starter is written this way. Load the first file with `<script type="module" src="./src/main.tsx"></script>`:

```tsx
import { useState } from 'react';
import { createRoot } from 'react-dom/client';

function Counter() {
  const [count, setCount] = useState(0);
  return <button onClick={() => setCount(count + 1)}>{`Count ${count}`}</button>;
}

createRoot(document.getElementById('app')!).render(<Counter />);
```

Use one or the other in an app: JSX never uses `vendor/react.js`, so elements of the two do not mix.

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

SoftN Container v2 runs embedded backends (`php`, `javascript`, `typescript`, `python`, `rust`) and **XDB SQLite** (`xdb-wasm.wasm`) inside OAIY's sandboxed preview, with no other server.

To give any web app a backend, new or existing:

1. Write the entry file in `backend/` (`index.php`, `server.js`, `server.ts`, `server.py` or `src/main.rs`).
2. Write the tables in `db/schema.sql`. It runs once, when the app is first opened.
3. Declare both in `manifest.json`. `routes` are the paths the backend answers; every other path is a file of the app.
4. Call it from the page with `fetch('/api/…')`. Check `response.ok`, and show the person what the backend refused and why.

`softn_check` waits for the backend's first answers and reports what it could not run, or answered with 500.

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

### PHP backend (`backend/index.php`)

Set `"runtime": "php"` and `"entry": "backend/index.php"`. Every request under `routes` runs the file from the top, as on a web server: `$_SERVER['REQUEST_METHOD']`, `$_SERVER['REQUEST_URI']`, `$_GET`, `php://input`, `http_response_code()` and `header()`. PDO opens the database by the manifest's `file`. A larger API can be several files: `require __DIR__ . '/src/Jobs.php'`, with namespaces and classes. Sessions, `password_hash()` and `password_verify()` work, so an app can have sign-in. Composer is not there: write your own classes, or put a library's files in `backend/vendor/`.

Two things differ from a web server:

- **Uploads:** a `FormData` body does not reach `$_POST` or `$_FILES`. Send fields as JSON. Send a file as the body itself (`fetch('/api/files?name=' + encodeURIComponent(file.name), { method: 'POST', body: file })`) and read it from `php://input`.
- **Paths that end like a file:** `/api/export.csv` is looked for as a file and answers 404. Use `/api/export?format=csv`.

```php
<?php
declare(strict_types=1);

$db = new PDO('sqlite:app.db');
$db->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
$db->setAttribute(PDO::ATTR_DEFAULT_FETCH_MODE, PDO::FETCH_ASSOC);
$path = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);
$input = json_decode(file_get_contents('php://input') ?: '{}', true) ?? [];

function answer(array $data, int $status = 200): never
{
    http_response_code($status);
    header('Content-Type: application/json');
    echo json_encode($data);
    exit;
}

if ($path === '/api/notes' && $_SERVER['REQUEST_METHOD'] === 'GET') {
    answer(['notes' => $db->query('SELECT id, title FROM notes ORDER BY id DESC')->fetchAll()]);
}
if ($path === '/api/notes' && $_SERVER['REQUEST_METHOD'] === 'POST') {
    $title = trim((string) ($input['title'] ?? ''));
    if ($title === '') {
        answer(['error' => 'Enter a title.'], 422);
    }
    $db->prepare('INSERT INTO notes (title) VALUES (?)')->execute([$title]);
    answer(['id' => (int) $db->lastInsertId(), 'title' => $title], 201);
}
answer(['error' => 'Not found'], 404);
```

### Embedded JavaScript / TypeScript backend (`backend/server.js`)

For TypeScript set `"runtime": "typescript"` and `"entry": "backend/server.ts"`; the rest is the same. The backend is one script, run as it is written: no `import`, `export` or `require`. Define a synchronous `handleRequest(req)` (where `req` has `method`, `path`, `query`, `headers`, `body`) and return `{ status, headers?, json? | body? }`. Use the built-in `sqlite.open('app.db')` handle (`query`, `execute`, `all`, `first`, `get`, `run`, `seedJson`, `close`):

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

Set `"runtime": "python"` and `"entry": "backend/server.py"`, define `handle_request(req)`, and keep the backend in that one file: it cannot import others of the app. Most of Python's own modules are there (`json`, `re`, `datetime`, `hashlib`, `random`, `dataclasses`), but not `sqlite3`, `csv`, `uuid`, `secrets` or `decimal`. For the database call the built-in `sqlite.open("app.db")` (`all`, `first`, `get`, `run`, `query`, `execute`, `seed_json`, `close`):

```python
def handle_request(req):
    db = sqlite.open("app.db")
    if req["method"] == "GET" and req["path"] == "/api/notes":
        return {"status": 200, "json": {"notes": db.all("SELECT id, title FROM notes ORDER BY id DESC")}}
    return {"status": 404, "json": {"error": "Not found"}}
```

### Rust backend (`backend/src/main.rs`)

Set `"runtime": "rust"` and `"entry": "backend/src/main.rs"`. Write an `axum` router with `serde`, and `sqlx`'s `SqlitePool` for the database. These are built in: nothing is downloaded or compiled ahead. `mod jobs;` takes in `backend/src/jobs.rs`.

```rust
use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use serde::{Deserialize, Serialize};
use sqlx::{Row, SqlitePool};

#[derive(Serialize)]
struct Note { id: i64, title: String }

#[derive(Deserialize)]
struct NewNote { title: String }

async fn list(State(db): State<SqlitePool>) -> Json<Vec<Note>> {
    let rows = sqlx::query("SELECT id, title FROM notes ORDER BY id DESC").fetch_all(&db).await.unwrap();
    Json(rows.into_iter().map(|row| Note { id: row.get("id"), title: row.get("title") }).collect())
}

async fn add(State(db): State<SqlitePool>, Json(note): Json<NewNote>) -> (StatusCode, Json<Note>) {
    let done = sqlx::query("INSERT INTO notes (title) VALUES (?)").bind(&note.title).execute(&db).await.unwrap();
    (StatusCode::CREATED, Json(Note { id: done.last_insert_rowid(), title: note.title }))
}

#[tokio::main]
async fn main() {
    let db = SqlitePool::connect("sqlite:app.db").await.unwrap();
    let app = Router::new().route("/api/notes", get(list).post(add)).with_state(db);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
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

While you build, change the tables in `db/schema.sql`: the preview then starts again with a fresh database, and the person can read what the app keeps. After `sqlite_execute` the app begins with the saved `.db` file, and its `schema.sql` is no longer run. For an app people already have data in, add a migration instead: `"schemaVersion": 1, "migrations": [{ "version": 1, "file": "db/001-notes.sql" }]` in the database's entry in `manifest.json`.

These tools read and change the database file (or its seeds) in the project. The running preview works on a copy of its own: what is entered there is seen with `softn_inspect`, not with `sqlite_query`. Changing the database file, a `.sql` file or the manifest starts the preview again from the project's.

## AI agents in an app

An app can put questions to AI models (players in a game, characters, the staff of a business, a chat), show them pictures, and have pictures made or changed. It asks through OAIY, which holds the models and the keys, and chooses the model for every job. Never write a provider's address, a model's name or an API key into an app, never ask the person for one, and offer no list of models. The app says what each agent's work is: `wants: { work: 'quick' }` for many small decisions, `'careful'` for few hard ones, `'picture'` to make pictures, `'edit'` to change them, nothing for the rest, and `where: 'local'` for what must stay on this computer. The person approves the app once in OAIY's own window and says how much it may spend; which model does which work they set there, under Connections, Orchestration.

Start from `two-agents` (`softn_examples`), or copy its `oaiy-agents.js` into the app: it is the whole client. In a classic app, load it with `<script src="oaiy-agents.js"></script>` before the logic and use `OaiyAgents.softn(softn)`. In a Container v2 app:

```js
import { api } from 'softn:api';
import './oaiy-agents.js';
const oaiy = globalThis.OaiyAgents.web(api);
```

Give the app a `permission.json` with `{"permissions": {"net": {"enabled": true, "allowed_hosts": ["127.0.0.1"], "allow_http": true}}}`. The preview does not need it. Opened on softn.com, the app reaches the OAIY on the person's computer through it.

Then the same in both:

```js
await oaiy.connect({
  app: { id: 'my-app', name: 'My app' }, purpose: 'Two characters talk.',
  agents: [{ id: 'red', label: 'Red', wants: { work: 'quick', where: 'local' } }, { id: 'blue', label: 'Blue' }],
  budgetUsd: 0.05, hours: 1,
  onCode: (code) => { status = `Approve this app in OAIY. The code there must be ${code}.`; },
});
const run = await oaiy.openRun({
  requestId: 'game-1', appId: 'my-app', schemaVersion: 1,       // appId: the manifest's id (its name if it has none)
  agents: [{ id: 'red', instructions: 'You play red.' }, { id: 'blue', instructions: 'You play blue.' }],
});
const d = await run.decide({
  requestId: 'turn-1-red', stepId: 'turn-1', agentId: 'red', stateVersion: 0,
  visibleEvents: [{ id: 'tip', to: ['red'], data: { tip: 'Only red is told this.' } }],
  observation: { board: 'what red sees now' },
  allowedActions: [{ name: 'move', description: 'Take a cell.', arguments: { cell: { type: 'integer', minimum: 0, maximum: 8 } } }],
});
if (d.status === 'decided') {
  const next = apply(state, d);                                   // the app's own rules; null where they do not allow it
  if (next) { state = next; await run.commit(d, 1, OaiyAgents.hash(state)); } else await run.reject(d);
}
```

- The app keeps the rules. `d.action` and `d.arguments` are a proposal: check them against the state, then `commit` with the new version (each commit raises it) and the state's hash, or `reject`.
- Give every question a `requestId` that is its own (`turn-3-red`). Asked again with the same one, it is answered from what OAIY kept, at no cost. Use a new one to ask anew.
- An argument has a `type` (`string`, `integer`, `number`, `boolean`) with `enum`, `minimum`, `maximum`, `maxLength` and `optional`. Offer only what is legal now.
- Agents that choose at the same moment are asked together, on the same `stateVersion`: `Promise.all([run.decide(a), run.decide(b)])`. Commit them after.
- `d.model.answered` is the model OAIY sent that question to, and `d.model.where` is `local`, `network` or `cloud`. It can differ from one question to the next: show it where it is of interest, and rely on nothing else about it.
- `to` on an event names who may see it. No other agent does, and it stays out of the public replay.
- `d.status` is `failed` or `cancelled` where no decision came, with `d.error.code` and `d.error.message`. A refusal throws, with a `code` such as `over_budget`. Show the message, and let the person go on or stop. `run.cancel()` stops the run.
- Show an agent pictures with `images: [url]` in the question: `data:` URLs (PNG, JPEG, WebP), or ids of pictures made in the run.
- An agent whose work is `'picture'` or `'edit'` is asked with `run.picture`, not `decide`, and there is nothing to commit:

```js
const made = await run.picture({ requestId: 'p1', agentId: 'painter', prompt: 'a lighthouse in ink', size: '1024x1024' }, {
  onWait: (queue) => { status = queue ? `${queue.ahead} before it` : 'being made'; },
});
if (made.status === 'decided') imageUrl = await run.pictureUrl(made.pictures[0].id);   // a data: URL; OAIY keeps it for a day
```

- Making a picture can take minutes, and jobs queue: show that it waits. `{ wait: false }` leaves a job in the queue, `run.wait(requestId)` has its end, and `run.withdraw(requestId)` takes it back. `images` with `edit` are the pictures to change.
- `run.replay()` with `OaiyAgents.play(replay, start, apply)` plays a finished run again without asking a model.
- It works in the preview when the Agent runs in OAIY or is connected to it. Elsewhere `connect` throws, and the app should say so.

## What differs from a browser

An engine 2 app runs in SoftN's own sandbox. Nearly all of the browser's names work as they do on a web site: ES modules, `fetch` of the app's own files, `localStorage`, `sessionStorage`, IndexedDB, workers, canvas, SVG, forms, `<dialog>`, popovers, `history`, observers, `crypto.subtle`, `structuredClone`, downloads from a `Blob`, `window.print()`, and links to other pages of the app. TypeScript, TSX and JSX files run as they are. `softn_check` names the habits below where it finds them. Write these instead:

- **Asking:** `confirm()` and `prompt()` throw. Show your own `<dialog>` (`showModal()`, `close()`) and carry on from its buttons. `alert()` works.
- **Copying:** `navigator.clipboard.writeText(text)` works within a few seconds of the person's click or key, and is refused at any other time. The clipboard is never read: let the person paste into a field.
- **Sizes:** the elements in the HTML have their size from the first line of the script. One the script adds or shows (a `<dialog>` just opened too) measures 0 until the next `requestAnimationFrame`. One the script makes larger or smaller can still give its old size there, the first time it is asked: take the size from a `ResizeObserver`, which comes at every change of size.
- **Dates and money:** they follow the locale you name, and the person's own when you name none. Name one (`'en-AU'`) where the app is for one country, and the currency always: `n.toLocaleString('en-AU', { style: 'currency', currency: 'AUD' })`.
- **The time in SQL:** `CURRENT_TIMESTAMP`, `datetime('now')` and the like always give 2026-01-01 00:00:00. Write the time from the backend's or the page's code, as a value of the `INSERT`: `gmdate('c')` in PHP, `new Date().toISOString()` in JavaScript.
- **`<select>` in JSX:** it shows its last option at first, whatever its `value` says. Keep the choice in state and set it on the element too: `<select value={choice} onChange={(e) => setChoice(e.target.value)} ref={(el) => { if (el) el.value = choice; }}>`.
- **Not there:** cookies, `speechSynthesis`, `Notification`, and other sites unless `permission.json` allows them.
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
