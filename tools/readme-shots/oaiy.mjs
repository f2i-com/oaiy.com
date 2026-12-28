// A made-up OAIY for the README's pictures: the desktop's API and a scripted language model, on ports of their own.
// Nothing here reaches a real OAIY, model or phone. The business, the people and their numbers are made up (the
// numbers are ones the ACMA keeps for fiction).
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';

const VERSION = JSON.parse(readFileSync(new URL('../../platform/desktop/src-tauri/tauri.conf.json', import.meta.url), 'utf8')).version;
const MODEL = 'Qwen3.8-Flash-Next';
const DOWNLOADING = 'qwen-image-2.1';
const iso = (d) => d.toISOString();
const pad = (n) => String(n).padStart(2, '0');
const local = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;

const phone = { pluginId: 'aokie', name: 'AI Receptionist', state: 'running', declared: true, connector: 'aokie' };
const page = { view: 'plugin:aokie:receptionist', pluginId: 'aokie', pluginName: 'AI Receptionist', navId: 'receptionist', label: 'Phone', icon: 'phone', screen: 'home' };
const modules = {
  revision: 1,
  modules: [
    { id: 'phone', name: 'Phone', enabled: true, builtin: true, provider: phone },
    { id: 'calendar', name: 'Calendar', enabled: true, builtin: true, provider: phone },
  ],
  contributions: {
    sections: [{ id: 'plugin-section:aokie:receptionist', builtin: false, pluginId: 'aokie', pluginName: 'AI Receptionist', label: 'AI Receptionist', icon: 'phone', group: 'Work', pages: [page] }],
    overview: [], polls: [], agent: { tools: [] }, setup: [],
  },
  warnings: [],
};

const settings = {
  business: 'Greenline Gardens', receptionist: 'Aokie',
  hours: [...Array(5).fill([{ open: '08:00', close: '17:00' }]), [{ open: '09:00', close: '13:00' }], []],
  services: [
    { id: 'mow', name: 'Lawn mowing', minutes: 60, price: 'from $45' },
    { id: 'hedge', name: 'Hedge trimming', minutes: 90, price: 'from $60' },
    { id: 'quote', name: 'Garden quote', minutes: 30, price: 'free' },
    { id: 'clean', name: 'Garden clean-up', minutes: 180, price: 'quoted on site' },
  ],
  slotMinutes: 30, noticeMinutes: 120, horizonDays: 60, textConfirmations: true,
};

/** This week's appointments: day (0 is Monday), start, service, name, status. */
function appointments(now) {
  const monday = new Date(now);
  monday.setDate(now.getDate() - ((now.getDay() + 6) % 7));
  const NUMBERS = ['+61491570006', '+61491570156', '+61491570157'];
  return [
    [0, '08:30', 'Lawn mowing', 'Tom Reyes', 'done', ''], [0, '11:00', 'Garden quote', 'Ava Lindqvist', 'done', 'New courtyard'],
    [0, '14:00', 'Hedge trimming', 'Noah Brandt', 'confirmed', ''], [1, '09:00', 'Garden clean-up', 'Grace Okafor', 'confirmed', 'Side gate, code by text'],
    [1, '13:00', 'Lawn mowing', 'Liam Carter', 'requested', 'Edges too, please'], [1, '15:00', 'Garden quote', 'Zoe Marsh', 'confirmed', ''],
    [2, '08:00', 'Lawn mowing', 'Tom Reyes', 'confirmed', ''], [2, '10:30', 'Hedge trimming', 'Priya Shah', 'confirmed', 'Two hedges at the front'],
    [2, '14:00', 'Lawn mowing', 'Hana Sato', 'confirmed', ''], [3, '09:00', 'Hedge trimming', 'Dave Wilson', 'requested', 'Asked on the phone this morning'],
    [3, '11:30', 'Garden quote', 'Eli Moreau', 'confirmed', ''], [3, '14:00', 'Garden clean-up', 'Mia Chen', 'confirmed', ''],
    [4, '08:30', 'Lawn mowing', 'Ava Lindqvist', 'confirmed', ''], [4, '10:30', 'Hedge trimming', 'Omar Haddad', 'confirmed', ''],
    [4, '13:30', 'Lawn mowing', 'Noah Brandt', 'requested', ''], [5, '09:30', 'Garden quote', 'Ruby Walsh', 'confirmed', ''],
  ].map(([day, at, service, name, status, notes], i) => {
    const date = new Date(monday);
    date.setDate(monday.getDate() + day);
    return { id: `apt_${i}`, service, start: `${local(date)}T${at}`, minutes: settings.services.find((s) => s.name === service).minutes, status, name, phone: NUMBERS[i % 3], notes, source: status === 'requested' ? 'call' : 'desktop', createdAt: iso(now), updatedAt: iso(now) };
  });
}

const body = (req) => new Promise((resolve) => {
  const parts = [];
  req.on('data', (c) => parts.push(c));
  req.on('end', () => resolve(Buffer.concat(parts)));
});
const listen = (server) => new Promise((r) => server.listen(0, '127.0.0.1', () => r(`http://127.0.0.1:${server.address().port}`)));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** `now`: the day the pictures are of. `answer(request)`: the model's next step, `{ text?, calls?, pace? }`. */
export async function madeUpOaiy({ now, answer, flows = {}, engineServices = [], media = () => null }) {
  let calls = 0;
  const cors = (res) => {
    for (const h of ['Origin', 'Headers', 'Methods']) res.setHeader(`Access-Control-Allow-${h}`, '*');
    res.setHeader('Access-Control-Allow-Private-Network', 'true');
  };
  const engine = async (req, res) => {
    cors(res);
    if (req.method === 'OPTIONS') return res.end();
    const raw = await body(req);
    if (req.url.endsWith('/models')) {
      res.setHeader('content-type', 'application/json');
      return res.end(JSON.stringify({ data: [{ id: MODEL, context_length: 131072 }] }));
    }
    const made = media(req.url, raw);
    if (made) {
      await wait(made.wait ?? 0);
      res.setHeader('content-type', 'application/json');
      return res.end(JSON.stringify(made.json));
    }
    if (req.method === 'GET') return res.writeHead(404).end();
    const asked = JSON.parse(raw.toString());
    const step = (asked.max_tokens ?? asked.max_completion_tokens ?? 999) <= 32 ? { text: '' } : answer(asked);
    if (!asked.stream) {
      res.setHeader('content-type', 'application/json');
      return res.end(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: step.text ?? '' }, finish_reason: 'stop' }] }));
    }
    const n = ++calls;
    const send = (delta, finish) => res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta, ...(finish ? { finish_reason: finish } : {}) }] })}\n\n`);
    res.setHeader('content-type', 'text/event-stream');
    for (const piece of step.text?.match(/[\s\S]{1,9}/g) ?? []) {
      send({ content: piece });
      if (step.pace) await wait(step.pace);
    }
    for (const [i, call] of (step.calls ?? []).entries()) {
      // The arguments arrive in pieces, as a model writes them.
      const args = JSON.stringify(call.input);
      const size = Math.max(40, Math.ceil(args.length / 12));
      send({ tool_calls: [{ index: i, id: `call_${n}_${i}`, type: 'function', function: { name: call.name, arguments: '' } }] });
      for (let at = 0; at < args.length; at += size) {
        send({ tool_calls: [{ index: i, function: { arguments: args.slice(at, at + size) } }] });
        if (step.pace) await wait(step.pace * 2);
      }
    }
    send({}, step.calls ? 'tool_calls' : 'stop');
    res.end('data: [DONE]\n\n');
  };
  const model = createServer(engine);
  const modelUrl = await listen(model);

  const ears = new Set();
  let onCall = [];
  const week = appointments(now);
  const unknown = new Set();
  const answers = {
    '/api/health': { status: 'ok', product: 'oaiy-desktop', companion: 'oaiy-desktop', protocol: 'oaiy-bridge/1', version: VERSION, apiVersion: 1, pluginApiVersion: 1, access: 'full', storage: 'ok' },
    '/api/modules': modules,
    '/api/plugins': { plugins: [], root: '', scan: { added: 0, unchanged: 0, invalid: 0 } },
    '/api/services': { services: [], dataDir: '', templateErrors: [] },
    '/api/engines': () => ({ running: true, gatewayUrl: modelUrl, llm: { state: 'ready', resident: MODEL, models: [MODEL], loadSeconds: 21 }, gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 4090', memory_used_mb: 21400, memory_total_mb: 24564 }] }),
    '/api/engines/catalog': { running: true, groups: [], models: [], defaults: {} },
    '/api/engines/downloads': { running: true, downloads: [] },
    '/api/ai/engine/services': { services: engineServices },
    '/api/update/status': { state: 'upToDate', currentVersion: VERSION, channel: 'stable', latestVersion: VERSION, notes: null, publishedAt: null, lastCheckedAt: iso(now), error: null, failedDuring: null, progress: null, note: null, canAutoUpdate: true, manualReason: null, blockers: [], manualUrl: '', autoCheck: true, nextCheckIn: null },
    '/api/calendar/sync': { linked: false, state: 'unlinked', at: null, pulled: 0, pushed: 0, error: null },
    '/api/link': { linked: false, attempt: { phase: 'idle' }, available: [] },
    '/api/ring/active': { rings: [], notices: [] },
    '/api/bridge/pairing': { pending: [] },
    '/api/bridge/pairings': { paired: [] },
    '/api/bridge/triggers': { bindings: [] },
    '/api/bridge/runs': { runs: [], total: 0 },
    '/api/bridge/events': { events: [], next: 0 },
    '/api/bridge/status': { ready: true, deviceId: 'dev_demo', flowRuntime: { cliResolved: true, cliKind: 'node', detail: null }, runs: { queued: 0, known: 0, failed: 0 }, nodeRuntime: { available: true, installing: false, installsVersion: '24.19.0', source: 'bundled' }, plugins: { serving: 1, total: 1 } },
    '/api/network/status': { enabled: false },
    '/api/network/requests': { requests: [] },
    '/api/network/nodes': { nodes: [] },
    '/api/setup': { firstRun: { status: 'done', completed: true, dismissed: true }, plugins: {} },
    '/api/ai/providers': { providers: [] },
    '/api/ai/sources': { sources: [] },
    '/api/ai/codex/status': { available: false, connected: false },
    '/api/voice/calls': () => ({ calls: onCall }),
    '/api/voice/callers': {},
    '/api/contacts': { contacts: [], total: 0 },
    '/api/calendar': () => ({ available: true, receptionistName: 'Aokie', settings, appointments: week, now: iso(now) }),
  };
  const desktop = createServer(async (req, res) => {
    cors(res);
    if (req.method === 'OPTIONS') return res.end();
    const { pathname } = new URL(req.url, 'http://x');
    // (in OAIY's window the flow editor reaches the engines through the desktop)
    if (/^\/api\/ai\/(providers\/[^/]+\/v1|engine\/gateway)\//.test(pathname)) return engine(req, res);
    const raw = (await body(req)).toString();
    const json = (value, status = 200) => {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(value));
    };
    const stream = (...events) => {
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
      for (const e of events) res.write(`data: ${JSON.stringify(e)}\n\n`);
    };
    if (pathname === '/api/modules/events') return stream(modules);
    if (pathname === '/api/agent/events') return stream();
    if (pathname === '/api/voice/events') {
      stream({ type: 'hello', calls: onCall });
      ears.add(res);
      return req.on('close', () => ears.delete(res));
    }
    if (pathname === '/api/bridge/flows') return json({ flows: Object.entries(flows).map(([flowId, f]) => ({ flowId, name: f.name })) });
    if (pathname.startsWith('/api/bridge/flows/')) {
      const flow = flows[decodeURIComponent(pathname.split('/').pop())];
      return flow ? json(req.method === 'GET' ? flow : { ok: true }) : json({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/bridge/leases/')) return json({ granted: true, holder: JSON.parse(raw || '{}').holder ?? '' });
    if (pathname.startsWith('/api/bridge/connectors/')) return json({ ok: true, result: { ok: true, data: JSON.parse(raw || '{}').command === 'phone.status' ? { connected: true } : { value: '' } } });
    if (pathname.startsWith('/api/voice/calls/')) return json({ result: { ok: true, output: /appointment/.test(raw + pathname) ? { requestId: 'apt_31', status: 'requested' } : {} } });
    const known = answers[pathname];
    if (known) return json(typeof known === 'function' ? known() : known);
    unknown.add(`${req.method} ${pathname}`);
    json({ error: { message: 'not in the demo' } }, 404);
  });
  const desktopUrl = await listen(desktop);

  // The Engines page is one file the engines serve, with their catalog.
  const repo = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8');
  const catalog = JSON.parse(repo('crates/oaiy-studio/src/models/catalog.json'));
  const here = new Set(['qwen3.8-flash-next', 'qwen3-tts', 'birefnet', 'qwen3.5-9b']);
  const GB = 1e9;
  const engines = {
    '/api/system': { gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 4090', memory_used_mb: 21400, memory_total_mb: 24564, utilization: 4 }], ram: { total_mb: 65536, used_mb: 30100 } },
    '/api/config': JSON.parse(repo('config/studio.example.json')),
    '/api/downloads': {
      dir: 'D:\\OAIY\\Models', dir_host: true, free: 812 * GB, token: false, token_host: true, token_env: false, groups: catalog.groups,
      models: catalog.models.map(({ parts, add, ...m }) => ({ ...m, installed: here.has(m.id), partial: false, configured: false, download: m.id === DOWNLOADING ? { id: m.id, status: 'downloading', done: 0.62 * m.size_gb * GB, total: m.size_gb * GB, speed: 92e6, files_done: 1, files_total: 2 } : null })),
    },
    '/api/state': { llm: { state: 'ready', resident: MODEL, models: [MODEL] }, media: { jobs: [], workers: [] }, plugins: [] },
    '/api/plugins': { plugins: [], management_notice: null },
    '/api/play/voices': { voices: [] },
  };
  const studio = createServer((req, res) => {
    const { pathname } = new URL(req.url, 'http://x');
    const font = /^\/(?:.*\/)?([\w-]+\.woff2)$/.exec(pathname);
    if (pathname === '/') return res.writeHead(200, { 'content-type': 'text/html' }).end(repo('crates/oaiy-studio/src/admin/ui.html'));
    if (font) return res.writeHead(200, { 'content-type': 'font/woff2' }).end(readFileSync(new URL(`../../crates/oaiy-studio/src/admin/fonts/${font[1]}`, import.meta.url)));
    if (!engines[pathname]) unknown.add(`studio ${pathname}`);
    res.writeHead(engines[pathname] ? 200 : 404, { 'content-type': 'application/json' }).end(JSON.stringify(engines[pathname] ?? {}));
  });
  const studioUrl = await listen(studio);
  return {
    modelUrl, desktopUrl, studioUrl, model: MODEL, unknown, flows,
    voice: (event) => {
      if (event.type === 'call.started') onCall = [event.callId];
      if (event.type === 'call.ended') onCall = [];
      for (const ear of ears) ear.write(`data: ${JSON.stringify(event)}\n\n`);
    },
    close: () => [model, desktop, studio].forEach((s) => { s.closeAllConnections(); s.close(); }),
  };
}
