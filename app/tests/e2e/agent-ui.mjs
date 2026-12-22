// The Agent page as a person uses it: a call that rings while they type, questions and plans answered from the
// message box, changes reverted and brought back, and the same on a phone. A fake OAIY Desktop with the phone on, a
// scripted model, and conversations seeded through the app's own storage code. Nothing here reaches a real desktop,
// model or phone.
//   node tests/e2e/agent-ui.mjs            (ONLY=call,Revert to run the checks whose name has one of those words;
//                                           SHOTS=<dir> for pictures of what they look at, THEME=dark for the dark theme)
import { existsSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));
if (!executablePath) {
  console.error('no Chrome found; set CHROME');
  process.exit(2);
}
const only = process.env.ONLY ? process.env.ONLY.split(',') : null;
const look = (page, name) => process.env.SHOTS && page.screenshot({ path: `${process.env.SHOTS}/${name}-${THEME}.png` });
const THEME = process.env.THEME === 'dark' ? 'dark' : 'light';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const cors = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*', 'Access-Control-Allow-Methods': '*', 'Access-Control-Allow-Private-Network': 'true' };
const readBody = (req) => new Promise((resolve) => {
  let body = '';
  req.on('data', (c) => (body += c));
  req.on('end', () => resolve(body));
});

// --- the scripted model --------------------------------------------------------
const textOf = (m) => (typeof m.content === 'string' ? m.content : (m.content ?? []).map((p) => p.text ?? '').join(''));
let calls = 0;
const held = [];
function sse(step) {
  const n = ++calls;
  const events = [];
  for (const piece of step.text?.match(/[\s\S]{1,8}/g) ?? []) events.push({ choices: [{ index: 0, delta: { content: piece } }] });
  (step.calls ?? []).forEach((call, i) => events.push({ choices: [{ index: 0, delta: { tool_calls: [{ index: i, id: `call_${n}_${i}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.input) } }] } }] }));
  events.push({ choices: [{ index: 0, delta: {}, finish_reason: step.calls ? 'tool_calls' : 'stop' }] });
  return events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('') + 'data: [DONE]\n\n';
}
const DB = { id: 'db', question: 'Which database?', options: [{ label: 'SQLite (Recommended)' }, { label: 'Postgres' }] };
/** What the model answers: by the person's last request, and how many steps it has taken since. */
function answer(body) {
  if ((body.max_tokens ?? body.max_completion_tokens) <= 32) return { text: '' };
  const users = body.messages.map((m, i) => ({ i, text: m.role === 'user' ? textOf(m) : '' })).filter((m) => /\bTRY\b/.test(m.text));
  const at = users.at(-1);
  if (!at) return { text: 'Hello.' };
  const steps = body.messages.slice(at.i + 1).filter((m) => m.role === 'assistant').length;
  const lastTool = textOf([...body.messages].reverse().find((m) => m.role === 'tool') ?? { content: '' });
  if (/TRY change/.test(at.text)) {
    return steps === 0
      ? { text: 'I will add one file and change another.', calls: [{ name: 'write_file', input: { path: 'new.md', content: '# New\n\nfrom the agent\n' } }, { name: 'append_file', input: { path: 'notes.md', content: 'a line from the agent\n' } }] }
      : { text: 'Both files are changed. See [the new page](new.md).' };
  }
  const which = /TRY (\w+) turn/.exec(at.text)?.[1];
  if (which) return steps === 0 ? { calls: [{ name: 'write_file', input: { path: `${which}.md`, content: `${which}\n` } }, ...(which === 'third' ? [{ name: 'append_file', input: { path: 'notes.md', content: 'third\n' } }] : [])] } : { text: `${which[0].toUpperCase()}${which.slice(1)} is written.` };
  if (/TRY ask one/.test(at.text)) return steps === 0 ? { text: 'One thing first.', calls: [{ name: 'ask_user_question', input: { questions: [DB] } }] } : { text: `It heard ${/"custom":"([^"]*)"/.exec(lastTool)?.[1] ?? 'nothing'}.` };
  if (/TRY ask two/.test(at.text)) return steps === 0 ? { calls: [{ name: 'ask_user_question', input: { questions: [DB, { id: 'host', question: 'Where does it run?' }] } }] } : { text: 'Both answered.' };
  if (/TRY plan/.test(at.text)) return steps === 0 ? { calls: [{ name: 'exit_plan_mode', input: { title: 'Add a page', plan: '1. Write the page\n2. Check it' } }] } : { text: /keep planning/.test(lastTool) ? `Revising: ${/User feedback: (.*?) Revise/.exec(lastTool)?.[1]}.` : 'Approved and done.' };
  if (/TRY wait/.test(at.text)) return 'hold';
  if (/TRY slowly/.test(at.text)) return steps === 0 ? { calls: [{ name: 'write_file', input: { path: 'slow.md', content: 'from the agent\n' } }] } : 'hold';
  return { text: 'Done.' };
}
const model = createHttpServer(async (req, res) => {
  for (const [k, v] of Object.entries(cors)) res.setHeader(k, v);
  if (req.method === 'OPTIONS') return res.end();
  if (req.url.endsWith('/models')) {
    res.setHeader('content-type', 'application/json');
    return res.end(JSON.stringify({ data: [{ id: 'mock-model', context_length: 131072 }] }));
  }
  if (req.method === 'GET') {
    res.statusCode = 404;
    return res.end();
  }
  const step = answer(JSON.parse(await readBody(req)));
  res.setHeader('content-type', 'text/event-stream');
  if (step === 'hold') {
    res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'Working on it' } }] })}\n\n`);
    held.push(() => res.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: ', finished.' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`));
    return;
  }
  res.end(sse(step));
});
await new Promise((r) => model.listen(0, '127.0.0.1', r));
const modelUrl = `http://127.0.0.1:${model.address().port}`;

// --- a fake OAIY Desktop: the phone on, calls on demand ---------------------------
const MODULES = { revision: 1, modules: [{ id: 'phone', name: 'Phone', enabled: true, provider: { pluginId: 'aokie', name: 'Aokie', state: 'running', declared: true } }], warnings: [] };
const voiceClients = new Set();
let liveCalls = [];
const desktopServer = createHttpServer(async (req, res) => {
  for (const [k, v] of Object.entries(cors)) res.setHeader(k, v);
  if (req.method === 'OPTIONS') return res.end();
  const path = new URL(req.url, 'http://x').pathname;
  const body = await readBody(req);
  const json = (value, status = 200) => {
    res.statusCode = status;
    res.setHeader('content-type', 'application/json');
    res.end(JSON.stringify(value));
  };
  const stream = (events) => {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
    for (const e of events) res.write(`data: ${JSON.stringify(e)}\n\n`);
  };
  if (path === '/api/health') return json({ product: 'oaiy-desktop', protocol: 'oaiy-bridge/1', version: 'test' });
  if (path === '/api/modules') return json(MODULES);
  if (path === '/api/modules/events') return stream([MODULES]);
  if (path === '/api/agent/events') return stream([]);
  if (path === '/api/voice/events') {
    stream([{ type: 'hello', calls: liveCalls }]);
    voiceClients.add(res);
    req.on('close', () => voiceClients.delete(res));
    return;
  }
  if (path === '/api/bridge/events') return json({ events: [], next: 0 });
  if (path.startsWith('/api/bridge/leases/')) return json({ granted: true, holder: JSON.parse(body || '{}').holder ?? '' });
  if (path.startsWith('/api/bridge/connectors/')) {
    const { command } = JSON.parse(body || '{}');
    return json({ ok: true, result: { ok: true, data: command === 'phone.status' ? { connected: true } : command === 'settings.get' ? { value: '' } : {} } });
  }
  if (path === '/api/bridge/flows') return json({ flows: [] });
  if (path === '/api/plugins') return json({ plugins: [{ id: 'aokie', state: 'running' }] });
  if (path.startsWith('/api/voice/calls/')) return json({ result: { ok: true, output: {} } });
  if (path === '/api/voice/callers') return json({});
  return json({ error: { message: 'not here' } }, 404);
});
await new Promise((r) => desktopServer.listen(0, '127.0.0.1', r));
const desktopUrl = `http://127.0.0.1:${desktopServer.address().port}`;
const voice = (event) => {
  for (const c of voiceClients) c.write(`data: ${JSON.stringify(event)}\n\n`);
};

// --- the app ----------------------------------------------------------------------
// (the sources as they are now: a file saved while this runs does not reload the page under a check)
const server = await createServer({ server: { port: Number(process.env.PORT ?? 0), host: '127.0.0.1', hmr: false, watch: null }, logLevel: 'error' });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
const browser = await puppeteer.launch({ executablePath, headless: true, args: ['--no-first-run'] });

let failures = 0;
/** Each check starts at the person's own conversation, nothing running or asked, the message box empty: one that failed does not fail the next. */
const check = async (page, name, fn) => {
  if (only && !only.some((w) => name.includes(w))) return;
  try {
    await ready(page);
    await fn();
    console.log(`ok   ${name}`);
  } catch (error) {
    failures++;
    console.log(`FAIL ${name}\n     ${String(error.message).split('\n').join('\n     ')}`);
  }
};
const expect = (c, m) => {
  if (!c) throw new Error(m);
};

/** A project of the person's, two people on the phone (one text not read), through the app's own storage. */
async function seed(page) {
  await page.goto(`${base}/tests/e2e/harness.html`);
  await page.evaluate(async (modelUrl, desktopUrl) => {
    const P = await import('/src/vfs/projects.ts');
    const S = await import('/src/sessions.ts');
    const ST = await import('/src/settings.ts');
    const now = Date.now();
    const meta = await P.createProject('Shop');
    const project = await P.OpenProject.open(meta);
    project.vfs.writeFile('/notes.md', '# Notes\n', { parents: true });
    await project.flush();
    await project.saveChat([{ role: 'user', text: 'An earlier message.' }, { role: 'assistant', text: 'An earlier reply.', calls: [] }]);
    const garden = await P.OpenProject.open(await P.createProject('Garden'));
    garden.vfs.writeFile('/index.html', '<!doctype html><title>Garden</title><input id="plant" placeholder="Plant">', { parents: true });
    await garden.flush();
    await garden.saveChat([{ role: 'user', text: 'About the garden.' }, { role: 'assistant', text: 'A garden reply.', calls: [] }]);
    const desk = await P.OpenProject.openFrontDesk();
    await desk.saveChat([]);
    const text = (title, number, body) => ({ role: 'user', text: S.textMessage(title, number, body) });
    const sessions = [
      { info: { id: 'sms-61491570006', kind: 'sms', key: '+61491570006', title: 'Liam', lastAt: now - 60_000, unread: 2 }, turns: [text('Liam', '+61491570006', 'Can you come on Tuesday?')] },
      { info: { id: 'sms-61400111222', kind: 'sms', key: '+61400111222', title: 'Priya Shah', lastAt: now - 3_600_000, unread: 0 }, turns: [text('Priya Shah', '+61400111222', 'Do you do hedges?')] },
    ];
    await desk.saveSessions(sessions.map((s) => s.info));
    for (const s of sessions) await desk.saveSessionChat(s.info.id, s.turns);
    await ST.saveProviders([{ id: 'mock', type: 'local', serverKind: 'other', name: 'Mock', baseUrl: modelUrl, modelId: 'mock-model', apiKey: '' }], 'mock');
    await ST.saveMessages({ ...ST.DEFAULT_MESSAGE_SETTINGS, calls: true });
    await ST.saveDesktop({ origin: desktopUrl, token: 'test' });
    await ST.saveLastProject(meta.id);
  }, modelUrl, desktopUrl);
}
async function open(context, viewport) {
  const page = await context.newPage();
  page.on('pageerror', (e) => console.log('  [pageerror]', e.message));
  page.on('dialog', (d) => d.accept());
  await page.setViewport(viewport);
  await seed(page);
  await page.evaluateOnNewDocument((origin, theme) => {
    window.__OAIY_DESKTOP__ = { origin, token: 'test' };
    window.__OAIY_THEME__ = theme;
  }, desktopUrl, THEME);
  await page.goto(base);
  await page.waitForFunction(() => /2 others/.test(document.querySelector('.chat .combo-button')?.textContent ?? ''), { timeout: 60_000 });
  await wait(600);
  return page;
}
const log = (page) => page.$eval('.chat-log', (e) => e.textContent);
const logHas = (page, words, timeout = 20_000) => page.waitForFunction((w) => document.querySelector('.chat-log').textContent.includes(w), { timeout }, words).catch(async () => {
  throw new Error(`the chat never said "${words}":\n${(await log(page)).slice(-700)}`);
});
const idle = (page) => page.waitForFunction(() => !document.querySelector('.chat').classList.contains('busy'), { timeout: 20_000 });
const logLacks = async (page, words) => expect(!(await log(page)).includes(words), `the chat says "${words}"`);
async function send(page, text) {
  await page.click('.chat-input');
  await page.keyboard.type(text);
  await page.keyboard.press('Enter');
}
/** Press the last button in the log that says `label`. */
async function press(page, label) {
  const found = await page.evaluate((label) => {
    const button = [...document.querySelectorAll('.chat button')].filter((b) => b.textContent.trim() === label && b.checkVisibility()).at(-1);
    button?.click();
    return !!button;
  }, label);
  expect(found, `no "${label}" button`);
}
async function show(page, name) {
  await page.evaluate(() => {
    const button = document.querySelector('.chat .combo-button');
    if (button.getAttribute('aria-expanded') !== 'true') button.click();
  });
  await wait(150);
  const found = await page.evaluate((name) => {
    const option = [...document.querySelectorAll('.chat .combo-option')].find((o) => o.querySelector('.combo-name')?.textContent === name);
    option?.click();
    return !!option;
  }, name);
  expect(found, `no conversation called ${name}`);
  await wait(400);
}
/** Another of the person's projects opened, from the menu at the top. */
async function openProject(page, name) {
  const id = await page.evaluate((name) => [...document.querySelectorAll('.project-select option')].find((o) => o.textContent === name)?.value, name);
  expect(id, `no project called ${name}`);
  await page.select('.project-select', id);
  await page.waitForFunction((name) => document.title.includes(name), { timeout: 10_000 }, name);
  await wait(400);
}
async function ready(page) {
  if (liveCalls.length) {
    voice({ type: 'call.ended', callId: liveCalls[0] });
    liveCalls = [];
    await wait(400);
  }
  held.splice(0).forEach((release) => release());
  await page.evaluate(() => {
    for (const d of document.querySelectorAll('dialog[open]')) [...d.querySelectorAll('button')].find((b) => b.textContent === 'Cancel')?.click();
    document.querySelector('nav.tabs [data-view="agent"]').click();
    const box = document.querySelector('.chat-input');
    box.value = '';
    box.dispatchEvent(new Event('input'));
    document.querySelector('.send-button[data-mode="stop"]')?.click();
  });
  await idle(page);
  if (!(await page.$eval('.chat .convo-name', (e) => e.textContent)).startsWith('Shop')) await show(page, 'Shop');
}
const files = (page, path) => page.evaluate((p) => [...document.querySelectorAll('.tree-row')].some((r) => r.getAttribute('title') === p), path);
/** A file opened from the tree and typed into, as the person does. */
async function typeInto(page, path, words) {
  await page.evaluate((p) => [...document.querySelectorAll('.tree-row')].find((r) => r.getAttribute('title') === p)?.click(), path);
  await page.waitForFunction((p) => document.querySelector('.editor-title')?.textContent === p, { timeout: 10_000 }, path);
  await page.click('.cm-content');
  await page.keyboard.down('Control');
  await page.keyboard.press('End');
  await page.keyboard.up('Control');
  await page.keyboard.type(words);
}
const editorText = (page) => page.$eval('.cm-content', (e) => e.innerText);

try {
  const context = await browser.createBrowserContext();
  const page = await open(context, { width: 1440, height: 900 });

  await check(page, 'a call that rings while the person types in the editor is offered, not put under their keys', async () => {
    await typeInto(page, '/notes.md', 'half a wo');
    liveCalls = ['live-1'];
    voice({ type: 'call.started', callId: 'live-1', from: '+61491570006', name: 'Liam', greeting: 'Hi, how can I help?' });
    await wait(1200);
    await page.keyboard.type('rd');
    const state = await page.evaluate(() => ({ editor: document.activeElement?.closest('.cm-content') !== null, title: document.querySelector('.editor-title')?.textContent, box: document.querySelector('.chat-input').value, shown: document.querySelector('.chat .convo-name')?.textContent }));
    expect(state.editor && state.title === '/notes.md' && state.box === '' && state.shown === 'Shop', JSON.stringify(state));
    expect((await editorText(page)).includes('half a word'), await editorText(page));
    await press(page, 'Show the call');
    await page.waitForFunction(() => !document.querySelector('.call-live').hidden, { timeout: 5_000 });
    voice({ type: 'call.ended', callId: 'live-1' });
    liveCalls = [];
    await wait(600);
    await show(page, 'Shop');
  });

  await check(page, 'a call that rings while the person types in the page they are previewing is offered, and their words stay', async () => {
    await openProject(page, 'Garden');
    await page.waitForFunction(() => document.querySelector('#pane-preview iframe')?.checkVisibility(), { timeout: 10_000 });
    await wait(800);
    const frame = await page.evaluate(() => {
      const r = document.querySelector('#pane-preview iframe').getBoundingClientRect();
      return { x: r.x, y: r.y };
    });
    await page.mouse.click(frame.x + 60, frame.y + 18);
    await page.keyboard.type('tom');
    liveCalls = ['live-3'];
    voice({ type: 'call.started', callId: 'live-3', from: '+61491570006', name: 'Liam', greeting: 'Hi, how can I help?' });
    await wait(1200);
    await page.keyboard.type('ato');
    await look(page, 'call-while-previewing');
    const words = await Promise.all(page.frames().map((f) => f.evaluate(() => document.querySelector('#plant')?.value).catch(() => null)));
    const shown = await page.$eval('.chat .convo-name', (e) => e.textContent);
    await openProject(page, 'Shop').catch(() => {});
    expect(words.includes('tomato') && shown === 'Garden', JSON.stringify({ words, shown }));
  });

  await check(page, 'a call that rings while the page is idle shows itself, and leaves the focus where it was', async () => {
    await page.evaluate(() => document.activeElement?.blur());
    liveCalls = ['live-2'];
    voice({ type: 'call.started', callId: 'live-2', from: '+61491570006', name: 'Liam', greeting: 'Hi, how can I help?' });
    await page.waitForFunction(() => !document.querySelector('.call-live').hidden, { timeout: 5_000 });
    expect(await page.evaluate(() => document.activeElement === document.body), 'the message box took the focus');
    voice({ type: 'call.ended', callId: 'live-2' });
    liveCalls = [];
    await wait(600);
    await show(page, 'Shop');
  });

  await check(page, 'what the agent says before a tool call has its Copy button, and is read out once', async () => {
    await page.evaluate(() => {
      window.__said = [];
      const region = document.querySelector('.chat > .sr-only[aria-atomic]');
      new MutationObserver(() => region.textContent && window.__said.push(region.textContent)).observe(region, { childList: true, characterData: true, subtree: true });
    });
    await send(page, 'TRY change the files');
    await logHas(page, 'Both files are changed.');
    await idle(page);
    const first = await page.evaluate(() => [...document.querySelectorAll('.msg.assistant')].filter((m) => m.textContent.includes('I will add one file')).map((m) => !!m.querySelector('.msg-actions button')));
    expect(first.join() === 'true', `Copy on the first words: ${first}`);
    const said = await page.evaluate(() => window.__said.filter((s) => s.includes('I will add one file')).length);
    expect(said === 1, `read out ${said} times`);
  });

  await check(page, 'a link to a file in a reply opens the file', async () => {
    await page.evaluate(() => [...document.querySelectorAll('.msg.assistant button')].find((b) => b.textContent === 'the new page')?.click());
    await page.waitForFunction(() => document.querySelector('.editor-title')?.textContent === '/new.md', { timeout: 5_000 }).catch(() => {
      throw new Error('new.md did not open');
    });
  });

  await check(page, 'the changes card is still there, with its Revert, after another conversation was shown', async () => {
    await show(page, 'Priya Shah');
    await show(page, 'Shop');
    const card = await page.evaluate(() => ({ cards: document.querySelectorAll('.deliverables-card').length, revert: !!document.querySelector('.deliverables-revert') }));
    expect(card.cards === 1 && card.revert, JSON.stringify(card));
  });

  await check(page, 'Revert asks first when the person has edited a file since, and Cancel keeps their words', async () => {
    await typeInto(page, '/new.md', 'and mine');
    await page.click('.deliverables-revert');
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 }).catch(() => {
      throw new Error('it did not ask');
    });
    const asked = await page.$eval('dialog.modal', (d) => d.textContent);
    await look(page, 'revert-asks');
    expect(asked.includes('/new.md') && !asked.includes('/notes.md'), asked);
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Cancel').click());
    await wait(200);
    expect((await editorText(page)).includes('and mine') && (await files(page, '/new.md')), 'the edit is gone');
    // (typed as a command, it asks the same)
    await send(page, '/undo');
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 });
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Revert').click());
    await wait(500);
    expect(!(await files(page, '/new.md')), 'new.md is still there');
  });

  await check(page, 'a revert of files nobody touched since is done at once, and can be put back', async () => {
    await send(page, 'TRY change them again');
    await wait(300);
    await idle(page);
    await page.evaluate(() => [...document.querySelectorAll('.deliverables-revert')].at(-1).click());
    await wait(500);
    expect(!(await page.$('dialog.modal[open]')) && !(await files(page, '/new.md')), 'not reverted at once');
    await look(page, 'reverted');
    await press(page, 'Put the changes back');
    await wait(400);
    expect(await files(page, '/new.md'), 'new.md did not come back');
  });

  await check(page, 'Revert asks first about what the person typed into a file while the agent still worked', async () => {
    await send(page, 'TRY slowly');
    await page.waitForFunction(() => [...document.querySelectorAll('.tree-row')].some((r) => r.getAttribute('title') === '/slow.md'), { timeout: 20_000 });
    for (let i = 0; i < 100 && !held.length; i++) await wait(100);
    await typeInto(page, '/slow.md', 'and mine');
    await page.waitForFunction(() => document.querySelector('.editor-state')?.textContent === 'Saved', { timeout: 5_000 });
    held.splice(0).forEach((release) => release());
    await idle(page);
    await page.evaluate(() => [...document.querySelectorAll('.deliverables-revert:not(:disabled)')].at(-1).click());
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 }).catch(async () => {
      throw new Error(`it did not ask: ${(await log(page)).slice(-300)}`);
    });
    expect((await page.$eval('dialog.modal', (d) => d.textContent)).includes('/slow.md'), 'slow.md is not named');
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Cancel').click());
    expect(await files(page, '/slow.md'), 'slow.md is gone');
  });

  await check(page, 'Revert asks first about a file the person attached while the agent worked', async () => {
    held.length = 0;
    await send(page, 'TRY slowly');
    for (let i = 0; i < 100 && !held.length; i++) await wait(100);
    await page.evaluate(() => {
      const list = new DataTransfer();
      list.items.add(new File(['the list of plants\n'], 'plants.txt', { type: 'text/plain' }));
      const picker = document.querySelector('.chat .hidden-file-input');
      picker.files = list.files;
      picker.dispatchEvent(new Event('change'));
    });
    await send(page, 'and use this list');
    await page.waitForFunction(() => /and use this list/.test(document.querySelector('.chat-log').textContent), { timeout: 10_000 });
    // (the run reads it at its next step, and ends)
    for (let i = 0; i < 40 && (held.length || i < 10); i++) {
      held.splice(0).forEach((release) => release());
      await wait(100);
    }
    await idle(page);
    await page.evaluate(() => [...document.querySelectorAll('.deliverables-revert:not(:disabled)')].at(-1).click());
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 }).catch(async () => {
      throw new Error(`it did not ask: ${(await log(page)).slice(-300)}`);
    });
    expect((await page.$eval('dialog.modal', (d) => d.textContent)).includes('plants.txt'), 'the attached file is not named');
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Cancel').click());
  });

  await check(page, '/new can be taken back, and what comes back is kept', async () => {
    await send(page, '/new');
    await wait(400);
    await logLacks(page, 'An earlier reply.');
    await press(page, 'Bring it back');
    await logHas(page, 'An earlier reply.');
    await wait(500);
    const saved = await page.evaluate(async () => {
      const P = await import('/src/vfs/projects.ts');
      const meta = (await P.listProjects()).find((m) => m.name === 'Shop');
      return JSON.stringify(await (await P.OpenProject.open(meta)).loadChat());
    });
    expect(saved.includes('An earlier reply.'), 'it was not saved');
  });

  await check(page, '/new can still be taken back after another project was open', async () => {
    await send(page, '/new');
    await wait(400);
    await logLacks(page, 'An earlier reply.');
    await openProject(page, 'Garden');
    await logHas(page, 'A garden reply.');
    await logLacks(page, 'Bring it back');
    await openProject(page, 'Shop');
    await press(page, 'Bring it back');
    await logHas(page, 'An earlier reply.');
  });

  await check(page, 'a revert can still be put back after another project was open, though not over a file written since', async () => {
    await send(page, 'TRY third turn');
    await logHas(page, 'Third is written.');
    await idle(page);
    await page.evaluate(() => [...document.querySelectorAll('.deliverables-revert:not(:disabled)')].at(-1).click());
    await wait(500);
    expect(!(await files(page, '/third.md')), 'not reverted');
    await openProject(page, 'Garden');
    await logLacks(page, 'Put the changes back');
    await openProject(page, 'Shop');
    await typeInto(page, '/notes.md', 'mine again');
    await press(page, 'Put the changes back');
    await logHas(page, 'Nothing was changed: /notes.md was edited since');
    expect((await editorText(page)).includes('mine again') && !(await files(page, '/third.md')), 'it wrote over the edit');
    for (let i = 0; i < 'mine again'.length; i++) await page.keyboard.press('Backspace');
    await press(page, 'Put the changes back');
    await wait(400);
    expect(await files(page, '/third.md'), 'third.md did not come back');
  });

  await check(page, '/new can still be taken back after more was said and another conversation was shown', async () => {
    await send(page, '/new');
    await wait(400);
    await send(page, 'Say something new');
    await logHas(page, 'Hello.');
    await idle(page);
    await show(page, 'Priya Shah');
    await show(page, 'Shop');
    await press(page, 'Bring it back');
    await logHas(page, 'An earlier reply.');
    const all = await log(page);
    expect(all.indexOf('An earlier reply.') < all.indexOf('Say something new'), 'the new words are not after the old ones');
  });

  await check(page, '/new typed as a run still saves does not empty the conversation shown meanwhile', async () => {
    const slowly = (ms) => page.evaluate(async (ms) => {
      const { OpenProject } = await import('/src/vfs/projects.ts');
      const save = (window.__save ??= OpenProject.prototype.saveChat);
      OpenProject.prototype.saveChat = ms ? async function (...turns) {
        await new Promise((r) => setTimeout(r, ms));
        return save.apply(this, turns);
      } : save;
    }, ms);
    await slowly(1500);
    try {
      await send(page, 'TRY one more thing');
      await page.waitForFunction(() => document.querySelector('.send-button').dataset.mode === 'send' && /one more thing[^]*Done/.test(document.querySelector('.chat-log').textContent), { timeout: 20_000 });
      await send(page, '/new');
      await show(page, 'Priya Shah');
      await logHas(page, 'Do you do hedges?');
      await wait(3500);
      expect((await log(page)).includes('Do you do hedges?'), 'the conversation shown was emptied');
      await show(page, 'Shop');
      await logHas(page, 'An earlier reply.');
      // (an /undo typed then is done once it has saved, not refused)
      await send(page, 'TRY melon turn');
      await page.waitForFunction(() => document.querySelector('.send-button').dataset.mode === 'send' && /Melon is written/.test(document.querySelector('.chat-log').textContent), { timeout: 20_000 });
      expect(await files(page, '/melon.md'), 'melon.md is not there');
      await send(page, '/undo');
      await wait(3500);
      expect(!(await files(page, '/melon.md')), `/undo did nothing: ${(await log(page)).slice(-200)}`);
      // (and cleared while its save is slow, another shown before that is done: it can still come back)
      await send(page, '/new');
      await show(page, 'Priya Shah');
      await wait(2000);
      await show(page, 'Shop');
      await press(page, 'Bring it back');
      await logHas(page, 'An earlier reply.');
    } finally {
      await slowly(0);
      await wait(1600);
    }
  });

  await check(page, 'Plan Mode turned on after /new stays on when the conversation is brought back', async () => {
    await send(page, '/new');
    await wait(400);
    await send(page, '/plan on');
    await press(page, 'Bring it back');
    await logHas(page, 'An earlier reply.');
    const on = await page.$eval('.plan-pill', (b) => b.getAttribute('aria-pressed') === 'true');
    await send(page, '/plan off');
    expect(on, 'Plan Mode went off by itself');
  });

  await check(page, '/undo after Put the changes back takes those changes away again, not the turn before', async () => {
    await send(page, 'TRY first turn');
    await logHas(page, 'First is written.');
    await idle(page);
    await send(page, 'TRY second turn');
    await logHas(page, 'Second is written.');
    await idle(page);
    await send(page, '/undo');
    await wait(400);
    expect(!(await files(page, '/second.md')) && (await files(page, '/first.md')), 'the second turn was not undone');
    await press(page, 'Put the changes back');
    await wait(400);
    expect(await files(page, '/second.md'), 'second.md did not come back');
    await send(page, '/undo');
    await wait(400);
    expect(await files(page, '/first.md'), 'the turn before was undone');
    expect(!(await files(page, '/second.md')), 'second.md is still there');
  });

  await check(page, 'two turns undone can both be put back after another conversation was shown, and undone again after more was said', async () => {
    const there = async () => (await Promise.all(['plum', 'pear', 'apple'].map((n) => files(page, `/${n}.md`)))).join();
    for (const which of ['plum', 'pear', 'apple']) {
      await send(page, `TRY ${which} turn`);
      await logHas(page, `${which[0].toUpperCase()}${which.slice(1)} is written.`);
      await idle(page);
      await wait(300);
    }
    for (const _ of [1, 2]) {
      await send(page, '/undo');
      await wait(300);
    }
    expect((await there()) === 'true,false,false', `undone: ${await there()}`);
    await show(page, 'Priya Shah');
    await show(page, 'Shop');
    for (const _ of [1, 2]) {
      await press(page, 'Put the changes back');
      await wait(300);
    }
    expect((await there()) === 'true,true,true', `put back: ${await there()}`);
    await send(page, 'Say something else');
    await wait(300);
    await idle(page);
    await wait(300);
    for (const _ of [1, 2]) {
      await send(page, '/undo');
      await wait(300);
    }
    expect((await there()) === 'true,false,false', `undone again, the turn before with them or not at all: ${await there()}`);
  });

  await check(page, 'what is asked about first is not offered back: the Clear button, and /clear in a phone conversation', async () => {
    await show(page, 'Priya Shah');
    await send(page, '/clear');
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 }).catch(() => {
      throw new Error('/clear did not ask in a phone conversation');
    });
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Cancel').click());
    await logHas(page, 'Do you do hedges?');
    await send(page, '/clear');
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 });
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Clear').click());
    await logHas(page, 'This conversation starts again.');
    await logLacks(page, 'Do you do hedges?');
    await logLacks(page, 'Bring it back');
  });

  await check(page, 'an answer typed in the message box answers the question', async () => {
    await page.evaluate(() => (window.__said.length = 0));
    await send(page, 'TRY ask one');
    await page.waitForSelector('.ask-card:not(.settled)', { timeout: 20_000 });
    await wait(300);
    const card = await page.evaluate(() => {
      const q = document.querySelector('.ask-card:not(.settled) .ask-q');
      return { role: q.getAttribute('role'), named: document.getElementById(q.getAttribute('aria-labelledby') ?? '')?.textContent, field: q.querySelector('input').getAttribute('aria-label'), box: document.querySelector('.chat-input').placeholder, said: window.__said.join(' | ') };
    });
    expect(card.role === 'group' && card.named === 'Which database?' && card.field?.includes('Which database?'), JSON.stringify(card));
    expect(/Which database\?/.test(card.said) && /One thing first/.test(card.said), `read out: ${card.said}`);
    expect(/Answer the question/.test(card.box), card.box);
    await look(page, 'question');
    await send(page, 'use MariaDB');
    await logHas(page, 'It heard use MariaDB.');
    await idle(page);
    expect(!/Answer the question/.test(await page.$eval('.chat-input', (e) => e.placeholder)), 'the box still asks for the answer');
  });

  await check(page, 'an answer that starts with a slash is an answer, not a command that is not known', async () => {
    await send(page, 'TRY ask one');
    await page.waitForSelector('.ask-card:not(.settled)', { timeout: 20_000 });
    await send(page, '/srv/shop.db');
    await logHas(page, 'It heard /srv/shop.db.');
    await logLacks(page, 'Unknown command');
  });

  await check(page, 'words that begin as a command nobody knows are not lost', async () => {
    await send(page, '/srv/shop is where the shop lives');
    await logHas(page, 'Unknown command /srv/shop');
    expect((await page.$eval('.chat-input', (e) => e.value)) === '/srv/shop is where the shop lives', `the box: "${await page.$eval('.chat-input', (e) => e.value)}"`);
    await page.$eval('.chat-input', (e) => { e.value = ''; e.dispatchEvent(new Event('input')); });
  });

  await check(page, 'with two questions, a message waits for the card and says so', async () => {
    await send(page, 'TRY ask two');
    await page.waitForSelector('.ask-card:not(.settled)', { timeout: 20_000 });
    await send(page, 'and keep it small');
    await logHas(page, 'once you have answered the questions above');
    await page.evaluate(() => {
      const card = document.querySelector('.ask-card:not(.settled)');
      card.querySelector('.ask-opt').click();
      card.querySelector('.ask-btn-primary').click();
    });
    await logHas(page, 'Both answered.');
    await idle(page);
  });

  await check(page, 'words typed while a plan waits ask for changes, never approve it', async () => {
    await send(page, '/plan on');
    await send(page, 'TRY plan it');
    await page.waitForSelector('.plan-review-card:not(.settled)', { timeout: 20_000 });
    await send(page, 'yes, but add a footer');
    await logHas(page, 'Revising: yes, but add a footer.');
    await idle(page);
    expect(await page.$eval('.plan-pill', (b) => b.getAttribute('aria-pressed') === 'true'), 'the plan was approved');
    await send(page, '/plan off');
  });

  await check(page, 'Stop while a question waits says it was stopped', async () => {
    await send(page, 'TRY ask one more');
    await page.waitForSelector('.ask-card:not(.settled)', { timeout: 20_000 });
    // (red under the pointer too, not the colour of Send)
    await page.hover('.send-button');
    await wait(300);
    const [red, , blue] = await page.$eval('.send-button', (b) => getComputedStyle(b).backgroundColor.match(/[\d.]+/g).map(Number));
    expect(red > blue, 'Stop looks like Send under the pointer');
    await page.click('.send-button');
    await idle(page);
    const note = await page.evaluate(() => [...document.querySelectorAll('.ask-settled-note')].at(-1)?.textContent);
    expect(note === 'Stopped before you answered.', note);
  });

  await check(page, 'Edit and resend sets a half-written message aside, and it can be put back', async () => {
    await page.click('.chat-input');
    await page.keyboard.type('a new request I was writing');
    await page.evaluate(() => [...document.querySelectorAll('.msg.user')].find((m) => m.textContent.includes('An earlier message.')).querySelector('[aria-label="Edit and resend message"]').click());
    expect((await page.$eval('.chat-input', (e) => e.value)) === 'An earlier message.', 'the message was not loaded');
    await look(page, 'set-aside');
    await press(page, 'Put it back');
    expect((await page.$eval('.chat-input', (e) => e.value)) === 'a new request I was writing', await page.$eval('.chat-input', (e) => e.value));
    await page.$eval('.chat-input', (e) => {
      e.value = '';
      e.dispatchEvent(new Event('input'));
    });
  });

  await check(page, 'the context use is shown once', async () => {
    const shown = await page.evaluate(() => [...document.querySelectorAll('.chat .context-meter, .chat .composer-stats *')].filter((e) => !e.childElementCount && e.checkVisibility() && /131k/.test(e.textContent)).length + (/131k/.test(document.querySelector('.context-meter').textContent) ? 1 : 0));
    const pills = await page.evaluate(() => /131k|Context/.test(document.querySelector('.composer-stats').textContent));
    expect(!pills && shown >= 1, JSON.stringify({ pills, shown }));
    // (and on one line where the pane is at its narrowest)
    await page.setViewport({ width: 905, height: 900 });
    await wait(200);
    const lines = await page.$eval('.context-text', (e) => new Set([...e.getClientRects()].map((r) => r.top)).size + Math.round(e.getBoundingClientRect().height / parseFloat(getComputedStyle(e).fontSize) / 1.6) - 1);
    await page.setViewport({ width: 1440, height: 900 });
    expect(lines === 1, `the meter's words take ${lines} lines`);
  });

  await check(page, 'the Clear button asks, and then clears for good', async () => {
    await page.click('.chat-clear');
    await page.waitForSelector('dialog.modal[open]', { timeout: 3_000 });
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal button')].find((b) => b.textContent === 'Clear').click());
    await logHas(page, 'New conversation.');
    await logLacks(page, 'Bring it back');
  });

  await check(page, 'what is put back or brought back after the project was opened again is not taken for a newer turn', async () => {
    const cards = () => page.evaluate(() => [...document.querySelectorAll('.deliverables-card')].map((c) => `${/\w+\.md/.exec(c.textContent)?.[0]} ${!!c.querySelector('.deliverables-revert:not(:disabled)')}`).join());
    // (both conversations' undo points are numbered from the start)
    await send(page, 'TRY third turn');
    await logHas(page, 'Third is written.');
    await idle(page);
    await wait(300);
    await send(page, '/new');
    await wait(300);
    await send(page, 'TRY kiwi turn');
    await logHas(page, 'Kiwi is written.');
    await idle(page);
    await wait(300);
    await send(page, '/undo');
    await wait(300);
    await openProject(page, 'Garden');
    await openProject(page, 'Shop');
    await send(page, 'TRY change the files');
    await logHas(page, 'Both files are changed.');
    await idle(page);
    await wait(300);
    const before = await cards();
    await press(page, 'Put the changes back');
    await wait(300);
    expect(await files(page, '/kiwi.md'), 'kiwi.md did not come back');
    expect(before.endsWith('true') && (await cards()) === before, `the newer card: ${before}, then ${await cards()}`);
    await press(page, 'Bring it back');
    await logHas(page, 'Third is written.');
    expect((await cards()) === before, `the cards: ${before}, then ${await cards()}`);
  });
  await context.close();

  // --- on a phone ---
  const small = await browser.createBrowserContext();
  const phone = await open(small, { width: 390, height: 844, isMobile: true, hasTouch: true });
  expect(await phone.evaluate(() => matchMedia('(hover: none)').matches && matchMedia('(pointer: coarse)').matches), 'the phone is not a touch screen here');

  await check(phone, 'on a phone, the conversation list says which one is unread, beside its remove button', async () => {
    await phone.evaluate(() => document.querySelector('.chat .combo-button').click());
    await wait(200);
    const row = await phone.evaluate(() => {
      const option = [...document.querySelectorAll('.chat .combo-option')].find((o) => o.textContent.includes('Liam'));
      const badge = option.querySelector('.combo-badge');
      const remove = option.querySelector('.combo-remove');
      const a = badge.getBoundingClientRect();
      const b = remove.getBoundingClientRect();
      return { badge: getComputedStyle(badge).visibility, remove: getComputedStyle(remove).display, apart: a.right <= b.left || b.right <= a.left, inside: b.right <= option.getBoundingClientRect().right + 1 };
    });
    await look(phone, 'phone-list');
    expect(row.badge === 'visible' && row.remove !== 'none' && row.apart && row.inside, JSON.stringify(row));
    await phone.evaluate(() => document.querySelector('.chat .combo-button').click());
  });

  await check(phone, 'on a phone, choosing a conversation does not open the keyboard over it, and Enter starts a new line', async () => {
    await show(phone, 'Priya Shah');
    expect(await phone.evaluate(() => document.activeElement !== document.querySelector('.chat-input')), 'the message box took the focus');
    await show(phone, 'Shop');
    await phone.tap('.chat-input');
    await phone.keyboard.type('milk');
    await phone.keyboard.press('Enter');
    await phone.keyboard.type('bread');
    const box = await phone.evaluate(() => ({ value: document.querySelector('.chat-input').value, hint: document.querySelector('.composer-hint').textContent, key: document.querySelector('.chat-input').getAttribute('enterkeyhint') }));
    expect(box.value === 'milk\nbread' && !/Enter to send/.test(box.hint) && box.key === 'enter', JSON.stringify(box));
    await phone.tap('.send-button');
    await logHas(phone, 'milk');
    await idle(phone);
  });

  await check(phone, 'on a phone, the Agent tab says the agent finished or needs an answer while another tab is shown', async () => {
    const tab = () => phone.evaluate(() => ({ why: document.querySelector('nav.tabs [data-view="agent"]').dataset.attention ?? '', name: document.querySelector('nav.tabs [data-view="agent"]').getAttribute('aria-label') ?? '', title: document.title }));
    held.length = 0;
    await phone.tap('.chat-input');
    await phone.keyboard.type('TRY wait for me');
    await phone.tap('.send-button');
    for (let i = 0; i < 100 && !held.length; i++) await wait(100);
    await phone.tap('nav.tabs [data-view="files"]');
    await wait(200);
    expect((await tab()).why === '', JSON.stringify(await tab()));
    held.splice(0).forEach((release) => release());
    await phone.waitForFunction(() => document.querySelector('nav.tabs [data-view="agent"]').dataset.attention === 'done', { timeout: 10_000 }).catch(async () => {
      throw new Error(`nothing on the tab: ${JSON.stringify(await tab())}`);
    });
    expect((await tab()).title.startsWith('● ') && /finished/.test((await tab()).name), JSON.stringify(await tab()));
    await phone.tap('nav.tabs [data-view="agent"]');
    await wait(100);
    const after = await tab();
    expect(after.why === '' && !after.title.startsWith('●') && after.name === '', JSON.stringify(after));
    await phone.tap('.chat-input');
    await phone.keyboard.type('TRY ask one');
    // (sent, and another tab shown before the question can come)
    await phone.evaluate(() => {
      document.querySelector('.send-button').click();
      document.querySelector('nav.tabs [data-view="files"]').click();
    });
    await phone.waitForFunction(() => document.querySelector('nav.tabs [data-view="agent"]').dataset.attention === 'answer', { timeout: 10_000 }).catch(async () => {
      throw new Error(`a question waits, and the tab says: ${JSON.stringify(await tab())}`);
    });
    expect(/needs you/.test((await tab()).name), JSON.stringify(await tab()));
    await look(phone, 'phone-tab');
    await phone.tap('nav.tabs [data-view="agent"]');
    await wait(200);
    await look(phone, 'phone-question');
  });
  await small.close();
} finally {
  await browser.close();
  await server.close();
  model.close();
  desktopServer.close();
  desktopServer.closeAllConnections?.();
}
console.log(failures ? `\n${failures} failed` : '\nall passed');
process.exit(failures ? 1 : 0);
