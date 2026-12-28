// The README's pictures: the real pages of this checkout (the dashboard, the Agent, the flow editor), photographed on
// a made-up OAIY (oaiy.mjs) and laid together as the desktop lays them.
//   node tools/readme-shots/shots.mjs            (SCENES=demo,call… and THEMES=dark to pick; OUT=<dir> for another folder)
// Needs npm ci in app, platform/ui and platform/desktop, and ffmpeg for the moving one (demo).
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { madeUpOaiy } from './oaiy.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const REPO = resolve(HERE, '../..');
const OUT = resolve(process.env.OUT ?? join(REPO, 'docs/images/readme'));
const only = process.env.SCENES?.split(',');
const from = (part) => createRequire(join(REPO, part, 'package.json'));
const { chromium } = from('platform/ui')('playwright');
const SIZE = { width: 1440, height: 900 };
const WIDTH = 2000;
const NOW = new Date('2026-11-17T09:41:00');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
mkdirSync(OUT, { recursive: true });

/** A part's pages from its sources, on a port of its own. */
async function serve(part) {
  const { createServer } = await import(pathToFileURL(from(part).resolve('vite')).href.replace(/index\.cjs$/, 'dist/node/index.js'));
  process.chdir(join(REPO, part));
  const server = await createServer({ root: join(REPO, part), server: { port: 0, strictPort: false, host: '127.0.0.1', hmr: false, watch: null }, logLevel: 'error' });
  await server.listen();
  return { url: `http://127.0.0.1:${server.httpServer.address().port}`, close: () => server.close() };
}

const file = (name) => readFileSync(join(HERE, 'solar', name), 'utf8');
const ASK = 'Build me an interactive solar system I can explore. Make it beautiful.';
const PLAN = ['Set the page: the sky, the planets and a card of facts', 'Draw the planets on their orbits and set them moving', 'Pick a planet, and change the speed', 'Try it like a visitor would'];
const REPLY = 'Your solar system is ready. All eight planets are moving, and Saturn is picked to start.\n\n- **Pick a planet** along the bottom for its day, its year and its distance\n- **Speed** at the top stops time, or runs it four times faster\n\nThe distances are squeezed so that every orbit fits on the page.';
const step = (n, status) => ({ name: 'update_plan', input: { step: n, status } });
const write = (path) => ({ name: 'write_file', input: { path, content: file(path) } });
const BUILD = [
  { text: 'A sky, eight planets and a way to explore them. Here is the plan.', calls: [{ name: 'update_plan', input: { goal: 'An interactive solar system', items: PLAN.map((text, i) => ({ text, status: i ? 'pending' : 'active' })) } }] },
  { calls: [write('index.html'), write('styles.css'), write('planets.js')] },
  { calls: [step(1, 'done')] },
  { calls: [write('orrery.js')] },
  { calls: [step(2, 'done')] },
  { calls: [step(3, 'done')] },
  { calls: [{ name: 'page_check', input: { path: 'index.html' } }] },
  { calls: [step(4, 'done')] },
  { text: REPLY },
];
const textOf = (m) => (typeof m.content === 'string' ? m.content : (m.content ?? []).map((p) => p.text ?? '').join(''));
const pace = 26; // milliseconds a word
const LISTING = 'Sage Speckle Vase\n\nHand-thrown stoneware with a soft sage glaze that gives way to bare clay at the foot. No two are speckled the same.\n\n22 cm tall · Holds water · $68';

/** What the model says next: by the conversation it is in, and how far that has gone. */
function answer({ messages }) {
  const last = textOf(messages.findLast((m) => m.role === 'user') ?? { content: '' });
  const system = textOf(messages.find((m) => m.role === 'system') ?? { content: '' });
  if (/live phone call/.test(system)) {
    if (/Thursday/.test(last)) return { text: 'Thursday at nine is free. Shall I put you down for a hedge trim?' };
    if (/hedge/i.test(last)) return { text: 'Of course, Dave. Which day would suit you?' };
    if (messages.at(-1).role === 'tool' || /requestId/.test(last)) return { text: "Done. I've asked for Thursday at nine, and the team will text you to confirm." };
    if (/Yes please/.test(last)) return { calls: [{ name: 'request_appointment', input: { callerName: 'Dave', service: 'Hedge trimming', date: '2026-11-19', time: '09:00', agreementPhrase: 'Yes please, that would be great' } }] };
    return { text: '' };
  }
  if (/shop listing/.test(system)) return { text: LISTING };
  const at = messages.findLastIndex((m) => m.role === 'user' && /solar system/.test(textOf(m)));
  const taken = messages.slice(at + 1).filter((m) => m.role === 'assistant').length;
  return { ...(BUILD[taken] ?? { text: 'Done.' }), pace };
}

const sites = {};
const site = async (part) => (sites[part] ??= await serve(part)).url;
const pictures = {};
const oaiy = await madeUpOaiy({
  now: NOW,
  answer,
  flows: { listing: { name: 'Photo to shop listing', nodes: [], edges: [] } },
  engineServices: [
    { id: `engine:llm:Qwen3.8-Flash-Next`, kind: 'llm', model: 'Qwen3.8-Flash-Next', default: true, group: 'engine', name: 'OAIY engine · LLM · Qwen3.8-Flash-Next', nodeTypes: ['ai_llm', 'service_call'], endpoint: '/api/ai/providers/oaiy-engine/v1/chat/completions', method: 'POST', apiFormat: 'openai', responseType: 'json', responsePath: 'choices.0.message.content' },
    { id: 'engine:background:birefnet', kind: 'background', model: 'birefnet', default: true, group: 'engine', name: 'OAIY engine · Background removal · birefnet', nodeTypes: ['background_removal', 'service_call'], endpoint: '/api/ai/engine/gateway/v1/images/background_removal', method: 'POST', bodyTemplate: '{"image": {{image}}, "response_format": "b64_json"}', responseType: 'json', responsePath: 'data.0.b64_json', output: 'image', outputFormat: 'png', inputs: [{ id: 'image', name: 'Picture', type: 'image' }] },
  ],
  media: (url) => (url.endsWith('/background_removal') ? { wait: 400, json: { data: [{ b64_json: pictures.cut.split(',')[1] }] } } : null),
});
const browser = await chromium.launch({ args: ['--disable-gpu', '--enable-unsafe-swiftshader', '--mute-audio', '--force-color-profile=srgb'] });

/** A page that reaches only this script's own servers: a real OAIY may be running on this computer. */
async function open(size, theme, scale = 2) {
  const context = await browser.newContext({ viewport: size, deviceScaleFactor: scale, colorScheme: theme, serviceWorkers: 'block', reducedMotion: 'no-preference' });
  const ours = () => new Set([oaiy.desktopUrl, oaiy.modelUrl, oaiy.studioUrl, ...Object.values(sites).map((s) => s.url)]);
  await context.route(/^https?:/, (route) => {
    const url = new URL(route.request().url());
    if (url.origin === 'http://127.0.0.1:17972') return route.continue({ url: oaiy.desktopUrl + url.pathname + url.search });
    return ours().has(url.origin) ? route.continue() : route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(12_000);
  page.on('pageerror', (e) => console.log('  [page error]', e.message.slice(0, 200)));
  await page.clock.setSystemTime(NOW);
  return page;
}

/** The dashboard on one of its pages, and the box a page in a webview of its own is laid over. */
async function dashboard(view, theme) {
  const page = await open(SIZE, theme);
  await page.addInitScript((t) => { localStorage.setItem('oaiy-theme', t); localStorage.setItem('oaiy_theme', t); }, theme);
  await page.goto(await site('platform/desktop'));
  await page.locator('.sidebar button', { has: page.locator(`span:text-is("${view}")`) }).first().click();
  await wait(900);
  const box = await page.locator('.embedded-page').boundingBox().catch(() => null);
  return { page, box };
}

/** The Agent's page the size of that box, with its project seeded through the app's own storage. */
async function agent(box, theme, seed, scale) {
  const base = await site('app');
  const page = await open({ width: Math.round(box.width), height: Math.round(box.height) }, theme, scale);
  await page.goto(`${base}/tests/e2e/harness.html`);
  await page.evaluate(`(async (given) => { given.settings = ${SETTINGS}; await (${seed})(given); })(${JSON.stringify({ modelUrl: oaiy.modelUrl, desktopUrl: oaiy.desktopUrl, model: oaiy.model, now: NOW.getTime() })})`);
  await page.addInitScript(([origin, t]) => {
    window.__OAIY_DESKTOP__ = { origin, token: 'demo' };
    window.__OAIY_THEME__ = t;
  }, [oaiy.desktopUrl, theme]);
  await page.goto(base);
  await page.waitForSelector('.chat-input', { timeout: 60_000 });
  await wait(1200);
  return page;
}

/** One picture: `inner` laid over the dashboard's box, with a window's corners, as WebP. */
async function save(name, theme, outer, box, inner) {
  const page = await open(SIZE, theme);
  const src = (png) => `data:image/png;base64,${png.toString('base64')}`;
  await page.setContent(`<style>*{margin:0}body{background:transparent}main{position:relative;width:${SIZE.width}px;height:${SIZE.height}px;border-radius:14px;overflow:hidden}
    main::after{content:"";position:absolute;inset:0;border-radius:14px;box-shadow:inset 0 0 0 1px ${theme === 'dark' ? 'rgba(255,255,255,.16)' : 'rgba(20,20,40,.16)'}}img{position:absolute}</style>
    <main><img src="${src(outer)}" style="inset:0;width:100%">${inner ? `<img src="${src(inner)}" style="left:${box.x}px;top:${box.y}px;width:${box.width}px">` : ''}</main>`);
  const png = src(await page.locator('main').screenshot({ omitBackground: true }));
  // (Chrome writes the WebP: no other program is needed for it)
  const webp = await page.evaluate(async ([png, width]) => {
    const image = new Image();
    image.src = png;
    await image.decode();
    const canvas = Object.assign(document.createElement('canvas'), { width, height: Math.round((width * image.height) / image.width) });
    const ink = canvas.getContext('2d');
    ink.imageSmoothingQuality = 'high';
    ink.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/webp', 0.9).split(',')[1];
  }, [png, WIDTH]);
  await page.context().close();
  const out = join(OUT, `${name}-${theme}.webp`);
  writeFileSync(out, Buffer.from(webp, 'base64'));
  console.log(`${out}  ${Math.round(readFileSync(out).length / 1024)} KB`);
}

/** The settings every made-up Agent has, and the project it opens on. */
const SETTINGS = `async ({ modelUrl, desktopUrl, model }, project) => {
  const ST = await import('/src/settings.ts');
  await ST.saveProviders([{ id: 'demo', type: 'local', serverKind: 'other', name: 'OAIY', baseUrl: modelUrl, modelId: model, apiKey: '' }], 'demo');
  await ST.saveMessages({ ...ST.DEFAULT_MESSAGE_SETTINGS, calls: true });
  await ST.saveDesktop({ origin: desktopUrl, token: 'demo' });
  await ST.saveLastProject(project);
}`;
const seedSolar = async (given) => {
  const P = await import('/src/vfs/projects.ts');
  const meta = await P.createProject('Solar system');
  await (await P.OpenProject.open(meta)).flush();
  await given.settings(given, meta.id);
};
const seedDesk = async (given) => {
  const P = await import('/src/vfs/projects.ts');
  const S = await import('/src/sessions.ts');
  const desk = await P.OpenProject.openFrontDesk();
  const files = {
    '/brief.md': '# How to answer\n\nYou answer the phone for **Greenline Gardens**, in the inner west.\n\n- Be warm and brief, like a person at the front desk.\n- Quote prices as "from". The team confirms them on site.\n- Offer the next free time, then ask if it suits.\n- Book as a request. We confirm every booking by text.\n\n## Prices\n\n| Service | From |\n|---|---:|\n| Lawn mowing | $45 |\n| Hedge trimming | $60 |\n| Garden quote | free |\n',
    '/knowledge/services.md': '# Services\n\n- Lawn mowing, from $45\n- Hedge trimming, from $60\n',
    '/knowledge/areas.md': '# Areas we cover\n\nThe inner west and the north shore.\n',
    '/knowledge/common-questions.md': '# Common questions\n\n**Do you take green waste?** Yes, at no charge.\n',
    '/uploads/price-list.md': '# Price list\n',
  };
  for (const [path, text] of Object.entries(files)) desk.vfs.writeFile(path, text, { parents: true });
  await desk.flush();
  await desk.saveChat([]);
  await desk.saveCallers([['+61491570006', 'Dave Wilson', ['Two hedges at the front']], ['+61491570156', 'Liam Carter', []], ['+61491570157', 'Priya Shah', []]].map(([number, name, facts]) => ({ number, name, facts, updatedAt: given.now })));
  const chats = [['+61491570156', 'Liam Carter', 'Hi! Can they do the edges too?', 40], ['+61491570157', 'Priya Shah', 'Thanks, see you on Wednesday', 190]];
  await desk.saveSessions(chats.map(([number, name, , ago], i) => ({ id: `sms-${number.slice(1)}`, kind: 'sms', key: number, title: name, lastAt: given.now - ago * 60_000, unread: i ? 0 : 1 })));
  for (const [number, name, text] of chats) await desk.saveSessionChat(`sms-${number.slice(1)}`, [{ role: 'user', text: S.textMessage(name, number, text) }]);
  await given.settings(given, 'front-desk');
};

const FLOW = () => ({
  name: 'Photo to shop listing',
  nodes: [
    { id: 'photo', type: 'input_file', position: { x: 0, y: 0 }, data: { label: 'Photo', fileName: 'vase.jpg', fileType: 'image', fileContent: pictures.whole } },
    { id: 'cut', type: 'background_removal', position: { x: 330, y: 0 }, data: { service: 'engine:background:birefnet' } },
    { id: 'view', type: 'image_view', position: { x: 680, y: 0 }, data: { label: 'Ready for the shop' } },
    { id: 'notes', type: 'input_text', position: { x: 0, y: 330 }, data: { label: 'Notes', value: 'Hand-thrown stoneware vase, sage glaze, 22 cm, $68' } },
    { id: 'write', type: 'ai_llm', position: { x: 330, y: 300 }, data: { service: 'engine:llm:Qwen3.8-Flash-Next', systemPrompt: 'Write a short shop listing from the photo and the notes.' } },
    { id: 'listing', type: 'output', position: { x: 680, y: 400 }, data: { label: 'Listing' } },
  ],
  edges: [
    ['photo', 'content', 'cut', 'image'], ['cut', 'image', 'view', 'image'], ['notes', 'text', 'write', 'prompt'],
    ['photo', 'content', 'write', 'image'], ['write', 'response', 'listing', 'result'],
  ].map(([source, sourceHandle, target, targetHandle], i) => ({ id: `e${i}`, source, sourceHandle, target, targetHandle })),
});

/** Frames of `page` while `act` runs, each with when it was taken. */
async function film(page, act) {
  const frames = [];
  let on = true;
  const began = Date.now();
  const camera = (async () => {
    while (on) {
      const at = Date.now();
      frames.push({ at: at - began, png: await page.screenshot() });
      await wait(Math.max(0, 90 - (Date.now() - at)));
    }
  })();
  await act();
  on = false;
  await camera;
  return { frames, long: Date.now() - began };
}

const scenes = {
  // The hero, moving: the request typed, the plan worked through, the page used.
  async demo(theme) {
    const shell = await dashboard('Agent', theme);
    const page = await agent(shell.box, theme, seedSolar, 1);
    await page.locator('.center-tabs button', { hasText: 'Preview' }).click();
    await page.locator('.files-toggle').click();
    await page.locator('.term-toggle').click();
    await wait(600);
    await page.locator('.chat-input').click();
    const { frames, long } = await film(page, async () => {
      await wait(400);
      for (const word of ASK.split(/(?<= )/)) {
        await page.keyboard.insertText(word);
        await wait(40);
      }
      await wait(500);
      await page.keyboard.press('Enter');
      await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('squeezed'), null, { timeout: 60_000 });
      await wait(1600);
      const made = page.frameLocator('iframe[src*="webpage"]');
      await made.getByRole('button', { name: 'Jupiter' }).click();
      await wait(1500);
      await made.getByRole('button', { name: 'Neptune' }).click();
      await wait(2200);
    });
    const temp = mkdtempSync(join(tmpdir(), 'oaiy-demo-'));
    writeFileSync(join(temp, 'shell.png'), await shell.page.screenshot());
    const mask = await open(SIZE, theme, 1);
    await mask.setContent('<style>body{margin:0;background:#000}div{height:100vh;border-radius:14px;background:#fff}</style><div></div>');
    writeFileSync(join(temp, 'mask.png'), await mask.screenshot());
    const list = frames.map(({ at, png }, i) => {
      writeFileSync(join(temp, `${i}.png`), png);
      return `file '${i}.png'\nduration ${(((frames[i + 1]?.at ?? long) - at) / 1000).toFixed(3)}`;
    });
    writeFileSync(join(temp, 'frames.txt'), `${list.join('\n')}\n`);
    const out = join(OUT, `demo-${theme}.webp`);
    const { x, y } = shell.box;
    execFileSync('ffmpeg', ['-v', 'error', '-y', '-loop', '1', '-i', 'shell.png', '-f', 'concat', '-i', 'frames.txt', '-loop', '1', '-i', 'mask.png', '-filter_complex',
      `[0]scale=${SIZE.width}:-1:flags=lanczos[w];[w][1]overlay=${Math.round(x)}:${Math.round(y)}:shortest=1,fps=9[f];[2]format=gray[m];[f][m]alphamerge=shortest=1,scale=1200:-1:flags=lanczos`,
      '-t', (long / 1000).toFixed(2), '-c:v', 'libwebp_anim', '-quality', '72', '-compression_level', '5', '-loop', '0', out], { cwd: temp });
    rmSync(temp, { recursive: true });
    console.log(`${out}  ${Math.round(readFileSync(out).length / 1024)} KB, ${(long / 1000).toFixed(1)} s, ${frames.length} frames`);
  },
  async hero(theme) {
    const shell = await dashboard('Agent', theme);
    const page = await agent(shell.box, theme, seedSolar);
    await page.locator('.chat-input').fill(ASK);
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('squeezed'), null, { timeout: 60_000 });
    await page.locator('.center-tabs button', { hasText: 'Preview' }).click();
    await page.locator('.files-toggle').click();
    await page.locator('.term-toggle').click();
    await wait(2500);
    await save('hero', theme, await shell.page.screenshot(), shell.box, await page.screenshot());
  },
  async call(theme) {
    const shell = await dashboard('Agent', theme);
    const page = await agent(shell.box, theme, seedDesk);
    await page.locator('.tree-row[title="/brief.md"]').click();
    await page.locator('.term-toggle').click();
    const said = (text) => page.waitForFunction((t) => document.querySelector('.chat-log')?.textContent.includes(t), text, { timeout: 20_000 });
    const caller = (text, startMs) => oaiy.voice({ type: 'call.caller', callId: 'call-1', text, startMs, endMs: startMs + 2500 });
    oaiy.voice({ type: 'call.started', callId: 'call-1', from: '+61491570006', name: 'Dave Wilson', greeting: 'Hi, thanks for calling Greenline Gardens. This is Aokie. How can I help?' });
    await wait(1200);
    caller("Hi, it's Dave. My hedge needs a trim again.", 5200);
    await said('Which day would suit you');
    caller('Thursday morning, if you can.', 11800);
    await said('Thursday at nine is free');
    caller('Yes please, that would be great.', 18100);
    await said('text you to confirm');
    await page.clock.setSystemTime(new Date(NOW.getTime() + 24_000));
    await wait(1500);
    await save('call', theme, await shell.page.screenshot(), shell.box, await page.screenshot());
    oaiy.voice({ type: 'call.ended', callId: 'call-1' });
  },
  async flows(theme) {
    const art = await open({ width: 960, height: 720 }, 'light', 1);
    for (const [name, query] of [['whole', ''], ['cut', '?cut']]) {
      await art.route('**/vase.html*', (route) => route.fulfill({ path: join(HERE, 'vase.html'), contentType: 'text/html' }));
      await art.goto(`${await site('app')}/vase.html${query}`);
      pictures[name] = await art.waitForFunction(() => window.picture, null, { timeout: 60_000 }).then((h) => h.jsonValue());
    }
    oaiy.flows.listing = FLOW();
    const shell = await dashboard('Flows', theme);
    const page = await open({ width: Math.round(shell.box.width), height: Math.round(shell.box.height) }, theme);
    await page.addInitScript(([origin, t, project]) => {
      window.__OAIY_DESKTOP__ = { origin, token: 'demo', theme: t };
      for (const [k, v] of Object.entries({ skipSplash: 'true', 'oaiy.wizard.completed': 'true', oaiy_theme: t, oaiy_project: project })) localStorage.setItem(k, v);
    }, [oaiy.desktopUrl, theme, JSON.stringify({ version: '1.0.0', name: 'Clay & Co', description: '', createdAt: NOW.toISOString(), updatedAt: NOW.toISOString(), flows: [], constants: [], llmEndpoints: [], imageGenEndpoints: [], httpPresets: [] })]);
    await page.goto(`${await site('platform/ui')}/app.html`);
    await page.getByText('Photo to shop listing').first().click({ timeout: 30_000 });
    const node = (id) => page.locator(`.react-flow__node[data-id="${id}"]`);
    await page.getByRole('button', { name: 'Collapse the flows panel' }).click();
    for (const id of ['photo', 'view', 'listing']) await node(id).getByRole('button', { name: /^Expand/ }).first().click();
    await page.getByRole('button', { name: 'Run the flow' }).click();
    const run = page.getByRole('dialog', { name: 'Run this flow' });
    if (await run.waitFor({ timeout: 3000 }).then(() => true, () => false)) await page.keyboard.press('Control+Enter');
    await node('listing').getByText('Sage Speckle Vase').first().waitFor({ timeout: 25_000 });
    await page.getByRole('button', { name: 'Hide the map' }).click();
    await page.locator('.react-flow__pane').click({ position: { x: 300, y: 560 } });
    await page.getByRole('button', { name: 'Fit View' }).click();
    await wait(1500);
    await save('flows', theme, await shell.page.screenshot(), shell.box, await page.screenshot());
  },
  async engines(theme) {
    const shell = await dashboard('Engines', theme);
    const page = await open({ width: Math.round(shell.box.width), height: Math.round(shell.box.height) }, theme);
    await page.addInitScript((t) => { localStorage.setItem('studio-theme', t); }, theme);
    await page.goto(`${oaiy.studioUrl}/?in=oaiy#get`);
    await wait(2500);
    await save('engines', theme, await shell.page.screenshot(), shell.box, await page.screenshot());
  },
  async calendar(theme) {
    const { page } = await dashboard('Calendar', theme);
    await save('calendar', theme, await page.screenshot());
  },
};

try {
  for (const [name, scene] of Object.entries(scenes)) if (!only || only.includes(name)) for (const theme of (process.env.THEMES ?? 'dark,light').split(',')) await scene(theme);
  if (oaiy.unknown.size) console.log('asked, and not in the demo:', [...oaiy.unknown].join(', '));
} finally {
  await browser.close();
  oaiy.close();
  await Promise.all(Object.values(sites).map((s) => s.close()));
}
