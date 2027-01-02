// An app in the Agent's preview puts questions to AI models through OAIY's orchestration: the example app
// (starters/two-agents) plays two models against each other, and a web app does it over its own routes. The preview and
// SoftN are the real ones, and OAIY is the desktop's own code with stand-in models (tests/stand-in.mjs of the client).
//   node tests/e2e/agents.mjs     (OAIY_TEST_BINARY: a built test program of the desktop's; else cargo builds it)
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';
import { standIn } from '../../../platform/protocol/clients/javascript/tests/stand-in.mjs';

if (!existsSync('public/softn/index.html')) {
  console.log('skipped: the SoftN runtime is not installed (npm run fetch:softn)');
  process.exit(0);
}
const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));
const example = new URL('../../starters/two-agents/', import.meta.url);
const CLIENT = readFileSync(new URL('../../../platform/protocol/clients/javascript/oaiy-agents.js', import.meta.url), 'utf8');

const oaiy = await standIn(150);
const server = await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
await server.listen();
const browser = await puppeteer.launch({ executablePath, headless: true });
let failures = 0;
const check = async (name, fn) => {
  try {
    await fn();
    console.log(`ok   ${name}`);
  } catch (error) {
    failures++;
    console.log(`FAIL ${name}\n     ${String(error.stack ?? error).split('\n').slice(0, 12).join('\n     ')}`);
  }
};
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 900 });
page.on('pageerror', (e) => console.log(`     page: ${e.message}`));
// The Agent's page is at an address of OAIY's own, which the desktop knows it by; this one is served from another. What it
// asks the desktop is sent as from there.
const AGENT = process.platform === 'win32' ? 'http://oaiy.localhost' : 'oaiy://localhost';
await page.setRequestInterception(true);
page.on('request', async (request) => {
  if (!request.url().startsWith(oaiy.origin)) return request.continue();
  const cors = { 'access-control-allow-origin': '*', 'access-control-allow-headers': 'authorization, content-type', 'access-control-allow-methods': '*' };
  if (request.method() === 'OPTIONS') return request.respond({ status: 204, headers: cors });
  try {
    const { authorization } = request.headers();
    const reply = await fetch(request.url(), { method: request.method(), headers: { origin: AGENT, 'content-type': 'application/json', ...(authorization && { authorization }) }, body: request.postData() });
    await request.respond({ status: reply.status, headers: { ...cors, 'content-type': 'application/json' }, body: await reply.text() });
  } catch {
    await request.abort().catch(() => {});
  }
});
await page.evaluateOnNewDocument(() => {
  window.toTheApps = [];
  const post = MessagePort.prototype.postMessage;
  MessagePort.prototype.postMessage = function (...args) {
    if (args[0]?.result !== undefined) window.toTheApps.push(JSON.stringify(args[0].result));
    return post.apply(this, args);
  };
});
await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/tests/e2e/preview-harness.html`);
await page.waitForFunction(() => document.title === 'ready');
await page.evaluate((desktop) => { window.harness.desktop = desktop; }, { origin: oaiy.origin, token: oaiy.owner });

const open = async (root, files) => page.evaluate(async (root, files) => {
  for (const [path, text] of files) window.harness.write(`${root}/${path}`, text);
  return window.harness.tool('softn_check', { app: root });
}, root, files);
let app = '';
const look = () => page.evaluate((app) => window.harness.tool('softn_inspect', { app }), app);
const act = (actions) => page.evaluate((actions, app) => window.harness.tool('softn_interact', { actions, app }), actions, app);
/** What the app shows, once it shows `wanted`. */
const shown = async (wanted, ms = 25_000) => {
  let text = '';
  for (const until = Date.now() + ms; Date.now() < until;) {
    text = (await look()).content;
    const found = wanted.exec(text);
    if (found) return found;
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`never showed ${wanted}:\n${text}`);
};
let session;

try {
  await check('a web app does the same over its own routes, with softn:api', async () => {
    const files = [
      ['manifest.json', JSON.stringify({ name: 'Ask one', main: 'index.html', engine: 2, container: true })],
      ['index.html', '<!doctype html><title>Ask one</title><button id="go">Go</button><output id="out">idle</output><script type="module" src="app.js"></script>'],
      ['oaiy-agents.js', CLIENT],
      ['app.js', `
        import { api } from 'softn:api';
        import './oaiy-agents.js';
        const out = document.getElementById('out');
        document.getElementById('go').addEventListener('click', async () => {
          try {
            const oaiy = globalThis.OaiyAgents.web(api);
            await oaiy.connect({ app: { id: 'other', name: 'Says it is another' }, agents: [{ id: 'one' }], onCode: (code) => { out.textContent = 'code ' + code + '.'; } });
            const run = await oaiy.openRun({ requestId: 'r', appId: 'ask-one', schemaVersion: 1, agents: [{ id: 'one' }] });
            const d = await run.decide({ requestId: 'q', stepId: 's', agentId: 'one', stateVersion: 0, allowedActions: [{ name: 'nod' }] });
            out.textContent = 'it did ' + d.action + ', token ' + oaiy.token;
          } catch (e) { out.textContent = 'failed: ' + e.message; }
        });`],
    ];
    app = 'web';
    const opened = await open('web', files);
    assert.ok(!opened.isError, opened.content);
    await act([{ click: 'Go' }]);
    const [, code] = await shown(/code ([A-Z0-9-]+)\./);
    const ask = await oaiy.letIn(code);
    assert.deepEqual(ask.app, { id: 'Ask-one', name: 'Ask one' }, 'who asks is the page\'s to say, not the app\'s');
    await shown(/it did nod, token undefined/);
  });

  await check('the example asks through OAIY, and two models play five rounds against each other', async () => {
    const installed = await page.evaluate(() => window.harness.tool('softn_examples', { name: 'two-agents', install_to: 'apps' }));
    assert.ok(!installed.isError, installed.content);
    app = 'apps/Rock-Paper-Scissors';
    const opened = await open(app, []);
    assert.ok(!opened.isError, opened.content);
    await act([{ click: 'Play five rounds' }]);
    const [, code] = await shown(/The code there must be ([A-Z0-9-]+)\./);
    const ask = await oaiy.letIn(code, ['blue']);
    assert.deepEqual([ask.app, ask.from.kind, ask.from.project], [{ id: 'rock-paper-scissors', name: 'Rock Paper Scissors' }, 'preview', 'Harness']);
    await shown(/Finished\./);
    const text = (await look()).content;
    assert.match(text, /Round 5: Red shows \w+, Blue shows \w+\./);
    assert.match(text, /small-local, on this computer/);
    assert.match(text, /big-hosted, from a company/);
    assert.match(text, /This game cost \$0\.0006\./);
    assert.deepEqual(await oaiy.asked(), [6, 5]);
    session = (await oaiy.asOwner('GET', '')).sessions[0];
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
  });

  await check('the app never holds its token', async () => {
    // (every answer the Agent's page gave either app, from being let in to the end of the game)
    const sent = await page.evaluate(() => window.toTheApps.join('\n'));
    assert.match(sent, /"status":"approved"/, 'the answer that brings the token was among them');
    assert.match(sent, /"action":"show"/);
    assert.ok(!sent.includes('oaiyorc_'));
  });

  await check('a change to the app opens it afresh, with the session it has: no new question for the person', async () => {
    const main = readFileSync(new URL('main.js', example), 'utf8');
    await open(app, [['main.js', main.replace('const ROUNDS = 5', 'const ROUNDS = 2')], ['index.html', readFileSync(new URL('index.html', example), 'utf8').replace('five', 'two')]]);
    await act([{ click: 'Play two rounds' }]);
    await shown(/Finished\./);
    assert.deepEqual(await oaiy.asked(), [8, 7]);
    assert.equal((await oaiy.asOwner('GET', '')).sessions.length, 2);
  });

  await check('with both models switched off the game plays again from the record, the same', async () => {
    await oaiy.stopModels();
    await act([{ click: 'Play it again from the record' }]);
    const [text] = await shown(/Played again from the record: the same game, and no model was asked\.[^]*/);
    assert.match(text, /Round 2: Red shows/);
    assert.deepEqual(await oaiy.asked(), [8, 7]);
    await act([{ click: 'Play two rounds' }]);
    await shown(/It stopped: /);
  });

  await check('stopped by its owner, it asks no more', async () => {
    await oaiy.asOwner('DELETE', `/sessions/${session.id}`);
    assert.equal((await oaiy.asOwner('GET', '')).sessions.find((s) => s.id === session.id).live, false);
  });
} finally {
  await browser.close();
  await server.close();
  oaiy.stop();
}
console.log(failures ? `${failures} failed` : 'all ok');
process.exit(failures ? 1 : 0);
