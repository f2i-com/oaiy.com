// SoftN in OAIY Agent: a new app renders live, reacts to input, follows
// edits, reports errors, is checked by the agent, and exports as .softn.
// Needs the SoftN runtime (npm run fetch:softn).   node tests/e2e/softn.mjs
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { unzipSync } from 'fflate';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

if (!existsSync('public/softn/index.html')) {
  console.log('skipped: the SoftN runtime is not installed (npm run fetch:softn)');
  process.exit(0);
}
const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));

// A scripted model that reads the guide, changes the heading, and checks.
const requests = [];
const script = [
  { calls: [{ name: 'softn_docs', input: { section: 'mistakes' } }] },
  { calls: [{ name: 'read_file', input: { path: 'index.html' } }] },
  { calls: [{ name: 'edit_file', input: { path: 'index.html', old_string: '<Heading level={1}>Groceries</Heading>', new_string: '<Heading level={1}>Shopping list</Heading>' } }] },
  { calls: [{ name: 'softn_check', input: {} }] },
  { text: 'Renamed the heading and checked the app.' },
  // "Try it": use the app like a person.
  { calls: [{ name: 'softn_interact', input: { actions: [{ fill: 'What needs to be done?', value: 'Buy bread' }, { click: 'Add' }] } }] },
  { text: 'Adding a task works.' },
  // "Add a clear button": a mistake the automatic check catches, then the fix.
  { calls: [
    { name: 'update_plan', input: { goal: 'Clear finished tasks', items: [{ text: 'Read the logic', status: 'active' }, { text: 'Add clearDone()', status: 'pending' }, { text: 'Check the app', status: 'pending' }] } },
    { name: 'read_file', input: { path: 'main.js' } },
  ] },
  { calls: [{ name: 'edit_file', input: { path: 'main.js', old_string: 'function remaining() {', new_string: 'function clearDone( {\n  tasks = tasks.filter((t) => !t.done)\n}\n\nfunction remaining() {' } }] },
  { calls: [
    { name: 'edit_file', input: { path: 'main.js', old_string: 'function clearDone( {', new_string: 'function clearDone() {' } },
    { name: 'update_plan', input: { goal: 'Clear finished tasks', items: [{ text: 'Read the logic', status: 'done' }, { text: 'Add clearDone()', status: 'done' }, { text: 'Check the app', status: 'done' }] } },
  ] },
  { text: 'Added clearDone.' },
  // "Fix with agent" from the preview.
  { text: 'Looking at it.' },
];
const model = createHttpServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
  if (req.method === 'OPTIONS') return res.end();
  // The model list (with its context window, as vLLM and OpenRouter report it); nothing else is served.
  if (req.method === 'GET') {
    if (req.url.endsWith('/models')) return res.end(JSON.stringify({ data: [{ id: 'mock', context_length: 131072 }] }));
    res.statusCode = 404;
    return res.end();
  }
  let body = '';
  req.on('data', (c) => (body += c));
  req.on('end', () => {
    requests.push(JSON.parse(body));
    const step = script[requests.length - 1] ?? { text: 'out of script' };
    const events = [];
    for (const piece of step.text?.match(/.{1,6}/gs) ?? []) events.push({ choices: [{ index: 0, delta: { content: piece } }] });
    (step.calls ?? []).forEach((call, i) => events.push({ choices: [{ index: 0, delta: { tool_calls: [{ index: i, id: `c${requests.length}_${i}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.input) } }] } }] }));
    events.push({ choices: [{ index: 0, delta: {}, finish_reason: step.calls ? 'tool_calls' : 'stop' }] });
    res.setHeader('content-type', 'text/event-stream');
    res.end(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('') + 'data: [DONE]\n\n');
  });
});
await new Promise((r) => model.listen(0, '127.0.0.1', r));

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
const expect = (c, m) => {
  if (!c) throw new Error(m);
};
const appFrame = (page) => page.frames().find((f) => f.url().includes('/softn/index.html'));
async function waitStatus(page, pattern, label) {
  try {
    await page.waitForFunction((p) => new RegExp(p).test(document.querySelector('.preview-status')?.textContent ?? ''), { timeout: 40_000 }, pattern.source);
  } catch {
    throw new Error(`${label}: the preview status stayed "${await page.$eval('.preview-status', (e) => e.textContent)}"`);
  }
}
/** Run `action`, then wait for the preview to finish a new render (live or error). */
async function afterRender(page, action, label) {
  // Two renders within one second can have identical timestamps. setStatus replaces the text node on each render.
  const before = await page.evaluateHandle(() => document.querySelector('.preview-status')?.firstChild);
  try {
    await action();
    await page.waitForFunction((previous) => {
      const status = document.querySelector('.preview-status');
      return status?.firstChild !== previous && /live|error/.test(status?.textContent ?? '');
    }, { timeout: 40_000 }, before).catch(async () => {
      throw new Error(`${label}: no new render; the status stayed "${await page.$eval('.preview-status', (e) => e.textContent)}"`);
    });
  } finally {
    await before.dispose();
  }
  return page.$eval('.preview-status', (e) => e.textContent);
}
async function frameText(page) {
  const frame = appFrame(page);
  return frame ? frame.evaluate(() => document.body.innerText) : '';
}
async function terminal(page, command) {
  await page.click('.term-input');
  await page.type('.term-input', command);
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => !document.querySelector('.term-prompt')?.classList.contains('busy'), { timeout: 30_000 });
}

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });
  page.on('pageerror', (e) => console.log('  [pageerror]', e.message));
  page.on('dialog', (d) => {
    console.log(`  [native dialog] ${d.type()}: ${d.message()}`);
    failures++;
    d.dismiss();
  });
  const downloads = mkdtempSync(join(tmpdir(), 'botc-softn-'));
  process.on('exit', () => rmSync(downloads, { recursive: true, force: true }));
  const cdp = await page.createCDPSession();
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });
  await page.goto(base);
  await page.waitForSelector('.tree-row', { timeout: 60_000 });

  await check('the workspace and empty preview open the template chooser without a model', async () => {
    await page.click('.new-softn');
    await page.waitForSelector('dialog.modal[open] .template-card');
    const source = JSON.parse(readFileSync('public/softn/SOURCE.json', 'utf8'));
    await page.waitForFunction(release => document.querySelector('.template-runtime')?.textContent === 'SoftN ' + release, {}, source.release);
    await page.keyboard.press('Escape');
    expect(await page.$eval('.new-softn', b => b === document.activeElement), 'focus did not return to the new app button');
    await page.click('#pane-tab-preview');
    await page.click('.preview-start-actions .primary');
    await page.waitForSelector('dialog.modal[open] .template-card');
    await page.type('.app-name input', 'My custom app');
    await page.click('.template-card[data-template="react"]');
    await page.click('.where-option input[value="folder"]');
    expect(await page.$eval('.folder-field input', field => field.value) === 'my-custom-app', 'changing template replaced a custom name');
    await page.keyboard.press('Escape');
    await page.click('#pane-tab-editor');
  });

  await check('New SoftN app asks in a modal (not a browser prompt), and the app renders live in the sandboxed preview', async () => {
    await page.type('.chat-input', '/softn new');
    await page.keyboard.press('Enter');
    await page.waitForSelector('dialog.modal[open] .template-card');
    const cards = await page.$$eval('dialog.modal .template-card strong', (els) => els.map((e) => e.textContent));
    expect(cards[0] === 'Task list' && cards.includes('Blank') && cards.includes('Twenty48'), `cards: ${cards}`);
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT.replace('.png', '-new-app.png') });
    await page.$eval('dialog.modal input[type=text]', (i) => (i.value = ''));
    await page.type('dialog.modal input[type=text]', 'Tasks');
    await page.click('dialog.modal button.primary');
    await page.waitForFunction(() => !document.querySelector('dialog.modal'));
    await waitStatus(page, /live/, 'first render');
    const text = await frameText(page);
    expect(text.includes('Tasks') && text.includes('0 remaining'), text);
    const sandbox = await page.$eval('.preview-frame iframe', (f) => f.getAttribute('sandbox'));
    expect(!/allow-same-origin/.test(sandbox), `sandbox: ${sandbox}`);
    // (a game holds the mouse and reads gamepads here as where it is published)
    expect(/allow-pointer-lock/.test(sandbox), `sandbox: ${sandbox}`);
    const allow = await page.$eval('.preview-frame iframe', (f) => f.getAttribute('allow'));
    expect(allow === 'gamepad; clipboard-write', `allow: ${allow}`);
  });

  await check('the app runs its logic: adding a task updates the page', async () => {
    const frame = appFrame(page);
    await frame.type('input', 'Buy milk');
    await frame.evaluate(() => [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Add').click());
    await frame.waitForFunction(() => document.body.innerText.includes('1 remaining') && document.body.innerText.includes('Buy milk'), { timeout: 10_000 });
  });

  await check('an app taller than the preview scrolls in it (SoftN cuts it off at the window)', async () => {
    const frame = appFrame(page);
    const scroll = await frame.evaluate(() => {
      const app = document.querySelector('.softn-app');
      if (!app) return null;
      const tall = document.createElement('div');
      tall.style.height = '3000px';
      app.appendChild(tall);
      const overflow = getComputedStyle(app).overflowY;
      app.scrollTop = 500;
      const top = app.scrollTop;
      tall.remove();
      return { overflow, top };
    });
    expect(scroll && scroll.overflow === 'auto' && scroll.top > 0, `the app root: ${JSON.stringify(scroll)}`);
  });

  await check('the preview goes full screen and back', async () => {
    await page.click('.preview-full');
    const full = await page.$eval('.preview', (e) => {
      const r = e.getBoundingClientRect();
      return { full: e.classList.contains('full'), width: r.width, height: r.height, w: window.innerWidth, h: window.innerHeight };
    });
    expect(full.full && full.width >= full.w - 1 && full.height >= full.h - 1, `full: ${JSON.stringify(full)}`);
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT.replace('.png', '-full-screen.png') });
    await page.click('.preview-full');
    const back = await page.$eval('.preview', (e) => ({ full: e.classList.contains('full'), width: e.getBoundingClientRect().width }));
    expect(!back.full && back.width < full.w - 1, `back: ${JSON.stringify(back)}`);
  });

  await check('an edit from the terminal re-renders the preview', async () => {
    const status = await afterRender(page, () => terminal(page, 'sed -i "s/>Tasks</>Groceries</" index.html'), 'after edit');
    expect(/live/.test(status), status);
    const text = await frameText(page);
    expect(text.includes('Groceries'), text);
  });

  await check("an app's localStorage takes what it writes in the sandboxed preview, and keeps it for the app's next render", async () => {
    // The frame has no origin, so the browser's own store throws: SoftN refused every write, and a game saving its best
    // score failed at every step ("host bridge call failed"). The bridge's stand-in takes it, and OAIY keeps it.
    const wrote = await appFrame(page).evaluate(() => {
      try {
        localStorage.setItem('softn:tasks:best', '7');
        return { ok: true, read: localStorage.getItem('softn:tasks:best'), length: localStorage.length };
      } catch (e) {
        return { ok: false, error: String(e) };
      }
    });
    expect(wrote.ok && wrote.read === '7' && wrote.length >= 1, JSON.stringify(wrote));
    const status = await afterRender(page, () => terminal(page, 'sed -i "s/>Groceries</>Shopping</" index.html'), 'after the write');
    expect(/live/.test(status), status);
    const kept = await appFrame(page).evaluate(() => localStorage.getItem('softn:tasks:best'));
    expect(kept === '7', `after the next render: ${kept}`);
    // and the app's own script writes through it: from Zipp, by SoftN's bridge, under SoftN's prefix for the app
    await afterRender(page, () => terminal(page, `echo 'localStorage.setItem("seen", "yes")' >> main.js`), 'a script that writes');
    const seen = await appFrame(page).evaluate(() => {
      const keys = [];
      for (let i = 0; i < localStorage.length; i++) keys.push(localStorage.key(i));
      const key = keys.find((k) => k.endsWith(':seen'));
      return { key, value: key ? localStorage.getItem(key) : null };
    });
    expect(seen.value === 'yes' && seen.key.startsWith('softn:'), JSON.stringify(seen));
    await afterRender(page, () => terminal(page, `sed -i '/localStorage.setItem("seen"/d' main.js`), 'the line taken out');
    // (the page went on: no error came of it)
    const problems = await page.$eval('.preview', (p) => p.querySelector('.preview-problem')?.hidden === false);
    expect(!problems, 'the preview reports a problem');
    // (the title as the checks after this one know it)
    const back = await afterRender(page, () => terminal(page, 'sed -i "s/>Shopping</>Groceries</" index.html'), 'the title back');
    expect(/live/.test(back), back);
  });

  await check('a link in the app to another site is shown over it, and opened only when the person says so, once it has been shown a moment', async () => {
    const frame = appFrame(page);
    // A link as an app's page has one; the frame hands on the person's click on it (SoftN's links/1).
    await frame.evaluate(() => {
      const a = document.createElement('a');
      a.id = 'outside-link';
      a.href = 'https://example.com/docs?from=app';
      a.textContent = 'Docs';
      document.querySelector('.softn-app').prepend(a);
    });
    await page.evaluate(() => {
      window.__opened = [];
      window.open = (url, target, features) => {
        window.__opened.push([String(url), target, features]);
        return null;
      };
    });
    await frame.click('#outside-link');
    await page.waitForSelector('.preview-link-bar:not([hidden])', { timeout: 10_000 });
    const said = await page.$eval('.preview-link-bar', (e) => e.innerText);
    expect(/This app links to\s+example\.com/.test(said) && said.includes('https://example.com/docs?from=app'), `the bar: ${said}`);
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT.replace('.png', '-outside-link.png') });
    // Pressed at once, as a press meant for the app would land: nothing opens.
    await page.click('.preview-link-bar button.primary');
    expect((await page.evaluate(() => window.__opened.length)) === 0, 'a press as the bar appeared opened the link');
    await new Promise((r) => setTimeout(r, 800));
    await page.click('.preview-link-bar button.primary');
    const opened = await page.evaluate(() => window.__opened);
    expect(opened.length === 1 && opened[0][0] === 'https://example.com/docs?from=app' && opened[0][1] === '_blank' && opened[0][2] === 'noopener,noreferrer', `opened: ${JSON.stringify(opened)}`);
    expect(await page.$eval('.preview-link-bar', (e) => e.hidden), 'the bar stayed after Open');
    // The app is where it was: the click took the preview nowhere.
    expect((await frameText(page)).includes('Groceries'), 'the app left the preview');
    // Escape puts a newer one away, and leaves full screen alone.
    await frame.click('#outside-link');
    await page.waitForSelector('.preview-link-bar:not([hidden])', { timeout: 10_000 });
    await page.keyboard.press('Escape');
    expect(await page.$eval('.preview-link-bar', (e) => e.hidden), 'Escape left the bar up');
    await frame.evaluate(() => document.getElementById('outside-link')?.remove());
  });

  await check('a broken app is reported in the preview and by /softn check', async () => {
    const status = await afterRender(page, () => terminal(page, 'cp main.js /tmp.bak && echo "function broken( {" >> main.js'), 'broken logic');
    expect(/error/.test(status), `status: ${status}`);
    await page.type('.chat-input', '/softn check');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => /Render: (?!ok)/.test(document.querySelector('.chat-log')?.textContent ?? ''), { timeout: 40_000 });
    const repaired = await afterRender(page, () => terminal(page, 'mv /tmp.bak main.js'), 'repaired');
    expect(/live/.test(repaired), repaired);
  });

  await check('the agent reads the guide, edits the page and checks it', async () => {
    await page.click('button.settings-button');
    await page.waitForSelector('dialog.settings[open]');
    await page.evaluate(() => [...document.querySelectorAll('dialog.settings button')].find((b) => b.textContent.includes('Add a provider')).click());
    await page.select('dialog.settings select', 'local-other');
    await page.evaluate((url) => {
      const input = [...document.querySelectorAll('dialog.settings label')].find((l) => l.firstChild.textContent === 'Address').querySelector('input');
      input.value = url;
      input.dispatchEvent(new Event('input'));
      const custom = document.querySelector('.model-picker input');
      document.querySelector('.model-picker select').value = '\u0000other';
      document.querySelector('.model-picker select').dispatchEvent(new Event('change'));
      custom.value = 'mock';
      custom.dispatchEvent(new Event('input'));
      [...document.querySelectorAll('dialog.settings button')].find((b) => b.textContent === 'Save').click();
    }, `http://127.0.0.1:${model.address().port}`);
    await page.type('.chat-input', 'Call it a shopping list.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('Renamed the heading'), { timeout: 60_000 });
    expect(JSON.stringify(requests[1]).includes('Common mistakes'), 'the guide section did not reach the model');
    if (process.env.DUMP) console.log(requests[4].messages.at(-1).content, '\n----\n', requests[3].messages.at(-1).content);
    expect(JSON.stringify(requests[4]).includes('rendered without reported errors'), `softn_check said: ${JSON.stringify(requests[4]).slice(-400)}`);
    await waitStatus(page, /live/, 'after the agent');
    expect((await frameText(page)).includes('Shopping list'), await frameText(page));
  });

  const toolMessages = (i) => JSON.stringify(requests[i].messages.filter((m) => m.role === 'tool'));
  const ask = async (text, done) => {
    await page.type('.chat-input', text);
    await page.keyboard.press('Enter');
    await page.waitForFunction((d) => document.querySelector('.chat-log')?.textContent.includes(d), { timeout: 90_000 }, done);
  };

  await check('the agent uses the app in the preview like a person: fills, clicks, reads the page', async () => {
    await ask('Try adding a task.', 'Adding a task works.');
    const result = JSON.stringify(requests[6].messages.at(-1));
    if (process.env.DUMP) console.log(requests[6].messages.at(-1).content);
    expect(/filled .*Buy bread/.test(result) && /clicked \[button \\"Add\\"\]/.test(result), result.slice(0, 600));
    // "Buy milk", added by hand at the start, is still there: the edits since updated the app where it stood
    // (SoftN v0.0.39's update in place), where each used to start it from nothing in a new frame.
    expect(result.includes('Buy bread') && result.includes('Buy milk') && result.includes('2 remaining') && result.includes('[button \\"Delete\\"]'), result.slice(0, 1200));
    expect((await frameText(page)).includes('Buy bread'), 'the task is not in the preview');
  });

  await check('a mistake is caught by the automatic check after the step, and the fix is checked too', async () => {
    await ask('Add a way to clear finished tasks.', 'Added clearDone.');
    const broken = JSON.stringify(requests[9].messages.at(-1));
    expect(broken.includes('[Automatic check of') && /main\.js: syntax error/.test(broken) && broken.includes('Fix these errors'), broken.slice(0, 900));
    const fixed = JSON.stringify(requests[10].messages.at(-1));
    expect(fixed.includes('[Automatic check of') && fixed.includes('rendered without reported errors'), fixed.slice(-600));
    const plan = await page.$eval('.plan', (el) => ({ hidden: el.hidden, finished: el.classList.contains('finished'), count: el.querySelector('.plan-count').textContent, goal: el.querySelector('.plan-goal').textContent, done: el.querySelectorAll('.plan-item.done').length }));
    expect(!plan.hidden && plan.finished && plan.count === '3/3' && plan.goal === 'Clear finished tasks' && plan.done === 3, JSON.stringify(plan));
    // Finished and idle: the steps fold away; a click shows them again.
    expect(await page.$eval('.plan', (el) => el.classList.contains('collapsed')), 'a finished plan stays open');
    await page.click('.plan-head');
    expect(!(await page.$eval('.plan-items', (el) => el.hidden)), 'the steps did not open');
    expect(!(await page.$$eval('details.tool .tool-name', (els) => els.map((e) => e.textContent))).includes('update_plan'), 'update_plan got a card');
    if (process.env.SHOT) {
      await page.screenshot({ path: process.env.SHOT.replace('.png', '-plan.png') });
    }
    const cards = await page.$$eval('details.tool.auto', (els) => els.map((e) => e.className));
    expect(cards.some((c) => c.includes('failed')) && cards.at(-1).includes('ok'), `cards: ${cards}`);
  });

  await check('an error while the person uses the app shows in the preview, and one click asks the agent to fix it', async () => {
    const status = await afterRender(page, () => terminal(page, 'sed -i "s/const title = newTask.trim()/throw new Error(\\"boom from addTask\\")/" main.js'), 'throwing handler');
    expect(/live/.test(status), status);
    await appFrame(page).evaluate(() => [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === 'Add').click());
    await page.waitForFunction(() => !document.querySelector('.preview-problem')?.hidden, { timeout: 15_000 });
    const banner = await page.$eval('.preview-problem', (e) => e.textContent);
    expect(banner.includes('boom from addTask'), banner);
    await page.click('.preview-problem button.primary');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('Looking at it.'), { timeout: 60_000 });
    const sent = JSON.stringify(requests[11].messages.at(-1));
    expect(sent.includes('boom from addTask') && sent.includes('fix it'), sent.slice(0, 600));
    await afterRender(page, () => terminal(page, 'sed -i "s/throw new Error(\\"boom from addTask\\")/const title = newTask.trim()/" main.js'), 'repaired');
  });

  await check('Export .softn downloads a flat zip with the manifest at its root', async () => {
    await page.evaluate(() => [...document.querySelectorAll('.actions button')].find((b) => b.textContent === 'Export .softn').click());
    let file;
    for (let i = 0; i < 50 && !file; i++) {
      await new Promise((r) => setTimeout(r, 200));
      file = readdirSync(downloads).find((f) => f.endsWith('.softn'));
    }
    expect(file === 'Tasks.softn', `downloaded: ${readdirSync(downloads)}`);
    const entries = unzipSync(readFileSync(join(downloads, file)));
    const manifest = JSON.parse(new TextDecoder().decode(entries['manifest.json']));
    expect(manifest.main === 'index.html' && manifest.files.ui.includes('index.html') && manifest.files.logic.includes('main.js'), JSON.stringify(manifest));
    expect(Object.keys(entries).every((n) => !n.startsWith('Tasks/')), `entries: ${Object.keys(entries)}`);
    expect(new TextDecoder().decode(entries['index.html']).includes('Shopping list'), 'stale index.html');
  });

  await check('a new app can start from an example, in a folder of this project', async () => {
    await page.evaluate(() => [...document.querySelectorAll('.actions button')].find((b) => b.textContent === 'New SoftN app').click());
    await page.waitForSelector('dialog.modal[open] .template-card');
    expect(!(await page.$eval('dialog.modal details.template-examples', (d) => d.open)), 'the examples start open');
    for (const [id, label, name] of [['vanilla-js', 'JavaScript', 'Trail log'], ['react', 'React', 'Practice set'], ['vue', 'Vue', 'Reading log']]) {
      const input = `dialog.modal input[value="${id}"]`;
      const displayed = await page.$eval(input, el => {
        const card = el.closest('label');
        return card.getClientRects().length && card.querySelector('strong')?.textContent;
      });
      expect(displayed === label, `${label} must be available with the gallery closed`);
      await page.$eval(input, el => el.click());
      expect(await page.$eval('dialog.modal input[type=text]', el => el.value) === name, `${label} starter name`);
    }
    await page.click('dialog.modal details.template-examples summary');
    await page.evaluate(() => [...document.querySelectorAll('dialog.modal .template-card')].find((c) => c.textContent.includes('Twenty48')).click());
    await page.click('dialog.modal details.template-examples summary');
    expect(await page.$eval('dialog.modal details.template-examples summary', s => s.innerText.includes('Twenty48')), 'collapsed gallery hid the selected example');
    expect((await page.$eval('dialog.modal input[type=text]', (i) => i.value)) === 'Twenty48', 'the name did not follow the example');
    await page.evaluate(() => document.querySelector('dialog.modal input[value=folder]').click());
    // A folder that already holds an app is refused in the dialog.
    await page.$eval('.folder-field input', (i) => (i.value = ''));
    await page.type('.folder-field input', '/');
    await page.click('dialog.modal button.primary');
    await page.waitForFunction(() => /empty|already holds|Name the folder/.test(document.querySelector('dialog.modal .modal-error')?.textContent ?? ''));
    await page.$eval('.folder-field input', (i) => (i.value = ''));
    await page.type('.folder-field input', 'games/2048');
    await page.click('dialog.modal button.primary');
    await page.waitForFunction(() => !document.querySelector('dialog.modal'));
    await page.waitForFunction(() => /New SoftN app "Twenty48"|Could not start/.test(document.querySelector('.chat-log')?.textContent ?? ''), { timeout: 20_000 }).catch(async () => {
      throw new Error(`no app was made; chat: ${(await page.$eval('.chat-log', (e) => e.textContent)).slice(-200)}`);
    });
    await waitStatus(page, /live/, 'the example');
    const picked = await page.$eval('.preview-app', (s) => ({ value: s.value, options: [...s.options].map((o) => o.value), hidden: s.hidden }));
    expect(picked.value === 'app:games/2048', `the preview is not on the new app: ${JSON.stringify(picked)}; chat: ${(await page.$eval('.chat-log', (e) => e.textContent)).slice(-300)}; tree: ${await page.$$eval('.tree-row .name', (els) => els.map((e) => e.textContent).join(','))}`);
    const manifest = await page.evaluate(() => document.querySelector('.chat-log').textContent);
    expect(manifest.includes('a copy of the twenty48 example'), manifest.slice(-300));
  });

  await check('the preview exports the selected app, including the project root beside a nested app', async () => {
    // The menu test already downloaded Tasks.softn. Chromium can overwrite that file in place.
    const exportsDir = mkdtempSync(join(downloads, 'preview-'));
    await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: exportsDir });
    for (const [key, name] of [['app:games/2048', 'Twenty48'], ['app:', 'Tasks']]) {
      await page.select('.preview-app', key);
      await waitStatus(page, /live/, key);
      await page.click('button.preview-export');
      const file = join(exportsDir, name + '.softn');
      for (let i = 0; i < 50 && !existsSync(file); i++) await new Promise(r => setTimeout(r, 100));
      expect(existsSync(file), 'missing export for ' + key + ' — ' + readdirSync(exportsDir).join(', '));
      const manifest = unzipSync(readFileSync(file))['manifest.json'];
      expect(JSON.parse(new TextDecoder().decode(manifest)).name === name, 'wrong app exported for ' + key);
    }
  });

  await check('the file tree asks for names and confirmations in modals', async () => {
    await page.click('button[title="New file"]');
    await page.waitForSelector('dialog.modal[open] input');
    await page.type('dialog.modal input', 'notes/todo.md');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => /\/notes\/todo\.md$/.test(document.querySelector('.editor-title')?.textContent ?? ''), { timeout: 10_000 }).catch(async () => {
      throw new Error(`editor title: ${await page.$eval('.editor-title', (e) => e.textContent)}; modal: ${await page.$eval('dialog.modal', (d) => d.textContent).catch(() => 'none')}`);
    });
    await page.waitForFunction(() => [...document.querySelectorAll('.tree-row .name')].some((e) => e.textContent === 'todo.md'));
    await page.$$eval('.tree-row', (rows) => rows.find((r) => r.querySelector('.name')?.textContent === 'todo.md').querySelector('button[title=Delete]').click());
    await page.waitForSelector('dialog.modal[open] button.danger');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('dialog.modal'));
    expect(await page.$$eval('.tree-row .name', (els) => els.some((e) => e.textContent === 'todo.md')), 'Escape deleted the file');
    await page.$$eval('.tree-row', (rows) => rows.find((r) => r.querySelector('.name')?.textContent === 'todo.md').querySelector('button[title=Delete]').click());
    await page.click('dialog.modal button.danger');
    await page.waitForFunction(() => ![...document.querySelectorAll('.tree-row .name')].some((e) => e.textContent === 'todo.md'));
  });
  await check('Vanilla JS, React and Vue starters render and retain a saved change across preview reloads', async () => {
    const host = await browser.newPage();
    try {
      await host.goto(base);
      await host.evaluate(async () => {
        const { Vfs } = await import('/src/vfs/vfs.ts');
        const { Preview } = await import('/src/preview/preview.ts');
        const { installExample } = await import('/src/softn/knowledge.ts');
        const vfs = new Vfs();
        const preview = new Preview(vfs, () => 'web-starter-test');
        document.body.replaceChildren(preview.element);
        preview.setVisible(true);
        window.openStarter = async slug => {
          const { root } = await installExample(vfs, slug, '');
          window.reopenStarter = () => preview.check({ kind: 'app', root });
          return window.reopenStarter();
        };
      });
      for (const [slug, action] of [['vanilla-js', 'Log a section'], ['react', 'Finish a round'], ['vue', 'Log a page']]) {
        const opened = await host.evaluate(slug => window.openStarter(slug), slug);
        expect(opened.ok, slug + ': ' + opened.errors.join('; '));
        const frame = appFrame(host);
        expect(new URL(frame.url()).searchParams.get('format') === 'web', 'web container was not selected');
        await frame.locator(`::-p-aria(${action})`).click();
        await frame.locator('::-p-aria(Reset)').filter(button => !button.disabled).wait();
        const reopened = await host.evaluate(() => window.reopenStarter());
        expect(reopened.ok, reopened.errors.join('; '));
        await appFrame(host).locator('::-p-aria(Reset)').filter(button => !button.disabled).wait();
      }
    } finally {
      await host.close();
    }
  });

  await check('a game holds the mouse after a click, reads gamepads and makes sound in the preview', async () => {
    const host = await browser.newPage();
    try {
      await host.goto(base);
      const opened = await host.evaluate(async () => {
        const { Vfs } = await import('/src/vfs/vfs.ts');
        const { Preview } = await import('/src/preview/preview.ts');
        const vfs = new Vfs();
        const preview = new Preview(vfs, () => 'game-input-test');
        document.body.replaceChildren(preview.element);
        preview.setVisible(true);
        const put = (file, text) => vfs.writeFile(`/game/${file}`, text, { parents: true });
        put('manifest.json', JSON.stringify({ name: 'Input game', version: '1.0.0', engine: 2, main: 'index.html' }));
        const outs = ['mouse', 'pads', 'sound'].map((id) => `<button id="${id}">${id} waiting</button>`).join('');
        put('index.html', `<!doctype html><html><body><button id="play">Play</button>${outs}<script type="module" src="./app.js"></script></body></html>`);
        put('app.js', `
          const say = (id, what) => { document.getElementById(id).textContent = id + ' ' + what; };
          const play = document.getElementById('play');
          document.addEventListener('pointerlockchange', () => say('mouse', document.pointerLockElement ? 'held' : 'free'));
          document.addEventListener('pointerlockerror', () => say('mouse', 'refused'));
          play.addEventListener('click', () => {
            play.requestPointerLock();
            try { navigator.getGamepads(); say('pads', 'read'); } catch (e) { say('pads', e.name); }
            const sound = new AudioContext();
            sound.resume().then(() => say('sound', sound.state), (e) => say('sound', e.name));
          });`);
        return preview.check({ kind: 'app', root: 'game' });
      });
      expect(opened.ok, opened.errors.join('; '));
      // (the app is drawn in a closed shadow root: only the names a screen reader is given reach out of it)
      const frame = appFrame(host);
      // (SoftN answers `getGamepads()` whether or not the browser lets it look, so the browser is asked too)
      expect(await frame.evaluate(() => document.featurePolicy.allowsFeature('gamepad')), 'the preview frame may not read gamepads');
      await frame.locator('::-p-aria(Play)').click();
      for (const name of ['mouse held', 'pads read', 'sound running']) {
        await frame.waitForSelector(`::-p-aria(${name})`, { timeout: 10_000 }).catch(() => {
          throw new Error(`the game never said "${name}"`);
        });
      }
    } finally {
      await host.close();
    }
  });

  await check('on a phone, creating an app opens Preview and keeps actions on screen', async () => {
    const context = await browser.createBrowserContext();
    try {
      const phone = await context.newPage();
      await phone.setViewport({ width: 390, height: 844, isMobile: true, hasTouch: true });
      await phone.goto(base);
      await phone.waitForSelector('.chat-new-app', { visible: true });
      await phone.click('.chat-new-app');
      await phone.waitForSelector('dialog.modal[open] .template-card');
      await phone.click('dialog.modal button.primary');
      await phone.waitForSelector('.workspace[data-view="preview"] .preview-export', { visible: true });
      await waitStatus(phone, /live/, 'mobile preview');
      for (const width of [390, 320]) {
        await phone.setViewport({ width, height: 680, isMobile: true, hasTouch: true });
        const clipped = await phone.evaluate(() => {
          const toolbar = document.querySelector('.preview .pane-title');
          return [...document.querySelectorAll('.topbar .chip[hidden], .preview-tools button, .preview-status, .preview-size-note')].filter(el => {
            const rect = el.getBoundingClientRect();
            return rect.width && (el.hidden || rect.left < 0 || rect.right > toolbar.getBoundingClientRect().right || el.scrollWidth > el.clientWidth + 1);
          }).map(el => el.className);
        });
        expect(!clipped.length, `at ${width}px check ${clipped.join(', ')}`);
      }
    } finally {
      await context.close();
    }
  });
} finally {
  await browser.close();
  await server.close();
  model.close();
}
console.log(failures ? `\n${failures} failed` : '\nall passed');
process.exit(failures ? 1 : 0);
