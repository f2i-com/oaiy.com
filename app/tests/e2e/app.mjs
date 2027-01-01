// End-to-end through the real UI: a scripted OpenAI-compatible model server
// (with CORS, as a local Ollama/LM Studio would be) and headless Chrome.
//   node tests/e2e/app.mjs
import { existsSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { createServer } from 'vite';
import puppeteer from 'puppeteer-core';

const executablePath = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean).find((p) => existsSync(p));
if (!executablePath) {
  console.error('no Chrome found; set CHROME');
  process.exit(2);
}

// --- the scripted model -----------------------------------------------------
const requests = [];
const script = [
  { calls: [{ name: 'sandbox_shell', input: { command: 'ls data && tail -n +2 data/weather.csv | wc -l' } }] },
  { calls: [{ name: 'code_run', input: { language: 'python', code: "import statistics\nwith open('data/weather.csv') as f:\n    t=[int(l.split(',')[1]) for l in f.read().splitlines()[1:]]\nm=statistics.mean(t)\nprint('mean', m)\nwith open('data/mean.txt','w') as f:\n    f.write(str(m))\n" } }] },
  { text: 'Done: the mean temperature is 19.8 and it is saved in data/mean.txt.' },
  // "Write two notes": a plan, two sub-agents one after the other (a local server takes one at a time), then done.
  { calls: [
    { name: 'update_plan', input: { goal: 'Two notes', items: [{ text: 'Note A', status: 'pending' }, { text: 'Note B', status: 'pending' }, { text: 'Read them over', status: 'pending' }] } },
    { name: 'delegate', input: { tasks: [{ title: 'Note A', instructions: 'Write notes/a.txt saying A.', plan_step: 1 }, { title: 'Note B', instructions: 'Write notes/b.txt saying B.', plan_step: 2 }] } },
  ] },
  { calls: [{ name: 'write_file', input: { path: 'notes/a.txt', content: 'A' } }] },
  { text: 'Wrote note A in notes/a.txt.' },
  { calls: [{ name: 'write_file', input: { path: 'notes/b.txt', content: 'B' } }] },
  { text: 'Wrote note B in notes/b.txt.' },
  { calls: [{ name: 'update_plan', input: { goal: 'Two notes', items: [{ text: 'Note A', status: 'done' }, { text: 'Note B', status: 'done' }, { text: 'Read them over', status: 'done' }] } }] },
  { text: 'Both notes are written.' },
  // "Say hello.": the provider fails once (a server error), and is asked again by itself after a pause: answered.
  { fail: 503 },
  { text: 'Hello again: it worked the second time.' },
  // "Say goodbye.": fails as a model worker that stopped does (not asked again by itself: waiting does not mend it);
  // answered when the person tries again.
  { fail: 503, code: 'unavailable' },
  { text: 'Goodbye: it worked when tried again.' },
  // "Fail once more.": fails so again; the next message is answered, and the first one's Try again is gone with it.
  { fail: 503, code: 'unavailable' },
  { text: 'The next one is answered.' },
  // "Write a long essay.": its reply begins, then waits (the person presses Stop); "Just say hi." is a request of its own.
  { text: 'Here is the first part of the essay', hold: true },
  { text: 'Hi.' },
];
function sse(step, n) {
  const events = [];
  for (const piece of step.text?.match(/.{1,6}/gs) ?? []) events.push({ choices: [{ index: 0, delta: { content: piece } }] });
  (step.calls ?? []).forEach((call, i) => {
    events.push({ choices: [{ index: 0, delta: { tool_calls: [{ index: i, id: `call_${n}_${i}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.input) } }] } }] });
  });
  events.push({ choices: [{ index: 0, delta: {}, finish_reason: step.calls ? 'tool_calls' : 'stop' }] });
  return events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('') + 'data: [DONE]\n\n';
}
const model = createHttpServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
  res.setHeader('Access-Control-Allow-Private-Network', 'true');
  if (req.method === 'OPTIONS') return res.end();
  // The model list, with its context window as vLLM and OpenRouter report it; no other GET is served.
  if (req.url.endsWith('/models')) {
    res.setHeader('content-type', 'application/json');
    return res.end(JSON.stringify({ data: [{ id: 'mock-model', context_length: 131072 }] }));
  }
  if (req.method === 'GET') {
    res.statusCode = 404;
    return res.end();
  }
  let body = '';
  req.on('data', (c) => (body += c));
  req.on('end', () => {
    requests.push(JSON.parse(body));
    const step = script[requests.length - 1] ?? { text: 'out of script' };
    if (step.fail) {
      res.statusCode = step.fail;
      res.setHeader('content-type', 'application/json');
      return res.end(JSON.stringify({ error: { message: 'the model is loading', ...(step.code ? { code: step.code } : {}) } }));
    }
    res.setHeader('content-type', 'text/event-stream');
    // (the reply's words so far, and no end: the page stops it)
    if (step.hold) return res.write(sse({ text: step.text }, requests.length).split('data: {"choices":[{"index":0,"delta":{},"finish_reason"')[0]);
    res.end(sse(step, requests.length));
  });
});
await new Promise((r) => model.listen(0, '127.0.0.1', r));
const modelUrl = `http://127.0.0.1:${model.address().port}`;

// --- the app -----------------------------------------------------------------
const server = await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;
const browser = await puppeteer.launch({ executablePath, headless: true, args: ['--no-first-run'] });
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

async function terminal(page, command, waitFor) {
  await page.click('.term-input');
  await page.type('.term-input', command);
  await page.keyboard.press('Enter');
  try {
    await page.waitForFunction((w) => document.querySelector('.term-out')?.textContent.includes(w), { timeout: 30_000 }, waitFor);
  } catch {
    throw new Error(`the terminal never showed "${waitFor}":\n${(await page.$eval('.term-out', (el) => el.textContent)).slice(-600)}`);
  }
  return page.$eval('.term-out', (el) => el.textContent);
}

try {
  await check('Agent explains unavailable project storage and can retry without clearing data', async () => {
    const isolated = await browser.createBrowserContext();
    try {
      const tab = await isolated.newPage();
      await tab.setViewport({ width: 360, height: 640 });
      const block = await tab.evaluateOnNewDocument(() => {
        navigator.storage.getDirectory = async () => { throw new DOMException('Storage unavailable', 'UnknownError'); };
      });
      await tab.goto(base);
      await tab.waitForSelector('.storage-recovery button');
      const text = await tab.$eval('.storage-recovery', (el) => el.innerText);
      expect(text.includes('regular browser window') && text.includes('Avoid clearing site data'), text);
      await tab.removeScriptToEvaluateOnNewDocument(block.identifier);
      await tab.click('.storage-recovery button');
      await tab.waitForFunction(() => Array.from(document.querySelectorAll('.tree-row .name'))
        .some(row => row.textContent === 'hello.py'));
      expect(await tab.evaluate(() => navigator.storage.getDirectory()
        .then(root => root.getDirectoryHandle('projects')).then(dir => dir.kind === 'directory')), 'Project storage reopened');
    } finally {
      await isolated.close();
    }
  });

  await check('Agent starts and saves on WebKit-style OPFS without createWritable', async () => {
    const isolated = await browser.createBrowserContext();
    try {
      const legacy = await isolated.newPage();
      await legacy.setViewport({ width: 1400, height: 900 });
      await legacy.evaluateOnNewDocument(() => {
        Object.defineProperty(FileSystemFileHandle.prototype, 'createWritable', { value: undefined });
      });
      await legacy.goto(base);
      const welcome = () => legacy.waitForFunction(
        () => Array.from(document.querySelectorAll('.tree-row .name')).some(row => row.textContent === 'hello.py'),
        { timeout: 60_000 },
      );
      await welcome();
      const saved = () => legacy.evaluate(() => navigator.storage.getDirectory()
        .then((root) => root.getDirectoryHandle('front-desk'))
        .then((dir) => dir.getFileHandle('project.json'))
        .then((handle) => handle.getFile()).then((file) => file.text()));
      const before = JSON.parse(await saved());
      expect(before.name === 'Front desk', 'Front desk did not save');
      await legacy.reload();
      await welcome();
      expect(JSON.parse(await saved()).created === before.created, 'Front desk was recreated on reload');
      await terminal(legacy, 'python hello.py', 'mean temperature');
    } finally {
      await isolated.close();
    }
  });
  await check('the message box has the keys once the app has started, unless the person went somewhere else meanwhile', async () => {
    const isolated = await browser.createBrowserContext();
    try {
      for (const went of ['', '.term-input', '.new-softn']) {
        const tab = await isolated.newPage();
        await tab.setViewport({ width: 1400, height: 900 });
        // As soon as it is on the page, which is before the app has started.
        await tab.evaluateOnNewDocument((went) => {
          if (went) new MutationObserver((_, seen) => {
            const el = document.querySelector(went);
            el?.focus();
            window.wentThere = !!el && document.activeElement === el;
            if (window.wentThere) seen.disconnect();
          }).observe(document, { childList: true, subtree: true, attributes: true });
        }, went);
        await tab.goto(base, { waitUntil: 'networkidle0' });
        await new Promise((r) => setTimeout(r, 300));
        const at = await tab.evaluate(() => ({ is: document.activeElement?.className ?? '', there: window.wentThere }));
        expect(went ? at.there && at.is.includes(went.slice(1)) : at.is.includes('chat-input'), `went to "${went}": the focus is on "${at.is}" (${at.there})`);
        await tab.close();
      }
    } finally {
      await isolated.close();
    }
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });
  page.on('pageerror', (e) => console.log('  [pageerror]', e.message));
  page.on('dialog', (d) => d.accept());
  await page.goto(base);
  await page.waitForSelector('.tree-row', { timeout: 60_000 });

  await check('a first visit opens the welcome project', async () => {
    const names = await page.$$eval('.tree-row .name', (els) => els.map((e) => e.textContent));
    expect(names.includes('README.md') && names.includes('hello.py'), `tree: ${names}`);
    // README opens once the welcome project is saved, a moment after the tree appears.
    await page.waitForFunction(() => document.querySelector('.editor-title')?.textContent === '/README.md', { timeout: 10_000 }).catch(() => {
      throw new Error('README not open');
    });
  });

  await check("with no file open, the editor's keys are written as this computer's (⌘ on a Mac)", async () => {
    await page.click('button.editor-close');
    await page.waitForSelector('.editor-keys');
    const keys = await page.$eval('.editor-keys', (k) => k.textContent);
    const mac = await page.evaluate(() => /Mac|iPhone|iPad|iPod/.test(navigator.platform));
    expect(mac ? keys.includes('⌘ F') && keys.includes('⌥ ↑ ↓') && !keys.includes('Ctrl') : keys.includes('Ctrl F'), keys);
  });

  await check('the terminal runs Python on Zipp against the project', async () => {
    await page.click('.term-examples button');
    const inserted = await page.$eval('.term-input', (input) => input.value);
    expect(inserted === 'python hello.py' && !(await page.$eval('.term-out', (out) => out.textContent)), 'the example should only fill the prompt');
    await page.$eval('.term-input', (input) => input.select());
    await page.keyboard.press('Backspace');
    const out = await terminal(page, 'python hello.py', 'mean temperature');
    expect(/mean temperature: 19\.8/.test(out), out);
  });

  await check('an AI provider is set up in Settings', async () => {
    await page.click('.chat-setup button.primary');
    await page.waitForSelector('dialog.settings[open]');
    for (const section of ['agent', 'media', 'providers']) {
      await page.click(`.settings-jump [aria-controls="settings-${section}"]`);
      expect(await page.evaluate((id) => document.activeElement.id === id, `settings-${section}`), `could not jump to ${section}`);
    }
    await page.evaluate(() => [...document.querySelectorAll('dialog.settings button')].find((b) => b.textContent.includes('Add a provider')).click());
    // (the dialog is named; the new provider's form has focus, from its first field; its row is a radio and a button
    // beside it, each with its own name, not a button with a radio inside)
    const added = await page.evaluate(() => {
      const d = document.querySelector('dialog.settings');
      const row = d.querySelector('.provider-row.selected');
      return {
        name: document.getElementById(d.getAttribute('aria-labelledby') ?? '')?.textContent,
        focus: document.activeElement === d.querySelector('.provider-form select'),
        radio: row?.querySelector(':scope > input[type=radio]')?.getAttribute('aria-label'),
        button: row?.querySelector(':scope > button.provider-pick')?.getAttribute('aria-pressed'),
        nested: !!row?.querySelector('button input'),
        role: row?.getAttribute('role'),
      };
    });
    expect(added.name === 'Settings' && added.focus && added.radio === 'The Agent uses Ollama' && added.button === 'true' && !added.nested && !added.role, JSON.stringify(added));
    await page.select('dialog.settings select', 'local-other');
    // (the form is drawn again for the kind chosen, with focus where it was)
    expect(await page.evaluate(() => document.activeElement === document.querySelector('dialog.settings .provider-form select')), 'focus left the Kind field');
    await page.evaluate((url) => {
      const input = [...document.querySelectorAll('dialog.settings label')].find((l) => l.firstChild.textContent === 'Address').querySelector('input');
      input.value = url;
      input.dispatchEvent(new Event('input'));
      [...document.querySelectorAll('dialog.settings button')].find((b) => b.textContent === 'List models').click();
    }, modelUrl);
    // The listed models fill a real dropdown, and one can be chosen from it.
    await page.waitForFunction(() => [...document.querySelectorAll('.model-picker select option')].some((o) => o.value === 'mock-model'), { timeout: 15_000 });
    await page.select('.model-picker select', 'mock-model');
    await page.waitForFunction(() => document.querySelector('.provider-row.selected')?.textContent.includes('mock-model'));
    await page.evaluate(() => [...document.querySelectorAll('dialog.settings button')].find((b) => b.textContent === 'Save').click());
    await page.waitForFunction(() => document.querySelector('button.chip.model')?.textContent.includes('mock-model'));
    // (the chip's tooltip says which provider and model, which is all there is of them where the chip is its icon alone)
    expect((await page.$eval('button.chip.model', (b) => b.title)).startsWith('AI provider: '), await page.$eval('button.chip.model', (b) => b.title));
  });

  await check('the agent runs the shell and Python, and answers', async () => {
    await page.type('.chat-input', 'What is the mean temperature? Save it.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('saved in data/mean.txt'), { timeout: 60_000 });
    const cards = await page.$$eval('details.tool', (els) => els.map((e) => `${e.className}|${e.querySelector('summary').textContent}`));
    expect(cards.length === 2 && cards.every((c) => c.includes('ok')), `cards: ${cards}`);
    expect(JSON.stringify(requests[1]).includes('weather.csv') && JSON.stringify(requests[1]).includes('5'), 'shell output not sent back');
    expect(JSON.stringify(requests[2]).includes('mean 19.8'), 'python output not sent back');
    const out = await terminal(page, 'cat data/mean.txt', '19.8\n');
    expect(out.includes('19.8'), out);
  });

  await check("the model's context window is detected from the server, and a meter shows how full it is", async () => {
    const meter = await page.$eval('.context-meter', (m) => ({ hidden: m.hidden, text: m.textContent }));
    expect(!meter.hidden && / \/ 131k$/.test(meter.text), JSON.stringify(meter));
    // What the window is and where that came from is behind the meter (a click opens it), not a line of the conversation;
    // so is what the model was sent for each step.
    const log = await page.$eval('.chat-log', (e) => e.textContent);
    expect(!log.includes('tokens of context') && !log.includes('Prompt ·'), `the conversation still carries the context note or a prompt line: ${log.slice(0, 600)}`);
    expect(await page.$eval('.context-pop', (p) => p.hidden), 'what is behind the meter is open before it is asked for');
    await page.click('.context-meter');
    const behind = await page.$eval('.context-pop', (p) => ({ hidden: p.hidden, text: p.textContent, prompts: p.querySelectorAll('details.prompt-view').length }));
    expect(!behind.hidden && behind.text.includes("mock-model: 131k tokens of context, from the server's model list.") && behind.text.includes('compacted at 75%'), JSON.stringify(behind).slice(0, 700));
    expect(behind.prompts >= 1 && /as the model counted them|tokens of text/.test(behind.text), JSON.stringify(behind).slice(0, 700));
    await page.keyboard.press('Escape');
    expect(await page.$eval('.context-pop', (p) => p.hidden), 'Escape did not close what is behind the meter');
  });

  await check('sub-agents take tasks from a queue, and the chat shows each one live', async () => {
    await page.type('.chat-input', 'Write two notes.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('Both notes are written.'), { timeout: 60_000 });
    const tasks = await page.$$eval('.agent-task', (rows) => rows.map((r) => ({ cls: r.className, title: r.querySelector('.task-title').textContent, report: r.querySelector('.task-report').textContent })));
    expect(tasks.length === 2 && tasks.every((t) => t.cls.includes('done')) && tasks[0].report === 'Wrote note A in notes/a.txt.', JSON.stringify(tasks));
    // Each sub-agent had its own conversation: the task, the project, and fewer tools.
    const sub = requests[4];
    expect(JSON.stringify(sub.messages).includes('Write notes/a.txt saying A.') && !sub.tools.some((t) => t.function.name === 'delegate'), JSON.stringify(sub).slice(0, 300));
    expect(JSON.stringify(requests[8].messages).includes('### Task 2: Note B (done)'), 'the report did not reach the main agent');
    const plan = await page.$eval('.plan', (el) => ({ finished: el.classList.contains('finished'), count: el.querySelector('.plan-count').textContent }));
    expect(plan.finished && plan.count === '3/3', JSON.stringify(plan));
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
    expect((await terminal(page, 'cat notes/a.txt notes/b.txt', 'AB')).includes('AB'), 'the notes are not there');
  });

  await check('a run the provider failed with a server error is asked again by itself after a pause, and carries on without sending the request twice', async () => {
    const before = requests.length;
    await page.type('.chat-input', 'Say hello.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('it worked the second time'), { timeout: 30_000 });
    expect(requests.length === before + 2, `requests: ${requests.length - before}`);
    const asked = JSON.stringify(requests.at(-1).messages).split('Say hello.').length - 1;
    expect(asked === 1, `the request was sent ${asked} times in the retried conversation`);
    const offered = await page.$$eval('.chat-log button.retry', (b) => b.filter((x) => x.textContent.includes('Try again')).length);
    expect(offered === 0, `${offered} Try again buttons: the run should have gone on by itself`);
  });

  await check('a run the provider failed in a way waiting does not mend offers Try again, which carries on without sending the request twice', async () => {
    const before = requests.length;
    await page.type('.chat-input', 'Say goodbye.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => [...document.querySelectorAll('.chat-log button.retry')].some((b) => b.textContent.includes('Try again')), { timeout: 30_000 }).catch(async () => {
      throw new Error(`no Try again button:\n${(await page.$eval('.chat-log', (e) => e.textContent)).slice(-400)}`);
    });
    await page.evaluate(() => [...document.querySelectorAll('.chat-log button.retry')].find((b) => b.textContent.includes('Try again')).click());
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('it worked when tried again'), { timeout: 30_000 });
    expect(requests.length === before + 2, `requests: ${requests.length - before}`);
    const asked = JSON.stringify(requests.at(-1).messages).split('Say goodbye.').length - 1;
    expect(asked === 1, `the request was sent ${asked} times in the retried conversation`);
  });

  await check("a run after a failed one takes the failed one's Try again away: an old one cannot carry on unasked", async () => {
    const before = requests.length;
    await page.type('.chat-input', 'Fail once more.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => [...document.querySelectorAll('.chat-log button.retry')].some((b) => b.textContent.includes('Try again')), { timeout: 30_000 });
    await page.type('.chat-input', 'Next question.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('The next one is answered.'), { timeout: 30_000 });
    const left = await page.$$eval('.chat-log button.retry', (b) => b.filter((x) => x.textContent.includes('Try again')).length);
    expect(left === 0, `${left} Try again buttons left from an earlier run`);
    await new Promise((r) => setTimeout(r, 500));
    expect(requests.length === before + 2, `requests: ${requests.length - before}`);
  });

  await check('a reply the person stopped is kept as far as it got, and the next message is a request of its own: the model is told the first was stopped', async () => {
    const before = requests.length;
    await page.type('.chat-input', 'Write a long essay.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('first part of the essay'), { timeout: 30_000 });
    await page.click('.send-button[data-mode="stop"]');
    await page.waitForFunction(() => [...document.querySelectorAll('.chat-log .msg.system')].some((m) => m.textContent.includes('Stopped.')) && !document.querySelector('.chat.busy'), { timeout: 30_000 });
    await page.type('.chat-input', 'Just say hi.');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('Hi.') && !document.querySelector('.chat.busy'), { timeout: 30_000 });
    expect(requests.length === before + 2, `requests: ${requests.length - before}`);
    const text = (m) => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content));
    const sent = requests.at(-1).messages.filter((m) => m.role !== 'system');
    const essay = sent.findIndex((m) => m.role === 'user' && text(m).includes('Write a long essay.'));
    const hi = sent.findIndex((m) => m.role === 'user' && text(m).includes('Just say hi.'));
    expect(essay >= 0 && hi > essay && !text(sent[essay]).includes('Just say hi.'), JSON.stringify(sent.slice(-3)));
    expect(sent[essay + 1]?.role === 'assistant' && text(sent[essay + 1]).includes('first part of the essay'), JSON.stringify(sent.slice(-3)));
    expect(/\[OAIY\] The person stopped this reply[\s\S]*Just say hi\./.test(text(sent[hi])), text(sent[hi]));
  });

  await check('Editor and Preview are tabs: the one shown is selected, the only tab stop, and the arrow keys move between them', async () => {
    const tabs = () => page.evaluate(() => ({ list: document.querySelector('.center-tabs').getAttribute('role'), tabs: [...document.querySelectorAll('.center-tabs [role="tab"]')].map((t) => `${t.textContent}:${t.getAttribute('aria-selected')}:${t.tabIndex}`) }));
    await page.click('.center-tabs [data-pane="editor"]');
    const first = await tabs();
    expect(first.list === 'tablist' && first.tabs.join(',') === 'Editor:true:0,Preview:false:-1', JSON.stringify(first));
    await page.focus('.center-tabs [data-pane="editor"]');
    await page.keyboard.press('ArrowRight');
    const moved = await tabs();
    expect(moved.tabs.join(',') === 'Editor:false:-1,Preview:true:0' && (await page.evaluate(() => document.activeElement?.dataset.pane)) === 'preview', JSON.stringify(moved));
    await page.keyboard.press('ArrowLeft');
    expect((await tabs()).tabs[0] === 'Editor:true:0', 'back to the editor');
  });

  await check('a dialog opened from the project menu gives focus back to the ⋯ button when it closes (its item is gone with the menu)', async () => {
    await page.focus('button.menu-toggle');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('header.topbar')?.classList.contains('menu-open'));
    await page.evaluate(() => [...document.querySelectorAll('.actions button')].find((b) => b.textContent === 'Rename').click());
    await page.waitForSelector('dialog.modal[open] input');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('dialog.modal[open]'));
    expect((await page.evaluate(() => document.activeElement?.className)) === 'menu-toggle', 'focus was lost');
  });

  await check('the project menu works from the keyboard: it opens with focus on its first item, the arrows move, Escape closes it', async () => {
    await page.focus('button.menu-toggle');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('header.topbar')?.classList.contains('menu-open'));
    const open = await page.evaluate(() => ({
      expanded: document.querySelector('button.menu-toggle').getAttribute('aria-expanded'),
      role: document.querySelector('.actions').getAttribute('role'),
      items: [...document.querySelectorAll('.actions button')].every((b) => /^menuitem/.test(b.getAttribute('role') ?? '')),
      focus: document.activeElement?.textContent,
      inMenu: !!document.activeElement?.closest('.actions'),
    }));
    expect(open.expanded === 'true' && open.role === 'menu' && open.items && open.inMenu, JSON.stringify(open));
    await page.keyboard.press('ArrowDown');
    const next = await page.evaluate(() => document.activeElement?.textContent);
    expect(next !== open.focus && (await page.evaluate(() => !!document.activeElement?.closest('.actions'))), `${open.focus} → ${next}`);
    await page.keyboard.press('Escape');
    const closed = await page.evaluate(() => ({ open: document.querySelector('header.topbar').classList.contains('menu-open'), expanded: document.querySelector('button.menu-toggle').getAttribute('aria-expanded'), focus: document.activeElement?.className }));
    expect(!closed.open && closed.expanded === 'false' && closed.focus === 'menu-toggle', JSON.stringify(closed));
  });

  await check('the internet chip toggles the gate off and on', async () => {
    const chip = 'button[role="switch"]';
    await page.click(chip);
    await page.waitForFunction((c) => document.querySelector(c)?.textContent === 'Internet: off', {}, chip);
    await page.click(chip);
    await page.waitForFunction((c) => document.querySelector(c)?.textContent === 'Internet: on', {}, chip);
  });

  await check('/internet off closes the gate for the sandbox', async () => {
    await page.type('.chat-input', '/internet off');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelector('button[role="switch"]')?.textContent === 'Internet: off');
    const out = await terminal(page, 'curl -sS https://example.com', 'network gate is closed');
    expect(out.includes('was not contacted'), out);
  });

  await check('the project, the conversation and the gate survive a reload', async () => {
    await new Promise((r) => setTimeout(r, 800));
    await page.reload();
    await page.waitForSelector('.tree-row', { timeout: 60_000 });
    const out = await terminal(page, 'cat data/mean.txt', '19.8');
    expect(out.includes('19.8'), out);
    const log = await page.$eval('.chat-log', (e) => e.textContent);
    expect(log.includes('What is the mean temperature?') && log.includes('saved in data/mean.txt'), `log: ${log.slice(0, 300)}`);
    expect((await page.$eval('button[role="switch"]', (e) => e.textContent)) === 'Internet: off', 'gate not remembered');
    // A saved chat shows its sub-agent tasks with their outcomes.
    const tasks = await page.$$eval('.agent-task', (rows) => rows.map((r) => r.className));
    expect(tasks.length === 2 && tasks.every((c) => c.includes('done')), `tasks after reload: ${tasks}`);
  });
  await check('typing in a file that changes underneath asks which version to keep, instead of overwriting', async () => {
    await page.$$eval('.tree-row', (rows) => rows.find((r) => r.querySelector('.name')?.textContent === 'hello.py').click());
    await page.waitForFunction(() => document.querySelector('.editor-title')?.textContent === '/hello.py');
    // The terminal changes the file before the editor saves (it waits 400 ms): the command is there first, so that only Enter is left.
    await page.type('.term-input', 'echo "# theirs" >> hello.py');
    await page.click('.cm-content');
    await page.keyboard.down('Control');
    await page.keyboard.press('End');
    await page.keyboard.up('Control');
    await page.keyboard.type('\n# mine');
    await page.evaluate(() => document.querySelector('.term-input').focus());
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => !document.querySelector('.editor-conflict')?.hidden, { timeout: 10_000 });
    expect((await terminal(page, 'tail -n 1 hello.py', 'theirs')).includes('# theirs'), 'the edit was overwritten before a choice');
    await page.evaluate(() => [...document.querySelectorAll('.editor-conflict button')].find((b) => b.textContent === 'Keep mine').click());
    await page.waitForFunction(() => document.querySelector('.editor-conflict')?.hidden);
    expect((await terminal(page, 'tail -n 1 hello.py', 'mine')).includes('# mine'), 'keeping mine did not save it');
  });

  await check('Ctrl+C stops a runaway command in the terminal', async () => {
    await page.click('.term-input');
    await page.type('.term-input', 'python -c "while True: pass"');
    await page.keyboard.press('Enter');
    await new Promise((r) => setTimeout(r, 1500));
    // While it runs, the terminal says how to stop it: a Stop button, and the input's words.
    const busy = await page.evaluate(() => ({ stop: !document.querySelector('.term-stop').hidden && document.querySelector('.term-stop').getClientRects().length > 0, placeholder: document.querySelector('.term-input').placeholder, log: document.querySelector('.term-out').getAttribute('role') }));
    expect(busy.stop && /Ctrl\+C stops it/.test(busy.placeholder) && busy.log === 'log', `while running: ${JSON.stringify(busy)}`);
    const started = Date.now();
    await page.keyboard.down('Control');
    await page.keyboard.press('c');
    await page.keyboard.up('Control');
    await page.waitForFunction(() => !document.querySelector('.term-prompt')?.classList.contains('busy'), { timeout: 20_000 });
    expect(Date.now() - started < 15_000, `took ${Date.now() - started} ms`);
    expect((await page.$eval('.term-out', (e) => e.textContent)).includes('^C'), 'no ^C shown');
    expect(await page.$eval('.term-stop', (b) => b.hidden), 'the Stop button stayed after the command ended');
  });

  await check('the terminal shows an error where it came, named by its command, and an exit keeps what was printed', async () => {
    const out = await terminal(page, 'echo one; cat nothing-here.txt; echo "rc=$?"; test -f config.json || { echo "config.json is missing"; exit 1; }', 'rc=1');
    const tail = out.slice(out.lastIndexOf('$ echo one;'));
    expect(/\none\ncat: nothing-here\.txt: No such file or directory\nrc=1\nconfig\.json is missing\n$/.test(tail), `the terminal showed: ${JSON.stringify(tail)}`);
    const err = await page.$$eval('.term-out .term-err', (spans) => spans.map((s) => s.textContent).at(-1));
    expect(err === 'cat: nothing-here.txt: No such file or directory\n', `the error is not marked as one: ${JSON.stringify(err)}`);
  });

  await check('the same project open in two tabs is flagged in both', async () => {
    const other = await browser.newPage();
    await other.setViewport({ width: 1400, height: 900 });
    await other.goto(base);
    await other.waitForSelector('.tree-row', { timeout: 60_000 });
    await other.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('is also open in another tab'), { timeout: 10_000 });
    await page.waitForFunction(() => document.querySelector('.chat-log')?.textContent.includes('is also open in another tab'), { timeout: 10_000 });
    await other.close();
  });

  await check('the toolbar fits a tablet, and the keyboard moves through Agent to the next pane', async () => {
    await page.setViewport({ width: 600, height: 730 });
    const fits = await page.$eval('.topbar', (bar) => bar.scrollWidth <= bar.clientWidth && bar.querySelector('.settings-button').getBoundingClientRect().right <= innerWidth);
    expect(fits, 'Settings is off screen');
    await page.focus('nav.tabs [data-view="terminal"]');
    await page.keyboard.press('ArrowRight');
    expect(await page.evaluate(() => document.activeElement.dataset.view === 'agent'), 'Agent stole keyboard focus from the tablist');
    await page.keyboard.press('ArrowRight');
    expect(await page.evaluate(() => document.activeElement.dataset.view === 'files'), 'cannot wrap the tablist to Files');
    await page.setViewport({ width: 1400, height: 900 });
  });

  await check('on a phone, a tab bar switches panes and everything still works', async () => {
    const phone = await browser.newPage();
    await phone.setViewport({ width: 390, height: 844, isMobile: true, hasTouch: true });
    await phone.goto(base);
    await phone.waitForSelector('nav.tabs button[data-view="terminal"]', { visible: true, timeout: 60_000 });
    expect(!(await phone.$eval('.tree', (e) => e.checkVisibility())), 'the file tree should be behind its tab');
    await phone.tap('nav.tabs button[data-view="terminal"]');
    await terminal(phone, 'ls', 'hello.py');
    await phone.tap('nav.tabs button[data-view="files"]');
    await phone.waitForFunction(() => document.querySelector('.tree')?.checkVisibility());
    await phone.evaluate(() => [...document.querySelectorAll('.tree-row')].find((r) => r.textContent.includes('hello.py')).click());
    await phone.waitForFunction(() => document.querySelector('nav.tabs button.active')?.dataset.view === 'editor' && document.querySelector('.editor-title')?.textContent === '/hello.py');
    // (its buttons are tabs: the pane shown is the one selected)
    const bar = await phone.evaluate(() => ({ role: document.querySelector('nav.tabs').getAttribute('role'), selected: [...document.querySelectorAll('nav.tabs [role="tab"][aria-selected="true"]')].map((t) => t.dataset.view) }));
    expect(bar.role === 'tablist' && bar.selected.join() === 'editor', JSON.stringify(bar));
    await phone.tap('.menu-toggle');
    await phone.waitForFunction(() => document.querySelector('.actions')?.checkVisibility());
    const width = await phone.evaluate(() => document.documentElement.scrollWidth);
    expect(width <= 390, `the page scrolls sideways: ${width}px`);
    await phone.close();
  });
} finally {
  await browser.close();
  await server.close();
  model.close();
}
console.log(failures ? `\n${failures} failed` : '\nall passed');
process.exit(failures ? 1 : 0);
