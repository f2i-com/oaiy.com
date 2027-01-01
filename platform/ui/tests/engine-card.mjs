// Run with node platform/ui/tests/engine-card.mjs. What the embedded Engines
// page's "Language model" card says and offers while the model is stopped for a
// job or has settings waiting, without opening ports or starting an engine.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = file => fs.readFileSync(new URL('../../../crates/oaiy-studio/src/' + file, import.meta.url), 'utf8');
const cfg = JSON.parse(/pub const DEFAULT: &str = r#"([\s\S]*?)"#;/.exec(read('config.rs'))[1]);
cfg.llm.models.push({ name: 'phone', path: '/models/phone.gguf', enabled: true });
const stopped = { state: 'stopped', models: ['phone'], resident: null, paused_for_media: false, paused_for: null, restart_waits: false };
const ready = { ...stopped, state: 'ready', resident: 'phone', runs_on: 'WebGPU', load_seconds: 1, idle_seconds: 0 };
const state = { llm: stopped, gateway_url: 'http://studio.test', media: { jobs: [] }, egpu: {}, plugins: [{ id: 'avatar', name: 'Avatar', state: 'running', models: [] }] };

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.stack));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.route('**/*', route => {
    const reply = json => route.fulfill({ json });
    switch (new URL(route.request().url()).pathname) {
      case '/': return route.fulfill({ contentType: 'text/html', body: read('admin/ui.html') });
      case '/api/state': return reply(state);
      case '/api/system': return reply({ gpus: [], ram: { total_mb: 32768, available_mb: 28500 } });
      case '/api/config': return reply(cfg);
      case '/api/downloads': return reply({ dir: '/models', groups: [], models: [] });
      default: return reply({});
    }
  });
  await page.goto('http://studio.test/');
  const shown = async llm => {
    state.llm = llm;
    // (a read already under way when the state changed is not the one waited for)
    await page.waitForFunction(want => { refresh(); return JSON.stringify(state?.llm) === want; }, JSON.stringify(llm), { polling: 100 });
    const buttons = [];
    for (const name of ['start', 'restart', 'stop']) {
      if (!await page.locator(`#llm-${name}`).evaluate(b => b.hidden)) buttons.push(name);
    }
    return { tag: await page.locator('#llm-tag').textContent(), said: await page.locator('#llm-detail').textContent(), buttons };
  };
  let card = await shown(stopped);
  assert.deepEqual([card.tag, card.buttons], ['Loads on use', ['start']]);
  card = await shown({ ...stopped, paused_for_media: true });
  assert.deepEqual([card.tag, card.buttons], ['Paused', ['stop']], 'no Start beside a media job');
  assert.match(card.said, /Paused while a media job uses its GPU/);
  card = await shown({ ...stopped, paused_for: 'avatar' });
  assert.deepEqual([card.tag, card.buttons], ['Paused', ['start', 'stop']]);
  assert.match(card.said, /the plugin Avatar uses its GPU/);
  card = await shown(ready);
  assert.doesNotMatch(card.said, /settings were changed/);
  card = await shown({ ...ready, restart_waits: true });
  assert.deepEqual([card.tag, card.buttons], ['Model ready', ['restart', 'stop']]);
  assert.match(card.said, /settings were changed: it starts again with them once the reply or call in progress has ended/);
  assert.deepEqual(errors, [], 'the page drew what it was given');
  console.log('The language model card passed');
} finally {
  await browser.close();
}
