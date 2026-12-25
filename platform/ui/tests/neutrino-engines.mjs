// Run with node platform/ui/tests/neutrino-engines.mjs. Exercise the embedded
// Engines page without opening ports, writing user settings or fetching models.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = file => fs.readFileSync(new URL('../../../crates/oaiy-studio/src/' + file, import.meta.url), 'utf8');
const html = read('admin/ui.html');
const defaults = JSON.parse(/pub const DEFAULT: &str = r#"([\s\S]*?)"#;/.exec(read('config.rs'))[1]);
const catalog = JSON.parse(read('models/catalog.json'));
const entry = catalog.models.find(m => m.id === 'neutrino-2');
const browser = await chromium.launch();

async function exercise(backend) {
  const mac = backend === 'metal', blocked = backend === 'unsupported';
  const page = await browser.newPage({ viewport: { width: mac ? 420 : 1152, height: 820 } });
  page.setDefaultTimeout(15000);
  const errors = [], commands = [];
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  page.on('pageerror', e => errors.push(e.stack));
  const card = { ...entry, ...(mac ? entry.metal : {}), tags: ['tools', 'reasoning'] };
  if (blocked) card.unsupported = 'An NVIDIA GPU is required. Check the driver.';
  const downloads = { dir: '/models', dir_host: true, groups: catalog.groups, models: [card] };
  const gpu = (index, memory, name = 'NVIDIA RTX') => ({ index, name, memory_total_mb: memory, memory_used_mb: 0 });
  const gpus = mac ? [{ ...gpu(0, 0, 'Apple'), unified: true }]
    : blocked ? [{ ...gpu(0, 24000, 'Radeon'), vendor: 'amd' }]
    : [gpu(0, 8192), gpu(1, 24000), { ...gpu(2, 24000, 'Radeon'), vendor: 'amd' }];
  const sys = { gpus, ram: {total_mb: 32768, available_mb: 28500} };
  let cfg = structuredClone(defaults);
  const other = { name: 'Other', path: '/models/other.gguf', enabled: true };
  cfg.llm.models.push(other);
  cfg.llm.default_model = other.name;
  cfg.llm.backend = 'webgpu';
  if (blocked) cfg.llm.models.push({name: card.id, path: '/models/neutrino-2-server.weights', enabled: true});
  const llm = { state: 'stopped', models: [other.name] };
  const state = { llm, gateway_url: 'http://studio.test', media: {jobs: []}, egpu: {}, plugins: [] };
  const loading = () => Object.assign(llm, { state: 'starting', resident: card.id, runtime: 'fermion' });
  await page.route('**/*', route => {
    const req = route.request(), url = new URL(req.url());
    const reply = json => route.fulfill({ json });
    if (url.host !== 'studio.test') { errors.push(url.href); return route.abort(); }
    switch (url.pathname) {
      case '/': return route.fulfill({ contentType: 'text/html', body: html });
      case '/api/state': return reply(state);
      case '/api/system': return reply(sys);
      case '/api/downloads':
        if (req.method() === 'POST') {
          commands.push(req.postDataJSON());
          card.download = {status: 'downloading', done: 100, total: 1000};
        }
        return reply(downloads);
      case '/api/config':
        if (req.method() === 'PUT') {
          cfg = req.postDataJSON();
          commands.push('save');
          if (mac) loading(); // Saving a changed config can already start the new engine.
        }
        return reply(cfg);
      case '/api/llm/start':
      case '/api/llm/restart':
        commands.push('start');
        loading();
        return reply({});
      case '/api/llm/stop':
        commands.push('stop');
        llm.state = 'stopped';
        return reply({});
      default: return reply({});
    }
  });
  const loc = selector => page.locator(selector);
  try {
    await page.goto('http://studio.test/#get');
    await loc('#dl-search').fill('fermion .weights');
    const item = loc('.dl-card');
    await item.waitFor();
    const facts = await item.innerText();
    assert.match(facts, /Powered by Neutrino, Fermion Research/);
    assert.doesNotMatch(facts, /CPU|WebGPU|Split/);
    assert.equal(await item.locator('a').getAttribute('href'), entry.licence_url);
    if (blocked) {
      assert.ok(facts.includes(card.unsupported));
      assert.equal(await item.locator('button').count(), 0);
      await loc('#dl-fit-btn').click();
      assert.equal(await item.count(), 0);
      await loc('button[data-view="models"]').click();
      await loc('[data-fermion-start]:disabled').waitFor();
      assert.equal(await loc('[data-fermion] [role="status"]').textContent(), card.unsupported);
      assert.deepEqual(commands, []);
      return;
    }
    assert.match(facts, mac ? /Metal/ : /CUDA/);
    await item.locator('[data-dl="start"]').click();
    await item.locator('[data-dl="pause"]').waitFor();
    assert.deepEqual(commands, [{ id: card.id, dir: downloads.dir }]);
    card.download = {status: 'done', added: [card.id]};
    card.installed = true;
    const path = mac ? '/models/neutrino-2-mac.weights' : 'C:\\models\\neutrino-2-server.weights';
    cfg.llm.models.push({name: card.id, path, enabled: true});
    llm.models.push(card.id);
    await item.locator('[data-fermion-open]').click();
    const model = loc('#m-llm .item').filter({has: loc('[data-fermion]')});
    await model.waitFor();
    assert.equal(await model.locator('[data-mtp], [data-mgpu], [data-lorastrength]').count(), 0);
    assert.equal(await loc('[data-mtp]').count(), 1, 'the GGUF model keeps its controls');
    assert.equal(await model.locator('[data-fermion-gpu]').count(), mac ? 0 : 1);
    if (!mac) {
      assert.doesNotMatch(await model.locator('select').textContent(), /Radeon/);
      await model.locator('select').selectOption('1');
    }
    const context = model.locator('[data-fermion-ctx]');
    const draft = model.locator('[data-fermion-draft]');
    assert.ok(await draft.isChecked());
    if (!mac) await draft.uncheck();
    await loc('[data-bind="llm.temperature"]').evaluate(input => {
      input.value = '0.15';
      input.dispatchEvent(new Event('input', {bubbles: true}));
    });
    await context.fill('1024');
    await model.locator('[data-fermion-start]').click();
    assert.equal(await loc('#ask').isVisible(), false);
    await context.fill(mac ? '0' : '8192');
    assert.equal(await loc('[data-bind="llm.ctx"]').inputValue(), mac ? '0' : '8192');
    await model.locator('[data-fermion-start]').click();
    // A job refresh once replaced the dialog's Cancel handler with a job cancellation.
    await page.evaluate(() => refresh());
    await loc('#ask-buttons [data-cancel]').click();
    await loc('#ask').waitFor({state: 'hidden'});
    assert.equal(commands.length, 1);
    await model.locator('[data-fermion-start]').click();
    await loc('#ask-buttons .go').click();
    await loc('#llm-detail [data-log-open]').waitFor();
    assert.equal(cfg.llm.default_model, card.id);
    assert.equal(cfg.llm.ctx, mac ? 0 : 8192);
    assert.equal(cfg.llm.backend, 'webgpu');
    assert.equal(cfg.llm.temperature, defaults.llm.temperature, 'unrelated edits are not saved');
    assert.equal(await loc('[data-bind="llm.temperature"]').inputValue(), '0.15', 'unrelated edits are kept');
    assert.deepEqual(cfg.llm.models[0], other);
    assert.deepEqual(cfg.llm.models[1].devices, mac ? undefined : [1]);
    assert.equal(cfg.llm.models[1].speculative, mac ? undefined : false);
    assert.deepEqual(commands.slice(1), mac ? ['save'] : ['save', 'start']);
    Object.assign(llm, { state: 'ready', runs_on: backend, context_tokens: cfg.llm.ctx || 32768, load_seconds: 1, idle_seconds: 0 });
    await loc('#llm-try').click();
    await loc('#chat-input').waitFor();
    assert.equal(await loc('#chat-model').inputValue(), card.id);
    await loc('button[data-view="models"]').click();
    await model.locator('[data-fermion-stop]').click();
    await model.locator('[data-fermion-start]').waitFor();
    assert.equal(commands.at(-1), 'stop');
    if (!mac) {
      Object.assign(llm, {state: 'failed', error: 'Install Python from Services to run Neutrino-2.'});
      await model.getByText('Install Python from Services', {exact: false}).waitFor();
      assert.ok(await model.locator('[data-fermion-start]').isEnabled());
    }
  } finally {
    await page.close();
    assert.deepEqual(errors, []);
  }
}
try {
  for (const backend of ['cuda', 'metal', 'unsupported']) {
    await exercise(backend);
    console.log('Neutrino-2 Engines UI passed for ' + backend);
  }
} finally {
  await browser.close();
}
