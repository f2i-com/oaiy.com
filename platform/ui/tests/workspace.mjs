/**
 * Run against the assembled site (npm run build:site, then npm run preview)
 * or a deployment. Uses a clean profile and real sandbox workers, no AI keys.
 */
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const baseURL = process.argv[2] || 'http://localhost:4173';
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ baseURL, viewport: { width: 1440, height: 900 } });
  const errors = [];
  const requested = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text().slice(0, 160));
  });
  page.on('request', request => requested.push(new URL(request.url()).pathname));
  // The site asks nothing of this machine's own OAIY. One may be running here, so if that changes it is refused
  // before it leaves (and the error in the console fails this test).
  const OWN_PORTS = new Set(['17972', '17872', '17973', '8080', '7860', '8783', '9333']);
  await page.context().route(url => ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname) && OWN_PORTS.has(url.port), route => route.abort());
  await page.goto('/');
  const openAgent = page.getByRole('link', { name: 'Open Agent', exact: true }).first();
  await openAgent.waitFor();
  assert.equal(await page.locator('.home-actions a').nth(1).getAttribute('href'), 'workspace.html#flows');
  assert.equal(requested.some(path => /monaco-|^\/agent\//.test(path)), false, 'marketing is independent of the editors');
  await page.getByRole('button', { name: 'Flows', exact: true }).click();
  await page.getByRole('button', { name: 'Enlarge preview' }).click();
  await page.getByRole('dialog').waitFor();
  await page.keyboard.press('Escape');
  await openAgent.click();
  await page.waitForURL('**/workspace.html#agent');
  assert.ok(await page.evaluate(() => crossOriginIsolated), 'workspace needs COOP and COEP');
  const agent = page.frameLocator('iframe[title="OAIY Agent"]');
  const command = agent.getByLabel('Terminal command');
  // Project storage hydrates after the editor chrome mounts. The example
  // buttons appear when the project's actual files are ready.
  await agent.getByRole('button', { name: 'python hello.py', exact: true }).waitFor();
  assert.equal(requested.some(path => path === '/app.html'), false, 'the second editor loads on demand');
  await agent.getByRole('button', { name: 'python hello.py', exact: true }).click();
  await command.press('Enter');
  await agent.getByText(/mean temperature: 19\.8/).first().waitFor();
  // Check the network response directly, without the service worker rewriting
  // headers. A CDN may reuse a Chromium cache entry for the next WebKit user.
  const sandbox = requested.find(path => /^\/agent\/assets\/worker-.*\.js$/.test(path));
  assert.ok(sandbox, 'the Python sandbox started a worker');
  for (const ua of ['AppleWebKit/537.36 Chrome/135.0', 'AppleWebKit/605.1.15 Safari/605.1.15']) {
    const response = await page.request.head(sandbox, { headers: { 'User-Agent': ua } });
    assert.ok(response.ok(), sandbox);
    assert.equal(response.headers()['cross-origin-embedder-policy'], 'require-corp', ua);
  }
  await command.fill('pwd');
  console.log('Agent opened, loaded Zipp from /agent/ and ran the Python example');

  const nav = page.getByRole('navigation', { name: 'Workspace' });
  await nav.getByRole('link', { name: 'Flows' }).click();
  const flows = page.frameLocator('iframe[title="OAIY Flows"]');
  await flows.getByLabel('Name for the example').fill('OAIY');
  await flows.getByRole('button', { name: 'Open example flow' }).click();
  await flows.getByRole('button', { name: 'Run the flow', exact: true }).click();
  await flows.getByRole('dialog').getByRole('button', { name: 'Run', exact: true }).click();
  await flows.locator('.react-flow__node').getByText('Hello, OAIY!', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await flows.locator('html.light').waitFor();
  await nav.getByRole('link', { name: 'Agent' }).click();
  await agent.locator('html[data-theme="light"]').waitFor();
  assert.equal(await command.inputValue(), 'pwd', 'switching tools keeps in-progress work');
  await page.goBack();
  await page.waitForURL('**/workspace.html#flows');
  await flows.getByText('Hello, OAIY!', { exact: true }).first().waitFor();
  console.log('Flows ran a custom example. History, theme sync and drafts survived switching');
  for (const width of [1024, 800, 390, 320]) {
    await page.setViewportSize({ width, height: 740 });
    for (const name of ['Agent', 'Flows']) {
      const link = nav.getByRole('link', { name });
      await link.click();
      const frame = page.frameLocator(`iframe[title="OAIY ${name}"]`);
      await frame.locator('body').waitFor();
      assert.ok(await frame.locator('body').evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${name} overflows at ${width}`);
      assert.ok(await page.locator('aside').evaluate(el => el.scrollWidth <= el.clientWidth + 1), `navigation overflows at ${width}`);
    }
  }
  await page.goto('/workspace.html#flows');
  await page.reload();
  await flows.getByRole('button', { name: 'Toggle the flows rail' }).waitFor();
  assert.equal(await page.locator('iframe[title="OAIY Agent"]').count(), 0);
  const scopes = await page.evaluate(async () => (await navigator.serviceWorker.getRegistrations()).map(r => new URL(r.scope).pathname));
  assert.ok(scopes.includes('/agent/') && scopes.includes('/app.html'), JSON.stringify(scopes));
  assert.deepEqual(errors, []);
  console.log('Responsive navigation, direct routes and service worker scopes passed');
} finally {
  await browser.close();
}
