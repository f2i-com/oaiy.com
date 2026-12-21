/**
 * Run with the web dev or preview server, e.g.
 *   node tests/flows-first-run.mjs http://localhost:5173
 *
 * Start with empty storage. The first run exercises the real Zipp worker
 * and its response headers, without a model, Desktop or external requests.
 */
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const site = new URL(process.argv[2] || 'http://localhost:5173');
const browser = await chromium.launch();
try {
  for (const embedded of [false, true]) {
    const page = await browser.newPage({ viewport: { width: 1400, height: 850 } });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(url => /^https?:$/.test(url.protocol) && url.origin !== site.origin, route => route.abort());
    await page.goto(new URL(embedded ? '/workspace.html#flows' : '/app.html', site).href);
    const editor = embedded ? page.frameLocator('iframe[title="OAIY Flows"]') : page;
    const button = (name) => editor.getByRole('button', { name, exact: true });
    await editor.getByLabel('Name for the example').fill('Mia');
    await editor.getByText('Hello, Mia!', { exact: true }).waitFor();

    // A rail docked on desktop should never open over the menu on rotation.
    await page.setViewportSize({ width: 320, height: 640 });
    await button('Toggle the flows rail').click();
    await button('Collapse the flows panel').waitFor();
    // The accessible dialog moves focus on the next animation frame. Wait
    // for it to actually receive keyboard input before sending Escape.
    await editor.locator('[data-testid="flows-rail"]:focus-within').waitFor({ timeout: 5000 });
    await page.keyboard.press('Escape');
    await button('Collapse the flows panel').waitFor({ state: 'hidden' });
    await button('Open example flow').click();
    await button('Run the flow').click();
    const run = editor.getByRole('dialog');
    assert.equal(await run.getByLabel('Name', { exact: true }).inputValue(), 'Mia');
    await run.getByRole('button', { name: 'Run', exact: true }).click();
    await editor.locator('.react-flow__node').getByText('Hello, Mia!', { exact: true }).waitFor();
    assert.ok(await editor.getByRole('toolbar').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
    await button('Open navigation').click();
    await button('Queue').click();
    await button('Output').click();
    assert.match(await editor.getByTestId('queue-page').innerText(), /Hello, Mia!/);
    await button('Open navigation').click();
    await button('Data').click();
    await button('SQL').click();
    await editor.getByLabel('SQL query').fill('SELECT 42 AS answer');
    await button('Run').click();
    const answer = editor.getByRole('cell', { name: '42' });
    await answer.scrollIntoViewIfNeeded();
    await answer.click();
    await button('Close cell inspector').click();
    await page.setViewportSize({ width: 1400, height: 850 });
    await button('Collapse the flows panel').waitFor();
    assert.deepEqual(errors, []);
    await page.close();
    console.log(`First flow, Queue, Data and mobile navigation passed (${embedded ? 'workspace' : 'standalone'})`);
  }
} finally {
  await browser.close();
}
