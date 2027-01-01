// Execute the extracted headless distribution with no system Node/npm on PATH.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import { drawAcceptedToken } from './smoke-token.mjs';

const root = path.resolve(process.argv[2]);
const server = path.join(root, process.platform === 'win32' ? 'oaiy-server.exe' : 'oaiy-server');
const inventory = JSON.parse(fs.readFileSync(path.join(root, 'distribution.json'), 'utf8'));
for (const file of inventory.files) {
  const full = path.resolve(root, file.path);
  assert.ok(full.startsWith(root + path.sep));
  assert.equal(createHash('sha256').update(fs.readFileSync(full)).digest('hex'), file.sha256, file.path);
}
const data = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-smoke-'));
const socket = net.createServer();
socket.listen(0, '127.0.0.1');
await once(socket, 'listening');
const port = socket.address().port;
await new Promise(resolve => socket.close(resolve));
const baseEnv = {
  PATH: process.platform === 'win32' ? path.join(process.env.SystemRoot, 'System32') : path.join(data, 'empty-path'),
  SystemRoot: process.env.SystemRoot, TEMP: data, TMP: data, TMPDIR: data,
  USERPROFILE: data, HOME: data, APPDATA: data, LOCALAPPDATA: data,
  OAIY_DATA_DIR: data, OAIY_SERVER_PORT: String(port),
};
// What the server requires of OAIY_SERVER_TOKEN: 32 to 256 printable characters, worth 128 bits by an estimate from the
// alphabet and with no common pattern (no word like `test`, no run like `1234`, no phrase): a guard against the obvious.
// A random token is nearly always taken, and now and then it is not (`0000`, `1234` and a repeat are in what random text
// has: one time in 10,000 for 43 base64url characters), so it is drawn until the server's own `check` takes it.
const token = drawAcceptedToken((candidate) => spawnSync(server, ['check'], {
  cwd: root, env: { ...baseEnv, OAIY_SERVER_TOKEN: candidate }, encoding: 'utf8', windowsHide: true, timeout: 30000,
}));
// A stand-in for the engines (their control page, and a gateway with one model), no model behind it: a flow's AI call
// comes back through this server on the run's own credential, the one thing a logic block never shows.
const asked = [];
const engines = http.createServer((req, res) => {
  let body = '';
  req.on('data', chunk => { body += chunk; });
  req.on('end', () => {
    const answer = (status, value) => {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(value));
    };
    if (req.url === '/api/state') return answer(200, { gateway_url: `http://127.0.0.1:${engines.address().port}/gw` });
    if (req.url === '/gw/v1/discovery') {
      return answer(200, {
        endpoints: [{ name: 'chat', path: '/v1/chat/completions', spec: 'openai' }],
        models: { llm: [{ id: 'stand-in', default: true, files_present: true }] }, defaults: { llm: 'stand-in' },
      });
    }
    if (req.url === '/gw/v1/chat/completions') {
      asked.push(JSON.parse(body));
      return answer(200, { id: 'c', object: 'chat.completion', choices: [{ index: 0, message: { role: 'assistant', content: 'stand-in answer' }, finish_reason: 'stop' }] });
    }
    answer(404, { error: 'not here' });
  });
});
engines.listen(0, '127.0.0.1');
await once(engines, 'listening');
const env = { ...baseEnv, OAIY_SERVER_TOKEN: token, OAIY_ENGINES_UI: `http://127.0.0.1:${engines.address().port}` };
const child = spawn(server, [], { cwd: root, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
let logs = '';
child.stdout.on('data', chunk => { logs = (logs + chunk).slice(-12000); });
child.stderr.on('data', chunk => { logs = (logs + chunk).slice(-12000); });
const base = `http://127.0.0.1:${port}`;
async function request(route, body, method = body ? 'POST' : 'GET') {
  const response = await fetch(base + route, {
    method, headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(10000),
  });
  const result = await response.json();
  assert.ok(response.ok, `${route}: ${response.status} ${JSON.stringify(result)}`);
  return result;
}
try {
  let ready = false;
  for (let i = 0; i < 100; i++) {
    try { await request('/api/health'); ready = true; break; } catch { await delay(100); }
    if (child.exitCode !== null) throw new Error(`Server exited ${child.exitCode}: ${logs}`);
  }
  assert.ok(ready, `Server never became ready: ${logs}`);
  const node = await request('/api/node');
  assert.equal(node.source, 'bundled');
  assert.equal(node.available, true);
  // No credential, whatever the Origin says (a browser page's, the desktop's): refused. The server is built with the web
  // login, whose mode is `scoped`, and that says 401 (who are you?) where `legacy` said 403.
  for (const origin of [undefined, 'https://oaiy.com', 'tauri://localhost']) {
    const response = await fetch(base + '/api/config', { headers: origin ? { Origin: origin } : {} });
    assert.ok([401, 403].includes(response.status), `${origin ?? 'no Origin'}: ${response.status}`);
  }
  await request('/api/bridge/flows/audit-smoke', {
    nodes: [
      // `typeof process` is the smoke assertion for the engine: a flow on the
      // ZIPP VM has no Node process object; a flow the host ran itself would.
      { id: 'value', type: 'logic_block', position: { x: 0, y: 0 }, data: { code: 'return { message: "audit-ok", host: typeof process };' } },
      { id: 'out', type: 'output', position: { x: 100, y: 0 }, data: { value: '$nodes.value' } },
    ], edges: [{ id: 'edge', source: 'value', target: 'out' }],
  }, 'PUT');
  const input = { protocol: 'oaiy-bridge/1', caller: { product: 'audit-smoke' }, flowId: 'audit-smoke',
    correlationId: 'audit-smoke', idempotencyKey: 'audit-smoke', timeoutMs: 10000, mode: 'async' };
  let run = await request('/api/bridge/runs', input);
  for (let i = 0; i < 120 && !['succeeded', 'failed', 'cancelled', 'timed_out'].includes(run.status); i++) {
    await delay(100);
    run = await request(`/api/bridge/runs/${run.runId}`);
  }
  assert.equal(run.status, 'succeeded', JSON.stringify(run));
  // `run.output` is the CLI's whole payload; the flow's own answer is its `output`.
  assert.equal(run.output.output.message, 'audit-ok', JSON.stringify(run.output));
  assert.equal(run.output.output.host, 'undefined', `the flow ran outside the ZIPP VM: ${JSON.stringify(run.output)}`);
  assert.equal(run.output.engine, 'zipp', JSON.stringify(run.output));
  const duplicate = await request('/api/bridge/runs', input);
  assert.equal(duplicate.runId, run.runId);
  assert.equal(duplicate.idempotent, true);
  // A flow with an AI node, which the server runs and whose process calls back. The release's mode is `scoped`, where the
  // internal token of `legacy` is no credential: this answered 401 and the run failed, with no model involved.
  await request('/api/bridge/flows/audit-smoke-ai', {
    nodes: [
      { id: 'prompt', type: 'input_text', position: { x: 0, y: 0 }, data: { value: 'Say something.' } },
      { id: 'ask', type: 'ai_llm', position: { x: 200, y: 0 }, data: { service: 'engine:llm', model: '', maxTokens: 16, enableThinking: false } },
      { id: 'out', type: 'output', position: { x: 400, y: 0 }, data: { value: '$nodes.ask' } },
    ], edges: [
      { id: 'in', source: 'prompt', target: 'ask', sourceHandle: 'text', targetHandle: 'prompt' },
      { id: 'edge', source: 'ask', target: 'out', sourceHandle: 'response' },
    ],
  }, 'PUT');
  let chat = await request('/api/bridge/runs', { ...input, flowId: 'audit-smoke-ai', correlationId: 'audit-smoke-ai', idempotencyKey: 'audit-smoke-ai' });
  for (let i = 0; i < 300 && !['succeeded', 'failed', 'cancelled', 'timed_out'].includes(chat.status); i++) {
    await delay(100);
    chat = await request(`/api/bridge/runs/${chat.runId}`);
  }
  assert.equal(chat.status, 'succeeded', JSON.stringify(chat));
  assert.equal(asked.length, 1, `the AI call reached the engines once: ${JSON.stringify(asked)}`);
  assert.match(JSON.stringify(chat.output), /stand-in answer/, JSON.stringify(chat.output));
  console.log('PASS: packaged Node discovery, authenticated HTTP, real CLI flow output on ZIPP (no process object), duplicate run recovery, an AI node through the server on the run\'s own credential');
} finally {
  const exited = once(child, 'exit');
  child.kill();
  if (child.exitCode === null) await exited;
  await new Promise(resolve => engines.close(resolve));
  // Only this invocation's unique directory under the system temp root is removable.
  assert.equal(path.dirname(data), path.resolve(os.tmpdir()));
  assert.ok(path.basename(data).startsWith('oaiy-smoke-'));
  fs.rmSync(data, { recursive: true, force: true });
}

// The whole of it, as a person has it: a new data folder, the engines this download carries (no stand-in, and no model),
// the dashboard's pages, and the MCP server.
const whole = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-smoke-'));
async function freePort() {
  const held = net.createServer().listen(0, '127.0.0.1');
  await once(held, 'listening');
  const { port: free } = held.address();
  await new Promise(resolve => held.close(resolve));
  return free;
}
const [api, ui, gateway] = [await freePort(), await freePort(), await freePort()];
fs.mkdirSync(path.join(whole, 'engines'));
fs.writeFileSync(path.join(whole, 'engines', 'oaiy-studio.json'), JSON.stringify({
  ui: { host: '127.0.0.1', port: ui, open: 'none' }, gateway: { host: '127.0.0.1', port: gateway },
}));
const wholeEnv = { ...baseEnv, OAIY_DATA_DIR: whole, OAIY_SERVER_PORT: String(api), OAIY_ENGINES: 'launch', OAIY_VOICE_GATEWAY: 'off' };
// (what the installer and its owner type: a login, and a token for an MCP client; neither is printed here)
const typed = (...args) => {
  const done = spawnSync(server, args, { cwd: root, env: wholeEnv, encoding: 'utf8', windowsHide: true, timeout: 30000 });
  assert.equal(done.status, 0, `oaiy-server ${args.slice(0, 3).join(' ')}: ${done.stderr}`);
  return done.stdout;
};
typed('auth', 'init', '--generate', '--new-folder');
// (the data folder is said first, and its path is as long as a token on Windows)
const tokenOf = (...args) => typed('auth', 'token', 'create', ...args).split(/\s+/).find(word => word.length > 30 && !/[\\/]/.test(word));
const lookToken = tokenOf('--preset', 'readonly', '--scope', 'control.read');
assert.ok(lookToken, 'the console gives a token before the server runs');
const full = spawn(server, [], { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], env: { ...wholeEnv, OAIY_SERVER_TOKEN: token } });
let said = '';
full.stdout.on('data', chunk => { said = (said + chunk).slice(-12000); });
full.stderr.on('data', chunk => { said = (said + chunk).slice(-12000); });
const get = (port, route, headers = {}) => new Promise((resolve, reject) => {
  http.get({ host: '127.0.0.1', port, path: route, headers, timeout: 10000 }, (res) => {
    let body = '';
    res.setEncoding('utf8').on('data', chunk => { body += chunk; }).on('end', () => resolve({ status: res.statusCode, headers: res.headers, body }));
  }).on('error', reject).on('timeout', function late() { this.destroy(new Error(`${route}: no answer in 10 s`)); });
});
try {
  const mine = { Authorization: `Bearer ${token}` };
  let engine = {};
  for (let i = 0; i < 300 && engine.running !== true; i++) {
    if (full.exitCode !== null) throw new Error(`Server exited ${full.exitCode}: ${said}`);
    try { engine = JSON.parse((await get(api, '/api/engines', mine)).body); } catch { /* not listening yet */ }
    await delay(100);
  }
  assert.equal(engine.running, true, `the engines in the download did not start: ${said}`);
  const control = await get(ui, '/');
  assert.equal(control.status, 200);
  assert.match(control.body, /<html/i, 'the engines\' own page');
  assert.equal((await get(gateway, '/v1/discovery')).status, 200, 'the gateway answers');
  const dashboard = await get(api, '/', { Host: `dash.oaiy.localhost:${api}` });
  assert.equal(dashboard.status, 200, dashboard.body.slice(0, 300));
  const script = dashboard.body.match(/src="(\/assets\/[^"]+\.js)"/)?.[1];
  assert.ok(script, `the dashboard names its script: ${dashboard.body.slice(0, 600)}`);
  assert.match((await get(api, script, { Host: `dash.oaiy.localhost:${api}` })).headers['content-type'], /javascript/);
  // (as the guide has it done: while the server runs)
  const mcpToken = tokenOf('--preset', 'mcp');
  assert.ok(mcpToken, 'the console gives a token while the server runs');
  const mcp = async (bearer, method, params) => {
    const res = await fetch(`http://127.0.0.1:${api}/api/mcp`, {
      method: 'POST', headers: { Authorization: `Bearer ${bearer}`, 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(20000),
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
    });
    return { status: res.status, body: await res.json() };
  };
  const hello = { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'smoke', version: '1' } };
  assert.equal((await mcp(token, 'initialize', hello)).status, 403, 'the plain server token is not an MCP client');
  assert.ok((await mcp(mcpToken, 'initialize', hello)).body.result?.serverInfo, 'MCP says hello');
  const tools = (await mcp(mcpToken, 'tools/list', {})).body.result.tools;
  const status = await mcp(mcpToken, 'tools/call', { name: 'status', arguments: {} });
  assert.ok(status.body.result && !status.body.result.isError, JSON.stringify(status.body).slice(0, 400));
  const looks = (await mcp(lookToken, 'tools/list', {})).body.result.tools;
  assert.ok(looks.length > 10 && looks.every(tool => tool.annotations.readOnlyHint), 'a token that only looks is offered only what looks');
  const change = await mcp(lookToken, 'tools/call', { name: 'flow_delete', arguments: { id: 'nothing' } });
  assert.ok(change.body.result?.isError || change.body.error, 'and is refused the rest');
  console.log(`PASS: its own engines, their page and gateway, the dashboard, MCP with a token of its own (${tools.length} tools; ${looks.length} for one that only looks: ${looks.map(t => t.name).join(' ')})`);
} finally {
  const exited = once(full, 'exit');
  full.kill();
  if (full.exitCode === null) await exited;
  // (nothing it started is left holding a port)
  let left = true;
  for (let i = 0; i < 50 && left; i++) {
    left = await get(gateway, '/v1/discovery').then(() => true, () => false);
    if (left) await delay(100);
  }
  fs.rmSync(whole, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  assert.equal(left, false, 'the engines outlived the server');
}
