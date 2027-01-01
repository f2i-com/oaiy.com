// The client against a stand-in OAIY that answers from a script. (Against the desktop's own code: live.test.mjs.)
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import '../oaiy-agents.js';

const { OaiyAgents } = globalThis;

/** A `fetch` that answers each call from `script`, in order, and notes what it was asked. */
function scripted(script) {
  const asked = [];
  const fetch = async (url, init) => {
    asked.push({ call: `${init.method} ${url}`, body: init.body && JSON.parse(init.body), token: init.headers.authorization });
    const next = script.shift();
    if (next instanceof Error) throw next;
    const [status, body] = next;
    return { status, text: async () => (body === undefined ? '' : JSON.stringify(body)) };
  };
  return { asked, fetch };
}
const soon = async (work) => {
  const real = globalThis.setTimeout;
  globalThis.setTimeout = (fn) => real(fn, 0);
  try { return await work(); } finally { globalThis.setTimeout = real; }
};

test('the hash is SHA-256 of the state with its keys in order, whatever the text and its length', () => {
  for (const state of [null, 0, '', { b: 1, a: [true, null, { d: 2, c: 'é日😀%' }] }, 'x'.repeat(53), 'x'.repeat(54), 'x'.repeat(61), 'x'.repeat(62), 'y'.repeat(5000)]) {
    assert.equal(OaiyAgents.hash(state), createHash('sha256').update(OaiyAgents.canonical(state)).digest('hex'), JSON.stringify(state)?.slice(0, 40));
  }
  assert.equal(OaiyAgents.hash({ a: 1, b: 2, c: undefined }), OaiyAgents.hash({ b: 2, a: 1 }));
  assert.notEqual(OaiyAgents.hash({ a: 1 }), OaiyAgents.hash({ a: '1' }));
});

test('it asks to be let in, shows the code, waits for the answer and then sends its token', async () => {
  const oaiy = scripted([
    [401, { error: { code: 'session_ended', message: 'no' } }], [201, { requestId: 'ask_1', code: 'AB12', status: 'pending' }],
    [200, { status: 'pending' }], [200, { status: 'approved', token: 't0' }], [200, { agents: [{ id: 'red' }] }],
  ]);
  const client = OaiyAgents.http({ origin: 'http://oaiy', fetch: oaiy.fetch });
  const codes = [];
  const session = await soon(() => client.connect({ app: { id: 'duel' }, agents: [{ id: 'red' }], onCode: (c) => codes.push(c) }));
  assert.deepEqual([codes, session.agents[0].id, client.token], [['AB12'], 'red', 't0']);
  assert.deepEqual(oaiy.asked.map((a) => a.token), [undefined, undefined, undefined, undefined, 'Bearer t0']);
  assert.deepEqual(oaiy.asked[1].body, { schemaVersion: 1, app: { id: 'duel' }, agents: [{ id: 'red' }] });
});

test('a session that is there is used again, for the same agents', async () => {
  const oaiy = scripted([[200, { agents: [{ id: 'b' }, { id: 'a' }] }], [200, { agents: [{ id: 'a' }] }], [201, { requestId: 'q', code: 'C' }], [200, { status: 'denied' }]]);
  const client = OaiyAgents.http({ origin: '', token: 't', fetch: oaiy.fetch });
  await client.connect({ app: { id: 'x' }, agents: [{ id: 'a' }, { id: 'b' }] });
  await assert.rejects(soon(() => client.connect({ app: { id: 'x' }, agents: [{ id: 'a' }, { id: 'b' }] })), { code: 'denied' });
});

test('an answer lost on the way is asked for again under the same name, and a refusal is not', async () => {
  const oaiy = scripted([
    [200, { runId: 'run_1' }], new TypeError('fetch failed'), [200, { status: 'running' }], [200, { status: 'queued' }], [200, { status: 'decided', requestId: 'r' }],
    [402, { error: { code: 'over_budget', message: 'that is too much', leftUsd: 0.1 } }],
  ]);
  const run = await OaiyAgents.http({ origin: '', fetch: oaiy.fetch }).openRun({ requestId: 'g' });
  const d = await soon(() => run.decide({ requestId: 'r' }));
  assert.equal(d.status, 'decided');
  assert.deepEqual(oaiy.asked.slice(1).map((a) => a.call), [
    'POST /api/orchestration/runs/run_1/decisions?waitSeconds=15', 'POST /api/orchestration/runs/run_1/decisions?waitSeconds=15',
    'GET /api/orchestration/runs/run_1/decisions/r?waitSeconds=15', 'GET /api/orchestration/runs/run_1/decisions/r?waitSeconds=15',
  ]);
  await assert.rejects(run.decide({ requestId: 'r2' }), { code: 'over_budget', status: 402, leftUsd: 0.1, message: 'that is too much' });
});

test('a refusal in plain words is told as one, at once, and a page of a server that is down is not', async () => {
  const plain = (text, status) => () => new Response(text, { status });
  const ways = {
    http: (fetch) => OaiyAgents.http({ origin: '', fetch }),
    web: (fetch) => OaiyAgents.web({ fetch }),
  };
  for (const [way, connect] of Object.entries(ways)) {
    for (const [answer, calls, said] of [
      [plain('Failed to buffer the request body: length limit exceeded', 413), 1, { code: 'failed', status: 413, message: 'Failed to buffer the request body: length limit exceeded' }],
      [plain('', 413), 1, { code: 'failed', status: 413, message: 'OAIY answered 413' }],
      [plain('<h1>Bad gateway</h1>', 502), 3, { code: 'not_reached', status: 0 }],
    ]) {
      let asked = 0;
      const client = connect(async () => (asked++ ? answer() : new Response('{"agents":[]}')));
      await client.session();
      await assert.rejects(soon(() => client.openRun({ requestId: 'g' })), said, way);
      assert.equal(asked - 1, calls, way);
    }
  }
});

test('a job is left in the queue, looked after and taken back by its name, and its place is told', async () => {
  const oaiy = scripted([
    [200, { runId: 'run_1' }], [200, { status: 'queued', requestId: 'p1', queue: { ahead: 2, paused: false } }],
    [200, { status: 'queued', queue: { ahead: 1, paused: false } }], [200, { status: 'running' }], [200, { status: 'decided', pictures: [{ id: 'pic_1' }] }],
    [200, { url: 'data:image/png;base64,AA==' }], [200, { status: 'cancelled' }],
  ]);
  const run = await OaiyAgents.http({ origin: '', fetch: oaiy.fetch }).openRun({ requestId: 'g' });
  assert.equal((await run.picture({ requestId: 'p1', agentId: 'painter', prompt: 'a cat' }, { wait: false })).queue.ahead, 2);
  const places = [];
  const made = await run.wait('p1', { onWait: (queue) => places.push(queue && queue.ahead) });
  assert.deepEqual([places, await run.pictureUrl(made.pictures[0].id), (await run.withdraw('p2')).status], [[1, null], 'data:image/png;base64,AA==', 'cancelled']);
  assert.deepEqual(oaiy.asked.slice(1).map((a) => a.call.replace('/api/orchestration/runs/run_1', '')), [
    'POST /pictures?waitSeconds=0', 'GET /decisions/p1', 'GET /decisions/p1?waitSeconds=2', 'GET /decisions/p1?waitSeconds=2', 'GET /pictures/pic_1?as=url', 'POST /decisions/p2/cancel',
  ]);
});

test('the person is asked once, though the answer to the asking was lost', async () => {
  const oaiy = scripted([[401, { error: { code: 'no_session', message: 'no' } }], new TypeError('fetch failed'), new TypeError('fetch failed')]);
  await assert.rejects(OaiyAgents.http({ origin: '', fetch: oaiy.fetch }).connect({ app: { id: 'x' }, agents: [{ id: 'a' }] }), { code: 'not_reached' });
  assert.deepEqual(oaiy.asked.map((a) => a.call), ['GET /api/orchestration/session', 'POST /api/orchestration/requests']);
});

test('in a SoftN app the host is asked, and no token is seen', async () => {
  const asked = [];
  const replies = [{ result: { status: 200, body: { agents: [{ id: 'a' }] } } }, { error: 'This app has no connected backend.' }, { error: 'x' }, { error: 'x' }];
  const softn = { backend: { call: (action, input, done) => { asked.push([action, input]); done(replies.shift()); } } };
  const client = OaiyAgents.softn(softn);
  await client.connect({ app: { id: 'x' }, agents: [{ id: 'a' }] });
  assert.deepEqual([asked[0], client.token], [['oaiyAgents', { method: 'GET', path: '/session', body: null }], undefined]);
  await assert.rejects(soon(() => client.session()), { code: 'not_reached' });
});

test('a SoftN app with no host that answers for OAIY asks this computer\'s itself, and holds its own token', async () => {
  const asked = [];
  const answers = [[401, { error: { code: 'no_session' } }], [201, { requestId: 'q', code: 'AB12CD' }], [200, { status: 'approved', token: 'tok' }], [200, { agents: [{ id: 'a' }] }]];
  const softn = {
    backend: { call: (action, input, done) => { asked.push(action); done({ error: 'This app has no connected backend.' }); } },
    net: { fetch: (url, init, done) => {
      asked.push(`${init.method} ${url} ${init.headers.authorization ?? '-'}`);
      const [status, body] = answers.shift() ?? [];
      done(status ? { ok: status < 300, status, body: JSON.stringify(body) } : { error: 'TypeError: Failed to fetch' });
    } },
  };
  const client = OaiyAgents.softn(softn);
  let code;
  await soon(() => client.connect({ app: { id: 'x' }, agents: [{ id: 'a' }], onCode: (c) => { code = c; } }));
  const at = 'http://127.0.0.1:17972/api/orchestration';
  assert.deepEqual([code, client.token], ['AB12CD', 'tok']);
  assert.deepEqual(asked, ['oaiyAgents', `GET ${at}/session -`, `POST ${at}/requests -`, `GET ${at}/requests/q -`, `GET ${at}/session Bearer tok`]);
  await assert.rejects(soon(() => client.session()), { code: 'not_reached', message: /OAIY is not running on this computer, or the browser does not let this site reach it/ });
});

test('a web app asks its own routes where OAIY answers there, and this computer\'s OAIY where something else does, or nothing', async (t) => {
  const direct = [];
  t.mock.method(globalThis, 'fetch', async (url) => { direct.push(url); return new Response(JSON.stringify({ app: 'x', agents: [] })); });
  const answering = (...replies) => ({ asked: 0, async fetch() { this.asked++; const next = replies.shift(); if (next instanceof Error) throw next; return next; } });
  const oaiys = answering(new Response('{"agents":[]}'), new Response('{"error":{"code":"over_budget"}}', { status: 402 }));
  const inside = OaiyAgents.web(oaiys);
  await inside.session();
  await assert.rejects(inside.session(), { code: 'over_budget' });
  assert.deepEqual([oaiys.asked, direct], [2, []]);
  for (const other of [new TypeError('This app has no connected backend.'), new Response('<h1>Not found</h1>', { status: 404 }), new Response('{"error":"no such address"}', { status: 404 }), new Response('{"error":{"code":"not_found"}}', { status: 404 }), new Response('{"ok":true}')]) {
    const theirs = answering(other);
    const outside = OaiyAgents.web(theirs);
    await outside.session();
    await outside.session();
    assert.equal(theirs.asked, 1, 'once it is known who answers, nobody else is asked');
  }
  assert.deepEqual(new Set(direct), new Set(['http://127.0.0.1:17972/api/orchestration/session']));
  assert.equal(direct.length, 10);
});

test('an agent that must stay on this computer from now on is asked about again, not let in as it was', async () => {
  const had = [200, { agents: [{ id: 'a', label: 'A', work: 'everyday', where: 'any' }] }];
  const asking = async (wants) => {
    const oaiy = scripted([had, [201, { requestId: 'q', code: 'AB12CD' }], [200, { status: 'denied' }]]);
    await soon(() => OaiyAgents.http({ origin: '', fetch: oaiy.fetch }).connect({ app: { id: 'x' }, agents: [{ id: 'a', wants }] })).catch((e) => assert.equal(e.code, 'denied'));
    return oaiy.asked.length > 1;
  };
  assert.deepEqual([await asking(undefined), await asking({ where: 'any' }), await asking({ where: 'local' }), await asking({ work: 'quick' })], [false, false, true, true]);
});

test('a replay is played with the app\'s own rules, and says where it goes another way', async () => {
  const add = (state, step) => ({ sum: state.sum + step.arguments.n });
  const steps = [2, 3].map((n, i) => ({ requestId: `r${i}`, arguments: { n }, after: { stateHash: OaiyAgents.hash({ sum: i ? 5 : 2 }) } }));
  assert.deepEqual(await OaiyAgents.play({ steps }, { sum: 0 }, add), { state: { sum: 5 }, same: true, at: null });
  steps[1].arguments.n = 4;
  assert.deepEqual(await OaiyAgents.play({ steps }, { sum: 0 }, add), { state: { sum: 6 }, same: false, at: 'r1' });
});
