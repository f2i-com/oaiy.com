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

test('a replay is played with the app\'s own rules, and says where it goes another way', async () => {
  const add = (state, step) => ({ sum: state.sum + step.arguments.n });
  const steps = [2, 3].map((n, i) => ({ requestId: `r${i}`, arguments: { n }, after: { stateHash: OaiyAgents.hash({ sum: i ? 5 : 2 }) } }));
  assert.deepEqual(await OaiyAgents.play({ steps }, { sum: 0 }, add), { state: { sum: 5 }, same: true, at: null });
  steps[1].arguments.n = 4;
  assert.deepEqual(await OaiyAgents.play({ steps }, { sum: 0 }, add), { state: { sum: 6 }, same: false, at: 'r1' });
});
