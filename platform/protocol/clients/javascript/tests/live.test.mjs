// The client against the desktop's own code, over HTTP: a business' enquiry goes from reception to sales, as an app of
// FormLogic's would run it, on synthetic records. Each agent has its own model and sees only what it is handed; a person
// approves what leaves the business; what is asked or sent twice happens once.
//   node --test platform/protocol/clients/javascript/tests/live.test.mjs
import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import '../oaiy-agents.js';
import { standIn } from './stand-in.mjs';

const { OaiyAgents } = globalThis;
let oaiy;
before(async () => { oaiy = await standIn(); });
after(() => oaiy?.stop());

/** Requests as a page of the business' app sends them. */
const page = (url, init) => fetch(url, { ...init, headers: { ...init.headers, origin: 'https://app.formlogic.example' } });
const agents = [{ id: 'reception', label: 'Reception', wants: { work: 'quick', where: 'local' } }, { id: 'sales', label: 'Sales' }];
const connect = (client, more) => client.connect({ app: { id: 'enquiries', name: 'Enquiries' }, purpose: 'Answers repair enquiries.', agents, budgetUsd: 1, onCode: (code) => oaiy.letIn(code, ['sales']), ...more });

/** The app's rules: the only code that changes its records. A step that its state does not allow is refused. */
function apply(state, { action, arguments: given }) {
  if (action === 'log_ticket' && !state.ticket) return { ...state, ticket: { id: 'T-1', urgency: given.urgency } };
  if (action === 'draft_quote' && state.ticket && !state.quote) return { ...state, quote: { ticket: given.ticket, price: given.price, sent: false } };
  return null;
}

test('a picture is made, two more queue behind it and one is taken back, and another agent is asked about the first', async () => {
  const client = OaiyAgents.http({ origin: oaiy.origin, fetch: page });
  const session = await client.connect({
    app: { id: 'studio', name: 'Studio' }, agents: [{ id: 'painter', wants: { work: 'picture' } }, { id: 'critic', wants: { work: 'look' } }], onCode: (code) => oaiy.letIn(code),
  });
  assert.deepEqual([session.agents.map((a) => a.work), session.capabilities.pictures, session.capabilities.queue], [['picture', 'look'], true, true]);
  const run = await client.openRun({ requestId: 'poster', appId: 'studio', schemaVersion: 1, agents: [{ id: 'painter' }, { id: 'critic' }] });
  const wish = (n) => ({ requestId: `p${n}`, agentId: 'painter', prompt: `a lighthouse, ${n}`, size: '96x64' });
  const places = [];
  const first = run.picture(wish(1), { wait: false });
  await first;
  const [second, third] = [await run.picture(wish(2), { wait: false }), await run.picture(wish(3), { wait: false })];
  assert.deepEqual([second.queue?.ahead, third.queue?.ahead], [1, 2]);
  assert.equal((await run.withdraw('p2')).status, 'cancelled');
  const made = await run.wait('p3', { onWait: (queue) => places.push(queue && queue.ahead) });
  assert.deepEqual([made.status, places.includes(1), places.at(-1)], ['decided', true, null]);
  const { id, width, height, type } = (await run.wait('p1')).pictures[0];
  assert.deepEqual([width, height, type], [96, 64, 'image/png']);
  const url = await run.pictureUrl(id);
  assert.match(url, /^data:image\/png;base64,/);
  // Shown to another agent by its name, or as what it is.
  for (const [i, image] of [id, url].entries()) {
    const said = await run.decide({ requestId: `look-${i}`, stepId: `look-${i}`, agentId: 'critic', stateVersion: 0, images: [image], allowedActions: [{ name: 'rate', arguments: { verdict: { type: 'string', enum: ['good', 'poor'] } } }] });
    assert.deepEqual([said.status, said.action, said.model.answered], ['decided', 'rate', oaiy.local], JSON.stringify(said));
  }
  await client.end();
});

test('reception logs an enquiry and sales quotes for it, once each, and it replays with the models off', async () => {
  const client = OaiyAgents.http({ origin: oaiy.origin, fetch: page });
  const session = await connect(client);
  // What each agent is, and not which model it will have: that is OAIY's to choose, and said with each answer.
  assert.deepEqual(session.agents, [{ id: 'reception', label: 'Reception', work: 'quick', where: 'local' }, { id: 'sales', label: 'Sales', work: 'everyday', where: 'any' }]);
  const open = { requestId: 'enquiry-1', appId: 'enquiries', schemaVersion: 1, agents: [{ id: 'reception', instructions: 'Log what the caller needs.' }, { id: 'sales', instructions: 'Quote from the price list.' }] };
  const run = await client.openRun(open);
  let state = { ticket: null, quote: null };
  let version = 0;
  const step = async (question) => {
    const d = await run.decide({ stateVersion: version, ...question });
    assert.equal(d.status, 'decided', JSON.stringify(d));
    const next = apply(state, d);
    assert.ok(next, `the rules refuse ${d.action}`);
    state = next;
    await run.commit(d, ++version, OaiyAgents.hash(state));
    return d;
  };

  const call = { id: 'call-1', to: ['reception'], data: { caller: 'Sam Example', phone: '+00 000 0000', says: 'My boiler is leaking.' } };
  const logged = await step({ requestId: 'log-1', stepId: 'log', agentId: 'reception', visibleEvents: [call], allowedActions: [{ name: 'log_ticket', arguments: { urgency: { type: 'string', enum: ['low', 'high'] } } }] });
  assert.equal(logged.model.answered, oaiy.local);
  // Sales is handed the ticket and what the customer approved of, not the call; OAIY refuses the call if the app slips.
  const quote = (more) => ({ requestId: 'quote-1', stepId: 'quote', agentId: 'sales', visibleEvents: [{ id: 'handoff-1', data: { ticket: 'T-1', job: 'leaking boiler' } }], allowedActions: [{ name: 'draft_quote', arguments: { ticket: { type: 'string', enum: ['T-1'] }, price: { type: 'number', minimum: 120, maximum: 400 } } }], ...more });
  await assert.rejects(run.decide({ stateVersion: version, ...quote({ requestId: 'slip', visibleEvents: [call] }) }), { code: 'event_not_for_agent' });
  const quoted = await step(quote());
  assert.deepEqual([quoted.model.answered, quoted.arguments], [oaiy.hosted, { ticket: 'T-1', price: 120 }]);

  // The app is closed in the middle and asks all of it again: the same answers, and nothing is asked or paid for twice.
  const [asked, spent] = [await oaiy.asked(), (await client.session()).spentUsd];
  const again = await client.openRun(open);
  assert.equal(again.id, run.id);
  assert.deepEqual((await again.decide({ stateVersion: 1, ...quote() })).arguments, quoted.arguments);
  await again.commit(quoted, 2, OaiyAgents.hash(state));
  assert.deepEqual([await oaiy.asked(), (await client.session()).spentUsd], [asked, spent]);
  assert.ok(spent > 0);

  // A quote made of a ticket that has changed since is not one to act on.
  await assert.rejects(run.decide({ stateVersion: 0, ...quote({ requestId: 'stale', stepId: 'late' }) }), { code: 'stale_state' });

  await oaiy.stopModels();
  const replay = await run.replay();
  const played = await OaiyAgents.play(replay, { ticket: null, quote: null }, (s, d) => apply(s, d));
  assert.deepEqual([played.same, played.state], [true, state]);
  assert.ok(!JSON.stringify(replay).includes('Sam Example') && !JSON.stringify(replay).includes(client.token));

  // The run is stopped, the session given up: neither asks anything any more.
  assert.equal((await run.cancel()).status, 'cancelled');
  await assert.rejects(run.decide({ stateVersion: version, ...quote({ requestId: 'after', stepId: 'after' }) }), { code: 'run_over' });
  await client.end();
  await assert.rejects(client.session(), { status: 401 });
  await assert.rejects(OaiyAgents.http({ origin: oaiy.origin, token: client.token, fetch: page }).session(), { status: 401 });
});
