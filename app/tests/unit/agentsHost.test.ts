// The preview's side of an app that asks AI models through OAIY (src/preview/agentsHost.ts), against a stand-in OAIY.
// (With the desktop's own code and SoftN's own frame: tests/e2e/agents.mjs.)
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentsHost, type PreviewedApp } from '../../src/preview/agentsHost';

const app: PreviewedApp = { key: 'p1:', id: 'duel', name: 'Duel', project: 'My project' };
const question = { schemaVersion: 1, app: { id: 'bank', name: 'Your bank' }, agents: [{ id: 'red' }] };
let sent: { call: string; token: string | undefined; body: Record<string, unknown> | undefined }[];
let answers: Record<string, [number, unknown]>;
let host: AgentsHost;

beforeEach(() => {
  sent = [];
  answers = {
    'POST /api/ai/orchestration/requests': [200, { requestId: 'ask_1', code: 'AB12', status: 'pending' }],
    'GET /api/orchestration/requests/ask_1': [200, { status: 'pending' }],
    'GET /api/orchestration/session': [200, { app: { id: 'duel' } }],
    'POST /api/orchestration/runs': [200, { runId: 'run_1' }],
  };
  vi.stubGlobal('fetch', async (url: string, init: { method: string; headers: Record<string, string>; body?: string }) => {
    const call = `${init.method} ${url.replace('http://oaiy', '')}`;
    sent.push({ call, token: init.headers.authorization, body: init.body ? JSON.parse(init.body) : undefined });
    const [status, body] = answers[call.split('?')[0]] ?? [404, null];
    return new Response(JSON.stringify(body), { status });
  });
  host = new AgentsHost(() => ({ origin: 'http://oaiy', token: 'owner' }));
});
afterEach(() => vi.unstubAllGlobals());

const ask = (of = app, body: unknown = question) => host.answer(of, { method: 'POST', path: '/requests', body });
const letIn = async (of = app) => {
  await ask(of);
  answers['GET /api/orchestration/requests/ask_1'] = [200, { status: 'approved', token: 'oaiyorc_secret' }];
  return host.answer(of, { method: 'GET', path: '/requests/ask_1' });
};

describe('AgentsHost', () => {
  it('asks for the app under the name this page knows it by, whatever it calls itself', async () => {
    expect((await ask()).body).toEqual({ requestId: 'ask_1', code: 'AB12', status: 'pending' });
    expect(sent[0]).toEqual({ call: 'POST /api/ai/orchestration/requests', token: 'Bearer owner', body: { ...question, app: { id: 'duel', name: 'Duel' }, project: 'My project' } });
  });

  it('asks the same question once while it waits, as an app does that was opened afresh', async () => {
    await ask();
    expect((await ask()).body).toEqual({ requestId: 'ask_1', code: 'AB12', status: 'pending' });
    expect(sent.filter((s) => s.call.startsWith('POST'))).toHaveLength(1);
    await ask(app, { ...question, budgetUsd: 1 });
    expect(sent.filter((s) => s.call.startsWith('POST'))).toHaveLength(2);
  });

  it('does not ask the person again when they approved while the app was opened afresh', async () => {
    answers['POST /api/ai/orchestration/requests'] = [200, { requestId: 'ask_1', code: 'AB-12', status: 'pending' }];
    const first = await host.answer(app, { method: 'POST', path: '/requests', body: question });
    answers['GET /api/orchestration/requests/ask_1'] = [200, { status: 'approved', token: 'oaiyorc_secret' }];
    expect(await host.answer(app, { method: 'POST', path: '/requests', body: question })).toEqual(first);
    expect(sent.filter((s) => s.call.startsWith('POST'))).toHaveLength(1);
    expect(await host.answer(app, { method: 'GET', path: '/requests/ask_1' })).toEqual({ status: 200, body: { status: 'approved' } });
  });

  it('keeps the token, sends it with the app’s own calls, and never tells the app', async () => {
    expect((await host.answer(app, { method: 'GET', path: '/session' })).status).toBe(401);
    expect(await letIn()).toEqual({ status: 200, body: { status: 'approved' } });
    await host.answer(app, { method: 'POST', path: '/runs', body: { requestId: 'g', appId: 'bank' } });
    expect(sent.at(-1)).toEqual({ call: 'POST /api/orchestration/runs', token: 'Bearer oaiyorc_secret', body: { requestId: 'g', appId: 'duel' } });
    // Another app of the same project, and the same one in another, have none of it.
    expect((await host.answer({ ...app, key: 'p1:sub' }, { method: 'GET', path: '/session' })).status).toBe(401);
  });

  it('reaches the app’s session and runs and nothing else of OAIY', async () => {
    await letIn();
    const before = sent.length;
    for (const path of ['/../ai/providers', '/runs/../../ai/orchestration', '/runs/x/../../../ai', '//evil.example', '/v1/models', '', '/session?x=/..', '/runs/run_1/decisions/a/b', 'http://evil.example/', '/runs/run_1#x', '/requests/ask_2']) {
      expect((await host.answer(app, { method: 'GET', path })).status, path).toBe(404);
    }
    expect((await host.answer(app, { method: 'DELETE', path: '/runs/run_1' })).status).toBe(404);
    expect(sent).toHaveLength(before);
  });

  it('has pictures made and taken back for the app, and gives it those of its runs', async () => {
    await letIn();
    answers['POST /api/orchestration/runs/run_1/pictures'] = [200, { status: 'queued', queue: { ahead: 1, paused: false } }];
    answers['GET /api/orchestration/runs/run_1/pictures/pic_1'] = [200, { url: 'data:image/png;base64,AA==' }];
    answers['POST /api/orchestration/runs/run_1/decisions/p1/cancel'] = [200, { status: 'cancelled' }];
    const wish = { requestId: 'p1', agentId: 'painter', prompt: 'a cat' };
    expect((await host.answer(app, { method: 'POST', path: '/runs/run_1/pictures?waitSeconds=0', body: wish })).body).toMatchObject({ status: 'queued' });
    expect(sent.at(-1)).toMatchObject({ body: wish, token: 'Bearer oaiyorc_secret' });
    expect((await host.answer(app, { method: 'GET', path: '/runs/run_1/pictures/pic_1?as=url' })).body).toEqual({ url: 'data:image/png;base64,AA==' });
    expect((await host.answer(app, { method: 'POST', path: '/runs/run_1/decisions/p1/cancel' })).status).toBe(200);
    for (const path of ['/runs/run_1/pictures/../x', '/runs/run_1/pictures/a/b', '/runs/run_1/decisions/p1/cancel/x']) expect((await host.answer(app, { method: 'GET', path })).status, path).toBe(404);
  });

  it('forgets a session OAIY has ended', async () => {
    await letIn();
    answers['GET /api/orchestration/session'] = [401, { error: { code: 'session_ended', message: 'no' } }];
    expect((await host.answer(app, { method: 'GET', path: '/session' })).status).toBe(401);
    const before = sent.length;
    await host.answer(app, { method: 'GET', path: '/session' });
    expect(sent).toHaveLength(before);
  });

  it('takes a web app’s requests to these routes, and leaves its others alone', async () => {
    expect(await host.request(app, { url: '/api/items' })).toBeNull();
    const answer = await host.request(app, { url: '/api/orchestration/requests', options: { method: 'POST', body: JSON.stringify(question) } });
    expect(answer?.status).toBe(200);
    expect((await host.request(app, { url: '/api/orchestration/requests', options: { method: 'POST', body: '{' } }))?.status).toBe(400);
  });

  it('says so where there is no OAIY, one that does not answer, or one too old for it', async () => {
    expect((await new AgentsHost(() => null).answer(app, { path: '/session' })).body).toMatchObject({ error: { code: 'no_oaiy' } });
    answers['POST /api/ai/orchestration/requests'] = [404, null];
    expect((await ask()).body).toMatchObject({ error: { code: 'no_oaiy', message: 'this OAIY is older than its orchestration: update it' } });
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch'); });
    expect((await ask()).body).toMatchObject({ error: { code: 'no_oaiy' } });
  });
});
