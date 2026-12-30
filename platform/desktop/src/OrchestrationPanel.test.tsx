import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { api, push, askPerson } = vi.hoisted(() => ({
  api: { overview: vi.fn(), setPrice: vi.fn(), setRoute: vi.fn(), reroute: vi.fn(), end: vi.fn(), settle: vi.fn(), run: vi.fn(), trial: vi.fn() },
  push: vi.fn(), askPerson: vi.fn(),
}));
vi.mock('./api', () => ({ orchestration: api, API_BASE: 'http://127.0.0.1:17972' }));
vi.mock('./Toasts', () => ({ useToast: () => ({ push }) }));
vi.mock('./ask', () => ({ ask: askPerson }));
import OrchestrationPanel from './OrchestrationPanel';

let container: HTMLDivElement;
let root: Root;
const providers = vi.fn();
const engine = { provider: 'oaiy-engine', name: 'OAIY engine', model: 'small', destination: { kind: 'engine' }, available: true };
const company = { provider: 'co', name: 'A company', model: 'big', destination: { kind: 'cloud', host: 'api.example.com' }, available: true };
const off = { provider: 'near', name: 'Ollama', model: 'llama', destination: { kind: 'thisComputer', host: '127.0.0.1:11434' }, available: false, why: 'Ollama is switched off' };
const way = (c: { provider: string; name: string; model: string; destination: object }) => ({ provider: c.provider, providerName: c.name, model: c.provider === 'oaiy-engine' ? '' : c.model, destination: c.destination });
const price = { provider: 'co', model: 'big', inputUsd: 3, outputUsd: 15, version: 1, setAtMs: 1 };
const routes = (...everyday: (typeof engine)[]) => [
  { work: 'everyday', own: true, models: everyday.map(way) },
  { work: 'quick', own: false, models: everyday.map(way) },
  { work: 'careful', own: false, models: everyday.map(way) },
];
const session = (more: object = {}) => ({
  id: 's1', app: { id: 'duel', name: 'Duel' }, from: { kind: 'program' }, live: true, cloud: false, createdAtMs: 1, expiresAtMs: 2, ceilingUsd: 1, spentUsd: 0.25, heldUsd: 0, uncertain: [], runs: [],
  agents: [
    { id: 'red', label: 'Red', work: 'quick', local: true, pinned: null, last: { model: 'small', provider: 'OAIY engine', destination: { kind: 'engine' }, atMs: 1 } },
    { id: 'blue', label: 'Blue', work: 'everyday', local: false, pinned: way(company), last: null },
  ], ...more,
});
const shows = (more: object) => api.overview.mockResolvedValue({ requests: [], sessions: [], prices: [price], routes: routes(engine, company), choices: [engine, company, off], ...more });
const decision = (more: object) => ({
  requestId: 'one', agentId: 'red', status: 'decided', action: 'wait', model: { asked: 'small', answered: 'small' }, provider: 'OAIY engine', passed: [], latencyMs: 1200, costUsd: 0, settlement: 'free', askedAtMs: 1, ...more,
});

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers();
  for (const done of [api.setPrice, api.setRoute, api.reroute, api.end, api.settle]) done.mockResolvedValue(undefined);
  askPerson.mockResolvedValue(true);
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
});
afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.useRealTimers();
});
const wait = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
async function mount() {
  await act(async () => root.render(<OrchestrationPanel onOpenProviders={providers} />));
  await wait(10);
}
const buttons = (within: ParentNode = container) => Array.from(within.querySelectorAll('button'));
const button = (label: string, within?: ParentNode) => buttons(within).find((b) => (b.getAttribute('aria-label') ?? b.textContent?.trim()) === label)!;
const press = (label: string, within?: ParentNode) => act(async () => button(label, within).click());
async function put(el: HTMLInputElement | HTMLSelectElement, value: string) {
  await act(async () => {
    const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, value);
    el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }));
  });
}
const field = (label: string, within: ParentNode = container) =>
  Array.from(within.querySelectorAll('label')).find((l) => l.textContent?.includes(label))!.querySelector<HTMLInputElement | HTMLSelectElement>('input, select')!;
const work = (name: string) => container.querySelector(`.route[aria-label="${name}"]`)!;

describe('OrchestrationPanel', () => {
  it('shows which model does which work, what each costs, and puts them in another order', async () => {
    shows({});
    await mount();
    expect(api.overview).toHaveBeenCalledWith(true);
    const everyday = work('Everyday work');
    expect(Array.from(everyday.querySelectorAll('.route-ways > li strong')).map((n) => n.textContent)).toEqual(['small', 'big']);
    expect(everyday.textContent).toContain('A company. $3.00 for a million tokens in, $15.00 for a million out.');
    expect(work('Quick work').textContent).toContain('Goes to the same models as everyday work.');
    await press('Ask big earlier');
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('everyday', [{ provider: 'co', model: 'big' }, { provider: 'oaiy-engine', model: '' }]);
    await press('Take big out');
    expect(api.setRoute).toHaveBeenLastCalledWith('everyday', [{ provider: 'oaiy-engine', model: '' }]);
  });

  it('keeps one model for everyday work, and gives other work models of its own with a price first', async () => {
    shows({ prices: [], routes: routes(engine) });
    await mount();
    expect(button('Take small out')).toBeUndefined();
    await press('Give it models of its own', work('Careful work'));
    const careful = work('Careful work');
    await put(field('From', careful), 'co');
    expect((field('Model', careful) as HTMLInputElement).value).toBe('big');
    await put(field('Model', careful), 'bigger');
    expect(button('Add', careful).disabled).toBe(true);
    await put(field('In', careful), '3');
    await put(field('Out', careful), '15');
    await press('Add', careful);
    expect(api.setPrice).toHaveBeenCalledExactlyOnceWith('co', 'bigger', { inputUsd: 3, outputUsd: 15 });
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('careful', [{ provider: 'co', model: 'bigger' }]);
    expect(button('Cancel')).toBeUndefined();
    await press('Add a model', work('Everyday work'));
    await put(field('From', work('Everyday work')), 'oaiy-engine');
    expect(button('Add', work('Everyday work')).disabled).toBe(true);
    expect(container.textContent).toContain('It is in this order already.');
    await press('Set up another provider');
    expect(providers).toHaveBeenCalledOnce();
  });

  it('keeps what was typed when it was not taken', async () => {
    shows({ routes: routes(engine) });
    api.setRoute.mockRejectedValue(new Error('not kept'));
    await mount();
    await press('Add a model', work('Everyday work'));
    await put(field('From', work('Everyday work')), 'co');
    await press('Add', work('Everyday work'));
    expect(push).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error', body: 'not kept' }));
    expect((field('Model', work('Everyday work')) as HTMLInputElement).value).toBe('big');
  });

  it('says which model is passed over now, and why, and changes a price only to one that is whole', async () => {
    shows({ routes: routes(engine, off, company) });
    await mount();
    expect(work('Everyday work').textContent).toContain('Its price is not known, so it is passed over.');
    expect(work('Everyday work').textContent).toContain('Passed over now: Ollama is switched off.');
    await press('Change what big costs');
    expect((field('In', work('Everyday work')) as HTMLInputElement).value).toBe('3');
    await put(field('In', work('Everyday work')) as HTMLInputElement, '');
    expect(button('Save').disabled).toBe(true);
    await put(field('In', work('Everyday work')) as HTMLInputElement, '2');
    await press('Save');
    expect(api.setPrice).toHaveBeenCalledExactlyOnceWith('co', 'big', { inputUsd: 2, outputUsd: 15 });
  });

  it('says who answers each agent of an app and what it has spent, routes it another way, and stops it', async () => {
    shows({ sessions: [session({ heldUsd: 0.05 })] });
    await mount();
    const apps = container.querySelector('.orchestration-apps')!;
    expect(apps.textContent).toContain('a program on this computer');
    expect(apps.textContent).toContain('$0.25 of $1.00 spent, $0.05 held for calls not settled yet.');
    expect(apps.textContent).toContain('Last answered by small. Stays on this computer, and costs nothing. It asked to stay on this computer.');
    const [red, blue] = Array.from(apps.querySelectorAll<HTMLSelectElement>('.ask-agents select'));
    expect([red.value, blue.value]).toEqual(['', 'co\nbig']);
    expect(Array.from(red.options).map((o) => o.textContent)).toEqual(['OAIY chooses (quick work)', 'Always small · OAIY engine']);
    await put(red, 'oaiy-engine');
    expect(api.reroute).toHaveBeenLastCalledWith('s1', { agents: { red: { provider: 'oaiy-engine', model: 'small' }, blue: { provider: 'co', model: 'big' } }, cloud: false });
    await put(blue, '');
    expect(api.reroute).toHaveBeenLastCalledWith('s1', { agents: {}, cloud: false });
    askPerson.mockResolvedValueOnce(false);
    await press('Stop “Duel” from using your AI models');
    expect(api.end).not.toHaveBeenCalled();
    await press('Stop “Duel” from using your AI models');
    expect(api.end).toHaveBeenCalledExactlyOnceWith('s1');
  });

  it('allows a company’s models for one app, where the order has one its agents may go to', async () => {
    const [red, blue] = session().agents;
    shows({ sessions: [session({ agents: [red] })] });
    await mount();
    expect(container.textContent).not.toContain('OAIY may send its questions to a company');
    shows({ sessions: [session({ agents: [red, { ...blue, pinned: null }] })] });
    await wait(3000);
    await act(async () => container.querySelector<HTMLInputElement>('.ask-cloud input')!.click());
    expect(api.reroute).toHaveBeenCalledExactlyOnceWith('s1', { agents: {}, cloud: true });
  });

  it('shows which model answered each question, and the ones passed over, but not what was said', async () => {
    shows({ sessions: [session({ runs: [{ id: 'run_1', chat: false, open: true, openedAtMs: 1, decisions: 2 }] })] });
    api.run.mockResolvedValue({ runId: 'run_1', status: 'open', agents: [{ id: 'red', label: 'Red' }, { id: 'blue', label: 'Blue' }], decisions: [
      decision({}),
      decision({ requestId: 'two', agentId: 'blue', model: { asked: 'big', answered: 'big' }, costUsd: 0.0012, settlement: 'settled', passed: [{ model: 'small', why: 'OAIY’s engine is taken by a call' }] }),
    ] });
    await mount();
    expect(api.run).not.toHaveBeenCalled();
    await act(async () => {
      const details = container.querySelector<HTMLDetailsElement>('.routed-app details')!;
      details.open = true;
      details.dispatchEvent(new Event('toggle'));
    });
    await wait(10);
    expect(Array.from(container.querySelectorAll('.asked-list > li')).map((n) => n.textContent)).toEqual([
      'Blue big chose “wait” in 1.2 s, $0.0012Not small: OAIY’s engine is taken by a call.',
      'Red small chose “wait” in 1.2 s',
    ]);
  });

  it('lists the calls nobody knows the cost of, of apps that are over too, and settles one as the person says', async () => {
    shows({ sessions: [session({ live: false, uncertain: [{ runId: 'run_1', requestId: 't1-blue', agentId: 'blue', heldUsd: 0.0123 }] })] });
    await mount();
    expect(container.querySelector('[aria-label="Calls with an unconfirmed charge"]')!.textContent).toContain('“Duel”, t1-blue: up to $0.01');
    await press('It was not');
    expect(api.settle).toHaveBeenCalledExactlyOnceWith('run_1', 't1-blue', false);
    expect(container.textContent).toContain('None now.');
  });

  it('puts one question to two models and shows both answers as they come', async () => {
    shows({ sessions: [session({ from: { kind: 'own' }, app: { id: 'oaiy-trial', name: 'Try it' } })] });
    await mount();
    expect(container.textContent, 'the person’s own question is no app').toContain('None now.');
    await put(field('And at the same time'), 'co\nbig');
    await put(field('Spend at most'), '0.02');
    api.trial.mockResolvedValue({ runId: 'run_9', sessionId: 's9' });
    api.run.mockResolvedValue({ runId: 'run_9', status: 'open', agents: [], decisions: [
      decision({ requestId: 'model-1', action: 'answer', arguments: { choice: 'urgent' } }),
      decision({ requestId: 'model-2', status: 'running', model: { asked: 'big', answered: null }, provider: 'A company' }),
    ] });
    await press('Ask');
    expect(api.trial).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ answers: ['urgent', 'can wait'], models: [null, { provider: 'co', model: 'big' }], ceilingUsd: 0.02 }));
    await wait(700);
    const answers = () => Array.from(container.querySelectorAll('.try-answers > li')).map((n) => n.textContent);
    expect(answers()).toEqual(['small · OAIY engineurgent1.2 s, cost nothing', 'big · A companyThinking…']);
    expect(button('Asking…').disabled).toBe(true);
    api.run.mockResolvedValue({ runId: 'run_9', status: 'ended', agents: [], decisions: [
      decision({ requestId: 'model-1', action: 'answer', arguments: { choice: 'urgent' } }),
      decision({ requestId: 'model-2', status: 'failed', model: { asked: 'big', answered: null }, provider: 'A company', error: { code: 'x', message: 'A company could not be reached' } }),
    ] });
    await wait(700);
    expect(answers()[1]).toBe('big · A companyA company could not be reached');
    const looked = api.run.mock.calls.length;
    await wait(3000);
    expect(api.run.mock.calls.length, 'it stops looking once both have ended').toBe(looked);
    expect(button('Ask').disabled).toBe(false);
  });

  it('gives an example for each kind of app, none of which names a model', async () => {
    shows({});
    await mount();
    for (const kind of ['SoftN app', 'FormLogic or web page', 'Program']) {
      await press(kind);
      const code = container.querySelector('.connect-code')!.textContent!;
      expect(code).toMatch(kind === 'SoftN app' ? /OaiyAgents\.softn\(softn\)/ : /http:\/\/127\.0\.0\.1:17972/);
      expect(code).toMatch(/wants/);
      expect(code).not.toMatch(/undefined|small|big/);
    }
  });
});
