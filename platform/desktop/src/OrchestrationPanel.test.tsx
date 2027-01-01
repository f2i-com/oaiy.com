import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { api, ai, openExternal, push, askPerson } = vi.hoisted(() => ({
  api: { overview: vi.fn(), setPrice: vi.fn(), setRoute: vi.fn(), reroute: vi.fn(), end: vi.fn(), settle: vi.fn(), run: vi.fn(), trial: vi.fn(), withdraw: vi.fn(), picture: vi.fn() },
  ai: { list: vi.fn(), upsert: vi.fn(), setKey: vi.fn(), delete: vi.fn(), models: vi.fn() },
  openExternal: vi.fn(), push: vi.fn(), askPerson: vi.fn(),
}));
vi.mock('./api', () => ({ orchestration: api, aiProviders: ai, openExternal, API_BASE: 'http://127.0.0.1:17972', isNotFound: (e: unknown) => e instanceof Error && e.message.startsWith('404') }));
vi.mock('./Toasts', () => ({ useToast: () => ({ push }) }));
vi.mock('./ask', () => ({ ask: askPerson }));
import OrchestrationPanel from './OrchestrationPanel';

let container: HTMLDivElement;
let root: Root;
const network = vi.fn();
const paints = { model: 'painter', available: true };
const engine = { provider: 'oaiy-engine', name: 'OAIY engine', model: 'small', destination: { kind: 'engine' }, available: true, works: { look: { model: 'small', available: true }, picture: paints, edit: { model: null, available: false, why: 'no model that changes pictures is chosen in OAIY\'s Engines' } } };
const company = { provider: 'co', name: 'A company', model: 'big', destination: { kind: 'cloud', host: 'api.example.com' }, available: true, works: { picture: { model: '', available: true }, edit: { model: '', available: true } } };
const off = { provider: 'near', name: 'Ollama', model: 'llama', destination: { kind: 'thisComputer', host: '127.0.0.1:11434' }, available: false, why: 'Ollama is switched off' };
const office = { provider: 'oaiy-network:node1', name: 'Office PC', model: 'large', destination: { kind: 'network', host: 'Office PC' }, available: true };
const way = (c: { provider: string; name: string; model: string; destination: object }) => ({ provider: c.provider, providerName: c.name, model: c.provider.startsWith('oaiy-') ? '' : c.model, destination: c.destination });
const price = { provider: 'co', model: 'big', inputUsd: 3, outputUsd: 15, version: 1, setAtMs: 1 };
const routes = (...everyday: { provider: string; name: string; model: string; destination: object }[]) => [
  { work: 'everyday', own: true, models: everyday.map(way), waits: false },
  { work: 'quick', own: false, models: everyday.map(way), waits: false },
  { work: 'careful', own: false, models: everyday.map(way), waits: false },
  { work: 'look', own: false, models: everyday.map(way), waits: false },
  { work: 'picture', own: false, models: [way(engine)], waits: false },
  { work: 'edit', own: false, models: [way(engine)], waits: false },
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
  for (const done of [api.setPrice, api.setRoute, api.reroute, api.end, api.settle, api.withdraw, ai.upsert, ai.setKey, ai.delete]) done.mockResolvedValue(undefined);
  ai.list.mockResolvedValue({ providers: [] });
  ai.models.mockResolvedValue([]);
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
  await act(async () => root.render(<OrchestrationPanel onOpenNetwork={network} />));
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
const tick = (text: string) => act(async () => Array.from(container.querySelectorAll<HTMLElement>('.try-model')).find((l) => l.textContent?.includes(text))!.querySelector('input')!.click());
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
    expect(work('Making pictures').textContent).toContain('painter OAIY engineThis computer. Costs nothing. Whichever picture model your engine has is used.');
    expect(work('Changing pictures').textContent).toContain('Goes to the same models as making pictures.');
    await press('Ask big earlier');
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('everyday', [{ provider: 'co', model: 'big' }, { provider: 'oaiy-engine', model: '' }], false);
    await press('Take big out');
    expect(api.setRoute).toHaveBeenLastCalledWith('everyday', [{ provider: 'oaiy-engine', model: '' }], false);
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
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('careful', [{ provider: 'co', model: 'bigger' }], false);
    expect(button('Cancel')).toBeUndefined();
    await press('Add a model', work('Everyday work'));
    await put(field('From', work('Everyday work')), 'oaiy-engine');
    expect(button('Add', work('Everyday work')).disabled).toBe(true);
    expect(container.textContent).toContain('It is in this order already.');
  });

  it('takes another computer with OAIY into an order, with whichever model it has and no price', async () => {
    shows({ routes: routes(engine), choices: [engine, office, company] });
    await mount();
    const everyday = work('Everyday work');
    await press('Add a model', everyday);
    await put(field('From', everyday), 'oaiy-network:node1');
    expect(everyday.textContent).toContain('Whichever model Office PC has for this when a job comes, now large.');
    await press('Add', everyday);
    expect(api.setPrice).not.toHaveBeenCalled();
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('everyday', [{ provider: 'oaiy-engine', model: '' }, { provider: 'oaiy-network:node1', model: '' }], false);
    shows({ routes: routes(engine, office), choices: [engine, { ...office, available: false, why: 'Office PC does not answer' }] });
    await wait(3000);
    expect(everyday.textContent).toContain('large Office PCYour network. Costs nothing. Whichever model its engine has is used.');
    expect(everyday.textContent).toContain('Passed over now: Office PC does not answer.');
    expect(button('Change what large costs')).toBeUndefined();
  });

  it('shares work out among the owner’s computers unless they say not to', async () => {
    shows({ routes: routes(engine, office), choices: [engine, office, company] });
    await mount();
    const share = () => work('Everyday work').querySelector<HTMLInputElement>('.route-share input');
    expect(share()?.checked).toBe(true);
    await act(async () => share()!.click());
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('everyday', [{ provider: 'oaiy-engine', model: '' }, { provider: 'oaiy-network:node1', model: '' }], true);
    // A change of the order keeps it.
    shows({ routes: routes(engine, office).map((r) => ({ ...r, waits: true })), choices: [engine, office, company] });
    await wait(3000);
    expect(share()?.checked).toBe(false);
    await press('Ask large earlier');
    expect(api.setRoute).toHaveBeenLastCalledWith('everyday', [{ provider: 'oaiy-network:node1', model: '' }, { provider: 'oaiy-engine', model: '' }], true);
  });

  it('says nothing of sharing where there is nothing to share it with', async () => {
    shows({});
    await mount();
    expect(container.querySelector('.route-share')).toBeNull();
  });

  it('says how to pair another computer while there is none', async () => {
    shows({});
    await mount();
    const everyday = work('Everyday work');
    await press('Add a model', everyday);
    await put(field('From', everyday), 'pair');
    expect(everyday.textContent).toContain('switch on Lend this computer');
    await press('Open Networking', everyday);
    expect(network).toHaveBeenCalledOnce();
  });

  it('sets a company up where a model is added, with its key, and offers the models it lists', async () => {
    shows({ routes: routes(engine), choices: [engine], prices: [] });
    await mount();
    const everyday = work('Everyday work');
    await press('Add a model', everyday);
    await put(field('From', everyday), 'new:anthropic');
    await press('Connect', everyday);
    expect(everyday.textContent).toContain('Enter your Anthropic API key.');
    expect(ai.upsert).not.toHaveBeenCalled();
    // A key that is not taken leaves no provider behind.
    ai.models.mockRejectedValueOnce(new Error('upstream 401 Unauthorized'));
    await put(field('API key', everyday), 'a-wrong-key');
    await press('Connect', everyday);
    expect(everyday.querySelector('[role="alert"]')!.textContent).toContain('Anthropic did not accept the key. It said: upstream 401');
    expect(ai.delete).toHaveBeenCalledExactlyOnceWith('anthropic');

    ai.models.mockResolvedValue(['one', 'two']);
    const anthropic = { provider: 'anthropic', name: 'Anthropic', model: null, destination: { kind: 'cloud', host: 'api.anthropic.com' }, available: true };
    shows({ routes: routes(engine), choices: [engine, anthropic], prices: [] });
    await put(field('API key', everyday), 'a-key');
    await press('Connect', everyday);
    await wait(10);
    expect(ai.upsert).toHaveBeenLastCalledWith({ id: 'anthropic', name: 'Anthropic', protocol: 'anthropic', baseUrl: 'https://api.anthropic.com', model: undefined, capabilities: ['chat'], enabled: true, allowLocal: false });
    expect(ai.setKey).toHaveBeenLastCalledWith('anthropic', 'a-key');
    expect((field('From', everyday) as HTMLSelectElement).value).toBe('anthropic');
    expect(Array.from(everyday.querySelectorAll('datalist option')).map((o) => o.getAttribute('value'))).toEqual(['one', 'two']);
    expect(container.innerHTML).not.toContain('a-key');
    await put(field('Model', everyday), 'two');
    await put(field('In', everyday), '3');
    await put(field('Out', everyday), '15');
    await press('Add', everyday);
    expect(api.setPrice).toHaveBeenCalledExactlyOnceWith('anthropic', 'two', { inputUsd: 3, outputUsd: 15 });
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('everyday', [{ provider: 'oaiy-engine', model: '' }, { provider: 'anthropic', model: 'two' }], false);
  });

  it('takes a typed name where a provider gives no list, and says when it is not in the one it gives', async () => {
    shows({ routes: routes(engine), prices: [] });
    ai.models.mockRejectedValueOnce(new Error('no')).mockResolvedValueOnce(['big']).mockResolvedValue([]);
    await mount();
    const everyday = work('Everyday work');
    await press('Add a model', everyday);
    await put(field('From', everyday), 'near');
    await wait(10);
    expect(everyday.textContent).toContain('Ollama gives no list of its models now, so type the exact name.');
    await put(field('From', everyday), 'co');
    await wait(10);
    expect(everyday.textContent).not.toContain('does not list this one');
    await put(field('Model', everyday), 'bigger');
    expect(everyday.textContent).toContain('A company does not list this one.');
    await put(field('From', everyday), 'near');
    await wait(10);
    expect(everyday.textContent).toContain('Ollama gives no list of its models now');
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

  it('goes on looking at a run, with its Stop, when one look fails, and not at one that is gone', async () => {
    shows({});
    await mount();
    api.trial.mockResolvedValue({ runId: 'run_9', sessionId: 's9' });
    const running = { runId: 'run_9', status: 'open', agents: [], decisions: [decision({ requestId: 'model-1', status: 'running' })] };
    api.run.mockResolvedValue(running);
    await press('Ask');
    await wait(700);
    api.run.mockRejectedValueOnce(new Error('OAIY did not answer'));
    await wait(700);
    expect(container.textContent).toContain('OAIY did not answer');
    await press('Stop');
    expect(api.withdraw).toHaveBeenCalledExactlyOnceWith('run_9', 'model-1');
    await wait(700);
    expect(container.textContent).not.toContain('OAIY did not answer');
    expect(container.querySelectorAll('.try-answers > li')).toHaveLength(1);
    api.run.mockRejectedValue(new Error('404: no such run'));
    await wait(700);
    expect(container.textContent).toContain('no such run');
    const looked = api.run.mock.calls.length;
    await wait(3000);
    expect(api.run.mock.calls.length).toBe(looked);
    expect(button('Ask').disabled).toBe(false);
  });

  it('puts one question to two models and shows both answers as they come', async () => {
    shows({ sessions: [session({ from: { kind: 'own' }, app: { id: 'oaiy-trial', name: 'Try it' } })] });
    await mount();
    expect(container.textContent, 'the person’s own question is no app').toContain('None now.');
    await tick('A company');
    await put(field('Spend at most'), '0.02');
    api.trial.mockResolvedValue({ runId: 'run_9', sessionId: 's9' });
    api.run.mockResolvedValue({ runId: 'run_9', status: 'open', agents: [], decisions: [
      decision({ requestId: 'model-1', action: 'answer', arguments: { choice: 'urgent' } }),
      decision({ requestId: 'model-2', status: 'running', model: { asked: 'big', answered: null }, provider: 'A company' }),
    ] });
    await press('Ask');
    expect(api.trial).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ work: 'everyday', answers: ['urgent', 'can wait'], images: [], models: [null, { provider: 'co', model: 'big' }], times: 1, ceilingUsd: 0.02 }));
    await wait(700);
    const answers = () => Array.from(container.querySelectorAll('.try-answers > li')).map((n) => n.textContent);
    expect(answers()).toEqual(['small · OAIY engineurgent1.2 s, cost nothing', 'big · A companyUnder way…']);
    expect(button('Under way…').disabled).toBe(true);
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

  it('shows the jobs that wait and are under way, whose they are and where each stands, and stops one', async () => {
    const job = (more: object) => ({ runId: 'run_1', requestId: 'r1', agent: 'Red', work: 'quick', status: 'running', app: { name: 'Duel', from: { kind: 'program' } }, askedAtMs: Date.now(), sentAtMs: Date.now() - 12_000, endedAtMs: null, model: 'small', provider: 'OAIY engine', latencyMs: 0, costUsd: 0, settlement: 'free', error: null, ...more });
    shows({
      queue: [job({}), job({ requestId: 'r2', agent: 'Painter', work: 'picture', status: 'queued', queue: { ahead: 2, paused: false } }), job({ requestId: 'r3', app: { name: 'Try it', from: { kind: 'own' } }, status: 'queued', queue: { ahead: 0, paused: true } })],
      recent: [job({ requestId: 'r0', status: 'decided', latencyMs: 1500 }), job({ requestId: 'r00', work: 'picture', status: 'failed', error: 'it is out of memory', costUsd: 0.04, settlement: 'settled' })],
    });
    await mount();
    const jobs = container.querySelector('.orchestration-queue')!;
    expect(Array.from(jobs.querySelectorAll('.job-what')).map((n) => n.textContent)).toEqual([
      '“Duel”, Red quick worksmall · OAIY engine has it, for 12 s.',
      '“Duel”, Painter making picturesWaits, 2 before it.',
      'Your try quick workWaits for the model, which is busy with something else.',
    ]);
    expect(jobs.textContent).toContain('1 under way, 2 waiting');
    expect(Array.from(jobs.querySelectorAll('.asked-list > li')).map((n) => n.textContent)).toEqual(['“Duel”, Red small · OAIY engine answered in 1.5 s', '“Duel”, Red making pictures: it is out of memory, $0.04']);
    // While something is under way it is looked at every second, without looking every model up.
    api.overview.mockClear();
    await wait(1000);
    expect(api.overview.mock.calls).toEqual([[]]);
    await press('Stop making pictures for “Duel”, Painter');
    expect(api.withdraw).toHaveBeenCalledExactlyOnceWith('run_1', 'r2');
  });

  it('takes a company’s picture model into the order for making pictures, at a price for each picture', async () => {
    ai.models.mockResolvedValue(['words-1', 'image-1']);
    shows({});
    await mount();
    const making = work('Making pictures');
    await press('Add a model', making);
    await put(field('From', making), 'co');
    await wait(10);
    expect((field('Model', making) as HTMLInputElement).value, 'the model it was set up with is for words').toBe('');
    expect(Array.from(making.querySelectorAll('datalist option')).map((o) => o.getAttribute('value'))).toEqual(['image-1', 'words-1']);
    await put(field('Model', making), 'image-1');
    expect(making.textContent).toContain('What image-1 costs (A company), in dollars for one picture');
    await put(field('A picture', making), '0.04');
    await press('Add', making);
    expect(api.setPrice).toHaveBeenCalledExactlyOnceWith('co', 'image-1', { pictureUsd: 0.04 });
    expect(api.setRoute).toHaveBeenCalledExactlyOnceWith('picture', [{ provider: 'oaiy-engine', model: '' }, { provider: 'co', model: 'image-1' }], false);
    expect(button('Take painter out', making), 'it always has a model').toBeUndefined();
  });

  it('tries any kind of work from its row: a picture is made at a price, shown, and asked about', async () => {
    const withCompany = routes(engine, company).map((r) => (r.work === 'picture' ? { ...r, own: true, models: [way(engine), way({ ...company, model: 'image-1' })] } : r));
    shows({ routes: withCompany, prices: [price, { provider: 'co', model: 'image-1', inputUsd: null, outputUsd: null, pictureUsd: 0.04, version: 1, setAtMs: 1 }] });
    await mount();
    expect(work('Making pictures').textContent).toContain('image-1 A companyA company. $0.04 for a picture.');
    await press('Test making pictures');
    const trying = container.querySelector('.orchestration-try')!;
    expect(trying.querySelector('[aria-pressed="true"]')!.textContent).toBe('Make a picture');
    expect(Array.from(trying.querySelectorAll('.try-model')).map((n) => n.textContent)).toEqual(['OAIY chooses painter, then image-1', 'painter OAIY engine', 'image-1 A company']);
    await tick('OAIY chooses');
    expect(button('Make it').disabled).toBe(true);
    await tick('image-1 A company');
    await put(field('Size'), '1024x1024');
    await put(field('Each'), '3');
    await put(field('Spend at most'), '0.2');
    api.trial.mockResolvedValue({ runId: 'run_9', sessionId: 's9' });
    api.run.mockResolvedValue({ runId: 'run_9', status: 'open', agents: [], decisions: [
      decision({ requestId: 'model-1', action: undefined, model: { asked: 'image-1', answered: 'image-1' }, provider: 'A company', pictures: [{ id: 'pic_1', type: 'image/png', width: 1024, height: 1024, bytes: 9 }], costUsd: 0.04, settlement: 'settled' }),
      decision({ requestId: 'model-2', status: 'running', model: { asked: 'image-1', answered: null }, provider: 'A company' }),
      decision({ requestId: 'model-3', status: 'queued', model: { asked: null, answered: null }, provider: null, queue: { ahead: 1, paused: false } }),
    ] });
    api.picture.mockResolvedValue({ url: 'data:image/png;base64,AA==' });
    await press('Make it');
    expect(api.trial).toHaveBeenCalledExactlyOnceWith({ work: 'picture', question: expect.stringContaining('lighthouse'), answers: [], images: [], size: '1024x1024', models: [{ provider: 'co', model: 'image-1' }], times: 3, ceilingUsd: 0.2 });
    await wait(710);
    expect(api.picture).toHaveBeenCalledExactlyOnceWith('run_9', 'pic_1');
    const answers = Array.from(trying.querySelectorAll('.try-answers > li')).map((n) => n.textContent);
    expect(answers[0]).toContain('1024 × 1024');
    expect(answers[0]).toContain('1.2 s, $0.04');
    expect(answers[2]).toBe('WaitingIt waits, 1 before it.');
    await press('Stop', trying);
    expect(api.withdraw.mock.calls).toEqual([['run_9', 'model-2'], ['run_9', 'model-3']]);
    await press('Ask about it', trying);
    expect(trying.querySelector('[aria-pressed="true"]')!.textContent).toBe('About a picture');
    expect(trying.querySelector('.try-thumb img')!.getAttribute('src')).toBe('data:image/png;base64,AA==');
  });

  it('asks about a picture only with one, and takes no file that is not one', async () => {
    shows({ routes: routes(engine) });
    await mount();
    await press('Test looking at pictures');
    const trying = container.querySelector('.orchestration-try')!;
    expect(button('Ask', trying).disabled).toBe(true);
    expect(trying.textContent).toContain('Add a picture first.');
    vi.useRealTimers();
    const choose = async (file: File) => {
      const input = trying.querySelector<HTMLInputElement>('input[type="file"]')!;
      Object.defineProperty(input, 'files', { value: [file], configurable: true });
      await act(async () => {
        input.dispatchEvent(new Event('change', { bubbles: true }));
        await new Promise((done) => setTimeout(done, 50));
      });
    };
    await choose(new File(['x'], 'notes.txt', { type: 'text/plain' }));
    expect(trying.querySelector('[role="alert"]')!.textContent).toBe('“notes.txt” is not a PNG, JPEG or WebP picture.');
    await choose(new File(['x'], 'a.png', { type: 'image/png' }));
    expect(trying.querySelector('[role="alert"]')).toBeNull();
    api.trial.mockResolvedValue({ runId: 'run_9', sessionId: 's9' });
    await press('Ask', trying);
    expect(api.trial).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ work: 'look', answers: [], images: ['data:image/png;base64,eA=='], models: [null], ceilingUsd: 0 }));
  });

  it('says where an app connects and where the docs are, with no code on the page', async () => {
    shows({});
    await mount();
    expect(container.textContent).toContain('http://127.0.0.1:17972/api/orchestration');
    expect(container.querySelector('pre')).toBeNull();
    await press('How to connect an app');
    expect(openExternal).toHaveBeenCalledExactlyOnceWith(expect.stringMatching(/docs\/ORCHESTRATION\.md#connect-an-app$/));
  });
});
