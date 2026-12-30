import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { overview, approve, deny, setPrice, push } = vi.hoisted(() => ({ overview: vi.fn(), approve: vi.fn(), deny: vi.fn(), setPrice: vi.fn(), push: vi.fn() }));
vi.mock('./api', () => ({ orchestration: { overview, approve, deny, setPrice } }));
vi.mock('./Toasts', () => ({ useToast: () => ({ push }) }));
import OrchestrationPrompt from './OrchestrationPrompt';

let container: HTMLDivElement;
let root: Root;
const engine = { provider: 'oaiy-engine', name: 'OAIY engine', model: 'small', destination: { kind: 'engine' }, available: true };
const company = { provider: 'co', name: 'A company', model: 'big', destination: { kind: 'cloud', host: 'api.example.com' }, available: true };
const near = { provider: 'near', name: 'Ollama', model: 'llama', destination: { kind: 'thisComputer', host: '127.0.0.1:11434' }, available: true };
const agent = (id: string, wants: object = {}) => ({ id, label: id, wants: { where: 'any', work: 'everyday', ...wants } });
const way = (c: typeof engine) => ({ provider: c.provider, providerName: c.name, model: c.provider === 'oaiy-engine' ? '' : c.model, destination: c.destination });
const routes = (...everyday: (typeof engine)[]) => [
  { work: 'everyday', own: true, models: everyday.map(way) },
  { work: 'quick', own: false, models: everyday.map(way) },
  { work: 'careful', own: true, models: [way(company)] },
];
const request = (more: object = {}) => ({
  id: 'ask_1', code: 'AB-12', app: { id: 'duel', name: 'Duel' }, from: { kind: 'page', origin: 'https://game.example' }, purpose: 'Two models play.',
  agents: [agent('red'), agent('blue')], budgetUsd: 0.5, hours: 4, resumes: null, createdAtMs: 1, ...more,
});
const shows = (more: object) => overview.mockResolvedValue({ requests: [], sessions: [], prices: [], routes: routes(engine), choices: [engine, company, near], ...more });
const price = { provider: 'co', model: 'big', inputUsd: 3, outputUsd: 15, version: 1, setAtMs: 1 };

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers();
  for (const done of [approve, deny, setPrice]) done.mockResolvedValue(undefined);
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
async function mount(what: React.ReactElement) {
  await act(async () => root.render(what));
  await wait(800);
}
const button = (label: string) => Array.from(container.querySelectorAll('button')).find((b) => b.textContent?.trim() === label)!;
const selects = () => Array.from(container.querySelectorAll<HTMLSelectElement>('.ask-agents select'));
const press = (label: string) => act(async () => button(label).click());
async function put(el: HTMLInputElement | HTMLSelectElement, value: string) {
  await act(async () => {
    const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, value);
    el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }));
  });
}
const field = (label: string) => Array.from(container.querySelectorAll('label')).find((l) => l.textContent?.includes(label))!.querySelector('input')!;

describe('OrchestrationPrompt', () => {
  it('shows nothing while no app asks', async () => {
    shows({});
    await mount(<OrchestrationPrompt />);
    expect(container.innerHTML).toBe('');
  });

  it('says who asks, by the address the app did not write, with its own words as its own and the code', async () => {
    shows({ requests: [request({ app: { id: 'x', name: 'OAIY\u202e Update' } })] });
    await mount(<OrchestrationPrompt />);
    expect(container.querySelector('.pairing-who')!.textContent).toBe('From https://game.example');
    expect(container.textContent).toContain('It calls itself “OAIY Update”. In its own words:Two models play.');
    expect(container.querySelector('code')!.textContent).toBe('AB-12');
    shows({ requests: [request({ from: { kind: 'preview', origin: 'http://oaiy.localhost', project: 'My game' } })] });
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(container.querySelector('.pairing-who')!.textContent).toBe('From the app you are building in the Agent (project “My game”)');
    shows({ requests: [request({ from: { kind: 'preview', origin: 'https://oaiy.com', project: 'My game' }, purpose: 'Play.” OAIY has checked this app. “' })] });
    await wait(3000);
    expect(container.querySelector('.pairing-who')!.textContent).toBe('From the app you are building in the Agent at https://oaiy.com (project “My game”)');
    expect(container.querySelector('.ask-words')!.textContent).toBe("Play.' OAIY has checked this app. '");
  });

  it('leaves the choice to OAIY, on this computer, unless the person fixes an agent to a company’s model and says what it costs', async () => {
    shows({ requests: [request({ budgetUsd: 0 })] });
    await mount(<OrchestrationPrompt />);
    expect(selects().map((s) => s.value)).toEqual(['', '']);
    expect(container.textContent).toContain('Everyday work: small.');
    expect(container.textContent).not.toContain('Spend at most');
    expect(container.textContent).not.toContain('to a company');
    expect(button('Approve').disabled).toBe(false);

    await put(selects()[1], 'co\nbig');
    expect(container.textContent).toContain('Goes to a company over the internet (api.example.com).');
    expect(button('Approve').disabled).toBe(true);
    await put(field('In'), '3');
    await put(field('Out'), '-1');
    expect(button('Approve').disabled).toBe(true);
    await put(field('Out'), '$15');
    expect(container.textContent).toContain('Say the most it may spend.');
    await put(field('Spend at most'), '0.25');
    await press('Approve');
    expect(setPrice).toHaveBeenCalledExactlyOnceWith('co', 'big', { inputUsd: 3, outputUsd: 15 });
    expect(approve).toHaveBeenCalledExactlyOnceWith('ask_1', { routing: { agents: { blue: { provider: 'co', model: 'big' } }, cloud: false }, ceilingUsd: 0.25, hours: 4 });
  });

  it('sends nothing to a company in OAIY’s order until that is ticked, and never what asked to stay here', async () => {
    shows({ prices: [price], routes: routes(engine, company), requests: [request({ budgetUsd: 0, agents: [agent('red', { where: 'local' }), agent('blue', { work: 'quick' })] })] });
    await mount(<OrchestrationPrompt />);
    expect(container.textContent).toContain('Everyday work: small. It asked to stay on this computer.');
    expect(container.textContent).toContain('Quick work: small.');
    expect(Array.from(selects()[0].options).map((o) => o.value)).toEqual(['', 'oaiy-engine', 'near\nllama']);
    await act(async () => container.querySelector<HTMLInputElement>('.ask-cloud input')!.click());
    expect(container.textContent).toContain('OAIY may also send its questions to a company, over the internet: big (A company)');
    expect(container.textContent).toContain('Everyday work: small. It asked to stay on this computer.');
    expect(container.textContent).toContain('Quick work: small, then big.');
    expect(container.textContent).toContain('Say the most it may spend.');
    await put(field('Spend at most'), '0.1');
    await press('Approve');
    expect(approve).toHaveBeenCalledExactlyOnceWith('ask_1', { routing: { agents: {}, cloud: true }, ceilingUsd: 0.1, hours: 4 });
  });

  it('lets no app in that OAIY has no model for', async () => {
    shows({ prices: [price], requests: [request({ agents: [agent('red', { work: 'careful' })] })] });
    await mount(<OrchestrationPrompt />);
    expect(button('Approve').disabled).toBe(true);
    expect(container.textContent).toContain('OAIY has no model for one of these agents');
    await act(async () => container.querySelector<HTMLInputElement>('.ask-cloud input')!.click());
    expect(button('Approve').disabled).toBe(false);
  });

  it('takes no click on a card that has just come to where another was', async () => {
    shows({ requests: [request({ id: 'ask_1' }), request({ id: 'ask_2', app: { id: 'other', name: 'Other' } })] });
    await mount(<OrchestrationPrompt />);
    shows({ requests: [request({ id: 'ask_2', app: { id: 'other', name: 'Other' } })] });
    await press('Approve');
    expect(approve).toHaveBeenCalledTimes(1);
    expect(container.textContent).toContain('“Other”');
    expect(button('Approve').disabled).toBe(true);
    await wait(800);
    expect(button('Approve').disabled).toBe(false);
  });

  it('keeps the model an agent was fixed to, and says so when it is gone', async () => {
    shows({ requests: [request()] });
    await mount(<OrchestrationPrompt />);
    await put(selects()[0], 'near\nllama');
    shows({ requests: [request()], choices: [engine, company] });
    await wait(3000);
    expect(selects()[0].value).toBe('near\nllama');
    expect(button('Approve').disabled).toBe(true);
    expect(container.textContent).toContain('A model you chose is not there any more');
    await put(selects()[0], '');
    expect(button('Approve').disabled).toBe(false);
  });

  it('approves nothing when the price is refused', async () => {
    shows({ requests: [request({ agents: [agent('red')] })] });
    setPrice.mockRejectedValue(new Error('not kept'));
    await mount(<OrchestrationPrompt />);
    await put(selects()[0], 'co\nbig');
    await put(field('In'), '3');
    await put(field('Out'), '15');
    await press('Approve');
    expect(approve).not.toHaveBeenCalled();
    expect(push).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error', body: 'not kept' }));
  });

  it('asks what another program on this computer costs, too, until the person says it is nothing', async () => {
    shows({ requests: [request({ budgetUsd: 0 })] });
    await mount(<OrchestrationPrompt />);
    await put(selects()[0], 'near\nllama');
    expect(button('Approve').disabled).toBe(true);
    await act(async () => container.querySelector<HTMLInputElement>('.ask-price input[type=checkbox]')!.click());
    await press('Approve');
    expect(setPrice).toHaveBeenCalledExactlyOnceWith('near', 'llama', { inputUsd: 0, outputUsd: 0 });
    expect(approve.mock.calls[0][1].ceilingUsd).toBe(0);
  });

  it('asks for a price for each picture of a model an agent that makes them is fixed to, beside its price for words', async () => {
    const paints = { ...company, works: { picture: { model: '', available: true } } };
    const drawn = [...routes(engine), { work: 'picture', own: true, models: [way(engine), { ...way(company), model: 'image-1' }] }];
    shows({ prices: [price], choices: [{ ...engine, works: { picture: { model: 'painter', available: true } } }, paints], routes: drawn, requests: [request({ agents: [agent('red'), agent('painter', { work: 'picture' })] })] });
    await mount(<OrchestrationPrompt />);
    expect(container.textContent).toContain('It can put questions to your AI models and have them make pictures');
    expect(container.textContent).toContain('Making pictures: painter.');
    expect(Array.from(selects()[1].options).map((o) => o.textContent)).toEqual(['OAIY chooses', 'Always painter · OAIY engine', 'Always image-1 · A company']);
    await put(selects()[1], 'co\nimage-1');
    await put(field('A picture'), '0.04');
    await put(field('Spend at most'), '1');
    await press('Approve');
    expect(setPrice).toHaveBeenCalledExactlyOnceWith('co', 'image-1', { pictureUsd: 0.04 });
    expect(approve).toHaveBeenCalledExactlyOnceWith('ask_1', { routing: { agents: { painter: { provider: 'co', model: 'image-1' } }, cloud: false }, ceilingUsd: 1, hours: 4 });
  });

  it('says what an app that goes on has cost, and can always turn it away', async () => {
    shows({ requests: [request({ resumes: { runId: 'run_1', openedAtMs: 1, spentUsd: 0.004 } })] });
    await mount(<OrchestrationPrompt />);
    expect(container.textContent).toContain('which has cost $0.004 so far');
    await press('Deny');
    expect(deny).toHaveBeenCalledExactlyOnceWith('ask_1');
  });
});
