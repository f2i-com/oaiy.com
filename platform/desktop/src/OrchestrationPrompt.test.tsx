import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { overview, approve, deny, setPrice, end, settle, push, askPerson } = vi.hoisted(() => ({
  overview: vi.fn(), approve: vi.fn(), deny: vi.fn(), setPrice: vi.fn(), end: vi.fn(), settle: vi.fn(), push: vi.fn(), askPerson: vi.fn(),
}));
vi.mock('./api', () => ({ orchestration: { overview, approve, deny, setPrice, end, settle } }));
vi.mock('./Toasts', () => ({ useToast: () => ({ push }) }));
vi.mock('./ask', () => ({ ask: askPerson }));
import OrchestrationApps from './OrchestrationApps';
import OrchestrationPrompt from './OrchestrationPrompt';

let container: HTMLDivElement;
let root: Root;
const engine = { provider: 'oaiy-engine', name: 'OAIY engine', model: 'small', destination: { kind: 'engine' }, available: true };
const company = { provider: 'co', name: 'A company', model: 'big', destination: { kind: 'cloud', host: 'api.example.com' }, available: true };
const near = { provider: 'near', name: 'Ollama', model: 'llama', destination: { kind: 'thisComputer', host: '127.0.0.1:11434' }, available: true };
const agent = (id: string, wants: object = {}) => ({ id, label: id, wants: { where: 'any', ...wants } });
const request = (more: object = {}) => ({
  id: 'ask_1', code: 'AB-12', app: { id: 'duel', name: 'Duel' }, from: { kind: 'page', origin: 'https://game.example' }, purpose: 'Two models play.',
  agents: [agent('red'), agent('blue')], budgetUsd: 0.5, hours: 4, resumes: null, createdAtMs: 1, ...more,
});
const shows = (more: object) => overview.mockResolvedValue({ requests: [], sessions: [], prices: [], choices: [engine, company, near], ...more });
const price = { provider: 'co', model: 'big', inputUsd: 3, outputUsd: 15, version: 1, setAtMs: 1 };

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers();
  for (const done of [approve, deny, setPrice, end, settle]) done.mockResolvedValue(undefined);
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

  it('gives each agent a model that stays here unless a company’s is chosen, and then asks what it costs before it approves', async () => {
    shows({ requests: [request({ budgetUsd: 0 })] });
    await mount(<OrchestrationPrompt />);
    expect(selects().map((s) => s.value)).toEqual(['oaiy-engine\nsmall', 'oaiy-engine\nsmall']);
    expect(container.textContent).toContain('Stays on this computer, and costs nothing.');
    expect(container.textContent).not.toContain('Spend at most');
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
    expect(approve).toHaveBeenCalledExactlyOnceWith('ask_1', { agents: { red: { provider: 'oaiy-engine', model: 'small' }, blue: { provider: 'co', model: 'big' } }, ceilingUsd: 0.25, hours: 4 });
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

  it('says what the app asked for where its provider is another, too', async () => {
    shows({ requests: [request({ agents: [agent('red', { provider: 'mistral' }), agent('blue', { provider: 'mistral', model: 'small' })] })] });
    await mount(<OrchestrationPrompt />);
    expect(container.textContent).toContain('It asked for a model from mistral.');
    expect(container.textContent).toContain('It asked for small from mistral.');
  });

  it('keeps the model it showed, when the list changes under it, and never puts another in its place', async () => {
    shows({ requests: [request()] });
    await mount(<OrchestrationPrompt />);
    shows({ requests: [request()], choices: [{ ...engine, model: 'other' }, company] });
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(selects().map((s) => s.value)).toEqual(['', '']);
    expect(button('Approve').disabled).toBe(true);
    await put(selects()[0], 'oaiy-engine\nother');
    await put(selects()[1], 'oaiy-engine\nother');
    expect(button('Approve').disabled).toBe(false);
  });

  it('approves nothing when the price is refused', async () => {
    shows({ requests: [request({ agents: [agent('red', { provider: 'co' })] })] });
    setPrice.mockRejectedValue(new Error('not kept'));
    await mount(<OrchestrationPrompt />);
    await put(field('In'), '3');
    await put(field('Out'), '15');
    await press('Approve');
    expect(approve).not.toHaveBeenCalled();
    expect(push).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error', body: 'not kept' }));
  });

  it('offers the model an app named, says when it gets another, and never a company’s to one that asked to stay here', async () => {
    shows({ prices: [price], requests: [request({ agents: [agent('a', { provider: 'co', model: 'huge' }), agent('b', { where: 'local' }), agent('c', { where: 'cloud' })] })] });
    await mount(<OrchestrationPrompt />);
    expect(selects().map((s) => s.value)).toEqual(['co\nhuge', 'oaiy-engine\nsmall', 'co\nbig']);
    expect(Array.from(selects()[1].options).map((o) => o.value)).toEqual(['oaiy-engine\nsmall', 'near\nllama']);
    expect(container.textContent).toContain('big: $3.00 for a million tokens in, $15.00 for a million out.');
    expect(container.textContent).toContain('What huge costs (A company)');
    await put(selects()[0], 'oaiy-engine\nsmall');
    expect(container.textContent).toContain('It asked for huge from co.');
    await put(selects()[2], 'near\nllama');
    expect(container.textContent).toContain('It asked for a company’s model.');
    // Another program here is not known to cost nothing, until the person says so.
    expect(button('Approve').disabled).toBe(true);
    await act(async () => container.querySelector<HTMLInputElement>('input[type=checkbox]')!.click());
    expect(button('Approve').disabled).toBe(false);
    await press('Approve');
    expect(setPrice).toHaveBeenCalledExactlyOnceWith('near', 'llama', { inputUsd: 0, outputUsd: 0 });
    expect(approve.mock.calls[0][1].ceilingUsd).toBe(0);
  });

  it('cannot approve an agent no model is ready for, and can always turn the app away', async () => {
    shows({ choices: [{ ...engine, available: false }], requests: [request({ resumes: { runId: 'run_1', openedAtMs: 1, spentUsd: 0.004 } })] });
    await mount(<OrchestrationPrompt />);
    expect(button('Approve').disabled).toBe(true);
    expect(container.textContent).toContain('Choose a model for each agent.');
    expect(container.textContent).toContain('which has cost $0.004 so far');
    await press('Deny');
    expect(deny).toHaveBeenCalledExactlyOnceWith('ask_1');
  });
});

describe('OrchestrationApps', () => {
  const session = (more: object = {}) => ({
    id: 's1', app: { id: 'duel', name: 'Duel' }, from: { kind: 'program' }, live: true, createdAtMs: 1, expiresAtMs: 2, ceilingUsd: 1, spentUsd: 0.25, heldUsd: 0, uncertain: [], runs: [],
    agents: [{ agent: 'blue', label: 'Blue', provider: 'co', providerName: 'A company', model: 'big', destination: company.destination, substituted: false }], ...more,
  });

  it('says what each app may use and has spent, and stops one when the person confirms', async () => {
    shows({ sessions: [session({ heldUsd: 0.05 })] });
    await mount(<OrchestrationApps />);
    expect(container.textContent).toContain('a program on this computer');
    expect(container.textContent).toContain('Blue: big. Goes to a company over the internet (api.example.com).');
    expect(container.textContent).toContain('$0.25 of $1.00 spent, $0.05 held for calls not settled yet.');
    askPerson.mockResolvedValueOnce(false);
    await press('Stop');
    expect(end).not.toHaveBeenCalled();
    await press('Stop');
    expect(end).toHaveBeenCalledExactlyOnceWith('s1');
  });

  it('lists the calls nobody knows the cost of, of apps that are over too, and settles one as the person says', async () => {
    shows({ sessions: [session({ live: false, uncertain: [{ runId: 'run_1', requestId: 't1-blue', agentId: 'blue', heldUsd: 0.0123 }] })] });
    await mount(<OrchestrationApps />);
    expect(container.querySelector('[aria-label="Calls with an unconfirmed charge"]')!.textContent).toContain('“Duel”, t1-blue: up to $0.01');
    await press('It was not');
    expect(settle).toHaveBeenCalledExactlyOnceWith('run_1', 't1-blue', false);
    expect(container.textContent).toContain('None now.');
  });

  it('changes a price only to one that is whole', async () => {
    shows({ prices: [price] });
    await mount(<OrchestrationApps />);
    await press('Change');
    await put(field('In'), '2');
    expect(button('Save').disabled).toBe(true);
    await put(field('Out'), '0.5');
    await press('Save');
    expect(setPrice).toHaveBeenCalledExactlyOnceWith('co', 'big', { inputUsd: 2, outputUsd: 0.5 });
    expect(container.textContent).toContain('$3.00 for a million tokens in');
  });
});
