// "What starts your flows", on the Runs page. A trigger runs a flow with nobody asking, so what matters here is that
// the person can see each one, stop it and take it away, and that the page never says one is off, on or gone when OAIY
// has it otherwise. A save replaces the whole trigger: what this page does not show must come back with it.
//
// Same convention as RunsPanel.test.tsx: raw react-dom/client + act. The page itself is rendered, as the person has it.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { triggersMock, saveMock, deleteMock, flowsMock, pluginsMock, runsMock, pushMock } = vi.hoisted(() => ({
  triggersMock: vi.fn(),
  saveMock: vi.fn(),
  deleteMock: vi.fn(),
  flowsMock: vi.fn(),
  pluginsMock: vi.fn(),
  runsMock: vi.fn(),
  pushMock: vi.fn(),
}));
vi.mock('./api', () => ({
  bridge: {
    triggers: triggersMock,
    saveTrigger: saveMock,
    deleteTrigger: deleteMock,
    flows: flowsMock,
    runs: runsMock,
    deadLetters: vi.fn().mockResolvedValue({ deadLetters: [], total: 0 }),
  },
  plugins: { list: pluginsMock },
  network: { nodes: vi.fn().mockResolvedValue({ nodes: [] }) },
  statusOf: (e: unknown) => (e as { status?: number }).status ?? null,
  NOT_ANSWERING: 'OAIY isn’t answering. It may still be starting, or it has stopped.',
}));
vi.mock('./Toasts', () => ({ useToast: () => ({ push: pushMock }) }));

import RunsPanel from './RunsPanel';
import { invalidate } from './useCached';

/** A trigger as the desktop answers it. */
const ENDED = {
  id: 'call-summary-aokie-call-ended',
  event: 'aokie.call.ended',
  flowId: 'call-summary',
  mode: 'async',
  enabled: true,
  condition: null as string | null,
  inputMap: { from: '$event.data.callerNumber' },
  sortOrder: 0,
};
const TEXT = { ...ENDED, id: 't2', event: 'aokie.sms.received', flowId: 'answer-texts', enabled: false, condition: "event.data.body.includes('hours')" };
const AOKIE = { id: 'aokie', state: 'running', dir: '', userDisabled: false, restartAttempts: 0, manifest: { name: 'Aokie', version: '1', events: ['aokie.hardware.error', 'aokie.call.ended', 'aokie.sms.received'] } };
const FLOWS = [
  { flowId: 'call-summary', name: 'Call summary' },
  { flowId: 'answer-texts', name: 'Answer texts' },
];

let host: HTMLDivElement;
let root: Root;

async function mount() {
  await act(async () => {
    root.render(<RunsPanel />);
  });
  await act(async () => {});
}
const section = () => host.querySelector<HTMLElement>('.flow-triggers')!;
const text = () => section().textContent ?? '';
const rows = () => [...section().querySelectorAll<HTMLElement>('.trigger-row')];
const toggle = (i = 0) => rows()[i].querySelector<HTMLInputElement>('input[role="switch"]')!;
const button = (label: string, within: Element = section()) => [...within.querySelectorAll('button')].find((b) => b.textContent?.includes(label))!;
const click = async (el: HTMLElement) => {
  await act(async () => el.click());
};
const choose = async (i: number, value: string) => {
  const el = section().querySelectorAll('select')[i];
  await act(async () => {
    el.value = value;
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
};
/** What the last save sent. */
const sent = () => saveMock.mock.calls.at(-1)![0] as Record<string, unknown>;

beforeEach(() => {
  invalidate();
  localStorage.clear();
  for (const m of [triggersMock, saveMock, deleteMock, flowsMock, pluginsMock, runsMock, pushMock]) m.mockReset();
  runsMock.mockResolvedValue({ runs: [], total: 0, byStatus: {} });
  flowsMock.mockResolvedValue({ flows: FLOWS });
  pluginsMock.mockResolvedValue({ plugins: [AOKIE], root: '', scan: {} });
  triggersMock.mockResolvedValue({ bindings: [ENDED, TEXT] });
  // (as the desktop: the list with the saved one in it)
  saveMock.mockImplementation(async (t: { id: string }) => {
    const { bindings } = await triggersMock();
    const at = bindings.findIndex((b: { id: string }) => b.id === t.id);
    return { bindings: at < 0 ? [...bindings, t] : bindings.map((b: { id: string }) => (b.id === t.id ? t : b)) };
  });
  deleteMock.mockResolvedValue(undefined);
  vi.stubGlobal('confirm', vi.fn().mockReturnValue(true));
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('what starts your flows', () => {
  it.each(['constructor', '__proto__', 'toString'])('keeps trigger %s editable when its id matches an object property', async (id) => {
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, id }] });
    await mount();
    expect(toggle().checked).toBe(true);
    expect(toggle().disabled).toBe(false);
    expect(button('Remove', rows()[0]).disabled).toBe(false);
    await click(toggle());
    expect(sent()).toMatchObject({ id, enabled: false });
    expect(toggle().disabled).toBe(false);
  });

  it('shows unfamiliar plugin events as words even when the name matches an object property', async () => {
    pluginsMock.mockResolvedValue({ plugins: [{ ...AOKIE, manifest: { ...AOKIE.manifest, events: ['constructor'] } }] });
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, event: 'constructor' }] });
    await mount();
    expect(text()).toContain('When “constructor” happens');
    await click(button('Add'));
    expect(section().querySelector('option[value="constructor"]')?.textContent).toBe('Constructor');
  });

  it('says each in words, with its condition and whether it is on, above the runs it makes', async () => {
    await mount();
    expect(text()).toContain('What starts your flows2');
    expect(rows()[0].textContent).toContain('When a call ends, run Call summary');
    expect(toggle(0).checked).toBe(true);
    expect(rows()[1].textContent).toContain('When a text arrives, run Answer texts');
    expect(rows()[1].textContent).toContain("Only if event.data.body.includes('hours')");
    expect(toggle(1).checked).toBe(false);
    // The event's own name is a code: a hover away, not on the page.
    expect(text()).not.toContain('aokie.call.ended');
    expect(rows()[0].querySelector('.trigger-says')!.getAttribute('title')).toBe('aokie.call.ended, from Aokie');
    const heads = [...host.querySelectorAll('h3')].map((h) => h.textContent ?? '');
    expect(heads.findIndex((t) => t.includes('What starts'))).toBeLessThan(heads.findIndex((t) => t.includes('Failed runs')));
  });

  it('says every event as what happens each time, not as what happened once, and one with no words by its name', async () => {
    // (eventWords says each of a run, in the past; one it words anew falls back to its name in quotes, and fails here)
    const said: Record<string, string> = {
      'aokie.call.incoming': 'a call comes in',
      'aokie.call.ringing': 'the phone rings',
      'aokie.call.started': 'a call starts',
      'aokie.call.answered': 'a call is answered',
      'aokie.call.ended': 'a call ends',
      'aokie.call.rejected': 'a call is turned down',
      'aokie.sms.received': 'a text arrives',
      'aokie.sms.sent': 'a text is sent',
      'aokie.sms.failed': 'a text cannot be sent',
      'aokie.appointment.requested': 'an appointment is asked for',
      'flow.succeeded': 'a flow finishes',
      'flow.failed': 'a flow fails',
      'flow.timed_out': 'a flow runs out of time',
      'flow.cancelled': 'a flow is cancelled',
      'aokie.hardware.error': '“hardware error” happens',
    };
    triggersMock.mockResolvedValue({ bindings: Object.keys(said).map((event) => ({ ...ENDED, id: event, event })) });
    await mount();
    await click(button('Show all'));
    expect(rows().map((r) => r.querySelector('.trigger-says')!.textContent)).toEqual(Object.values(said).map((s) => `When ${s}, run Call summary`));
  });

  it('names its switch and its Remove by what they are about', async () => {
    await mount();
    expect(toggle(1).getAttribute('aria-label')).toBe('When a text arrives, run Answer texts');
    expect(document.getElementById(toggle(1).getAttribute('aria-describedby')!)!.textContent).toContain('Only if');
    expect(button('Remove', rows()[1]).getAttribute('aria-label')).toBe('Remove: when a text arrives, run Answer texts');
    expect(section().getAttribute('aria-labelledby')).toBe(section().querySelector('h3')!.id);
  });

  it('says it is loading until the list is read', async () => {
    triggersMock.mockReturnValue(new Promise(() => {}));
    await mount();
    expect(text()).toContain('Loading what starts your flows');
    expect(section().querySelector('.is-loading')).not.toBeNull();
    // Not "none yet": that is not known.
    expect(text()).not.toContain('No flow starts by itself');
  });

  it('says a list that could not be read, with a way to ask again', async () => {
    triggersMock.mockRejectedValue(new Error('trigger store lock poisoned'));
    await mount();
    expect(section().querySelector('[role="alert"]')!.textContent).toContain('What starts your flows could not be read: trigger store lock poisoned.');
    expect(section().querySelector('.is-loading')).toBeNull();
    expect(text()).not.toContain('No flow starts by itself');
    triggersMock.mockResolvedValue({ bindings: [ENDED] });
    await click(button('Try again'));
    expect(section().querySelector('[role="alert"]')).toBeNull();
    expect(rows()).toHaveLength(1);
  });

  it('keeps what it read when a later read fails, and says so', async () => {
    vi.useFakeTimers();
    await mount();
    triggersMock.mockRejectedValue(new Error('busy'));
    await act(async () => vi.advanceTimersByTimeAsync(10_100));
    expect(rows()).toHaveLength(2);
    expect(text()).toContain('could not be read: busy. Showing what was read last.');
  });

  it('says how to make one when there is none', async () => {
    triggersMock.mockResolvedValue({ bindings: [] });
    await mount();
    expect(text()).toContain('No flow starts by itself yet. Ask the Agent to start one when something happens, or add it here.');
    expect(section().querySelector('.section-count')).toBeNull();
  });

  it('says of one whose flow was deleted that it starts nothing, and what it does all the same while it is on', async () => {
    const old = { ...ENDED, flowId: 'old-flow' };
    triggersMock.mockResolvedValue({ bindings: [old, ENDED, { ...old, id: 'off', enabled: false }] });
    await mount();
    expect(rows()[0].textContent).toContain('When a call ends, run old-flow');
    // It stays on, and the desktop records a failed run at each event.
    expect(rows()[0].textContent).toContain('That flow was deleted, so this only adds a failed run each time. Switch it off or remove it.');
    expect(rows()[1].textContent).not.toContain('deleted');
    expect(rows()[2].textContent).toContain('That flow was deleted, so this starts nothing.');
  });

  it('does not call a flow deleted that was only made after the names were read, or when they cannot be read', async () => {
    flowsMock.mockResolvedValueOnce({ flows: FLOWS }).mockResolvedValue({ flows: [...FLOWS, { flowId: 'fresh', name: 'Fresh one' }] });
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, flowId: 'fresh' }] });
    await mount();
    expect(rows()[0].textContent).toContain('run Fresh one');
    expect(text()).not.toContain('deleted');

    await act(async () => root.unmount());
    invalidate();
    flowsMock.mockReset();
    flowsMock.mockRejectedValue(new Error('no'));
    root = createRoot(host);
    await mount();
    expect(rows()[0].textContent).toContain('run fresh');
    expect(text()).not.toContain('deleted');
  });

  it('says of one made as a button that no event starts it', async () => {
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, mode: 'manual' }] });
    await mount();
    expect(rows()[0].textContent).toContain('A button runs Call summary');
    expect(rows()[0].textContent).toContain('Made as a button: no event starts it.');
    expect(rows()[0].textContent).not.toContain('When');
    // On or off is all one to it, so there is nothing to switch, and nothing that reads as off.
    expect(rows()[0].querySelector('input')).toBeNull();
    expect(rows()[0].classList.contains('is-off')).toBe(false);
    await click(button('Remove', rows()[0]));
    expect(deleteMock).toHaveBeenCalledWith(ENDED.id);
  });

  it('says of a button whose flow was deleted no more than that', async () => {
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, mode: 'manual', flowId: 'old-flow', enabled: false }] });
    await mount();
    expect(rows()[0].textContent).toContain('That flow was deleted, so this starts nothing.');
    expect(rows()[0].textContent).not.toContain('Switch it off');
    expect(rows()[0].classList.contains('is-off')).toBe(false);
  });

  it('says of one that is on why it starts nothing: its plugin is switched off, or nothing here reports the event', async () => {
    pluginsMock.mockResolvedValue({ plugins: [{ ...AOKIE, userDisabled: true }], root: '', scan: {} });
    triggersMock.mockResolvedValue({ bindings: [ENDED, { ...ENDED, id: 'm', event: 'mail.received' }, { ...ENDED, id: 'f', event: 'flow.failed' }, { ...ENDED, id: 'off', enabled: false }] });
    await mount();
    expect(rows()[0].textContent).toContain('Aokie is switched off, so this starts nothing until it is on.');
    expect(rows()[1].textContent).toContain('No plugin here reports this now, so this starts nothing.');
    expect(rows()[2].textContent).not.toContain('nothing');
    expect(rows()[3].textContent).not.toContain('nothing');
  });

  it('says nothing about a trigger’s plugin while the plugins could not be read', async () => {
    pluginsMock.mockRejectedValue(new Error('no'));
    await mount();
    expect(text()).not.toContain('starts nothing');
  });

  it('folds a long list to its first few, and opens it', async () => {
    triggersMock.mockResolvedValue({ bindings: Array.from({ length: 9 }, (_, i) => ({ ...ENDED, id: `t${i}` })) });
    await mount();
    expect(text()).toContain('What starts your flows9');
    expect(rows()).toHaveLength(5);
    await click(button('Show all 9'));
    expect(rows()).toHaveLength(9);
    expect(button('Show fewer').getAttribute('aria-expanded')).toBe('true');
  });

  it('asks for the list no more often than the page asks for its runs', async () => {
    vi.useFakeTimers();
    await mount();
    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(triggersMock.mock.calls.length).toBeLessThanOrEqual(runsMock.mock.calls.length);
    expect(flowsMock).toHaveBeenCalledTimes(1);
    expect(pluginsMock).toHaveBeenCalledTimes(1);
  });
});

describe('switching one', () => {
  it('sends the whole trigger back, the fields this page does not know among them', async () => {
    const odd = { ...ENDED, sortOrder: 7, condition: 'event.data.seconds > 30', note: 'kept', retry: { times: 3 } };
    triggersMock.mockResolvedValue({ bindings: [odd, TEXT] });
    await mount();
    await click(toggle(0));
    expect(sent()).toEqual({ ...odd, enabled: false });
    expect(toggle(0).checked).toBe(false);
    expect(toggle(1).checked).toBe(false);
  });

  it('changes the trigger as it is now, not as the page read it', async () => {
    await mount();
    // The Agent gave it a condition since this list was read: a save of the old one would take it away again.
    triggersMock.mockResolvedValue({ bindings: [{ ...ENDED, condition: 'event.data.missed' }, TEXT] });
    await click(toggle(0));
    expect(sent()).toMatchObject({ id: ENDED.id, condition: 'event.data.missed', enabled: false });
    expect(rows()[0].textContent).toContain('Only if event.data.missed');
  });

  it('does not make one again that was removed meanwhile', async () => {
    await mount();
    triggersMock.mockResolvedValue({ bindings: [TEXT] });
    await click(toggle(0));
    expect(saveMock).not.toHaveBeenCalled();
    expect(rows()).toHaveLength(1);
    expect(pushMock).toHaveBeenCalledWith(expect.objectContaining({ title: 'It was removed already' }));
  });

  it('puts the switch back when it could not be saved, and says so', async () => {
    let refuse!: (e: Error) => void;
    saveMock.mockReturnValue(new Promise((_, no) => (refuse = no)));
    await mount();
    await click(toggle(0));
    // As it is to be, while it is saved.
    expect(toggle(0).checked).toBe(false);
    expect(toggle(0).getAttribute('aria-busy')).toBe('true');
    expect(button('Remove', rows()[0]).disabled).toBe(true);
    await act(async () => refuse(new Error('the disk is full')));
    expect(toggle(0).checked).toBe(true);
    expect(rows()[0].querySelector('[role="alert"]')!.textContent).toContain('It could not be switched off, so it is still on: the disk is full');
    // Tried again and saved, it is not said any longer.
    saveMock.mockResolvedValue({ bindings: [{ ...ENDED, enabled: false }, TEXT] });
    await click(toggle(0));
    expect(toggle(0).checked).toBe(false);
    expect(rows()[0].querySelector('[role="alert"]')).toBeNull();
  });

  it('believes the list read after a save whose answer was lost', async () => {
    await mount();
    triggersMock.mockResolvedValueOnce({ bindings: [ENDED, TEXT] }).mockResolvedValue({ bindings: [{ ...ENDED, enabled: false }, TEXT] });
    saveMock.mockRejectedValue(new Error('OAIY did not answer within 60 seconds.'));
    await click(toggle(0));
    expect(toggle(0).checked).toBe(false);
    expect(rows()[0].querySelector('[role="alert"]')).toBeNull();
  });

  it('is not undone by a list asked for before it and answered after', async () => {
    vi.useFakeTimers();
    await mount();
    let late!: (v: unknown) => void;
    triggersMock.mockReturnValueOnce(new Promise((r) => (late = r)));
    await act(async () => vi.advanceTimersByTimeAsync(10_100));
    await click(toggle(0));
    await act(async () => late({ bindings: [ENDED, TEXT] }));
    expect(toggle(0).checked).toBe(false);
  });
});

describe('removing one', () => {
  it('asks first, then takes it away and says which', async () => {
    const confirm = vi.fn().mockReturnValueOnce(false).mockReturnValue(true);
    vi.stubGlobal('confirm', confirm);
    await mount();
    await click(button('Remove', rows()[0]));
    expect(deleteMock).not.toHaveBeenCalled();
    expect(confirm.mock.calls[0][0]).toContain('Remove “When a call ends, run Call summary”?');
    // What is left of it: the flow is not deleted.
    expect(confirm.mock.calls[0][0]).toContain('The flow stays');
    await click(button('Remove', rows()[0]));
    expect(deleteMock).toHaveBeenCalledWith(ENDED.id);
    expect(rows()).toHaveLength(1);
    expect(document.activeElement).toBe(button('Add'));
    expect(pushMock).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success', body: 'When a call ends, run Call summary.' }));
  });

  it('keeps one that could not be removed, and says so', async () => {
    deleteMock.mockRejectedValue(new Error('the disk is full'));
    await mount();
    await click(button('Remove', rows()[0]));
    expect(rows()).toHaveLength(2);
    expect(rows()[0].querySelector('[role="alert"]')!.textContent).toContain('It could not be removed: the disk is full');
  });

  it('takes one the Agent removed a moment before as removed', async () => {
    deleteMock.mockRejectedValue(Object.assign(new Error('no binding'), { status: 404 }));
    await mount();
    await click(button('Remove', rows()[0]));
    expect(rows()).toHaveLength(1);
    expect(section().querySelector('[role="alert"]')).toBeNull();
  });
});

describe('adding one', () => {
  const open = async () => {
    await mount();
    await click(button('Add'));
  };

  it('offers the plugins’ events and a flow’s end in words, what a person would use first, and the flows by name', async () => {
    flowsMock.mockResolvedValue({ flows: [...FLOWS, { flowId: 'answer-2', name: 'Answer texts' }, { flowId: 'user-macro-1', name: 'Shout', macro: true }] });
    await open();
    const [when, run] = section().querySelectorAll('select');
    expect(document.activeElement).toBe(when);
    expect([...when.querySelectorAll('optgroup')].map((g) => [g.label, ...[...g.querySelectorAll('option')].map((o) => o.textContent)])).toEqual([
      ['Aokie', 'A call ends', 'A text arrives', 'Hardware error'],
      ['Flows', 'A flow finishes', 'A flow fails', 'A flow runs out of time', 'A flow is cancelled'],
    ]);
    // A macro is a part of other flows, not one to start; two flows of one name are told apart.
    expect([...run.options].map((o) => o.textContent)).toEqual(['Choose a flow', 'Answer texts (answer-texts)', 'Answer texts (answer-2)', 'Call summary']);
    // No editor for the rest, and it says who sets it.
    expect(section().querySelectorAll('form input, form textarea')).toHaveLength(0);
    expect(section().querySelector('form')!.textContent).toContain('ask the Agent: it can set those');
  });

  it('stores it switched on, says what it does, and closes', async () => {
    await open();
    const submit = () => section().querySelector<HTMLButtonElement>('form button[type="submit"]')!;
    expect(submit().disabled).toBe(true);
    await choose(0, 'flow.failed');
    expect(section().querySelector('form')!.textContent).toContain('any flow on this computer');
    await choose(1, 'answer-texts');
    await click(submit());
    expect(sent()).toEqual({ id: 'answer-texts-flow-failed', event: 'flow.failed', flowId: 'answer-texts', mode: 'async', enabled: true, condition: null, inputMap: {} });
    expect(section().querySelector('form')).toBeNull();
    expect(rows()).toHaveLength(3);
    expect(rows()[2].textContent).toContain('When a flow fails, run Answer texts');
    // The form, which had the keyboard, is gone: it goes on from Add.
    expect(document.activeElement).toBe(button('Add'));
    expect(pushMock).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success', title: 'Added' }));
  });

  it('never replaces another trigger that has the id it would take', async () => {
    triggersMock.mockResolvedValue({ bindings: [{ ...TEXT, id: 'answer-texts-aokie-call-ended' }] });
    await open();
    await choose(0, 'aokie.call.ended');
    await choose(1, 'answer-texts');
    await click(section().querySelector<HTMLButtonElement>('form button[type="submit"]')!);
    expect(sent().id).toBe('answer-texts-aokie-call-ended-2');
  });

  it('refuses the same one twice, which would run the flow twice', async () => {
    await open();
    await choose(0, 'aokie.sms.received');
    await choose(1, 'answer-texts');
    await click(section().querySelector<HTMLButtonElement>('form button[type="submit"]')!);
    expect(saveMock).not.toHaveBeenCalled();
    expect(section().querySelector('form [role="alert"]')!.textContent).toContain('It is there already, switched off: when a text arrives, run Answer texts. Switch it on in the list.');
  });

  it('keeps the form, with what was chosen, when it could not be added', async () => {
    saveMock.mockRejectedValue(new Error('the disk is full'));
    await open();
    await choose(0, 'aokie.call.ended');
    await choose(1, 'answer-texts');
    await click(section().querySelector<HTMLButtonElement>('form button[type="submit"]')!);
    expect(section().querySelector('form [role="alert"]')!.textContent).toContain('It could not be added: the disk is full');
    expect(section().querySelectorAll('select')[1].value).toBe('answer-texts');
    expect(section().querySelector<HTMLButtonElement>('form button[type="submit"]')!.disabled).toBe(false);
  });

  it('says what could not be read for its choices, and reads it again', async () => {
    pluginsMock.mockRejectedValue(new Error('no'));
    await open();
    expect(section().querySelector('form [role="alert"]')!.textContent).toContain('only the ends of flows are listed');
    pluginsMock.mockResolvedValue({ plugins: [AOKIE], root: '', scan: {} });
    await click(button('Try again'));
    expect(section().querySelector('form [role="alert"]')).toBeNull();
    expect(section().querySelector('optgroup')!.label).toBe('Aokie');
  });

  it('closes on Escape, the keyboard back on Add', async () => {
    await open();
    await act(async () => {
      section().querySelector('select')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    });
    expect(section().querySelector('form')).toBeNull();
    expect(document.activeElement).toBe(button('Add'));
  });
});

describe('the calls themselves', () => {
  it('sends a trigger whole as JSON, and names one to remove in the path', async () => {
    const calls: { url: string; method: string; body: unknown }[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push({ url: new URL(url).pathname, method: init?.method ?? 'GET', body: init?.body ? JSON.parse(String(init.body)) : undefined });
        return new Response(init?.method === 'DELETE' ? null : JSON.stringify({ bindings: [] }), { status: init?.method === 'DELETE' ? 204 : 200 });
      }),
    );
    const { bridge } = await vi.importActual<typeof import('./api')>('./api');
    await bridge.triggers();
    await bridge.saveTrigger({ ...ENDED, note: 'kept' });
    await bridge.deleteTrigger('a/b c');
    expect(calls).toEqual([
      { url: '/api/bridge/triggers', method: 'GET', body: undefined },
      { url: '/api/bridge/triggers', method: 'POST', body: { ...ENDED, note: 'kept' } },
      { url: '/api/bridge/triggers/a%2Fb%20c', method: 'DELETE', body: undefined },
    ]);
  });
});
