// What answers calls: OAIY Voice, or a model that hears and speaks itself. `fetch` is stubbed, so the real client in
// api.ts is what is checked.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CallSpeakers } from './api';
import CallSpeaker from './CallSpeaker';
import { ToastProvider } from './Toasts';

const MODEL = 'minicpm-o-5.5';
/** What the desktop says of it now (null: a desktop without it), and what each choice was answered with. */
let now: CallSpeakers | null;
let chosen: string[];
let refuses: string | null;
const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
  if (new URL(url).pathname !== '/api/voice/speaker' || !now) return new Response('{"error":"no such route"}', { status: 404 });
  if (init?.method === 'PUT') {
    if (refuses) return new Response(JSON.stringify({ error: { message: refuses } }), { status: 404 });
    chosen.push((JSON.parse(String(init.body)) as { model: string }).model);
    now = { ...now, chosen: chosen.at(-1)!, loading: chosen.at(-1) ? { model: MODEL, failed: null } : null };
  }
  return new Response(JSON.stringify(now), { status: 200 });
});

let host: HTMLDivElement;
let root: Root;
const text = () => host.textContent ?? '';
const radios = () => [...host.querySelectorAll<HTMLInputElement>('input[type=radio]')];
const settle = async () => {
  for (let i = 0; i < 4; i++) await act(async () => {});
};
const poll = async () => {
  await act(async () => void vi.advanceTimersByTime(5_000));
  await settle();
};

async function mount(says: CallSpeakers | null) {
  now = says;
  await act(async () => root.render(<ToastProvider><CallSpeaker /></ToastProvider>));
  await settle();
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
  vi.stubGlobal('fetch', fetchMock);
  fetchMock.mockClear();
  [chosen, refuses] = [[], null];
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('who talks to callers', () => {
  it('is not asked where there is nothing to choose: an older desktop, or no such model', async () => {
    await mount(null);
    expect(text()).toBe('');
    now = { chosen: '', models: [] };
    await poll();
    expect(text()).toBe('');
    now = { chosen: '', models: [{ name: MODEL, loaded: false }] };
    await poll();
    expect(radios().map((r) => r.checked)).toEqual([true, false]);
    expect(text()).toContain('Who talks to callers');
  });

  it('a model is chosen, loads, and is ready; and OAIY Voice is chosen again', async () => {
    await mount({ chosen: '', models: [{ name: MODEL, loaded: false }], loading: null });
    await act(async () => radios()[1].click());
    await settle();
    expect(chosen).toEqual([MODEL]);
    expect(radios()[1].checked).toBe(true);
    expect(text()).toContain('Until then OAIY Voice answers calls');
    expect(host.querySelector('button')).toBeNull();
    now = { chosen: MODEL, models: [{ name: MODEL, loaded: true }], loading: null };
    await poll();
    expect(text()).toContain('it answers from the next call');
    await act(async () => radios()[0].click());
    await settle();
    expect(chosen).toEqual([MODEL, '']);
    expect(radios()[0].checked).toBe(true);
  });

  it('says why it did not load, and tries again', async () => {
    await mount({ chosen: MODEL, models: [{ name: MODEL, loaded: false }], loading: { model: MODEL, failed: 'no room for its weights on the GPU.' } });
    expect(text()).toContain('It did not load: no room for its weights on the GPU. OAIY Voice answers calls.');
    const again = host.querySelector('button')!;
    expect(again.textContent).toBe('Try again');
    await act(async () => again.click());
    await settle();
    expect(chosen).toEqual([MODEL]);
    expect(text()).toContain('Loading');
  });

  it('one that is gone from Engines is still shown as what was chosen', async () => {
    await mount({ chosen: MODEL, models: [], loading: null });
    expect(radios().map((r) => r.checked)).toEqual([false, true]);
    expect(text()).toContain('is not in Engines any more');
  });

  it('a choice the desktop refuses is not shown as made', async () => {
    await mount({ chosen: '', models: [{ name: MODEL, loaded: true }], loading: null });
    refuses = 'the engines are not running';
    await act(async () => radios()[1].click());
    await settle();
    expect(text()).toContain('the engines are not running');
    expect(radios()[0].checked).toBe(true);
  });
});
