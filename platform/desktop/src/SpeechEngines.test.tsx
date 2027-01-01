// What lightweight speech is made of: who hears, the versions, and newer ones taken and undone. A stand-in for the
// desktop answers, so the real client in api.ts is what asks.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { SpeechEngines as Engines } from './api';
import SpeechEngines from './SpeechEngines';
import { ToastProvider } from './Toasts';

const fresh = (): Engines => ({
  hears: 'tinyasr',
  engines: [
    { kind: 'stt', name: 'STT.computer', version: '1.3.0', shipped: '1.3.0', updated: false },
    { kind: 'tts', name: 'TTS.computer', version: '1.9.1', shipped: '1.9.1', updated: false },
    { kind: 'tinyasr', name: 'TinyASR', version: '2026.12.23', shipped: '2026.12.23', updated: false },
  ],
});
let kept: Engines;
let answer: Record<string, () => Response>;
const say = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
  const asked = `${init?.method ?? 'GET'} ${new URL(url).pathname}`;
  if (answer[asked]) return answer[asked]();
  if (asked === 'PUT /api/voice/engines') kept.hears = JSON.parse(String(init!.body)).hears;
  return say({ ...kept, applied: init?.method === 'PUT' ? true : null });
});

let host: HTMLDivElement;
let root: Root;
const changed = vi.fn();
const text = () => document.body.textContent ?? '';
const button = (label: RegExp) => [...host.querySelectorAll('button')].find((b) => label.test((b.getAttribute('aria-label') ?? b.textContent ?? '').trim()));
const radio = (name: string) => [...host.querySelectorAll<HTMLInputElement>('input[type="radio"]')].find((r) => r.closest('label')!.textContent!.startsWith(name))!;
const settle = () => act(async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); });
const press = async (what: HTMLElement | undefined) => { await act(async () => what!.click()); await settle(); };
const mount = async (stamp = 'a') => {
  await act(async () => root.render(<ToastProvider><SpeechEngines stamp={stamp} onChanged={changed} /></ToastProvider>));
  await settle();
};

beforeEach(() => {
  kept = fresh();
  answer = {};
  changed.mockClear();
  fetchMock.mockClear();
  vi.stubGlobal('fetch', fetchMock);
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.unstubAllGlobals();
});

describe('Speech engines', () => {
  it('shows who hears and lets the other be chosen', async () => {
    await mount();
    expect(radio('TinyASR').checked).toBe(true);
    expect(text()).toContain('STT.computer catches the short words');
    await press(radio('STT.computer'));
    expect(kept.hears).toBe('stt');
    expect(radio('STT.computer').checked).toBe(true);
    expect(changed).toHaveBeenCalledTimes(1);
  });

  it('asks the repositories only when told to, updates one engine and goes back', async () => {
    await mount();
    expect(fetchMock.mock.calls).toHaveLength(1);
    expect(button(/^Update to/)).toBeUndefined();
    const found = fresh();
    Object.assign(found.engines[0], { latest: '1.4.0', bytes: 10597536 });
    answer['POST /api/voice/engines/check'] = () => say(found);
    await press(button(/Check for updates/));
    expect(button(/^Update to/)!.textContent).toContain('Update to 1.4.0 (11 MB)');
    // (what the check found is still offered when OAIY Voice was started or stopped since)
    await mount('b');
    expect(button(/^Update to/)).toBeDefined();
    answer['POST /api/voice/engines/stt/update'] = () => {
      Object.assign(kept.engines[0], { version: '1.4.0', updated: true });
      return say({ ...kept, applied: false });
    };
    await press(button(/^Update to/));
    expect(text()).toContain('STT.computer 1.4.0 is in use');
    expect(text()).toContain('used once OAIY Voice is started again');
    answer['DELETE /api/voice/engines/stt/update'] = () => say({ ...fresh(), applied: true });
    await press(button(/^Go back to STT\.computer 1\.3\.0/));
    expect(button(/^Go back/)).toBeUndefined();
  });

  it('offers TinyASR where an older OAIY did not install it', async () => {
    Object.assign(kept.engines[2], { missing: true, bytes: 36218997 });
    await mount();
    expect(text()).toContain('so STT.computer hears callers until it is (36 MB)');
    answer['POST /api/voice/engines/tinyasr/update'] = () => say({ ...fresh(), applied: true });
    await press(button(/^Download \(36 MB\)/));
    expect(text()).toContain('TinyASR is installed');
  });

  it('offers the version OAIY ships over an earlier installation’s, without a check', async () => {
    kept.engines[0].older = true;
    kept.engines[0].bytes = 10597536;
    await mount();
    expect(text()).toContain('an earlier version');
    expect(button(/^Update to 1\.3\.0 \(11 MB\)/)).toBeDefined();
  });

  it('says why nothing was changed, and what could not be asked', async () => {
    await mount();
    answer['PUT /api/voice/engines'] = () => say({ error: { message: 'Wait for the call to finish before changing the speech engines.' } }, 400);
    await press(radio('STT.computer'));
    expect(text()).toContain('Wait for the call to finish');
    expect(radio('TinyASR').checked).toBe(true);
    const off = fresh();
    off.engines[1].error = 'api.github.com could not be reached (ENOTFOUND)';
    answer['POST /api/voice/engines/check'] = () => say(off);
    await press(button(/Check for updates/));
    expect(text()).toContain('could not be reached');
    expect(text()).not.toContain('These are the newest versions');
    answer = {};
    await press(button(/Check for updates/));
    expect(text()).toContain('These are the newest versions');
  });

  it('says why they could not be read, and reads them when asked again', async () => {
    answer['GET /api/voice/engines'] = () => say({ error: { message: 'the speech folder is locked' } }, 500);
    await mount();
    expect(host.querySelector('[role="alert"]')?.textContent).toContain('the speech folder is locked');
    answer = {};
    await press(button(/^Try again$/));
    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(radio('TinyASR').checked).toBe(true);
  });

  it('is not there on an older desktop', async () => {
    answer['GET /api/voice/engines'] = () => say({ error: { message: 'no such route' } }, 404);
    await mount();
    expect(host.querySelector('.speech-engines')).toBeNull();
  });
});
