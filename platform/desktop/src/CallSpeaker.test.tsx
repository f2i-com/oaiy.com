// What answers calls: OAIY Voice, or a model that hears and speaks itself. `fetch` is stubbed, so the real client in
// api.ts is what is checked.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CallSpeakers, SpeakerVoice } from './api';
import CallSpeaker from './CallSpeaker';
import { ToastProvider } from './Toasts';

const MODEL = 'minicpm-o-5.5';
/** What the desktop says of it now (null: a desktop without it), and what each choice was answered with. */
let now: CallSpeakers | null;
let chosen: string[];
let kept: SpeakerVoice[];
let heard: string[];
let refuses: string | null;
const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
  const { pathname, searchParams } = new URL(url);
  if (pathname === '/api/voice/speaker/voice' && now) {
    if (init?.method !== 'PUT') {
      heard.push(`${searchParams.get('name')} ${searchParams.get('pitch')}`);
      return new Response(new Blob(['mp3']), { status: 200 });
    }
    if (refuses) return new Response(JSON.stringify({ error: { message: refuses } }), { status: 404 });
    kept.push(JSON.parse(String(init.body)) as SpeakerVoice);
    now = { ...now, voice: kept.at(-1)! };
    return new Response(JSON.stringify(now), { status: 200 });
  }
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
  [chosen, kept, heard, refuses] = [[], [], [], null];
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

  describe('the voice it speaks in', () => {
    const WITH_VOICES: CallSpeakers = {
      chosen: MODEL,
      models: [{ name: MODEL, loaded: true }],
      loading: null,
      voice: { name: 'Original', pitch: 0 },
      voices: [
        { name: 'Original', about: 'The model’s own voice', gender: 'female' },
        { name: 'Clara', about: 'Warm and friendly', gender: 'female' },
        { name: 'Marcus', about: 'Deep and steady', gender: 'male' },
      ],
      pitches: [-4, -2, 0, 2, 4],
    };
    const voice = (name: string) => [...host.querySelectorAll<HTMLInputElement>('.lw-group input')].find((i) => i.closest('li')!.textContent!.includes(name))!;
    const button = (label: string) => host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!;
    const slide = async (to: number) => {
      const slider = host.querySelector<HTMLInputElement>('input[type=range]')!;
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(slider, String(to));
        slider.dispatchEvent(new Event('input', { bubbles: true }));
      });
    };
    let plays: ReturnType<typeof vi.spyOn>;
    beforeEach(() => {
      plays = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
      vi.spyOn(HTMLMediaElement.prototype, 'pause').mockReturnValue(undefined);
      URL.createObjectURL ??= () => '';
      URL.revokeObjectURL ??= () => {};
      vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:voice');
      vi.spyOn(URL, 'revokeObjectURL').mockReturnValue(undefined);
    });
    afterEach(() => void vi.restoreAllMocks());

    it('is offered with such a model alone, and by a desktop that has voices for it', async () => {
      await mount({ ...WITH_VOICES, chosen: '' });
      expect(host.querySelector('.lw-voice')).toBeNull();
      now = { ...WITH_VOICES, voice: undefined, voices: undefined, pitches: undefined };
      await poll();
      expect(host.querySelector('.lw-voice')).toBeNull();
      expect(text()).toContain('OAIY Voice, for when the model can’t answer');
      now = WITH_VOICES;
      await poll();
      expect([...host.querySelectorAll('.lw-group h4')].map((h) => h.textContent)).toEqual(['Female', 'Male']);
      expect(voice('Original').checked).toBe(true);
    });

    it('is heard before it is chosen, and chosen as it comes', async () => {
      await mount({ ...WITH_VOICES, voice: { name: 'Clara', pitch: -2 } });
      await act(async () => button('Hear Marcus').click());
      await settle();
      expect(heard).toEqual(['Marcus 0']);
      expect(plays).toHaveBeenCalledTimes(1);
      expect(kept).toEqual([]);
      // The chosen one is heard as it is set.
      await act(async () => button('Hear Clara').click());
      await settle();
      expect(heard.at(-1)).toBe('Clara -2');
      await act(async () => voice('Marcus').click());
      await settle();
      expect(kept).toEqual([{ name: 'Marcus', pitch: 0 }]);
      expect(voice('Marcus').checked).toBe(true);
      expect(text()).toContain('Adjust Marcus');
    });

    it('its pitch is kept, and heard, once the slider rests', async () => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
      await mount(WITH_VOICES);
      expect(text()).toContain('As it comes');
      await slide(2);
      expect(text()).toContain('Higher');
      await slide(4);
      expect(text()).toContain('Much higher');
      expect(kept).toEqual([]);
      await act(async () => void vi.advanceTimersByTime(400));
      await settle();
      expect(kept).toEqual([{ name: 'Original', pitch: 4 }]);
      expect(heard).toEqual(['Original 4']);
      // One that rests when the page is left is kept all the same.
      await slide(-2);
      await act(async () => root.render(<p>Another page</p>));
      await settle();
      expect(kept.at(-1)).toEqual({ name: 'Original', pitch: -2 });
      expect(heard).toHaveLength(1);
    });

    it('one the desktop refuses is not shown as chosen', async () => {
      await mount(WITH_VOICES);
      refuses = 'no voice called "Clara"';
      await act(async () => voice('Clara').click());
      await settle();
      expect(text()).toContain('no voice called');
      expect(voice('Original').checked).toBe(true);
    });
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
