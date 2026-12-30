// The voice the lightweight engines speak in: chosen, heard before it is, and
// changed. A small stand-in for the desktop keeps what it is told, so the real
// client in api.ts and the order of what is asked are what is checked.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LightweightVoices, VoiceChanges } from './api';
import LightweightVoice from './LightweightVoice';
import { ToastProvider } from './Toasts';

const here = { remote: false, preset: true, voiceChoice: true, backend: 'webgpu', installed: true, status: 'running' } as const;
const fresh = (): LightweightVoices => ({
  chosen: 'Serena',
  presets: [
    { name: 'Serena', about: 'Soft', gender: 'female', lowestPitch: -6, changes: {} },
    { name: 'Kit', about: 'Brisk', gender: 'male', lowestPitch: -6, changes: {} },
    { name: 'Rowan', about: 'Deep, slow', gender: 'male', lowestPitch: -3.5, changes: {} },
  ],
  own: [],
  changes: [
    { key: 'pitch', min: -6, max: 6, step: 0.5 },
    { key: 'speed', min: -25, max: 50, step: 5 },
  ],
  engine: { ...here },
  effects: { sounds: [{ name: 'laugh', label: 'Laugh', group: 'laughter' }, { name: 'guffaw', label: 'Belly laugh', group: 'laughter' }, { name: 'sigh', label: 'Sigh', group: 'breath' }], deliveries: ['whisper', 'excited'] },
});

let kept: LightweightVoices;
/** What the desktop answers in place of what it would: by `METHOD /path`. */
let refuse: Record<string, { status: number; message: string }>;
const find = (name: string) => [...kept.presets, ...kept.own].find((v) => v.name === name);
const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
  const { pathname } = new URL(url);
  const method = init?.method ?? 'GET';
  const no = refuse[`${method} ${pathname}`];
  if (no) return new Response(JSON.stringify({ error: { message: no.message } }), { status: no.status });
  const body = init?.body ? JSON.parse(String(init.body)) : {};
  const name = decodeURIComponent(pathname.split('/')[pathname.endsWith('/try') ? 5 : 4] ?? '');
  if (pathname.endsWith('/try')) return new Response(new Uint8Array([1]), { status: 200 });
  if (method === 'PUT' && !name) kept.chosen = body.voice;
  if (method === 'PUT' && name && body.base) {
    kept.own.push({ name, base: body.base, gender: 'male', lowestPitch: -6, changes: body.changes });
    kept.chosen = name;
  } else if (method === 'PUT' && name) find(name)!.changes = body.changes;
  if (method === 'DELETE') {
    kept.chosen = find(name)!.base!;
    kept.own = kept.own.filter((v) => v.name !== name);
  }
  return new Response(JSON.stringify(kept), { status: 200 });
});

let host: HTMLDivElement;
let root: Root;
const chosen = vi.fn();
const text = () => host.textContent ?? '';
const asked = (method: string, path = '/api/voice/lightweight') =>
  fetchMock.mock.calls.filter(([url, init]) => (init?.method ?? 'GET') === method && new URL(url).pathname.startsWith(path)).map(([url, init]) => [new URL(url).pathname.split('/').slice(4).join('/'), init?.body ? JSON.parse(String(init.body)) : undefined]);
const heard = () => asked('POST', '/api/voice/voices/');
const button = (label: string) => [...host.querySelectorAll('button')].find((b) => (b.getAttribute('aria-label') ?? b.textContent ?? '').trim() === label);
const radio = (name: string) => [...host.querySelectorAll<HTMLInputElement>('input[type="radio"]')].find((r) => r.closest('label')!.querySelector('strong')!.textContent === name)!;
const slider = (label: string) => [...host.querySelectorAll<HTMLLabelElement>('.lw-slider label')].find((l) => l.textContent === label)!.control as HTMLInputElement;
const said = (label: string) => slider(label).closest('.lw-slider')!.querySelector('output')!.textContent;
const settle = () => act(async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); });

async function type(input: HTMLInputElement, value: string | number) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, String(value));
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
async function press(what: HTMLElement | undefined) {
  await act(async () => what!.click());
  await settle();
}
async function rest() {
  await act(async () => { vi.advanceTimersByTime(400); });
  await settle();
}
async function mount(props: { line?: string; stamp?: string } = {}) {
  await act(async () => root.render(<ToastProvider><LightweightVoice {...props} onChosen={chosen} /></ToastProvider>));
  await settle();
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  vi.stubGlobal('fetch', fetchMock);
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockReturnValue(undefined);
  fetchMock.mockClear();
  chosen.mockClear();
  kept = fresh();
  refuse = {};
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('Choosing a lightweight voice', () => {
  it('shows the voices by group, hears one without choosing it, and chooses one', async () => {
    await mount({ line: 'Green Lawns, Aokie speaking.' });
    expect([...host.querySelectorAll('.lw-group h4')].map((h) => h.textContent)).toEqual(['Female', 'Male']);
    expect(radio('Serena').checked).toBe(true);
    await press(button('Hear Kit'));
    expect(heard()).toEqual([['Kit/try', { text: 'Green Lawns, Aokie speaking.', changes: {} }]]);
    expect(radio('Serena').checked).toBe(true);
    expect(asked('PUT')).toEqual([]);
    // Pressed again while it speaks, it stops; another voice takes its place.
    await press(button('Stop Kit'));
    expect(button('Hear Kit')).toBeTruthy();
    expect(heard()).toHaveLength(1);
    await press(radio('Kit'));
    expect(asked('PUT')).toEqual([['', { voice: 'Kit' }]]);
    expect(radio('Kit').checked).toBe(true);
    expect(chosen).toHaveBeenCalledExactlyOnceWith('Kit');
    expect(text()).toContain('Adjust Kit');
  });

  it('is not there on a desktop without it, and says what an older or a Standard paired computer does', async () => {
    refuse['GET /api/voice/lightweight'] = { status: 404, message: 'no such route' };
    await mount();
    expect(host.querySelector('.lw-voice')).toBeNull();
    refuse = {};
    kept.engine = { remote: true, preset: true, voiceChoice: false };
    await mount({ stamp: 'older' });
    expect(text()).toContain('Update OAIY there');
    expect(host.querySelector('input')).toBeNull();
    kept.engine = { remote: true, preset: false, voiceChoice: false };
    await mount({ stamp: 'standard' });
    expect(text()).toContain('speaks when that computer is away');
    expect(button('Hear Kit')!.disabled).toBe(true);
    kept.engine = { ...here, installed: false };
    await mount({ stamp: 'not installed' });
    expect(text()).toContain('Install OAIY Voice to hear the voices.');
    // (chosen before it is installed all the same)
    await press(radio('Kit'));
    expect(kept.chosen).toBe('Kit');
  });

  it('says it was not chosen, and stays with the one that was', async () => {
    await mount();
    refuse['PUT /api/voice/lightweight'] = { status: 400, message: 'the disk is full' };
    await press(radio('Kit'));
    expect(radio('Serena').checked).toBe(true);
    expect(chosen).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('the disk is full');
  });
});

describe('Adjusting it', () => {
  it('says what a slider does, hears it before it is saved, and saves once it rests', async () => {
    await mount();
    expect([said('Pitch'), said('Speed')]).toEqual(['0 semitones', '0%']);
    await type(slider('Pitch'), 6);
    await type(slider('Pitch'), 2);
    expect(said('Pitch')).toBe('+2 semitones');
    expect(asked('PUT')).toEqual([]);
    await press(button('Hear it'));
    expect(heard()).toEqual([['Serena/try', { changes: { pitch: 2 } }]]);
    await rest();
    expect(asked('PUT')).toEqual([['Serena', { changes: { pitch: 2 } }]]);
    await type(slider('Speed'), -10);
    expect(said('Speed')).toBe('−10%');
    await rest();
    expect(kept.presets[0].changes).toEqual({ pitch: 2, speed: -10 });
    expect(radio('Serena').closest('label')!.textContent).toContain('Adjusted');
    await press(button('Reset'));
    expect(said('Pitch')).toBe('0 semitones');
    await rest();
    expect(kept.presets[0].changes).toEqual({});
    expect(button('Reset')!.disabled).toBe(true);
  });

  it('keeps a change that was still resting when another voice is chosen, or the page left', async () => {
    await mount();
    await type(slider('Speed'), 20);
    await press(radio('Kit'));
    expect(asked('PUT')).toEqual([['Serena', { changes: { speed: 20 } }], ['', { voice: 'Kit' }]]);
    expect([kept.chosen, said('Speed')]).toEqual(['Kit', '0%']);
    await type(slider('Speed'), 5);
    act(() => root.unmount());
    await settle();
    expect(find('Kit')!.changes).toEqual({ speed: 5 });
    root = createRoot(host);
  });

  it('does not go back to an earlier change when its answer comes late', async () => {
    await mount();
    await type(slider('Speed'), 20);
    let answer!: () => void;
    fetchMock.mockImplementationOnce(() => new Promise((r) => { answer = () => { kept.presets[0].changes = { speed: 20 }; r(new Response(JSON.stringify(kept))); }; }));
    await rest();
    await type(slider('Speed'), 35);
    await act(async () => answer());
    await settle();
    expect(said('Speed')).toBe('+35%');
    await rest();
    expect(find('Serena')!.changes).toEqual({ speed: 35 });
  });

  it('puts a slider back when the change could not be saved', async () => {
    await mount();
    refuse['PUT /api/voice/lightweight/Serena'] = { status: 400, message: 'the disk is full' };
    await type(slider('Speed'), 20);
    await rest();
    expect(said('Speed')).toBe('0%');
    expect(document.body.textContent).toContain('the disk is full');
  });

  it('speaks each change once it rests, where asked to', async () => {
    await mount();
    await press(host.querySelector<HTMLInputElement>('input[type="checkbox"]')!);
    await type(slider('Pitch'), 1);
    expect(heard()).toEqual([]);
    await rest();
    expect(heard()).toEqual([['Serena/try', { changes: { pitch: 1 } }]]);
  });

  it('ends a deep voice’s pitch where the engine does', async () => {
    kept.chosen = 'Rowan';
    await mount();
    expect([slider('Pitch').min, slider('Pitch').max]).toEqual(['-3.5', '6']);
  });
});

describe('A voice of one’s own', () => {
  const copy = async (name: string) => {
    await press(button('Save a copy…'));
    await type(host.querySelector<HTMLInputElement>('input[aria-label="Name of the copy"]')!, name);
    await press(button('Save'));
  };

  it('is saved from the one chosen with its changes, copied again, and deleted when asked twice', async () => {
    kept.chosen = 'Kit';
    await mount();
    await type(slider('Pitch'), -2);
    await copy('Front desk');
    const mine: VoiceChanges = { pitch: -2 };
    expect(kept.own).toEqual([{ name: 'Front desk', base: 'Kit', gender: 'male', lowestPitch: -6, changes: mine }]);
    expect(radio('Front desk').checked).toBe(true);
    expect(chosen).toHaveBeenLastCalledWith('Front desk');
    expect(text()).toContain('From Kit');
    await copy('Night line');
    expect(kept.own[1]).toMatchObject({ name: 'Night line', base: 'Kit', changes: mine });
    await press(button('Delete…'));
    expect(kept.own).toHaveLength(2);
    await press(button('Delete'));
    expect(kept.own.map((v) => v.name)).toEqual(['Front desk']);
    expect(radio('Kit').checked).toBe(true);
    expect(chosen).toHaveBeenLastCalledWith('Kit');
    expect(button('Delete…')).toBeUndefined();
  });

  it('says why a name was refused, and keeps the name to change', async () => {
    await mount();
    refuse['PUT /api/voice/lightweight/Kit'] = { status: 400, message: 'there is a voice called Kit already: choose another name' };
    await copy('Kit');
    expect(document.body.textContent).toContain('there is a voice called Kit already');
    expect(host.querySelector<HTMLInputElement>('input[aria-label="Name of the copy"]')!.value).toBe('Kit');
  });
});

describe('Laughs, sighs and ways to speak', () => {
  it('are heard one at a time in the voice as its sliders are, in the person’s own line where one is said', async () => {
    kept.chosen = 'Kit';
    await mount();
    await type(slider('Pitch'), -2);
    await press(button('Hear Belly laugh'));
    expect(heard().at(-1)).toEqual(['Kit/try', { text: '[guffaw]', changes: { pitch: -2 } }]);
    await press(button('Hear Whisper'));
    const [, asked] = heard().at(-1)!;
    expect(asked.text).toMatch(/^\[whisper\] \w/);
    expect([...host.querySelectorAll('.lw-effects h4')].map((h) => h.textContent)).toEqual(['Laughs', 'Breaths', 'Ways to speak']);
  });

  it('are not offered where the engine only says words, or by an older desktop', async () => {
    kept.effects = null;
    await mount();
    expect(host.querySelector('.lw-effects')).toBeNull();
    expect(radio('Serena').checked).toBe(true);
  });
});
