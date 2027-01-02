// Settings → Agent → Looking things up: the search engine and its key or address, and the browser's window.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({ get: vi.fn(), set: vi.fn(), chromeCode: vi.fn(), forgetChrome: vi.fn() }));
vi.mock('./api', async (importOriginal) => ({ ...(await importOriginal<typeof import('./api')>()), agentWeb: m }));

import { AgentWebSection } from './AgentWeb';

const WEB = { settings: { searxng: '', showBrowser: false, chrome: false }, braveKey: false, browser: { name: 'Chrome' }, canShow: true, chrome: { joined: null as string | null, code: false, folder: 'C:\\OAIY\\chrome-extension' } };
let host: HTMLDivElement;
let root: Root;
const settle = () => act(async () => void (await new Promise((r) => setTimeout(r, 0))));
const render = async () => {
  await act(async () => root.render(<AgentWebSection />));
  await settle();
};
const type = async (el: HTMLInputElement | HTMLSelectElement, value: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')!.set!.call(el, value);
    el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }));
  });
  await settle();
};
const choice = (label: string) => [...host.querySelectorAll('label')].find((l) => l.firstElementChild?.textContent === label)!.querySelector('select')!;
const engine = () => choice('Search with');
const button = (text: string) => [...host.querySelectorAll('button')].find((b) => b.textContent!.trim() === text)!;
const press = async (el: HTMLElement) => {
  await act(async () => el.click());
  await settle();
};

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  m.get.mockReset().mockResolvedValue(WEB);
  m.set.mockReset().mockImplementation(async (n: { searxng: string; showBrowser: boolean; chrome: boolean; braveKey?: string }) => ({ ...WEB, settings: { searxng: n.searxng, showBrowser: n.showBrowser, chrome: n.chrome }, braveKey: n.braveKey !== undefined ? !!n.braveKey : WEB.braveKey }));
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

describe('how the Agent looks things up', () => {
  it('is not shown by a desktop that does not open the web', async () => {
    m.get.mockResolvedValue(null);
    await render();
    expect(host.textContent).toBe('');
  });

  it('keeps a key, never shows it, and lets go of it', async () => {
    await render();
    expect(host.textContent).toContain('in Chrome, in a clean window with none of your sign-ins');
    const select = engine();
    await type(select, 'brave');
    expect(m.set).not.toHaveBeenCalled();
    const save = () => host.querySelector<HTMLButtonElement>('button[type=submit]')!;
    expect(save().disabled).toBe(true);
    await type(host.querySelector<HTMLInputElement>('input[type=password]')!, ' a-key ');
    await press(save());
    expect(m.set).toHaveBeenLastCalledWith({ searxng: '', showBrowser: false, chrome: false, braveKey: 'a-key' });
    expect(host.querySelector<HTMLInputElement>('input[type=password]')!.value).toBe('');
    expect(host.textContent).toContain('Saved');
    await type(select, 'duckduckgo');
    expect(m.set).toHaveBeenLastCalledWith({ searxng: '', showBrowser: false, chrome: false, braveKey: '' });
  });

  it('takes an address, says what is wrong with one, and shows the browser', async () => {
    await render();
    await type(engine(), 'searxng');
    await type(host.querySelector<HTMLInputElement>('input[type=url]')!, 'http://192.168.1.20:8888');
    m.set.mockRejectedValueOnce(new Error('that is not an address'));
    await press(host.querySelector<HTMLButtonElement>('button[type=submit]')!);
    expect(host.querySelector('[role=alert]')!.textContent).toContain('Not saved: that is not an address');
    await press(host.querySelector<HTMLInputElement>('input[role=switch]')!);
    expect(m.set).toHaveBeenLastCalledWith({ searxng: '', showBrowser: true, chrome: false });
  });

  it('joins the person\'s own Chrome: the steps, a code shown once, and the end of it', async () => {
    m.chromeCode.mockReset().mockResolvedValue({ code: 'oaiy-the-code' });
    await render();
    await type(choice('Browser'), 'chrome');
    expect(m.set).toHaveBeenLastCalledWith({ searxng: '', showBrowser: false, chrome: true });
    for (const said of ['in your own Chrome, where you are signed in', 'chrome://extensions', 'Load unpacked', 'C:\\OAIY\\chrome-extension', 'in your search history']) expect(host.textContent).toContain(said);
    expect(engine().selectedOptions[0]!.textContent).toBe('My Chrome’s search engine');
    expect(host.querySelector('input[role=switch]')).toBeNull();
    await press(button('Get a code'));
    expect(host.textContent).toContain('oaiy-the-code');
    expect(host.querySelector('[role=status]')!.textContent).toContain('Waiting for Chrome');
    // (it joins, as the card sees by itself; the code is gone from the screen then)
    const joined = { ...WEB, settings: { ...WEB.settings, chrome: true }, chrome: { ...WEB.chrome, joined: 'Google Chrome', code: true } };
    m.get.mockResolvedValue(joined);
    for (let i = 0; i < 60 && !host.textContent!.includes('Connected'); i++) await act(async () => void (await new Promise((r) => setTimeout(r, 100))));
    expect(host.textContent).toContain('Connected to Google Chrome');
    expect(host.textContent).not.toContain('oaiy-the-code');
    m.forgetChrome.mockReset().mockResolvedValue({ ...joined, chrome: WEB.chrome });
    await press(button('Disconnect'));
    expect(m.forgetChrome).toHaveBeenCalledOnce();
    expect(host.textContent).toContain('Get a code');
    await type(choice('Browser'), 'own');
    expect(m.set).toHaveBeenLastCalledWith({ searxng: '', showBrowser: false, chrome: false });
  });

  it('offers their own Chrome only on the computer it is on', async () => {
    m.get.mockResolvedValue({ ...WEB, canShow: false });
    await render();
    expect(host.textContent).not.toContain('My Chrome');
  });

  it('says what using websites needs where there is no browser', async () => {
    m.get.mockResolvedValue({ ...WEB, browser: null });
    await render();
    expect(host.textContent).toContain('needs Chrome, Edge, Brave or Chromium');
    expect(host.querySelector('input[role=switch]')).toBeNull();
  });
});
