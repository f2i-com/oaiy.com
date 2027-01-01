// A server's dashboard is reached through SSH, often at another port, because the computer it is open on has an OAIY of
// its own at the usual ones. "Open Engines" opened the usual port there: that computer's own engines, with the server's
// key in the address.
import React, { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

const h = vi.hoisted(() => ({ status: vi.fn(), open: vi.fn() }));
vi.mock('./api', () => ({ isTauri: () => false, tauriInvoke: vi.fn(), engines: { status: h.status, open: h.open } }));

import { ServerEngines } from './EmbeddedPage';

let host: HTMLDivElement;
let root: Root;
const opened = vi.fn(() => ({ opener: 1 }));

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  h.status.mockResolvedValue({ running: true, uiUrl: 'http://127.0.0.1:7860', gatewayUrl: 'http://127.0.0.1:8080', gatewayKey: 'k', apiPort: 17972 });
  h.open.mockResolvedValue({ url: 'http://127.0.0.1:7860/?key=abc' });
  vi.stubGlobal('open', opened);
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  opened.mockClear();
  vi.unstubAllGlobals();
});

/** The card with the dashboard open at `address`: what it says, and what its button opens. */
async function at(address: string) {
  vi.stubGlobal('location', new URL(address));
  await act(async () => root.render(<ServerEngines />));
  await act(async () => host.querySelector('button')!.click());
  return { said: host.textContent ?? '', opened: (opened.mock.calls as unknown as string[][])[0]?.[0] };
}

it('opens the engines as far from their port as the dashboard is from the server’s', async () => {
  const card = await at('http://dash.oaiy.localhost:27972/');
  expect(card.opened).toBe('http://127.0.0.1:17860/?key=abc');
  expect(card.said).toContain('ssh -L 17860:127.0.0.1:7860 -L 18080:127.0.0.1:8080 <server>');
  expect(card.said).toContain('http://127.0.0.1:18080/v1');
});

it('opens them at their own port where the dashboard is at the server’s', async () => {
  const card = await at('http://dash.oaiy.localhost:17972/');
  expect(card.opened).toBe('http://127.0.0.1:7860/?key=abc');
  expect(card.said).toContain('ssh -L 7860:127.0.0.1:7860 -L 8080:127.0.0.1:8080 <server>');
});

it('reads nothing into the port of a name of the owner’s own', async () => {
  const card = await at('https://dash.example.com/');
  expect(card.opened).toBe('http://127.0.0.1:7860/?key=abc');
  expect(card.said).toContain('-L 8080:127.0.0.1:8080 dash.example.com');
});
