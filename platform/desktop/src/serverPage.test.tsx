// The sign-in of a server's dashboard (SignIn.tsx) and the requests of its pages (serverPage.ts).
//
// Same convention as the other panel tests: raw react-dom/client + act.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import SignedIn from './SignIn';
import { serverFetch, signOut } from './serverPage';

type Answer = [number, unknown];
let answers: Record<string, Answer | Answer[]>;
let host: HTMLDivElement;
let root: Root;
let asked: { path: string; method: string; headers: Headers; body: unknown }[];

const settle = () => act(async () => {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
});
const field = (label: string) => {
  const named = [...host.querySelectorAll('label')].find((l) => l.textContent?.includes(label));
  if (!named) throw new Error(`no field ${label}: ${host.textContent}`);
  return (named.querySelector('input') ?? document.getElementById(named.htmlFor)) as HTMLInputElement;
};
const type = (label: string, value: string) => act(async () => {
  const el = field(label);
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, value);
  el.dispatchEvent(new Event('input', { bubbles: true }));
});
const press = async (name: string) => {
  await act(async () => [...host.querySelectorAll('button')].find((b) => b.textContent === name)!.click());
  await settle();
};
const problem = () => host.querySelector('[role=alert]')?.textContent;
const dialogs = () => host.querySelectorAll('dialog').length;
const show = async () => {
  await act(async () => root.render(<SignedIn><p>the dashboard</p></SignedIn>));
  await settle();
};

beforeEach(() => {
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
  asked = [];
  answers = {};
  vi.stubGlobal('fetch', async (path: string, init: RequestInit = {}) => {
    asked.push({ path, method: init.method ?? 'GET', headers: new Headers(init.headers), body: init.body ? JSON.parse(String(init.body)) : undefined });
    const found = answers[path];
    const [status, body] = Array.isArray(found?.[0]) ? (found as Answer[]).shift()! : ((found as Answer) ?? [404, {}]);
    return new Response(JSON.stringify(body), { status });
  });
  // (jsdom has no modal dialogs)
  HTMLDialogElement.prototype.showModal = function show(this: HTMLDialogElement) {
    this.open = true;
  };
});
afterEach(async () => {
  answers = { '/api/auth/logout': [200, {}] };
  await act(async () => root.unmount());
  host.remove();
  await signOut().catch(() => undefined);
  vi.unstubAllGlobals();
  window.history.replaceState(null, '', '/');
});

const wrong = (code: string, message: string) => ({ error: { code, message } });
const last = (path: string) => asked.filter((a) => a.path === path).at(-1);

test('the dashboard is behind the sign-in, and what it changes goes with the value of the session', async () => {
  answers = { '/api/auth/session': [200, { authenticated: false }], '/api/auth/info': [200, { loginConfigured: true }], '/api/auth/login': [[401, wrong('login_failed', 'The password is not right.')], [200, { authenticated: true, csrf: 'c-1' }]], '/api/x': [200, {}] };
  await show();
  expect(host.textContent).not.toContain('the dashboard');
  await type('Password', 'not this');
  await press('Sign in');
  expect(problem()).toBe('The password is not right.');
  await act(async () => field('Stay signed in').click());
  await press('Sign in');
  expect(host.textContent).toBe('the dashboard');
  expect(last('/api/auth/login')?.body).toEqual({ password: 'not this', remember: true });

  await serverFetch('/api/x', { method: 'POST', body: '{}' });
  expect(last('/api/x')?.headers.get('X-OAIY-CSRF')).toBe('c-1');
  await serverFetch('/api/x');
  expect(last('/api/x')?.headers.has('X-OAIY-CSRF')).toBe(false);
});

test('a server with no owner asks for its code and a password given twice the same', async () => {
  answers = { '/api/auth/session': [200, { authenticated: false }], '/api/auth/info': [200, { loginConfigured: false }], '/api/auth/setup': [200, { authenticated: true, csrf: 'c' }] };
  await show();
  await type('Setup code', ' ABCD-1234 ');
  await type('Choose a password', 'five or six plain words');
  await type('The same password again', 'five or six plain word');
  await press('Set up');
  expect(problem()).toMatch(/not the same/);
  expect(last('/api/auth/setup')).toBeUndefined();
  await type('The same password again', 'five or six plain words');
  await press('Set up');
  expect(host.textContent).toBe('the dashboard');
  expect(last('/api/auth/setup')?.body).toEqual({ code: 'ABCD-1234', password: 'five or six plain words' });
});

test('a sign-in link is used once and taken out of the address', async () => {
  window.history.replaceState(null, '', '/auth/link#one-time');
  answers = { '/api/auth/link': [200, { authenticated: true, csrf: 'c' }] };
  await show();
  expect(host.textContent).toBe('the dashboard');
  expect(last('/api/auth/link')?.body).toEqual({ code: 'one-time' });
  expect(window.location.pathname + window.location.hash).toBe('/');
});

async function signedIn() {
  answers = { '/api/auth/session': [200, { authenticated: true, csrf: 'c' }] };
  await show();
  expect(host.textContent).toBe('the dashboard');
}

test('what needs the password again waits for it, and is then sent once more', async () => {
  await signedIn();
  answers['/api/keys'] = [[403, wrong('elevation_required', 'Enter your password.')], [403, wrong('elevation_required', 'Enter your password.')], [200, { done: true }], [200, { done: true }]];
  answers['/api/auth/elevate'] = [200, {}];
  const both = Promise.all([serverFetch('/api/keys', { method: 'POST', body: '{}' }), serverFetch('/api/keys', { method: 'POST', body: '{}' })]);
  await settle();
  expect(dialogs()).toBe(1);
  await type('Password', 'mine');
  await press('Continue');
  expect((await both).map((r) => r.status)).toEqual([200, 200]);
  await settle();
  expect(dialogs()).toBe(0);
});

test('a password not given leaves the refusal as the answer, and a read never asks for one', async () => {
  await signedIn();
  answers['/api/keys'] = [403, wrong('elevation_required', 'Enter your password.')];
  expect((await serverFetch('/api/keys')).status).toBe(403);
  await settle();
  expect(dialogs()).toBe(0);
  const refused = serverFetch('/api/keys', { method: 'DELETE' });
  await settle();
  await press('Cancel');
  expect((await refused).status).toBe(403);
});

test('a session that has ended shows the sign-in again', async () => {
  await signedIn();
  answers['/api/x'] = [401, wrong('session_expired', 'Sign in again.')];
  await act(async () => void (await serverFetch('/api/x')));
  expect(host.querySelector('h1')?.textContent).toBe('Sign in to OAIY');
});

test('a slow typist’s change is sent, and its time limit starts again with it', async () => {
  await signedIn();
  answers['/api/keys'] = [[403, wrong('elevation_required', 'Enter your password.')], [200, { done: true }]];
  answers['/api/auth/elevate'] = [200, {}];
  const late = new AbortController();
  const clock = { stop: vi.fn(), start: vi.fn(() => new AbortController().signal) };
  const sent = serverFetch('/api/keys', { method: 'POST', body: '{}', signal: late.signal, clock });
  await settle();
  expect(clock.stop).toHaveBeenCalledTimes(1);
  await type('Password', 'mine');
  await press('Continue');
  expect((await sent).status).toBe(200);
  expect(clock.start).toHaveBeenCalledTimes(1);
});

test('what a page sends by itself asks nobody, and a read that says so does', async () => {
  await signedIn();
  answers['/api/look'] = [403, wrong('elevation_required', 'Enter your password.')];
  expect((await serverFetch('/api/look', { method: 'POST', asks: false })).status).toBe(403);
  await settle();
  expect(dialogs()).toBe(0);
  const read = serverFetch('/api/look', { asks: true });
  await settle();
  expect(dialogs()).toBe(1);
  await press('Cancel');
  expect((await read).status).toBe(403);
});

test('a sign-in in another tab does not stop this one’s changes or its sign-out', async () => {
  await signedIn();
  answers['/api/auth/session'] = [200, { authenticated: true, csrf: 'newer' }];
  answers['/api/x'] = [[403, wrong('csrf', 'no')], [200, {}]];
  expect((await serverFetch('/api/x', { method: 'POST' })).status).toBe(200);
  expect(last('/api/x')?.headers.get('X-OAIY-CSRF')).toBe('newer');
  answers['/api/auth/logout'] = [[403, wrong('csrf', 'no')], [200, {}]];
  await act(() => signOut());
  expect(asked.filter((a) => a.path === '/api/auth/logout')).toHaveLength(2);
  expect(host.querySelector('h1')?.textContent).toBe('Sign in to OAIY');
});

test('a sign-out the server did not do is not shown as one', async () => {
  await signedIn();
  answers['/api/auth/logout'] = [500, wrong('internal', 'It went wrong.')];
  await expect(signOut()).rejects.toThrow('It went wrong.');
  await settle();
  expect(host.textContent).toBe('the dashboard');
});

test('what waited for the password is not sent after the session has ended', async () => {
  await signedIn();
  answers['/api/keys'] = [403, wrong('elevation_required', 'Enter your password.')];
  const waiting = serverFetch('/api/keys', { method: 'POST' });
  await settle();
  answers['/api/x'] = [401, wrong('session_expired', 'Sign in again.')];
  await act(async () => void (await serverFetch('/api/x')));
  expect((await waiting).status).toBe(403);
  expect(asked.filter((a) => a.path === '/api/keys')).toHaveLength(1);
  answers['/api/auth/login'] = [200, { authenticated: true, csrf: 'c' }];
  await type('Password', 'mine');
  await press('Sign in');
  expect(host.textContent).toBe('the dashboard');
});
