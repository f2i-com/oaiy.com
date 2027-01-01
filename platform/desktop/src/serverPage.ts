/**
 * The dashboard as a page of `oaiy-server`, in a browser: signed in with the owner's password.
 *
 * It is the same dashboard, built for a server (`npm run build:server`), and what OAIY's own window has from the desktop
 * (a key) it has from the sign-in: a session cookie no script can read, and the value the server asks for beside it with
 * every request that changes something (`X-OAIY-CSRF`), which only a page of its own can know. That value is kept here
 * in memory, and asked for again when the page is loaded.
 *
 * Some things (keys, installing programs, who may sign in) ask for the password again, ten minutes at a time: the
 * request waits for it here and is then sent once more.
 */

/** What a request of the dashboard says beside the rest of its `init`, for a server's page. */
export interface ServerInit extends RequestInit {
  /**
   * Whether the person is asked for the password where it takes one. Unsaid: for a change, and not for a read. A page that
   * sends something by itself, every few seconds, says no: nobody is asked for a password they did nothing to be asked for.
   */
  asks?: boolean;
  /** The caller's time limit: stopped while the person types, and begun again with what is sent after. */
  clock?: { stop(): void; start(): AbortSignal };
}

/** Whether this build is the server's (set by vite.config.ts; the desktop's is not). */
export const SERVER_PAGE: boolean = typeof __OAIY_SERVER_PAGE__ !== 'undefined' && __OAIY_SERVER_PAGE__;

declare const __OAIY_SERVER_PAGE__: boolean | undefined;

export type Standing = 'asking' | 'signed-in' | 'signed-out' | 'new' | 'unreachable';

interface State {
  readonly standing: Standing;
  /** Something waits for the password to be given again. */
  readonly confirming: boolean;
}

let state: State = { standing: 'asking', confirming: false };
let csrf = '';
let confirmed: { promise: Promise<boolean>; settle: (yes: boolean) => void } | null = null;
const watchers = new Set<() => void>();

function become(next: Partial<State>): void {
  state = { ...state, ...next };
  for (const tell of watchers) tell();
}

/** For `useSyncExternalStore`. */
export const serverState = (): State => state;
export function watchServerState(tell: () => void): () => void {
  watchers.add(tell);
  return () => {
    watchers.delete(tell);
  };
}

/** What the server said was wrong, in its words. */
export class SignInError extends Error {}

interface Said {
  csrf?: string;
  authenticated?: boolean;
  loginConfigured?: boolean;
  error?: { code?: string; message?: string };
}

async function ask(path: string, body?: unknown): Promise<Said> {
  let response: Response;
  try {
    response = await fetch(path, body === undefined ? { credentials: 'same-origin' } : {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', ...(csrf ? { 'X-OAIY-CSRF': csrf } : {}) },
      body: JSON.stringify(body),
    });
  } catch {
    throw new SignInError('The server isn’t answering. It may be starting, or the connection to it has closed.');
  }
  const said = (await response.json().catch(() => ({}))) as Said;
  if (!response.ok) throw new SignInError(said.error?.message ?? `The server answered with an error (${response.status}).`);
  return said;
}

function signedIn(said: Said): void {
  csrf = said.csrf ?? '';
  become({ standing: 'signed-in' });
}

/** Whether this browser is signed in, and if not, whether there is an owner login yet. */
export async function findOut(): Promise<void> {
  try {
    const said = await ask('/api/auth/session');
    if (said.authenticated) return signedIn(said);
    const info = await ask('/api/auth/info');
    become({ standing: info.loginConfigured ? 'signed-out' : 'new' });
  } catch {
    become({ standing: 'unreachable' });
  }
}

export const signIn = async (password: string, remember: boolean) => signedIn(await ask('/api/auth/login', { password, remember }));
/** The first owner: the code from the server's console, and the password they choose. */
export const makeOwner = async (code: string, password: string) => signedIn(await ask('/api/auth/setup', { code, password }));
/** A link from the server's console (`oaiy-server auth session-link`), which works once. */
export const signInByLink = async (code: string) => signedIn(await ask('/api/auth/link', { code }));

/** Sign out. It throws where the server did not: this browser is then still signed in, and the page says so. */
export async function signOut(): Promise<void> {
  const leave = () => ask('/api/auth/logout', {});
  await leave().catch(async () => {
    if (await sessionStands()) await leave();
  });
  gone();
}

/** Ask again for the value that goes with changes (a sign-in in another tab made a new one). Whether there is a session. */
async function sessionStands(): Promise<boolean> {
  const said = await ask('/api/auth/session');
  csrf = said.csrf ?? '';
  return said.authenticated === true;
}

/** The session is over: what waited for the password is not sent, now or after the next sign-in. */
function gone(): void {
  csrf = '';
  settle(false);
  become({ standing: 'signed-out' });
}

/** The password given again: what waits for it goes on. */
export async function confirmPassword(password: string): Promise<void> {
  await ask('/api/auth/elevate', { password });
  settle(true);
}
export const declineConfirm = () => settle(false);

function settle(yes: boolean): void {
  confirmed?.settle(yes);
  confirmed = null;
  become({ confirming: false });
}

/** Ask for the password once, whatever number of requests wait for it. */
function askAgain(): Promise<boolean> {
  if (!confirmed) {
    let settleIt: (yes: boolean) => void = () => undefined;
    const promise = new Promise<boolean>((resolve) => {
      settleIt = resolve;
    });
    confirmed = { promise, settle: settleIt };
    become({ confirming: true });
  }
  return confirmed.promise;
}

const reads = (init?: RequestInit) => ['GET', 'HEAD'].includes((init?.method ?? 'GET').toUpperCase());

async function codeOf(response: Response): Promise<string | undefined> {
  const said = (await response.clone().json().catch(() => null)) as Said | null;
  return said?.error?.code;
}

/** `fetch` for a request to this page's own server: on its session, and sent again once the password was given again. */
export async function serverFetch(url: string, init: ServerInit = {}): Promise<Response> {
  const { asks = !reads(init), clock, ...rest } = init;
  const send = (signal = rest.signal) => {
    const headers = new Headers(rest.headers);
    if (!reads(init)) headers.set('X-OAIY-CSRF', csrf);
    return fetch(url, { ...rest, signal, headers, credentials: 'same-origin' });
  };
  let response = await send();
  if (response.status === 403 && !reads(init) && (await codeOf(response)) === 'csrf' && (await sessionStands().catch(() => false))) {
    response = await send();
  }
  if (response.status === 401) {
    gone();
  } else if (response.status === 403 && asks && (await codeOf(response)) === 'elevation_required') {
    clock?.stop();
    if (await askAgain()) return send(clock?.start());
  }
  return response;
}
