/**
 * The app in the preview, asking AI models through OAIY's orchestration (docs/ORCHESTRATION.md): the host's side of it.
 *
 * The app's frame has no address of its own and is given no key, so this page asks for it: it puts the app's question to
 * OAIY (whose person answers it in OAIY's window, seeing that it is the app being built here), keeps the session's token,
 * and passes on what the app asks of its own session and nothing else. The app is told everything but the token. The same
 * session goes on over a change to the app, which opens its frame afresh.
 *
 * An app sends `{method, path, body}` under the action `oaiyAgents`; a web app, whose frame lets only requests to its own
 * routes through, fetches `/api/orchestration/…` with `softn:api`. Both are the paths of the API itself.
 */
export const AGENTS_ACTION = 'oaiyAgents';
const API = '/api/orchestration';

export interface PreviewedApp {
  /** One app of one project: what a session is kept by. */
  key: string;
  id: string;
  name: string;
  project: string;
}

export interface DesktopAt {
  origin: string;
  token: string;
}

export interface Answer {
  status: number;
  body: unknown;
}

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value);
const refused = (status: number, code: string, message: string): Answer => ({ status, body: { error: { code, message } } });

/** What of the API an app may ask for: its session and its runs. (`/requests` is answered here.) */
const OWN = /^\/(?:session(?:\/end)?|runs(?:\/[A-Za-z0-9._:-]+(?:\/(?:resume|cancel|commits|replay|decisions(?:\/[A-Za-z0-9._:%-]+(?:\/cancel)?)?|pictures(?:\/[A-Za-z0-9_]+)?))?)?)(?:\?[A-Za-z0-9=&.]*)?$/;

export class AgentsHost {
  /** Each app's session, by its key, for as long as this page is open. */
  private readonly tokens = new Map<string, string>();
  /** The question each app waits on. */
  private readonly asking = new Map<string, { id: string; code: string; asked: string }>();

  constructor(private readonly desktop: () => DesktopAt | null) {}

  /** A web app's request, as its frame sends it (`nativeRequest`); null where it is not one for here. */
  async request(app: PreviewedApp, input: Record<string, unknown> | undefined): Promise<Answer | null> {
    const url = typeof input?.url === 'string' ? input.url : '';
    if (!url.startsWith(`${API}/`)) return null;
    const options = isRecord(input?.options) ? input.options : {};
    let body = options.body;
    if (typeof body === 'string') {
      try {
        body = JSON.parse(body);
      } catch {
        return refused(400, 'invalid_request', 'the body is JSON');
      }
    }
    return this.answer(app, { method: options.method ?? 'GET', path: url.slice(API.length), body });
  }

  async answer(app: PreviewedApp, input: Record<string, unknown> | undefined): Promise<Answer> {
    const method = String(input?.method ?? 'GET').toUpperCase();
    const path = typeof input?.path === 'string' ? input.path : '';
    const desktop = this.desktop();
    if (!desktop) return refused(503, 'no_oaiy', 'the Agent is not connected to OAIY on this computer, which holds the AI models');
    try {
      if (method === 'POST' && path === '/requests') return await this.ask(desktop, app, input?.body);
      if (method === 'GET' && path.startsWith('/requests/')) return await this.asked(desktop, app, path);
      if ((method !== 'GET' && method !== 'POST') || !OWN.test(path)) return refused(404, 'not_found', 'an app in the preview reaches its own session and runs');
      const token = this.tokens.get(app.key);
      if (!token) return refused(401, 'session_ended', 'this app has not been let in: ask with POST /requests');
      // (which app a run is of is this page's to say, as it is when the app asks to be let in)
      const body = method === 'POST' && path === '/runs' && isRecord(input?.body) ? { ...input.body, appId: app.id } : input?.body;
      const answer = await call(desktop, token, method, `${API}${path}`, body);
      if (answer.status === 401 && this.tokens.get(app.key) === token) this.tokens.delete(app.key);
      return answer;
    } catch (error) {
      return refused(503, 'no_oaiy', `OAIY did not answer: ${(error as Error).message}`);
    }
  }

  /** Put the app's question to OAIY, once: asked again while it waits (a frame opened afresh), it is the same question. */
  private async ask(desktop: DesktopAt, app: PreviewedApp, body: unknown): Promise<Answer> {
    if (!isRecord(body)) return refused(400, 'invalid_request', 'the body says which agents the app has');
    // (who asks is this page's to say, not the app's)
    const question = { ...body, app: { id: app.id, name: app.name }, project: app.project };
    const asked = JSON.stringify(question);
    const waiting = this.asking.get(app.key);
    if (waiting?.asked === asked) {
      const still = await call(desktop, null, 'GET', `${API}/requests/${encodeURIComponent(waiting.id)}`);
      // (approved while the frame was opened afresh: it asks where the question stands, and has its answer then)
      if (isRecord(still.body) && (still.body.status === 'pending' || still.body.status === 'approved')) return { status: 200, body: { requestId: waiting.id, code: waiting.code, status: 'pending' } };
    }
    const answer = await call(desktop, desktop.token, 'POST', '/api/ai/orchestration/requests', question);
    if (isRecord(answer.body) && typeof answer.body.requestId === 'string') {
      this.asking.set(app.key, { id: answer.body.requestId, code: String(answer.body.code ?? ''), asked });
    }
    return answer;
  }

  private async asked(desktop: DesktopAt, app: PreviewedApp, path: string): Promise<Answer> {
    const waiting = this.asking.get(app.key);
    if (!waiting || path !== `/requests/${waiting.id}`) return refused(404, 'not_found', 'this app asked no such question');
    const answer = await call(desktop, null, 'GET', `${API}${path}`);
    if (!isRecord(answer.body) || answer.body.status === 'pending') return answer;
    if (answer.body.status !== undefined) this.asking.delete(app.key);
    const { token, ...told } = answer.body;
    if (typeof token === 'string') this.tokens.set(app.key, token);
    return { status: answer.status, body: told };
  }
}

async function call(desktop: DesktopAt, token: string | null, method: string, path: string, body?: unknown): Promise<Answer> {
  const reply = await fetch(`${desktop.origin}${path}`, {
    method,
    headers: { 'content-type': 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) },
    ...(method === 'POST' ? { body: JSON.stringify(body ?? {}) } : {}),
  });
  const text = await reply.text();
  let said: unknown = null;
  try {
    said = text ? JSON.parse(text) : null;
  } catch {
    /* an older OAIY has no such route, and says so in words */
  }
  if (!isRecord(said) && !reply.ok) return refused(reply.status, reply.status === 404 ? 'no_oaiy' : 'failed', reply.status === 404 ? 'this OAIY is older than its orchestration: update it' : `OAIY answered ${reply.status}`);
  return { status: reply.status, body: said };
}
