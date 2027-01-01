/**
 * OAIY Desktop, as the app reaches it: the bridge on this computer
 * (http://127.0.0.1:17972 by default) that runs the plugins (Aokie: the phone),
 * holds their events, and takes their commands. The same contract FormLogic
 * uses (docs/ecosystem/OAIY_PLATFORM.md): an open health check, pairing (the
 * person approves a code in the desktop's window, and the page gets a token),
 * then the event ring and connector commands with that token.
 */

export const DESKTOP_ORIGIN = 'http://127.0.0.1:17972';

export interface DesktopHealth {
  product: string;
  protocol: string;
  version: string;
}

/** An event as a plugin sent it (the desktop-event envelope). */
export interface DesktopEvent {
  seq: number;
  name: string;
  source: string;
  correlationId: string;
  idempotencyKey: string;
  occurredAt: string;
  data: Record<string, unknown>;
}

/** Who named a contact, or wrote a fact: the person (`owner`) or the receptionist (`agent`). */
export type ContactBy = 'owner' | 'agent';

/**
 * A person as OAIY Desktop's Contacts keep them (the dashboard's AI
 * Receptionist → Contacts): their name (the person's own, `nameBy: owner`,
 * is never changed by the receptionist), the person's notes for the
 * receptionist, and what it remembered (`facts`).
 */
export interface Contact {
  /** The last nine digits of their number: the same person however it is written. */
  key: string;
  /** The number last seen for them ('' when only the key is known). */
  number: string;
  name: string;
  nameBy: ContactBy | null;
  notes: string;
  facts: Array<{ text: string; at: string; by: ContactBy }>;
  createdAt: string;
  updatedAt: string;
}

/** A contact as the desktop answered it (anything missing read as empty), or null when it is not one. */
export function readContact(value: unknown): Contact | null {
  if (!isRecord(value) || typeof value.key !== 'string' || !value.key) return null;
  const by = (v: unknown): ContactBy | null => (v === 'owner' || v === 'agent' ? v : null);
  const text = (v: unknown) => (typeof v === 'string' ? v : '');
  return {
    key: value.key,
    number: text(value.number),
    name: text(value.name),
    nameBy: by(value.nameBy),
    notes: text(value.notes),
    facts: (Array.isArray(value.facts) ? value.facts : []).filter(isRecord).filter((f) => typeof f.text === 'string' && f.text.trim()).map((f) => ({ text: String(f.text), at: text(f.at), by: by(f.by) ?? 'agent' })),
    createdAt: text(value.createdAt),
    updatedAt: text(value.updatedAt),
  };
}

/** A paired computer's language model, as the desktop's engine catalogue lists it (OAIY Network). */
export interface NetworkModel {
  /** `engine:llm:node.<nodeId>/<model>`: what `chooseEngineModel` takes. */
  id: string;
  model: string;
  node: string;
  nodeName: string;
  /** It answers now (its computer is online and its engines up). */
  ready: boolean;
  /** Its computer answers, whether or not its engines are up (a desktop that does not say leaves it out). */
  nodeOnline?: boolean;
  /** Its context window, in tokens, as that computer's engine has it (a desktop that does not say leaves it out). */
  contextTokens?: number;
  /** It is this desktop's engine's language model now, in place of its own. */
  chosen: boolean;
}

export class DesktopError extends Error {
  constructor(message: string, readonly status = 0, readonly code = '') {
    super(message);
  }
}

const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

async function reply(resp: Response): Promise<unknown> {
  const text = await resp.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!resp.ok) {
    const err = isRecord(body) ? body.error : null;
    const code = isRecord(err) ? String(err.code ?? '') : '';
    const message = isRecord(err) ? String(err.message ?? code) : typeof err === 'string' ? err : `HTTP ${resp.status}`;
    throw new DesktopError(resp.status === 401 || resp.status === 403 ? `OAIY Desktop refused this page (${message}): pair it again` : message, resp.status, code);
  }
  return body;
}

/** Whether OAIY Desktop answers at `origin` (null when nothing does, or something else does). */
export async function desktopHealth(origin = DESKTOP_ORIGIN, signal?: AbortSignal): Promise<DesktopHealth | null> {
  try {
    const resp = await fetch(`${origin}/api/health`, { signal });
    if (!resp.ok) return null;
    const body = (await resp.json()) as Record<string, unknown>;
    if (body.product !== 'oaiy-desktop' || !String(body.protocol ?? '').startsWith('oaiy-bridge/1')) return null;
    return { product: String(body.product), protocol: String(body.protocol), version: String(body.version ?? '') };
  } catch {
    return null;
  }
}

/** Ask to pair: the desktop shows `code`, and the person approves it there. */
export async function startPairing(origin: string, label: string, signal?: AbortSignal): Promise<{ pairingId: string; code: string }> {
  const body = await reply(await fetch(`${origin}/api/bridge/pairing`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    // An Agent's access (its phone, calendar, contacts and settings tools), not an app's: the desktop asks the person for it.
    body: JSON.stringify({ product: 'oaiy-app', label, access: 'agent' }),
    signal,
  }));
  if (!isRecord(body) || typeof body.pairingId !== 'string' || typeof body.code !== 'string') throw new DesktopError('OAIY Desktop did not start pairing');
  return { pairingId: body.pairingId, code: body.code };
}

/** Where a pairing request stands; the token once it is approved. */
export async function pairingStatus(origin: string, pairingId: string, signal?: AbortSignal): Promise<{ status: 'pending' | 'approved' | 'denied' | 'expired'; token?: string }> {
  const resp = await fetch(`${origin}/api/bridge/pairing/${encodeURIComponent(pairingId)}`, { signal });
  if (resp.status === 404) return { status: 'expired' };
  const body = await reply(resp);
  const status = isRecord(body) ? String(body.status) : '';
  const token = isRecord(body) && typeof body.token === 'string' ? body.token : undefined;
  return { status: (['pending', 'approved', 'denied', 'expired'].includes(status) ? status : 'pending') as 'pending', token };
}

/** A run's ends (the bridge's terminal states). */
const RUN_ENDED = new Set(['succeeded', 'failed', 'timed_out', 'cancelled']);

/** A paired OAIY Desktop: its events and its plugins' commands. */
export class Desktop {
  constructor(readonly origin: string, readonly token: string) {}

  private headers(): Record<string, string> {
    return { authorization: `Bearer ${this.token}`, 'content-type': 'application/json' };
  }

  /** Events after `since` (a sequence number), and the position to ask from next. */
  async events(since: number, signal?: AbortSignal, limit = 200): Promise<{ events: DesktopEvent[]; next: number }> {
    const body = await reply(await fetch(`${this.origin}/api/bridge/events?since=${since}&limit=${limit}`, { headers: this.headers(), signal }));
    const list = isRecord(body) && Array.isArray(body.events) ? body.events : [];
    const events: DesktopEvent[] = [];
    for (const item of list) {
      if (!isRecord(item) || !isRecord(item.envelope)) continue;
      const e = item.envelope;
      events.push({
        seq: Number(item.seq) || 0,
        name: String(e.name ?? ''),
        source: String(e.source ?? ''),
        correlationId: String(e.correlationId ?? ''),
        idempotencyKey: String(e.idempotencyKey ?? ''),
        occurredAt: String(e.occurredAt ?? ''),
        data: isRecord(e.data) ? e.data : {},
      });
    }
    const next = isRecord(body) && typeof body.next === 'number' ? body.next : since;
    return { events, next };
  }

  /**
   * A plugin's command (such as Aokie's `sms.send`), and what it answered.
   * `idempotencyKey` makes a repeat harmless: the same key gets the same result.
   */
  async command(connector: string, command: string, payload: Record<string, unknown>, idempotencyKey: string, signal?: AbortSignal): Promise<unknown> {
    const body = await reply(await fetch(`${this.origin}/api/bridge/connectors/${encodeURIComponent(connector)}/request`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ command, payload, idempotencyKey }),
      signal,
    }));
    // {ok, result: {ok, data}}: the plugin's own answer inside the desktop's.
    const result = isRecord(body) ? body.result : null;
    if (isRecord(result) && result.ok === false) {
      const err = isRecord(result.error) ? result.error : {};
      throw new DesktopError(String(err.message ?? 'the command failed'), 0, String(err.code ?? 'command_failed'));
    }
    return isRecord(result) && 'data' in result ? result.data : result;
  }

  /**
   * One of a plugin's service-definition actions (such as `aokie.phone`'s
   * `sms.threads`), through the desktop's gated route, and what it answered.
   * `idempotencyKey` makes a repeat harmless (journalled actions need one).
   */
  async invokeAction(definition: string, actionId: string, input: Record<string, unknown>, idempotencyKey: string, signal?: AbortSignal): Promise<unknown> {
    const body = await reply(await fetch(`${this.origin}/api/services/actions/${encodeURIComponent(definition)}/${encodeURIComponent(actionId)}/invoke`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ input, idempotencyKey }),
      signal,
    }));
    // {ok, result: {ok, data}}: the plugin's own answer inside the desktop's.
    const result = isRecord(body) ? body.result : null;
    if (isRecord(result) && result.ok === false) {
      if (typeof result.error === 'string') throw new DesktopError(result.error, 0, 'action_failed');
      const err = isRecord(result.error) ? result.error : {};
      throw new DesktopError(String(err.message ?? 'the action failed'), 0, String(err.code ?? 'action_failed'));
    }
    return isRecord(result) && 'data' in result ? result.data : result;
  }

  /**
   * Take (or renew) a lease: one holder at a time for a job several pages
   * could each do, such as answering text messages. `prefer` takes it over.
   */
  async lease(name: string, holder: string, ttlMs: number, prefer = false, signal?: AbortSignal): Promise<{ granted: boolean; holder: string }> {
    const body = await reply(await fetch(`${this.origin}/api/bridge/leases/${encodeURIComponent(name)}`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ holder, ttlMs, prefer }),
      signal,
    }));
    return { granted: isRecord(body) && body.granted === true, holder: isRecord(body) ? String(body.holder ?? '') : '' };
  }

  /** Give a lease up. */
  async release(name: string, holder: string): Promise<void> {
    await fetch(`${this.origin}/api/bridge/leases/${encodeURIComponent(name)}`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ holder, release: true }),
      keepalive: true,
    }).catch(() => {});
  }

  /**
   * The desktop's call events (server-sent: `call.started`, `call.caller`,
   * `call.said`, `call.speech_started`, `call.interrupted`, `call.error`,
   * `call.ended`; and, when the owner lets the receptionist try to reach them,
   * `call.transfer` (how a request came out), `call.handoff` (the owner took the
   * call), `call.line_replaced` (a line of ours that promised a transfer was not
   * said, and the desktop's own was, in its place) and `voice.features` (what
   * the receptionist may do)) until `signal`
   * aborts or the stream ends.
   */
  async voiceEvents(onEvent: (event: Record<string, unknown>) => void, signal: AbortSignal): Promise<void> {
    return this.follow('/api/voice/events', "OAIY Desktop's call events", onEvent, signal);
  }

  /** The calls the desktop is on now (their ids): those it answers, and those the owner has taken. */
  async liveCalls(signal?: AbortSignal): Promise<string[]> {
    const body = await reply(await fetch(`${this.origin}/api/voice/calls`, { headers: this.headers(), signal }));
    return isRecord(body) && Array.isArray(body.calls) ? body.calls.map(String) : [];
  }

  /**
   * Which of the desktop's modules (the phone, the calendar) are on: its
   * snapshot, as `modules.ts` reads it. An older desktop answers 404 (a
   * DesktopError with that status).
   */
  async modules(signal?: AbortSignal): Promise<unknown> {
    return reply(await fetch(`${this.origin}/api/modules`, { headers: this.headers(), signal }));
  }

  /** The modules' snapshot now, then again on each change (server-sent), until `signal` aborts or the stream ends. */
  async moduleEvents(onSnapshot: (snapshot: Record<string, unknown>) => void, signal: AbortSignal): Promise<void> {
    return this.follow('/api/modules/events', "OAIY Desktop's modules", onSnapshot, signal);
  }

  /** Flows' tasks for the agent (`agent.task`: id, from, task), the waiting ones first, until `signal` aborts. */
  async agentTasks(onEvent: (event: Record<string, unknown>) => void, signal: AbortSignal): Promise<void> {
    return this.follow('/api/agent/events', "OAIY Desktop's tasks for the agent", onEvent, signal);
  }

  /** The agent's answer to a flow's task (or why it could not). */
  async answerTask(id: string, answer: { reply: string } | { error: string }, signal?: AbortSignal): Promise<void> {
    await reply(await fetch(`${this.origin}/api/agent/tasks/${encodeURIComponent(id)}/reply`, { method: 'POST', headers: this.headers(), body: JSON.stringify(answer), signal }));
  }

  /** A server-sent event stream of the desktop's, event by event. */
  private async follow(path: string, what: string, onEvent: (event: Record<string, unknown>) => void, signal: AbortSignal): Promise<void> {
    const resp = await fetch(`${this.origin}${path}`, { headers: this.headers(), signal });
    if (!resp.ok || !resp.body) throw new DesktopError(`${what}: HTTP ${resp.status}`, resp.status);
    const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer = (buffer + value).replace(/\r\n/g, '\n');
      let end: number;
      while ((end = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const data = block.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).replace(/^ /, '')).join('\n');
        if (!data) continue;
        try {
          const event = JSON.parse(data) as unknown;
          if (isRecord(event)) onEvent(event);
        } catch {
          /* not JSON: a comment or a keep-alive */
        }
      }
    }
  }

  private async voice(callId: string, action: string, body: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const reply_ = await reply(await fetch(`${this.origin}/api/voice/calls/${encodeURIComponent(callId)}/${action}`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(body),
      signal,
    }));
    return isRecord(reply_) && isRecord(reply_.result) ? reply_.result : {};
  }

  /**
   * Speak `text` on a live call (after what is queued). A `hold` word ("Okay —")
   * is said only while the caller is quiet: the desktop skips it over them.
   */
  async say(callId: string, text: string, hold = false, signal?: AbortSignal): Promise<void> {
    await this.voice(callId, 'say', hold ? { text, hold } : { text }, signal);
  }

  /** One of the call's tools (`request_appointment`, `lookup_business_data`, `transfer_to_owner`): what the phone answered. */
  async callTool(callId: string, name: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<{ ok: boolean; output: unknown }> {
    const result = await this.voice(callId, 'tool', { name, arguments: args }, signal);
    return { ok: result.ok === true, output: result.output };
  }

  /**
   * A message for the owner, taken on this call (the receptionist's `take_message`): kept by the desktop with the number the
   * call came from (never one the model gives), and the owner told when it can. Refused (a DesktopError with the desktop's
   * words) when message taking is off, the call is not one the desktop knows, or a limit is reached.
   */
  async takeMessage(
    callId: string,
    message: { message: string; callerName?: string; callbackNumber?: string; urgency?: 'normal' | 'urgent'; wantsCallback?: boolean },
    signal?: AbortSignal,
  ): Promise<{ recorded: boolean; id: string; notified: boolean }> {
    const result = await this.voice(callId, 'message', message, signal);
    return { recorded: result.recorded === true, id: typeof result.id === 'string' ? result.id : '', notified: result.notified === true };
  }

  /**
   * The model `call.started` offered (`converse`), which hears and speaks itself, is to hold the call as this has it. Resolves once
   * it does; refused (a DesktopError) when it is not ready in time, and the call is then answered as any other.
   */
  async converse(callId: string, brief: { instructions: string; tools: unknown[] }, signal?: AbortSignal): Promise<void> {
    await this.voice(callId, 'converse', brief, signal);
  }

  /** The model chosen to hold calls itself, where it is there for the next one (loaded, or being loaded): '' where the agent answers them. */
  async callModel(signal?: AbortSignal): Promise<string> {
    const body = await reply(await fetch(`${this.origin}/api/voice/speaker`, { headers: this.headers(), signal }));
    if (!isRecord(body) || typeof body.chosen !== 'string' || !body.chosen) return '';
    const { chosen, models, loading } = body;
    const loaded = Array.isArray(models) && models.some((m) => isRecord(m) && m.name === chosen && m.loaded === true);
    return loaded || (isRecord(loading) && loading.model === chosen && !loading.failed) ? chosen : '';
  }

  /** For the model that holds the call: what the tools it called gave (`call.tool`), and what it is to know. */
  async told(callId: string, results: Array<{ id: string; content: string }>, notes: string[], signal?: AbortSignal): Promise<void> {
    await this.voice(callId, 'told', { results, notes }, signal);
  }

  /** Say goodbye, then hang up. */
  async finishCall(callId: string, goodbye: string, signal?: AbortSignal): Promise<{ ok: boolean; output: unknown }> {
    const result = await this.voice(callId, 'finish', { goodbye }, signal);
    return { ok: result.ok === true, output: result.output };
  }

  /**
   * The name a caller goes by, so the phone's greeting can use it (an empty
   * name forgets it): the receptionist's, never over a name the person gave
   * them in Contacts. Answers with the name kept ('' when the desktop did not say).
   */
  async rememberCaller(number: string, name: string): Promise<string> {
    const body = await reply(await fetch(`${this.origin}/api/voice/callers`, { method: 'PUT', headers: this.headers(), body: JSON.stringify({ number, name }) }));
    return isRecord(body) && typeof body.name === 'string' ? body.name : '';
  }

  /**
   * The contact for a number written any way, as OAIY Desktop's Contacts keep
   * it: null when they have none (`no_contact`). Any other failure (the
   * desktop out of reach, or one from before it kept contacts) throws.
   */
  async contact(number: string, signal?: AbortSignal): Promise<Contact | null> {
    try {
      return readContact(await reply(await fetch(`${this.origin}/api/contacts/${encodeURIComponent(number)}`, { headers: this.headers(), signal })));
    } catch (error) {
      if (error instanceof DesktopError && error.code === 'no_contact') return null;
      throw error;
    }
  }

  /** Every contact (by name), or those `q` finds in names, numbers, notes and facts. */
  async contacts(q = '', signal?: AbortSignal): Promise<Contact[]> {
    const body = await reply(await fetch(`${this.origin}/api/contacts${q ? `?q=${encodeURIComponent(q)}` : ''}`, { headers: this.headers(), signal }));
    const list = isRecord(body) && Array.isArray(body.contacts) ? body.contacts : [];
    return list.map(readContact).filter((c): c is Contact => !!c);
  }

  /**
   * Something the receptionist remembered about a person (made a contact if
   * they are not one): kept once (the same words again are not added), the
   * oldest of the receptionist's let go when the list is full.
   */
  async addContactFact(number: string, text: string, by: ContactBy = 'agent', signal?: AbortSignal): Promise<{ contact: Contact | null; added: boolean }> {
    const body = await reply(await fetch(`${this.origin}/api/contacts/${encodeURIComponent(number)}/facts`, { method: 'POST', headers: this.headers(), body: JSON.stringify({ text, by }), signal }));
    return { contact: isRecord(body) ? readContact(body.contact) : null, added: isRecord(body) && body.added === true };
  }

  /** Forget one of a contact's facts, by its place (from 0), only while it still says `text`. */
  async forgetContactFact(number: string, index: number, text: string, signal?: AbortSignal): Promise<Contact | null> {
    const body = await reply(await fetch(`${this.origin}/api/contacts/${encodeURIComponent(number)}/facts/${index}?text=${encodeURIComponent(text)}`, { method: 'DELETE', headers: this.headers(), signal }));
    return isRecord(body) ? readContact(body.contact) : null;
  }

  /** Stop speaking on a call. */
  async hush(callId: string): Promise<void> {
    await this.voice(callId, 'hush', {}).catch(() => {});
  }

  /** Store a flow on the desktop (the flow editor's store): made or replaced. */
  async putFlow(id: string, doc: Record<string, unknown>, signal?: AbortSignal): Promise<void> {
    await reply(await fetch(`${this.origin}/api/bridge/flows/${encodeURIComponent(id)}`, { method: 'PUT', headers: this.headers(), body: JSON.stringify(doc), signal }));
  }

  /**
   * Where OAIY's engines serve their gateway, as they say (`GET /api/engines`): the port they have, which is not their
   * configuration's where another program held that one. Null when they are not running or do not say.
   */
  async gatewayUrl(signal?: AbortSignal): Promise<string | null> {
    return (await this.engines(signal)).gatewayUrl;
  }

  /**
   * Where OAIY's engines serve their gateway (`gatewayUrl`, as above), and the key their gateway asks of this page when
   * the engines are the desktop's own (`gatewayKey`: a page at one of this computer's own names, as the Agent's window
   * and the OAIY Agent app are on Windows, is answered there only with it; see `enginesKey.ts`). Each null when the
   * desktop does not say.
   */
  async engines(signal?: AbortSignal): Promise<{ gatewayUrl: string | null; gatewayKey: string | null }> {
    const body = await reply(await fetch(`${this.origin}/api/engines`, { headers: this.headers(), signal }));
    const text = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
    return isRecord(body) ? { gatewayUrl: text(body.gatewayUrl), gatewayKey: text(body.gatewayKey) } : { gatewayUrl: null, gatewayKey: null };
  }

  /** Choose the language model OAIY's engines run, as their Engines page does (it loads when it is first asked). */
  async chooseEngineModel(model: string, signal?: AbortSignal): Promise<void> {
    await reply(await fetch(`${this.origin}/api/engines/defaults`, { method: 'PUT', headers: this.headers(), body: JSON.stringify({ group: 'llm', model }), signal }));
  }

  /**
   * The language models of the computers this desktop uses over OAIY Network, as its engine catalogue lists them
   * (`engine:llm:node.<nodeId>/<model>`, each with its computer's name, whether it answers now, and its window where the
   * desktop says). Choosing one with `chooseEngineModel` makes it the engine's: the Agent, the phone's agents and flows
   * run there.
   */
  async networkModels(signal?: AbortSignal): Promise<NetworkModel[]> {
    const body = await reply(await fetch(`${this.origin}/api/ai/engine/services`, { headers: this.headers(), signal }));
    const list = isRecord(body) && Array.isArray(body.services) ? body.services : [];
    return list
      .filter(isRecord)
      .filter((s) => s.kind === 'llm' && typeof s.nodeId === 'string' && typeof s.id === 'string' && typeof s.model === 'string')
      .map((s) => ({
        id: String(s.id),
        model: String(s.model),
        node: String(s.nodeId),
        nodeName: typeof s.nodeName === 'string' && s.nodeName ? s.nodeName : 'another computer',
        ready: s.ready !== false,
        ...(typeof s.nodeOnline === 'boolean' ? { nodeOnline: s.nodeOnline } : {}),
        ...(typeof s.contextTokens === 'number' && Number.isFinite(s.contextTokens) && s.contextTokens >= 1024 ? { contextTokens: Math.floor(s.contextTokens) } : {}),
        chosen: s.default === true,
      }));
  }

  /** The flows stored on the desktop; `macro`: one the editor keeps as a macro (a step other flows use), as the desktop says. */
  async flows(signal?: AbortSignal): Promise<Array<{ id: string; name: string; macro: boolean }>> {
    const body = await reply(await fetch(`${this.origin}/api/bridge/flows`, { headers: this.headers(), signal }));
    const list = isRecord(body) && Array.isArray(body.flows) ? body.flows : [];
    return list
      .filter(isRecord)
      .map((f) => ({ id: String(f.flowId ?? ''), name: String(f.name ?? f.flowId ?? ''), macro: f.macro === true }))
      .filter((f) => f.id);
  }

  /** A stored flow, as it was stored. */
  async flow(id: string, signal?: AbortSignal): Promise<unknown> {
    return reply(await fetch(`${this.origin}/api/bridge/flows/${encodeURIComponent(id)}`, { headers: this.headers(), signal }));
  }

  /** Run a stored flow with `input` (by its input nodes' labels) and wait for its result. */
  /**
   * A file OAIY's engine made (a flow's picture), by the desktop URL the flow
   * gave for it; null when the URL is not one of the engine's files here (the
   * token goes to nothing else).
   */
  async engineFile(url: string, signal?: AbortSignal): Promise<Uint8Array | null> {
    let at: URL;
    try {
      at = new URL(url);
    } catch {
      return null;
    }
    if (at.origin !== new URL(this.origin).origin || !at.pathname.startsWith('/api/ai/engine/gateway/files/')) return null;
    const resp = await fetch(at.href, { headers: { authorization: `Bearer ${this.token}` }, signal });
    if (!resp.ok) await reply(resp);
    return new Uint8Array(await resp.arrayBuffer());
  }

  /**
   * Run a stored flow and wait for it, up to `timeoutMs`: started, then followed every `pollMs` (a flow that loads
   * models runs for minutes, longer than a page or Node keeps one request waiting for its answer). What the run is
   * when it ends, or as it stands when the time is up: `running`, which is left to finish, or `queued`, which is taken
   * back (`takenBack`), so it does not run later with nobody waiting for it. (One that began at that very moment is not:
   * it is `running`, and was asked to stop, `cancelRequested`.) Stopped (`signal`), the run is cancelled on the desktop
   * too, and the models it was using let go.
   */
  async runFlow(flowId: string, input: Record<string, unknown>, timeoutMs: number, signal?: AbortSignal, pollMs = 1_000): Promise<Record<string, unknown>> {
    const key = `oaiy-app:${flowId}:${crypto.randomUUID()}`;
    const body = await reply(await fetch(`${this.origin}/api/bridge/runs`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ protocol: 'oaiy-bridge/1', caller: { product: 'oaiy-app', label: 'OAIY agent' }, flowId, input, mode: 'async', timeoutMs, correlationId: key, idempotencyKey: key }),
      signal,
    }));
    const started: Record<string, unknown> = isRecord(body) ? body : {};
    const id = typeof started.runId === 'string' ? started.runId : '';
    if (!id) return started;
    let run: Record<string, unknown>;
    try {
      run = await this.followRun(id, timeoutMs + 5_000, signal, pollMs, started);
    } catch (error) {
      if (signal?.aborted) void this.cancelRun(id);
      throw error;
    }
    if (run.status !== 'queued') return run;
    const now = await this.askToCancel(id);
    if (now?.status === 'cancelled') return { ...run, takenBack: true };
    // Not taken back: it began in the meantime (asked to stop, some of it may be done), or it ended (what it is now), or
    // the desktop could not be asked (still queued).
    const stands = await this.flowRun(id, signal).catch(() => run);
    return stands.status === 'queued' || stands.status === 'running' ? { ...stands, ...now } : stands;
  }

  /** The run `id` followed until it ends, or `waitMs` is up: as it is then. `run`: as it is known to stand now. */
  async followRun(id: string, waitMs: number, signal?: AbortSignal, pollMs = 1_000, run?: Record<string, unknown>): Promise<Record<string, unknown>> {
    const deadline = Date.now() + waitMs;
    let now = run ?? (await this.flowRun(id, signal));
    while (!RUN_ENDED.has(String(now.status ?? '')) && Date.now() < deadline) {
      await new Promise<void>((resolve, reject) => {
        if (signal?.aborted) {
          reject(signal.reason ?? new DOMException('Aborted', 'AbortError'));
          return;
        }
        const onAbort = () => {
          clearTimeout(timer);
          reject(signal?.reason ?? new DOMException('Aborted', 'AbortError'));
        };
        const timer = setTimeout(() => {
          signal?.removeEventListener('abort', onAbort);
          resolve();
        }, pollMs);
        signal?.addEventListener('abort', onAbort, { once: true });
      });
      now = await this.flowRun(id, signal);
    }
    return now;
  }

  /** A run of a flow, as the desktop keeps it (its `status`, `flowId`, and once it ended its `output` or `error`). */
  async flowRun(id: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const body = await reply(await fetch(`${this.origin}/api/bridge/runs/${encodeURIComponent(id)}`, { headers: this.headers(), signal }));
    return isRecord(body) ? body : {};
  }

  /** The flow runs the desktop keeps, the newest first: one flow's (`flowId`), those in the states named, `limit` at most; and whether there are older ones. */
  async flowRuns(which: { flowId?: string; states?: string[]; limit: number }, signal?: AbortSignal): Promise<{ runs: Array<Record<string, unknown>>; more: boolean }> {
    const query = new URLSearchParams({ status: which.states?.join(',') || 'all', limit: String(which.limit) });
    if (which.flowId) query.set('flowId', which.flowId);
    const body = await reply(await fetch(`${this.origin}/api/bridge/runs?${query}`, { headers: this.headers(), signal }));
    return { runs: isRecord(body) && Array.isArray(body.runs) ? body.runs.filter(isRecord) : [], more: isRecord(body) && !!body.more };
  }

  /** Stop a run of a flow: one that waits never starts, one that is going is asked to stop. False when it could not be (it had ended, or the desktop did not answer). */
  async cancelRun(runId: string): Promise<boolean> {
    return (await this.askToCancel(runId)) !== null;
  }

  /** How a run stands once it was asked to stop: `cancelled` (it had not begun), or `running` with `cancelRequested`. Null when it could not be asked. */
  private async askToCancel(runId: string): Promise<Record<string, unknown> | null> {
    try {
      const resp = await fetch(`${this.origin}/api/bridge/runs/${encodeURIComponent(runId)}/cancel`, { method: 'POST', headers: this.headers(), body: '{}' });
      if (!resp.ok) return null;
      const body: unknown = await resp.json().catch(() => null);
      return isRecord(body) ? body : {};
    } catch {
      return null;
    }
  }

  /**
   * Whether the person lets the Agent change OAIY (their switch in Settings, Agent). A desktop from before the switch
   * has none to say no with.
   */
  async agentMayChange(signal?: AbortSignal): Promise<boolean> {
    const resp = await fetch(`${this.origin}/api/control/settings`, { headers: this.headers(), signal });
    if (resp.status === 404) return true;
    const body = await reply(resp);
    return isRecord(body) && body.agentMayChange === true;
  }

  /** The plugins, and whether each runs. */
  async plugins(signal?: AbortSignal): Promise<Array<{ id: string; state: string }>> {
    const body = await reply(await fetch(`${this.origin}/api/plugins`, { headers: this.headers(), signal }));
    const list = Array.isArray(body) ? body : isRecord(body) && Array.isArray(body.plugins) ? body.plugins : [];
    return list.filter(isRecord).map((p) => ({ id: String(p.id ?? ''), state: String(p.state ?? p.status ?? '') }));
  }

  /**
   * The desktop's calendar: its settings (with `business`, the business's
   * name), the appointments from `from` (YYYY-MM-DD) to before `to`, and the
   * receptionist's name (`receptionistName`, filled in: "Aokie" unless the
   * person set one; none from a desktop before it kept one).
   */
  async calendar(from?: string, to?: string, signal?: AbortSignal): Promise<{ available?: boolean; settings: Record<string, unknown>; appointments: Array<Record<string, unknown>>; now: string; receptionistName?: string }> {
    const q = new URLSearchParams({ ...(from ? { from } : {}), ...(to ? { to } : {}) }).toString();
    const body = await reply(await fetch(`${this.origin}/api/calendar${q ? `?${q}` : ''}`, { headers: this.headers(), signal }));
    return isRecord(body) ? (body as { settings: Record<string, unknown>; appointments: Array<Record<string, unknown>>; now: string; receptionistName?: string }) : { settings: {}, appointments: [], now: '' };
  }

  /** Free times from `from` for `days` days, for `service` (a name) or its own length. */
  async calendarFree(from: string, days: number, service?: string, signal?: AbortSignal): Promise<{ minutes: number; service: string | null; days: Array<{ date: string; times: string[] }> }> {
    const q = new URLSearchParams({ ...(from ? { from } : {}), days: String(days), ...(service ? { service } : {}) }).toString();
    return (await reply(await fetch(`${this.origin}/api/calendar/free?${q}`, { headers: this.headers(), signal }))) as { minutes: number; service: string | null; days: Array<{ date: string; times: string[] }> };
  }

  /** A new appointment (`date` YYYY-MM-DD and `time` HH:MM, or `start`). */
  async calendarCreate(appointment: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const body = await reply(await fetch(`${this.origin}/api/calendar/appointments`, { method: 'POST', headers: this.headers(), body: JSON.stringify(appointment), signal }));
    return isRecord(body) ? body : {};
  }

  /** Change an appointment (status, start, service, name, phone, notes). */
  async calendarUpdate(id: string, change: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const body = await reply(await fetch(`${this.origin}/api/calendar/appointments/${encodeURIComponent(id)}`, { method: 'PATCH', headers: this.headers(), body: JSON.stringify(change), signal }));
    return isRecord(body) ? body : {};
  }

  /** What of the web this desktop opens for the Agent: null from one that opens none (from before it did, or access to it refused). */
  async web(signal?: AbortSignal): Promise<{ browser: string | null } | null> {
    const resp = await fetch(`${this.origin}/api/web`, { headers: this.headers(), signal });
    if (!resp.ok) return null;
    const body: unknown = await resp.json().catch(() => null);
    return isRecord(body) ? { browser: isRecord(body.browser) ? String(body.browser.name ?? '') : null } : null;
  }

  /** One of the web's requests (`fetch`, `search`, `browser`), made by the desktop (web/routes.rs). */
  async webAsk(what: 'fetch' | 'search' | 'browser', ask: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const body = await reply(await fetch(`${this.origin}/api/web/${what}`, { method: 'POST', headers: this.headers(), body: JSON.stringify(ask), signal }));
    return isRecord(body) ? body : {};
  }

  /** The words spoken in `wav` (16 kHz mono, 16-bit), by the desktop's speech-to-text. */
  async transcribe(wav: Uint8Array<ArrayBuffer>, signal?: AbortSignal): Promise<string> {
    const body = await reply(await fetch(`${this.origin}/api/voice/transcribe`, {
      method: 'POST',
      headers: { ...this.headers(), 'content-type': 'audio/wav' },
      body: wav,
      signal,
    }));
    return isRecord(body) ? String(body.text ?? '') : '';
  }
}
