// A call that a model which hears and speaks itself holds in the agent's place: what it is told as it takes the call, what is
// kept of what was said, whose tools it has, and what happens when it does not take the call or leaves it. The desktop and the
// model are stood in for: no call is ever placed.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, type ToolHook } from '../../src/agent/agent';
import type { Turn } from '../../src/agent/protocol';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';
import type { CallerNote, SessionInfo } from '../../src/vfs/projects';
import { BOOKING_NUDGE, Sessions, TRANSFER_NOTES, checkNudge, daysAhead, promisesCheck, speakerInstructions, speakerMissedNote, today, type Session } from '../../src/sessions';
import type { Desktop } from '../../src/desktop/bridge';
import { DEFAULT_MESSAGE_SETTINGS, type MessageSettings } from '../../src/settings';
import { OPENAI, fakeProvider } from './fakeProvider';

afterEach(() => vi.unstubAllGlobals());

const JANE = '+61491570006';
const GREETING = 'Hi, you have reached Green Lawns.';
type Brief = { instructions: string; tools: Array<{ type: string; function: { name: string } }> };
type Told = { results: Array<{ id: string; content: string }>; notes: string[] };

function setup(opts: { refuses?: string; hooks?: ToolHook[]; refusesBookings?: string } = {}) {
  const callers: CallerNote[] = [{ number: JANE, name: 'Jane Smith', nameBy: 'owner', facts: ['Prefers mornings'], updatedAt: 0 }];
  const project = {
    loadSessions: async () => [] as SessionInfo[],
    saveSessions: async () => {},
    loadSessionChat: async () => [] as Turn[],
    saveSessionChat: async () => {},
    loadCallers: async () => callers,
    saveCallers: async () => {},
  };
  const briefs: Brief[] = [];
  const told: Told[] = [];
  const said: string[] = [];
  const phone: Array<[string, unknown]> = [];
  const noted: Turn[] = [];
  const statuses: string[] = [];
  const desktop = {
    say: async (_id: string, text: string) => void said.push(text),
    converse: async (_id: string, brief: Brief) => {
      briefs.push(brief);
      if (opts.refuses) throw new Error(opts.refuses);
    },
    told: async (_id: string, results: Told['results'], notes: string[]) => void told.push({ results, notes }),
    finishCall: async (_id: string, goodbye: string) => {
      phone.push(['finish', goodbye]);
      return { ok: true, output: { accepted: true } };
    },
    callTool: async (_id: string, name: string, args: unknown) => {
      phone.push([name, args]);
      if (name === 'transfer_to_owner') return { ok: true, output: { status: 'ringing', requestId: 'assist_1', ringSeconds: 30 } };
      if (name === 'lookup_business_data') return { ok: true, output: { answer: 'Tuesday 9 to 12 is free.' } };
      if (name === 'request_appointment' && opts.refusesBookings) return { ok: false, output: { error: opts.refusesBookings } };
      return { ok: true, output: { recorded: true } };
    },
  };
  const messages: MessageSettings = { ...DEFAULT_MESSAGE_SETTINGS, answer: false, instructions: '', calls: true, callInstructions: 'Never quote a price for hedges.' };
  const sessions = new Sessions(
    project as never,
    (extra) => new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => OPENAI, projectSummary: () => '', toolHooks: opts.hooks, ...extra }),
    () => messages,
    () => desktop as unknown as Desktop,
    { changed: () => {}, event: (_s, e) => void ((e.type === 'status' || e.type === 'error') && statuses.push(e.message)), noted: (_s, turn) => void noted.push(turn) },
    () => 'We mow lawns.',
  );
  const event = (type: string, fields: Record<string, unknown> = {}) => sessions.callEvent({ type, callId: 'c1', ...fields });
  const begin = (fields: Record<string, unknown> = {}) => event('call.started', { from: JANE, greeting: GREETING, instructions: 'Be brief.', converse: { model: 'minicpm-o-5.5' }, ...fields }) as Promise<Session>;
  return { sessions, briefs, told, said, phone, noted, statuses, event, begin };
}

const until = async (ok: () => boolean) => {
  for (let i = 0; i < 300 && !ok(); i++) await new Promise((r) => setTimeout(r, 5));
  expect(ok()).toBe(true);
};
const texts = (s: Session) => s.agent.turns.slice(1).map((t) => (t.role === 'tool' ? `= ${t.results[0].content}` : t.role === 'assistant' && t.calls.length ? `> ${t.calls[0].name}` : `${t.role === 'user' ? '' : 'Us: '}${t.text}`));

describe('a call held by a model that hears and speaks itself', () => {
  it('is told the day after the last of a year or a month rightly', () => {
    expect(speakerInstructions('The call.', '', new Date(2026, 11, 31, 23, 59))).toMatch(/^Today is Thursday 31 December 2026, and tomorrow is Friday 1 January 2027\. /);
    expect(speakerInstructions('The call.', '', new Date(2027, 1, 28))).toContain('tomorrow is Monday 1 March 2027.');
    const days = daysAhead(new Date(2026, 11, 30, 23, 59)).split('\n');
    expect(days).toHaveLength(9);
    expect(days[1]).toBe('- today, Wednesday: the 30th of December (2026-12-30)');
    expect(days[2]).toBe('- tomorrow, Thursday: the 31st of December (2026-12-31); next Thursday, the 7th of January (2027-01-07)');
    expect(days[7]).toBe('- Tuesday or next Tuesday: the 5th of January (2027-01-05); the one after, the 12th of January (2027-01-12)');
    expect(daysAhead(new Date(2027, 2, 31)).match(/the \d+\w+ of \w+/g)!.slice(0, 4)).toEqual(['the 31st of March', 'the 1st of April', 'the 8th of April', 'the 2nd of April']);
  });

  it('is told what the agent is told, for one that hears, and has its tools', async () => {
    const { bodies } = fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    expect(s.speaker?.model).toBe('minicpm-o-5.5');
    expect(w.briefs).toHaveLength(1);
    const { instructions, tools } = w.briefs[0];
    for (const part of ['You hear the caller and talk to them yourself', 'Never quote a price for hedges.', 'We mow lawns.', 'Jane Smith', 'Prefers mornings', 'Be brief.', GREETING]) expect(instructions).toContain(part);
    expect(instructions).not.toMatch(/transcribed from speech|Everything you write is spoken/);
    // The date comes first: further down, the model missed it.
    expect(instructions.startsWith(`Today is ${today()}, and tomorrow is `)).toBe(true);
    // The coming days are the last of the note, after what is saved about the caller.
    expect(instructions.indexOf(daysAhead())).toBeGreaterThan(instructions.indexOf('Prefers mornings'));
    // What the owner says comes last, after the prices and times of the note, and once.
    expect(instructions).toMatch(/They come before everything above, the services and prices too:\nNever quote a price for hedges\.$/);
    expect(instructions.match(/The instructions of the person you work for/g)).toHaveLength(1);
    const names = tools.map((t) => t.function.name);
    expect(names).toEqual(expect.arrayContaining(['end_call', 'request_appointment', 'lookup_business_data', 'read_file']));
    expect(tools.every((t) => t.type === 'function')).toBe(true);
    // The agent's own model is asked for nothing: not to read ahead, nor to answer.
    await w.event('call.speech_started');
    await w.event('call.caller', { text: 'Do you do hedges?', startMs: 4000, endMs: 5200 });
    expect(bodies).toHaveLength(0);
    expect(w.said).toEqual([]);
  });

  it('is kept as any call is: what was said, once each, and the greeting only in its note', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.said', { text: GREETING, startMs: 900, endMs: 3000 });
    await w.event('call.caller', { text: 'Do you do hedges?', startMs: 4000, endMs: 5200 });
    await w.event('call.said', { text: 'We do, yes.', startMs: 5800, endMs: 6900 });
    await w.event('call.caller', { text: 'mm-hmm', startMs: 6000, endMs: 6300, over: true, backchannel: true });
    expect(texts(s)).toEqual(['Caller [0:04]: Do you do hedges?', 'Us: We do, yes.', 'Caller [0:06, over you as you said "We do, yes."]: mm-hmm']);
    expect(w.noted.map((t) => t.role)).toEqual(['user', 'assistant', 'user']);
    expect(s.callerUtterances).toEqual(['Do you do hedges?']);
    await w.event('call.ended');
    expect([s.speaker, s.callId]).toEqual([undefined, undefined]);
    expect(texts(s).at(-1)).toBe('[OAIY] 📞 The call ended.');
  });

  it('runs the tools it asks for, tells it what they gave, and what comes later', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'Is Tuesday free?', startMs: 4000, endMs: 5200 });
    await w.event('call.tool', { id: 'call_1', name: 'lookup_business_data', arguments: { question: 'Is Tuesday free?' } });
    await until(() => w.told.length === 2);
    expect(w.told[0].results).toEqual([{ id: 'call_1', content: expect.stringContaining('Asked.') }]);
    expect(w.told[1].notes[0]).toContain('Tuesday 9 to 12 is free.');
    expect(texts(s).slice(1, 3)).toEqual(['> lookup_business_data', expect.stringContaining('= Asked.')]);
    // One there is not, and one refused by what the caller said: it is told, and nothing is done.
    await w.event('call.tool', { id: 'call_2', name: 'delete_everything', arguments: {} });
    await until(() => w.told.length === 3);
    expect(w.told[2].results[0].content).toContain('not one of your tools');
    await w.event('call.caller', { text: 'Hang on, hold on a second.', startMs: 9000, endMs: 9900 });
    await w.event('call.tool', { id: 'call_3', name: 'end_call', arguments: { goodbye: 'Bye!' } });
    await until(() => w.told.length === 4);
    expect(w.told[3].results[0].content).toContain('end_call did not run');
    expect(w.phone.map(([name]) => name)).toEqual(['lookup_business_data']);
  });

  it("goes by the person's flows for its tools", async () => {
    fakeProvider('openai', []);
    const w = setup({
      hooks: [
        { tool: 'request_appointment', mode: 'before', flowName: 'Holidays', run: async () => '{"stop": "closed that day"}' },
        { tool: 'lookup_business_data', mode: 'instead', flowName: 'My records', run: async () => 'Nothing on Tuesday.' },
      ],
    });
    await w.sessions.load();
    await w.begin();
    await w.event('call.tool', { id: 'a', name: 'request_appointment', arguments: { callerName: 'Jane', service: 'mow', date: '2031-01-07', time: '09:00', agreementPhrase: 'yes' } });
    await w.event('call.tool', { id: 'b', name: 'lookup_business_data', arguments: { question: 'Tuesday?' } });
    await until(() => w.told.length === 2);
    expect(w.told[0].results[0].content).toMatch(/Holidays.*stopped this call: closed that day/);
    expect(w.told[1].results[0].content).toContain('Nothing on Tuesday.');
    expect(w.phone).toEqual([]);
  });

  it('ends the call with its goodbye, and is told nothing after it', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    await w.begin();
    await w.event('call.caller', { text: 'Thanks, bye!', startMs: 9000, endMs: 9900 });
    await w.event('call.tool', { id: 'call_1', name: 'end_call', arguments: { goodbye: 'Bye, Jane!' } });
    await until(() => w.phone.length === 1);
    await new Promise((r) => setTimeout(r, 30));
    expect(w.phone).toEqual([['finish', 'Bye, Jane!']]);
    expect(w.told).toEqual([]);
  });

  it('is told how a try to reach the owner came out, and what the person writes', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    await w.sessions.callEvent({ type: 'voice.features', transfer: true, messages: true });
    const s = await w.begin({ allowTransfer: true });
    expect(w.briefs[0].tools.map((t) => t.function.name)).toEqual(expect.arrayContaining(['transfer_to_owner', 'take_message']));
    await w.event('call.tool', { id: 't', name: 'transfer_to_owner', arguments: { reason: 'caller_asked' } });
    await until(() => w.told.length === 1);
    // (told at once, also while the caller speaks: it hears them itself)
    await w.event('call.speech_started');
    await w.event('call.transfer', { requestId: 'assist_1', outcome: 'expired' });
    await until(() => w.told.length === 2);
    expect(w.told[1].notes).toEqual([TRANSFER_NOTES.nobody]);
    await w.sessions.pass(s, 'Offer them ten per cent off.', true);
    await until(() => w.told.length === 3);
    expect(w.told[2].notes).toEqual([expect.stringContaining('Offer them ten per cent off.')]);
  });

  it('is told once of a booking it promised and did not ask for', async () => {
    fakeProvider('openai', []);
    const w = setup();
    w.sessions.promiseGraceMs = 20;
    await w.sessions.load();
    await w.begin();
    await w.event('call.caller', { text: 'Tuesday at nine please.', startMs: 4000, endMs: 5200 });
    await w.event('call.said', { text: "I'll request Tuesday at nine for you.", startMs: 5800, endMs: 6900 });
    await until(() => w.told.length === 1);
    expect(w.told[0].notes).toEqual([BOOKING_NUDGE]);
    await w.event('call.said', { text: "I'll request that now.", startMs: 7800, endMs: 8900 });
    await new Promise((r) => setTimeout(r, 60));
    expect(w.told).toHaveLength(1);
  });

  it('knows a line that leaves the caller waiting for a lookup', () => {
    for (const line of ['Let me check.', 'Let me check Wednesday morning.', "Sure, I'll check that for you.", "Let me just check next Friday at nine. One moment.", 'One moment, please.', 'Okay, just a moment.', "I'll have a quick look.", 'Let me see.', "Let me see what's free on Monday.", "I'm just checking that now.", 'One moment while I check.', 'Got it, thirty metres. Let me check Wednesday at seven for you.'])
      expect([line, promisesCheck(line)]).toEqual([line, true]);
    for (const line of ['', 'Let me check Wednesday. Is seven all right?', "Let me check I've got that right: twelve Harbour Road.", 'Let me check that I have your name right.', "I'll check with the owner and someone will ring you.", "I'll confirm with the team.", 'We look forward to it.', "We'll see you Wednesday.", "I'll see you then.", "I'll look after that.", 'Wednesday at seven is free.', 'Let me check. Wednesday at seven is free.', 'Someone will check the site first.', 'It takes a minute.'])
      expect([line, promisesCheck(line)]).toEqual([line, false]);
  });

  it('is told when it said "let me check" and looked nothing up, a few times at most', async () => {
    fakeProvider('openai', []);
    const w = setup();
    w.sessions.checkGraceMs = 20;
    await w.sessions.load();
    const s = await w.begin();
    const nudge = checkNudge(s.agent.toolSpecs.some((t) => t.name === 'calendar_free_times'));
    const ask = (text: string) => w.event('call.caller', { text, startMs: 4000, endMs: 5200 });
    const says = (text: string) => w.event('call.said', { text, startMs: 5800, endMs: 5810 });
    const rest = () => new Promise((r) => setTimeout(r, 70));
    await ask('Would Wednesday work?');
    await says('Let me check Wednesday for you.');
    // (the rest of what they asked: the wait begins again)
    await ask('About seven.');
    await until(() => w.told.length === 1);
    expect(w.told[0].notes).toEqual([nudge]);
    await rest();
    expect(w.told).toHaveLength(1);
    // It goes on by itself: nothing to say to it.
    await ask('What about Thursday?');
    await says('Let me check.');
    await says('Thursday is free from nine.');
    await rest();
    expect(w.told).toHaveLength(1);
    // While they speak it waits, and no longer.
    await says('One moment, please.');
    await w.event('call.speech_started');
    await rest();
    expect(w.told).toHaveLength(1);
    await ask('Thanks.');
    await until(() => w.told.length === 2);
    await says('Let me look.');
    await until(() => w.told.length === 3);
    await says('Let me look.');
    await rest();
    expect(w.told).toHaveLength(3);
  });

  it('is not told to look up what it has asked for, or what is on its way', async () => {
    fakeProvider('openai', []);
    const w = setup();
    w.sessions.checkGraceMs = 20;
    await w.sessions.load();
    const s = await w.begin();
    const rest = () => new Promise((r) => setTimeout(r, 70));
    const notes = () => w.told.flatMap((t) => t.notes).filter((n) => n.startsWith('[OAIY] You said you would check'));
    // The tool comes with the line, before it is heard or after.
    await w.event('call.caller', { text: 'What do you charge?', startMs: 4000, endMs: 5200 });
    await w.event('call.said', { text: 'Let me check.', startMs: 5800, endMs: 5810 });
    await w.event('call.tool', { id: 't1', name: 'lookup_business_data', arguments: { question: 'What does mowing cost?' } });
    await w.event('call.said', { text: "I'm checking that for you.", startMs: 6800, endMs: 6810 });
    await rest();
    expect(notes()).toEqual([]);
    // The records are still being asked, or the owner rung.
    for (const on of [{ lookingUp: 1 }, { lookingUp: 0, transferRequest: 'assist_1' }]) {
      Object.assign(s, on);
      s.speaker!.askedAt = 0;
      await w.event('call.said', { text: 'One moment, please.', startMs: 7800, endMs: 7810 });
      await rest();
      expect(notes()).toEqual([]);
    }
    // The call is over before the time is.
    s.transferRequest = undefined;
    await w.event('call.said', { text: 'Let me check.', startMs: 8800, endMs: 8810 });
    await w.event('call.ended');
    await rest();
    expect(notes()).toEqual([]);
  });

  it("is the agent's where the model does not take it", async () => {
    const { bodies } = fakeProvider('openai', [{ text: 'We do hedges.' }]);
    const w = setup({ refuses: 'busy with something else' });
    await w.sessions.load();
    const s = await w.begin();
    expect(s.speaker).toBeUndefined();
    expect(w.statuses).toEqual(['minicpm-o-5.5 did not take this call (busy with something else): OAIY Voice answers it']);
    const before = bodies.length;
    await w.event('call.caller', { text: 'Do you do hedges?', startMs: 4000, endMs: 5200 });
    await until(() => w.said.length === 1);
    expect(bodies.length).toBeGreaterThan(before);
    expect(w.said).toEqual(['We do hedges.']);
  });

  it('asks once about a booking the phone refuses, then leaves it to the owner', async () => {
    fakeProvider('openai', []);
    const w = setup({ refusesBookings: 'the caller said wednesday, which is Wednesday 30 December' });
    await w.sessions.load();
    await w.begin();
    const request = async (id: string, time: string) => {
      const before = w.told.length;
      await w.event('call.tool', { id, name: 'request_appointment', arguments: { callerName: 'Jane', service: 'Lawn mowing', date: '2027-01-06', time, agreementPhrase: 'yes' } });
      await until(() => w.told.length > before);
      return w.told.at(-1)!.results[0].content;
    };
    await w.event('call.caller', { text: 'Can I book lawn mowing for one PM on Wednesday the sixth of January?', startMs: 1000, endMs: 4000 });
    const first = await request('t1', '13:00');
    expect(first).toMatch(/which is Wednesday 30 December[\s\S]*ask that in one short question, once\.\n\(The phone refused it\.\)$/);
    // Asked again before the caller has said anything more, it is the same refusal.
    expect(await request('t2', '13:00')).toBe(first);
    expect(w.statuses.join()).not.toContain('not recorded');
    await w.event('call.caller', { text: 'Yes, one PM on Wednesday the sixth.', startMs: 9000, endMs: 11000 });
    const second = await request('t3', '13:00');
    expect(second).toMatch(/do not ask them again[\s\S]*Do not say it is booked or requested\.\n\(The phone refused it\.\)$/);
    expect(w.statuses.filter((s) => s.includes('A booking was not recorded: Jane, Lawn mowing, 2027-01-06 at 13:00'))).toHaveLength(1);
    // Another time is another request.
    await w.event('call.caller', { text: 'Or two PM on Wednesday the sixth?', startMs: 14000, endMs: 16000 });
    expect(await request('t4', '14:00')).toContain('ask that in one short question, once');
  });

  it('goes on with the agent where the model leaves it: what the caller said last is answered', async () => {
    fakeProvider('openai', [{ text: 'Sorry about that. We do hedges.' }]);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'Hello.', startMs: 3000, endMs: 3400 });
    await w.event('call.said', { text: 'Hi Jane!', startMs: 3800, endMs: 4400 });
    await w.event('call.caller', { text: 'Do you do hedges?', startMs: 5000, endMs: 6200 });
    await w.event('call.model_left', { message: 'the engine stopped' });
    await until(() => w.said.length > 0 && !s.running);
    expect(w.said.join(' ')).toBe('Sorry about that. We do hedges.');
    expect(texts(s).filter((t) => t.includes('Do you do hedges?'))).toHaveLength(1);
    expect(s.speaker).toBeUndefined();
  });

  it('goes on with the agent from what a tool gave the model, or a note it was told, just before it left', async () => {
    const { bodies } = fakeProvider('openai', [{ text: 'That is requested for Tuesday.' }, { text: 'Nobody can come to the phone.' }]);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'Yes, Tuesday at nine for a mow.', startMs: 5000, endMs: 6200 });
    await w.event('call.tool', { id: 't', name: 'remember', arguments: { facts: ['Has a dog'] } });
    await until(() => w.told.length === 1);
    await w.event('call.model_left', { message: 'the engine stopped' });
    await until(() => w.said.length === 1 && !s.running);
    expect(w.said).toEqual(['That is requested for Tuesday.']);
    expect(JSON.stringify(bodies.at(-1))).toContain('have not told the caller what came of it');

    const again = setup();
    await again.sessions.load();
    const t = await again.begin();
    await again.event('call.said', { text: 'Let me see if they are there.', startMs: 5000, endMs: 6200 });
    await again.sessions.pass(t, 'Nobody is in today.', true);
    await again.event('call.model_left', { message: 'the engine stopped' });
    await until(() => again.said.length === 1 && !t.running);
    expect(again.said).toEqual(['Nobody can come to the phone.']);
    expect(texts(t).filter((line) => line.includes('Nobody is in today.'))).toHaveLength(1);
  });

  it('goes on with the check the model promised as it left, and says nothing after a goodbye', async () => {
    const { bodies } = fakeProvider('openai', [{ text: 'Wednesday is free.' }, { text: 'Are you still there?' }]);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'Would Wednesday work?', startMs: 4000, endMs: 5200 });
    await w.event('call.said', { text: 'Let me check Wednesday for you.', startMs: 5800, endMs: 6900 });
    await w.event('call.model_left', { message: 'the engine stopped' });
    await until(() => w.said.length === 1 && !s.running);
    expect(w.said).toEqual(['Wednesday is free.']);
    expect(JSON.stringify(bodies.at(-1))).toContain('You said you would check');

    const over = setup();
    await over.sessions.load();
    const t = await over.begin();
    await over.event('call.caller', { text: 'Thanks, bye!', startMs: 9000, endMs: 9900 });
    await over.event('call.tool', { id: 'call_1', name: 'end_call', arguments: { goodbye: 'Bye, Jane!' } });
    await until(() => t.agent.turns.at(-1)?.role === 'tool');
    await over.event('call.model_left', { message: 'the engine stopped' });
    await new Promise((r) => setTimeout(r, 50));
    expect(over.said).toEqual([]);
  });

  it('is told what the caller said before it was on the line, once, and not a hello', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    const early = (text: string) => w.event('call.caller', { text, startMs: 900, endMs: 2400, backchannel: true, beforeGreeting: true, beforeModel: true });
    await early('Hello? Is anyone there?');
    await early('Hi, do you have time to mow on Tuesday?');
    await until(() => w.told.length > 0);
    await w.event('call.caller', { text: 'It is a big lawn.', startMs: 6000, endMs: 7200 });
    await new Promise((r) => setTimeout(r, 20));
    expect(w.told).toEqual([{ results: [], notes: [speakerMissedNote('Hi, do you have time to mow on Tuesday?')] }]);
    expect(s.callerUtterances).toEqual(['Hi, do you have time to mow on Tuesday?', 'It is a big lawn.']);
    expect(texts(s).filter((t) => t.includes('mow on Tuesday'))).toHaveLength(1);
  });

  it('leaves those words to the agent where it does not take the call: answered once', async () => {
    fakeProvider('openai', [{ text: 'Tuesday is fine.' }, { text: 'Anything else?' }]);
    const w = setup({ refuses: 'was not ready in time' });
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'Hi, do you have time to mow on Tuesday?', startMs: 10, endMs: 20, backchannel: true, beforeGreeting: true, beforeModel: true });
    await w.event('call.said', { text: GREETING, startMs: 30, endMs: 40 });
    await until(() => w.said.length === 1 && !s.running);
    await new Promise((r) => setTimeout(r, 100));
    expect(w.said).toEqual(['Tuesday is fine.']);
    expect(w.told).toEqual([]);
  });

  it('still holds the call for a page that is opened in the middle of it', async () => {
    const { bodies } = fakeProvider('openai', [{ text: 'I am answering too.' }]);
    const held = { model: 'minicpm-o-5.5' };
    const w = setup();
    await w.sessions.load();
    const s = (await w.event('call.caller', { text: 'Do you do hedges?', startMs: 64_000, endMs: 65_200, ...held })) as Session;
    expect(s.speaker?.model).toBe('minicpm-o-5.5');
    await w.event('call.said', { text: 'We do, yes.', startMs: 65_800, endMs: 66_900 });
    expect(texts(s)).toEqual(['Caller [1:04]: Do you do hedges?', 'Us: We do, yes.']);
    expect([bodies.length, w.said]).toEqual([0, []]);
    // The first it hears of the call is a tool: that is run, and answered.
    const other = setup();
    await other.sessions.load();
    await other.event('call.tool', { id: 't', name: 'lookup_business_data', arguments: { question: 'Hedges?' }, ...held });
    await until(() => other.told.length > 0);
    expect(other.told[0].results[0].id).toBe('t');
    // One that no model holds is the agent's.
    const own = setup();
    await own.sessions.load();
    await own.event('call.caller', { text: 'Do you do hedges?', startMs: 64_000, endMs: 65_200 });
    await until(() => own.said.length === 1);
  });

  it('is handed back by the owner to the model, with what was said', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin();
    await w.event('call.caller', { text: 'It is about the hedge.', startMs: 5000, endMs: 6200 });
    await w.event('call.handoff', { reason: 'the owner took it' });
    expect(s.speaker).toBeUndefined();
    await w.begin({ resume: { afterHandoff: true, handoffSeconds: 65 }, greeting: '' });
    expect(s.speaker?.model).toBe('minicpm-o-5.5');
    expect(w.briefs).toHaveLength(2);
    expect(w.briefs[1].instructions).toContain('It is about the hedge.');
    expect(w.briefs[1].instructions).toContain(TRANSFER_NOTES.back('1:05'));
    expect(w.briefs[1].instructions).toContain(daysAhead());
  });

  it('is not given to the model where bookings are made on the call: each line is checked there', async () => {
    fakeProvider('openai', []);
    const w = setup();
    await w.sessions.load();
    const s = await w.begin({ instructions: '[FormLogic Dog Walking v1: 11111111-2222-3333-4444-555555555555]\nWe walk dogs.' });
    expect(s.booking).toBeDefined();
    expect(s.speaker).toBeUndefined();
    expect(w.briefs).toEqual([{ instructions: '', tools: [] }]);
    expect(w.statuses).toEqual([]);
  });
});
