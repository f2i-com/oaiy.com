/**
 * The desktop's calendar as the agent's tools. A text thread's agent may see
 * what is free and ask for an appointment for the person texting (a request,
 * for staff to confirm, as a call's is); the main agent also lists, books and
 * changes appointments for the person it works for.
 */
import type { SessionTool } from '../agent/agent';
import { daySaid, daysSaid, hasPassed, localDate, namesTodaysWeekday, validDate } from '../call-slot-candidates';
import type { Desktop } from './bridge';
import { addDays, dayLabel, freeRule, parseClock, planDay, readRules, repeatNote, sayClock, sayDate, sayDay, sayDays, sayStarts, sayTime, stepOf, whyNot, type Audience } from './freeSummary';

export { sayTime } from './freeSummary';

const today = () => localDate(new Date());
/** A day the model gave. One that is not a real day is said to be wrong, never answered for another day (30 February is not 2 March). */
function calendarDate(value: unknown, field = 'date'): string {
  const date = typeof value === 'string' ? value.trim() : value;
  if (!validDate(date)) throw new Error(field + ' is YYYY-MM-DD and a real day');
  return date;
}
/** When an appointment is, its weekday with it, so a day that is not the one meant shows: "Wed 6 Jan (2027-01-06) at 9 am". */
function sayStart(start: unknown): string {
  const [date, time = ''] = String(start ?? '').split('T');
  return validDate(date) ? `${sayDate(date)} (${date})${time ? ` at ${sayTime(time.slice(0, 5))}` : ''}` : String(start ?? '');
}

const blank = (value: unknown) => value === undefined || value === null || (typeof value === 'string' && !value.trim());
/** The first day of a question: today when none is given. */
const fromDate = (value: unknown) => (blank(value) ? today() : calendarDate(value, 'from'));

/** What a tool says of its `day`: the words are passed on as they were said, and the date is worked out here. */
const dayWords = (who: string) => `The day in the ${who}'s own words: "Wednesday", "next Friday", "tomorrow", "the sixth", "Tuesday week". Its date is worked out for you`;
const WHOSE: Record<Audience, string> = { caller: 'caller', texter: 'person', owner: 'person' };

/**
 * The day a tool was asked about: the caller's own words for it (`day`) before any date the model worked out, which a small
 * model gets wrong by a day ("Wednesday" for the seventh, a Thursday). `date` is null where neither says one.
 */
function dayAsked(input: Record<string, unknown>, field: 'from' | 'date'): { date: string | null; said: string } {
  const said = typeof input.day === 'string' ? input.day.trim() : '';
  const named = said ? (validDate(said) ? said : daySaid(said, today())) : undefined;
  if (named) return { date: named, said: validDate(said) ? '' : said };
  return { date: blank(input[field]) ? null : calendarDate(input[field], field), said: '' };
}
/** This machine's time, `YYYY-MM-DDTHH:MM`, when the desktop does not say its own. */
const localNow = () => {
  const d = new Date();
  return `${localDate(d)}T${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
};

/** The time by the desktop's own clock, which it says beside its calendar. */
const deskNow = (said: string | undefined) => (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(said ?? '') ? said! : localNow());

function connected(desktop: () => Desktop | null): Desktop {
  const d = desktop();
  if (!d) throw new Error('OAIY Desktop is not connected, so the calendar cannot be reached');
  return d;
}

/** A free-times question, as asked: the first day, how many days, the service, and one start time to check; and what their words for the day were read as. */
function freeQuery(input: Record<string, unknown>): { from: string; days: number; service?: string; at: number | null; read: (today: string) => string } {
  const asked = dayAsked(input, 'from');
  const time = typeof input.time === 'string' ? input.time.trim() : '';
  const at = time ? parseClock(time) : null;
  if (time && at === null) throw new Error('time is HH:MM, 24-hour');
  // (a time is checked on one day: today would be the wrong one for words like "early next week")
  if (at !== null && !asked.date && !blank(input.day)) throw new Error(`"${String(input.day).trim()}" is no one day: ask which day they mean, or leave time out to see several`);
  // "Next week" and "in March" are several days, whatever date the model made of them.
  const words = typeof input.day === 'string' ? input.day.trim() : '';
  const several = at === null && !asked.said && words ? daysSaid(words, today()) : undefined;
  const from = several?.from ?? asked.date ?? fromDate(undefined);
  // A time is checked on that day, and a day they named is the one they asked about.
  const days = at !== null ? 1 : Math.min(31, Math.max(1, Number(input.days) || (asked.said ? 1 : (several?.days ?? 7))));
  const service = typeof input.service === 'string' && input.service.trim() ? input.service.trim() : undefined;
  const read = (onDesk: string): string => {
    if (asked.said) return `"${asked.said}" is ${dayLabel(from, onDesk)}.`;
    if (several) return `"${words}" begins on ${dayLabel(from, onDesk)}.`;
    return words && !asked.date ? `"${words}" is no one day: these are the days from today.` : '';
  };
  return { from, days, service, at, read };
}

/**
 * What is free, as the model reads it: a line per day, with the opening hours,
 * the booked times (times only), the free ranges and when the service can
 * start (see freeSummary), then how to use it, for `audience`.
 */
export async function freeTimes(d: Desktop, input: Record<string, unknown>, signal?: AbortSignal, audience: Audience = 'owner'): Promise<string> {
  const { from, days, service, at, read } = freeQuery(input);
  // The hours and bookings (from the day before, for one that runs past midnight), and the desktop's own free starts.
  const [cal, free] = await Promise.all([d.calendar(addDays(from, -1), addDays(from, days), signal), d.calendarFree(from, days, service, signal)]);
  const rules = readRules(cal.settings);
  const step = stepOf(rules, free.days);
  const now = deskNow(cal.now);
  const onDesk = now.slice(0, 10);
  // (nothing is free on days gone by, and "nothing fits" would send the caller to another day)
  if (addDays(from, days - 1) < onDesk) throw new Error(hasPassed(from, onDesk));
  const what = `a ${free.minutes}-min ${free.service ?? 'appointment'}`;
  const times = new Map(free.days.map((day) => [day.date, day.times]));
  const plans = Array.from({ length: days }, (_, i) => addDays(from, i)).map((date) => planDay(date, rules, cal.appointments ?? [], times.get(date), now, step));
  const roomy = plans.some((p) => p.starts.length);

  // The next day with room after a day: among the days asked about, else (looked up once) in the two weeks after them.
  let later: Array<{ date: string; times: string[] }> | null = null;
  const nextRoom = async (after: string): Promise<{ date: string; starts: number[] } | null> => {
    const near = plans.find((p) => p.date > after && p.starts.length);
    if (near) return { date: near.date, starts: near.starts };
    later ??= await d.calendarFree(addDays(from, days), 14, service, signal).then((f) => f.days, () => []);
    const found = later.find((day) => day.date > after && day.times.length);
    return found ? { date: found.date, starts: planDay(found.date, rules, [], found.times, now, step).starts } : null;
  };

  const lines: string[] = [];
  const meant = read(onDesk);
  if (meant) lines.push(meant);
  if (at !== null) {
    const p = plans[0];
    const asked = `${sayClock(at)} on ${dayLabel(p.date, onDesk)}`;
    if (p.starts.includes(at)) lines.push(`Yes: ${asked} is free for ${what}.`);
    else {
      const why = whyNot(p, at, free.minutes, step, audience);
      const before = [...p.starts].reverse().find((t) => t < at);
      const same = p.starts.find((t) => t > at);
      const next = same === undefined ? await nextRoom(p.date) : null;
      const after = same !== undefined ? sayClock(same) : next ? `${sayDate(next.date)} at ${sayClock(next.starts[0])}` : '';
      lines.push(
        `No: ${asked} isn't available for ${what}${why ? ` (${why})` : ''}. The nearest free starts: ${before !== undefined ? `${sayClock(before)} before it` : 'none earlier that day'}, and ${after ? `${after} after it` : 'none after it in the next two weeks'}.`,
      );
    }
  }
  if (service && !free.service) lines.push(`There is no service called "${service}", so these are for ${what}.`);
  lines.push(`What is free for ${what}:`);
  for (const p of plans) {
    if (p.ahead || p.closed) continue;
    // A day where nothing fits names the next day with room (all of them at the end, when none of the days asked has any).
    const next = !p.starts.length && roomy ? await nextRoom(p.date) : null;
    lines.push(sayDay(p, what, step, onDesk, next ? sayDate(next.date) : undefined));
  }
  const closed = plans.filter((p) => p.closed && !p.ahead).map((p) => p.date);
  const ahead = plans.filter((p) => p.ahead).map((p) => p.date);
  if (closed.length) lines.push(`Closed: ${sayDays(closed)}.`);
  if (ahead.length) lines.push(`Too far ahead to book yet: ${sayDays(ahead)}.`);
  if (!roomy) {
    const last = plans[plans.length - 1].date;
    const next = await nextRoom(last);
    if (next) lines.push(`Nothing fits ${what} on the ${days === 1 ? 'day' : 'days'} asked. The next day with room: ${dayLabel(next.date, onDesk)}, when ${what} can start ${sayStarts(next.starts, step)}.`);
    else if (!ahead.length) lines.push(`Nothing fits ${what} in the two weeks after ${sayDate(last)} either.`);
  }
  lines.push(freeRule(audience));
  return lines.join('\n');
}

/** How soon the same check again reads as a repeat. */
const REPEAT_MS = 2 * 60_000;

/** The free-times tool, for `audience`: a check that reads the same as one a moment ago says so. */
function freeTool(desktop: () => Desktop | null, audience: Audience): SessionTool {
  // This tool's own checks: one tool per conversation for a call or a text thread.
  const checks = new Map<string, { text: string; at: number }>();
  return {
    spec: {
      name: 'calendar_free_times',
      description: `What is free in the business calendar (on OAIY Desktop), a line per day: its opening hours, the times already booked (times only), the free ranges, and when the service can start. With time, whether that one start is free on that day, and if not, the nearest free starts. ${freeRule(audience)}`,
      parameters: {
        type: 'object',
        properties: {
          day: { type: 'string', description: dayWords(WHOSE[audience]) },
          from: { type: 'string', description: 'The first day, YYYY-MM-DD, only when they named no day (default today)' },
          days: { type: 'number', description: 'How many days to look at (default 7, or the one day they named; at most 31)' },
          service: { type: 'string', description: 'The service, by name (sets the length)' },
          time: { type: 'string', description: 'One start time to check on that day, HH:MM 24-hour' },
        },
      },
    },
    run: async (input, signal) => {
      const text = await freeTimes(connected(desktop), input, signal, audience);
      // Always read afresh (a booking may have changed it), and say so only when it reads the same.
      const q = freeQuery(input);
      const key = JSON.stringify([q.from, q.days, q.service?.toLowerCase() ?? '', q.at]);
      const now = Date.now();
      for (const [k, c] of checks) if (now - c.at > REPEAT_MS) checks.delete(k);
      const last = checks.get(key);
      checks.set(key, { text, at: now });
      return last && last.text === text ? `${repeatNote(audience)}\n${text}` : text;
    },
  };
}

/**
 * The last digits of a number, as the desktop's lookup finds a caller's own
 * appointments (`Calendar::lookup`): the last nine, and none for a number of
 * fewer than six digits (hidden, or not a number).
 */
function numberTail(phone: string): string {
  const digits = phone.replace(/\D/g, '');
  return digits.length >= 6 ? digits.slice(-9) : '';
}

/**
 * cancel_appointment, for the person on the line (`audience`) at `phone`: only
 * their own appointments are found (by their number, never one the model
 * names), and none of anyone else's is touched or told of. A request not yet
 * confirmed is cancelled at once; a confirmed booking is for staff to cancel,
 * so the cancellation is asked for in a note on it.
 */
function cancelTool(desktop: () => Desktop | null, phone: () => string, audience: 'caller' | 'texter'): SessionTool {
  const who = audience === 'caller' ? 'caller' : 'person texting';
  const via = audience === 'caller' ? 'on a call' : 'by text';
  return {
    spec: {
      name: 'cancel_appointment',
      description: `Cancel the ${who}'s own appointment on a day (found by their number; never anyone else's). A request not yet confirmed is cancelled at once; a confirmed booking is passed to staff, who confirm the cancellation. Give time only when they have more than one that day. Then tell them the result plainly, and don't check the calendar again.`,
      parameters: {
        type: 'object',
        properties: {
          day: { type: 'string', description: dayWords(audience === 'caller' ? 'caller' : 'person') },
          date: { type: 'string', description: 'YYYY-MM-DD, when they gave no words for the day' },
          time: { type: 'string', description: 'HH:MM, 24-hour: only to pick one of two that day' },
        },
      },
    },
    run: async (input, signal) => {
      const { date, said } = dayAsked(input, 'date');
      if (!date) throw new Error(blank(input.day) ? 'say which day it is on' : `"${String(input.day).trim()}" is no one day: ask which day they mean`);
      const time = typeof input.time === 'string' ? input.time.trim() : '';
      const at = time ? parseClock(time) : null;
      if (time && at === null) throw new Error('time is HH:MM, 24-hour');
      const tail = numberTail(phone());
      if (!tail) return `Their number is hidden, so their appointments can't be found: nothing was cancelled. Offer to take a message for staff.`;
      const d = connected(desktop);
      // "My Monday appointment", said on a Monday, is today's or next week's: whichever they have. (Their date picks one of two.)
      const both = namesTodaysWeekday(said, today()) ? [today(), date] : [date];
      const dates = both.length > 1 && both.includes(String(input.date)) ? [String(input.date)] : both;
      const onDates = dates.map(sayDate).join(' or ');
      const thatDay = dates.length > 1 ? '' : ' that day';
      const { appointments, now } = await d.calendar(dates[0], addDays(dates.at(-1)!, 1), signal);
      const onDesk = deskNow(now).slice(0, 10);
      if (date < onDesk) throw new Error(hasPassed(date, onDesk));
      const startOf = (a: Record<string, unknown>) => String(a.start ?? '');
      const theirs = appointments.filter(
        (a) => (a.status === 'requested' || a.status === 'confirmed') && dates.includes(startOf(a).slice(0, 10)) && (both.length === 1 || startOf(a).slice(0, 16) >= deskNow(now)) && String(a.phone ?? '').replace(/\D/g, '').endsWith(tail),
      );
      const picked = at === null ? theirs : theirs.filter((a) => parseClock(startOf(a).slice(11, 16)) === at);
      const named = (a: Record<string, unknown>) => `${String(a.service ?? '') || 'appointment'} on ${sayDate(startOf(a).slice(0, 10))} at ${sayTime(startOf(a).slice(11, 16))}`;
      if (!theirs.length) return `They have no appointment on ${onDates} (found by their number): nothing was cancelled. Tell them so, and ask which day they mean.`;
      if (!picked.length) return `They have none at ${sayClock(at!)} on ${onDates}: theirs${thatDay} ${theirs.length === 1 ? 'is' : 'are'} ${theirs.map(named).join(' and ')}. Nothing was cancelled: ask which they mean.`;
      if (picked.length > 1) return `They have ${picked.length}${thatDay}: ${picked.map(named).join(' and ')}. Nothing was cancelled yet: ask which, then cancel_appointment with its ${thatDay ? 'time' : `date (${dates.join(' or ')}) and time, and no day`}.`;
      const a = picked[0];
      const notes = String(a.notes ?? '').trim();
      const noted = (line: string) => [notes, line].filter(Boolean).join('\n');
      const on = sayDate(today());
      if (a.status === 'requested') {
        await d.calendarUpdate(String(a.id), { status: 'cancelled', notes: noted(`Cancelled by the ${who} ${via} (${on}).`) }, signal);
        return `Cancelled: their ${named(a)} (a request, not yet confirmed). Tell them it is cancelled.${RESCHEDULE} Don't check the calendar again.`;
      }
      // Confirmed: staff cancel it (the calendar keeps it until they do), asked for once.
      if (!/Cancellation asked for/.test(notes)) await d.calendarUpdate(String(a.id), { notes: noted(`Cancellation asked for by the ${who} ${via} (${on}): staff to cancel it and let them know.`) }, signal);
      return `Their ${named(a)} is confirmed, so staff cancel it: the cancellation is asked for (noted on it for the team). Tell them the team will confirm the cancellation.${RESCHEDULE} Don't check the calendar again.`;
    },
  };
}

/**
 * What a cancellation's answer adds for a change of appointment ("cancel that one and book me in on another day
 * instead"): the new time was asked for too, and asking for it is the agreement to it. Told only "Tell them it is
 * cancelled", a call's agent cancelled, then asked again whether to request the new time the caller had just asked for.
 */
const RESCHEDULE = ' If they asked for a new time instead, request it now with request_appointment, without asking again.';

/**
 * A call's calendar tools: what is free, worded for the caller (a call requests its appointment through the
 * phone), and cancel_appointment for the caller at `phone` ('' for a hidden number: nothing is found).
 */
export function callCalendarTools(desktop: () => Desktop | null, phone: () => string = () => ''): SessionTool[] {
  return [freeTool(desktop, 'caller'), cancelTool(desktop, phone, 'caller')];
}

/** A text thread's calendar tools: what is free, a request for the person texting, and cancel_appointment for them. */
export function textCalendarTools(desktop: () => Desktop | null, phone: string, name: () => string): SessionTool[] {
  return [
    freeTool(desktop, 'texter'),
    {
      spec: {
        name: 'request_appointment',
        description:
          'Ask for an appointment for the person texting, once they have clearly agreed to a day and time from the free times. It is a REQUEST that staff confirm (they are texted when it is): never say it is booked or confirmed.',
        parameters: {
          type: 'object',
          required: ['service', 'date', 'time'],
          properties: {
            service: { type: 'string' },
            date: { type: 'string', description: 'YYYY-MM-DD' },
            time: { type: 'string', description: 'HH:MM, 24-hour' },
            name: { type: 'string', description: 'Their name, if they gave it' },
            notes: { type: 'string', description: 'Anything staff should know' },
          },
        },
      },
      run: async (input, signal) => {
        calendarDate(input.date);
        const a = await connected(desktop).calendarCreate(
          { service: input.service, date: input.date, time: input.time, name: String(input.name ?? '') || name(), phone, notes: String(input.notes ?? ''), status: 'requested', source: 'text' },
          signal,
        );
        return `Requested: ${a.service || 'an appointment'} on ${sayStart(a.start)}. Staff will confirm it; tell them so (it is not confirmed yet).`;
      },
    },
    cancelTool(desktop, () => phone, 'texter'),
  ];
}

/** The main agent's calendar tools. */
export function calendarTools(desktop: () => Desktop | null): SessionTool[] {
  return [
    freeTool(desktop, 'owner'),
    {
      spec: {
        name: 'calendar_list',
        description: 'The appointments in the business calendar from a day (default today) for some days: time, service, who, status (requested ones wait for confirmation), and each one\'s id.',
        parameters: { type: 'object', properties: { from: { type: 'string', description: 'YYYY-MM-DD' }, days: { type: 'number', description: 'default 7' } } },
      },
      run: async (input, signal) => {
        const from = fromDate(input.from);
        const to = addDays(from, Math.min(92, Math.max(1, Number(input.days) || 7)));
        const { appointments } = await connected(desktop).calendar(from, to, signal);
        if (!appointments.length) return `No appointments from ${from} to before ${to}.`;
        return appointments
          .map((a) => {
            const [date, time = ''] = String(a.start).split('T');
            return `${sayDate(date)} ${sayTime(time)} · ${a.service || 'appointment'} (${a.minutes} min) · ${a.name || 'no name'}${a.phone ? `, ${a.phone}` : ''} · ${a.status}${a.notes ? ` · ${a.notes}` : ''} · id ${a.id}`;
          })
          .join('\n');
      },
    },
    {
      spec: {
        name: 'calendar_book',
        description: 'Put an appointment in the business calendar (confirmed, unless status is "requested"). Check calendar_free_times first.',
        parameters: {
          type: 'object',
          required: ['date', 'time'],
          properties: {
            service: { type: 'string' },
            date: { type: 'string', description: 'YYYY-MM-DD' },
            time: { type: 'string', description: 'HH:MM, 24-hour' },
            name: { type: 'string' },
            phone: { type: 'string' },
            notes: { type: 'string' },
            status: { type: 'string', enum: ['confirmed', 'requested'] },
          },
        },
      },
      run: async (input, signal) => {
        calendarDate(input.date);
        const a = await connected(desktop).calendarCreate({ ...input, source: 'agent' }, signal);
        return `Booked: ${a.service || 'appointment'} on ${sayStart(a.start)} (${a.status}), id ${a.id}.`;
      },
    },
    {
      spec: {
        name: 'calendar_change',
        description: 'Change an appointment by its id (from calendar_list): confirm, decline, cancel or mark it done, move it (start YYYY-MM-DDTHH:MM), or change its details.',
        parameters: {
          type: 'object',
          required: ['id'],
          properties: {
            id: { type: 'string' },
            status: { type: 'string', enum: ['requested', 'confirmed', 'declined', 'cancelled', 'done'] },
            start: { type: 'string', description: 'YYYY-MM-DDTHH:MM' },
            service: { type: 'string' },
            name: { type: 'string' },
            phone: { type: 'string' },
            notes: { type: 'string' },
          },
        },
      },
      run: async (input, signal) => {
        const { id, ...change } = input;
        if (typeof change.start === 'string' && change.start.trim()) calendarDate(change.start.trim().split('T')[0], 'the day in start');
        const a = await connected(desktop).calendarUpdate(String(id), change, signal);
        return `Changed: ${a.service || 'appointment'} on ${sayStart(a.start)}, ${a.status}.`;
      },
    },
  ];
}
