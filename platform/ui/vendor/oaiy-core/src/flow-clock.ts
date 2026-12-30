/**
 * The clock a flow's code has.
 *
 * ZIPP, the engine flows run on, knows one time, UTC: `new Date().getHours()`
 * in a Logic Block was the hour in Greenwich, and "today" was yesterday for a
 * person in Sydney until eleven in the morning. A flow now has the time of the
 * computer it runs on, as its code had in the browser's own engine, or of the
 * zone the flow is set to (`Flow.timeZone`).
 *
 * How it is given is SoftN's (`guest-clock.ts`): a table of when the clock was
 * and will be put forward or back, and a short program that reads `Date`'s
 * local half, and what `toLocale…` and `Intl` show without a zone of their own,
 * from it. `flowClock` is that program's text, which `buildZippScript` and
 * `buildScriptProgram` put at the front of the flow's. It is worked out on the
 * host's side, where the zone is known: the CLI's worker threads have an empty
 * environment, and with it no `TZ`.
 */

// `.ts`, as in zipp-worker-loop.ts: tests import this straight into Node.
import { clockSource, zoneOf } from './guest-clock.ts';

const MINUTE = 60_000;

/** The zone this computer's clock is in, by its name; '' where it has none. */
export function computerZone(): string {
  try {
    return new Intl.DateTimeFormat().resolvedOptions().timeZone || '';
  } catch {
    return '';
  }
}

/** A flow's own zone as it is written: trimmed, and undefined for none ('' and what is not text among them). */
export function ownZone(timeZone: unknown): string | undefined {
  return typeof timeZone === 'string' && timeZone.trim() ? timeZone.trim() : undefined;
}

/** Whether this computer knows a zone of that name. */
export function knownZone(name: string): boolean {
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: name });
    return true;
  } catch {
    return false;
  }
}

/** Whether a flow set to that zone needs a clock other than this computer's. */
export function isOtherZone(timeZone: unknown): boolean {
  const name = ownZone(timeZone);
  if (name === undefined || name === computerZone()) return false;
  try {
    // (one zone can have two names, Asia/Kolkata and Asia/Calcutta: the engine this runs on goes by one)
    return new Intl.DateTimeFormat('en-US', { timeZone: name }).resolvedOptions().timeZone !== computerZone();
  } catch {
    return true;
  }
}

/** How many minutes the clocks of a zone are ahead of UTC at a minute since 1970. */
function aheadIn(name: string): (minute: number) => number {
  const format = new Intl.DateTimeFormat('en-US', {
    timeZone: name, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric',
  });
  return (minute) => {
    const at: Record<string, number> = {};
    for (const { type, value } of format.formatToParts(minute * MINUTE)) at[type] = Number(value);
    return Math.round((Date.UTC(at.year, at.month - 1, at.day, at.hour, at.minute, at.second) - minute * MINUTE) / MINUTE);
  };
}

/** The clocks asked for so far, by zone: one takes some tens of milliseconds to work out. */
const known = new Map<string, string>();

/**
 * The text a program for ZIPP begins with to have the clock of `timeZone`, or
 * of this computer when that is absent: '' where it is UTC, which is what the
 * engine has. Throws for a zone this computer does not know.
 */
export function flowClock(timeZone?: string): string {
  const own = ownZone(timeZone);
  const name = own ?? computerZone();
  // (the computer's is asked for each time: a laptop taken to another country has another name for it)
  const kept = known.get(name);
  if (kept !== undefined) return kept;
  if (own !== undefined && !knownZone(own)) {
    throw new Error(
      `This flow is set to the time zone "${own}", which this computer does not know. Use a name like Australia/Sydney, America/New_York or UTC (in the editor: the flow's menu, Time zone).`,
    );
  }
  const ahead = own === undefined ? (minute: number) => Math.round(-new Date(minute * MINUTE).getTimezoneOffset()) : aheadIn(own);
  const source = clockSource(zoneOf(ahead, name));
  known.set(name, source);
  return source;
}
