/** Evidence from caller speech only. A missing value is not permission to fill it in. */
export interface CallerSlot {
  date?: string;
  time?: string;
  ambiguousDate?: true;
  ambiguousTime?: true;
}

const months = 'january february march april may june july august september october november december'.split(' ');
const days = 'sunday monday tuesday wednesday thursday friday saturday'.split(' ');
const counts = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
for (const tens of 'twenty thirty forty fifty sixty seventy eighty ninety'.split(' ')) {
  counts.push(tens, ...counts.slice(1, 10).map(unit => tens + ' ' + unit));
}
const ordinals = [
  '', 'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
  'eleventh', 'twelfth', 'thirteenth', 'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth',
  'nineteenth', 'twentieth', 'twenty first', 'twenty second', 'twenty third', 'twenty fourth', 'twenty fifth',
  'twenty sixth', 'twenty seventh', 'twenty eighth', 'twenty ninth', 'thirtieth', 'thirty first',
];
// Prefer "twenty first" over a shorter match on "twenty".
const day = '(?:\\d{1,2}(?:st|nd|rd|th)?|' + [...ordinals.slice(1), ...counts.slice(1, 32)].sort((a, b) => b.length - a.length).join('|') + ')';
const month = months.map(m => m + '|' + m.slice(0, 3)).join('|') + '|sept';
const year = '\\d{4}|(?:twenty|two thousand(?: and)?) (?:' + counts.slice(10).reverse().join('|') + ')';
const weekday = days.join('|');
const span = '(?:a|\\d{1,3}|' + counts.slice(1, 32).join('|') + ') (?:days?|weeks?)';
const relative = 'today|day after tomorrow|tomorrow|(?:in )?' + span + ' from (?:tomorrow|today|now)|in ' + span;
// Match numeric dates in full. Only ISO passes validDate, so day/month order
// is never guessed for a caller saying e.g. "04/05/2028".
const numeric = '\\d{4}-\\d{1,2}-[\\d-]+|(?:\\d{1,2}|\\d{4})[/.]\\d{1,2}[/.](?:\\d{2}|\\d{4})';
const ordinal = '\\d{1,2}(?:st|nd|rd|th)|' + ordinals.slice(1).join('|');
const dayFirst = '(?<dayFirst>' + day + ') (?:of )?(?<monthLast>' + month + ')\\.?';
const monthFirst = '(?<monthFirst>' + month + ')\\.? (?:the )?(?<dayLast>' + day + ')';
// In "January ninth, a Wednesday" the weekday checks the calendar date.
// Leave alternatives and independently qualified weekdays as separate choices.
const trailingWeekday = '(?:(?:, |,? (?:which is (?:a )?|a ))(?<trailingWeekday>' + weekday + ')' +
  '(?!(?:,? (?:of |in )?next week|,? (?:the )?(?:' + ordinal + '))\\b))?';
const dated = '(?:(?<statedWeekday>' + weekday + '),? )?(?:the )?' +
  '(?:(?<numeric>' + numeric + ')|(?<offset>' + relative + ')|(?:' + dayFirst + '|' + monthFirst + ')(?:,? (?<year>' + year + '))?)' + trailingWeekday;
const weekdayOnly = '(?:(?<which>next week(?:,? on|,)?|next|this) )?(?<namedDay>' + weekday + ')' +
  // ("Friday, first thing" and "Monday, the second one" have no day of the month in them)
  '(?<nextWeek>,? (?:of |in )?next week)?(?:,? (?:the )?(?<statedOrdinal>' + ordinal + ')' +
  '(?! (?:thing|up|available|free|ones?|slot|spot|option|time|visit|session|appointment|opening|job|house|floor|street|avenue|birthday|anniversary|party)\\b))?';
const calendar = new RegExp('\\b(?:' + dated + '|' + weekdayOnly + ')\\b', 'g');
const otherDayBefore = new RegExp('\\b' + day + ' or $');
const otherDayAfter = new RegExp('^ or (?:the )?' + day + '\\b');
const hour = '(\\d{1,2}|' + counts.slice(1, 13).join('|') + ')';
const clock = new RegExp(
  '\\b(?:' + hour + '(?::(\\d{2})| (fifteen|thirty|forty five))?\\s*([ap])\\.?\\s?m\\.?|' +
  '(\\d{1,2}):(\\d{2})|noon|midday|midnight)\\b', 'g',
);
const bareHour = new RegExp('\\bat ' + hour + '\\b');
const pad = (n: number) => String(n).padStart(2, '0');

/** A desktop-local calendar day, independent of the UTC date at this instant. */
export function localDate(day: Date): string {
  return day.getFullYear() + '-' + pad(day.getMonth() + 1) + '-' + pad(day.getDate());
}

/**
 * What a model is told of a day that has passed. In December one writes January's days in the year that is ending: the
 * day it means is named, where that is the coming one of the same date.
 */
export function hasPassed(date: string, today: string): string {
  const coming = [today, String(Number(today.slice(0, 4)) + 1)].map((y) => y.slice(0, 4) + date.slice(4)).find((d) => validDate(d) && d >= today);
  const near = coming && Date.parse(coming) - Date.parse(today) < 183 * 86_400_000;
  return 'that date has passed (today is ' + today + ')' + (near ? ': the coming one is ' + coming : '');
}

export function validDate(s: unknown): s is string {
  return typeof s === 'string' && /^[1-9]\d{3}-\d\d-\d\d$/.test(s) && Number.isFinite(Date.parse(s)) &&
    new Date(s).toISOString().slice(0, 10) === s;
}

function numberOf(value: string): number {
  if (value === 'a') return 1;
  return /^\d/.test(value) ? Number.parseInt(value, 10) : Math.max(ordinals.indexOf(value), counts.indexOf(value));
}

function resolveDate(parts: Record<string, string>, anchor?: string): string | undefined {
  const { numeric, offset, dayFirst, monthLast, monthFirst, dayLast, year, which, namedDay, nextWeek } = parts;
  if (numeric) return numeric;
  if (!anchor && !year) return;
  if (anchor && (offset || namedDay)) {
    // The anchor is already a local calendar day. Do arithmetic in UTC so a
    // daylight-saving transition never adds or removes an hour from a date.
    let delta: number;
    if (namedDay) {
      // "Next Thursday" means the next occurrence strictly after today.
      // "Thursday next week" refers to the next Monday–Sunday calendar week.
      const current = (new Date(anchor).getUTCDay() + 6) % 7;
      const target = (days.indexOf(namedDay) + 6) % 7;
      delta = 7 + target - current;
      if (!nextWeek && !which?.startsWith('next week') && !(which === 'next' && target === current)) delta %= 7;
    } else if (offset === 'today' || offset === 'tomorrow' || offset === 'day after tomorrow') {
      delta = offset === 'today' ? 0 : offset === 'tomorrow' ? 1 : 2;
    } else {
      const count = numberOf(offset.replace(/^in /, '').split(/ (?:day|week)/)[0]);
      delta = count * (offset.includes('week') ? 7 : 1) + (offset.endsWith('tomorrow') ? 1 : 0);
    }
    return new Date(Date.parse(anchor) + delta * 86400000).toISOString().slice(0, 10);
  }
  const mo = months.findIndex(s => s.startsWith(monthLast || monthFirst)) + 1;
  const y = year && !/^\d/.test(year) ? 2000 + numberOf(year.replace(/^(?:twenty|two thousand(?: and)?) /, '')) :
    Number(year || anchor?.slice(0, 4));
  const suffix = '-' + pad(mo) + '-' + pad(numberOf(dayFirst || dayLast));
  return String(!year && anchor && String(y) + suffix < anchor ? y + 1 : y) + suffix;
}

// Process corrections in order even when speech recognition returned one turn.
// A correction to the day keeps the agreed time, and vice versa.
const correction = /\b(?:actually|i mean(?:t)?|make it|change it to|sorry|correction|scratch that|no(?=,))\b/;
const clauseBreak = new RegExp('(?=' + correction.source + ')');
function normalized(turn: string) {
  return turn.normalize('NFKC').toLowerCase().replace(/(\w+ty)-(?=[a-z])/g, '$1 ').replace(/\s+/g, ' ');
}

function positive(match: RegExpExecArray) {
  const before = match.input.slice(0, match.index);
  const after = match.input.slice(match.index + match[0].length);
  return !/\b(?:not|instead of|rather than|except|avoid|can['’]t do|cannot do) (?:on |at )?$/.test(before) &&
    !/^ (?:is no good|won['’]t work|doesn['’]t work|isn['’]t good)\b/.test(after);
}

/** The clock time of a match, or null when there is no such time ("26:00", "13 pm"). */
function clockTime(match: RegExpMatchArray): string | null {
  const [whole, hr, mins, spokenMinutes, meridiem, h24, m24] = match;
  const hour = hr ? numberOf(hr) : Number(h24 || (whole === 'midnight' ? 0 : 12));
  const minute = spokenMinutes ? numberOf(spokenMinutes) : Number(mins || m24 || 0);
  if (minute > 59 || (meridiem ? hour < 1 || hour > 12 : hour > 23)) return null;
  return pad(meridiem ? hour % 12 + (meridiem === 'p' ? 12 : 0) : hour) + ':' + pad(minute);
}

const howMany = '(?:a|\\d{1,2}|' + counts.slice(1, 13).join('|') + ')';
const weekAfter = new RegExp('\\b(?:(?<named>' + weekday + ')(?: (?<fortnight>fortnight)| week(?! after| from))|' +
  '(?<!once |twice |times )(?<span>' + howMany + ' weeks?|a fortnight) (?:(?:from|after|on) (?:this |next )?(?<from>' + weekday + ')|(?:from )?(?<near>today|tomorrow)))\\b');
/** "The first Monday in February", "the last Friday of the month". */
const nthWeekday = new RegExp('\\b(?<nth>first|second|third|fourth|last) (?<name>' + weekday + ') (?:in|of) (?:(?<that>the|this|next) month|(?<month>' + months.join('|') + '))\\b');
const nextMonth = new RegExp('^(?:on )?(?:(?<stated>' + weekday + '),? )?(?:the )?(?<ordinal>' + ordinal + ')(?:,? (?:of|in))? next month$');
const slashed = new RegExp('^(?:on )?(?:(?<stated>' + weekday + '),? )?(?:the )?(?<a>\\d{1,2})/(?<b>\\d{1,2})$');
/** Today, by the part of it that is left. */
const laterToday = /\b(?:this (?:morning|afternoon|evening)|tonight|later today)\b/g;
/**
 * Words beside a weekday that make it another than the coming one, or no one day: "the Friday after next", "a Friday in
 * March", "every Monday". ("Monday first thing" and "Friday after two" are the coming ones.)
 */
const otherwise = new RegExp('\\b(?:weeks?|fortnights?|months?|(?:in|of) (?:' + months.join('|') + ')|' + months.filter((m) => m !== 'may' && m !== 'march').join('|') +
  '|(?:before|after) (?:next|that|then|(?:the|my|our|school|public) holidays?|christmas|xmas|new year|easter))\\b|\\bafter$|\\d/\\d');
const notTheComing = /\b(?:first|second|third|fourth|fifth|last|previous|past|every|each|any|other|following) $/;
const shortNames: Array<[RegExp, string]> = [
  [/\b(?:tmrw?|tmw|tomoz|2moro|2mrw)\b/g, 'tomorrow'], [/\barvo\b/g, 'afternoon'],
  ...Object.entries({ mon: 'monday', 'tues?': 'tuesday', 'weds?': 'wednesday', 'thu(?:rs?)?': 'thursday', fri: 'friday', sat: 'saturday', sun: 'sunday' })
    .map(([short, name]): [RegExp, string] => [new RegExp('\\b' + short + '\\b\\.?', 'g'), name]),
];
/** The day of "Tuesday week", "a fortnight from Tuesday" or "a week tomorrow". */
function weekOn(week: Record<string, string>, today: string): string {
  const weeks = week.fortnight || week.span?.endsWith('fortnight') ? 2 : week.span ? numberOf(week.span.split(' week')[0]) : 1;
  const gap = (days.indexOf(week.named || week.from) - new Date(today).getUTCDay() + 7) % 7;
  return daysOn(today, (week.near ? Number(week.near === 'tomorrow') : gap || 7) + 7 * weeks);
}
/**
 * A turn with the days it takes several words to name ("Tuesday fortnight", "the first Monday in February", "the fifth of
 * next month") written as their dates, and without a day that has been ("the same as last Friday").
 */
export function spelled(turn: string, today?: string): string {
  const line = normalized(turn);
  if (!validDate(today)) return line;
  const all = (words: RegExp) => new RegExp(words.source, 'g');
  const inNext = new RegExp('\\b(?:the )?(?<ordinal>' + ordinal + ')(?:,? (?:of|in))? next month\\b', 'g');
  const dated = (date: (groups: Record<string, string>) => string | undefined) => (words: string, ...rest: unknown[]) => {
    const found = date(rest.at(-1) as Record<string, string>);
    return validDate(found) ? found : words;
  };
  return line.replace(all(nthWeekday), dated((g) => nthOf(g, today)))
    .replace(all(weekAfter), dated((g) => weekOn(g, today)))
    .replace(inNext, dated((g) => monthOn(today, 1).slice(0, 8) + pad(numberOf(g.ordinal))))
    .replace(new RegExp('\\b(?:last|past|previous) (?:' + weekday + ')\\b', 'g'), 'then');
}
/** Words that make a weekday one of several: "a Friday in February", "the Friday after next". */
const oneOfSeveral = new RegExp('^ (?:in (?:' + months.join('|') + '|next month)|after next)\\b');
/** Whether the week beside a weekday, with a comma between, is another thought: "I'm away next week, Tuesday?", "Tuesday, next week is no good". */
function anotherWeek({ which, nextWeek }: Record<string, string>, before: string, after: string): boolean {
  if (nextWeek?.startsWith(',')) return /^,? ?(?:['’]s|(?:is|isn|i|we|won|doesn|no)\b)/.test(after);
  return !!which?.includes(',') && /\b(?:away|not|cannot|no|busy|full|after|before|until|till|from|by|out|overseas|working|is|instead|than)\b|n['’]t\b/.test(before.split(/[.?!;]/).at(-1)!);
}
/** A line that names a day, and no more than that, in the words it is read by. */
const dayWords = (said: string) => shortNames.reduce((line, [short, name]) => line.replace(short, name), normalized(said)).replace(/[.,!?]+$/, '').trim();
const daysOn = (today: string, n: number) => new Date(Date.parse(today) + n * 86_400_000).toISOString().slice(0, 10);
const weekdayOf = (date: string) => days[new Date(date).getUTCDay()];
/** The first of the month `n` months on from `today`'s. */
const monthOn = (today: string, n: number) => new Date(Date.UTC(Number(today.slice(0, 4)), Number(today.slice(5, 7)) - 1 + n, 1)).toISOString().slice(0, 10);

/** The day of "the first Monday in February" or "the last Friday of the month": the coming one. */
function nthOf({ nth, name, that, month }: Record<string, string>, today: string): string | undefined {
  const ahead = month ? (months.indexOf(month) + 13 - Number(today.slice(5, 7))) % 12 : that === 'next' ? 1 : 0;
  for (const from of month ? [ahead, ahead + 12] : [ahead]) {
    const first = monthOn(today, from);
    const all = Array.from({ length: 31 }, (_, i) => daysOn(first, i)).filter((d) => d.slice(0, 7) === first.slice(0, 7) && weekdayOf(d) === name);
    const date = nth === 'last' ? all.at(-1)! : all[['first', 'second', 'third', 'fourth'].indexOf(nth)];
    if (date >= today) return date;
  }
  return;
}
const dayAlone = new RegExp('^(?:on |maybe |say )*(?:(?:next |this )?(?<stated>' + weekday + '),? )?(?:the )?(?<ordinal>' + ordinal + ')' +
  '(?:,? (?:at|around|about|after|before|from|in the|morning|afternoon|evening|please)\\b.*)?$');

/**
 * The day a caller's words name, "Wednesday", "next Friday", "Tuesday week", "the sixth", counted from `today`: the model
 * passes on the words and is spared the date, which a small one gets wrong by a day. `undefined` where they name no one day.
 * "Thursday" said on a Thursday is not today, and "next Friday" is not tomorrow: people call those today and tomorrow.
 */
export function daySaid(said: string, today: string): string | undefined {
  const line = dayWords(said);
  if (!validDate(today)) return;
  const after = (n: number) => daysOn(today, n);
  const gap = (name: string) => (days.indexOf(name) - new Date(today).getUTCDay() + 7) % 7;
  const nth = nthWeekday.exec(line)?.groups;
  if (nth) return nthOf(nth, today);
  const week = weekAfter.exec(line)?.groups;
  if (week) return weekOn(week, today);
  const fits = (date: string | undefined, stated?: string) => (validDate(date) && (!stated || weekdayOf(date) === stated) ? date : undefined);
  const inNext = nextMonth.exec(line)?.groups;
  if (inNext) return fits(monthOn(today, 1).slice(0, 8) + pad(numberOf(inNext.ordinal)), inNext.stated);
  const slash = slashed.exec(line)?.groups;
  if (slash) {
    // (which is the day and which the month is not guessed: one of them fits, or they are asked)
    const coming = (d: string, m: string) => [0, 1].map((n) => `${Number(today.slice(0, 4)) + n}-${pad(Number(m))}-${pad(Number(d))}`).find((date) => validDate(date) && date >= today);
    const dates = new Set([coming(slash.a, slash.b), coming(slash.b, slash.a)].filter((date) => fits(date, slash.stated)));
    return dates.size === 1 ? [...dates][0] : undefined;
  }
  // "This afternoon", "tonight", "Monday, this afternoon" said on a Monday.
  if (line.search(laterToday) >= 0) {
    const rest = line.replace(laterToday, '');
    const other = [...rest.matchAll(calendar)];
    return otherwise.test(rest) || other.some((m) => m.groups!.offset !== 'today' && m.groups!.namedDay !== weekdayOf(today)) ? undefined : today;
  }
  const alone = dayAlone.exec(line)?.groups;
  if (alone) {
    const wanted = numberOf(alone.ordinal);
    // (another weekday than the coming one's is asked about: a "Tuesday" heard as "Thursday" would fit a date a month later)
    for (let n = 0; n < 62; n++) {
      if (Number(after(n).slice(8)) !== wanted) continue;
      return !alone.stated || new Date(after(n)).getUTCDay() === days.indexOf(alone.stated) ? after(n) : undefined;
    }
    return;
  }
  const slot = callerSlot([line], today);
  if (slot.ambiguousDate) return;
  const [only, more] = [...line.matchAll(calendar)];
  const { namedDay, which, nextWeek, statedOrdinal } = only?.groups ?? {};
  if (namedDay && !more) {
    const before = line.slice(0, only.index);
    const rest = (before + '|' + line.slice(only.index + only[0].length)).replace(/,? (?:of )?this week\b/, (words) => {
      // ("Monday this week" said on a Wednesday has been)
      return gap(namedDay) + (new Date(today).getUTCDay() + 6) % 7 < 7 ? '' : words;
    });
    if (otherwise.test(rest) || notTheComing.test(before)) return;
    if (!nextWeek && !statedOrdinal) {
      if (!which && gap(namedDay) === 0) return after(7);
      if (which === 'next' && gap(namedDay) === 1) return after(8);
    }
  }
  return slot.date;
}

/** Whether `said` is today's weekday and no more ("Monday", on a Monday): for an appointment they have, that may well be today. */
export function namesTodaysWeekday(said: string, today: string): boolean {
  return validDate(today) && new RegExp('^(?:on |my |this |the )*' + weekdayOf(today) + '\\b(?! week| fortnight|,? (?:of |in )?next|,? (?:the )?(?:' + ordinal + ')\\b)').test(dayWords(said)) && daySaid(said, today) === daysOn(today, 7);
}

/** The days "next week", "the weekend", "next month" or "in March" are, for words that name no one day: the first of them, and how many. */
export function daysSaid(said: string, today: string): { from: string; days: number } | undefined {
  const line = dayWords(said);
  if (!validDate(today)) return;
  const monday = daysOn(today, -((new Date(today).getUTCDay() + 6) % 7));
  const until = (from: string, end: string) => ({ from, days: Math.round((Date.parse(end) - Date.parse(from)) / 86_400_000) + 1 });
  if (/\bweek after next\b/.test(line)) return { from: daysOn(monday, 14), days: 7 };
  if (/\b(?:not|except|but|or|after|before|from)\b/.test(line)) return;
  if (/\bnext week\b/.test(line)) return { from: daysOn(monday, 7), days: 7 };
  if (/\bthis week\b/.test(line)) return until(today, daysOn(monday, 6));
  if (/\b(?:this|the|on the|at the) weekend\b|^weekend\b/.test(line)) return until([today, daysOn(monday, 5)].sort()[1], daysOn(monday, 6));
  const name = new RegExp('^(?:some ?time |any ?time |early |late |later )*(?:in )?(' + months.join('|') + '|next month)$').exec(line)?.[1];
  if (!name) return;
  const first = monthOn(today, name === 'next month' ? 1 : (months.indexOf(name) + 13 - Number(today.slice(5, 7))) % 12);
  return until([today, first].sort()[1], daysOn(monthOn(first, 1), -1));
}

/** The weekday said with a date is that date's own: "Wednesday the seventh of January" names no day where the seventh is a Thursday. */
function weekdayFits(date: string, { statedWeekday, trailingWeekday }: Record<string, string | undefined>): boolean {
  const actual = days[new Date(date).getUTCDay()];
  return (!statedWeekday || statedWeekday === actual) && (!trailingWeekday || trailingWeekday === actual);
}

/** Every day and time a line names, chosen or not ("Thursday is full, but Friday at 10 am is free" names two days). */
export function spokenSlots(text: string, today?: string): { dates: string[]; times: string[] } {
  const line = spelled(text, today);
  const anchor = validDate(today) ? today : undefined;
  return {
    dates: [...line.matchAll(calendar)].flatMap((m) => {
      const date = resolveDate(m.groups!, anchor);
      return validDate(date) && weekdayFits(date, m.groups!) ? [date] : [];
    }),
    times: [...line.matchAll(clock)].map(clockTime).filter((t) => t !== null),
  };
}

/** Whether a line has the day of the month of `date` ("the 5th", "the fifth"), whatever month it means. */
export function saysDayOfMonth(text: string, date: string): boolean {
  const n = Number(date.slice(8));
  return new RegExp('\\b(?:' + n + '(?:st|nd|rd|th)|' + (n > 20 && n % 10 ? '' : '(?<!twenty |thirty )') + ordinals[n] + ')\\b').test(normalized(text));
}

/** Whether a line has the hour of `time` in it, in digits or in words, morning or afternoon. */
export function saysHour(text: string, time: string): boolean {
  const h = Number(time.slice(0, 2)) % 12 || 12;
  return new RegExp('\\b(?:' + h + '|' + counts[h] + ')\\b').test(normalized(text));
}

/** Resolve explicit dates and times without the server's clock or timezone.
 * Conflicting choices and impossible slots require clarification. */
export function callerSlot(utterances: readonly string[], today?: string): CallerSlot {
  const dates = new Set<string>(), times = new Set<string>();
  const result: CallerSlot = {};
  const anchor = validDate(today) ? today : undefined;
  for (const text of utterances.flatMap(turn => spelled(turn, anchor).split(clauseBreak))) {
    // In "three may join" May is a verb, not a month.
    const dateMentions = [...text.matchAll(calendar)].filter(m => !(m.groups?.monthLast === 'may' &&
      /^ (?:join|need|come|be|attend|arrive)\b/.test(text.slice(m.index + m[0].length))));
    const timeMentions = [...text.matchAll(clock)];
    const explicit = dateMentions.filter(positive);
    const clocks = timeMentions.filter(positive);
    if (correction.test(text) || /\b(?:instead|rather than)\b/.test(text)) {
      if (dateMentions.length) {
        dates.clear();
        delete result.ambiguousDate;
      }
      if (timeMentions.length) {
        times.clear();
        delete result.ambiguousTime;
      } else if (times.size && bareHour.test(text)) {
        // Never carry a previously specified clock across a new ambiguous hour.
        result.ambiguousTime = true;
      }
    }
    if (dateMentions.length && !explicit.length) result.ambiguousDate = true;
    if (timeMentions.length && !clocks.length) result.ambiguousTime = true;
    for (const m of explicit) {
      const date = resolveDate(m.groups!, anchor);
      if (!date) continue;
      const { statedOrdinal, namedDay } = m.groups!;
      const before = text.slice(0, m.index), after = text.slice(m.index + m[0].length);
      if ((namedDay && oneOfSeveral.test(after)) || anotherWeek(m.groups!, before, after) || !validDate(date) || !weekdayFits(date, m.groups!) ||
          (statedOrdinal && new Date(date).getUTCDate() !== numberOf(statedOrdinal)) ||
          otherDayBefore.test(before) || otherDayAfter.test(after)) {
        result.ambiguousDate = true;
      } else dates.add(date);
    }
    for (const m of clocks) {
      const time = clockTime(m);
      if (time) times.add(time);
      else result.ambiguousTime = true;
    }
  }
  if (dates.size > 1) result.ambiguousDate = true;
  if (times.size > 1) result.ambiguousTime = true;
  if (dates.size && !result.ambiguousDate) result.date = [...dates][0];
  if (times.size && !result.ambiguousTime) result.time = [...times][0];
  return result;
}
