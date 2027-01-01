import { callerSlot, hasPassed, saysDayOfMonth, saysHour, spelled, spokenSlots, validDate } from './call-slot-candidates';

/**
 * What the model asks a phone call's tools to do, checked before the desktop hears of it.
 *
 * Two kinds of check, and nothing between them:
 *   - `callToolInput`: what is certainly wrong (a missing field, 30 February, a leaked control word). Always refused.
 *   - `callToolDoubt`: what this call contradicts (the caller said Friday, the request says Saturday). The model is sent
 *     back to the caller once: see `Sessions.checkCallTool`.
 *
 * What cannot be judged here is let through: the caller speaks another language, words it their own way, or was heard
 * before a reload. Whether they agreed to a slot is for the phone to say (it has its own transcript), and whether they
 * asked for a person for the desktop (it knows the owner's names). A guess here would refuse what those allow.
 */
const limits = {
  question: 600, callerName: 120, service: 160, agreementPhrase: 500, message: 600, callbackNumber: 30, goodbye: 240,
} as const;

export interface CallToolInputs {
  lookup_business_data: { question: string };
  request_appointment: { callerName: string; service: string; date: string; time: string; agreementPhrase: string };
  transfer_to_owner: { reason: 'caller_asked' | 'urgent' };
  take_message: { message: string; callerName?: string; callbackNumber?: string; urgency?: 'normal' | 'urgent'; wantsCallback?: boolean };
  end_call: { goodbye?: string; silent?: boolean };
}

const fields: { [K in keyof CallToolInputs]: { required: string[]; optional: string[] } } = {
  lookup_business_data: { required: ['question'], optional: [] },
  request_appointment: { required: ['callerName', 'service', 'date', 'time', 'agreementPhrase'], optional: [] },
  transfer_to_owner: { required: ['reason'], optional: [] },
  take_message: { required: ['message'], optional: ['callerName', 'callbackNumber', 'urgency', 'wantsCallback'] },
  end_call: { required: [], optional: ['goodbye', 'silent'] },
};

export function isCallToolName(name: unknown): name is keyof CallToolInputs {
  return typeof name === 'string' && Object.hasOwn(fields, name);
}

/** Whether a JSON object, as written, names a key twice. JSON.parse keeps the last without a word, and which one was meant is a guess. */
export function repeatsKey(raw: string): boolean {
  try {
    // (a whole object sent as a string: the keys are inside it)
    const inner: unknown = JSON.parse(raw);
    if (typeof inner === 'string') return repeatsKey(inner);
  } catch {
    /* read as it is */
  }
  const open: Set<string>[] = [];
  for (const [token, key, colon] of raw.matchAll(/("(?:[^"\\]|\\.)*")(\s*:)?|[{}]/g)) {
    if (token === '{') open.push(new Set());
    else if (token === '}') open.pop();
    else if (colon && open.length) {
      let name = key;
      try {
        name = JSON.parse(key) as string;
      } catch {
        /* compared as written */
      }
      if (open.at(-1)!.has(name)) return true;
      open.at(-1)!.add(name);
    }
  }
  return false;
}

// A model's own control text, which must never be said to a caller, saved for the owner or asked of the records.
const leaked = new RegExp(
  '[\\u0000-\\u0008\\u000b\\u000c\\u000e-\\u001f\\u007f]|<\\||\\|>|</?(?:tool|function|parameter|think)|\\[/?TOOL' +
  '|\\b(?:im_start|im_end|endoftext|tool_call|tool_response|' + Object.keys(fields).join('|') + ')\\b|^\\s*(?:assistant|system|user|tool)\\s*:', 'im');
const placeholder = /^(?:unknown|none|null|undefined|n\/?a|caller|customer|anonymous|not (?:given|provided|known|specified|sure))\.?$/i;

/** The arguments a phone tool goes on with, or an error the model can act on. A field the tool does not have is left out, as the phone would refuse the whole request for it. */
export function callToolInput<K extends keyof CallToolInputs>(name: K, input: unknown, today?: string): CallToolInputs[K] {
  const given = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as Record<string, unknown>;
  const { required, optional } = fields[name];
  const out: Record<string, unknown> = {};
  for (const field of [...required, ...optional]) {
    let value = Object.hasOwn(given, field) ? given[field] : undefined;
    if (typeof value === 'string') value = value.trim();
    const blank = value === undefined || value === null || value === '';
    if (blank || ((field === 'callerName' || field === 'service' || field === 'callbackNumber') && placeholder.test(String(value)))) {
      if (required.includes(field)) throw new Error(field === 'callerName' ? 'ask the caller their name first' : field + ' is needed');
      continue;
    }
    if (field === 'wantsCallback' || field === 'silent') {
      // (some models write true as a word)
      if (typeof value === 'string' && /^(?:true|false)$/i.test(value)) value = value.toLowerCase() === 'true';
      if (typeof value !== 'boolean') throw new Error(field + ' is true or false');
    } else if (typeof value !== 'string') {
      throw new Error(field + ' is text');
    } else if (field === 'urgency' || field === 'reason') {
      const allowed = field === 'urgency' ? ['normal', 'urgent'] : ['caller_asked', 'urgent'];
      if (!allowed.includes(value)) throw new Error(field + ' is ' + allowed.join(' or '));
    } else if (field === 'date') {
      if (!validDate(value)) throw new Error('date is YYYY-MM-DD and a real day');
      if (today && value < today) throw new Error(hasPassed(value, today));
    } else if (field === 'time') {
      if (!/^(?:[01]\d|2[0-3]):[0-5]\d$/.test(value)) throw new Error('time is HH:MM on the 24-hour clock, such as 14:30');
    } else {
      const limit = limits[field as keyof typeof limits];
      if (value.length > limit) throw new Error(field + ' is ' + value.length + ' characters: keep it to ' + limit);
      if (leaked.test(value)) throw new Error(field + ' has control text in it: write plain words only');
      if (field === 'callbackNumber' && (!/^\+?[\d ().-]+$/.test(value) || !/^\d{6,15}$/.test(value.replace(/\D/g, '')))) {
        throw new Error('callbackNumber is a phone number the caller gave: leave it out if they gave none');
      }
    }
    out[field] = value;
  }
  return out as unknown as CallToolInputs[K];
}

/** What was said on this call, oldest first. */
export interface CallEvidence {
  caller?: readonly string[];
  /** What the receptionist said, as it played: a day it offered is one the caller can say yes to. */
  said?: readonly string[];
  /** The call's own day, YYYY-MM-DD. */
  today?: string;
  /** The number they ring from. */
  from?: string;
}

const words = (s: string) => s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
const sayDay = (date: string) =>
  new Date(date).toLocaleDateString('en-AU', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' }) + ' (' + date + ')';

/** The day the caller last named, if it is one clear day and not `date`, and nobody on the call named `date` either. */
function otherDay(date: string, turns: readonly string[], { said = [], today }: CallEvidence): string | undefined {
  for (let i = turns.length - 1; i >= 0; i--) {
    const slot = callerSlot([turns[i]], today);
    if (!slot.date && !slot.ambiguousDate) continue;
    if (!slot.date || slot.date === date) return;
    // "Next Friday" may be whole weeks from the Friday a plain reading gives. ("Friday week" is a day of its own.)
    const weeksApart = (Date.parse(slot.date) - Date.parse(date)) % (7 * 86400000) === 0;
    if (weeksApart && /\b(?:next|week|fortnight|after|last|previous)\b/.test(spelled(turns[i], today))) return;
    // "Thursday" said on a Thursday is seldom today, which is called that.
    if (weeksApart && slot.date === today && !/\b(?:today|this)\b/i.test(turns[i])) return;
    if (turns.slice(i).some((t) => saysDayOfMonth(t, date)) || said.some((t) => spokenSlots(t, today).dates.includes(date))) return;
    return slot.date;
  }
  return;
}

function otherTime(time: string, turns: readonly string[], { said = [], today }: CallEvidence): string | undefined {
  for (let i = turns.length - 1; i >= 0; i--) {
    const slot = callerSlot([turns[i]], today);
    if (!slot.time && !slot.ambiguousTime) continue;
    if (!slot.time || slot.time === time) return;
    // A later "make it two" has no "pm" to read it by: the hour alone is enough to leave it to the phone.
    if (turns.slice(i + 1).some((t) => saysHour(t, time)) || said.some((t) => spokenSlots(t, today).times.includes(time))) return;
    return slot.time;
  }
  return;
}

const digitWords: Record<string, string> = { zero: '0', oh: '0', o: '0', one: '1', two: '2', three: '3', four: '4', five: '5', six: '6', seven: '7', eight: '8', nine: '9' };
/** Every digit the caller said, in order, across their turns ("oh four nine one", "double seven", "0491 570", "156"). */
function digitsSaid(turns: readonly string[]): string {
  let times = 1;
  let out = '';
  for (const word of words(turns.join(' ')).split(' ')) {
    const digits = /^\d+$/.test(word) ? word : digitWords[word];
    if (digits) out += digits.length === 1 ? digits.repeat(times) : digits;
    times = word === 'double' ? 2 : word === 'triple' ? 3 : 1;
  }
  return out;
}

function numberGiven(number: string, { caller = [], from = '' }: CallEvidence): boolean {
  const digits = number.replace(/\D/g, '');
  const own = from.replace(/\D/g, '');
  const heard = digitsSaid(caller);
  if (heard.includes(digits) || own === digits) return true;
  // The same number with its country code or with its leading 0: +61 491 570 156, 0491 570 156.
  const short = number.trim().startsWith('+') ? [1, 2, 3].map((n) => digits.slice(n)) : [digits.replace(/^0/, '')];
  return short.some((s) => s.length >= 8 && (heard.includes(s) || own.endsWith(s)));
}

const callback = /\b(?:(?:call|phone|ring) (?:me|us|back)|callback)\b/;
const noCallback = /\b(?:no need to|no need for a|don t|do not|don t need (?:a|to)|not to|never) (?:call|phone|ring|callback)\b|\b(?:call back|callback) (?:is )?(?:unnecessary|not (?:needed|required))\b/;
const urgent = /\b(?:urgent(?:ly)?|emergency)\b/;
const notUrgent = /\b(?:not (?:an? |that |really |very )?(?:urgent|emergency)|isn t (?:that |really |very )?urgent|no (?:emergency|rush|hurry)|can wait)\b/;
const wait = /\b(?:(?:don t|do not) (?:hang up|go)|hold on|hang on|one (?:more|other|last) (?:thing|question)|another question|before you go|not (?:finished|done)|wait (?:a|one|on|please))\b|^(?:no )?wait\b/;

/** What on this call speaks against going ahead, said so the model can put it right; null when nothing does. */
export function callToolDoubt<K extends keyof CallToolInputs>(name: K, input: CallToolInputs[K], evidence: CallEvidence): string | null {
  const caller = evidence.caller ?? [];
  const turns = caller.map(words).filter(Boolean);
  const last = turns.at(-1) ?? '';
  if (name === 'end_call') {
    // (their words are in it, so that a later "hold on" is heard too, and a recording that repeats itself does not hold the line)
    return wait.test(last) && !/\b(?:good)?bye\b/.test(last) ? `the caller asked you to wait ("${last.slice(0, 80)}"): let them finish first` : null;
  }
  if (name === 'lookup_business_data') {
    // Only a wrong date for the day they have just named: looking at other days for them is what a receptionist does.
    const asked = callerSlot([(input as CallToolInputs['lookup_business_data']).question], evidence.today);
    if (!asked.date || /\b(?:or|other|another|else|after|before|later|earlier|instead)\b/.test(last)) return null;
    const day = otherDay(asked.date, caller.slice(-1), evidence);
    return day ? `the caller asked about ${sayDay(day)}, and the question is about ${sayDay(asked.date)}: use their day, or ask which day they mean` : null;
  }
  if (name === 'request_appointment') {
    const { date, time } = input as CallToolInputs['request_appointment'];
    const day = otherDay(date, caller, evidence);
    if (day) return `the caller said ${sayDay(day)}, and the request is for ${sayDay(date)}: use their day, or ask which day they mean`;
    const clock = otherTime(time, caller, evidence);
    return clock ? `the caller said ${clock}, and the request is for ${time}: use their time, or ask which time they mean` : null;
  }
  if (name === 'take_message') {
    const message = input as CallToolInputs['take_message'];
    if (/\b(?:don t|do not|don t want to|no need to) (?:leave|take|send|pass on|save) (?:a |the |any )?message\b/.test(last)) return 'the caller does not want to leave a message';
    if (message.callbackNumber && !numberGiven(message.callbackNumber, evidence)) return `the caller has not given the number ${message.callbackNumber}: read it back to them, or leave it out`;
    if (message.wantsCallback && noCallback.test(turns.findLast((t) => callback.test(t) || noCallback.test(t)) ?? '')) return 'the caller said not to ring them back';
    if (message.urgency === 'urgent' && notUrgent.test(turns.findLast((t) => urgent.test(t) || notUrgent.test(t)) ?? '')) return 'the caller said it is not urgent';
  }
  return null;
}
