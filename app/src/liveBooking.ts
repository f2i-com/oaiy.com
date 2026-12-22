import type { SessionTool } from './agent/agent';
import type { ToolCall } from './agent/protocol';
import type { Desktop } from './desktop/bridge';

// These lines come only from the desk's trusted brief, never the transcript.
// A mixed, repeated or malformed marker must not select either service.
export function hasBookingDesk(brief: string, kind: 'Dog Walking' | 'Appointments'): boolean {
  if (kind === 'Dog Walking' && /^\[Appointment service:/m.test(brief)) return false;
  const markers = brief.split(/\r?\n/).filter((line) => /^\[FormLogic (?:Dog Walking|Appointments) v1:/.test(line));
  if (markers.length !== 1 || !markers[0].startsWith('[FormLogic ' + kind + ' v1: ')) return false;
  const desk = /^\[FormLogic (?:Dog Walking|Appointments) v1: ([a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12})\]$/.exec(markers[0])?.[1];
  return !!desk && desk !== '00000000-0000-0000-0000-000000000000';
}

export type Slot = { date: string; time: string; minutes: number; service?: string };
export type Input = Record<string, unknown>;
type Live = () => { callId: string; desktop: Pick<Desktop, 'callTool'> };
export const timeFields = {
  date: { type: 'string', description: 'Local date YYYY-MM-DD' },
  time: { type: 'string', description: 'Local start HH:MM in 24-hour time' },
};
export const callerFields = {
  callerName: { type: 'string', description: 'Name given by the caller on this call' },
  agreementPhrase: { type: 'string', description: 'The caller’s exact latest words agreeing to this slot' },
};
export const plain = (x: unknown) => typeof x === 'string' ? x.trim().replace(/\s+/g, ' ') : '';
const words = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();

export function slotFrom(input: Input, minutes: number, service?: string): Slot | undefined {
  const date = plain(input.date);
  const time = plain(input.time);
  if (!/^\d{4}-\d\d-\d\d$/.test(date) || !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0, 10) !== date ||
      !/^([01]\d|2[0-3]):[0-5]\d$/.test(time)) return;
  return service ? { date, time, minutes, service } : { date, time, minutes };
}

function matches(value: unknown, slot: Slot): boolean {
  const other = value as Partial<Slot> | undefined;
  return other?.date === slot.date && other.time === slot.time && other.minutes === slot.minutes &&
    (!slot.service || other.service === slot.service);
}

// Aokie checks the spoken offer against the selected slot. Keep the weekday,
// date, local clock time and duration together in a single spoken reply.
export function readSlot({ date, time, minutes }: Slot): string {
  const day = new Date(date).toLocaleDateString('en-AU', { weekday: 'long', day: 'numeric', month: 'long', timeZone: 'UTC' });
  const hour = Number(time.slice(0, 2));
  const clock = String(hour % 12 || 12) + (time.endsWith(':00') ? '' : time.slice(2)) + (hour < 12 ? ' AM' : ' PM');
  return day + ' at ' + clock + ' for ' + minutes + ' minutes';
}

function agrees(text: string): boolean {
  // Match the whole normalized utterance, as Aokie's live booking validator
  // does. Speech recognition can omit the question mark in “yes, can we do
  // eleven?” and a leading yes alone must never authorize the previous time.
  return /^(?:(?:please|okay|ok|sure|absolutely) )?(?:yes|yeah|yep|book (?:it|that)|go ahead|that works|sounds good|lock it in|do that)(?: (?:and )?(?:please|yes|go ahead|book (?:it|that)(?: (?:appointment|walk))?|that (?:works|s (?:right|correct|fine|perfect))|sounds good|do (?:it|that)|lock it in|thank you|thanks|for me|for us|that s it|okay|ok))*$/.test(text);
}

export const sensitive = /\b(?:pass(?:word|code)|pin|code|keybox|lockbox|credit card|debit card|cvv|cvc)\b|\d(?:[\s-]?\d){3}/i;

// These words presuppose a result. Apply this to the whole response too:
// suppressing only the claim could leave “Would you like me to book that?”
// on the phone when no slot was checked.
function impliesOffer(text: string): boolean {
  return /\b(?:free|available|unavailable|open|taken|booked|confirmed|reserved|scheduled|locked in|all set|put you down|got you down|have you down|have you booked|pencilled in|can fit|can do|works for us|I(?:['’]ll| will) book)\b/i.test(text)
    || /\b(?:would you like|do you want|shall I|should I|can I|shall we|should we)(?: (?:me|us))?(?: to)?(?: go ahead and)? (?:book|confirm|reserve|schedule|lock in|secure|proceed)\b/i.test(text)
    || /\b(?:let me|I(?:['’]ll| will| need to)|we(?:['’]ll| will)) (?:just )?(?:double[- ]?)?check\b/i.test(text);
}

/** State is per phone call, including for a caller who returns to the same desk. */
export abstract class LiveBookingCall {
  abstract readonly instructions: string;
  protected abstract readonly item: 'walk' | 'appointment';
  protected abstract readonly check: SessionTool['spec'];
  protected abstract readonly book: SessionTool['spec'];
  protected abstract readonly askSlot: string;
  protected abstract readonly askDetails: string;
  protected abstract wantsService(requested: string): boolean;
  protected abstract slot(input: Input): Slot | undefined;
  protected abstract offer(slot: Slot, input: Input): string;
  protected abstract lookup(slot: Slot): Input;
  protected abstract booking(slot: Slot, input: Input): Input | undefined;
  protected confirmation(slot: Slot): string {
    const service = slot.service ? ' for ' + slot.service : '';
    return 'Your ' + this.item + service + ' is booked for ' + readSlot(slot) + '.';
  }
  protected unavailable(): string {
    return 'That time is unavailable. What other day or time would suit?';
  }

  protected readonly callers: string[] = [];
  private checked?: { slot: Slot; turn: number; offer: string; needsReadback?: boolean };
  private finished?: 'booked' | 'unknown';
  private busy = false;
  private reply?: { text: string; slot?: Slot };
  private attemptedTurn = 0;
  private heardAt = new Date();

  constructor(readonly callId: string) {}

  heard(text: string): void {
    this.callers.push(text);
    this.heardAt = new Date();
  }

  protected mentioned(value: string): boolean {
    const part = words(value);
    return !!part && value.length <= 120 && !sensitive.test(value) && this.callers.some((line) => (' ' + words(line) + ' ').includes(' ' + part + ' '));
  }

  takeReply(speakDate?: (date: string) => string): string | undefined {
    const result = this.reply;
    this.reply = undefined;
    // The service label is part of the verified offer. Expand dates only in the slot itself.
    if (!result?.slot || !speakDate) return result?.text;
    const slot = readSlot(result.slot);
    return result.text.replace(slot, () => speakDate(slot));
  }

  get pending(): boolean {
    return this.busy || !!this.reply;
  }

  protected requestedTime?(caller: string, heardAt: Date): Input | undefined;

  missedCheck(text: string): ToolCall | string | undefined {
    if (!impliesOffer(text)) return;
    const turn = this.callers.length;
    const latest = this.callers[turn - 1];
    // Never answer a new or ambiguous request with the previous offer.
    if (this.checked && turn > this.checked.turn && (!agrees(words(latest)) || /[?？]/.test(latest))) {
      this.checked = undefined;
    }
    // This path has no write capability. Never infer an input from model
    // text, an earlier caller turn, an existing offer or a failed attempt.
    if (!this.pending && !this.checked && !this.finished && turn > this.attemptedTurn) {
      const input = this.requestedTime?.(latest, this.heardAt);
      if (input) return { id: 'call_check_' + turn, name: this.check.name, input };
    }
    return this.guard(text);
  }

  // Only the service can announce a status, including in a goodbye.
  guard(line: string): string {
    if (impliesOffer(line)) {
      if (this.finished === 'booked') return 'Your ' + this.item + ' is booked.';
      if (this.finished === 'unknown') return 'Please check with the team before booking again.';
      if (this.checked) return this.checked.offer;
      return this.askSlot;
    }
    return line;
  }

  tools(live: Live): SessionTool[] {
    return [
      { spec: this.check, run: (input, signal) => this.request(live, input, false, signal) },
      { spec: this.book, run: (input, signal) => this.request(live, input, true, signal) },
    ];
  }

  private answer(status: string, reply: string, slot?: Slot): string {
    this.reply = { text: reply, slot };
    return JSON.stringify({ status, ...slot });
  }

  private async request(live: Live, input: Input, book: boolean, signal?: AbortSignal): Promise<string> {
    // Models can emit multiple tool calls together. Never overwrite the first
    // result or write on the turn that asked for availability.
    if (signal?.aborted || this.pending) return JSON.stringify({ status: 'invalid' });
    this.attemptedTurn = this.callers.length;
    if (this.finished === 'booked') return this.answer('booked', 'Your ' + this.item + ' is already booked. Please contact the team for changes.');
    if (this.finished) return this.answer('unknown', 'Please check with the team before booking again.');
    const latest = this.callers.at(-1) ?? '';
    const slot = this.slot(input);
    if (/\b(?:cancel|never mind|forget it|don t book|do not book|please stop)\b/.test(words(latest)) || /^no(?: thanks| thank you)?$/.test(words(latest))) {
      this.checked = undefined;
      return this.answer('invalid', 'All right, I won’t book that ' + this.item + '.');
    }
    if (!this.wantsService(this.callers.join(' ')) || !slot) {
      this.checked = undefined;
      return this.answer('invalid', this.askSlot);
    }

    // A first or changed slot always gets a read, even when the model called the write tool.
    let write: Input | undefined;
    if (book && this.checked && matches(this.checked.slot, slot)) {
      const callerName = plain(input.callerName);
      const details = this.booking(slot, input);
      if (!this.mentioned(callerName) || !details) {
        this.checked.needsReadback = true;
        return this.answer('invalid', this.askDetails);
      }
      // A yes after a question about missing details is not consent to a slot.
      const responses = this.callers.slice(this.checked.turn);
      if (this.checked.needsReadback || !responses.length || responses.some((text) => !agrees(words(text)) || /[?？]/.test(text) || sensitive.test(text))) {
        this.checked.needsReadback = false;
        this.checked.turn = this.callers.length;
        return this.answer('invalid', this.checked.offer, slot);
      }
      // Consent always comes from the caller, never the model's paraphrase.
      write = { ...details, callerName, date: slot.date, time: slot.time, agreementPhrase: latest };
    } else if (book && (agrees(words(latest)) || !(this.wantsService(latest) || /\b(?:\d+|monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow)\b/i.test(latest)))) {
      return this.answer('invalid', this.askSlot);
    }
    this.checked = undefined;
    this.busy = true;
    try {
      const { desktop, callId } = live();
      if (callId !== this.callId) throw new Error('call changed');
      const response = write
        ? await desktop.callTool(callId, 'request_appointment', write, signal)
        : await desktop.callTool(callId, 'lookup_business_data', this.lookup(slot), signal);
      if (live().callId !== this.callId || signal?.aborted) throw new Error('call changed');
      const status = (response.output as { status?: unknown } | null)?.status;
      if (response.ok && matches(response.output, slot)) {
        if (!write && status === 'available') {
          const offer = this.offer(slot, input);
          this.checked = { slot, turn: this.callers.length, offer };
          return this.answer(status, offer, slot);
        }
        if (write && status === 'booked') {
          this.finished = status;
          return this.answer(status, this.confirmation(slot), slot);
        }
        if (status === 'unavailable') return this.answer(status, this.unavailable(), slot);
      }
      if (status === 'disabled' || status === 'invalid') return this.answer(status, 'I couldn’t arrange that ' + this.item + '. Please check with the team.', slot);
    } catch {
      // Transport errors include lost acknowledgement of a completed write.
      if (signal?.aborted) {
        if (write) this.finished = 'unknown';
        return JSON.stringify({ status: 'unknown' });
      }
    } finally {
      this.busy = false;
    }
    if (write) this.finished = 'unknown';
    return this.answer('unknown', write ? 'I couldn’t verify whether that went through. Please check with the team before booking again.' : 'I couldn’t check the schedule. Please check with the team.', slot);
  }
}
