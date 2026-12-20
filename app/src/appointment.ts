import { callerFields, hasBookingDesk, LiveBookingCall, plain, readSlot, sensitive, slotFrom, timeFields, type Input, type Slot } from './liveBooking';

type Service = Readonly<{ service: string; minutes: number; resource?: 'room' | 'hire' }>;

const spoken = (value: string) => value.toLowerCase().replace(/&/g, ' and ')
  .replace(/\b([ap])\.?\s*m\.?\b/g, '$1m').replace(/[^\p{L}\p{N}:]+/gu, ' ').trim();
const hours = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];

// ASR may choose digits or an American spelling for the same spoken name.
// Only compare these forms. Always send and read back the owner's original label.
function resourceWords(value: string) {
  return spoken(value).replace(/\bharbour\b/g, 'harbor').split(' ')
    .filter(w => !['a', 'an', 'the'].includes(w))
    .map(w => hours.includes(w) ? String(hours.indexOf(w) + 1) : w).join(' ');
}

export function appointmentService(brief = ''): Service | undefined {
  if (!hasBookingDesk(brief, 'Appointments')) return;
  const lines = brief.split(/\r?\n/).filter((line) => line.startsWith('[Appointment service:'));
  if (lines.length !== 1) return;
  const match = /^\[Appointment service: ([^\[\]|\p{Cc}]{2,64}) \| ([1-9]\d{1,2})\]$/u.exec(lines[0]);
  if (!match || match[1].trim() !== match[1] || Number(match[2]) > 240) return;
  const base = { service: match[1], minutes: Number(match[2]) };
  const markers = brief.split(/\r?\n/).filter(line => line.startsWith('[Appointment resource'));
  if (!markers.length) return base;
  const binding = /^\[Appointment resource: (room|hire) \| ([a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}) \| ([\w.:-]{1,96}) \| [\w.:-]{1,96} \| [\w.:-]{1,96}\]$/.exec(markers[0]);
  if (markers.length !== 1 || !binding || binding[3] === '-' || !brief.split(/\r?\n/).includes('[Appointment app: ' + binding[2] + ']')) return;
  return { ...base, resource: binding[1] === 'hire' ? 'hire' : 'room' };
}

/** The service and its duration belong to the desk. The model supplies neither. */
export class AppointmentCall extends LiveBookingCall {
  readonly instructions: string;
  protected readonly item = 'appointment';
  protected readonly askSlot: string;
  protected readonly askDetails: string;

  constructor(callId: string, private readonly config: Service) {
    super(callId);
    this.askSlot = config.resource ? 'I can reserve ' + config.service + (config.resource === 'hire'
      ? ' for one day. Please say the equipment name, pickup day and time.' : '. Please say the room name, day and start time.')
      : 'What day and start time would you like for your appointment?';
    this.askDetails = 'What name would you like me to use for your ' + (config.resource ? 'reservation?' : 'appointment?');
    const scope = config.resource === 'hire'
      ? 'Reserve one ' + config.service + ' for a single calendar day. The start time and ' + config.minutes + ' minutes are the pickup window. Ask when the caller can collect it. Never promise delivery, other items or additional days.'
      : config.resource === 'room'
        ? 'Reserve exactly ' + config.service + ' for ' + config.minutes + ' minutes. Never guarantee extra equipment, services, capacity or staff.'
        : 'You arrange one appointment per call. The desk offers ' + config.service + ' appointments lasting ' + config.minutes + ' minutes. An appointment reserves time only. Never promise a hire, equipment, stock, staff, collection, delivery, payment or completion of work.';
    this.instructions = [
      scope,
      'Use the appointment tools for this booking. Refer changes, cancellations, charges or any different request to staff.',
      'Ask for the caller’s name, day and local start time. Use the date in the call note for relative days. Never request payment or access codes.',
      'When the caller wants an appointment and you know the date and time, call check_appointment immediately. The service speaks the result and asks for confirmation.',
      'After the caller clearly agrees to the available appointment, call book_appointment immediately with the exact checked date and time, their stated name and their actual words of agreement. Check again if the time changes.',
      'Only the service can confirm a booking. Never guess availability or retry uncertain bookings. Use tool calls alone, never speak their names or arguments. Use end_call when the caller is done.',
    ].join(' ');
  }

  protected readonly check = {
    name: 'check_appointment',
    description: 'Check one appointment time in the live schedule and ask the caller to confirm. Reserves nothing.',
    parameters: { type: 'object', required: ['date', 'time'], properties: timeFields },
  };
  protected readonly book = {
    name: 'book_appointment',
    description: 'Book the appointment after the caller agrees to the checked slot. Reads the actual outcome to the caller.',
    parameters: {
      type: 'object', required: ['date', 'time', 'callerName', 'agreementPhrase'],
      properties: {
        ...timeFields, ...callerFields,
        notes: { type: 'string', description: 'Optional. Quote only details the caller gave verbatim. No payment or access codes.' },
      },
    },
  };

  protected wantsService(text: string): boolean {
    if (this.config.resource) {
      const name = resourceWords(this.config.service);
      return !!name && (' ' + resourceWords(text) + ' ').includes(' ' + name + ' ') && /\b(?:book(?:ing)?|hire|rent|reserv(?:e|ation)|available|availability|pick ?up|collect|use)\b/i.test(text);
    }
    return /\b(?:book(?:ing)?|schedul(?:e|ing)|appointment|availability|available|slot|visit|consultation|meet(?:ing)?)\b/i.test(text) ||
      text.toLowerCase().includes(this.config.service.toLowerCase());
  }

  // Narrow recovery for a verbal offer with no tool call. Require a single
  // positive request, the exact configured service and a fully specified clock
  // on the next local day. Extra dates, times and alternatives fail the match.
  protected requestedTime(caller: string, heardAt: Date): Input | undefined {
    const request = /^(?:hello |hi )?(?:(?:my name is|this is|i am|i m) \p{L}+(?: \p{L}+)?(?: and)? )?(?:(?:i (?:would like|want|need) to|i d like to|can i|could i|can you|could you) )?(?:please )?(?:book|reserve|hire|rent|schedule|check availability for) (?:a |an |the )?(.+?) (?:for )?tomorrow (?:at )?(.+?)(?: please)?$/u.exec(spoken(caller));
    if (!request) return;
    const label = this.config.resource ? resourceWords(this.config.service) : spoken(this.config.service);
    const wanted = this.config.resource ? resourceWords(request[1]) : request[1];
    if (!label || (wanted !== label && wanted !== label + ' appointment')) return;
    const clock = /^(0?[1-9]|1[0-2]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?::([0-5]\d)| (fifteen|thirty|forty five)| o clock)? ?(am|pm|in the morning|in the afternoon|in the evening)$/.exec(request[2]);
    if (!clock) return;
    const hour = Number(clock[1]) || hours.indexOf(clock[1]) + 1;
    const period = clock[4];
    if (hour === 12 && period.startsWith('in the')) return;
    const localHour = hour % 12 + (period === 'am' || period === 'in the morning' ? 0 : 12);
    const minute = clock[2] ?? (clock[3] === 'fifteen' ? '15' : clock[3] === 'thirty' ? '30' : clock[3] === 'forty five' ? '45' : '00');
    const tomorrow = new Date(heardAt);
    tomorrow.setDate(tomorrow.getDate() + 1);
    const pad = (n: number) => String(n).padStart(2, '0');
    const date = tomorrow.getFullYear() + '-' + pad(tomorrow.getMonth() + 1) + '-' + pad(tomorrow.getDate());
    return { date, time: pad(localHour) + ':' + minute };
  }

  protected slot(input: Input): Slot | undefined {
    return slotFrom(input, this.config.minutes, this.config.service);
  }

  protected offer(slot: Slot): string {
    if (this.config.resource === 'hire') return 'One ' + this.config.service + ' is available for a single day. Pickup is ' + readSlot(slot) + '. Would you like me to reserve it?';
    if (this.config.resource === 'room') return this.config.service + ' is available on ' + readSlot(slot) + '. Would you like me to reserve it?';
    return readSlot(slot) + ' is available for your ' + this.config.service + ' appointment. Would you like me to book that appointment?';
  }

  protected override confirmation(slot: Slot): string {
    if (this.config.resource === 'hire') return 'One ' + this.config.service + ' is reserved for a single day. Your pickup window is ' + readSlot(slot) + '.';
    if (this.config.resource === 'room') return this.config.service + ' is reserved for ' + readSlot(slot) + '.';
    return super.confirmation(slot);
  }

  protected override unavailable(): string {
    return this.config.resource === 'hire' ? 'I can’t reserve that pickup. What other day and time would suit?' : super.unavailable();
  }

  protected lookup(slot: Slot): Input {
    return { question: 'Appointment availability', appointment: slot };
  }

  protected booking(slot: Slot, input: Input): Input | undefined {
    const name = plain(input.callerName);
    if (!/^\p{L}[\p{L}\p{M} .’'-]*$/u.test(name) || /^(unknown|caller|anonymous|yes|no|please|name|me|myself)$/i.test(name)) return;
    // Include only a direct quote of the caller. An optional model summary
    // or a note copied from the brief must not reach the business's records.
    const requested = plain(input.notes);
    let notes = '';
    if (requested && requested.length <= 500 && !sensitive.test(requested)) {
      for (const line of this.callers) {
        const quote = plain(line);
        const start = quote.toLowerCase().indexOf(requested.toLowerCase());
        if (start >= 0) {
          notes = quote.slice(start, start + requested.length);
          break;
        }
      }
    }
    return { service: this.config.service, appointment: { minutes: slot.minutes, notes } };
  }

  override guard(line: string): string {
    if (this.config.resource) {
      if (/\b(?:paid|payment received|no charge|delivery confirmed|shipped|dispatched|ready for collection)\b/i.test(line)) return 'Please check those arrangements with the team.';
      return super.guard(line);
    }
    // Even when the calendar write succeeded, no other resource was reserved.
    if (/\b(?:hire|rent(?:al|ed)?|asset|stock|equipment|vehicle|van|car|truck|collection|pick[ -]?up|deliver(?:y|ed)?|dispatch(?:ed)?|payment|ship(?:ped|ping)?|reserved for you|ready for you|on its way)\b/i.test(line)
      && !/^(?:what|which|when|could you|may I|can I)\b[^.?!]*\?$/i.test(line)) {
      return 'I can only arrange an appointment. The team can help with other arrangements.';
    }
    return super.guard(line);
  }
}
