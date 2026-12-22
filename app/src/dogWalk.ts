import { callerFields, hasBookingDesk, LiveBookingCall, plain, readSlot, sensitive, slotFrom, timeFields, type Input, type Slot } from './liveBooking';

export function liveWalkBrief(brief = ''): boolean {
  return hasBookingDesk(brief, 'Dog Walking');
}

export const WALK_INSTRUCTIONS = [
  'You are the Dog Walking receptionist. Only use check_dog_walk or book_dog_walk for a walk the caller wants. Use end_call when done.',
  'Collect their name, dog’s name, suburb, day, local start time, duration (30, 45 or 60 minutes) and any handling needs. Never ask for access codes or payment.',
  'As soon as you have the requested date, time and duration call check_dog_walk. Use the date in the call note for relative days. Use a tool call alone, never write tool names or arguments as speech.',
  'The service says the result and reads the time back to the caller. Wait for a clear yes after an available result. Then call book_dog_walk immediately for that exact slot with the caller’s words of agreement and details. Check again if the slot changes.',
  'Never guess availability or say a walk is booked yourself. Only a booked result confirms a walk. Never retry an uncertain booking.',
].join(' ');

const slotFields = { ...timeFields, minutes: { type: 'integer', enum: [30, 45, 60] } };
const dogName = { type: 'string', description: 'Dog’s name as spoken by the caller' };

export class DogWalkCall extends LiveBookingCall {
  readonly instructions = WALK_INSTRUCTIONS;
  protected readonly item = 'walk';
  protected readonly askSlot = 'What day, start time and length of walk would you like?';
  protected readonly askDetails = 'Could I have your name, your dog’s name, suburb and any handling needs, without access codes?';

  protected readonly check = {
    name: 'check_dog_walk',
    description: 'Check one requested walk in the Dog Walking app. Reads the result to the caller. No reservation.',
    parameters: { type: 'object', required: ['date', 'time', 'minutes'], properties: { ...slotFields, dogName } },
  };
  protected readonly book = {
    name: 'book_dog_walk',
    description: 'Book the checked walk after the caller agrees to the readback. Reads the actual result to the caller.',
    parameters: {
      type: 'object', required: ['date', 'time', 'minutes', 'callerName', 'dogName', 'suburb', 'agreementPhrase'],
      properties: {
        ...slotFields, ...callerFields, dogName,
        suburb: { type: 'string' },
        notes: { type: 'string', description: 'Handling needs only, no payment information or codes' },
      },
    },
  };

  protected wantsService(text: string): boolean {
    return /\b(?:walks?|walking|dogs?|book(?:ing)?|available|availability|slot|appointment)\b/i.test(text);
  }

  protected slot(input: Input): Slot | undefined {
    const minutes = typeof input.minutes === 'number' ? input.minutes : Number(plain(input.minutes));
    return [30, 45, 60].includes(minutes) ? slotFrom(input, minutes) : undefined;
  }

  protected offer(slot: Slot, input: Input): string {
    const name = plain(input.dogName);
    const dog = this.mentioned(name) && /^[\p{L} ’'-]{1,45}$/u.test(name) ? ' for ' + name : '';
    return readSlot(slot) + ' is available. Would you like me to book that walk' + dog + '?';
  }

  protected lookup(slot: Slot): Input {
    return { question: 'Dog walk availability', dogWalk: slot };
  }

  protected booking(slot: Slot, input: Input): Input | undefined {
    const dogName = plain(input.dogName);
    const suburb = plain(input.suburb);
    const notes = plain(input.notes);
    if (!this.mentioned(dogName) || !this.mentioned(suburb) || sensitive.test(notes) || notes.length > 500) return;
    return { service: 'Dog walking', dogWalk: { dogName, suburb, minutes: slot.minutes, notes } };
  }
}
