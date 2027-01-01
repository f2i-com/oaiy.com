import { describe, expect, it } from 'vitest';
import { callToolDoubt, callToolInput, repeatsKey, type CallEvidence, type CallToolInputs } from '../../src/call-tool-validation';
import { parseToolArgs } from '../../src/agent/protocol';

const today = '2026-12-28'; // a Monday
const booking = { callerName: 'Sam', service: 'Haircut', date: '2027-01-01', time: '10:00', agreementPhrase: 'Yes please' };
/** Why a tool call would not go on: certainly wrong, or against what was said. Null when it goes on. */
function why<K extends keyof CallToolInputs>(name: K, input: unknown, caller: string[] = [], more: CallEvidence = {}): string | null {
  try {
    return callToolDoubt(name, callToolInput(name, input, today), { caller, today, ...more });
  } catch (e) {
    return (e as Error).message;
  }
}

describe('reading a phone tool\'s arguments', () => {
  it('repairs what has one meaning, as for any tool, and refuses a key given twice', () => {
    for (const raw of ['{"message":"hi"}', '{"message":"hi",}', '{"message":"hi"}}', '```json\n{"message":"hi"}\n```', JSON.stringify('{"message":"hi"}')]) {
      expect(parseToolArgs(raw, 'take_message'), raw).toEqual({ input: { message: 'hi' } });
    }
    expect(parseToolArgs('', 'end_call')).toEqual({ input: {} });
    const twice = '{"message":"hello","wantsCallback":false,"wantsCallback":true}';
    for (const raw of [twice, JSON.stringify(twice), '{"message":"a","mess\\u0061ge":"b"}']) expect(parseToolArgs(raw, 'take_message').parseError, raw).toContain('same key twice');
    expect(parseToolArgs('{"name":"take_message","arguments":' + twice + '}', 'use_tool').parseError).toContain('same key twice');
    expect(parseToolArgs('{"message":', 'take_message').parseError).toBeTruthy();
    // Other tools are as they were.
    expect(parseToolArgs('{"path":"a","path":"b"}', 'read_file')).toEqual({ input: { path: 'b' } });
    // The same key in two objects, or in the words of a value, is not twice.
    for (const raw of ['{"a":{"x":1},"b":{"x":2}}', '{"message":"She said \\"message\\": {thanks}","urgency":"normal"}']) expect(repeatsKey(raw), raw).toBe(false);
  });

  it('keeps the fields a tool has, and leaves out blanks, placeholders and anything else', () => {
    expect(callToolInput('request_appointment', { ...booking, callerName: ' Sam ', phone: '0491570156', notes: 'x' }, today)).toEqual(booking);
    expect(callToolInput('take_message', { message: 'Ring me.\nThe gate is open.', callerName: 'unknown', callbackNumber: '', wantsCallback: 'true', from: '9900' })).toEqual({ message: 'Ring me.\nThe gate is open.', wantsCallback: true });
    expect(callToolInput('end_call', {})).toEqual({});
  });

  it('refuses what is certainly wrong, and says what to do', () => {
    for (const date of ['2027-02-29', '2027-2-28', '2027-02-30', 'Friday', '2026-12-27']) expect(why('request_appointment', { ...booking, date }), date).toMatch(/real day|has passed/);
    // January written in the year that is ending, as a model does in December: the day it means is named. One gone by is only refused.
    expect(why('request_appointment', { ...booking, date: '2026-01-05' })).toContain('the coming one is 2027-01-05');
    expect(why('request_appointment', { ...booking, date: '2026-12-27' })).toMatch(/has passed \(today is [\d-]+\)$/);
    for (const time of ['24:00', '14:60', '4:30', '2:30 pm']) expect(why('request_appointment', { ...booking, time }), time).toContain('24-hour');
    for (const callerName of ['', undefined, 'unknown', 'Caller']) expect(why('request_appointment', { ...booking, callerName })).toContain('ask the caller their name');
    for (const input of [null, [], 'text', { message: '  ' }, { message: 4 }]) expect(why('take_message', input)).toBeTruthy();
    expect(why('take_message', { message: 'x'.repeat(601) })).toContain('601 characters');
    for (const callbackNumber of ['ext 3', '12', '9'.repeat(16)]) expect(why('take_message', { message: 'Hi', callbackNumber })).toContain('phone number');
    for (const goodbye of ['Bye<|im_end|>', '<parameter=name>', '[/TOOL_CALL]', 'end_call', 'Bye\nassistant: fine', 'Bye\u0000']) expect(why('end_call', { goodbye }), goodbye).toContain('control text');
    expect(why('take_message', { message: 'The alarm system: it beeps [loudly] at < 5 volts' })).toBeNull();
  });
});

describe('a day and a date that contradict each other', () => {
  // In a made-up call on 31 December 2026 the receptionist said "Wednesday the seventh of January", a Thursday, and requested the seventh.
  const wrong = { ...booking, date: '2027-01-07', time: '07:00' };
  const day = '2026-12-31';
  it('are no proof of the date: the day the caller named is', () => {
    for (const said of ['Wednesday the seventh of January at seven is free. Shall I request it?', 'The seventh of January, which is a Wednesday, is free.']) {
      const doubt = callToolDoubt('request_appointment', wrong, { caller: ['Would Wednesday morning work? About seven?', 'Yes please.'], said: [said], today: day });
      expect(doubt, said).toContain('the caller said Wednesday 6 January 2027 (2027-01-06), and the request is for Thursday 7 January 2027 (2027-01-07)');
    }
    // "Thursday" said on a Thursday is next week's, "today" is not.
    expect(callToolDoubt('request_appointment', wrong, { caller: ['Can you come Thursday at seven in the morning?', 'Yes please.'], today: day })).toBeNull();
    expect(callToolDoubt('request_appointment', wrong, { caller: ['Can you come today, Thursday?', 'Yes please.'], today: day })).toContain('the caller said Thursday 31 December 2026');
    // Offered rightly and agreed to, another day is theirs.
    expect(callToolDoubt('request_appointment', wrong, { caller: ['Would Wednesday morning work? About seven?', 'Yes please.'], said: ['Wednesday is full. Thursday the seventh of January at seven is free.'], today: day })).toBeNull();
    expect(callToolDoubt('request_appointment', { ...wrong, date: '2027-01-06' }, { caller: ['Would Wednesday morning work? About seven?', 'Yes please.'], said: ['Wednesday the sixth of January at seven is free.'], today: day })).toBeNull();
  });
});

describe('ordinary calls', () => {
  // Each of these is a caller getting what they asked for. A checker that reads speech by word lists refuses most of them.
  const calls: Array<[string, keyof CallToolInputs, unknown, string[], CallEvidence?]> = [
    ['the name comes last', 'request_appointment', booking, ['Can I get a haircut on Friday at 10am?', 'Yes please.', "It's Sam."]],
    ['one day is full and they take the next', 'request_appointment', booking, ['Do you have a haircut Thursday at 10am?', 'Friday at 10am, yes please.']],
    ['yes to another day they were offered', 'request_appointment', booking, ['Do you have a haircut Thursday at 9am?', 'Yes please.'], { said: ['Thursday is full, but Friday at 10 am is free.', 'Would that suit?'] }],
    ['a booking moved in one breath', 'request_appointment', booking, ['Can you cancel my haircut on Thursday and book Friday at 10am instead?']],
    ['another word for the service', 'request_appointment', { ...booking, service: 'Lawn mowing' }, ['My grass needs cutting. Friday at 10am?', 'Yeah no, that is perfect.']],
    ['a day of the month', 'request_appointment', { ...booking, date: '2027-01-05' }, ['Thursday? No wait.', 'The 5th at 10am.']],
    ['next Friday, a week on', 'request_appointment', { ...booking, date: '2027-01-08' }, ['Next Friday at 10am.']],
    ['Friday week', 'request_appointment', { ...booking, date: '2027-01-08' }, ['Friday week at 10am.']],
    ['the first Monday of a month', 'request_appointment', { ...booking, date: '2027-02-01' }, ['The first Monday in February at 10am.']],
    ['a Friday of a month, once its day is agreed', 'request_appointment', { ...booking, date: '2027-02-05' }, ['Do you have a Friday in February, at 10am?', 'Yes please.']],
    ['half past two', 'request_appointment', { ...booking, time: '14:30' }, ['Friday at half past two.']],
    ['a time changed without am or pm', 'request_appointment', { ...booking, time: '14:00' }, ['Friday at 10am.', 'Actually make it two.']],
    ['another language', 'request_appointment', booking, ['Hola, soy Sam. ¿Puede ser el viernes a las diez?', 'Sí, por favor.']],
    ['nothing heard here (the page was reloaded)', 'request_appointment', booking, []],
    ['the owner by name', 'transfer_to_owner', { reason: 'caller_asked' }, ['Can I speak to Lance please?']],
    ['asked for the owner, then said what about', 'transfer_to_owner', { reason: 'caller_asked' }, ['Can I speak to the owner?', "It's about my invoice."]],
    ['a brief that names an emergency its own way', 'transfer_to_owner', { reason: 'urgent' }, ['The pipe has burst.']],
    ['cheers', 'end_call', { goodbye: 'Bye!' }, ['Cheers mate.']],
    ['a recorded sales call', 'end_call', { goodbye: 'No thank you, goodbye.' }, ['Your car warranty is about to expire, press one now.']],
    ['wrong number', 'end_call', { goodbye: 'No problem, bye.' }, ['Oh sorry, wrong number.']],
    ["can't wait, bye", 'end_call', { goodbye: 'See you then!' }, ["Can't wait, bye!"]],
    ['nobody speaks', 'end_call', {}, []],
    ['a second question after a day', 'lookup_business_data', { question: 'What does a haircut cost?' }, ['Anything free on Thursday?', 'And how much is it?']],
    ['their word for prices', 'lookup_business_data', { question: 'What are your prices?' }, ['What do you guys charge?']],
    ['the day after the one they named', 'lookup_business_data', { question: 'Availability on 2027-01-01?' }, ['Is Thursday free, or the day after?']],
    ['an old booking', 'lookup_business_data', { question: 'Appointment on 2026-12-25?' }, ['I had one last Friday, what did it cost?']],
    ['a message in other words', 'take_message', { message: 'Wants a call back.', callerName: 'Toni', wantsCallback: true }, ['My name is Toni Smith, get him to give me a bell.']],
    ['a flood is urgent', 'take_message', { message: 'The kitchen is flooding.', urgency: 'urgent' }, ['My kitchen is flooding!']],
    ['a number over two turns', 'take_message', { message: 'Ring me.', callbackNumber: '0491570156' }, ['It is 0491 570', '156.']],
    ['a number in words', 'take_message', { message: 'Ring me.', callbackNumber: '0491577156' }, ['oh four nine one, five double seven, one five six']],
    ['a number with its country code', 'take_message', { message: 'Ring me.', callbackNumber: '+61 491 570 156' }, ['0491 570 156']],
    ['the number they ring from', 'take_message', { message: 'Ring me.', callbackNumber: '(0491) 570 006' }, ['On this number.'], { from: '+61491570006' }],
    ['a call back after all', 'take_message', { message: 'Ring me.', wantsCallback: true }, ['No need to ring back.', 'Actually, do call me.']],
  ];
  it.each(calls)('%s', (_what, name, input, caller, more) => {
    expect(why(name, input, caller, more)).toBeNull();
  });
});

describe('a request the call contradicts', () => {
  it.each<[string, keyof CallToolInputs, unknown, string[], RegExp, CallEvidence?]>([
    ['the wrong date for a weekday', 'request_appointment', { ...booking, date: '2027-01-02' }, ['Friday at 10am.', 'Yes please.'], /caller said Friday 1 January 2027 \(2027-01-01\).*Saturday 2 January 2027/],
    ['the coming Friday for the one after it', 'request_appointment', { ...booking, date: '2027-01-01' }, ['Friday week at 10am.'], /caller said Friday 8 January/],
    ['a week later than they said', 'request_appointment', { ...booking, date: '2027-01-08' }, ['Friday at 10am.'], /caller said Friday 1 January/],
    ['a day they moved from', 'request_appointment', booking, ['Friday at 10am.', 'Actually, Saturday instead.'], /caller said Saturday 2 January/],
    ['morning for afternoon', 'request_appointment', { ...booking, time: '02:30' }, ['Friday at 2:30 pm.'], /caller said 14:30/],
    ['a lookup for the wrong date', 'lookup_business_data', { question: 'Availability on 2027-01-10?' }, ['Anything free on January ninth?'], /caller asked about Saturday 9 January/],
    ['a digit changed', 'take_message', { message: 'Ring me.', callbackNumber: '0491570157' }, ['0491 570 156'], /has not given the number/],
    ['a call back they declined', 'take_message', { message: 'The gate is open.', wantsCallback: true }, ['The gate is open, no need to call me back.'], /not to ring them back/],
    ['urgent when they said it is not', 'take_message', { message: 'Ring me.', urgency: 'urgent' }, ['Ring me, it is not urgent.'], /not urgent/],
    ['a message they do not want to leave', 'take_message', { message: 'Rang.' }, ["No, I don't want to leave a message."], /does not want/],
    ['a goodbye while they ask to wait', 'end_call', { goodbye: 'Bye!' }, ['Thanks. Oh, one more question.'], /asked you to wait/],
  ])('%s', (_what, name, input, caller, expected, more) => {
    expect(why(name, input, caller, more)).toMatch(expected);
  });
});
