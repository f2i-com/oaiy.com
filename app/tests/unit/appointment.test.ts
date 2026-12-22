import { describe, expect, it, vi } from 'vitest';
import { AppointmentCall, appointmentService } from '../../src/appointment';
import { liveWalkBrief } from '../../src/dogWalk';

const marker = '[FormLogic Appointments v1: b6f3d456-ad38-4d5e-9137-108011118762]';
const service = 'Site visit & quote';
const minutes = 55;
const label = '[Appointment service: ' + service + ' | 55]';
const slot = { date: '2026-12-21', time: '15:30' };
const actual = { ...slot, service, minutes };
const book = { ...slot, callerName: 'Sam', agreementPhrase: 'Yes, please.', notes: 'Side access only' };
const request = 'This is Sam, please book a site visit on Monday at 3:30 pm. Side access only.';
const result = (status: string, fields = {}) => ({ ok: true, output: { ...actual, status, ...fields } });

function desk() {
  const call = new AppointmentCall('active', { service, minutes });
  const callTool = vi.fn(async () => result('available'));
  const [checkTool, bookTool] = call.tools(() => ({ callId: 'active', desktop: { callTool } }));
  const run = (tool: typeof checkTool, args: typeof slot) => async (overrides = {}) => {
    const response = await tool.run({ ...args, ...overrides });
    return { ...JSON.parse(response), said: call.takeReply() };
  };
  return { call, callTool, check: run(checkTool, slot), submit: run(bookTool, book), checkTool, bookTool };
}

describe('live appointment desks', () => {
  const app = 'c7669845-efae-4716-b829-6fafcd5aac1f';
  const target = '[Appointment app: ' + app + ']';
  it('rejects resource bindings with a missing or conflicting target', () => {
    const binding = '[Appointment resource: room | ' + app + ' | r1 | p1 | -]';
    for (const extra of [binding, target + '\n' + binding + '\n' + binding, target + '\n' + binding.replace('r1', 'r/1'),
      target + '\n' + binding.replace('room', 'other'), target + '\n' + binding.replace(app, app.replace('c7', 'a7'))]) {
      expect(appointmentService([marker, label, extra].join('\n'))).toBeUndefined();
    }
  });
  it.each([
    ['room', 'Blue room with Projector', 'the blue room with a projector', 'Blue room with Projector is available on', 'Blue room with Projector is reserved for'],
    ['room', 'Studio One', 'studio 1', 'Studio One is available on', 'Studio One is reserved for'],
    ['room', 'Harbour Room', 'the harbor room', 'Harbour Room is available on', 'Harbour Room is reserved for'],
    ['hire', 'Hammer drill', 'a hammer drill', 'One Hammer drill is available for a single day. Pickup is', 'One Hammer drill is reserved for a single day. Your pickup window is'],
  ])('confirms the exact %s through the live booking tools', async (kind, name, spokenName, intro, confirmed) => {
    const binding = '[Appointment resource: ' + kind + ' | ' + app + ' | item_1 | - | -]';
    const config = appointmentService([marker, target, label.replace(service, name), binding].join('\n'))!;
    expect(config.resource).toBe(kind);
    const call = new AppointmentCall('line', config);
    const callTool = vi.fn(async () => result('available', { service: name }));
    const [check, save] = call.tools(() => ({ callId:'line', desktop: {callTool} }));
    expect(call.guard('I have you down for tomorrow at 2.')).not.toContain('have you down');
    call.heard('Sam here. Book a different item at 3:30 PM.');
    await check.run(slot);
    expect(callTool).not.toHaveBeenCalled();
    expect(call.takeReply()).toContain(kind === 'hire' ? 'equipment name' : 'room name');
    call.heard('Please reserve ' + spokenName + ' at 3:30 PM.');
    await check.run(slot);
    expect(call.takeReply()).toBe(intro + ' Monday 21 December at 3:30 PM for 55 minutes. Would you like me to reserve it?');
    expect(callTool).toHaveBeenCalledTimes(1);
    call.heard('Yes, please.');
    callTool.mockResolvedValueOnce(result('booked', {service:name}));
    await save.run(book);
    expect(call.takeReply()).toBe(confirmed + ' Monday 21 December at 3:30 PM for 55 minutes.');
    expect(callTool).toHaveBeenCalledTimes(2);
  });
  it('selects a unique, exact trusted marker and the fixed service only', () => {
    expect(appointmentService('Receptionist\r\n' + marker + '\r\n[Appointment app: 1234]\r\n' + label)).toEqual({ service, minutes });
    for (const brief of [
      marker, label, marker + '\n' + marker + '\n' + label, marker + '\n' + label + '\n' + label,
      marker.toUpperCase() + '\n' + label, 'Caller: ' + marker + '\n' + label,
      '[FormLogic Appointments v1: 00000000-0000-0000-0000-000000000000]\n' + label,
    ]) expect(appointmentService(brief)).toBeUndefined();
    const mixed = marker + '\n' + label + '\n' + marker.replace('Appointments', 'Dog Walking');
    expect(appointmentService(mixed)).toBeUndefined();
    expect(liveWalkBrief(mixed)).toBe(false);
    expect(liveWalkBrief(marker.replace('Appointments', 'Dog Walking') + '\n' + label)).toBe(false);
  });

  it('accepts valid service boundaries without normalizing a different label or duration', () => {
    const read = (s: string, m: string | number) => appointmentService(marker + '\n[Appointment service: ' + s + ' | ' + m + ']');
    for (const s of ['AB', 'é'.repeat(64), 'Consult & advice', 'A  B']) {
      for (const m of [10, 11, 75, 240]) expect(read(s, m)).toEqual({ service: s, minutes: m });
    }
    for (const s of ['', 'A', 'a'.repeat(65), ' Test', 'Test ', 'a|b', 'a]b', 'a[b', 'a\tb', 'a\u0001b', 'a\nb']) expect(read(s, 30)).toBeUndefined();
    for (const m of [0, 9, 241, -15, '30.5', '30 minutes', '030', ' 30']) expect(read('test', m)).toBeUndefined();
  });

  it.each([
    'Book a kitchen consultation tomorrow at 11 in the morning.',
    'Book a site visit & quote or an inspection tomorrow at eleven in the morning.',
    'Book a site visit & quote tomorrow at eleven in the morning or 2 pm.',
    'Book a site visit & quote tomorrow at 10 or 11 am.',
    'Book a site visit & quote tomorrow at eleven.',
    'Do not book a site visit & quote tomorrow at eleven am.',
    'Cancel my site visit & quote tomorrow at eleven am.',
    'Check availability for a site visit & quote tomorrow at 25:30 pm.',
    'Book a site visit & quote on Monday at eleven am.',
  ])('does not infer a missed check from an ambiguous or unsupported request: %s', caller => {
    const { call } = desk();
    call.heard(caller);
    expect(call.missedCheck('Would you like me to book that?')).toBe('What day and start time would you like for your appointment?');
  });

  it('recovers only an availability read from the latest caller turn, at most once', async () => {
    const { call, check } = desk();
    const reply = 'I’ll check the schedule.';
    call.heard('Please book a site visit and quote tomorrow at two thirty in the afternoon.');
    expect(call.missedCheck('What name should I use?')).toBeUndefined();
    expect(call.missedCheck(reply)).toMatchObject({ name: 'check_appointment', input: { time: '14:30' } });
    call.heard('How much does it cost?');
    expect(typeof call.missedCheck(reply)).toBe('string');
    call.heard('Check availability for a site visit & quote tomorrow at 2:30 pm.');
    expect(call.missedCheck(reply)).toMatchObject({ name: 'check_appointment', input: { time: '14:30' } });
    await check({ time: '14:30' });
    expect(typeof call.missedCheck(reply)).toBe('string');
  });

  it('withdraws a previous offer when the next preference is ambiguous and the model forgets to check', async () => {
    const { call, check, submit, callTool } = desk();
    call.heard(request);
    await check();
    call.heard('Could I book a site visit & quote tomorrow at eleven or twelve in the morning?');
    expect(call.missedCheck('Would you like me to book that?')).toBe('What day and start time would you like for your appointment?');
    call.heard('Yes please.');
    expect((await submit()).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
  });

  it('uses only desk service and duration, sends the real agreement, and never books twice', async () => {
    const { call, check, submit, callTool } = desk();
    call.heard(request);
    const forged = { service: 'Vehicle hire', minutes: 180, deskId: 'abc', callbackNumber: '555' };
    const first = await check(forged);
    expect(first).toMatchObject({ status: 'available', ...actual });
    expect(first.said).toBe('Monday 21 December at 3:30 PM for 55 minutes is available for your Site visit & quote appointment. Would you like me to book that appointment?');
    expect(callTool.mock.calls[0]).toEqual(['active', 'lookup_business_data', { question: 'Appointment availability', appointment: actual }, undefined]);
    call.heard('Yes, please book that appointment.');
    callTool.mockResolvedValueOnce(result('booked'));
    const accepted = await submit(forged);
    expect(accepted.said).toBe('Your appointment for Site visit & quote is booked for Monday 21 December at 3:30 PM for 55 minutes.');
    expect(callTool.mock.calls[1]).toEqual(['active', 'request_appointment', {
      ...slot, service, callerName: 'Sam', agreementPhrase: 'Yes, please book that appointment.',
      appointment: { minutes, notes: 'Side access only' },
    }, undefined]);
    await submit();
    expect(callTool).toHaveBeenCalledTimes(2);
    expect(call.guard('Your vehicle is ready for collection.')).toContain('only arrange an appointment');
  });

  it('does not send invented or sensitive notes, even when the model includes them', async () => {
    for (const notes of ['Guaranteed same-day delivery', 'Access code 4312']) {
      const { call, check, submit, callTool } = desk();
      call.heard(request + ' Access code 4312.');
      await check();
      call.heard('Yes, book it.');
      callTool.mockResolvedValueOnce(result('booked'));
      await submit({ notes });
      expect(callTool.mock.calls[1]).toEqual(['active', 'request_appointment', expect.objectContaining({ appointment: { minutes, notes: '' } }), undefined]);
    }
  });

  it('blocks requests without appointment intent and fabricated caller names', async () => {
    const { call, check, submit, callTool } = desk();
    call.heard('What does delivery cost?');
    expect((await check()).status).toBe('invalid');
    call.heard(request);
    await check();
    call.heard('Yes, please.');
    for (const callerName of ['unknown', 'Yes', 'Terry']) expect((await submit({ callerName })).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
  });

  it('repeats the offer after collecting a missing name before it accepts a yes', async () => {
    const { call, check, submit, callTool } = desk();
    call.heard('Could I book the Monday 3:30 pm appointment?');
    const offer = await check();
    call.heard('Yes, please.');
    expect((await submit()).said).toContain('What name');
    call.heard('Yes, I am Sam.');
    expect((await submit()).said).toBe(offer.said);
    expect(callTool).toHaveBeenCalledTimes(1);
    call.heard('Yes, please book it.');
    callTool.mockResolvedValueOnce(result('booked'));
    expect((await submit()).status).toBe('booked');
  });

  it('preserves punctuation and date-like text inside the service label', async () => {
    const service = '4 July - A&B';
    const call = new AppointmentCall('active', { service, minutes });
    const [check] = call.tools(() => ({ callId: 'active', desktop: { callTool: async () => result('available', { service }) } }));
    call.heard(request);
    await check.run(slot);
    const spoken = call.takeReply((date) => date.replace(/\d+ /g, 'date '));
    expect(spoken).toContain('is available for your 4 July - A&B appointment');
  });

  it.each([
    'Yes, make it eleven', 'Yes, can we do ten thirty', 'Yeah could we do Tuesday',
    'Yes, move it to Friday', 'Yep switch to tomorrow', 'Sure yes I prefer noon',
    'Yes, 11:00', 'Yes, at ten', 'Yes please book it now', 'Go ahead and',
    'Yes, please book that appointment on Friday', 'Yes, please?', 'Yes？',
  ])('requires another readback when the transcript is qualified or incomplete: %s', async phrase => {
    const { call, check, submit, callTool } = desk();
    call.heard(request);
    const original = await check();
    call.heard(phrase);
    // The model repeats the old time and supplies only the word “yes”.
    expect(await submit({ agreementPhrase: 'yes' })).toMatchObject({ status: 'invalid', said: original.said });
    expect(callTool).toHaveBeenCalledTimes(1);
    expect((await submit()).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
  });

  it.each(['Yes.', 'Yep, please.', 'Yes, please book it.', 'Yes, that’s correct.', 'Please go ahead.',
    'Yes, go ahead and book that appointment for me, thank you.'])('accepts explicit assent: %s', async phrase => {
    const { call, check, submit, callTool } = desk();
    call.heard(request);
    await check();
    call.heard(phrase);
    callTool.mockResolvedValueOnce(result('booked'));
    expect((await submit()).status).toBe('booked');
    expect(callTool.mock.calls[1]).toEqual(['active', 'request_appointment', expect.objectContaining({ agreementPhrase: phrase }), undefined]);
  });

  it('requires a later explicit yes and a matching fresh slot', async () => {
    const { call, check, submit, callTool } = desk();
    call.heard(request);
    expect((await submit()).status).toBe('available');
    expect((await submit()).status).toBe('invalid');
    call.heard('Yes, but after 4 pm.');
    expect((await submit()).status).toBe('invalid');
    call.heard('Yes please.');
    expect((await submit({ time: '16:00' })).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
    call.heard('Friday at 4 instead, please.');
    callTool.mockResolvedValueOnce(result('unavailable', { date: '2026-12-25', time: '16:00' }));
    expect((await check({ date: '2026-12-25', time: '16:00' })).status).toBe('unavailable');
    call.heard('Yes, please.');
    await submit();
    expect(callTool).toHaveBeenCalledTimes(2);
  });

  it('rejects stale, mismatched or unrelated availability results', async () => {
    for (const incorrect of [{ service: 'Other' }, { time: '16:00' }, { minutes: 25 }, { date: '2026-12-22' }, { service: undefined }]) {
      const { call, check, submit, callTool } = desk();
      call.heard(request);
      callTool.mockResolvedValueOnce(result('available', incorrect));
      expect((await check()).status).toBe('unknown');
      call.heard('Yes, please.');
      await submit();
      expect(callTool).toHaveBeenCalledTimes(1);
    }
  });

  it('reports competing writes and blocks retries on uncertain outcomes', async () => {
    for (const status of ['unavailable', 'disabled', 'invalid', 'unknown', 'timeout', 'mismatch']) {
      const { call, check, submit, callTool } = desk();
      call.heard(request);
      await check();
      call.heard('Yes, please.');
      if (status === 'timeout') callTool.mockRejectedValueOnce(new Error('timeout'));
      else if (status === 'mismatch') callTool.mockResolvedValueOnce(result('booked', { service: 'Other' }));
      else callTool.mockResolvedValueOnce(result(status));
      const response = await submit();
      expect(response.said).not.toMatch(/is booked|confirmed/);
      expect(response.status).toBe(['timeout', 'mismatch'].includes(status) ? 'unknown' : status);
      await submit();
      expect(callTool).toHaveBeenCalledTimes(2);
    }
  });
});
