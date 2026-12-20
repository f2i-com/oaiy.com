import { describe, expect, it, vi } from 'vitest';
import { DogWalkCall, liveWalkBrief } from '../../src/dogWalk';

const slot = { date: '2026-12-21', time: '11:00', minutes: 30 };
const booking = { ...slot, callerName: 'Alex', dogName: 'Max', suburb: 'Manly', agreementPhrase: 'Yes, please.' };
const request = 'I am Alex, please book my dog Max in Manly for a 30 minute walk at eleven on Monday.';
const response = (status: string, time = slot.time) => ({ ok: true, output: { status, ...slot, time } });

function desk() {
  const walk = new DogWalkCall('active');
  const callTool = vi.fn(async () => response('available'));
  const [check, book] = walk.tools(() => ({ callId: 'active', desktop: { callTool } }));
  const tool = (t: typeof check, args: typeof slot) => async (overrides = {}) => {
    const result = await t.run({ ...args, ...overrides });
    return { ...JSON.parse(result), said: walk.takeReply() };
  };
  return { walk, check: tool(check, slot), book: tool(book, booking), callTool };
}

describe('the Dog Walking service on a live call', () => {
  it('requires an actual phone marker, not just booking instructions', () => {
    const marker = '[FormLogic Dog Walking v1: b6f3d456-ad38-4d5e-9137-108011118762]';
    expect(liveWalkBrief('A receptionist.\r\n' + marker + '\r\nAsk about the dog.')).toBe(true);
    expect(liveWalkBrief(marker.toUpperCase())).toBe(false);
    expect(liveWalkBrief(marker + '\n' + marker)).toBe(false);
    expect(liveWalkBrief('[FormLogic Dog Walking v1: 00000000-0000-0000-0000-000000000000]')).toBe(false);
    expect(liveWalkBrief('Dog Walking receptionist. Use check_dog_walk.')).toBe(false);
    expect(liveWalkBrief('Caller: ' + marker)).toBe(false);
  });

  it('refuses missing intent, malformed inputs, unverified caller details and access codes', async () => {
    const { walk, check, book, callTool } = desk();
    walk.heard('What time do you close?');
    await check();
    walk.heard(request);
    await check({ date: '2026-02-29' });
    await check({ minutes: 15 });
    await check({ time: '24:30' });
    expect(callTool).not.toHaveBeenCalled();
    await check();
    walk.heard(booking.agreementPhrase);
    for (const input of [{ dogName: 'Charlie' }, { callerName: 'Mark' }, { suburb: 'Newtown' }, { notes: 'Gate code is 6543' }]) {
      expect((await book(input)).status).toBe('invalid');
    }
    expect(callTool).toHaveBeenCalledTimes(1);
  });

  it('treats attempts to book an unchecked slot as reads, only writing after actual confirmation', async () => {
    const { walk, book, callTool } = desk();
    walk.heard(request);
    expect((await book()).status).toBe('available');
    expect(callTool.mock.calls[0]).toEqual(['active', 'lookup_business_data', { question: 'Dog walk availability', dogWalk: slot }, undefined]);
    walk.heard('Yes, please book it.');
    callTool.mockResolvedValueOnce(response('booked'));
    expect((await book()).status).toBe('booked');
    expect(callTool.mock.calls[1]).toEqual(['active', 'request_appointment', expect.objectContaining({ agreementPhrase: 'Yes, please book it.' }), undefined]);
    await book();
    expect(callTool).toHaveBeenCalledTimes(2);
  });

  it('requires a later, explicit caller agreement for this same slot', async () => {
    const { walk, check, book, callTool } = desk();
    walk.heard(request);
    await check();
    await book();
    for (const phrase of ['Yes but another day', 'Maybe', 'Yes?', 'Yes, after lunch', 'No, please stop.']) {
      walk.heard(phrase);
      expect((await book()).status).toBe('invalid');
    }
    walk.heard(booking.agreementPhrase);
    expect((await book({ time: '14:00' })).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
  });

  it('never books a walk when the caller changes the time after saying yes', async () => {
    const { walk, check, book, callTool } = desk();
    walk.heard(request);
    await check();
    walk.heard('Yes can we do ten thirty');
    expect((await book()).status).toBe('invalid');
    expect(callTool).toHaveBeenCalledTimes(1);
    callTool.mockResolvedValueOnce(response('available', '10:30'));
    expect((await check({ time: '10:30' })).said).toContain('10:30 AM');
    walk.heard('Yes, please book that walk.');
    callTool.mockResolvedValueOnce(response('booked', '10:30'));
    expect((await book({ time: '10:30' })).status).toBe('booked');
    expect(callTool.mock.calls[2]).toEqual(['active', 'request_appointment', expect.objectContaining({ time: '10:30' }), undefined]);
  });

  it('never reuses caller agreement across phone calls', async () => {
    const { walk, check } = desk();
    walk.heard(request);
    await check();
    walk.heard(booking.agreementPhrase);
    const callTool = vi.fn(async () => response('booked'));
    const [, book] = walk.tools(() => ({ callId: 'replaced', desktop: { callTool } }));
    expect(JSON.parse(await book.run(booking)).status).toBe('unknown');
    expect(callTool).not.toHaveBeenCalled();
  });

  it.each([response('available', '12:00'), response('unavailable'), response('disabled'), response('requested'), { ok: false, output: { ...slot, status: 'available' } }])(
    'never treats an error, stale or non-live check as permission to book (%j)', async (reply) => {
      const { walk, check, book, callTool } = desk();
      callTool.mockResolvedValueOnce(reply);
      walk.heard(request);
      expect((await check()).said).not.toMatch(/is available|is booked/);
      walk.heard(booking.agreementPhrase);
      await book();
      expect(callTool).toHaveBeenCalledTimes(1);
    },
  );

  it('reports a slot taken between check and booking, and can check another', async () => {
    const { walk, check, book, callTool } = desk();
    walk.heard(request);
    await check();
    walk.heard(booking.agreementPhrase);
    callTool.mockResolvedValueOnce(response('unavailable'));
    expect((await book()).said).toContain('unavailable');
    expect((await book()).status).toBe('invalid');
    walk.heard('How about 2:15 pm?');
    callTool.mockResolvedValueOnce(response('available', '14:15'));
    expect((await check({ time: '14:15' })).said).toContain('2:15 PM');
  });

  it('does not retry a write after a timeout or mismatched confirmation', async () => {
    for (const timeout of [false, true]) {
      const { walk, check, book, callTool } = desk();
      walk.heard(request);
      await check();
      walk.heard(booking.agreementPhrase);
      if (timeout) callTool.mockRejectedValueOnce(new Error('timeout'));
      else callTool.mockResolvedValueOnce(response('booked', '12:00'));
      expect((await book()).status).toBe('unknown');
      expect((await book()).said).toContain('before booking again');
      await check();
      expect(callTool).toHaveBeenCalledTimes(2);
    }
  });
});
