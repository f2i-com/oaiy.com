import { describe, expect, it } from 'vitest';
import { callerSlot, daySaid } from '../../src/call-slot-candidates';

describe('caller slot evidence', () => {
  const today = '2027-12-30';
  it('resolves spoken ordinals and local times relative to the call, including year boundaries', () => {
    expect(callerSlot(['Friday the thirty-first of December at 9:15 a.m.'], today)).toEqual({ date: '2027-12-31', time: '09:15' });
    expect(callerSlot(['January 2 at 12 AM'], today)).toEqual({ date: '2028-01-02', time: '00:00' });
    expect(callerSlot(['Tuesday, 29 February 2028, 12 pm'])).toEqual({ date: '2028-02-29', time: '12:00' });
    expect(callerSlot(['Tomorrow at 3:45 pm'], today)).toEqual({ date: '2027-12-31', time: '15:45' });
  });
  it('requires clarification for contradictions, competing slots and impossible values', () => {
    expect(callerSlot(['Wednesday the twelfth of January 2027'])).toEqual({ ambiguousDate: true });
    expect(callerSlot(['2027-02-29 at 26:00'])).toEqual({ ambiguousDate: true, ambiguousTime: true });
    expect(callerSlot(['Today or tomorrow at 4 pm or 6 pm'], today)).toEqual({ ambiguousDate: true, ambiguousTime: true });
  });
  it('checks trailing weekdays against the stated date, even beyond the coming week', () => {
    const anchor = '2029-12-31';
    for (const text of ['January ninth, a Wednesday', 'the ninth of January a Wednesday', 'January 9, which is a Wednesday', '2030-01-09, Wednesday']) {
      expect(callerSlot([text], anchor), text).toEqual({ date: '2030-01-09' });
    }
    for (const text of ['January ninth, a Tuesday', 'Tuesday January ninth, a Wednesday', 'January ninth or a Wednesday',
      'January ninth, a Wednesday or Thursday', 'January ninth, Wednesday the sixteenth']) {
      expect(callerSlot([text], anchor), text).toEqual({ ambiguousDate: true });
    }
  });
  it('can replace an explicitly corrected value without dropping the other one', () => {
    expect(callerSlot(['Friday at 3 pm', 'Actually make it Saturday at 14:00 instead'], today)).toEqual({ date: '2028-01-01', time: '14:00' });
    expect(callerSlot(['Tomorrow at noon', 'I meant 3 pm', 'Yes please.'], today)).toEqual({ date: '2027-12-31', time: '15:00' });
  });
  it('anchors spoken days and offsets to the local calendar, across month, leap and year boundaries', () => {
    for (const phrase of ['the day after tomorrow', 'in two days', '2 days from today', 'January one', 'Saturday']) {
      expect(callerSlot([phrase], today), phrase).toEqual({ date: '2028-01-01' });
    }
    expect(callerSlot(['This Thursday'], today)).toEqual({ date: today });
    expect(callerSlot(['Next Thursday'], today)).toEqual({ date: '2028-01-06' });
    expect(callerSlot(['In a week from today'], today)).toEqual({ date: '2028-01-06' });
    expect(callerSlot(['A week from tomorrow'], today)).toEqual({ date: '2028-01-07' });
    expect(callerSlot(['Friday next week'], today)).toEqual({ date: '2028-01-07' });
    expect(callerSlot(['Next week on Sunday'], today)).toEqual({ date: '2028-01-09' });
    expect(callerSlot(['In twenty-one days'], today)).toEqual({ date: '2028-01-20' });
    expect(callerSlot(['February twenty-nine at noon'], today)).toEqual({ date: '2028-02-29', time: '12:00' });
    expect(callerSlot(['In two days'], '2028-02-28')).toEqual({ date: '2028-03-01' });
    expect(callerSlot(['Tomorrow'], '2027-02-29')).toEqual({});
  });
  it('keeps spoken years and clock periods, and asks for clarification on abbreviated alternatives', () => {
    for (const year of ['twenty twenty-nine', 'two thousand and twenty nine']) {
      expect(callerSlot(['The first of March ' + year + ' at two thirty p.m.'], today)).toEqual({ date: '2029-03-01', time: '14:30' });
    }
    expect(callerSlot(['Friday at 10am, sorry, Saturday at 9'], today)).toEqual({ date: '2028-01-01', ambiguousTime: true });
    expect(callerSlot(['Three may join us'], today)).toEqual({});
    expect(callerSlot(['Saturday the first'], today)).toEqual({ date: '2028-01-01' });
    for (const phrase of ['Friday won’t work', 'Friday the 1st', 'January 12 or 13', 'the twelfth or thirteenth of January', '12/01/2028']) {
      expect(callerSlot([phrase], today), phrase).toEqual({ ambiguousDate: true });
    }
  });
  it('applies same-turn corrections independently and never takes a rejected day as an offer', () => {
    for (const phrase of ['Friday, sorry, Saturday', 'Friday, no, Saturday', 'Saturday instead of Friday', 'Saturday, not Friday']) {
      expect(callerSlot([phrase], today), phrase).toEqual({ date: '2028-01-01' });
    }
    expect(callerSlot(['Friday at 10 am, I mean Saturday'], today)).toEqual({ date: '2028-01-01', time: '10:00' });
    expect(callerSlot(['Friday at 10 am, actually 2 pm'], today)).toEqual({ date: '2027-12-31', time: '14:00' });
    expect(callerSlot(['Friday at 10 am', 'Saturday instead'], today)).toEqual({ date: '2028-01-01', time: '10:00' });
    for (const phrase of ['Not Friday', 'Friday or Saturday', 'Saturday or January 2', 'Friday 2028-01-01', '2028-01-01-02']) {
      expect(callerSlot([phrase], today), phrase).toEqual({ ambiguousDate: true });
    }
  });
  it("works out the day from the caller's own words", () => {
    // Thursday 31 December 2026
    const says = (line: string, on = '2026-12-31') => daySaid(line, on);
    for (const [said, date] of Object.entries({
      Wednesday: '2027-01-06', 'next Wednesday': '2027-01-06', 'on Wednesday morning, about seven?': '2027-01-06', 'Wednesday week': '2027-01-13', 'a week from Wednesday': '2027-01-13',
      'next Friday': '2027-01-08', 'Friday week': '2027-01-08', Friday: '2027-01-01', 'this Friday': '2027-01-01', tomorrow: '2027-01-01', today: '2026-12-31', Thursday: '2027-01-07', 'Thursday at nine': '2027-01-07', 'this Thursday': '2026-12-31', 'Thursday 31 December': '2026-12-31', 'next Thursday': '2027-01-07', 'Thursday week': '2027-01-14',
      'Tuesday next week': '2027-01-05', 'the sixth': '2027-01-06', '6th': '2027-01-06', 'the thirty-first': '2026-12-31', 'the twenty first.': '2027-01-21', 'Wednesday the sixth': '2027-01-06', 'next Friday the eighth': '2027-01-08', 'Friday the 8th': '2027-01-08',
      'Wednesday the thirteenth at ten': '2027-01-13', 'the sixth in the morning': '2027-01-06', 'the 13th, after lunch': '2027-01-13', 'Wednesday the 13th please': '2027-01-13',
      'the sixth of January': '2027-01-06', 'January 6': '2027-01-06', 'in two weeks': '2027-01-14', 'the day after tomorrow': '2027-01-02', '2027-01-06': '2027-01-06',
    })) expect(says(said), said).toBe(date);
    for (const none of ['', 'next week', 'any time', 'Thursday or Friday', 'the thirty-second', 'Wednesday the seventh', 'Wednesday the seventh at seven', 'Monday the first', 'the fifth house', 'next Friday the ninth', 'next Friday or Saturday', 'not Thursday', 'not Friday', 'may']) expect(says(none), none).toBeUndefined();
    // Across a leap day, and a month with no thirty-first.
    expect(says('Tuesday', '2028-02-28')).toBe('2028-02-29');
    expect(says('the thirty first', '2027-04-02')).toBe('2027-05-31');
    expect(says('Friday', 'not a day')).toBeUndefined();
  });
  it('does not infer an unspecified year, meridiem, or date from a callback number', () => {
    expect(callerSlot(['Call +61 412 332 991 on January 3 at ten'])).toEqual({});
  });
});
