import { describe, expect, it } from 'vitest';
import { callerSlot, daySaid, daysSaid, namesTodaysWeekday } from '../../src/call-slot-candidates';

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
  it('reads the other ways of naming a day, and asks where the words do not fit one', () => {
    // (a Monday)
    const says = (line: string, on = '2027-01-04') => daySaid(line, on);
    for (const [said, date] of Object.entries({
      'Tuesday of next week': '2027-01-12', 'next week, Tuesday': '2027-01-12', 'next week, on Tuesday': '2027-01-12', 'Tuesday, next week': '2027-01-12', 'Tuesday in next week at ten': '2027-01-12',
      'two weeks from Tuesday': '2027-01-19', 'Tuesday fortnight': '2027-01-19', 'a fortnight from Tuesday': '2027-01-19', '3 weeks from Tuesday': '2027-01-26', 'a week on Tuesday': '2027-01-12', 'Monday week': '2027-01-18',
      'a week today': '2027-01-11', 'a week tomorrow': '2027-01-12', 'two weeks today': '2027-01-18', 'a fortnight tomorrow': '2027-01-19', 'a week from tomorrow': '2027-01-12',
      'the first Monday in February': '2027-02-01', 'first Monday of next month': '2027-02-01', 'the last Friday of the month': '2027-01-29', 'the second Tuesday in March': '2027-03-09', 'the first Monday in January': '2027-01-04', 'the first Friday of January': '2028-01-07',
      'Wednesday 13/1': '2027-01-13', '13/1': '2027-01-13', '25/12': '2027-12-25', 'Wednesday 3/2': '2027-02-03', 'the fifth of next month': '2027-02-05', 'the 5th next month': '2027-02-05', 'Friday the fifth of next month': '2027-02-05',
      'this afternoon': '2027-01-04', 'this afternoon at two': '2027-01-04', tonight: '2027-01-04', 'this arvo': '2027-01-04', 'Monday, this afternoon': '2027-01-04', 'today, this evening': '2027-01-04',
      Wed: '2027-01-06', 'wed.': '2027-01-06', thurs: '2027-01-07', Thu: '2027-01-07', 'next Fri': '2027-01-08', tmrw: '2027-01-05', 'tues arvo': '2027-01-05', 'Sat 9 Jan': '2027-01-09', 'Tues week': '2027-01-12',
      'Tuesday this week': '2027-01-05', 'Monday this week': '2027-01-11', 'Friday first thing': '2027-01-08', 'Friday after two': '2027-01-08', 'Friday before lunch, last thing': '2027-01-08', 'the first available Friday': '2027-01-08', 'Would Friday morning work? About seven?': '2027-01-08', 'Friday, the second one you said': '2027-01-08',
    })) expect([said, says(said)]).toEqual([said, date]);
    for (const none of ['Friday in February', 'a Friday in March', 'the Friday after next', 'Friday after next', 'the week after next, Friday', 'every Monday', 'any Monday', 'last Friday', 'the Friday after Christmas', 'the Friday before Easter', 'the Friday after', 'Friday in two weeks', 'Friday of the week after',
      '3/4', '40/1', 'Thursday 13/1', 'the thirty-first of next month', 'Thursday the fifth of next month', 'Tuesday, this afternoon', 'tomorrow or this afternoon', 'the fifth Monday in February', 'next month', 'the weekend']) expect([none, says(none)]).toEqual([none, undefined]);
    expect(says('Monday this week', '2027-01-06')).toBeUndefined();
    expect(says('the first Monday of the month', '2027-01-06')).toBeUndefined();
    expect(says('25/12', '2027-12-26')).toBe('2028-12-25');
    expect(says('29/2', '2027-03-01')).toBe('2028-02-29');
    // The caller's own words, as evidence for a booking, are read the same way.
    for (const said of ['Could you do Tuesday of next week at ten?', 'Next week, Tuesday?', 'Tuesday, next week.']) expect([said, callerSlot([said], '2027-01-04').date]).toEqual([said, '2027-01-12']);
    const evidence = (said: string) => callerSlot([said], '2027-01-04').date;
    for (const [said, date] of Object.entries({
      'Two weeks from Tuesday at ten': '2027-01-19', 'Could you do Tuesday fortnight?': '2027-01-19', 'A week tomorrow please': '2027-01-12', 'The first Monday in February, at two': '2027-02-01',
      'Friday the fifth of next month': '2027-02-05', 'Tuesday at ten, same as last Friday': '2027-01-05', 'I need it mowed once a week on Tuesday': '2027-01-05', "I'm away this week. Next week, Tuesday at ten?": '2027-01-12',
    })) expect([said, evidence(said)]).toEqual([said, date]);
    for (const none of ["I'm away next week, Tuesday please", "Tuesday, next week I'm away", 'Tuesday, next week is no good', 'Is there a Friday in February?', 'the Friday after next', 'Thursday the fifth of next month', 'You came last Friday']) expect([none, evidence(none)]).toEqual([none, undefined]);
    expect(says('once a week on Tuesday')).toBeUndefined();
    expect(says("I'm away next week, Tuesday please")).toBeUndefined();
  });
  it('knows today by its weekday, and the days that several words mean', () => {
    for (const said of ['Monday', 'my Monday appointment', 'on Monday at ten', 'Mon']) expect([said, namesTodaysWeekday(said, '2027-01-04')]).toEqual([said, true]);
    for (const said of ['Tuesday', 'Monday week', 'next Monday', 'Monday next week', 'Monday the eleventh', 'today', 'Monday fortnight']) expect([said, namesTodaysWeekday(said, '2027-01-04')]).toEqual([said, false]);
    const span = (said: string, on = '2027-01-06') => daysSaid(said, on);
    expect(span('next week')).toEqual({ from: '2027-01-11', days: 7 });
    expect(span('early next week')).toEqual({ from: '2027-01-11', days: 7 });
    expect(span('the week after next')).toEqual({ from: '2027-01-18', days: 7 });
    expect(span('later this week')).toEqual({ from: '2027-01-06', days: 5 });
    expect(span('the weekend')).toEqual({ from: '2027-01-09', days: 2 });
    expect(span('this weekend', '2027-01-10')).toEqual({ from: '2027-01-10', days: 1 });
    expect(span('next month')).toEqual({ from: '2027-02-01', days: 28 });
    expect(span('sometime in March')).toEqual({ from: '2027-03-01', days: 31 });
    expect(span('January')).toEqual({ from: '2027-01-06', days: 26 });
    expect(span('next month', '2027-12-31')).toEqual({ from: '2028-01-01', days: 31 });
    for (const said of ['any time', 'not next week', 'before next week', 'Tuesday or next week', 'next weekend', '']) expect([said, span(said)]).toEqual([said, undefined]);
  });
  it('does not infer an unspecified year, meridiem, or date from a callback number', () => {
    expect(callerSlot(['Call +61 412 332 991 on January 3 at ten'])).toEqual({});
  });
});
