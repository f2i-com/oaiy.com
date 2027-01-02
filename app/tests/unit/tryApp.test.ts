import { describe, expect, it } from 'vitest';
import type { PreviewHost } from '../../src/agent/tools';
import { firstForm, tryApp, type Trial } from '../../src/agent/tryApp';
import type { PageReport, PreviewAction } from '../../src/preview/preview';

interface Row { name: string; km: number; done: boolean }
interface Faults {
  /** Nothing is saved; what is ticked or deleted is not. */
  forgets?: boolean;
  forgetsTicks?: boolean;
  forgetsDeletes?: boolean;
  deletes?: 'first' | 'nothing' | 'all' | 'asks' | 'last';
  adds?: 'nothing' | 'last' | 'nameless';
  ticks?: false | 'unseen';
  max?: number;
  raises?: string;
}

/** A list with a name and a distance, a box and a Delete for each row, as the preview describes it. */
function listApp(faults: Faults = {}) {
  let rows: Row[] = [];
  let saved: Row[] = [{ name: 'Left by its maker', km: 1, done: false }];
  const calls: string[] = [];
  let asking = false;
  const page = () => [...(asking ? ['Delete Maple?', '[button "Yes"]'] : []), '# Runs', 'Name', '[text input "Name" = ""]', 'Distance', '[number input "Distance" = ""]', '[button "Add"]',
    ...rows.flatMap((r) => [`[${r.done && faults.ticks !== 'unseen' ? 'x' : ' '}] checkbox "${faults.adds === 'nameless' ? '' : r.name}"`, ...(faults.adds === 'nameless' ? [`${r.km} km`] : [`${r.name} (${r.km} km)`]), '[button "Delete"]']),
    ...(faults.ticks === 'unseen' ? [`${rows.filter((r) => r.done).length} done`] : []), `In all: ${rows.reduce((n, r) => n + r.km, 0)} km`].join('\n');
  const report = (done: string[] = [], error?: string): PageReport => ({ ok: true, page: page(), done, problems: faults.raises && done.length ? [{ level: 'error', message: faults.raises, at: 1 }] : [], ...(error ? { error } : {}) }) as unknown as PageReport;
  const keep = () => { if (!faults.forgets) saved = structuredClone(rows); };
  const preview = {
    forget: () => { calls.push('forget'); saved = []; },
    setAside: () => { const kept = saved; saved = []; return { had: kept.length > 0, putBack: () => { calls.push('put back'); saved = kept; } }; },
    check: async () => { calls.push('check'); rows = structuredClone(saved); return { ok: true, errors: [], at: 0 }; },
    inspect: async () => report(),
    act: async (_: unknown, actions: PreviewAction[]) => {
      const typed = new Map<string, string>();
      for (const a of actions as unknown as Array<Record<string, string>>) {
        if (a.fill) typed.set(a.fill, a.value!);
        else if (a.click === 'Add') {
          const km = Number(typed.get('Distance'));
          if (faults.max && km > faults.max) return report([`clicked [button "Add"], and the browser did not send the form. "Distance": Value must be less than or equal to ${faults.max}.`]);
          if (faults.adds === 'nothing') continue;
          if (faults.adds === 'last') rows = [];
          rows.push({ name: typed.get('Name')!, km, done: false });
          keep();
        } else if (a.click === 'Delete') {
          asking = faults.deletes === 'asks';
          rows = faults.deletes === 'nothing' || asking ? rows : faults.deletes === 'all' ? [] : faults.deletes === 'last' ? rows.slice(0, -1) : faults.deletes === 'first' ? rows.slice(1) : rows.filter((_, i) => i !== Number(a.nth ?? 1) - 1);
          if (!faults.forgetsDeletes) keep();
        } else {
          if (faults.ticks !== false) rows = rows.map((r) => (r.name === a.click ? { ...r, done: true } : r));
          if (!faults.forgetsTicks) keep();
        }
      }
      return report(['done']);
    },
  } as unknown as PreviewHost;
  return { preview, calls, left: () => saved };
}

const tried = async (faults: Faults = {}, saves = true) => {
  const app = listApp(faults);
  const trial = await tryApp(app.preview, 'apps/runs', saves);
  expect(app.left()).toEqual([]);
  expect(app.calls.slice(0, 2)).toEqual(['forget', 'check']);
  expect(app.calls.slice(-2)).toEqual(['forget', 'check']);
  expect(typeof trial).toBe('object');
  return trial as Trial;
};

describe('OAIY using an app that was there and was changed', () => {
  it('puts back what was saved in it, and looks at it with that', async () => {
    const app = listApp();
    const trial = (await tryApp(app.preview, 'apps/runs', true, undefined, { knew: new Set() })) as Trial;
    expect(trial.wrong).toEqual([]);
    expect(app.left()).toEqual([{ name: 'Left by its maker', km: 1, done: false }]);
    expect(app.calls.slice(-2)).toEqual(['put back', 'check']);
    expect(trial.did.at(-1)).toBe('looked at it with what had been saved before the change');
  });

  it('says what an entry from before the change shows', async () => {
    const app = listApp();
    const inspect = app.preview.inspect.bind(app.preview);
    app.preview.inspect = async (...given) => { const report = await inspect(...given); return { ...report, page: report.page.replace('(1 km)', '(undefined km)') }; };
    const trial = (await tryApp(app.preview, 'apps/runs', true, undefined, { knew: new Set() })) as Trial;
    expect(trial.wrong.join()).toContain('With what was saved in it before the change, the page shows "undefined" in "Left by its maker (undefined km)"');
    expect(app.left()).toHaveLength(1);
  });

  it('puts it back where the preview fails, and tries nothing where it cannot', async () => {
    const app = listApp();
    app.preview.act = async () => { throw new Error('gone'); };
    await expect(tryApp(app.preview, 'apps/runs', true, undefined, { knew: new Set() })).rejects.toThrow('gone');
    expect(app.left()).toHaveLength(1);
    const without = listApp();
    delete without.preview.setAside;
    expect(await tryApp(without.preview, 'apps/runs', true, undefined, { knew: new Set() })).toBe('there is no preview to try it in');
    expect(without.left()).toHaveLength(1);
  });
});

describe('OAIY using an app its maker calls done', () => {
  it('says where Delete takes another than the one it stands on', async () => {
    const trial = await tried({ deletes: 'last' });
    expect(trial.wrong.join()).toContain('"Delete" was pressed on the row of "Maple", and "Cedar" went');
  });

  it('puts three things in, ticks, starts it again, deletes one, and leaves it empty', async () => {
    const trial = await tried();
    expect(trial.wrong).toEqual([]);
    expect(trial.did).toEqual(['put in Name: Maple, Distance: 60, and pressed "Add"', 'put in Name: Birch, Distance: 80, and pressed "Add"', 'put in Name: Cedar, Distance: 90, and pressed "Add"',
      'ticked "Maple"', 'started it again', 'pressed "Delete" on the first', 'started it again after that', 'pressed "Delete" on "Cedar", the last']);
    expect(trial.page).toContain('In all: 230 km');
    // (what it shows once one is ticked, for what is counted as left)
    expect(trial.ticked).toMatchObject({ what: 'Maple', page: expect.stringContaining('[x] checkbox "Maple"') });
    expect(trial.page).not.toContain('[x]');
  });

  it('tells what did not come right, as what was seen', async () => {
    const wrong = async (faults: Faults) => (await tried(faults)).wrong.join('\n');
    expect(await wrong({ forgets: true })).toContain('Started again, it no longer has "Maple", "Birch", "Cedar"');
    expect(await wrong({ forgetsTicks: true })).toContain('what was ticked is not ticked any more');
    expect(await wrong({ forgetsDeletes: true })).toContain('What was deleted is back when the app starts again');
    expect(await wrong({ deletes: 'nothing' })).toBe('"Delete" was pressed, and nothing was deleted.');
    expect(await wrong({ deletes: 'asks' })).toBe('');
    expect(await wrong({ deletes: 'all' })).toBe('"Delete" was pressed on one, and 3 went.');
    expect(await wrong({ deletes: 'first' })).toContain('"Delete" was pressed on the row of "Cedar", and "Birch" went');
    expect(await wrong({ adds: 'nothing' })).toContain('nothing on the page shows that anything was put in');
    expect(await wrong({ adds: 'nameless' })).toContain('"Maple" was put in, and shows nowhere on the page.');
    expect(await wrong({ ticks: false })).toBe('"Maple" was clicked to tick it, and is not ticked.');
    expect(await wrong({ ticks: 'unseen' })).toContain('The page changed, and the box is drawn again without its tick');
    expect(await wrong({ raises: 'total is not defined' })).toContain('Pressing "Add" raised an error: total is not defined');
  });

  it('asks nothing of an app that was not to keep anything, and puts in less where a field takes no more', async () => {
    expect((await tried({ forgets: true }, false)).wrong).toEqual([]);
    const small = await tried({ max: 5 });
    expect(small.wrong).toEqual([]);
    expect(small.did[0]).toBe('put in Name: Maple, Distance: 4, and pressed "Add"');
  });

  it('says why one was not tried', async () => {
    const page = (text: string, act: Partial<PageReport> = {}) => ({ forget() {}, check: async () => ({ ok: true, errors: [], at: 0 }), inspect: async () => ({ page: text, problems: [] }), act: async () => ({ page: text, problems: [], done: [], ...act }) }) as unknown as PreviewHost;
    expect(await tryApp(page('# Hello'), 'apps/a', true)).toBe('it has nothing OAIY can fill in or press');
    expect(await tryApp(page('[text input "Code" = ""]\n[button "Go"]', { page: '[text input "Code" = ""]\n[button "Go"]\nPlease enter a code like AB-12' }), 'apps/a', true)).toBe('it did not take what OAIY put in (Please enter a code like AB-12)');
    expect(await tryApp({ ...page('x'), check: async () => ({ ok: false, errors: ['x'], at: 0 }) } as PreviewHost, 'apps/a', true)).toBe('it does not start');
    expect(await tryApp({ ...page('x'), forget: undefined } as PreviewHost, 'apps/a', true)).toBe('there is no preview to try it in');
  });

  it('takes an answer that is written into a box, and types into none that is read-only', async () => {
    let [km, miles] = ['', ''];
    const page = () => `[number input "Kilometres" = "${km}"]\n[number input "Miles" = "${miles}"] (read-only)\n[button "Convert"]`;
    const converter = (works: boolean) => ({ forget() { [km, miles] = ['', '']; }, check: async () => ({ ok: true, errors: [], at: 0 }), inspect: async () => ({ page: page(), problems: [] }),
      act: async (_: unknown, [put]: Array<Record<string, string>>) => { km = put!.value!; if (works) miles = String(Number(km) * 0.621); return { page: page(), problems: [], done: [] }; } }) as unknown as PreviewHost;
    expect(await tryApp(converter(true), 'apps/a', true)).toMatchObject({ wrong: [], did: ['put in Kilometres: 60, and pressed "Convert"', 'put in Kilometres: 80, and pressed "Convert"', 'put in Kilometres: 90, and pressed "Convert"'] });
    expect(await tryApp(converter(false), 'apps/a', true)).toMatchObject({ wrong: ['After "Convert" was pressed, nothing on the page shows that anything was put in.'] });
  });

  it('presses the button of an app with nothing to fill in, and tells what it showed before and after it started again', async () => {
    let n = 0;
    const counter = { forget() {}, check: async () => { n = 0; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: `${n} glasses\n[button "+ 1 glass"]`, problems: [] }), act: async () => ({ page: `${++n} glasses\n[button "+ 1 glass"]`, problems: [], done: [] }) } as unknown as PreviewHost;
    expect(await tryApp(counter, 'apps/a', true)).toMatchObject({ wrong: [], page: '3 glasses\n[button "+ 1 glass"]', again: '0 glasses\n[button "+ 1 glass"]' });
  });

  it('sees a form that is drawn again at each press, and not one that a row has too', async () => {
    let n = 1;
    const form = '[number input "Guess" = ""]\n[button "Guess"]';
    const game = (again: string) => ({ forget() { n = 1; }, check: async () => { n = 1; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: form, problems: [] }),
      act: async () => ({ page: `${form}${again.repeat(n++)}`, problems: [], done: [] }) }) as unknown as PreviewHost;
    expect(await tryApp(game(`\n${n} guesses\n${form}`), 'apps/a', true)).toMatchObject({ wrong: ['The form is on the page 4 times now: each time "Guess" is pressed it is drawn again below the last one. Draw in place of what was there, not after it.'] });
    expect(await tryApp(game('\nHigher\n[button "Guess"]'), 'apps/a', true)).toMatchObject({ wrong: [] });
  });

  it('sees a value that the page shows as undefined', async () => {
    let n = 0;
    const weights = { forget() {}, check: async () => { n = 0; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: '[number input "Kilos" = ""]\n[button "Add"]', problems: [] }),
      act: async () => ({ page: `[number input "Kilos" = ""]\n[button "Add"]\nEntry ${++n}: undefined kg`, problems: [], done: [] }) } as unknown as PreviewHost;
    expect(await tryApp(weights, 'apps/w', true)).toMatchObject({ did: ['put in Kilos: 60, and pressed "Add"'], wrong: ['After "Add" was pressed, the page shows "undefined" in "Entry 1: undefined kg": a value is not read from where the code looks for it.'] });
  });

  it('puts a name in once more, with another number, where there is one name and a number', async () => {
    const trial = (await tried()) as Trial;
    expect(trial.twice).toMatchObject({ what: 'Name: Birch, Distance: 60' });
    expect(trial.twice!.page.split('\n').filter((line) => line.startsWith('Birch ('))).toEqual(['Birch (80 km)', 'Birch (60 km)']);
    expect(trial.did.join(' ')).not.toContain('Birch, Distance: 60');
    expect(((await tried({ forgets: true })) as Trial).twice).toBeUndefined();
  });

  /** A timer of five minutes, as the preview describes it: time passes only as it is waited for, and at each press. */
  const timer = (is: { goesOn?: boolean; stuck?: boolean; anew?: boolean; still?: boolean } = {}) => {
    let left = 300;
    let on = false;
    let paused = false;
    const page = () => `# Timer\n[number input "Minutes" = "5"]\n${String(Math.floor(left / 60)).padStart(2, '0')}:${String(left % 60).padStart(2, '0')}\n[button "Start"]${is.stuck && paused ? ' (disabled)' : ''}\n[button "Pause"]${on ? '' : ' (disabled)'}`;
    return {
      forget() {}, check: async () => { [left, on, paused] = [300, false, false]; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: page(), problems: [] }),
      act: async (_: unknown, actions: PreviewAction[]) => {
        for (const a of actions as unknown as Array<Record<string, unknown>>) {
          if (a.click === 'Start') { if (is.anew) left = 300; [on, paused] = [true, false]; }
          if (a.click === 'Pause') { paused = true; if (!is.goesOn) on = false; }
          if (on && !is.still) left -= a.wait ? 2 : 0;
        }
        return { page: page(), problems: [], done: [] };
      },
    } as unknown as PreviewHost;
  };

  it('starts a timer, pauses it and lets it go on', async () => {
    const wrong = async (is?: Parameters<typeof timer>[0]) => ((await tryApp(timer(is), 'apps/t', true)) as Trial).wrong;
    expect(await tryApp(timer(), 'apps/t', true)).toMatchObject({ did: ['pressed "Start"', 'saw it go from 05:00 to 04:58', 'pressed "Pause"', 'pressed "Start" to go on'], wrong: [] });
    expect(await wrong({ goesOn: true })).toEqual(['"Pause" was pressed, and the time goes on: 04:58, and a moment later 04:56.']);
    expect(await wrong({ stuck: true })).toEqual(['Once "Pause" was pressed, "Start" is disabled: it cannot be made to go on.']);
    expect((await wrong({ anew: true })).join()).toMatch(/^It was paused at 04:58, and "Start" began again at 05:00: after a pause it has to go on from where it was\. Count from the time that had run/);
    expect(await wrong({ still: true })).toEqual(['"Start" was pressed, and the time stays at 05:00.']);
  });

  it('chooses an answer before it presses on, and says nothing against a button that waits for another', async () => {
    let [at, chosen] = [1, ''];
    const quiz = { forget() {}, check: async () => { [at, chosen] = [1, '']; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: page(), problems: [] }),
      act: async (_: unknown, actions: Array<{ click: string }>) => { for (const { click } of actions) { if (click === 'Next') [at, chosen] = chosen ? [at + 1, ''] : [at, '']; else chosen = click; } return { page: page(), problems: [], done: [] }; } } as unknown as PreviewHost;
    const page = () => `Question ${at}\n[${chosen ? 'x' : ' '}] radio "Paris"\n[ ] radio "Rome"\n[button "Next"]`;
    expect(await tryApp(quiz, 'apps/a', true)).toMatchObject({ wrong: [], page: expect.stringContaining('Question 4'), did: Array(3).fill('chose "Paris" and pressed "Next"') });
    const still = (text: string) => ({ forget() {}, check: async () => ({ ok: true, errors: [], at: 0 }), inspect: async () => ({ page: text, problems: [] }), act: async () => ({ page: text, problems: [], done: [] }) }) as unknown as PreviewHost;
    expect(await tryApp(still('[button "Next"]\n[button "Paris"]'), 'apps/a', true)).toBe('pressing "Next" first changes nothing, and what it waits for is not known');
    expect(await tryApp(still('[button "Roll"]'), 'apps/a', true)).toMatchObject({ wrong: ['"Roll" was pressed, and nothing on the page changed.'] });
  });

  it('takes the first form: not a search, nor a button that clears it', () => {
    expect(firstForm('[search input "Search" = ""]\n[button "Delete"]\n[text input "Task" = ""]\n[select "Room" = "Hall" options: Hall | Loft]\n[button "Clear"]\n[button "Save"]')).toEqual({
      fields: [{ kind: 'text', name: 'Task', options: [] }, { kind: 'select', name: 'Room', options: ['Hall', 'Loft'] }], button: 'Save' });
    expect(firstForm('[password input "Password" = ""]\n[button "Sign in"]')).toBeNull();
    expect(firstForm('# Nothing')).toBeNull();
  });
});

describe('OAIY using what shows only some of the entries', () => {
  type Is = { list?: 'all' | 'none'; stays?: true; search?: 'deaf' | 'works'; buttons?: true };
  const app = (is: Is = {}) => {
    let rows: Array<{ name: string; kind: string }> = [];
    let [only, word] = ['All', ''];
    const page = () => ['# Spent', '[text input "What" = ""]', '[select "Category" = "Food" options: Food | Travel]', '[button "Add"]',
      ...(is.buttons ? ['[button "All"]', '[button "Food"]'] : [`[select "Only" = "${only}" options: All | Food | Travel]`]), ...(is.search ? [`[text input "Search" = "${word}"]`] : []),
      ...rows.filter((r) => is.list === 'all' || ((only === 'All' || (r.kind === only && is.list !== 'none')) && (is.search === 'deaf' || r.name.includes(word)))).flatMap((r) => [`${r.name} ${r.kind}`, '[button "Delete"]'])].join('\n');
    return { forget() { rows = []; }, check: async () => { [only, word] = ['All', '']; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: page(), problems: [] }),
      act: async (_: unknown, actions: Array<Record<string, string>>) => {
        const put: Record<string, string> = {};
        for (const a of actions) {
          if (a.select === 'Only') { if (!(is.stays && a.value === 'All')) only = a.value!; } else if (a.fill === 'Search') word = a.value!;
          else if (a.fill ?? a.select) put[(a.fill ?? a.select)!] = a.value!;
          else if (a.click === 'Add') rows.push({ name: put.What!, kind: put.Category! });
          else if (a.click === 'Food' || a.click === 'All') only = a.click;
          else if (a.click === 'Delete') rows = rows.filter((_r, i) => i !== Number(a.nth ?? 1) - 1);
        }
        return { page: page(), problems: [], done: [] };
      } } as unknown as PreviewHost;
  };
  const trial = async (is?: Is) => (await tryApp(app(is), 'apps/spent', true)) as Trial;
  it('chooses one, looks at who is left, and takes it back', async () => {
    const good = await trial({ search: 'works' });
    expect(good.wrong).toEqual([]);
    expect(good.did).toContain('chose "Food" in "Only"');
    expect(good.did).toContain('typed "Birch" into "Search"');
    expect((await trial({ buttons: true })).did).toContain('pressed "Food"');
  });
  it('tells of rows that stay, that go and that do not come back', async () => {
    expect((await trial({ list: 'all' })).wrong.join()).toContain('chose "Food" in "Only", and "Birch" is still in the list, which does not fit that.');
    expect((await trial({ list: 'none' })).wrong.join()).toContain('"Maple" is not in the list, which does fit that.');
    expect((await trial({ stays: true })).wrong.join()).toContain('when that was taken back "Birch" did not come back');
    expect((await trial({ search: 'deaf' })).wrong.join()).toContain('typed "Birch" into "Search", and "Maple" is still in the list');
  });
});

describe('OAIY adding up', () => {
  it('sees numbers that are joined as text', async () => {
    const counts = (add: (sum: unknown, n: string) => unknown) => {
      let rows: string[] = [];
      const page = () => `[text input "Name" = ""]\n[number input "People" = ""]\n[button "Add"]\n${rows.map((r, i) => `Guest ${i + 1} (${r})`).join('\n')}\n${String(rows.reduce<unknown>(add, 0))} people`;
      return { forget() { rows = []; }, check: async () => ({ ok: true, errors: [], at: 0 }), inspect: async () => ({ page: page(), problems: [] }),
        act: async (_: unknown, actions: Array<Record<string, string>>) => { const n = actions.find((a) => a.fill === 'People')?.value; if (n) rows.push(n); return { page: page(), problems: [], done: [] }; } } as unknown as PreviewHost;
    };
    expect(((await tryApp(counts((sum, n) => `${String(sum)}${n}`), 'apps/g', false)) as Trial).wrong.join()).toContain('the page shows "06080": the numbers that were put in are joined as text');
    expect(((await tryApp(counts((sum, n) => Number(sum) + Number(n)), 'apps/g', false)) as Trial).wrong.join()).not.toContain('joined');
  });
});

describe('OAIY changing an entry with its Edit', () => {
  const app = (is: 'works' | 'deaf' | 'adds' | 'nothing' | 'forgets' | 'dead' = 'works') => {
    let rows: string[] = [];
    let saved: string[] = [];
    let at = -1;
    const page = () => ['[text input "Title" = ""]', '[button "Save"]', ...(at >= 0 ? [`[text input "Title" = "${rows[at]!}"]`, '[button "Save"]'] : []), ...rows.flatMap((r) => [r, '[button "Edit"]', '[button "Delete"]'])].join('\n');
    return { forget() { saved = []; }, check: async () => { rows = [...saved]; at = -1; return { ok: true, errors: [], at: 0 }; }, inspect: async () => ({ page: page(), problems: [] }),
      act: async (_: unknown, actions: Array<Record<string, string>>) => {
        const fill = actions.find((a) => a.fill);
        const click = actions.at(-1)!.click;
        if (click === 'Edit' && is !== 'dead') at = 0;
        else if (click === 'Delete') rows = rows.filter((_r, i) => i !== Number(actions[0]!.nth ?? 1) - 1);
        else if (fill && Number(fill.nth) === 2) { if (is === 'adds') rows.push(fill.value!); else if (is !== 'deaf') rows[at] = fill.value!; if (is !== 'deaf') at = -1; } else if (fill) rows.push(fill.value!);
        if (!(is === 'forgets' && Number(fill?.nth) === 2)) saved = [...rows];
        return { page: page(), problems: [], done: [] };
      } } as unknown as PreviewHost;
  };
  const trial = async (is?: Parameters<typeof app>[0]) => (await tryApp(app(is), 'apps/notes', true)) as Trial;
  it('sees it changed, and there when the app starts again', async () => {
    const good = await trial();
    expect(good.wrong).toEqual([]);
    expect(good.did).toContain('changed "Maple" to "Walnut" in "Title", and pressed "Save"');
  });
  it('tells of a Save nothing listens to, of one that adds another, and of an Edit that does nothing', async () => {
    expect((await trial('deaf')).wrong.join()).toContain('"Walnut" is not in the list');
    expect((await trial('adds')).wrong.join()).toContain('both are on the page now');
    expect((await trial('dead')).wrong.join()).toBe('"Edit" was pressed, and nothing on the page changed.');
    expect((await trial('forgets')).wrong.join()).toContain('Started again, it no longer has "Walnut"');
  });
});

describe('OAIY starting an app again', () => {
  const at = { check: async () => ({ ok: true, errors: [], at: 0 }) };
  it('sees a sum that was not drawn again when an entry went', async () => {
    const months = (fresh: boolean) => {
      let rows: Array<{ n: string; km: number }> = [];
      let sum = 0;
      const all = () => rows.reduce((n, r) => n + r.km, 0);
      const page = () => `[text input "Name" = ""]\n[number input "Km" = ""]\n[button "Add"]\n${rows.map((r) => `${r.n} ${r.km} km\n[button "Delete"]`).join('\n')}\nJanuary: ${sum}`;
      return { ...at, forget() { rows = []; sum = 0; }, check: async () => { sum = all(); return at.check(); }, inspect: async () => ({ page: page(), problems: [] }),
        act: async (_: unknown, actions: Array<Record<string, string>>) => {
          const [name, km] = ['Name', 'Km'].map((f) => actions.find((a) => a.fill === f)?.value);
          if (name) { rows.push({ n: name, km: Number(km) }); sum = all(); }
          else if (actions.at(-1)!.click === 'Delete') { rows = rows.filter((_r, i) => i !== Number(actions.at(-1)!.nth ?? 1) - 1); if (fresh) sum = all(); }
          return { page: page(), problems: [], done: [] };
        } } as unknown as PreviewHost;
    };
    expect(((await tryApp(months(true), 'apps/m', true)) as Trial).wrong).toEqual([]);
    expect(((await tryApp(months(false), 'apps/m', true)) as Trial).wrong.join()).toContain('After "Delete" the page showed "January: 230", and "January: 170" once it was started again');
  });
  it('misses the last sums of an app that was asked to keep them, and of no other', async () => {
    const sums = (keeps: boolean) => {
      let last: string[] = [];
      const page = () => `[number input "Km" = ""]\n[button "Convert"]\n${last.map((k) => `${k} km is ${Number(k) * 2} miles`).join('\n')}`;
      return { forget() { last = []; }, check: async () => { if (!keeps) last = []; return at.check(); }, inspect: async () => ({ page: page(), problems: [] }),
        act: async (_: unknown, actions: Array<Record<string, string>>) => { const km = actions.find((a) => a.fill)?.value; if (km) last = [km, ...last]; return { page: page(), problems: [], done: [] }; } } as unknown as PreviewHost;
    };
    const wrong = async (keeps: boolean, asked: boolean) => ((await tryApp(sums(keeps), 'apps/k', false, undefined, false, asked)) as Trial).wrong;
    expect((await wrong(false, true)).join()).toContain('It was asked to keep something');
    expect(await wrong(true, true)).toEqual([]);
    expect(await wrong(false, false)).toEqual([]);
  });
});
