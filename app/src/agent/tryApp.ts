import type { PageReport, PreviewAction, PreviewTarget } from '../preview/preview';
import { asSavedBefore, newFields } from './changedApp';
import type { PreviewHost } from './tools';

/** What came of OAIY using an app by itself. */
export interface Trial {
  /** What it did, a line for each. */
  did: string[];
  /** What did not come right, in words for the model that made it. */
  wrong: string[];
  /** What the page showed once everything was put in. */
  page: string;
  /** Whether what was put in stands on the page as a list. */
  listed?: boolean;
  /** What it showed once one row was ticked: what is counted as left has to be one less. */
  ticked?: { what: string; page: string };
  /** What it showed once a name that is there already was put in again, with another number: a sum for each name has both. */
  twice?: { what: string; page: string };
  /** What it showed when it was started again, for an app that was only pressed: whether it should be the same is not known here. */
  again?: string;
}

interface Field { kind: string; name: string; options: string[] }

/** Words that are put in, by field: none of them is a word of an app's own. */
const WORDS = [['Maple', 'Birch', 'Cedar'], ['Anna', 'Bela', 'Anna'], ['first note', 'second note', 'third note']];
/** What sorts a row, where it is typed: two rows alike, so that what is added up for each has something to add. */
const SORTS = /categor|type|kind|group|genre|tag|section|room|shelf|aisle|project|status/i;
const GROUPS = ['Red', 'Blue', 'Red'];
/** Numbers by field, so that no two answers are alike (months to save, a share of a bill); and small ones, for a field that takes no more. */
const NUMBERS = [[60, 80, 90], [5, 10, 4], [2, 4, 3]];
const SMALL = [[4, 2, 3], [2, 3, 4], [3, 4, 2]];
/** Dates by field: from the one to the other is never the same number of days. */
const DATES = [['2027-01-01', '2027-01-02', '2027-01-03'], ['2027-01-11', '2027-02-02', '2027-03-15']];

/** A line of the page's description that is a field: what was typed there is not yet on the page. */
const isField = (line: string) => /^\[(?:[\w-]+ input|text area|select|multi-select|slider|editable) "/.test(line);
const shownOn = (page: string) => page.split('\n').filter((line) => !isField(line)).join('\n');
/** What a page shows once these are put in: its words, and what stands in a field that is not what was typed there (a converter's answer). */
const answerOn = (page: string, put: PreviewAction[]) => {
  const typed = new Set((put as ReadonlyArray<Record<string, unknown>>).map((a) => `"${String(a.fill ?? a.select)}" = "${String(a.value)}"`));
  return page.split('\n').filter((line) => !isField(line) || (!/^\[[\w -]+ "[^"]*" = "[^"]*" options/.test(line) && !/ = ""\]/.test(line) && ![...typed].some((t) => line.includes(t)))).join('\n');
};
const has = (page: string, word: string) => shownOn(page).toLowerCase().includes(word.toLowerCase());
const DELETES = /^(?:(?:delete|remove|del|erase|discard)\b(?!.*\b(?:all|everything|done|completed|ticked)\b)|[×✕✖✗❌🗑xX]\uFE0F?$)/iu;

interface Button { text: string; click: string }
const buttonOn = (line: string): Button | null => {
  const m = /^\[button "([^"]*)"(?: named "([^"]*)")?\]/.exec(line);
  return m ? { text: m[1]!, click: m[2] || m[1]! } : null;
};
const isDisabled = (line: string) => line.includes('] (disabled)');
/** A page's buttons that delete a row (a line that stands there more than once is so many of them). */
const deletesOn = (page: string): Button[] =>
  page.split('\n').flatMap((line) => {
    const b = buttonOn(line);
    return b && !isDisabled(line) && (DELETES.test(b.text) || DELETES.test(b.click)) ? Array.from({ length: Number(/\(×(\d+), one after another\)$/.exec(line)?.[1] ?? 1) }, () => b) : [];
  });
/** A button that is for the whole list. */
const FOR_ALL = /^\W*(?:clear|delete|remove|empty|erase)\b.*\b(?:all|list|everything|done|completed?|ticked|checked|bought|finished)\b|^\W*clear\W*$/i;
/** The lines of a page that another does not have. */
const newOn = (page: string, before: string) => {
  const had = new Set(before.split('\n'));
  return shownOn(page).split('\n').filter((line) => !had.has(line)).join('\n');
};
const ticked = (page: string) => page.split('\n').filter((line) => /^\[x\] (?:checkbox|switch)/.test(line)).length;

/** The first form of a page: its fields in order, and the button after them (one may be there to press only once they are filled in). */
export function firstForm(page: string): { fields: Field[]; button: string | null } | null {
  const fields: Field[] = [];
  for (const line of page.split('\n')) {
    if (isField(line) && /\] \((?:read-only|disabled)\)/.test(line)) continue;
    const m = /^\[([\w-]+) (?:input|area) "([^"]*)"|^\[(select) "([^"]*)" = "[^"]*" options: (.*)\]$/.exec(line);
    if (m) {
      const name = m[2] ?? m[4] ?? '';
      if (/\b(?:search|filter|find|sort|show)\b/i.test(name) || !name) continue;
      const kind = m[3] ?? m[1]!;
      if (kind === 'password' || kind === 'file' || kind === 'email') return null;
      fields.push({ kind, name, options: m[5]?.split(' | ') ?? [] });
      continue;
    }
    const button = fields.length ? buttonOn(line) : null;
    if (button && !DELETES.test(button.text) && !/^(?:clear|reset|cancel|close|back|menu|start (?:again|over))\b/i.test(button.text)) return { fields, button: button.click };
  }
  return fields.length ? { fields, button: null } : null;
}

/** How often the whole form stands on a page: its button and each of its fields. */
const formsOn = (page: string, form: { fields: Field[]; button: string | null }) => {
  const lines = page.split('\n');
  const often = (is: (line: string) => boolean) => lines.filter(is).reduce((n, line) => n + Number(/\(×(\d+), one after another\)$/.exec(line)?.[1] ?? 1), 0);
  return Math.min(...form.fields.map((f) => often((line) => isField(line) && line.includes(` "${f.name}" = `))), ...(form.button ? [often((line) => buttonOn(line)?.click === form.button)] : []));
};

/** The first error that an action raised. */
const raisedIn = (report: PageReport) => report.problems.find((p) => p.level === 'error' && (report.since === undefined || p.at >= report.since))?.message.slice(0, 300);

/** What is put into each field the `i`th time. */
function entry(fields: Field[], i: number, small: boolean, past = false): PreviewAction[] {
  let words = 0;
  let numbers = 0;
  let dates = 0;
  const number = (name: string) => String((small || /\b(?:score|rating|stars?|out of)\b/i.test(name) ? SMALL : NUMBERS)[numbers++ % 3]![i]!);
  return fields.flatMap((field): PreviewAction[] => {
    const put = (value: string): PreviewAction[] => [{ fill: field.name, value }];
    if (field.kind === 'select') {
      // (past the first, where that is the field's own name and no choice: "Day")
      const real = field.options.filter((o) => o && !/^(?:[-–—.…\s]*$|(?:select|choose|pick|all|any)\b|[-–—])/i.test(o)).slice(past ? 1 : 0);
      return real.length ? [{ select: field.name, value: real[GROUPS[i] === 'Red' ? 0 : Math.min(1, real.length - 1)]! }] : [];
    }
    if (field.kind === 'number' || field.kind === 'range') return put(number(field.name));
    if (field.kind === 'date') return put(DATES[dates++ ? 1 : 0]![i]!);
    if (field.kind === 'time') return put(`09:0${i + 1}`);
    if (field.kind === 'month') return put(`2027-0${i + 1}`);
    if (field.kind === 'text' || field.kind === 'search') return put(SORTS.test(field.name) ? GROUPS[i]! : /amount|price|cost|how (?:many|much)|number|quantity|total|percent|score|rating/i.test(field.name) ? number(field.name) : WORDS[words++ % 3]![i]!);
    return [];
  });
}

const inWords = (actions: PreviewAction[]) => (actions as ReadonlyArray<Record<string, unknown>>).map((a) => (a.fill ?? a.select ? `${String(a.fill ?? a.select)}: ${String(a.value)}` : '')).filter(Boolean).join(', ');

const STARTS = /^\W*(?:start|begin|go|play|resume|continue)\b(?!.*\b(?:again|over|new|game|quiz)\b)/i;
const PAUSES = /^\W*(?:pause|stop|hold)\b/i;
/** The times a page shows ("04:59"), in order, and one of them in seconds. */
const clocksOn = (page: string) => shownOn(page).match(/(?<![\d:])\d{1,3}:\d{2}(?::\d{2})?(?![\d:])/g) ?? [];
const inSeconds = (clock: string) => clock.split(':').reduce((n, part) => n * 60 + Number(part), 0);

/**
 * An app with a time that runs: started, paused, and let go on. Ajax's timer went on after Pause, and then could not be
 * started any more, and it said that it had tried both. Null for an app that is not one.
 */
async function startAndPause(preview: PreviewHost, app: PreviewTarget, empty: string, start: () => Promise<string | null>, signal?: AbortSignal): Promise<Trial | null> {
  const button = (page: string, is: RegExp) => page.split('\n').filter((line) => !isDisabled(line)).map(buttonOn).find((b) => b && is.test(b.text));
  const go = button(empty, STARTS);
  if (!go) return null;
  // (a number it begins with is left as it is)
  const open = (firstForm(empty)?.fields ?? []).filter((f) => f.kind === 'number' && new RegExp(`" = "0?"\\]`).test(empty.split('\n').find((line) => line.includes(` "${f.name}" = `)) ?? ''));
  const wait = async () => (await preview.act(app, [{ wait: 1_600 }], signal)).page;
  const began = await preview.act(app, [...entry(open, 0, true), { click: go.click }], signal);
  const hold = began.error ? undefined : button(began.page, PAUSES);
  if (!hold || !clocksOn(began.page).length) return null;
  const did = [`pressed "${go.click}"`];
  const first = clocksOn(began.page);
  const running = await wait();
  const then = clocksOn(running);
  const tell = async (wrong: string[], page: string): Promise<Trial> => ({ did, wrong, page, ...(wrong.length ? {} : { again: (await start()) ?? undefined }) });
  if (running === began.page) return tell([`"${go.click}" was pressed, and the time stays at ${first[0]}.`], running);
  const runs = first.flatMap((clock, i) => (then.length === first.length && then[i] !== clock ? [i] : []));
  if (!runs.length) return null;
  const at = (clocks: string[]) => clocks[runs[0]!] ?? '';
  did.push(`saw it go from ${at(first)} to ${at(then)}`);
  const held = await preview.act(app, [{ click: hold.click }], signal);
  if (held.error) return tell([], running);
  did.push(`pressed "${hold.click}"`);
  const paused = await wait();
  const [stood, stands] = [clocksOn(held.page), clocksOn(paused)];
  if (stands.length === stood.length && runs.every((i) => stands[i] !== stood[i])) return tell([`"${hold.click}" was pressed, and the time goes on: ${at(stood)}, and a moment later ${at(stands)}.`], paused);
  // (Stop may be the end of it, where there is no other button to set it back)
  if (!(/pause/i.test(hold.text) || button(paused, /^\W*(?:reset|clear|restart)\b/i)) || !at(stands)) return tell([], paused);
  const on = button(paused, /^\W*(?:resume|continue)\b/i) ?? button(paused, STARTS);
  if (!on) return tell(paused.split('\n').some((line) => isDisabled(line) && STARTS.test(buttonOn(line)?.text ?? '')) ? [`Once "${hold.click}" was pressed, "${go.click}" is disabled: it cannot be made to go on.`] : [], paused);
  const again = await preview.act(app, [{ click: on.click }], signal);
  if (again.error || !at(clocksOn(again.page))) return tell([], paused);
  did.push(`pressed "${on.click}" to go on`);
  const down = inSeconds(at(then)) < inSeconds(at(first));
  const [left, now] = [at(stands), at(clocksOn(again.page))];
  if (down ? inSeconds(now) > inSeconds(left) : inSeconds(now) < inSeconds(left)) return tell([`It was paused at ${left}, and "${on.click}" began again at ${now}: after a pause it has to go on from where it was. Count from the time that had run: where it is started, begin = Date.now() - elapsed, and not begin = Date.now().`], again.page);
  const last = await wait();
  return tell(at(clocksOn(last)) === now ? [`After "${hold.click}", "${on.click}" was pressed, and the time stays at ${now}.`] : [], last);
}

/**
 * An app with nothing to fill in: its first button pressed three times (an answer chosen first, where there is one to
 * choose), and the app started again. What that should do is not known here.
 */
async function pressOnly(preview: PreviewHost, app: PreviewTarget, empty: string, start: () => Promise<string | null>, signal?: AbortSignal): Promise<Trial | string> {
  const button = empty.split('\n').filter((line) => !isDisabled(line)).map(buttonOn).find((b) => b && !DELETES.test(b.text) && !/^(?:clear|reset|undo|cancel|close|back|menu)\b|^[-–−]/i.test(b.text));
  if (!button) return 'it has nothing OAIY can fill in or press';
  const did: string[] = [];
  let page = empty;
  for (let i = 0; i < 3; i++) {
    const answer = /^\[ \] radio "([^"]+)"/m.exec(page)?.[1];
    const report = await preview.act(app, [...(answer ? [{ click: answer }] : []), { click: button.click }], signal);
    if (report.error) break;
    did.push(`${answer ? `chose "${answer}" and ` : ''}pressed "${button.click}"`);
    page = report.page;
    const raised = raisedIn(report);
    if (raised) return { did, wrong: [`Pressing "${button.click}" raised an error: ${raised}`], page };
  }
  if (!did.length) return 'its first button could not be pressed';
  // (one that waits for another button, a quiz's answer say, is right to do nothing)
  if (page === empty && empty.split('\n').filter((line) => buttonOn(line) || /^\[clickable /.test(line)).length > 1) return `pressing "${button.click}" first changes nothing, and what it waits for is not known`;
  return { did, wrong: page === empty ? [`"${button.click}" was pressed, and nothing on the page changed.`] : [], page, again: (await start()) ?? undefined };
}

/**
 * Use an app as its person will, from empty: put three things in, tick one, start it again, delete one, start it again.
 * A model that made an app says that it works: Ajax 9B said so of fifteen in thirty-one that did not save, or whose
 * Delete did nothing. What is told here is what was seen. Where there is no form to fill in, or it did not take
 * what was put in (an answer it wants in its own way), nothing is said of the app, only why it was not tried.
 *
 * An app that was made just now is left empty: what its maker had put in to try it is forgotten. One that was there
 * before (`changed`) has what it saved set aside meanwhile and put back, and is then looked at once more with that in it.
 * `saves`: whether its code keeps anything; `asked`: whether it was asked to.
 */
export async function tryApp(preview: PreviewHost, root: string, saves: boolean, signal?: AbortSignal, changed: false | { knew: ReadonlySet<string>; deleteMoved?: boolean } = false, asked = false): Promise<Trial | string> {
  const app: PreviewTarget = { kind: 'app', root };
  if (!preview.forget || (changed && !preview.setAside)) return 'there is no preview to try it in';
  const aside = changed ? preview.setAside!(app) : null;
  /** What is wrong with the app once it is started with what is saved in it now. */
  const withWhatIsSaved = async (): Promise<string | null> => {
    const started = await preview.check(app, signal);
    if (!started.ok || started.kept) return `it does not start: ${started.errors.slice(0, 2).join('; ').slice(0, 400)}`;
    const odd = oddOn((await preview.inspect(app, signal)).page);
    return odd && `the page shows ${odd}`;
  };
  let fields = new Map<string, unknown>();
  const lacks = () => {
    const names = [...fields.keys()];
    if (!names.length) return 'What was saved then has none of what is new: where that is missing, leave it out of the line or give it a value. Never delete what is saved.';
    const or = (name: string) => `(row.${name} ?? ${typeof fields.get(name) === 'number' ? (/qty|quant|count|many|number|pieces|people/i.test(name) ? 1 : 0) : "''"})`;
    return `The form is right, and so is what it saves now. But entries that were saved before have no ${names.map((n) => `"${n}"`).join(', ')}. So give ${names.length > 1 ? 'those values' : 'it a value'} everywhere the code reads ${names.length > 1 ? 'them' : 'it'}, such as ${names.slice(0, 2).map(or).join(' and ')} in place of row.${names[0]}. Never delete what is saved.`;
  };
  let trial: Trial | string;
  try {
    trial = await useApp(preview, app, saves || asked, signal, asked);
    if (changed && preview.saved) fields = newFields(preview.saved(app), changed.knew);
    if (changed && changed.deleteMoved && typeof trial !== 'string' && !trial.wrong.length && trial.listed && !deletesOn(trial.page).length) trial.wrong.push('The entries are on the page, and none has a Delete beside it: your change took it away, or shows it only once something else is pressed. It was not asked for. Draw it on every row, as before.');
    // (where the person has nothing in it here, they may elsewhere: what was just put in, as the app saved it before)
    if (changed && !aside!.had && typeof trial !== 'string' && !trial.wrong.length && preview.saved && preview.save) {
      const before = asSavedBefore(preview.saved(app), changed.knew);
      if (before) {
        preview.save(app, before);
        const bad = await withWhatIsSaved();
        if (bad) trial.wrong.push(`Started with entries as the app saved them before the change, ${bad}. ${lacks()}`);
        else trial.did.push('started it with entries as it saved them before the change');
      }
    }
  } finally {
    if (aside) aside.putBack();
    else preview.forget(app);
  }
  if (signal?.aborted) return trial;
  if (!aside?.had || typeof trial === 'string' || trial.wrong.length) {
    await preview.check(app, signal).catch(() => null);
    return trial;
  }
  const bad = await withWhatIsSaved().catch(() => null);
  if (bad) trial.wrong.push(`With what was saved in it before the change, ${bad}. ${lacks()}`);
  else trial.did.push('looked at it with what had been saved before the change');
  return trial;
}

/** The numbers of a field as one after the other on the page ("06080" of 60 and 80), where they should have been added up. */
function joined(page: string, empty: string, entries: PreviewAction[][], fields: Field[]): string | null {
  const shown = newOn(page, empty).split('\n').filter((line) => !isField(line)).join('\n');
  for (const field of fields.filter((f) => f.kind === 'number')) {
    const put = (entries as unknown as Array<Array<Record<string, unknown>>>).map((actions) => String(actions.find((a) => a.fill === field.name)?.value ?? ''));
    const found = put.every(Boolean) && new RegExp(`(?<![\\d.,])0?${put.join('')}(?![\\d])`).exec(shown)?.[0];
    if (found && put.join('').length > 3) return found;
  }
  return null;
}

/** A value that was not read from where the code looks for it, as a page shows it. */
const oddOn = (text: string): string | null => {
  for (const line of text.split('\n')) {
    const word = /\bundefined\b|\bNaN\b|\[object \w+\]|\bInvalid Date\b/.exec(line)?.[0];
    if (word) return `"${word}" in "${line.slice(0, 120)}"`;
  }
  return null;
};

/**
 * A choice that shows only some of the entries, or a box to search in: each used once, and put back. Asked to show one
 * category and the total of it, Ajax had the total right, left every row in the list, and read the total as the proof.
 * `names` are the entries as they were put in, each with what was chosen for it.
 */
async function sift(preview: PreviewHost, app: PreviewTarget, empty: string, full: string, names: string[], entries: PreviewAction[][], signal?: AbortSignal): Promise<Pick<Trial, 'did' | 'wrong'>> {
  const did: string[] = [];
  const wrong: string[] = [];
  if (names.length < 3 || names.some((name) => !has(full, name))) return { did, wrong };
  const chosen = (entries as unknown as Array<Array<Record<string, unknown>>>).map((put) => put.flatMap((a) => (a.select ? [String(a.value)] : [])));
  const inForm = new Set((entries[0] as unknown as Array<Record<string, unknown>>).map((a) => String(a.select ?? a.fill)));
  const alone = (name: string) => full.split('\n').filter((line) => isField(line) && line.includes(` "${name}" = `)).length === 1;
  const use = async (said: string, actions: PreviewAction[], fits: (i: number) => boolean, back: PreviewAction[]): Promise<void> => {
    const report = await preview.act(app, actions, signal);
    if (report.error) return;
    did.push(said);
    const raised = raisedIn(report);
    const [still, went] = [names.find((name, i) => !fits(i) && has(report.page, name)), names.find((name, i) => fits(i) && !has(report.page, name))];
    if (raised) wrong.push(`${said}: that raised an error: ${raised}`);
    else if (still) wrong.push(`${said}, and "${still}" is still in the list, which does not fit that. The list has to be drawn from the entries that fit, and drawn again at each change, and not only the sums.`);
    else if (went) wrong.push(`${said}, and "${went}" is not in the list, which does fit that.`);
    const after = await preview.act(app, back, signal);
    const lost = names.find((name) => !has(after.page, name));
    if (!wrong.length && !after.error && lost) wrong.push(`${said}, and when that was taken back "${lost}" did not come back into the list.`);
  };
  for (const line of full.split('\n')) {
    const list = /^\[select "([^"]+)" = "([^"]*)" options: (.*)\]$/.exec(line);
    const button = list || !empty.split('\n').includes(line) ? null : buttonOn(line);
    const options = list ? list[3]!.split(' | ') : button ? [button.text] : [];
    const at = chosen[0]?.findIndex((value, n) => options.includes(value) && chosen.some((others) => others[n] !== value)) ?? -1;
    if (wrong.length || at < 0 || (list && (inForm.has(list[1]!) || !alone(list[1]!)))) continue;
    const value = chosen[0]![at]!;
    const all = list ? null : empty.split('\n').map(buttonOn).find((b) => b && /^(?:show )?(?:all|everything)\b/i.test(b.text));
    if (!list && !all) continue;
    await use(list ? `chose "${value}" in "${list[1]}"` : `pressed "${button!.click}"`, [list ? { select: list[1]!, value } : { click: button!.click }], (i) => chosen[i]![at] === value, [list ? { select: list[1]!, value: list[2]! } : { click: all!.click }]);
    if (did.length) break;
  }
  const search = /^\[(?:text|search) input "([^"]*\b(?:search|find|filter)\b[^"]*)" = ""\]$/im.exec(empty)?.[1];
  if (search && !wrong.length && alone(search)) {
    const press = empty.split('\n').map(buttonOn).find((b) => b && /^\W*(?:search|find|filter)\b/i.test(b.text));
    const then: PreviewAction = press ? { click: press.click } : { key: 'Enter' };
    await use(`typed "${names[1]}" into "${search}"`, [{ fill: search, value: names[1]! }, then], (i) => i === 1, [{ fill: search, value: '' }, then]);
  }
  return { did, wrong };
}

const EDITS = /^\W*(?:edit|change|rename|modify)\b|^[✎✏🖉]/iu;
const SAVES = /^\W*(?:save|update|done|ok|apply|confirm|change)\b|^[✓✔]/iu;
/** What a name is changed to, which none of those that are put in is called. */
const CHANGED = 'Walnut';

/**
 * The Edit of a row: pressed, the name changed, and saved. Ajax made a place to change a note, with a Save that nothing
 * listened to, and said that it had seen it work. Gives the name that was changed, where that came right.
 */
async function change(preview: PreviewHost, app: PreviewTarget, full: string, names: string[], button: string | null, signal?: AbortSignal): Promise<Pick<Trial, 'did' | 'wrong'> & { changed?: string; page?: string }> {
  const buttons = (page: string) => page.split('\n').filter((line) => !isDisabled(line)).map(buttonOn).filter((b) => !!b);
  const edit = buttons(full).find((b) => EDITS.test(b.text));
  const did: string[] = [];
  if (!edit || names.length < 2 || names.some((name) => !has(full, name))) return { did, wrong: [] };
  const open = await preview.act(app, [{ click: edit.click }], signal);
  if (open.error) return { did, wrong: [] };
  did.push(`pressed "${edit.click}"`);
  const raised = raisedIn(open);
  if (raised) return { did, wrong: [`Pressing "${edit.click}" raised an error: ${raised}`] };
  if (open.page === full) return { did, wrong: [`"${edit.click}" was pressed, and nothing on the page changed.`] };
  // (the field that has the name in it now; of two with one label, the how manieth it is)
  const field = (line: string) => /^\[(?:text|search) (?:input|area) "([^"]+)" = "([^"]*)"\]$/.exec(line);
  const fields = open.page.split('\n').map(field).filter((m) => !!m);
  const held = fields.find((m) => names.includes(m[2]!));
  if (!held) return { did, wrong: [] };
  const name = held[2]!;
  const had = buttons(full).map((b) => b.click);
  const save = buttons(open.page).find((b) => SAVES.test(b.text) && !had.includes(b.click)) ?? buttons(open.page).find((b) => SAVES.test(b.text)) ?? buttons(open.page).find((b) => b.click === button);
  const press: PreviewAction = save ? { click: save.click } : { key: 'Enter' };
  const nth = fields.filter((m) => m[1] === held[1]).indexOf(held) + 1;
  const report = await preview.act(app, [{ fill: held[1]!, value: CHANGED, ...(nth > 1 ? { nth } : {}) }, press], signal);
  if (report.error) return { did, wrong: [] };
  did.push(`changed "${name}" to "${CHANGED}" in "${held[1]}", and pressed ${save ? `"${save.click}"` : 'Enter'}`);
  const broke = raisedIn(report);
  const shown = report.page.split('\n').filter((line) => !isField(line)).join('\n');
  const wrong = broke ? [`Saving what was changed with "${edit.click}" raised an error: ${broke}`]
    : !has(shown, CHANGED) ? [`"${edit.click}" was pressed on "${name}", "${CHANGED}" put in "${held[1]}", and ${save ? `"${save.click}"` : 'Enter'} pressed: "${CHANGED}" is not in the list. What saves the change has to change that entry, keep it, and draw the list again.`]
      : has(shown, name) ? [`"${name}" was changed to "${CHANGED}" with "${edit.click}", and both are on the page now: the entry itself has to be changed, not another one added.`] : [];
  return { did, wrong, ...(wrong.length ? {} : { changed: name, page: report.page }) };
}

/**
 * A number that a page goes on showing as it was, until the app starts again: the same lines, with another number in
 * one. Ajax drew the total of each month when something was added, and not when something was deleted.
 */
function stale(before: string, after: string): string | null {
  const [was, is] = [before, after].map((page) => shownOn(page).split('\n').filter(Boolean));
  const bare = (line: string) => line.replace(/\d[\d.,]*/g, '#');
  if (was!.length !== is!.length || was!.some((line, i) => bare(line) !== bare(is![i]!))) return null;
  // (a time of day, or how long ago, is another each time)
  const i = was!.findIndex((line, n) => line !== is![n] && !/\d:\d\d|\b(?:seconds?|minutes?|ago|now)\b/i.test(line));
  return i < 0 ? null : `"${was![i]!.slice(0, 80)}", and "${is![i]!.slice(0, 80)}" once it was started again`;
}

/** The name on the row of the first Delete, where every row has one name and then its Delete; null where that is not so. */
function rowOfFirst(page: string, names: string[]): string | null {
  return rowNames(page, names)?.[0] ?? null;
}
const rowOfLast = (page: string, names: string[]) => rowNames(page, names)?.at(-1) ?? null;
function rowNames(page: string, names: string[]): string[] | null {
  const segments: string[][] = [[]];
  for (const line of shownOn(page).split('\n')) {
    const b = buttonOn(line);
    if (b && /\(×\d+, one after another\)$/.test(line)) return null;
    if (b && (DELETES.test(b.text) || DELETES.test(b.click))) segments.push([]);
    else segments.at(-1)!.push(...names.filter((name) => line.toLowerCase().includes(name.toLowerCase())));
  }
  const rest = segments.pop()!;
  if (rest.length || segments.length < 2 || segments.slice(1).some((found) => new Set(found).size !== 1)) return null;
  const first = segments[0]!.at(-1);
  return first ? [first, ...segments.slice(1).map((found) => found[0]!)] : null;
}

async function useApp(preview: PreviewHost, app: PreviewTarget, saves: boolean, signal?: AbortSignal, asked = false): Promise<Trial | string> {
  const did: string[] = [];
  const wrong: string[] = [];
  const start = async () => {
    const started = await preview.check(app, signal);
    if (!started.ok || started.kept) return null;
    return (await preview.inspect(app, signal)).page;
  };
  preview.forget!(app);
  const empty = await start();
  const form = empty === null ? null : firstForm(empty);
  if (empty === null) return 'it does not start';
  const clock = await startAndPause(preview, app, empty, start, signal);
  if (clock) return clock;
  // (one that only looked like it was pressed, and begins anew)
  if (empty.split('\n').some((line) => !isDisabled(line) && STARTS.test(buttonOn(line)?.text ?? ''))) {
    preview.forget!(app);
    await start();
  }
  if (!form) return await pressOnly(preview, app, empty, start, signal);
  const pages: string[] = [];
  const answers: string[] = [];
  let entries = [0, 1, 2].map((i) => entry(form.fields, i, false));
  if (!entries[0]!.length) return 'its form has nothing OAIY can fill in';
  const press: PreviewAction = form.button ? { click: form.button } : { key: 'Enter' };
  const pressed = form.button ? `"${form.button}"` : 'Enter';
  for (let i = 0; i < 3; i++) {
    let put = entries[i]!;
    let report: PageReport = await preview.act(app, [...put, press], signal);
    // (too large for it, as the browser says or as the page does: "enter a number from 1 to 20")
    const limits = /\b(?:less|greater|between|at most|no more|valid value|too (?:large|big|high)|from \d+ to \d+|\d+ ?(?:-|–|to) ?\d+)\b/i;
    if (!i && form.fields.some((f) => f.kind === 'number') && ((/did not send the form\./.test(report.done?.at(-1) ?? '') && limits.test(report.done!.at(-1)!)) || newOn(report.page, empty).split('\n').some((line) => /\b(?:enter|choose|pick|must|has to|between|invalid|valid|only)\b/i.test(line) && limits.test(line)))) {
      entries = [0, 1, 2].map((n) => entry(form.fields, n, true));
      put = entries[0]!;
      report = await preview.act(app, [...put, press], signal);
    }
    if (!i && form.fields.some((f) => f.kind === 'select' && f.options.length > 1) && /did not send the form\..*\bselect an item\b/i.test(report.done?.at(-1) ?? '')) {
      entries = [0, 1, 2].map((n) => entry(form.fields, n, false, true));
      put = entries[0]!;
      report = await preview.act(app, [...put, press], signal);
    }
    const said = report.done?.at(-1) ?? '';
    if (/\bdisabled\b/.test(report.error ?? '') && form.button && report.page.split('\n').some((line) => isDisabled(line) && buttonOn(line)?.click === form.button)) {
      wrong.push(`${inWords(put)} was put in, and ${pressed} is still disabled: it cannot be pressed.`);
      return { did, wrong, page: report.page };
    }
    // (one that shows its answer in the form's place: nothing is wrong with that)
    if (report.error && pages.length) return { did, wrong, page: report.page || pages.at(-1)! };
    // (it was not taken: a field that was not filled as it wants to be is this trial's fault, not the app's)
    if (report.error) return `it could not be used: ${report.error.slice(0, 200)}`;
    // (one that empties its fields as the button is clicked has taken it, and the browser then misses what was in them)
    const refused = /did not send the form\. (.*)$/.exec(said)?.[1] ?? /.*\b(?:invalid|required|must (?:be|have)|please (?:enter|fill|choose|select|provide))\b.*/i.exec(newOn(report.page, pages.at(-1) ?? empty))?.[0];
    if (refused && newOn(report.page, pages.at(-1) ?? empty).split('\n').filter((line) => line && line !== refused).length === 0) return pages.length ? { did, wrong, page: pages.at(-1)! } : `it did not take what OAIY put in (${refused.slice(0, 160)})`;
    did.push(`put in ${inWords(put)}, and pressed ${pressed}`);
    const raised = raisedIn(report);
    pages.push(report.page);
    answers.push(answerOn(report.page, put));
    const odd = oddOn(newOn(report.page, empty));
    if (raised) wrong.push(`Pressing ${pressed} raised an error: ${raised}`);
    else if (odd) wrong.push(`After ${pressed} was pressed, the page shows ${odd}: a value is not read from where the code looks for it.`);
    else if (i && joined(report.page, empty, entries.slice(0, i + 1), form.fields)) wrong.push(`After ${pressed} was pressed, the page shows "${joined(report.page, empty, entries.slice(0, i + 1), form.fields)}": the numbers that were put in are joined as text, not added up. What is read from a field is text: keep Number(field.value), and add up Number(…) of what was saved before.`);
    else if (i === 0 && answers[0] === answerOn(empty, put)) wrong.push(`After ${pressed} was pressed, nothing on the page shows that anything was put in.`);
    // (the days until a date that has gone by may be said the same way for each)
    else if (i === 2 && !form.fields.some((f) => f.kind === 'date') && answers[2] === answers[1] && answers[2] === answers[0]) wrong.push(`The page shows the same for all three that were put in: it stays at what the first one showed.`);
    const forms = formsOn(report.page, form);
    if (i === 2 && formsOn(empty, form) === 1 && forms > 2) wrong.push(`The form is on the page ${forms} times now: each time ${pressed} is pressed it is drawn again below the last one. Draw in place of what was there, not after it.`);
    if (wrong.length) return { did, wrong, page: report.page };
  }
  const full = pages[2]!;
  const names = (entries as unknown as Array<Array<Record<string, unknown>>>).map((put) => String(put.find((a) => WORDS[0]!.includes(String(a.value)))?.value ?? '')).filter(Boolean);
  const seen = names.filter((name) => has(pages[names.indexOf(name)]!, name));
  const rows = deletesOn(full).length;
  // (an app that works something out keeps no list: what follows is of lists)
  if (rows < 2 && names.filter((name) => has(full, name)).length < 2) {
    // (what was to be kept, of an app that works something out: the last five sums were a list in memory)
    const shown = asked && !wrong.length ? newOn(full, empty).split('\n').filter((line) => /\d/.test(line)) : [];
    const page = shown.length ? await start() : null;
    if (page !== null) {
      did.push('started it again');
      if (!shown.some((line) => page.includes(line))) wrong.push(`It was asked to keep something, and started again the page has nothing left of what was put in ("${shown[0]!.slice(0, 80)}"): keep it with localStorage.setItem(…) at every change, and read and draw it when the app starts.`);
    }
    return { did, wrong, page: full };
  }
  const gone = seen.filter((name) => !has(full, name));
  if (gone.length) wrong.push(`"${gone[0]}" was on the page, and went when the next was put in.`);
  for (const name of names.filter((n) => !seen.includes(n)).slice(0, 1)) wrong.push(`"${name}" was put in, and shows nowhere on the page.`);
  // (a field whose values are neither shown nor saved: Ajax put a day in the form, and never read it)
  const stores = !wrong.length && saves && preview.saved ? JSON.stringify(preview.saved(app)).toLowerCase() : '';
  if (names.some((name) => stores.includes(name.toLowerCase()))) {
    for (const field of form.fields.filter((f) => /^(?:select|text|number)$/.test(f.kind))) {
      const values = (entries as unknown as Array<Array<Record<string, unknown>>>).map((put) => put.find((a) => (field.kind === 'select' ? a.select : a.fill) === field.name)?.value).filter((v) => v !== undefined).map(String);
      if (!values.length || values.some((v) => stores.includes(v.toLowerCase()) || newOn(full, empty).split('\n').some((line) => !isField(line) && line.toLowerCase().includes(v.toLowerCase())))) continue;
      wrong.push(`"${values[0]}" was put in "${field.name}", and it is neither on the page nor in what the app saves: the code does not read that field when ${pressed} is pressed. Keep it with the entry, and show it.`);
      break;
    }
  }
  if (!wrong.length) {
    const sifted = await sift(preview, app, empty, full, names, entries, signal);
    did.push(...sifted.did);
    wrong.push(...sifted.wrong);
    if (wrong.length) return { did, wrong, listed: true, page: full };
  }
  const first = names[0];
  let now = full;
  if (!wrong.length) {
    const edited = await change(preview, app, full, names, form.button, signal);
    did.push(...edited.did);
    wrong.push(...edited.wrong);
    if (wrong.length) return { did, wrong, listed: true, page: full };
    if (edited.changed) names[names.indexOf(edited.changed)] = CHANGED;
    if (edited.page) now = edited.page;
  }

  let afterTick: Trial['ticked'];
  const box = /^\[ \] (?:checkbox|switch) "([^"]+)"/m.exec(now.split('\n').filter((line) => !empty.includes(line)).join('\n'))?.[1];
  if (box) {
    const report = await preview.act(app, [{ click: box }], signal);
    if (!report.error) {
      did.push(`ticked "${box}"`);
      const hit = names.find((name) => has(box, name));
      const kept = preview.saved ? JSON.stringify(preview.saved(app)).toLowerCase() : '';
      // (one that puts what is ticked out of sight has done as it should)
      if (report.page === now) wrong.push(`"${box}" was clicked to tick it, and is not ticked.`);
      // (out of sight is one thing, and no longer saved another: a click on the list that deletes took a click on the box too)
      else if (hit && !has(report.page, hit) && !kept.includes(hit.toLowerCase()) && names.some((name) => name !== hit && kept.includes(name.toLowerCase()))) wrong.push(`"${box}" was clicked to tick it, and the entry was deleted: what listens for clicks on Delete takes the clicks on the box too. Ask for the button itself: if (event.target.closest('button')) ….`);
      // (it counted, and the box was drawn again empty: a person cannot see who is ticked)
      else if (ticked(report.page) <= ticked(now) && report.page.split('\n').filter((line) => /^\[ \] (?:checkbox|switch) /.test(line)).length >= now.split('\n').filter((line) => /^\[ \] (?:checkbox|switch) /.test(line)).length) wrong.push(`"${box}" was clicked to tick it. The page changed, and the box is drawn again without its tick: draw it from what is kept of its entry (<input type="checkbox" \${row.done ? 'checked' : ''}>, or box.checked = row.done).`);
      else afterTick = { what: box, page: report.page };
      now = report.page;
    }
  }
  const count = (page: string) => Math.max(deletesOn(page).length, names.filter((name) => has(page, name)).length);
  const again = async (after: string) => {
    const page = await start();
    if (page === null) return null;
    did.push(`started it again${after ? ` ${after}` : ''}`);
    return page;
  };
  if (saves) {
    const page = await again('');
    if (page !== null) {
      const lost = names.filter((name) => has(now, name) && !has(page, name));
      if (lost.length || count(page) < count(now)) wrong.push(`Started again, it no longer has ${lost.length ? lost.map((n) => `"${n}"`).join(', ') : 'what was put in'}: what is saved has to be read and drawn when the app starts, and every change has to be saved.`);
      else if (ticked(page) < ticked(now)) wrong.push('Started again, what was ticked is not ticked any more: that change is not saved.');
      else if (stale(now, page)) wrong.push(`With what was put in${did.some((d) => d.startsWith('ticked')) ? ' and ticked' : ''}, the page showed ${stale(now, page)}: that part is not drawn again after every change. Draw it in the same function as the list.`);
      now = page;
    }
  }
  const remove = deletesOn(now)[0];
  if (remove && count(now) > 1) {
    const before = count(now);
    const [was, row] = [now, rowOfFirst(now, names)];
    const report = await preview.act(app, [{ click: remove.click }], signal);
    // (one that asks first, with a button or a question that was not there, is left at its question)
    const asks = newOn(report.page, now).split('\n').some((line) => !!buttonOn(line) || /\?$/.test(line));
    if (!report.error && !asks) {
      did.push(`pressed "${remove.click}" on the first`);
      const left = count(report.page);
      const raised = raisedIn(report);
      now = report.page;
      if (left === before) wrong.push(`"${remove.click}" was pressed, and nothing was deleted.${raised ? ` It raised an error: ${raised}` : ''}`);
      else if (left < before - 1) wrong.push(`"${remove.click}" was pressed on one, and ${before - left} went.`);
      else if (row && has(now, row) && names.some((name) => has(was, name) && !has(now, name))) wrong.push(`"${remove.click}" was pressed on the row of "${row}", and "${names.find((name) => has(was, name) && !has(now, name))}" went: it deletes another than the one it stands on. Find it by something of its own (an id, or the entry itself), not by its place in a list that is sorted or filtered.`);
      else if (saves) {
        const page = await again('after that');
        const old = page === null ? null : stale(now, page);
        if (page !== null && count(page) > left) wrong.push('What was deleted is back when the app starts again: that change is not saved.');
        else if (old) wrong.push(`After "${remove.click}" the page showed ${old}: that part is not drawn again when an entry is deleted. Draw it in the same function as the list, after every change.`);
        now = page ?? now;
      }
    }
  }
  // (and the last of those that are left: one that always takes the first, or the last it was given, was right until here)
  const still = deletesOn(now).length;
  const end = rowOfLast(now, names);
  if (remove && !wrong.length && end && still > 1) {
    const report = await preview.act(app, [{ click: remove.click, nth: still }], signal);
    const others = names.filter((name) => name !== end && has(now, name));
    if (!report.error && count(report.page) < count(now)) {
      did.push(`pressed "${remove.click}" on "${end}", the last`);
      const lost = others.find((name) => !has(report.page, name));
      if (has(report.page, end) && lost) wrong.push(`"${remove.click}" was pressed on the row of "${end}", and "${lost}" went: it deletes another than the one it stands on. Find it by something of its own (an id, or the entry itself: rows.indexOf(row)), not by a place in the page or in a list that is sorted or filtered.`);
      now = report.page;
    }
  }
  // (a name that is there already, with another number: nothing else put in is alike twice where there is one name and no sort)
  let twice: Trial['twice'];
  const name = names.filter((n) => has(now, n)).at(-1);
  const words = form.fields.filter((f) => !/^(?:number|range|date|time|month)$/.test(f.kind));
  if (!wrong.length && name && name !== first && words.length === 1 && form.fields.some((f) => f.kind === 'number')) {
    const put = (entries[0] as ReadonlyArray<Record<string, unknown>>).map((a) => (a.value === first ? { ...a, value: name } : a)) as PreviewAction[];
    const report = await preview.act(app, [...put, press], signal);
    if (!report.error && answerOn(report.page, put) !== answerOn(now, put)) twice = { what: inWords(put), page: report.page };
  }
  // (last, as it may take everything: the buttons for the whole list. Ajax's "Clear all" called a function of another file)
  if (!wrong.length) {
    const forAll = now.split('\n').filter((line) => !isDisabled(line)).map(buttonOn).filter((b): b is Button => !!b && FOR_ALL.test(b.text)).slice(0, 2);
    for (const button of forAll) {
      const empties = !/\b(?:done|completed?|ticked|checked|bought|finished|selected|old|past)\b/i.test(button.text);
      const open = empties ? null : /^\[ \] (?:checkbox|switch) "([^"]+)"/m.exec(now)?.[1];
      const report = await preview.act(app, [...(open ? [{ click: open }] : []), { click: button.click }], signal);
      if (report.error) continue;
      did.push(`pressed "${button.text}"`);
      const raised = raisedIn(report);
      if (raised) wrong.push(`Pressing "${button.text}" raised an error: ${raised}`);
      else if (empties && report.page === now && names.some((name) => has(now, name))) wrong.push(`"${button.text}" was pressed, and nothing on the page changed.`);
      if (wrong.length) break;
      // (one that asks first is left at its question)
      if (newOn(report.page, now).split('\n').some((line) => !!buttonOn(line))) break;
      now = report.page;
    }
  }
  return { did, wrong, listed: true, page: full, ...(afterTick ? { ticked: afterTick } : {}), ...(twice ? { twice } : {}) };
}
