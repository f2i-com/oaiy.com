import type { PageReport, PreviewAction, PreviewTarget } from '../preview/preview';
import type { PreviewHost } from './tools';

/** What came of OAIY using an app by itself. */
export interface Trial {
  /** What it did, a line for each. */
  did: string[];
  /** What did not come right, in words for the model that made it. */
  wrong: string[];
  /** What the page showed once everything was put in. */
  page: string;
  /** What it showed once one row was ticked: what is counted as left has to be one less. */
  ticked?: { what: string; page: string };
  /** What it showed when it was started again, for an app that was only pressed: whether it should be the same is not known here. */
  again?: string;
}

interface Field { kind: string; name: string; options: string[] }

/** Words that are put in, by field: none of them is a word of an app's own. */
const WORDS = [['Maple', 'Birch', 'Cedar'], ['Anna', 'Bela', 'Carl'], ['first note', 'second note', 'third note']];
/** What sorts a row, where it is typed: two rows alike, so that what is added up for each has something to add. */
const SORTS = /categor|type|kind|group|genre|tag|section|room|shelf|aisle|project|status/i;
const GROUPS = ['Red', 'Blue', 'Red'];
/** Numbers by field, so that no two answers are alike (months to save, a share of a bill); and small ones, for a field that takes no more. */
const NUMBERS = [[60, 80, 90], [5, 10, 4], [2, 4, 3]];
const SMALL = [[4, 2, 3], [2, 3, 4], [3, 4, 2]];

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

/** The first error that an action raised. */
const raisedIn = (report: PageReport) => report.problems.find((p) => p.level === 'error' && (report.since === undefined || p.at >= report.since))?.message.slice(0, 300);

/** What is put into each field the `i`th time. */
function entry(fields: Field[], i: number, small: boolean): PreviewAction[] {
  let words = 0;
  let numbers = 0;
  const number = (name: string) => String((small || /\b(?:score|rating|stars?|out of)\b/i.test(name) ? SMALL : NUMBERS)[numbers++ % 3]![i]!);
  return fields.flatMap((field): PreviewAction[] => {
    const put = (value: string): PreviewAction[] => [{ fill: field.name, value }];
    if (field.kind === 'select') {
      const real = field.options.filter((o) => o && !/^(?:[-–—.…\s]*$|(?:select|choose|pick|all|any)\b|[-–—])/i.test(o));
      return real.length ? [{ select: field.name, value: real[GROUPS[i] === 'Red' ? 0 : Math.min(1, real.length - 1)]! }] : [];
    }
    if (field.kind === 'number' || field.kind === 'range') return put(number(field.name));
    if (field.kind === 'date') return put(`2027-01-0${i + 1}`);
    if (field.kind === 'time') return put(`09:0${i + 1}`);
    if (field.kind === 'month') return put(`2027-0${i + 1}`);
    if (field.kind === 'text' || field.kind === 'search') return put(SORTS.test(field.name) ? GROUPS[i]! : /amount|price|cost|how (?:many|much)|number|quantity|total|percent|score|rating/i.test(field.name) ? number(field.name) : WORDS[words++ % 3]![i]!);
    return [];
  });
}

const inWords = (actions: PreviewAction[]) => (actions as ReadonlyArray<Record<string, unknown>>).map((a) => (a.fill ?? a.select ? `${String(a.fill ?? a.select)}: ${String(a.value)}` : '')).filter(Boolean).join(', ');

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
 * It is for an app that was made just now: what its maker had put in to try it is forgotten, and it is left empty.
 */
export async function tryApp(preview: PreviewHost, root: string, saves: boolean, signal?: AbortSignal): Promise<Trial | string> {
  const app: PreviewTarget = { kind: 'app', root };
  if (!preview.forget) return 'there is no preview to try it in';
  const did: string[] = [];
  const wrong: string[] = [];
  const start = async () => {
    const started = await preview.check(app, signal);
    if (!started.ok || started.kept) return null;
    return (await preview.inspect(app, signal)).page;
  };
  try {
    preview.forget(app);
    const empty = await start();
    const form = empty === null ? null : firstForm(empty);
    if (empty === null) return 'it does not start';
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
      if (!i && /did not send the form\..*\b(?:less|greater|between|at most|no more|valid value)\b/i.test(report.done?.at(-1) ?? '')) {
        entries = [0, 1, 2].map((n) => entry(form.fields, n, true));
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
      if (raised) wrong.push(`Pressing ${pressed} raised an error: ${raised}`);
      else if (i === 0 && answers[0] === answerOn(empty, put)) wrong.push(`After ${pressed} was pressed, nothing on the page shows that anything was put in.`);
      else if (i === 2 && answers[2] === answers[1] && answers[2] === answers[0]) wrong.push(`The page shows the same for all three that were put in: it stays at what the first one showed.`);
      if (wrong.length) return { did, wrong, page: report.page };
    }
    const full = pages[2]!;
    const names = (entries as unknown as Array<Array<Record<string, unknown>>>).map((put) => String(put.find((a) => WORDS[0]!.includes(String(a.value)))?.value ?? '')).filter(Boolean);
    const seen = names.filter((name) => has(pages[names.indexOf(name)]!, name));
    const rows = deletesOn(full).length;
    // (an app that works something out keeps no list: what follows is of lists)
    if (rows < 2 && names.filter((name) => has(full, name)).length < 2) return { did, wrong, page: full };
    const gone = seen.filter((name) => !has(full, name));
    if (gone.length) wrong.push(`"${gone[0]}" was on the page, and went when the next was put in.`);
    for (const name of names.filter((n) => !seen.includes(n)).slice(0, 1)) wrong.push(`"${name}" was put in, and shows nowhere on the page.`);

    let now = full;
    let afterTick: Trial['ticked'];
    const box = /^\[ \] (?:checkbox|switch) "([^"]+)"/m.exec(full.split('\n').filter((line) => !empty.includes(line)).join('\n'))?.[1];
    if (box) {
      const report = await preview.act(app, [{ click: box }], signal);
      if (!report.error) {
        did.push(`ticked "${box}"`);
        // (one that puts what is ticked out of sight has done as it should)
        if (report.page === now) wrong.push(`"${box}" was clicked to tick it, and is not ticked.`);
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
        now = page;
      }
    }
    const remove = deletesOn(now)[0];
    if (remove && count(now) > 1) {
      const before = count(now);
      const report = await preview.act(app, [{ click: remove.click }], signal);
      // (one that asks first, with a button or a question that was not there, is left at its question)
      const asks = newOn(report.page, now).split('\n').some((line) => !!buttonOn(line) || /\?$/.test(line));
      if (!report.error && !asks) {
        did.push(`pressed "${remove.click}" on the first`);
        const left = count(report.page);
        const raised = raisedIn(report);
        if (left === before) wrong.push(`"${remove.click}" was pressed, and nothing was deleted.${raised ? ` It raised an error: ${raised}` : ''}`);
        else if (left < before - 1) wrong.push(`"${remove.click}" was pressed on one, and ${before - left} went.`);
        else if (saves) {
          const page = await again('after that');
          if (page !== null && count(page) > left) wrong.push('What was deleted is back when the app starts again: that change is not saved.');
        }
      }
    }
    return { did, wrong, page: full, ...(afterTick ? { ticked: afterTick } : {}) };
  } finally {
    preview.forget(app);
    if (!signal?.aborted) await preview.check(app, signal).catch(() => null);
  }
}
