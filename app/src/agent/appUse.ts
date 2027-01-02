import type { PageReport, PreviewAction } from '../preview/preview';

const quoted = (names: string[]) => names.slice(0, 3).map((n) => `"${n}"`).join(', ') + (names.length > 3 ? ` and ${names.length - 3} more` : '');

/**
 * What came of using an app or a page in the preview, kept for a run: the presses that changed nothing, and what was
 * typed in and shown, which an app that saves is to show again when it starts. Ajax 9B was told four times that its
 * Delete button had changed nothing, wrote "Delete worked", and said that a list which began empty remembered.
 */
export class AppUse {
  /** Controls pressed in vain, by app and name: one that did something since is none of them. */
  private readonly dead = new Map<string, { at: string; name: string; times: number }>();
  /** What was typed in, by app. */
  private readonly typed = new Map<string, Set<string>>();
  /** What of it the page showed when it was last seen, in its own words (not in the field it was typed in). */
  private readonly shown = new Map<string, string[]>();
  /** What an app showed no more when it started again, and how often that was said. */
  private readonly lost = new Map<string, { values: string[]; said: number }>();
  /** How often an app was said not to show what was typed into it. */
  private readonly unseen = new Map<string, number>();
  private asked = false;

  /** The app or page `at` was used: a line for the model on a press that came to nothing. */
  used(at: string, actions: readonly PreviewAction[], report: PageReport): string | null {
    const typed = this.typed.get(at) ?? new Set<string>();
    this.typed.set(at, typed);
    for (const a of actions as ReadonlyArray<Record<string, unknown>>) {
      // (a number may be shown in another way: 12.5 as $12.50)
      const value = typeof a.fill === 'string' && typeof a.value === 'string' ? a.value.trim() : '';
      if (value.length > 1 && /\p{L}/u.test(value)) typed.add(value);
    }
    const words = report.page.split('\n').filter((line) => !/^\s*\[/.test(line)).join('\n');
    this.shown.set(at, [...typed].filter((value) => words.includes(value)));
    const vain: string[] = [];
    for (const done of report.done ?? []) {
      const name = /^clicked (?:[^"]*?)"([^"]*)"/.exec(done)?.[1];
      if (!name) continue;
      const key = `${at}\n${name.replace(/\d+/g, '#')}`;
      if (done.endsWith(NOTHING_CHANGED)) {
        this.dead.set(key, { at, name, times: (this.dead.get(key)?.times ?? 0) + 1 });
        if (!vain.includes(name)) vain.push(name);
      } else this.dead.delete(key);
    }
    // (typed in, one thing pressed, and now in no field and nowhere on the page: a list whose rows had no words was not noticed)
    const last = (actions as ReadonlyArray<Record<string, unknown>>).findLastIndex((a) => typeof a.fill === 'string');
    const after = actions.slice(last + 1) as ReadonlyArray<Record<string, unknown>>;
    const put = last < 0 ? '' : String((actions[last] as Record<string, unknown>).value ?? '').trim();
    const said = this.unseen.get(at) ?? 0;
    if (!vain.length && !report.error && typed.has(put) && after.filter((a) => a.click ?? a.key).length === 1 && said < 3 && !report.page.toLowerCase().includes(put.toLowerCase())) {
      this.unseen.set(at, said + 1);
      return `"${put.slice(0, 60)}" was filled in, and is nowhere on the page now. Should the page show it?`;
    }
    return vain.length ? `NOTHING CHANGED on the page when ${quoted(vain)} was clicked. ${report.problems.some((p) => p.level === 'error' && /startup/i.test(p.message)) ? 'An error stopped the app\'s script as it started (below), so what comes after it, such as this button\'s handler, was never set up: put that error right first.' : 'If that click should change something there, it does not work yet: find in the code what it is to run.'}` : null;
  }

  /** `at` was started empty, and what was put in before is gone: nothing is missed there. */
  forget(at: string): void {
    for (const kept of [this.typed, this.shown, this.lost]) kept.delete(at);
    for (const [key, { at: where }] of this.dead) if (where === at) this.dead.delete(key);
  }

  /** What was typed into `at` and shown when it was last seen. */
  kept(at: string): string[] {
    return this.shown.get(at) ?? [];
  }

  /** The app `at`, which saves, has started again and shows `page`: a line on what it shows no more. */
  startedAgain(at: string, page: string): string | null {
    const values = this.kept(at).filter((value) => !page.includes(value));
    if (!values.length) {
      this.lost.delete(at);
      return null;
    }
    const said = this.lost.get(at)?.said ?? 0;
    this.lost.set(at, { values, said: said + 1 });
    return said < 3 ? `NOT REMEMBERED: started again, the app no longer shows ${quoted(values)}, which you had put in. If it is to remember that, what is saved has to be read and drawn when the app starts, and every change has to be saved.` : null;
  }

  /** Asked once, as the run is about to end: what never worked. */
  unfinished(there: (at: string) => boolean): string | null {
    if (this.asked) return null;
    const dead = [...this.dead.values()].filter((d) => there(d.at));
    const lost = [...this.lost].filter(([at]) => there(at));
    if (!dead.length && !lost.length) return null;
    this.asked = true;
    return [
      ...dead.slice(0, 3).map((d) => `You clicked "${d.name}" in ${d.at} (${d.times === 1 ? 'once' : `${d.times} times`}) and nothing on the page changed, whatever you wrote of it.`),
      ...lost.slice(0, 2).map(([at, { values }]) => `${at} did not show ${quoted(values)} any more when it started again.`),
      'Find out why in the code, put it right, and try it again with softn_interact or page_interact. If it is meant to be so, say that to the user and finish.',
    ].join('\n');
  }
}

/** What the preview adds to a press that changed nothing on the page (bot-bridge.js). */
const NOTHING_CHANGED = ', and nothing on the page changed';
