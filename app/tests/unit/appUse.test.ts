import { describe, expect, it } from 'vitest';
import { AppUse } from '../../src/agent/appUse';
import type { PreviewAction } from '../../src/preview/preview';

describe('what came of using an app', () => {
  const vain = ', and nothing on the page changed';
  const report = (done: string[], page = '') => ({ ok: true, page, done, problems: [] });
  const there = () => true;

  it('remembers a press in vain until the same button does something, whatever row it is in', () => {
    const use = new AppUse();
    expect(use.used('apps/a/', [], report([`clicked [button "Delete" named "Delete task 1"]${vain}`]))).toContain('NOTHING CHANGED on the page when "Delete" was clicked');
    expect(use.used('apps/a/', [], report(['clicked [button "Delete" named "Delete task 2"]', 'clicked [button "Row 3"]']))).toBeNull();
    const stopped = { ...report([`clicked [button "Add"]${vain}`]), problems: [{ level: 'error' as const, message: '[SoftN] Script startup error: app.js:17:17', at: 1 }] };
    expect(use.used('apps/b/', [], stopped)).toMatch(/An error stopped the app's script as it started.*put that error right first/);
    use.used('apps/b/', [], report(['clicked [button "Add"]']));
    use.used('apps/a/', [], report([`clicked [button "Row 4"]${vain}`, `clicked [button "Row 5"]${vain}`]));
    expect(use.unfinished((at) => at !== 'apps/a/')).toBeNull();
    expect(use.unfinished(there)).toContain('You clicked "Row 5" in apps/a/ (2 times)');
    expect(use.unfinished(there)).toBeNull();
  });

  it('says it of words that were typed in and show nowhere', () => {
    const use = new AppUse();
    const add: PreviewAction[] = [{ fill: 'Task', value: 'Milk' }, { click: 'Add' }];
    const empty = report(['filled "Task" with "Milk"', 'clicked [button "Add"]'], '[text input "Task" = ""]\n[ ] checkbox ""\n[button "Delete"]');
    expect(use.used('apps/a/', add, empty)).toBe('"Milk" was filled in, and is nowhere on the page now. Should the page show it?');
    expect(use.used('apps/a/', add, { ...empty, page: '[ ] checkbox "MILK"' })).toBeNull();
    // still in its field, deleted again, or not sent off at all
    expect(use.used('apps/a/', add, { ...empty, page: '[text input "Task" = "Milk"]' })).toBeNull();
    expect(use.used('apps/a/', [...add, { click: 'Delete' }], empty)).toBeNull();
    expect(use.used('apps/a/', [add[0]!], empty)).toBeNull();
    for (const told of [true, true, false, false]) expect(!!use.used('apps/a/', add, empty)).toBe(told);
  });

  it('misses what was typed in and shown, when the app starts again without it', () => {
    const use = new AppUse();
    const put = (value: string): PreviewAction => ({ fill: 'Task', value });
    use.used('apps/a/', [put('Milk'), put('Eggs'), put('12.5'), put('Gone')], report([], '# List\n[text input "Task" = "Gone"]\n1. Milk\nEggs\n$12.50'));
    expect(use.kept('apps/a/')).toEqual(['Milk', 'Eggs']);
    expect(use.startedAgain('apps/a/', '1. Milk')).toContain('no longer shows "Eggs"');
    expect(use.unfinished(there)).toContain('apps/a/ did not show "Eggs"');
    // right again, and one of another app is none of this one's
    expect(use.startedAgain('apps/a/', 'Milk, Eggs')).toBeNull();
    expect(use.startedAgain('apps/b/', '')).toBeNull();
    // (deleted since: not missed)
    use.used('apps/a/', [], report([], 'Eggs'));
    expect(use.startedAgain('apps/a/', 'Eggs')).toBeNull();
  });
});
