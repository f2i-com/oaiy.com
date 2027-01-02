import type { PreviewAction } from '../preview/preview';

/**
 * The actions of softn_interact and page_interact, as models write them: the list they are, that list as JSON text, one
 * by itself, or in the words of other tools ({"action": "click", "selector": "Add"}). Where there are none it is said:
 * a page that was not tried was taken for one that did nothing, and its working code written anew (Ajax 9B).
 */
export function previewActions(input: Record<string, unknown>, look: string): PreviewAction[] {
  let given: unknown = input.actions ?? input.steps ?? input;
  if (typeof given === 'string') {
    try {
      given = JSON.parse(given);
    } catch {
      given = [];
    }
  }
  const list = (Array.isArray(given) ? given : [given]).filter((a): a is Record<string, unknown> => !!a && typeof a === 'object').map(previewAction);
  const some = given === input ? list.filter((a) => PREVIEW_DOES.some((k) => a[k] !== undefined)) : list;
  if (!some.length) throw new Error(`nothing was done: no actions were given. Give them as a list, in the order they are to be done: {"actions": [{"fill": "New task", "value": "Milk"}, {"click": "Add"}]}. (${look} only looks.)`);
  return some as unknown as PreviewAction[];
}

/** The same in a few words, for the line the person sees: `fill "Task" "Milk", click "Add"`. */
export function previewActionsLine(input: Record<string, unknown>): string {
  let actions: PreviewAction[];
  try {
    actions = previewActions(input, '');
  } catch {
    return '';
  }
  const word = (v: unknown) => (typeof v === 'string' ? `"${v}"` : typeof v === 'object' ? JSON.stringify(v) : String(v));
  return actions.map((a) => Object.entries(a).filter(([k, v]) => k !== 'nth' && v !== undefined && (k !== 'text' || !('value' in a))).map(([k, v]) => (k === 'value' ? word(v) : `${k} ${word(v)}`)).join(' ')).join(', ');
}

/** How long an app is watched, in all, before it is changed again. */
export const WATCHED_AT_MOST = 20_000;

/**
 * The waits of `actions` cut to what is left of `WATCHED_AT_MOST` after `waited`. A countdown of ten minutes takes ten
 * minutes to end: Ajax had made one that worked, and watched it until the run's time was up.
 */
export function shorterWaits(actions: PreviewAction[], waited: number): { actions: PreviewAction[]; waited: number; cut: boolean } {
  let left = Math.max(0, WATCHED_AT_MOST - waited);
  let cut = false;
  const out = actions.flatMap((action): PreviewAction[] => {
    if (!('wait' in action)) return [action];
    const wait = Math.min(action.wait, left);
    if (wait < action.wait) cut = true;
    left -= wait;
    return wait > 0 ? [{ wait }] : [];
  });
  // (what it says now is still looked at)
  return { actions: out.length ? out : [{ wait: 100 }], waited: WATCHED_AT_MOST - left, cut };
}

const PREVIEW_DOES = ['click', 'fill', 'select', 'key', 'wait'];
/** What models call the control an action is on. */
const PREVIEW_ON = ['target', 'selector', 'control', 'element', 'label', 'name', 'placeholder', 'button', 'field', 'id'];
/** A control's words, out of the line softn_inspect writes of it: `[button "Add"]` and `[text input "Task" = ""]`. */
const wordsOn = (said: string) => said.trim().replace(/^\[[^"[\]]*"([^"]*)"[^[\]]*\]$/, '$1').replace(/^\[([^="[\]]+)\]$/, '$1');

/** One action as the preview takes it; one that cannot be read is left as it is, for the preview to say what it takes. */
function previewAction(a: Record<string, unknown>): Record<string, unknown> {
  const verb = [a.action, a.do, a.type, a.kind].find((v): v is string => typeof v === 'string')?.trim().toLowerCase() ?? '';
  // ({"action": "fill", "key": "amount", "value": "10"}: the control, as above)
  if (/^(?:click|tap|fill|type|input|set|select|choose)$/.test(verb) && typeof a.key === 'string' && ![...PREVIEW_ON, ...(/^(?:click|tap)$/.test(verb) ? ['text'] : [])].some((k) => a[k] !== undefined)) return previewAction({ ...a, key: undefined, target: a.key });
  const does = PREVIEW_DOES.find((k) => a[k] !== undefined);
  const held = does ? a[does] : undefined;
  const inside = Array.isArray(held) && held.length === 1 && does !== 'select' ? (held[0] as unknown) : held;
  if (does && typeof inside === 'string') return ['click', 'fill', 'select'].includes(does) ? { ...a, [does]: wordsOn(inside), ...(does !== 'click' && a.value === undefined && typeof a.text === 'string' ? { value: a.text } : {}) } : a;
  if (does === 'wait' && typeof inside === 'number') return a;
  if (does && inside && typeof inside === 'object' && !Array.isArray(inside)) {
    // ({"fill": {"label": "Task", "value": "Milk"}}, or {"fill": {"Task": "Milk"}})
    const given = inside as Record<string, unknown>;
    const entries = Object.entries(given);
    const pair = entries.length === 1 && does !== 'click' && ![...PREVIEW_ON, 'text', 'value', 'key', 'ms'].includes(entries[0]![0]);
    if (pair) return previewAction({ action: does, target: entries[0]![0], value: entries[0]![1] });
    // (what is filled or clicked by its "key" is a control: read as a key of the keyboard, "pressed amount" was said and nothing filled)
    const { key, ...rest } = given;
    const control = does !== 'key' && typeof key === 'string' && !PREVIEW_ON.some((k) => given[k] !== undefined);
    return previewAction({ ...a, [does]: undefined, action: does, ...(control ? { target: key, ...rest } : given) });
  }
  const named = PREVIEW_ON.map((k) => a[k]).find((v): v is string => typeof v === 'string' && !!v.trim());
  const on = named && wordsOn(named);
  const text = [a.value, a.text, a.input].find((v) => typeof v === 'string' || typeof v === 'number' || Array.isArray(v));
  const more = Object.fromEntries(['nth', 'times', 'hold'].flatMap((k) => (k in a ? [[k, a[k]]] : [])));
  if (/^(click|tap|press|check|toggle)$/.test(verb) && (on || (verb === 'click' && typeof text === 'string'))) return { click: on ?? wordsOn(text as string), ...more };
  if (/^(fill|type|input|enter|set)$/.test(verb) && on && text !== undefined) return { fill: on, value: String(text), ...more };
  if (/^(select|choose)$/.test(verb) && on && text !== undefined) return { select: on, value: text, ...more };
  if (/^(key|press|keypress|press_key)$/.test(verb) && typeof (a.key ?? text) === 'string') return { key: a.key ?? text, ...more };
  if (/^(wait|sleep)$/.test(verb)) return { wait: Number(a.ms ?? a.amount ?? text) || 500 };
  return a;
}
