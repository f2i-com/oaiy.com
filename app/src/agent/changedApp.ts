import type { Vfs } from '../vfs/vfs';
import { appFiles } from '../softn/softn';

/** An app's files as they were, by their path in it: the bytes themselves, which a write replaces and never changes. */
export type AppAsItWas = Map<string, Uint8Array>;
export const asItIs = (vfs: Vfs, root: string): AppAsItWas => new Map(appFiles(vfs, root));

const same = (a: Uint8Array | undefined, b: Uint8Array | undefined) => a === b || (!!a && !!b && a.byteLength === b.byteLength && a.every((byte, i) => byte === b[i]));
const PROGRAM = /\.(?:html?|[cm]?[jt]sx?|vue|ui|logic|py|php)$/i;
const words = (data: Uint8Array | undefined) => (data && data.byteLength < 300_000 ? new TextDecoder().decode(data).split(/\r?\n/) : []);
const withoutStyle = (data: Uint8Array | undefined) => words(data).join('\n').replace(/<style[\s\S]*?<\/style>|\s+(?:class|style)="[^"]*"/gi, '');

/** Whether what an app does may have changed: not where only its look did (its styles, its pictures, what it is called). */
export function worksOtherwise(was: AppAsItWas, now: AppAsItWas): boolean {
  return [...new Set([...was.keys(), ...now.keys()])].some((path) => {
    if (!PROGRAM.test(path) || same(was.get(path), now.get(path))) return false;
    return !/\.html?$/i.test(path) || withoutStyle(was.get(path)) !== withoutStyle(now.get(path));
  });
}

const TOKEN = /\d+(?:\.\d+)?|[\p{L}_$][\p{L}\p{N}_$]*|[^\s\p{L}\p{N}_$]/gu;
/** What may be left by mistake: a number of two digits or more, or a word, not a name of the language. */
const TELLS = /^(?:\d{2,}(?:\.\d+)?|\d+\.\d+|[\p{L}][\p{L}\p{N}_$]{3,})$/u;
const COMMON = /^(?:const|function|return|null|true|false|this|class|type|name|value|text|number|label|input|button|span|form|require[d]?|default|import|from|export|async|await|string|length|style)$/i;

/**
 * What the change put something else in the place of, and is there still somewhere else: a guessing game's 100 was made
 * 20 in two lines of five, the page went on saying "between 1 and 100", and the model said that it was done. For each,
 * the value, what took its place, and the lines that have it.
 */
export function leftBehind(was: AppAsItWas, now: AppAsItWas, most = 3): Array<{ old: string; now: string; lines: string[] }> {
  const swapped = new Map<string, string>();
  for (const [path, data] of now) {
    if (!PROGRAM.test(path) || !was.has(path) || same(was.get(path), data)) continue;
    const before = words(was.get(path));
    const after = words(data);
    const [had, has] = [new Set(before), new Set(after)];
    const gone = before.filter((line) => !has.has(line)).map((line): string[] => line.match(TOKEN) ?? []);
    for (const line of after.filter((l) => !had.has(l)).slice(0, 400)) {
      const tokens: string[] = line.match(TOKEN) ?? [];
      if (tokens.length < 3) continue;
      const from = gone.map((old) => (old.length === tokens.length ? old.flatMap((t, i): Array<[string, string]> => (t === tokens[i] ? [] : [[t, tokens[i]!]])) : [])).filter((d) => d.length && d.length <= 2).sort((a, b) => a.length - b.length)[0];
      for (const [old, next] of from ?? []) if (TELLS.test(old) && !COMMON.test(old) && !swapped.has(old)) swapped.set(old, next);
    }
  }
  return [...swapped].flatMap(([old, next]) => {
    const lines = [...now].filter(([path]) => PROGRAM.test(path)).flatMap(([path, data]) => words(data).flatMap((line, i) => (((line.match(TOKEN) ?? []) as string[]).includes(old) ? [`${path}:${i + 1}: ${line.trim().slice(0, 140)}`] : [])));
    // (one that is all over the app is a name that stays)
    return lines.length && lines.length <= 8 ? [{ old, now: next, lines }] : [];
  }).slice(0, most);
}

/** The words of an app's programs as they were: a field that none of them names was not there before the change. */
export function wordsOf(was: AppAsItWas): ReadonlySet<string> {
  return new Set([...was].filter(([path]) => PROGRAM.test(path)).flatMap(([, data]) => words(data).flatMap((line): string[] => line.match(/[\p{L}_$][\p{L}\p{N}_$]*/gu) ?? [])));
}

/**
 * What an app saved, as it would have been saved before the change: each entry of a list without the fields the app did
 * not know then. Null where that is no different. A shop was added to a shopping list, and what was on it already was
 * shown as "Soap, undefined".
 */
export function asSavedBefore(stores: Record<string, string>[], knew: ReadonlySet<string>): Record<string, string>[] | null {
  let dropped = false;
  const older = (value: unknown, listed = false): unknown => {
    if (typeof value === 'string' && /^\s*[[{]/.test(value)) {
      try {
        return JSON.stringify(older(JSON.parse(value), false));
      } catch {
        return value;
      }
    }
    if (Array.isArray(value)) return value.map((v) => older(v, true));
    if (!value || typeof value !== 'object') return value;
    return Object.fromEntries(Object.entries(value).flatMap(([key, v]) => {
      if (!listed || knew.has(key)) return [[key, older(v)]];
      dropped = true;
      return [];
    }));
  };
  const then = stores.map((store) => older(store) as Record<string, string>);
  return dropped ? then : null;
}

/**
 * What an app that was there opened with, where it opens with another page now and its own is still there. To look for a
 * fault, Ajax wrote a debug.html, named it in the manifest, and left the person's guest list as "Debug".
 */
export function pageMoved(was: AppAsItWas, now: AppAsItWas): string | null {
  const of = (app: AppAsItWas): { main?: unknown; name?: unknown } => {
    try {
      return JSON.parse(new TextDecoder().decode(app.get('manifest.json'))) ?? {};
    } catch {
      return {};
    }
  };
  const [had, has] = [of(was), of(now)];
  if (typeof had.main !== 'string' || typeof has.main !== 'string' || had.main === has.main || !now.has(had.main)) return null;
  return `The app opens with "${has.main}" now. It opened with "${had.main}" before, which is still there: whoever opens the app does not see it any more. Put "main": ${JSON.stringify(had.main)}${had.name === has.name || typeof had.name !== 'string' ? '' : ` and "name": ${JSON.stringify(had.name)}`} back in manifest.json, and delete a page that was only for looking into something.`;
}

/**
 * What an app has saved (`now`) with the lists in it that were there before (`had`) and are gone or empty, or null where
 * none is. While it looked for a fault, Ajax wrote `localStorage.removeItem('habits')` at the top of a person's app.
 */
export function listsBack(had: Record<string, string>[], now: Record<string, string>[]): Record<string, string>[] | null {
  let lost = false;
  const read = (text: unknown): unknown => {
    if (typeof text !== 'string' || !/^\s*[[{]/.test(text)) return undefined;
    try {
      return JSON.parse(text);
    } catch {
      return undefined;
    }
  };
  const back = (before: unknown, after: unknown): unknown => {
    const text = read(before);
    if (text !== undefined) {
      const was = read(after);
      const made = back(text, was);
      return made === was ? after : JSON.stringify(made);
    }
    if (Array.isArray(before)) {
      if (!before.length || (Array.isArray(after) && after.length)) return after;
      lost = true;
      return before;
    }
    if (!before || typeof before !== 'object') return after;
    const then = after && typeof after === 'object' && !Array.isArray(after) ? (after as Record<string, unknown>) : {};
    const out: Record<string, unknown> = { ...then };
    let changed = false;
    for (const [key, value] of Object.entries(before)) {
      const made = back(value, then[key]);
      if (made === then[key]) continue;
      out[key] = made;
      changed = true;
    }
    return changed ? out : after;
  };
  const stores = had.map((store, i) => (back(store, now[i] ?? {}) ?? {}) as Record<string, string>);
  return lost ? stores : null;
}

/** The fields of the entries in `stores` that the app did not know before the change, each with a value it was given. */
export function newFields(stores: Record<string, string>[], knew: ReadonlySet<string>): Map<string, unknown> {
  const found = new Map<string, unknown>();
  const look = (value: unknown, listed = false): void => {
    if (typeof value === 'string' && /^\s*[[{]/.test(value)) {
      try {
        look(JSON.parse(value));
      } catch { /* (text that only begins like that) */ }
    } else if (Array.isArray(value)) for (const v of value) look(v, true);
    else if (value && typeof value === 'object') {
      for (const [key, v] of Object.entries(value)) {
        if (listed && !knew.has(key)) found.set(key, v);
        else look(v);
      }
    }
  };
  for (const store of stores) look(store);
  return found;
}

/**
 * Whether the change touched what puts a Delete on the page. Asked for a way to rename, Ajax drew each row's Delete only
 * once Edit had been pressed.
 */
export function deleteMoved(was: AppAsItWas, now: AppAsItWas): boolean {
  const puts = (app: AppAsItWas) => [...app].filter(([path]) => PROGRAM.test(path)).flatMap(([, data]) => words(data)).filter((line) => /(['"`>])\s*(?:delete|remove|[×✕✖✗❌🗑]\uFE0F?)\s*(?:['"`<]|$)/iu.test(line));
  const has = new Set(puts(now));
  return puts(was).some((line) => !has.has(line));
}

/**
 * The rules of the style sheets that the change gave other looks to, and that are for every element of a kind the app
 * has several of. Asked for a green Add button, Ajax made `button` green, and with it every Delete.
 */
export function stylesForAll(was: AppAsItWas, now: AppAsItWas): Array<{ tag: string; path: string; rule: string }> {
  const rules = (data: Uint8Array | undefined, path: string) => {
    const code = words(data).join('\n');
    const css = (/\.css$/i.test(path) ? code : [...code.matchAll(/<style[^>]*>([\s\S]*?)<\/style>/gi)].map((m) => m[1]!).join('\n')).replace(/\/\*[\s\S]*?\*\//g, '');
    const found = new Map<string, string>();
    for (const m of css.matchAll(/(?<=^|[{}])\s*([^{}@;]+?)\s*\{([^{}]*)\}/g)) for (const one of m[1]!.split(',')) found.set(one.trim(), `${found.get(one.trim()) ?? ''}${m[2]!.trim().replace(/\s+/g, ' ')}`);
    return found;
  };
  const all = [...now].filter(([path]) => PROGRAM.test(path)).map(([, data]) => words(data).join('\n')).join('\n');
  const bare = (looks = '') => looks.replace(/\s+/g, '');
  const several = (tag: string) => (all.match(new RegExp(`<${tag}[\\s>/]|createElement\\(\\s*['"\`]${tag}['"\`]`, 'gi')) ?? []).length > 1;
  return [...now].flatMap(([path, data]) => {
    if (!/\.(?:css|html?)$/i.test(path) || same(was.get(path), data)) return [];
    const before = rules(was.get(path), path);
    return [...rules(data, path)].flatMap(([one, looks]) => (/^(?:button|input|select|a|p|li|label|h[2-6]|td|th|tr|img|form|section|article)$/i.test(one) && bare(before.get(one)) !== bare(looks) && several(one) ? [{ tag: one, path, rule: before.has(one) ? `${one} { ${before.get(one)} }` : '' }] : []));
  });
}

/**
 * The words an app showed before the change and has nowhere now: what it did and was not asked about goes as easily as
 * what was. Asked to hold a right answer against "count overtime", Ajax took out the tax, which nobody had mentioned.
 */
export function wordsGone(was: AppAsItWas, now: AppAsItWas, most = 8): string[] {
  const shown = (files: AppAsItWas) => [...files].filter(([path]) => PROGRAM.test(path)).flatMap(([, data]) => [...words(data).join('\n').replace(/<(style|script)\b[^>]*>[\s\S]*?<\/\1>/gi, (all) => (/^<style/i.test(all) ? '' : all.replace(/<[^>]*>/, '').replace(/<\/script>$/i, ''))).matchAll(/<(?!\/|script|style|title)[a-z][\w-]*(?:\s[^<>]*)?>\s*([^<>{}`$]{2,80}?)\s*(?=<|\$\{)|\b(?:textContent|innerText|placeholder|title)\s*=\s*(['"])([^'"\n]{2,80})\2/g)].map((m) => (m[1] ?? m[3]!).replace(/\s+/g, ' ').trim()).filter((w) => /\p{L}{3}/u.test(w)));
  const text = [...now].filter(([path]) => PROGRAM.test(path)).map(([, data]) => words(data).join(' ').replace(/\s+/g, ' ')).join(' ').toLowerCase();
  return [...new Set(shown(was))].filter((w) => !text.includes(w.toLowerCase())).slice(0, most);
}

/**
 * The names an app kept things under in localStorage and knows no more, and the one that took their place: what the
 * person has is still there, and the app no longer finds it. Asked to say Chore in place of Habit, Ajax changed
 * `KEY = 'habits'` as well, and said that the list was as before.
 */
export function keysGone(was: AppAsItWas, now: AppAsItWas): Array<{ key: string; to: string | null }> {
  const keys = (files: AppAsItWas) => {
    const texts = [...files].filter(([path]) => PROGRAM.test(path)).map(([, data]) => words(data).join('\n'));
    const found = new Set<string>();
    for (const text of texts) {
      for (const m of text.matchAll(/\blocalStorage\s*\.\s*(?:getItem|setItem)\(\s*(?:(['"`])([^'"`$]+)\1|(?:this\.|[A-Za-z_$][\w$]*\.)?([A-Za-z_$][\w$]*))\s*[,)]/g)) {
        if (m[2]) found.add(m[2]);
        else for (const other of texts) for (const made of other.matchAll(new RegExp(`(?<![\\w$])${m[3]!.replace(/\$/g, '\\$')}\\s*[:=]\\s*(['"\`])([^'"\`$]+)\\1`, 'g'))) found.add(made[2]!);
      }
    }
    return { found, all: texts.join('\n') };
  };
  const [before, after] = [keys(was), keys(now)];
  const fresh = [...after.found].filter((key) => !before.found.has(key));
  return [...before.found].filter((key) => !['\'', '"', '`'].some((q) => after.all.includes(`${q}${key}${q}`))).map((key) => ({ key, to: fresh.length === 1 ? fresh[0]! : null }));
}
