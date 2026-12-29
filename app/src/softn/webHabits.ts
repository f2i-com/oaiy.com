/**
 * What a web page's code commonly does that SoftN's web runtime does not (engine 2 apps). Each of these fails
 * quietly, or only once somebody presses the button: the app is said to have rendered, and its page stays empty or
 * its Copy button does nothing. `softn_check` names them with what to write instead.
 *
 * A warning about code that works would have the agent change it, so where the code leaves a doubt nothing is said.
 *
 * tests/e2e/webapps.mjs tries every one in the installed runtime ("each habit the check warns of..."): when a SoftN
 * release makes one work, that test fails, and the habit goes from here and from web-starters.md.
 */

/** The words a value follows. */
const STATEMENT = /^(?:return|typeof|case|in|of|do|else)$/;

/**
 * `source` with its comments and what is inside its quotes blanked, each character's place kept: what is left to
 * search is code. A template's `${…}` stays code.
 */
export function codeOnly(source: string): string {
  const out = [...source].length === source.length ? source.split('') : Array.from({ length: source.length }, (_, i) => source[i]);
  const blank = (from: number, to: number) => {
    for (let i = from; i < to && i < out.length; i++) if (out[i] !== '\n') out[i] = ' ';
  };
  /** The braces open in each template expression we are inside of. */
  const templates: number[] = [];
  /** For each parenthesis open: whether it is an `if (…)`'s or a loop's, which a regular expression may follow. */
  const heads: boolean[] = [];
  let last = '';
  let word = '';
  let i = 0;
  const template = (from: number): number => {
    let at = from;
    while (at < source.length) {
      if (source[at] === '\\') at += 2;
      else if (source[at] === '`') {
        blank(from, at);
        return at + 1;
      } else if (source[at] === '$' && source[at + 1] === '{') {
        blank(from, at);
        templates.push(0);
        return at + 2;
      } else at++;
    }
    blank(from, at);
    return at;
  };
  while (i < source.length) {
    const c = source[i];
    if (c === '/' && (source[i + 1] === '/' || source[i + 1] === '*')) {
      const end = source[i + 1] === '/' ? source.indexOf('\n', i) : source.indexOf('*/', i + 2);
      const to = end < 0 ? source.length : source[i + 1] === '/' ? end : end + 2;
      blank(i, to);
      i = to;
      continue;
    }
    // A regular expression begins where a value may: `/["']/` is not a division by a string.
    if (c === '/' && (!last || '(,=:[!&|?{};+-*%<>~^'.includes(last) || STATEMENT.test(word))) {
      let at = i + 1;
      let set = false;
      while (at < source.length && source[at] !== '\n' && (set || source[at] !== '/')) {
        if (source[at] === '\\') at++;
        else if (source[at] === '[') set = true;
        else if (source[at] === ']') set = false;
        at++;
      }
      blank(i + 1, at);
      i = at + 1;
      last = '/';
      word = '';
      continue;
    }
    const expressions = templates.length;
    if (c === '"' || c === "'") {
      let at = i + 1;
      while (at < source.length && source[at] !== c && source[at] !== '\n') at += source[at] === '\\' ? 2 : 1;
      blank(i + 1, at);
      i = at + 1;
    } else if (c === '`') {
      i = template(i + 1);
    } else if (c === '}' && templates.length && templates[templates.length - 1] === 0) {
      templates.pop();
      i = template(i + 1);
    } else {
      if (templates.length && c === '{') templates[templates.length - 1]++;
      if (templates.length && c === '}') templates[templates.length - 1]--;
      i++;
    }
    if (/\s/.test(c)) continue;
    if (c === '(') heads.push(/^(?:if|while|for|with)$/.test(word));
    // (`k++ / 2` is a division: what `++` follows is a value, and so is what it makes)
    const counted = (c === '+' || c === '-') && source[i - 2] === c && /[\w$)\]]/.test(source.slice(Math.max(0, i - 40), i - 2).trimEnd().slice(-1));
    // (just inside a template's `${`, and just after an `if (…)`, a value begins)
    // (TypeScript's `total! / 2`: a `!` straight after a value is no operator before one)
    const sure = c === '!' && /[\w$)\]]/.test(source[i - 2] ?? '') && !STATEMENT.test(word);
    last = templates.length > expressions || (c === ')' && heads.pop()) ? ';' : counted || sure ? 'x' : c;
    if (/[\w$]/.test(c)) word = /[\w$]/.test(source[i - 2] ?? '') ? word + c : c;
    else word = '';
  }
  return out.join('');
}

/** The events whose `window.on…` is never called. (`onerror`, `onhashchange` and `onpopstate` are, and `document.on…`.) */
const WINDOW_EVENTS = 'load|resize|scroll|wheel|key(?:down|up|press)|(?:dbl)?click|mouse(?:down|up|move)|pointer(?:down|up|move)|touch(?:start|end|move)';

/** Where the parenthesis opened at `open` closes, or the code's end where that is nowhere near. */
function closing(code: string, open: number): number {
  let depth = 0;
  for (let i = open; i < code.length && i < open + 4000; i++) {
    if (code[i] === '(') depth++;
    else if (code[i] === ')' && --depth === 0) return i;
  }
  return code.length;
}

/** Whether `name` is something of the code's own: declared, imported, taken as an argument, a method, a type's member. */
function isOwn(code: string, name: string): boolean {
  for (const m of code.matchAll(new RegExp(`(?<![.\\w$])${name}(?![\\w$])`, 'g'))) {
    const after = m.index + name.length;
    const open = after + (/^\s*/.exec(code.slice(after, after + 200))?.[0].length ?? 0);
    if (code[open] !== '(') return true;
    const before = code.slice(Math.max(0, m.index - 200), m.index).trimEnd();
    if (/(?<![\w$])function\s*\*?$/.test(before)) return true;
    const close = closing(code, open) + 1;
    const next = code.slice(close, close + 200).trimStart()[0];
    // `confirm(text) {…}` is a method, and `confirm(text): Promise<boolean>` a type's; `a ? confirm(b) : c` is a call.
    if (next === '{' || (next === ':' && !/(?:\?|(?<![\w$])case)$/.test(before))) return true;
  }
  return false;
}

/** The names among `confirm` and `prompt` which a script gives to every script of its page. */
export function givesAll(source: string): string[] {
  const code = codeOnly(source);
  return ['confirm', 'prompt'].filter((name) => new RegExp(`(?<![.\\w$])(?:window|globalThis)\\s*\\.\\s*${name}\\s*=(?!=)|^(?:async\\s+)?function\\s+${name}(?![\\w$])`, 'm').test(code));
}

/** English that is written as US English is, but for the order of a date, its clock and its money. */
const LIKE_US = /^en-(?:gb|au|ca|nz|ie)$/i;

interface Habit {
  line: number;
  message: string;
}

/**
 * The habits in one script. `runtimeVue`: the app's Vue is the starter's, which has no template compiler. `given`: the
 * names another script of the app gives them all ({@link givesAll}).
 */
export function scriptHabits(source: string, runtimeVue = false, given: readonly string[] = []): Habit[] {
  const code = codeOnly(source);
  const out: Habit[] = [];
  const lineAt = (index: number) => source.slice(0, index).split('\n').length;
  /** Each thing to say is said once a file, at the first place it is written. */
  const find = (pattern: RegExp, message: (m: RegExpExecArray) => string | null) => {
    for (const m of code.matchAll(new RegExp(pattern, pattern.flags + 'g'))) {
      const said = message(m as RegExpExecArray);
      if (said && !out.some((h) => h.message === said)) out.push({ line: lineAt(m.index), message: said });
    }
  };
  find(new RegExp(`(?<![.\\w$])(?:window|globalThis)\\.on(${WINDOW_EVENTS})\\s*=(?!=)`), (m) =>
    m[1] === 'load'
      ? 'window.onload is never called here. Run the code directly at the end of a module script (the page is there already), or use window.addEventListener("load", …).'
      : `window.on${m[1]} is never called here. Use window.addEventListener("${m[1]}", …).`);
  for (const name of ['confirm', 'prompt']) {
    if (given.includes(name) || givesAll(source).includes(name)) continue;
    const own = isOwn(code, name);
    find(new RegExp(`(?<![.\\w$])(window\\.)?${name}\\s*\\(`), (m) =>
      own && !m[1] ? null : `${name}() throws here: an app cannot stop to wait for an answer. Show ${name === 'confirm' ? 'your own <dialog> with its buttons' : 'a field in your own <dialog>'}, and carry on from its answer.`);
  }
  find(/navigator\s*\.\s*clipboard\s*(?:\?\.|\.)\s*write(?:Text)?\b|document\s*\.\s*execCommand\s*\(\s*(["'])\s*\1/, (m) =>
    m[1] && !/^execCommand\s*\(\s*["']copy["']/.test(source.slice(m.index).replace(/^document\s*\.\s*/, ''))
      ? null
      : 'copying this way is refused here. Use `await softn.device.clipboardWrite(text)`, called straight from the click.');
  find(/(?<![.\w$])(?:(?:window|self|globalThis)\.)?crypto\s*\.\s*subtle\b/, () => 'crypto.subtle is not here. crypto.randomUUID() and crypto.getRandomValues() are; for a hash, put a small JavaScript one in the app.');
  if (!['showPopover', 'togglePopover', 'hidePopover'].some((name) => isOwn(code, name))) find(/(?<!(?<![\w$])this\s{0,9})\.\s*(?:showPopover|togglePopover|hidePopover)\s*\(/, () => 'popovers are not here. Use a <dialog> (showModal() and close()), or show and hide an element.');
  find(/(?:\.\s*toLocale(?:Date|Time)?String|Intl\s*\.\s*(?:NumberFormat|DateTimeFormat))\s*\(\s*["']/, (m) => {
    const at = m.index + m[0].length;
    const locale = /^([A-Za-z]{2,3}(?:-[A-Za-z\d]+)*)["']/.exec(source.slice(at, at + 60))?.[1];
    if (!locale || /^en(?:-us(?:-.*)?)?$/i.test(locale)) return null;
    if (LIKE_US.test(locale)) {
      const options = code.slice(at, closing(code, m.index + m[0].indexOf('(')));
      const fields = options.match(/\b(?:weekday|year|month|day|hour|minute|second|dateStyle|timeStyle|currency)\b/g) ?? [];
      const ofDate = /toLocale(?:Date|Time)String|DateTimeFormat/.test(m[0]) || /(?:Date\s*\([^()]*\)|[dD]ate|[tT]ime|At)\s*$/.test(code.slice(Math.max(0, m.index - 80), m.index));
      // A plain number is the same in all of these, and so is a month's name or a year by itself.
      if (fields.length ? fields.length === 1 && /weekday|year|month|day|minute|second/.test(fields[0]) : !ofDate) return null;
    }
    return `"${locale}" is formatted as US English here (1 February is 2/1/2027, and A$5 is AUD 5.00). Put the day, month, separators and currency sign together yourself.`;
  });
  // `async function load() {…}` and then `load();`: a failure as the app starts is told to nobody, and its page stays empty.
  const unheard = new Set<string>();
  for (const m of code.matchAll(/^(?:async\s+function\s+([\w$]+)|(?:const|let|var)\s+([\w$]+)\s*=\s*async\b)/gm)) {
    const end = code.indexOf('\n}', m.index);
    // (one that hears its own failures; one that never ends, which nothing can wait for)
    if (!/\bcatch\b|\bwhile\s*\(\s*(?:true|1)\s*\)|\bfor\s*\(\s*;\s*;/.test(code.slice(m.index, end < 0 ? code.length : end))) unheard.add(m[1] ?? m[2]);
  }
  if (unheard.size) find(/^([\w$]+)[ \t]*\([^()\n]*\)/m, (m) => {
    if (!unheard.has(m[1])) return null;
    const rest = code.slice(m.index + m[0].length);
    const next = rest.search(/\S/);
    // (`load()` with `.catch(…)` on its next line is one statement; without a semicolon the line's end has to end it)
    if (next >= 0 && rest[next] !== ';' && !(rest.slice(0, next).includes('\n') && /[\w$}]/.test(rest[next]))) return null;
    return `if ${m[1]}() fails as the app starts, nothing reports it and the page stays as it is. Write \`${m[1]}().catch(…)\` and show the error on the page, or \`await ${m[1]}()\` as the last line of a module script.`;
  });
  if (runtimeVue && /\b(?:createApp|defineComponent|components|setup|data|props|methods)\b/.test(code))
    find(/(?<![.\w$])template\s*:\s*["'`]/, (m) =>
      /^\s*</.test(source.slice(m.index + m[0].length, m.index + m[0].length + 200)) ? "this app's Vue has no template compiler: a component with a `template` shows nothing. Return h(…) from setup() instead." : null);
  return out;
}

/** A page's own scripts, each with the line it begins on, and the page with them and its comments blanked. */
function partsOf(html: string): { scripts: Array<{ line: number; text: string }>; markup: string } {
  const scripts: Array<{ line: number; text: string }> = [];
  let markup = '';
  let at = 0;
  const blanked = (text: string) => text.replace(/[^\n]/g, ' ');
  for (;;) {
    const mark = /<!--|<script\b/i.exec(html.slice(at));
    if (!mark) return { scripts, markup: markup + html.slice(at) };
    const start = at + mark.index;
    markup += html.slice(at, start);
    let end: number;
    if (mark[0] === '<!--') {
      const close = html.indexOf('-->', start + 4);
      end = close < 0 ? html.length : close + 3;
    } else {
      const open = html.indexOf('>', start);
      const close = open < 0 ? -1 : html.slice(open).search(/<\/script/i);
      const tag = html.slice(start, open < 0 ? html.length : open);
      const text = html.slice(open + 1, close < 0 ? html.length : open + close);
      end = close < 0 ? html.length : open + close;
      if (open >= 0 && !/\ssrc\s*=/i.test(tag) && !/\stype\s*=\s*["']?(?!module|text\/javascript|application\/javascript)[\w/+-]+/i.test(tag)) {
        // (written in from the page's edge, as it is in most pages: its own first column is its first line's)
        const edge = /\n([ \t]+)\S/.exec(text)?.[1];
        scripts.push({ line: html.slice(0, open + 1).split('\n').length, text: edge ? text.replaceAll(`\n${edge}`, '\n') : text });
      }
    }
    markup += blanked(html.slice(start, end));
    at = end;
  }
}

/** The names a page's own scripts give to every script of it ({@link givesAll}). */
export const pageGivesAll = (html: string): string[] => partsOf(html).scripts.flatMap(({ text }) => givesAll(text));

/** The habits in one page: its own scripts, its body's onload, and Vue's template marks. */
export function pageHabits(html: string, runtimeVue = false, given: readonly string[] = []): Habit[] {
  const { scripts, markup } = partsOf(html);
  const out: Habit[] = [];
  const lineAt = (index: number) => html.slice(0, index).split('\n').length;
  const onload = /<body\s[^>]{0,2000}\bonload\s*=/i.exec(markup);
  if (onload) out.push({ line: lineAt(onload.index), message: "the body's onload is never called here. Call it at the end of the page's last script." });
  for (const { line, text } of scripts) for (const habit of scriptHabits(text, runtimeVue, given)) out.push({ line: line - 1 + habit.line, message: habit.message });
  if (runtimeVue) {
    const marks = /\s(?:v-(?:if|for|model|show|on|bind|text|html)\b|@[a-z]+(?:\.[a-z]+)*\s*=)|\{\{/.exec(markup.replace(/<style\b[\s\S]*?<\/style>/gi, (style) => style.replace(/[^\n]/g, ' ')));
    if (marks) out.push({ line: lineAt(marks.index + 1), message: "this app's Vue has no template compiler: {{…}}, v-… and @… in the page are not read. Return h(…) from setup() instead." });
  }
  return out;
}
