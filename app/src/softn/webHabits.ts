/**
 * What a web page's code commonly does that SoftN's web runtime does not (engine 2 apps). Each of these fails
 * quietly, or only once somebody presses the button: the app is said to have rendered, and its page stays empty or
 * its Delete button does nothing. `softn_check` names them with what to write instead.
 *
 * A warning about code that works would have the agent change it, so where the code leaves a doubt nothing is said.
 *
 * tests/e2e/webapps.mjs tries every one in the installed runtime ("each habit the check warns of..."): when a SoftN
 * release makes one work, that test fails, and the habit goes from here and from web-starters.md. (SoftN v0.0.68 made
 * most of them work: the window's own handlers, copying, popovers, crypto.subtle, other countries' dates and money.
 * v0.0.70 reports what fails in an async function that the window's load event runs.)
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
    // (`</p>` closes an element.)
    if (c === '/' && source[i - 1] !== '<' && (!last || '(,=:[!&|?{};+-*%<>~^'.includes(last) || STATEMENT.test(word))) {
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
      // (words, as in <p>Press Enter to confirm(Esc cancels)</p>: in code no name stands straight before another)
      const before = /([\w$]+)[ \t]+$/.exec(code.slice(Math.max(0, m.index - 60), m.index))?.[1];
      if (before && !/^(?:return|await|yield|else|typeof|void|throw)$/.test(before)) continue;
      const said = message(m as RegExpExecArray);
      if (said && !out.some((h) => h.message === said)) out.push({ line: lineAt(m.index), message: said });
    }
  };
  for (const name of ['confirm', 'prompt']) {
    if (given.includes(name) || givesAll(source).includes(name)) continue;
    const own = isOwn(code, name);
    // (with a space before its bracket it is a word more often than a call: "Your prompt (max 500 characters)", "3 prompt(s)")
    find(new RegExp(`(?<![.\\w$])(window\\.)?${name}\\((?!s\\))`), (m) =>
      own && !m[1] ? null : `${name}() throws here: an app cannot stop to wait for an answer. Show ${name === 'confirm' ? 'your own <dialog> with its buttons' : 'a field in your own <dialog>'}, and carry on from its answer.`);
  }
  if (runtimeVue && /\b(?:createApp|defineComponent|components|setup|data|props|methods)\b/.test(code))
    find(/(?<![.\w$])template\s*:\s*["'`]/, (m) =>
      /^\s*</.test(source.slice(m.index + m[0].length, m.index + m[0].length + 200)) ? "this app's Vue has no template compiler: a component with a `template` shows nothing. Return h(…) from setup() instead." : null);
  find(/\b(?:const|let|var)\s*\{[^{}=]*\}\s*=\s*new\s+FormData\(/, () => 'the fields of a FormData cannot be taken out by name like this: each of them is undefined. Write = Object.fromEntries(new FormData(…)).');
  for (const { line, message } of [...placeInAnother(code, source), ...neverBeaten(code, source), ...joinedNumbers(code, source), ...neverTicked(code, source), ...declaredTwice(code, source)]) if (!out.some((h) => h.message === message)) out.push({ line, message });
  // (`const rows = db.all(…)` is a promise: the sandbox then says "undefined is not a function" of rows.forEach, and names neither)
  const handles = /\bfrom\s*["'`]softn:sqlite["'`]/.test(source) ? [...code.matchAll(/([A-Za-z_$][\w$]*)\s*=\s*(?:await\s+)?[\w$]+\.open\(/g)].map((m) => m[1]) : [];
  for (const db of new Set(handles)) {
    for (const m of code.matchAll(new RegExp(`(?<![=!<>])=\\s*${db.replace(/\$/g, '\\$')}\\.(all|get)\\(`, 'g'))) {
      const to = /([A-Za-z_$][\w$]*)\s*$/.exec(code.slice(Math.max(0, m.index - 80), m.index))?.[1];
      if (to && new RegExp(`await\\s+${to.replace(/\$/g, '\\$')}\\b|\\b${to.replace(/\$/g, '\\$')}\\.then\\(|Promise\\.\\w+\\([^)]*\\b${to.replace(/\$/g, '\\$')}\\b`).test(code)) continue;
      const said = `${db}.${m[1]}() gives a promise, not the rows: write await ${db}.${m[1]}(…), in an async function.`;
      if (!out.some((h) => h.message === said)) out.push({ line: lineAt(m.index), message: said });
    }
  }
  return out;
}

const NAME = '[A-Za-z_$][\\w$]*';
const literal = (name: string) => name.replace(/[$.]/g, '\\$&');
const lineOf = (source: string, index: number) => source.slice(0, index).split('\n').length;
/** The end of the bracket that is open at `from` (the place after it), or of the text. */
function bracketEnd(code: string, from: number): number {
  let deep = 1;
  for (let i = from; i < code.length; i++) {
    if (/[([{]/.test(code[i]!)) deep++;
    else if (/[)\]}]/.test(code[i]!) && --deep === 0) return i;
  }
  return code.length;
}

/**
 * A place in a list that was sorted or filtered, used on the list it was made from: Delete then takes another row than
 * the one it stands on. Told of that, and not where it is, Ajax put `const idx = index` before it, and said it was right.
 */
function placeInAnother(code: string, source: string): Habit[] {
  const out: Habit[] = [];
  const order = '\\.\\s*(?:sort|toSorted|filter|reverse|toReversed)\\s*\\(';
  const from = `(?:\\[\\s*\\.\\.\\.\\s*(${NAME}(?:\\.${NAME})*)\\s*\\]|(${NAME}(?:\\.${NAME})*?)(?:\\s*\\.\\s*slice\\s*\\(\\s*\\))?)\\s*`;
  const walk = `\\.\\s*(?:forEach|map)\\s*\\(\\s*(?:function\\s*)?\\(\\s*(${NAME})\\s*,\\s*(${NAME})\\s*\\)`;
  const say = (base: string, shown: string, item: string, place: string, open: number) => {
    const body = code.slice(open, bracketEnd(code, open));
    const used = new RegExp(`(?<![\\w$.])${literal(base)}\\s*(?:\\.\\s*splice\\s*\\(\\s*|\\[\\s*)${literal(place)}\\b`).exec(body) ?? new RegExp(`\\b(?:const|let)\\s+${NAME}\\s*=\\s*${literal(place)}\\s*;`).exec(new RegExp(`(?<![\\w$.])${literal(base)}\\s*\\.\\s*splice\\(`).test(body) ? body : '');
    if (used) out.push({ line: lineOf(source, open + used.index), message: `"${place}" is the place of "${item}" in ${shown}, which is sorted or filtered, and it is used on ${base}, which is not in that order: another one is taken. Use ${base}.indexOf(${item}) in its place.` });
  };
  // const shown = [...rows].sort(…); shown.forEach((row, i) => … rows.splice(i, 1))
  for (const m of code.matchAll(new RegExp(`\\b(?:const|let|var)\\s+(${NAME})\\s*=\\s*${from}${order}`, 'g'))) {
    const [shown, base] = [m[1]!, (m[2] ?? m[3])!];
    if (shown === base) continue;
    for (const w of code.matchAll(new RegExp(`(?<![\\w$.])${literal(shown)}\\s*${walk}`, 'g'))) say(base, shown, w[1]!, w[2]!, w.index + w[0].length);
  }
  // rows.filter(…).forEach((row, i) => … rows.splice(i, 1)), a copy of it or not (a sort of the list itself is its order)
  for (const m of code.matchAll(new RegExp(`(?<![\\w$.])${from}${order}`, 'g'))) {
    if (!m[1] && /(?:sort|reverse)\s*\($/.test(m[0]) && !/slice/.test(m[0])) continue;
    const end = bracketEnd(code, m.index + m[0].length) + 1;
    const w = new RegExp(`^(?:\\s*${order}\\s*\\))?\\s*${walk}`).exec(code.slice(end));
    if (w) say((m[1] ?? m[2])!, 'that list', w[1]!, w[2]!, end + w[0].length);
  }
  return out;
}

/**
 * A box to tick in each row of a list that is drawn from a template, with nothing that says whether it is ticked: once
 * the list is drawn again, all are empty. Ajax counted who was ticked, saw empty boxes, and looked for the fault in the
 * clicks until the run was stopped.
 */
function neverTicked(code: string, source: string): Habit[] {
  if (/\.checked\s*=(?!=)|\bsetAttribute\(|\bchecked\s*:/.test(code) || /:checked\b/.test(source)) return [];
  for (const m of source.matchAll(/<input\b(?:[^<>`]|\$\{[^`]*?\})*?\btype\s*=\s*\\?["']?checkbox\b(?:\$\{[^`]*?\}|[^<>`$]|\$(?!\{))*>/gi)) {
    if (/\bchecked\b/i.test(m[0]) || /\bchecked\b/i.test(source.slice(source.lastIndexOf('`', m.index), m.index))) continue;
    // (in the template of a row, whose entry a click changes: not a box that stands in the page once)
    if (!/\.map\(\s*(?:\([^)]*\)|[\w$]+)\s*=>[^;]{0,200}$/.test(source.slice(Math.max(0, m.index - 600), m.index).split('`').slice(0, -1).join(' ')) || !/\b(?:\w+)\.\w+\s*=\s*(?:![\w$.]|[\w$.]*\.checked\b)|\b\w+\s*:\s*(?:![\w$.]|[\w$.]*\.checked\b)/.test(code)) continue;
    const kept = /\.\s*(\w+)\s*=\s*(?:![\w$.]|[\w$.]*\.checked\b)|\b(\w+)\s*:\s*(?:![\w$.]|[\w$.]*\.checked\b)/.exec(code);
    const field = kept?.[1] ?? kept?.[2] ?? 'done';
    return [{ line: lineOf(source, m.index), message: `this draws a box to tick in each row, and nothing in it says whether it is ticked: drawn again, every box is empty. Write <input type="checkbox" \${row.${field} ? 'checked' : ''} …>, with the name the entry has here in place of row.` }];
  }
  return [];
}

/**
 * One name declared twice at the top of a script. Chrome refuses the whole script for it ("Identifier 'render' has
 * already been declared"), and ZIPP takes the second: Ajax's app ran in OAIY and would not have in a browser.
 */
function declaredTwice(code: string, source: string): Habit[] {
  // (two functions of one name are let be in a script that is no module, and the first is then never called)
  const module = /^\s*(?:import\b(?!\s*\()|export\b)/m.test(code);
  const found: Array<{ name: string; kind: string; at: number }> = [];
  let depth = 0;
  let from = 0;
  for (const m of code.matchAll(new RegExp(`[{}()\\[\\]]|(?<![\\w$.])(?:(const|let|var|class|function)\\b\\s*\\*?\\s*(${NAME})|import\\b\\s*([^;'"()]*?)\\bfrom\\b)`, 'g'))) {
    if (m.index < from) continue;
    if (m[3] !== undefined) {
      from = m.index + m[0].length;
      if (!depth) for (const part of m[3].split(/[{},]/)) { const name = /([\w$]+)\s*$/.exec(part)?.[1]; if (name && name !== 'type') found.push({ name, kind: 'import', at: m.index }); }
    } else if (m[1]) {
      // (a function that is a value has a name of its own)
      if (!depth && !(/^(?:class|function)$/.test(m[1]) && /(?:[=(,:?&|!+]|\breturn|\bnew|=>)\s*(?:async\s*)?$/.test(code.slice(Math.max(0, m.index - 30), m.index)))) found.push({ name: m[2]!, kind: m[1], at: m.index });
    } else depth += /[{([]/.test(m[0]) ? 1 : -1;
  }
  for (const [i, { name, kind, at }] of found.entries()) {
    const first = found.slice(0, i).find((d) => d.name === name);
    if (!first || (first.kind === 'var' && kind === 'var')) continue;
    if (!module && [first.kind, kind].every((k) => k === 'var' || k === 'function') && first.kind !== kind) continue;
    return [{ line: lineOf(source, at), message: `"${name}" is declared a second time here (the first is in line ${lineOf(source, first.at)}): a browser refuses the whole script for that. Keep one of them, with what both do.` }];
  }
  return [];
}

/**
 * A number that is kept as it was typed, and then added up: 0 + "3" + "4" is "034". Ajax saw "023 people", took the
 * sum for right and the page for wrong, and wrote five lines of console.log until its time was up.
 */
function joinedNumbers(code: string, source: string): Habit[] {
  const out: Habit[] = [];
  const typed = String.raw`[\w$.()\[\]?!'" ]*(?:\.value|(?<![\w$])[\w$]+\.get\([^()]*\))(?:\s*\.trim\(\))?`;
  const sums = [...code.matchAll(new RegExp(`\\breduce\\(\\s*\\(\\s*(${NAME})\\s*,\\s*(${NAME})\\s*\\)\\s*=>\\s*\\(?\\s*\\1\\s*\\+\\s*(\\2\\.(${NAME}))\\s*\\)?\\s*,\\s*0\\s*\\)`, 'g'))].map((m) => ({ at: m.index, added: m[3]!, name: m[4]! }));
  for (const m of code.matchAll(new RegExp(`(?<![\\w$.])(${NAME})\\s*\\+=\\s*(${NAME}\\.(${NAME}))\\s*(?=[;,)}\\n])`, 'g'))) if (new RegExp(`\\b(?:let|var)\\s+(?:[^;\\n]*,\\s*)?${literal(m[1]!)}\\s*=\\s*0\\s*[;,\\n]`).test(code)) sums.push({ at: m.index, added: m[2]!, name: m[3]! });
  for (const { at, added, name } of sums) {
    const word = literal(name);
    if (new RegExp(`(?<![\\w$])${word}\\s*[:=]\\s*(?:\\+|Number\\b|parse(?:Int|Float)\\b|Math\\.)`).test(code)) continue;
    const direct = new RegExp(`(?<![\\w$.])${word}\\s*:\\s*(${typed})\\s*[,}\\n]`).exec(code);
    const apart = new RegExp(`\\b(?:const|let|var)\\s+${word}\\s*=\\s*(${typed})\\s*[;,\\n]`).exec(code);
    const given = direct ?? (apart && new RegExp(`[{,]\\s*${word}\\s*(?:[,}]|:\\s*${word}\\s*[,}])`).test(code) ? apart : null);
    if (!given) continue;
    const from = given.index + given[0].indexOf(given[1]!);
    const value = source.slice(from, from + given[1]!.length);
    out.push({ line: lineOf(source, at), message: `this adds up "${name}", which line ${lineOf(source, given.index)} keeps as the text that was typed: 0 + "3" + "4" is "034", not 7. Keep a number there: ${direct ? `${name}: Number(${value})` : `${name} = Number(${value})`}. And add up Number(${added}), for what was saved as text already.` });
  }
  return out;
}

/**
 * A least one (the fewest guesses, the best time) that begins as nothing: no number is less than 0, so it is never set.
 * Ajax looked for it in the page, in the store and in the drawing of it, until its time was up.
 */
function neverBeaten(code: string, source: string): Habit[] {
  const out: Habit[] = [];
  for (const m of code.matchAll(new RegExp(`\\bif\\s*\\(\\s*(${NAME}(?:\\.${NAME})*)\\s*<\\s*(Number\\(\\s*|parseInt\\(\\s*|\\+\\s*)?(${NAME})\\s*(?:,\\s*10\\s*)?\\)?\\s*\\)`, 'g'))) {
    const [score, best] = [m[1]!, m[3]!];
    if (score === best || !new RegExp(`^\\s*\\{?\\s*${literal(best)}\\s*=\\s*(?:String\\(\\s*)?${literal(score)}\\b`).test(code.slice(m.index + m[0].length))) continue;
    const made = new RegExp(`\\b(?:let|var)\\s+${literal(best)}\\s*=\\s*([^;\\n]*)`).exec(code);
    if (!made) continue;
    const given = source.slice(made.index, made.index + made[0].length).replace(/^[^=]*=\s*/, '').trim();
    const none = /(?:\|\||\?\?)\s*(0|null|'[^'\d]*'|"[^"\d]*")\s*\)*$/.exec(given)?.[1] ?? /^(0|null|''|"")$/.exec(given)?.[1];
    if (!none) continue;
    out.push({ line: lineOf(source, m.index), message: `"${best}" begins as ${none}, and ${/\d|null/.test(none) ? 'nothing is less than that' : 'a number is not less than a word'}: it is never set. Write if (${/^['"]./.test(none) ? `${best} === ${none}` : `!${best}`} || ${score} < ${m[2] ?? ''}${best}${m[2]?.includes('(') ? ')' : ''}).` });
  }
  return out;
}

/**
 * What an app reads of its elements' data (`row.dataset.id`) where nothing in it gives an element that: always
 * undefined, and then a Delete button finds no row and does nothing. `own`: the app's own scripts and pages by their
 * paths; `all`: every text of the app, where it may be given. Nothing is said where the names are made as it runs.
 */
export function unsetData(own: Array<[path: string, text: string]>, all: string[]): Array<Habit & { path: string }> {
  if (all.some((text) => /\bdataset\s*[[:,})]|\bdata-\$\{|['"`]data-['"`]/.test(text))) return [];
  const out: Array<Habit & { path: string }> = [];
  for (const [path, text] of own) {
    const scripts = /\.html?$/i.test(path) ? partsOf(text).scripts : [{ line: 1, text }];
    for (const script of scripts) {
      const code = codeOnly(script.text);
      for (const m of code.matchAll(/\.dataset\s*\??\.\s*([A-Za-z_]\w*)(?!\w|\s*=[^=])/g)) {
        const attribute = `data-${m[1]!.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;
        const given = new RegExp(`\\b${attribute}(?![\\w-])|\\.dataset\\s*\\.\\s*${m[1]}\\s*(?:\\?\\?|\\|\\|)?=[^=]`);
        if (all.some((text) => given.test(text)) || out.some((h) => h.path === path && h.message.startsWith(`dataset.${m[1]} `))) continue;
        out.push({ path, line: script.line + code.slice(0, m.index).split('\n').length - 1, message: `dataset.${m[1]} is read here, and nothing in the app gives an element ${attribute}: it is undefined. Write ${attribute}="…" on the element, or set element.dataset.${m[1]}.` });
      }
    }
  }
  return out.slice(0, 4);
}

/**
 * A sum of a field that no entry has: 0, whatever is put in. Asked to count how many of each are needed, Ajax wrote
 * sum(rows, 'total') of entries with a quantity and a price, and the list said "Total: 0.00".
 */
export function unknownField(own: Array<[path: string, text: string]>, all: string[]): Array<Habit & { path: string }> {
  for (const { path, text, code, lineAt } of scriptsOf(own)) {
    const taken = /import\s*\{([^}]*)\}\s*from/.exec(code)?.[1]?.match(/\b(?:sum|average|totals)\b/g) ?? [];
    if (!taken.length || !/from\s*['"]\.\/list\.js['"]/.test(text)) continue;
    for (const m of code.matchAll(new RegExp(`(?<![\\w$.])(${taken.join('|')})\\(`, 'g'))) {
      const call = text.slice(m.index, bracketEnd(code, m.index + m[0].length));
      const field = /,\s*(['"])(\w+)\1\s*\)?$/.exec(call)?.[2];
      if (!field || all.some((other) => new RegExp(`\\bname\\s*=\\s*["']?${field}\\b|(?<![\\w$])['"]?${field}['"]?\\s*:|\\.${field}\\s*=(?!=)|[{,]\\s*${field}\\s*[,}]`).test(other))) continue;
      const fields = [...new Set(all.flatMap((other) => [...other.matchAll(/<(?:input|select|textarea)\b[^>]*\bname\s*=\s*["']?(\w+)/gi)].map((f) => f[1]!)))];
      return [{ path, line: lineAt(m.index), message: `${m[1]}(…, '${field}') is 0 always: no entry has a "${field}". ${fields.length ? `What an entry has: ${fields.join(', ')}. ` : ''}For something worked out of them, write rows.reduce((all, row) => all + row.price * row.count, 0), with the names the entries have here.` }];
    }
  }
  return [];
}

/** The scripts of an app's own files, each with the line of its file it begins at. */
const scriptsOf = (own: Array<[path: string, text: string]>) =>
  own.flatMap(([path, text]) => (/\.html?$/i.test(path) ? partsOf(text).scripts : [{ line: 1, text }]).map((script) => ({ path, text: script.text, code: codeOnly(script.text), lineAt: (at: number) => script.line + script.text.slice(0, at).split('\n').length - 1 })));

/**
 * A page whose beginning is gone: it closes what it never opened. Ajax wrote a page again from its last lines, and looked
 * for the fault in the script.
 */
export function pageIsCut(html: string): string | null {
  const bare = html.replace(/<!--[\s\S]*?-->|<(script|style|template|textarea)\b[\s\S]*?<\/\1\s*>/gi, '');
  const shut = ['body', 'head', 'html'].filter((tag) => new RegExp(`</${tag}\\s*>`, 'i').test(bare) && !new RegExp(`<${tag}[\\s>]`, 'i').test(bare));
  return shut.length ? `the beginning of this page is missing: it closes </${shut[0]}> and never opens it. Write the whole page again, from <!doctype html> and its <head> (the title, the stylesheet) to </html>, with everything the page had before and what you are adding.` : null;
}

/**
 * The ids a script looks up that no element of the app is given, in a line for each file: what it finds is null, and
 * the script stops where that is used. The sandbox names the line, not the id: told of "null (reading
 * 'addEventListener')", Ajax changed another line each time. Nothing is said of a lookup the script is ready to find
 * empty, nor of an id that is put together as the app runs.
 */
export function missingIds(own: Array<[path: string, text: string]>, all: string[]): Array<Habit & { path: string }> {
  // (how an id put together begins: `id="row-${n}"`, `el.id = 'row-' + n`, `id={name}`)
  const begin = all.flatMap((text) => [...text.matchAll(/(?:\bid\s*=\s*\\?["']([^"'$<>\\]*)(?:\$\{|["']\s*\+)|(?<!\bdataset)\.id\s*=(?!=)\s*(?:`([^`$]*)\$\{|["']([^"']*)["']\s*\+|(?=[^"'`\s]))|\bid=\{\s*(?:`([^`$]*)\$\{|(?=[^"'`\s]))|(?:\s:|v-bind:)id=|\(\s*["']id["']\s*,\s*(?:`([^`$]*)\$\{|["']([^"']*)["']\s*\+|(?=[^"'`\s])))/g)].map((m) => m.slice(1).find((g) => g !== undefined) ?? ''));
  const missing = new Map<string, { line: number; ids: string[] }>();
  // (a script that no other file of a web page names is not run: the calculator.js of a starter that became a stopwatch)
  const page = own.some(([path, text]) => /\.html?$/i.test(path) && /<script\b[^>]*\bsrc=/i.test(text));
  const unused = (path: string) => page && !/\.html?$/i.test(path) && !own.some(([other, text]) => other !== path && text.includes(path.split('/').pop()!.replace(/\.\w+$/, '')));
  for (const { path, text, code, lineAt } of scriptsOf(own)) {
    if (unused(path)) continue;
    for (const m of code.matchAll(/\.(getElementById|querySelector)\(\s*(["'`])/g)) {
      const from = m.index + m[0].length;
      const end = text.indexOf(m[2]!, from);
      const id = /^([A-Za-z][\w-]*)$/.exec(m[1] === 'getElementById' ? text.slice(from, end) : text[from] === '#' ? text.slice(from + 1, end) : '')?.[1];
      if (!id || begin.some((b) => id.startsWith(b))) continue;
      // (ready to find none: `?.`, `?? `, `|| `, in an if, or its name asked about)
      const to = /(?<![\w$.])([A-Za-z_$][\w$]*)\s*=\s*(?:[\w$.!]+\s*\?\s*)?[\w$.]*$/.exec(code.slice(Math.max(0, m.index - 120), m.index))?.[1]?.replace(/\$/g, '\\$');
      if (/^\s*\)\s*(?:\?|\|\||&&|[!=]=)/.test(code.slice(end + 1)) || /(?:\bif\s*\(\s*!*|!)\s*[\w$.]*$/.test(code.slice(Math.max(0, m.index - 60), m.index))) continue;
      if (to && new RegExp(`(?<![\\w$.])${to}\\s*(?:\\?\\.|\\?\\?|&&|\\|\\||[!=]==?\\s*null)|[(!&|]\\s*${to}\\s*[)&|]`).test(code)) continue;
      if (all.some((text) => new RegExp(`(?<![\\w-])id\\s*[=:]\\s*\\{?\\s*\\\\?(?:["'\`]\\s*${id}\\s*\\\\?["'\`]|${id}[\\s>/])|\\(\\s*["'\`]id["'\`]\\s*,\\s*["'\`]${id}["'\`]`).test(text))) continue;
      const had = missing.get(path) ?? { line: lineAt(m.index), ids: [] };
      if (!had.ids.includes(id)) had.ids.push(id);
      missing.set(path, had);
    }
  }
  return [...missing].slice(0, 3).map(([path, { line, ids }]) => ({
    path,
    line,
    message: `this looks up ${ids.length > 1 ? 'ids' : 'an id'} that no element of the app has: ${ids.slice(0, 8).map((id) => `"${id}"`).join(', ')}. What it finds is null, and the script stops where that is used. Put the element${ids.length > 1 ? 's' : ''} in the page (before this runs), or look up the id${ids.length > 1 ? 's' : ''} it has.`,
  }));
}

/**
 * What was saved taken away each time the app is opened: a line that was put in to begin afresh while a fault was looked
 * for, and left there.
 */
export function wipesSaved(own: Array<[path: string, text: string]>): Array<Habit & { path: string }> {
  for (const { path, code, text, lineAt } of scriptsOf(own)) {
    for (const m of code.matchAll(/(?<![\w$.])(?:window\.)?localStorage\s*\.\s*(?:clear|removeItem)\(/g)) {
      const before = code.slice(0, m.index);
      if ((before.match(/[{(]/g)?.length ?? 0) !== (before.match(/[})]/g)?.length ?? 0)) continue;
      // (only where something is so, or on a click)
      const line = before.slice(Math.max(before.lastIndexOf('\n'), before.lastIndexOf(';')) + 1);
      if (/\bif\b|=>|&&|\|\||\?|\belse\b/.test(line) || /(?:\)|\belse|=>)\s*$/.test(before)) continue;
      return [{ path, line: lineAt(m.index), message: `"${text.slice(m.index, text.indexOf(')', m.index) + 1).slice(0, 60)}" stands outside any function: everything the user has saved is deleted each time the app is opened. Take this line out. (To try the app from empty, delete what you put in with its own buttons.)` }];
    }
  }
  return [];
}

/**
 * An app that reads from localStorage what nothing in it puts there, or only a function that is never called: it forgets
 * everything when it is opened again, and looks right until then.
 */
export function neverSaved(own: Array<[path: string, text: string]>, all: string[]): Array<Habit & { path: string }> {
  const scripts = scriptsOf(own);
  const reads = scripts.flatMap(({ path, code, lineAt }) => [...code.matchAll(/\blocalStorage\s*\.\s*getItem\(/g)].slice(0, 1).map((m) => ({ path, line: lineAt(m.index) })))[0];
  if (!reads) return [];
  const saves = scripts.flatMap((script) => [...script.code.matchAll(/\bsetItem\b|\blocalStorage\s*(?:\[|\.\s*(?!(?:getItem|removeItem|clear|key|length)\b)\w+\s*=[^=])/g)].map((m) => ({ ...script, at: m.index })));
  if (!saves.length) {
    // (kept by something that is not among the app's own scripts, or handed on whole)
    if (all.some((text) => /\bsetItem\b/.test(text)) || scripts.some(({ code }) => /\blocalStorage\b(?!\s*\??\s*[.[])/.test(code))) return [];
    return [{ ...reads, message: 'this reads what localStorage kept, and nothing in the app ever keeps anything there: it starts empty each time. Call localStorage.setItem(…) after every change.' }];
  }
  const idle = saves.map(({ path, code, at, lineAt }) => {
    for (const m of code.slice(0, at).matchAll(/\bfunction\s+([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{|\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\s*)?\(?[^()=;]*\)?\s*(?:=>\s*)?\{/g)) {
      const name = (m[1] ?? m[2])!;
      let depth = 1;
      for (let i = m.index + m[0].length; i < at && depth; i++) depth += code[i] === '{' ? 1 : code[i] === '}' ? -1 : 0;
      if (depth && all.reduce((n, text) => n + text.split(new RegExp(`(?<![\\w$])${name.replace(/\$/g, '\\$')}(?![\\w$])`)).length - 1, 0) === 1) return { path, line: lineAt(m.index), name };
    }
    return null;
  });
  const never = idle.every(Boolean) ? idle[0] : null;
  return never ? [{ path: never.path, line: never.line, message: `${never.name}() is never called, and only it keeps anything in localStorage: the app starts empty each time. Call it after every change.` }] : [];
}

/**
 * Where a value may have been set on nothing ("cannot set property of non-object"), which the sandbox says with no name,
 * and of the line that called for it. Ajax was told of `openEdit(item)`, held the item for what was missing, and changed
 * one thing after another for three minutes: the fields it looked up were not in the page yet.
 */
function setsOnNothing(file: string, line: number, own: Array<[path: string, text: string]>): string {
  const sets = /(?<![\w$.])([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\.([A-Za-z_$][\w$]*)\s*(?:[-+*/]|\|\||\?\?)?=(?![=>])/g;
  const scripts = scriptsOf(own);
  const here = scripts.filter(({ path }) => path === file || file.endsWith(`/${path}`)).map(({ code, lineAt }) => ({ code, from: lineAt(0) })).filter(({ from }) => from <= line).at(-1);
  const said = here?.code.split('\n').slice(line - here.from, line - here.from + 1)[0];
  if (said === undefined || said.search(sets) >= 0) return '';
  const names = [...said.matchAll(/(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(/g)].map((m) => m[1]!);
  for (const name of names) {
    for (const { path, code, lineAt } of scripts) {
      const made = new RegExp(`\\bfunction\\s+${literal(name)}\\s*\\([^)]*\\)\\s*\\{|(?<![\\w$.])${literal(name)}\\s*=\\s*(?:async\\s*)?(?:function\\s*)?(?:\\([^)]*\\)|[\\w$]+)\\s*(?:=>\\s*)?\\{`).exec(code);
      if (!made) continue;
      const from = made.index + made[0].length;
      const places = [...code.slice(from, bracketEnd(code, from)).matchAll(sets)].filter((m) => !/^(?:this|document|window|location)$|\.(?:style|dataset|classList)$/.test(m[1]!)).map((m) => `${m[1]}.${m[2]} (${path}:${lineAt(from + m.index)})`);
      if (places.length) return ` (That line calls ${name}(), and it happened in there: what stands before the dot is null or undefined in one of ${[...new Set(places)].slice(0, 6).join(', ')}. document.getElementById finds an element only once it is in the page: append it first, or look in what it was made in, with .querySelector.)`;
    }
  }
  return '';
}

/**
 * Which bracket a script that cannot be read leaves open, or shuts twice. The sandbox says "expected RParen" and the
 * place where it gave up: an edit of Ajax's had left out one "}", and it looked for a hidden character.
 */
function openBracket(message: string, own: Array<[path: string, text: string]>): string {
  const file = /([\w./@-]+\.(?:m?[jt]s|html?)):\d+/.exec(message)?.[1];
  const scripts = scriptsOf(own).filter(({ path }) => file && (path === file || file.endsWith(`/${path}`)));
  for (const { text, code, lineAt } of scripts) {
    const line = (at: number) => `line ${lineAt(at)} (\`${text.slice(text.lastIndexOf('\n', at) + 1).split('\n', 1)[0]!.trim().slice(0, 90)}\`)`;
    const open: Array<{ at: number; last: number }> = [];
    for (let i = 0; i < code.length; i++) {
      const c = code[i]!;
      if (/[([{]/.test(c)) open.push({ at: i, last: -1 });
      else if (/[)\]}]/.test(c)) {
        const begun = open.at(-1);
        if (!begun) return ` (The "${c}" in line ${lineAt(i)} closes nothing: it is one too many, or what it closed was taken out.)`;
        const needs = CLOSES[code[begun.at]!]!;
        if (needs !== c) return ` (A "${needs}" is missing: the "${code[begun.at]}" of ${line(begun.at)} is still open where the "${c}" of line ${lineAt(i)} stands. Put "${needs}" in before that.)`;
        open.pop();
        // (the first after which a line begins anew: what follows was not to be inside)
        const around = open.at(-1);
        if (around && around.last < 0 && /^\s*(?:\n\s*[\w$]|$)/.test(code.slice(i + 1, i + 200))) around.last = i;
      }
    }
    const begun = open.at(-1);
    if (begun) return ` (A "${CLOSES[code[begun.at]!]}" is missing: the "${code[begun.at]}" of ${line(begun.at)} is never closed.${begun.last >= 0 && open.length === 1 ? ` It may belong right after the "${code[begun.last]}" of line ${lineAt(begun.last)}.` : ''})`;
  }
  return '';
}
const CLOSES: Record<string, string> = { '(': ')', '[': ']', '{': '}' };

/**
 * Where a fault was, when the line the sandbox names has nothing of it. A function of one file that fails while another
 * file calls it is told of by the line of the call: of "calculator.js:26 — undefined is not a function (property
 * "slice")", with no slice there, Ajax went over calculator.js for two minutes, and the slice was in app.js. Empty where
 * the line named is the right one, or nothing better is known.
 */
export function faultIsAt(message: string, own: Array<[path: string, text: string]>): string {
  if (/\bSyntaxError\b/.test(message)) return openBracket(message, own);
  const m = /([\w./@-]+\.(?:m?[jt]sx?|html?)):(\d+)(?::\d+)?\s*[—–-]+\s*([\s\S]*)/.exec(message);
  if (!m) return '';
  const property = /\(property "([\w$]+)"\)|\b(?:reading|setting) '([\w$]+)'/.exec(m[3]!);
  const name = property?.[1] ?? property?.[2] ?? /^([\w$]+) is not (?:defined|a function)/.exec(m[3]!)?.[1];
  if (!name) return /cannot set propert(?:y|ies) of (?:a )?(?:non-object|null|undefined)/i.test(m[3]!) ? setsOnNothing(m[1]!, Number(m[2]), own) : '';
  const word = name.replace(/\$/g, '\\$');
  const is = new RegExp(property ? `\\.\\s*${word}(?![\\w$])` : `(?<![\\w$.])${word}(?![\\w$])`, 'g');
  const named = own.find(([path]) => path === m[1] || m[1]!.endsWith(`/${path}`));
  // (a statement of several lines is named by its first)
  if (!named || named[1].split('\n').slice(Number(m[2]) - 1, Number(m[2]) + 3).some((line) => line.search(is) >= 0)) return '';
  const places = scriptsOf(own).flatMap(({ path, code, lineAt }) => [...code.matchAll(is)].map((found) => `${path}:${lineAt(found.index)}`));
  const at = [...new Set(places.length > 4 ? places.map((p) => p.replace(/:\d+$/, '')) : places)];
  return at.length && at.length <= 4 ? ` (That line has no ${property ? '.' : ''}${name}: it calls the code where this happened. ${property ? '.' : ''}${name} is in ${at.join(', ')}.)` : '';
}

/** What a browser has under these names already: a call of one is not of what a file of the app gives. */
const WINDOWS_OWN = new Set(['alert', 'atob', 'blur', 'btoa', 'close', 'confirm', 'fetch', 'find', 'focus', 'getSelection', 'moveBy', 'moveTo', 'open', 'print', 'prompt', 'scroll', 'scrollBy', 'scrollTo', 'stop', 'structuredClone', 'require']);

/**
 * A function called in one file that another file of the app gives and this one does not import, and one that is imported
 * from a file that has none of that name. The sandbox names the line where it was missed: told of "list.js:40: money is
 * not defined (in summary)", Ajax went over list.js for a minute, where the call, and the import it lacked, were in app.js.
 */
export function notImported(own: Array<[path: string, text: string]>): Array<Habit & { path: string }> {
  const scripts = scriptsOf(own);
  const names = (list: string, which: 0 | 1) => list.split(',').map((one) => one.trim().split(/\s+as\s+/)).flatMap((pair) => { const name = pair[which] ?? pair[0]; return name && /^[\w$]+$/.test(name) ? [name] : []; });
  const gives = new Map<string, Set<string> | null>();
  for (const { path, code } of scripts) {
    if (/\.html?$/i.test(path)) continue;
    const given = [...code.matchAll(/\bexport\s+(?:async\s+)?(?:function\s*\*?|class|const|let|var)\s+([\w$]+)/g)].map((m) => m[1]!);
    for (const m of code.matchAll(/\bexport\s*\{([^}]*)\}/g)) given.push(...names(m[1]!, 1));
    // (what is handed on whole, or taken apart as it is given, is not read here)
    gives.set(path, /\bexport\s*(?:\*|(?:const|let|var)\s*[{[])/.test(code) ? null : new Set(given));
  }
  const found: Array<Habit & { path: string }> = [];
  for (const { path, text, code, lineAt } of scripts) {
    const has = new Map<string, string[]>();
    for (const m of code.matchAll(/\bimport\s+(?:[\w$]+\s*,\s*)?\{([^}]*)\}\s*from\s*(["'])/g)) {
      const quote = m.index + m[0].length;
      const from = text.slice(quote, text.indexOf(m[2]!, quote));
      if (!from.startsWith('.')) continue;
      const at = from.split('/').reduce<string[]>((all, part) => (part === '..' ? all.slice(0, -1) : part === '.' ? all : [...all, part]), path.split('/').slice(0, -1)).join('/');
      has.set(at, [...(has.get(at) ?? []), ...names(m[1]!, 0)]);
      const given = gives.get(at);
      const none = given ? names(m[1]!, 0).filter((name) => name !== 'default' && !given.has(name)) : [];
      if (given && none.length) found.push({ path, line: lineAt(m.index), message: `${at} gives no ${none.map((n) => `"${n}"`).join(', ')}: ${given.size ? `it gives ${[...given].slice(0, 12).join(', ')}` : 'it exports nothing'}.` });
    }
    for (const [at, given] of gives) {
      if (at === path || !given) continue;
      for (const name of given) {
        const n = name.replace(/\$/g, '\\$');
        const call = new RegExp(`(?<![\\w$.])${n}\\s*\\(`).exec(code);
        if (!call || WINDOWS_OWN.has(name)) continue;
        // (declared here, a parameter, imported from anywhere, a method of this name, or put on the window by any file)
        if (new RegExp(`\\b(?:function\\s*\\*?|class|const|let|var)\\s+${n}(?![\\w$])|\\b(?:import|const|let|var)\\b[^;()]*[{,[\\s]${n}\\s*[,}\\]=]|[({,[]\\s*(?:\\.\\.\\.)?${n}\\s*[,)}\\]=:]|(?<![\\w$.])${n}\\s*=>|(?<![\\w$.])${n}\\s*\\([^()]*\\)\\s*\\{`).test(code)) continue;
        if (scripts.some((s) => new RegExp(`\\b(?:window|globalThis|self)\\s*\\.\\s*${n}\\s*=`).test(s.code))) continue;
        found.push({ path, line: lineAt(call.index), message: `${name}() is given by ${at}, and this file does not import it: it stops here with "${name} is not defined". Write import { ${[...new Set([...(has.get(at) ?? []), name])].join(', ')} } from that file.` });
      }
    }
  }
  return found.slice(0, 4);
}

/** An id on more than one element of a page: a script looking it up gets the first. (Inside a drawing they are its own affair.) */
function repeatedIds(markup: string): Array<{ at: number; message: string }> {
  const plain = markup.replace(/<(svg|style|template)\b[\s\S]*?<\/\1>/gi, (part) => part.replace(/[^\n]/g, ' '));
  const seen = new Map<string, Array<{ at: number; tag: string }>>();
  for (const m of plain.matchAll(/<([a-z][\w-]*)\b([^<>]*)>/gi)) {
    const id = /\sid\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'>]+))/i.exec(m[2]);
    if (id) seen.set(id[1] ?? id[2] ?? id[3], [...(seen.get(id[1] ?? id[2] ?? id[3]) ?? []), { at: m.index, tag: m[1].toLowerCase() }]);
  }
  return [...seen].filter(([, on]) => on.length > 1).slice(0, 4).map(([id, on]) => ({
    at: on[1].at,
    message: `the id "${id}" is on ${on.length} elements (${on.slice(0, 4).map(({ tag }) => `<${tag}>`).join(', ')}): getElementById('${id}') gives only the first, the <${on[0].tag}>. Give each its own.`,
  }));
}

/**
 * The habits in one file of JSX, which runs on SoftN's own React. (The starter's vendor/react.js is React itself, and
 * JSX never uses it.)
 */
export function jsxHabits(source: string): Habit[] {
  const code = codeOnly(source);
  for (const m of code.matchAll(/<select(?=[\s>])/g)) {
    let end = m.index;
    for (let depth = 0; end < code.length && end < m.index + 4000 && (depth || code[end] !== '>'); end++) {
      if (code[end] === '{') depth++;
      else if (code[end] === '}') depth--;
    }
    // (one that takes several begins with none chosen, and a spread may bring anything)
    if (/[\s}](?:ref\s*=|multiple\b)|\{\s*\.\.\./.test(code.slice(m.index, end))) continue;
    return [{
      line: code.slice(0, m.index).split('\n').length,
      message: "a <select> shows its last option at first here, whatever its value says. Keep the choice in state (value={choice} and onChange), and add ref={(el) => { if (el) el.value = choice; }}.",
    }];
  }
  return [];
}

/** Modules of Python's own that the backend's Python has not got, with what to use instead. */
const NOT_IN_PYTHON: Record<string, string> = {
  sqlite3: 'The database is the built-in sqlite.open("app.db"): .all(sql, params), .first(…), .run(…).',
  csv: 'Write the lines with join().',
  uuid: 'Make an id from random or hashlib.',
  secrets: 'Make an id from random or hashlib.',
  hmac: 'hashlib is there.',
  decimal: 'Count money in cents, as whole numbers.',
  calendar: 'datetime is there.',
  zoneinfo: 'datetime is there.',
};

/**
 * What stops an embedded backend before its first answer: a JavaScript, TypeScript or Python one is a single script,
 * run as it is written. `beside`: the names a Python file of the app could be imported by.
 */
export function backendHabits(source: string, language: 'script' | 'python', beside: ReadonlySet<string> = new Set()): Habit[] {
  const found: Habit[] = [];
  const add = (at: number, message: string) => found.push({ line: source.slice(0, at).split('\n').length, message });
  if (language === 'python') {
    const code = only(source, 'py', (_, kind) => kind === 'code');
    for (const m of code.matchAll(/^([ \t]*)(?:import|from)[ \t]+([\w.]+(?:[ \t]*,[ \t]*[\w.]+)*)/gm)) {
      // (tried, with another way where it is not there)
      const outer = code.slice(0, m.index).split('\n').findLast((line) => line.trim() && /^[ \t]*/.exec(line)![0].length < m[1].length);
      if (outer && /^\s*(?:try|except\b.*)\s*:/.test(outer)) continue;
      for (const name of m[2].split(',').map((part) => part.trim().split('.')[0])) {
        const instead = Object.hasOwn(NOT_IN_PYTHON, name) ? NOT_IN_PYTHON[name] : null;
        if (beside.has(name)) add(m.index, `the backend is one file here, and cannot import ${name} from the app: put its code in this file.`);
        else if (instead) add(m.index, `the backend's Python has no ${name} module. ${instead}`);
      }
    }
    return found;
  }
  const code = codeOnly(source);
  const first = (pattern: RegExp, message: string) => {
    const m = pattern.exec(code);
    if (m) add(m.index + m[0].length - m[0].trimStart().length, message);
  };
  // (`export: exportCsv,` and `export(req) {…}` are names in an object)
  first(/^[ \t]*import\b(?!\s*[.(:,=])(?!\s+type\b)/m, 'the backend is one script here, and cannot import: put the code in this file. sqlite is built in, with no import.');
  first(/^[ \t]*export\b(?!\s*[.(:,=])(?!\s+(?:type|interface|declare)\b)/m, 'the backend is one script here, with no exports: write "function handleRequest(req)" without "export".');
  // (a file for Node as well asks first whether they are there)
  if (!/\btypeof\s+(?:module|exports|require)\b/.test(code)) first(/(?<![.\w$])(?:require\s*\(|module\s*\.\s*exports\b)/, 'the backend is one script here, with no require() or module.exports: put the code in this file. sqlite is built in.');
  first(/(?<![.\w$])(?:async\s+function\s+handleRequest\b|handleRequest\s*=\s*async\b)/, 'handleRequest must answer at once here: without async, await or a promise. sqlite answers at once too.');
  return found;
}

/** A program's comments, and its strings, by language. An unclosed one goes to the file's end. */
const WORDS = {
  js: [/\/\/[^\n]*/, /"[^"\\\n]*(?:\\[\s\S][^"\\\n]*)*"?|'[^'\\\n]*(?:\\[\s\S][^'\\\n]*)*'?|`[^`\\]*(?:\\[\s\S][^`\\]*)*`?/],
  php: [/\/\/[^\n]*|#[^\n]*/, /"[^"\\]*(?:\\[\s\S][^"\\]*)*"?|'[^'\\]*(?:\\[\s\S][^'\\]*)*'?|<<<[ \t]*["']?(?<label>\w+)["']?\r?\n[\s\S]*?(?:\n[ \t]*\k<label>\b|$)/],
  py: [/#[^\n]*/, /"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"[^"\\\n]*(?:\\[\s\S][^"\\\n]*)*"?|'[^'\\\n]*(?:\\[\s\S][^'\\\n]*)*'?/],
  // (`'a` is a lifetime far more often than a character)
  rs: [/\/\/[^\n]*/, /r#+"[\s\S]*?(?:"#|$)|"[^"\\]*(?:\\[\s\S][^"\\]*)*"?/],
} as const;

/** The parts of a program that `keeps` takes, each where it stands, with the rest of it blanked. */
function only(source: string, language: keyof typeof WORDS, keeps: (part: string, kind: 'code' | 'string' | 'comment') => boolean): string {
  const [comment, string] = WORDS[language];
  const blockComment = language === 'py' ? '' : '\\/\\*[\\s\\S]*?(?:\\*\\/|$)|';
  const kept = (part: string, kind: 'code' | 'string' | 'comment') => (keeps(part, kind) ? part : part.replace(/[^\n]/g, ' '));
  let out = '';
  let at = 0;
  for (const m of source.matchAll(new RegExp(`${blockComment}${comment.source}|(?<said>${string.source})`, 'g'))) {
    out += kept(source.slice(at, m.index), 'code') + kept(m[0], m.groups?.said === undefined ? 'comment' : 'string');
    at = m.index + m[0].length;
  }
  return out + kept(source.slice(at), 'code');
}

/** What SQL or a backend asks SQLite's clock for: its first use, as a habit. `language`: what the file is written in. */
export function sqlClock(source: string, language: 'sql' | keyof typeof WORDS = 'sql'): Habit | null {
  const sql = language === 'sql';
  const code = sql ? source.replace(/--[^\n]*|\/\*[\s\S]*?(?:\*\/|$)/g, (comment) => comment.replace(/[^\n]/g, ' ')) 
    : only(source, language, (part, kind) => kind === 'string' && /\b(?:select|insert|update|delete|create|alter|replace|values|where)\b/i.test(part));
  // (in a program's strings `current_time` in small letters is a key more often than SQL)
  const word = new RegExp('(?<![\\w$])CURRENT_(?:TIMESTAMP|DATE|TIME)\\b', sql ? 'i' : '');
  const call = /(?<!new\s+|[.>$\\\w])(?:(?:datetime|date|time|julianday|unixepoch)\s*\(\s*|strftime\s*\(\s*(?:'[^']*'|"[^"]*")\s*,\s*)\\?["']now\\?["']/i;
  const found = [code.search(word), code.search(call)].filter((at) => at >= 0);
  if (!found.length) return null;
  return {
    line: code.slice(0, Math.min(...found)).split('\n').length,
    message: "SQLite's clock stands still here: CURRENT_TIMESTAMP and 'now' always give 2026-01-01 00:00:00. Give the time from the app's code, as a value of the INSERT: gmdate('c') in PHP, new Date().toISOString() in JavaScript.",
  };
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

/** The habits in one page: its own scripts, and Vue's template marks. */
export function pageHabits(html: string, runtimeVue = false, given: readonly string[] = []): Habit[] {
  const { scripts, markup } = partsOf(html);
  const out: Habit[] = [];
  const lineAt = (index: number) => html.slice(0, index).split('\n').length;
  for (const { line, text } of scripts) for (const habit of scriptHabits(text, runtimeVue, given)) out.push({ line: line - 1 + habit.line, message: habit.message });
  for (const { at, message } of repeatedIds(markup)) out.push({ line: lineAt(at), message });
  if (runtimeVue) {
    const marks = /\s(?:v-(?:if|for|model|show|on|bind|text|html)\b|@[a-z]+(?:\.[a-z]+)*\s*=)|\{\{/.exec(markup.replace(/<style\b[\s\S]*?<\/style>/gi, (style) => style.replace(/[^\n]/g, ' ')));
    if (marks) out.push({ line: lineAt(marks.index + 1), message: "this app's Vue has no template compiler: {{…}}, v-… and @… in the page are not read. Return h(…) from setup() instead." });
  }
  return out;
}
