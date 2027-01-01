/**
 * A web page's text, as a model reads it: its headings, paragraphs, lists, tables and code, without the menus around them.
 * Read from the HTML itself, with no document made of it (nothing of the page's loads or runs, and it reads the same in a
 * worker or a test), so a page that writes its words with a script has none here: that is the browser's (`browser`).
 */

const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']);
/** Left out with all they hold. */
const DROPPED = new Set(['script', 'style', 'noscript', 'template', 'svg', 'math', 'iframe', 'object', 'canvas', 'audio', 'video', 'select', 'button', 'textarea', 'dialog']);
/** What is around a page's text rather than in it. */
const AROUND = new Set(['nav', 'footer', 'aside', 'menu']);
const MAIN = new Set(['main', 'article']);
/** Their text ends only at their own end tag. */
const RAW = new Set(['script', 'style', 'textarea', 'title', 'noscript', 'iframe']);
const BLOCK = new Set(['address', 'article', 'aside', 'blockquote', 'body', 'center', 'dd', 'details', 'div', 'dl', 'dt', 'fieldset', 'figcaption', 'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'li', 'main', 'nav', 'ol', 'p', 'pre', 'section', 'summary', 'table', 'tbody', 'td', 'tfoot', 'th', 'thead', 'tr', 'ul']);

/**
 * Elements whose end tag may be left out: what starts beside one, and the end of what holds it, end it too. `nest` is what
 * may hold others of its kind inside it.
 */
const row = { nest: /^table$/, holder: /^(table|tbody|thead|tfoot)$/, starts: /^(tr|tbody|tfoot)$/ };
const cell = { nest: /^table$/, holder: /^(table|tbody|thead|tfoot|tr)$/, starts: /^(td|th|tr|tbody|tfoot)$/ };
const term = { nest: /^dl$/, holder: /^dl$/, starts: /^(dt|dd)$/ };
const OPEN_ENDED: Record<string, { nest: RegExp; holder: RegExp; starts: RegExp } | undefined> = {
  li: { nest: /^(ul|ol|menu)$/, holder: /^(ul|ol|menu)$/, starts: /^li$/ },
  tr: row,
  td: cell,
  th: cell,
  dt: term,
  dd: term,
};

const ENTITIES: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', copy: '©', reg: '®', trade: '™', hellip: '…', mdash: '—', ndash: '–', minus: '−', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', sbquo: '‚', bdquo: '„',
  laquo: '«', raquo: '»', lsaquo: '‹', rsaquo: '›', bull: '•', middot: '·', deg: '°', times: '×', divide: '÷', plusmn: '±', frac12: '½', frac14: '¼', frac34: '¾', sup2: '²', sup3: '³', euro: '€', pound: '£', yen: '¥', cent: '¢',
  sect: '§', para: '¶', dagger: '†', larr: '←', rarr: '→', uarr: '↑', darr: '↓', harr: '↔', check: '✓', star: '☆', starf: '★', ensp: ' ', emsp: ' ', thinsp: ' ', zwj: '', zwnj: '', shy: '', infin: '∞', ne: '≠', le: '≤', ge: '≥', asymp: '≈',
  agrave: 'à', aacute: 'á', acirc: 'â', atilde: 'ã', auml: 'ä', aring: 'å', aelig: 'æ', ccedil: 'ç', egrave: 'è', eacute: 'é', ecirc: 'ê', euml: 'ë', igrave: 'ì', iacute: 'í', icirc: 'î', iuml: 'ï', ntilde: 'ñ', ograve: 'ò', oacute: 'ó', ocirc: 'ô',
  otilde: 'õ', ouml: 'ö', oslash: 'ø', ugrave: 'ù', uacute: 'ú', ucirc: 'û', uuml: 'ü', yacute: 'ý', szlig: 'ß', yuml: 'ÿ', Agrave: 'À', Aacute: 'Á', Acirc: 'Â', Auml: 'Ä', Aring: 'Å', AElig: 'Æ', Ccedil: 'Ç', Egrave: 'È', Eacute: 'É', Ecirc: 'Ê',
  Iacute: 'Í', Ntilde: 'Ñ', Oacute: 'Ó', Ocirc: 'Ô', Ouml: 'Ö', Oslash: 'Ø', Uacute: 'Ú', Uuml: 'Ü', oelig: 'œ', OElig: 'Œ', scaron: 'š', Scaron: 'Š', alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', mu: 'μ', micro: 'µ', pi: 'π', sigma: 'σ', omega: 'ω', Omega: 'Ω', Delta: 'Δ',
};

export function unescapeHtml(text: string): string {
  return text.replace(/&(?:#x([0-9a-f]{1,6})|#(\d{1,7})|([a-z][a-z0-9]{1,11}));?/gi, (whole, hex?: string, dec?: string, name?: string) => {
    if (name !== undefined) return ENTITIES[name] ?? whole;
    const code = hex ? parseInt(hex, 16) : Number(dec);
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code < 0xe000) ? String.fromCodePoint(code) : '';
  });
}

interface Tag {
  name: string;
  close: boolean;
  attrs: Record<string, string>;
}
export type Piece = { text: string } | Tag;

const ATTR = /([^\s=/>"']+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;

/** The page as its texts and tags, one after the other. */
export function* pieces(html: string): Generator<Piece> {
  let at = 0;
  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open < 0) {
      yield { text: html.slice(at) };
      return;
    }
    if (open > at) yield { text: html.slice(at, open) };
    if (html.startsWith('<!--', open)) {
      const end = html.indexOf('-->', open + 4);
      at = end < 0 ? html.length : end + 3;
      continue;
    }
    const head = /^<(\/?)([a-zA-Z][a-zA-Z0-9:-]*)/.exec(html.slice(open, open + 64));
    if (!head) {
      // (<!doctype>, <?xml ?>, or a "<" that is only a character)
      const other = /^<[!?/]/.test(html.slice(open, open + 2));
      const end = other ? html.indexOf('>', open) : open;
      if (!other) yield { text: '<' };
      at = end < 0 ? html.length : end + 1;
      continue;
    }
    // Its end: the first ">" that is not inside a quoted value.
    let end = open + head[0].length;
    for (let quote = ''; end < html.length; end++) {
      const c = html[end]!;
      if (quote) {
        if (c === quote) quote = '';
      } else if (c === '>') break;
      else if ((c === '"' || c === "'") && /=\s*$/.test(html.slice(Math.max(0, end - 8), end))) quote = c;
    }
    const name = head[2]!.toLowerCase();
    const attrs: Record<string, string> = {};
    if (!head[1]) for (const m of html.slice(open + head[0].length, end).matchAll(ATTR)) attrs[m[1]!.toLowerCase()] ??= unescapeHtml(m[2] ?? m[3] ?? m[4] ?? '');
    yield { name, close: !!head[1], attrs };
    at = end + 1;
    if (!head[1] && RAW.has(name)) {
      const stop = html.slice(at).search(new RegExp(`</${name}[\\s>/]`, 'i'));
      const last = stop < 0 ? html.length : at + stop;
      if (last > at) yield { text: html.slice(at, last) };
      at = last;
    }
  }
}

const squeeze = (s: string) => s.replace(/[\s\u00a0\u200b]+/g, ' ').trim();

// (a page that hides its body until a script has run is still the page)
const hidden = (t: Tag) => t.name !== 'body' && t.name !== 'html' && ('hidden' in t.attrs || t.attrs['aria-hidden'] === 'true' || /display\s*:\s*none|visibility\s*:\s*hidden/i.test(t.attrs.style ?? ''));

export interface Readable {
  title: string;
  /** When it says it was published or changed. */
  date: string;
  text: string;
  /** How many links its own text has. */
  links: number;
}

/** The page's own text. `base`: where it is (its links are written in full); `links`: each link with where it goes. */
export function readHtml(html: string, base: string, links = false): Readable {
  let title = '';
  let date = '';
  const lines: Array<{ text: string; main: boolean; around: boolean }> = [];
  let words = '';
  let prefix = '';
  let pre = false;
  /** The tables open here, the innermost last: the cells of each one's row, and whether one of them is open. */
  const tables: Array<{ cells: string[] | null; open: boolean }> = [];
  let inTitle = false;
  let count = 0;
  let inHead = false;
  const skip = { name: '', depth: 0, held: 0 };
  const depth = { main: 0, around: 0 };
  const lists: string[] = [];
  /** The link open here, its words apart from the others until it ends. */
  let link: { href: string; said: string } | null = null;

  const say = (s: string) => {
    if (link) link.said += s;
    else words += s;
  };
  /** The link's words, with where it goes after the first of them (a card that is one link is several lines). */
  const endLink = () => {
    const said = link ? squeeze(link.said) : '';
    if (!link || !said) return;
    const edge = (at: RegExp) => (at.test(link!.said) ? ' ' : '');
    words += link.href ? `${edge(/^\s/)}[${said.replace(/[[\]]/g, '')}](${link.href})${edge(/\s$/)}` : link.said;
    link = { href: '', said: '' };
  };
  const flush = () => {
    endLink();
    const text = pre ? words.replace(/^\n+/, '').trimEnd() : words.split('\n').map(squeeze).filter(Boolean).join('\n');
    words = '';
    if (text) lines.push({ text: pre ? `\`\`\`\n${text}\n\`\`\`` : prefix + text, main: depth.main > 0, around: depth.around > 0 });
    if (text) prefix = '';
  };
  const endCell = () => {
    const table = tables.at(-1);
    if (!table?.cells) return;
    endLink();
    const said = squeeze(words);
    if (table.open || said) table.cells.push(said);
    words = '';
    table.open = false;
  };
  const endRow = () => {
    const table = tables.at(-1);
    if (!table?.cells) return;
    endCell();
    words = table.cells.some(Boolean) ? table.cells.join(' | ') : '';
    table.cells = null;
    flush();
  };
  const where = (href: string) => {
    try {
      const url = new URL(href, base);
      return /^https?:$/.test(url.protocol) ? url.href : '';
    } catch {
      return '';
    }
  };

  for (const piece of pieces(html)) {
    if ('text' in piece) {
      if (inTitle) title ||= squeeze(unescapeHtml(piece.text));
      else if (!skip.depth && !inHead) say(pre ? unescapeHtml(piece.text) : unescapeHtml(piece.text).replace(/\s+/g, ' '));
      continue;
    }
    const { name, close, attrs } = piece;
    if (skip.depth) {
      const ends = OPEN_ENDED[skip.name];
      const over =
        skip.name === 'p' ? name !== 'p' ? BLOCK.has(name) : !close
        : !!ends && skip.held === 0 && (close ? ends.holder.test(name) : ends.starts.test(name));
      if (!over) {
        if (ends?.nest.test(name)) skip.held += close ? -1 : 1;
        else if (name === skip.name && skip.held === 0) skip.depth += close ? -1 : 1;
        continue;
      }
      // (what ended it is read as itself)
      skip.depth = 0;
    }
    if (name === 'title') {
      // (an <svg>'s title is skipped with it)
      inTitle = !close;
      continue;
    }
    if (name === 'head') inHead = !close;
    if (name === 'body') inHead = false;
    if (name === 'meta' && !date && /^(article:(published|modified)_time|og:updated_time|date|last-modified|datepublished)$/i.test(attrs.property ?? attrs.name ?? attrs.itemprop ?? '')) date = squeeze(attrs.content ?? '').slice(0, 40);
    if (inHead) {
      if (!close && !VOID.has(name) && DROPPED.has(name)) Object.assign(skip, { name, depth: 1, held: 0 });
      continue;
    }
    if (!close && !VOID.has(name) && (DROPPED.has(name) || hidden(piece))) {
      Object.assign(skip, { name, depth: 1, held: 0 });
      continue;
    }
    if (name === 'br') {
      say('\n');
      continue;
    }
    if (name === 'a') {
      // (one starts where the last ends: there is no link in a link)
      if (link && !squeeze(link.said)) words += link.said;
      endLink();
      if (!close && !depth.around && /^https?:/.test(where(attrs.href ?? ''))) count++;
      link = close ? null : { href: links ? where(attrs.href ?? '') : '', said: '' };
      continue;
    }
    if (name === 'table') {
      if (close) {
        endRow();
        tables.pop();
        flush();
      } else {
        // (one in another's cell is the page's layout: what came before it is a line of its own, and so is each of its rows)
        const outer = tables.at(-1);
        if (outer?.cells) {
          endRow();
          outer.cells = [];
        } else flush();
        tables.push({ cells: null, open: false });
      }
      continue;
    }
    const table = tables.at(-1);
    if (table && (name === 'td' || name === 'th')) {
      if (close) {
        if (table.open) endCell();
      } else {
        if (table.open || squeeze(words)) endCell();
        table.cells ??= [];
        table.open = true;
      }
      continue;
    }
    if (table && /^(tr|thead|tbody|tfoot)$/.test(name)) {
      endRow();
      flush();
      if (name === 'tr' && !close) table.cells = [];
      continue;
    }
    if (!BLOCK.has(name)) continue;
    // (a block inside a table's cell is part of the cell's text)
    if (table?.cells) {
      say(' ');
      continue;
    }
    flush();
    if (AROUND.has(name)) depth.around = Math.max(0, depth.around + (close ? -1 : 1));
    if (MAIN.has(name) || attrs.role === 'main') depth.main = Math.max(0, depth.main + (close ? -1 : 1));
    if (name === 'pre') pre = !close;
    else if (name === 'ul' || name === 'ol') {
      if (close) lists.pop();
      else lists.push(name);
    } else prefix = close ? '' : name === 'li' ? `${'  '.repeat(Math.max(0, lists.length - 1))}- ` : name === 'blockquote' ? '> ' : /^h[1-6]$/.test(name) ? `${'#'.repeat(Number(name[1]))} ` : prefix;
  }
  flush();

  const length = (list: typeof lines) => list.reduce((n, l) => n + l.text.length, 0);
  const own = lines.filter((l) => !l.around);
  const main = own.filter((l) => l.main);
  // The page's main part where it has one that holds something; else all but its menus; else whatever there is.
  const kept = length(main) >= 200 || (main.length && length(main) * 3 >= length(own)) ? main : length(own) >= 200 || length(own) * 3 >= length(lines) ? own : lines;
  const text = kept.map((l, i) => (i && !(/^\s*- /.test(l.text) && /^\s*- /.test(kept[i - 1]!.text)) ? `\n${l.text}` : l.text)).join('\n');
  return { title, date, text, links: count };
}

/** `bytes` as text, in the encoding its header or the page itself names. */
export function decodePage(bytes: Uint8Array, contentType: string): string {
  const named = /charset\s*=\s*["']?([\w-]+)/i.exec(contentType)?.[1] ?? /<meta[^>]+charset\s*=\s*["']?\s*([\w-]+)/i.exec(new TextDecoder('latin1').decode(bytes.subarray(0, 2048)))?.[1] ?? 'utf-8';
  try {
    return new TextDecoder(named).decode(bytes);
  } catch {
    return new TextDecoder().decode(bytes);
  }
}

const SMALL = new Set(['the', 'and', 'for', 'are', 'was', 'what', 'when', 'where', 'which', 'who', 'how', 'does', 'did', 'with', 'from', 'that', 'this', 'there', 'about', 'its']);

/** The parts of `text` that speak of `query`, each under its heading, up to `most` characters; null where none does. */
export function partsAbout(text: string, query: string, most = 6000): string | null {
  const words = [...new Set(query.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((w) => w.length > 1 && !SMALL.has(w)))];
  if (!words.length) return null;
  const lines = text.split('\n').filter((l) => l.trim());
  const scored = lines
    .map((line, i) => {
      const lower = line.toLowerCase();
      return { i, score: words.filter((w) => lower.includes(w)).length };
    })
    .filter((l) => l.score > 0)
    .sort((a, b) => b.score - a.score || a.i - b.i);
  if (!scored.length) return null;
  const keep = new Set<number>();
  let chars = 0;
  for (const { i } of scored) {
    let heading = i;
    while (heading > 0 && !/^#{1,6} /.test(lines[heading]!)) heading--;
    const wanted = [heading, i - 1, i, i + 1].filter((n) => n >= 0 && n < lines.length && !keep.has(n));
    const more = wanted.reduce((n, at) => n + lines[at]!.length + 1, 0);
    if (chars && chars + more > most) break;
    for (const at of wanted) keep.add(at);
    chars += more;
  }
  const order = [...keep].sort((a, b) => a - b);
  return order.map((i, n) => (n && order[n - 1] !== i - 1 ? `…\n${lines[i]}` : lines[i])).join('\n');
}
