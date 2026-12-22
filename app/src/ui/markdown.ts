import { escapeHtml } from './dom';

/** Whether the project has a file at `path` ('src/index.html'): a link to one is a button that opens it. */
export type IsFile = (path: string) => boolean;

/**
 * Enough Markdown for chat replies: fenced code (with its language and a Copy
 * button), inline code, bold, italics, words struck out, headings, lists,
 * tables, quotes, rules and links. Everything is escaped first, so a reply can
 * never inject markup: the only tags are the ones written here, and links go
 * only to http(s). A link to a file `isFile` knows is a button that carries its
 * path, never an address. The buttons (Copy, a file's) are wired by the chat
 * (one listener for the log), not by anything in this HTML.
 */
export function renderMarkdown(source: string, finished = false, isFile?: IsFile): string {
  // (code and links are kept aside under NUL marks while a line is drawn: none of the reply's own)
  const text = source.replace(/\u0000/g, '');
  let html = '';
  let at = 0;
  const prose = (to: number) => {
    html += blocks(escapeHtml(text.slice(at, to)).split('\n'), isFile);
  };
  for (;;) {
    const fence = nextFence(text, at);
    if (!fence) break;
    prose(fence.start);
    // (a block left open is still being written, unless the reply is `finished`: stopped part way, it is whole as it is)
    html += codeBlock(fence.lang, fence.code, fence.end === null && !finished);
    if (fence.end === null) return html;
    at = fence.end;
  }
  prose(text.length);
  return html;
}

/**
 * The next fenced block from `from`: three backticks or more, up to a line that ends with as many or more (a file with
 * code in it, shown in four, is one block), or on the same line. Backticks that start a line close it too when the
 * reply goes on after them ("``` Then run it."), but not when a language does (a block inside it opens there). `end` is
 * null for one left open.
 */
function nextFence(text: string, from: number): { start: number; lang: string; code: string; end: number | null } | null {
  const open = /`{3,}/g;
  open.lastIndex = from;
  const found = open.exec(text);
  if (!found) return null;
  const start = found.index;
  const inside = start + found[0].length;
  const newline = text.indexOf('\n', inside);
  const close = new RegExp(`\`{${found[0].length},}`, 'g');
  close.lastIndex = inside;
  const next = close.exec(text);
  if (next && (newline < 0 || next.index < newline)) return { start, lang: '', code: text.slice(inside, next.index), end: next.index + next[0].length };
  if (newline < 0) return { start, lang: '', code: text.slice(inside), end: null };
  const lang = text.slice(inside, newline).trim();
  // A block written further in (under a list's item): its lines are drawn from where it starts.
  const indent = /^[ \t]*$/.test(text.slice(text.lastIndexOf('\n', start - 1) + 1, start)) ? start - text.lastIndexOf('\n', start - 1) - 1 : 0;
  const lines = (code: string) => (indent ? code.replace(new RegExp(`^[ \\t]{1,${indent}}`, 'gm'), '') : code);
  for (let run = next; run; run = close.exec(text)) {
    const end = run.index + run[0].length;
    const line = text.lastIndexOf('\n', run.index - 1);
    const alone = /^[ \t]*$/.test(text.slice(line + 1, run.index));
    const eol = text.indexOf('\n', end);
    const rest = text.slice(end, eol < 0 ? text.length : eol);
    if (/^[ \t\r]*$/.test(rest) || (alone && /^(?:[ \t]|[^\w{])/.test(rest))) return { start, lang, code: lines(text.slice(newline + 1, alone ? line : run.index)), end };
  }
  return { start, lang, code: lines(text.slice(newline + 1).replace(/\n$/, '')), end: null };
}

/** A fenced block: its language and a Copy button over the code (`open`: still being written). */
function codeBlock(lang: string, code: string, open: boolean): string {
  const label = lang.replace(/[^\w+#.-]/g, '').slice(0, 24);
  return `<div class="code-block${open ? ' writing' : ''}"><div class="code-head"><span class="code-lang">${escapeHtml(label || 'code')}</span><button type="button" class="code-copy" title="Copy the code" aria-label="Copy the code">Copy</button></div><pre class="code"${label ? ` data-lang="${escapeHtml(label)}"` : ''}><code>${escapeHtml(code)}</code></pre></div>`;
}

/** A table's separator row: `|---|:--:|`. (The spaces after a bar go with it: a long run of them is read once, not in every way it can be split.) */
const SEPARATOR = /^\s*(?:\|\s*)?:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*(?:\|\s*)?$/;

function cells(row: string): string[] {
  let line = row.trim();
  if (line.startsWith('|')) line = line.slice(1);
  if (line.endsWith('|') && !line.endsWith('\\|')) line = line.slice(0, -1);
  return line.split(/(?<!\\)\|/).map((c) => c.trim());
}

/** Escaped lines as blocks: paragraphs, lists (nested ones too), headings, tables, quotes and rules. */
function blocks(lines: string[], isFile?: IsFile): string {
  const inline = (text: string) => inlineOf(text, isFile);
  let html = '';
  // The lists open, outermost first, each with how far its items are indented; the last item of each is open too
  // (a list nested in it goes inside it).
  const lists: Array<{ kind: 'ul' | 'ol'; indent: number }> = [];
  const closeLists = (deeperThan = -1) => {
    while (lists.length && lists[lists.length - 1].indent > deeperThan) html += `</li></${lists.pop()!.kind}>`;
  };
  const closeList = () => closeLists();
  for (let n = 0; n < lines.length; n++) {
    const raw = lines[n];
    // A table: a row of cells, then the separator, then rows while they have a pipe.
    if (raw.includes('|') && SEPARATOR.test(lines[n + 1] ?? '') && !SEPARATOR.test(raw)) {
      closeList();
      const head = cells(raw);
      const align = cells(lines[n + 1]).map((c) => (c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : ''));
      const attr = (i: number) => (align[i] ? ` style="text-align:${align[i]}"` : '');
      let table = `<div class="table-wrap"><table><thead><tr>${head.map((c, i) => `<th${attr(i)}>${inline(c)}</th>`).join('')}</tr></thead><tbody>`;
      n += 2;
      while (n < lines.length && lines[n].includes('|') && lines[n].trim()) {
        table += `<tr>${cells(lines[n]).map((c, i) => `<td${attr(i)}>${inline(c)}</td>`).join('')}</tr>`;
        n++;
      }
      n--;
      html += `${table}</tbody></table></div>`;
      continue;
    }
    const bullet = /^\s*[-*+] (.*)$/.exec(raw);
    const numbered = /^\s*(\d+)[.)] (.*)$/.exec(raw);
    const kind = bullet ? 'ul' : numbered ? 'ol' : null;
    if (kind) {
      const indent = raw.length - raw.trimStart().length;
      // Back out of the lists indented deeper than this item; two spaces past the list it is in, it starts one inside
      // that list's last item; otherwise it is the next item (of a new list, when it changes from bullets to numbers).
      closeLists(indent);
      const top = lists[lists.length - 1];
      if (top && indent < top.indent + 2 && top.kind === kind) html += '</li>';
      else {
        if (top && indent < top.indent + 2) html += `</li></${lists.pop()!.kind}>`;
        html += kind === 'ol' && numbered && numbered[1] !== '1' ? `<ol start="${Number(numbered[1])}">` : `<${kind}>`;
        lists.push({ kind, indent });
      }
      const item = bullet?.[1] ?? numbered![2];
      const task = /^\[([ xX])\] (.*)$/.exec(item);
      // (a task's box is said, done or not, to a screen reader as to the eye)
      html += task ? `<li class="task${task[1] === ' ' ? '' : ' done'}"><span class="task-box" role="img" aria-label="${task[1] === ' ' ? 'to do' : 'done'}"></span>${inline(task[2])}` : `<li>${inline(item)}`;
      continue;
    }
    // An indented line under an item goes on with that item, on a line of its own.
    if (lists.length && /^\s{2,}\S/.test(raw)) {
      html += `<br>${inline(raw.trim())}`;
      continue;
    }
    closeList();
    const heading = /^(#{1,6}) (.*)$/.exec(raw);
    const level = heading ? Math.min(heading[1].length + 2, 6) : 0;
    if (heading) html += `<h${level}>${inline(heading[2])}</h${level}>`;
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(raw)) html += '<hr>';
    else if (/^&gt; ?/.test(raw)) html += `<blockquote>${inline(raw.replace(/^&gt; ?/, ''))}</blockquote>`;
    else if (raw.trim()) html += `<p>${inline(raw)}</p>`;
  }
  closeList();
  return html;
}

/** `[words](where)`. (One never closed is matched as well, and left as it is: what is in it is read once, however often a reply repeats itself.) */
const LINK = /\[([^[\]]+)\]\(([^)\s\u0000]+)(\)?)/g;

/** Inline code is kept as it is, and links as they are written; bold, italics and struck out words apply around them. */
function inlineOf(text: string, isFile?: IsFile): string {
  const kept: string[] = [];
  const keep = (html: string) => `\u0000${kept.push(html) - 1}\u0000`;
  const marked = text
    .replace(/`([^`]+)`/g, (_, code: string) => keep(`<code>${code}</code>`))
    .replace(LINK, (written, label: string, to: string, closed: string) => {
      if (!closed) return written;
      if (/^https?:\/\//.test(to)) return keep(`<a href="${to}" target="_blank" rel="noopener noreferrer">${label}</a>`);
      const path = isFile ? projectPath(to) : null;
      return path && isFile!(path) ? keep(`<button type="button" class="file-link" data-path="${escapeHtml(path)}" title="Open ${escapeHtml(path)}">${label}</button>`) : written;
    });
  const drawn = emphasis(marked);
  // (a link's label can hold code, kept before it)
  const put = (html: string): string => html.replace(/\u0000(\d+)\u0000/g, (_, i: string) => put(kept[Number(i)]));
  return put(drawn);
}

/** The path in the project an (escaped) link target names, without where in the file it points, or null when it names none. */
function projectPath(target: string): string | null {
  let path = target
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/#.*$/, '')
    .replace(/(?::\d+){1,2}$/, '')
    .replace(/^(?:\.\/)+|^\//, '');
  // (a space in a link is written %20; what it names is judged as it reads then)
  try {
    path = decodeURIComponent(path);
  } catch {
    /* a name with a % of its own */
  }
  // (an address of another kind, a drive, a way out of the project)
  if (!path || /[:\\]/.test(path) || path.startsWith('/') || path.split('/').includes('..')) return null;
  return path;
}

function emphasis(text: string): string {
  return text
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|\W)\*([^*\s][^*]*)\*(?=\W|$)/g, '$1<em>$2</em>')
    .replace(/~~([^~\s](?:[^~]*[^~\s])?)~~/g, '<del>$1</del>')
    .replace(BARE_URL, (url) => {
      // (the text is escaped: an address ends where a quote or a bracket written around it starts)
      const end = url.search(/&(?:quot|#0?39|lt|gt)(?:;|$)/);
      const link = end < 0 ? url : url.slice(0, end);
      return `<a href="${link}" target="_blank" rel="noopener noreferrer">${link}</a>${end < 0 ? '' : url.slice(end)}`;
    });
}

/** An address written bare: http(s), up to a space or a tag, its last full stop or comma not part of it. */
const BARE_URL = /https?:\/\/[^\s<>"'\u0000]*[^\s<>"'\u0000.,;:!?)\]]/g;

/** Text as nodes, its bare addresses as links (a tool's result, which is shown as written). */
export function linkedText(text: string): Node[] {
  const out: Node[] = [];
  let at = 0;
  for (const m of text.matchAll(BARE_URL)) {
    if (m.index! > at) out.push(document.createTextNode(text.slice(at, m.index)));
    const a = document.createElement('a');
    a.href = m[0];
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    a.textContent = m[0];
    out.push(a);
    at = m.index! + m[0].length;
  }
  if (at < text.length) out.push(document.createTextNode(text.slice(at)));
  return out;
}
