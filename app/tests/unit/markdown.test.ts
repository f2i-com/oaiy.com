import { describe, expect, it } from 'vitest';
import { renderMarkdown } from '../../src/ui/markdown';

describe("the chat's Markdown", () => {
  it('never lets a reply inject markup', () => {
    const html = renderMarkdown('<img src=x onerror=alert(1)> **<script>x</script>**\n\n| <b>a</b> | b |\n|---|---|\n| <i>1</i> | 2 |\n\n```html"><svg onload=x>\n<div>hi</div>\n```\n[x](javascript:alert(1)) [y](https://example.com/"onmouseover="x)');
    for (const tag of ['<img', '<script', '<svg', '<b>', '<i>', '<div>']) expect(html).not.toContain(tag);
    expect(html).not.toContain('href="javascript');
    expect(html).not.toMatch(/"onmouseover=/);
    expect(html).toContain('&lt;img src=x onerror=alert(1)&gt;');
  });

  it('draws a table, with the alignment its separator asks for', () => {
    const html = renderMarkdown('| City | °C |\n|---|---:|\n| Cairo | 31 |\n| Oslo | 9 |');
    expect(html).toBe('<div class="table-wrap"><table><thead><tr><th>City</th><th style="text-align:right">°C</th></tr></thead><tbody><tr><td>Cairo</td><td style="text-align:right">31</td></tr><tr><td>Oslo</td><td style="text-align:right">9</td></tr></tbody></table></div>');
  });

  it('gives a code block its language and a Copy button, and marks one still being written', () => {
    const done = renderMarkdown('```python\nprint(1)\n```');
    expect(done).toContain('<span class="code-lang">python</span>');
    expect(done).toContain('class="code-copy"');
    expect(done).toContain('<pre class="code" data-lang="python"><code>print(1)</code></pre>');
    expect(done).not.toContain('writing');
    expect(renderMarkdown('Here:\n```js\nlet a')).toContain('code-block writing');
  });

  it('keeps inline code as it is, and draws headings, lists, quotes and rules', () => {
    expect(renderMarkdown('Use `**not bold**` here')).toBe('<p>Use <code>**not bold**</code> here</p>');
    expect(renderMarkdown('## Title\n- a\n- [x] done\n3. three\n> quoted\n---')).toBe('<h4>Title</h4><ul><li>a</li><li class="task done"><span class="task-box" role="img" aria-label="done"></span>done</li></ul><ol start="3"><li>three</li></ol><blockquote>quoted</blockquote><hr>');
  });

  it('nests a list indented under an item, and keeps an indented line with its item', () => {
    expect(renderMarkdown('- a\n  - a1\n  - a2\n- b\n  more about b\n1. one')).toBe('<ul><li>a<ul><li>a1</li><li>a2</li></ul></li><li>b<br>more about b</li></ul><ol><li>one</li></ol>');
    // (one space more is not a list of its own: the next item of the same list)
    expect(renderMarkdown('1. one\n 2. two\n    - deep\n3. three')).toBe('<ol><li>one</li><li>two<ul><li>deep</li></ul></li><li>three</li></ol>');
  });

  it('makes an address written bare a link, ending where the sentence or a quote does', () => {
    const html = renderMarkdown('Open https://auth.openai.com/device?code=AB&x=1, then "https://example.com/a" and [docs](https://oaiy.com).');
    expect(html).toContain('<a href="https://auth.openai.com/device?code=AB&amp;x=1" target="_blank" rel="noopener noreferrer">https://auth.openai.com/device?code=AB&amp;x=1</a>,');
    expect(html).toContain('&quot;<a href="https://example.com/a" target="_blank" rel="noopener noreferrer">https://example.com/a</a>&quot;');
    expect(html).toContain('<a href="https://oaiy.com" target="_blank" rel="noopener noreferrer">docs</a>');
    expect(html.match(/<a /g)).toHaveLength(3);
  });

  it('closes a fence only with one at least as long, so a file with code in it stays one block', () => {
    const html = renderMarkdown('````md\n# Title\n```js\nlet a;\n```\nEnd\n````\nAfter');
    expect(html.match(/class="code-block"/g)).toHaveLength(1);
    expect(html).toContain('<code># Title\n```js\nlet a;\n```\nEnd</code>');
    expect(html).toContain('<p>After</p>');
    // (and while it is written, it is one block that is still open)
    expect(renderMarkdown('````md\n# Title\n```js\nlet a;\n```\nEn').match(/code-block/g)).toHaveLength(1);
  });

  it('closes a fence the reply goes on after, on the same line, as one written before its lines', () => {
    const html = renderMarkdown('```sh\nnpm i\n``` Then run it.\nAnd **see**.');
    expect(html).toContain('<code>npm i</code>');
    expect(html).toContain('<p> Then run it.</p><p>And <strong>see</strong>.</p>');
    for (const after of ['.', '。', '**Note**']) expect(renderMarkdown(`\`\`\`js\na\n\`\`\`${after}\nNext`)).toContain('<p>Next</p>');
    // (a language there opens a block inside it, and backticks in a line of code are the code's)
    expect(renderMarkdown('```md\n```js\na\n```')).toContain('<code>```js\na</code>');
    expect(renderMarkdown('```js\nconst f = "```";\nx\n```\nAfter')).toContain('<code>const f = &quot;```&quot;;\nx</code>');
  });

  it('draws a long run of backticks (a model that repeats itself) without holding the page up', () => {
    const at = performance.now();
    expect(renderMarkdown(`\`\`\`\n${'`'.repeat(40_000)}x`)).toContain('code-block');
    expect(performance.now() - at).toBeLessThan(1000);
  });

  it('draws long runs of brackets, of links never closed and of spaces in a table as soon', () => {
    const at = performance.now();
    for (const piece of ['[', '[a](', '[a](b ']) renderMarkdown(piece.repeat(40_000 / piece.length));
    renderMarkdown(`| a |\n${' '.repeat(40_000)}`);
    renderMarkdown(`| a |\n---${' '.repeat(40_000)}x`);
    expect(performance.now() - at).toBeLessThan(1000);
    // (and what they make of a link and a table is as before)
    expect(renderMarkdown(`[a [long](https://e.x/${'q'.repeat(9000)}) one`)).toMatch(/^<p>\[a <a href="https:\/\/e\.x\/q{9000}"[^>]*>long<\/a> one<\/p>$/);
    for (const row of ['|---|---|', '---|---', ' | :-- | --: | ', '|---|---', '--|--|']) expect(renderMarkdown(`| a | b |\n${row}\n| 1 | 2 |`)).toContain('<table>');
    for (const row of ['| | |', '|-|-|', '|---x|', '---- ---']) expect(renderMarkdown(`| a | b |\n${row}`)).not.toContain('<table>');
  });

  it('keeps a block in a list item, its lines as far in as they were written', () => {
    const html = renderMarkdown('- run it:\n  ```sh\n  if true; then\n    echo yes\n  fi\n  ```\n- then this');
    expect(html).toContain('<code>if true; then\n  echo yes\nfi</code>');
    expect(html).toContain('<li>then this</li>');
  });

  it('draws a fence written on one line, and one closed at the end of its last line, as before', () => {
    expect(renderMarkdown('Run ```npm test``` now')).toContain('<code>npm test</code>');
    expect(renderMarkdown('```js\nlet a;```\nAfter')).toContain('<code>let a;</code>');
  });

  it('draws small headings, words struck out, and bold round code', () => {
    expect(renderMarkdown('##### five\n###### six')).toBe('<h6>five</h6><h6>six</h6>');
    expect(renderMarkdown('~~gone~~ and ~/bin')).toBe('<p><del>gone</del> and ~/bin</p>');
    // (a tilde drawn out at the end of a word strikes nothing out)
    expect(renderMarkdown('Great~~ see you~~')).toBe('<p>Great~~ see you~~</p>');
    expect(renderMarkdown('**`app.ts`** is new')).toBe('<p><strong><code>app.ts</code></strong> is new</p>');
    // (names with underscores are names, not italics)
    expect(renderMarkdown('my_file_name.ts')).toBe('<p>my_file_name.ts</p>');
  });

  it("makes a link to one of the project's files a button that says which, and never an address", () => {
    const files = new Set(['src/index.html', 'a&b.md', 'my page.html', '100%.md']);
    const draw = (text: string) => renderMarkdown(text, true, (path) => files.has(path));
    expect(draw('See [the page](src/index.html).')).toBe('<p>See <button type="button" class="file-link" data-path="src/index.html" title="Open src/index.html">the page</button>.</p>');
    for (const same of ['./src/index.html', '/src/index.html', 'src/index.html#top']) expect(draw(`[p](${same})`)).toContain('data-path="src/index.html"');
    expect(draw('[`index.html`](src/index.html)')).toContain('><code>index.html</code></button>');
    expect(draw('[both](a&b.md)')).toContain('data-path="a&amp;b.md"');
    expect(draw('[mine](my%20page.html)')).toContain('data-path="my page.html"');
    expect(draw('[all](100%.md)')).toContain('data-path="100%.md"');
    // What is not a file of the project stays as it was written.
    for (const not of ['javascript:alert(1)', 'file:///etc/passwd', '/etc/passwd', '../../secret.txt', '%2e%2e/secret.txt', 'javascript%3Aalert(1)', 'C:\\\\Users\\\\me.txt', 'missing.html']) {
      const html = draw(`[x](${not})`);
      expect(html).not.toContain('<button');
      expect(html).not.toContain('<a ');
      expect(html).toContain('[x](');
    }
    expect(renderMarkdown('[the page](src/index.html)')).toBe('<p>[the page](src/index.html)</p>');
  });

  it('does not let a reply reach the marks it keeps code and links under', () => {
    expect(renderMarkdown('`a` \u00000\u0000 b')).toBe('<p><code>a</code> 0 b</p>');
  });

  it('a code block left open is still being written, unless the reply is finished (stopped part way)', () => {
    expect(renderMarkdown('```js\nlet a = 1;')).toContain('class="code-block writing"');
    expect(renderMarkdown('```js\nlet a = 1;', true)).toContain('class="code-block"');
  });
});
