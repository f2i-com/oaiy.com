import { describe, expect, it } from 'vitest';
import { applyPatchToVfs } from '../../src/agent/patch';
import { Vfs } from '../../src/vfs/vfs';

/** `before` after a patch whose one file, f, has `body` for its hunks; and what the tool says of it. */
function patched(before: string, body: string[]): { after: string; summary: string } {
  const vfs = new Vfs();
  vfs.writeFile('/f', before);
  const reads = new Map([['f', vfs.version('/f')]]);
  const { summary } = applyPatchToVfs(['*** Begin Patch', '*** Update File: f', ...body, '*** End Patch'].join('\n'), vfs, reads);
  return { after: vfs.readText('/f'), summary };
}

const PY = ['class A:', '    def a(self):', '        x = 1', '        return x', '', '    def b(self):', '        x = 1', '        return -x', ''].join('\n');

describe('apply_patch leaves the lines it was not asked to change as they are', () => {
  it('keeps the indentation of context lines sent without their leading space', () => {
    // (each context line one space short: the patch format takes its first space for the marker)
    const { after } = patched(PY, ['@@', '    def b(self):', '        x = 1', '-        return -x', '+        return -x * 2']);
    expect(after).toBe(PY.replace('return -x', 'return -x * 2'));
  });

  it("keeps the file's own quotes, dashes and trailing spaces in context lines", () => {
    const before = 'title = “Tea — hot”   \nprice = 3\n';
    const { after } = patched(before, ['@@', ' title = "Tea - hot"', '-price = 3', '+price = 4']);
    expect(after).toBe('title = “Tea — hot”   \nprice = 4\n');
  });

  it('gives new lines the indent of the file when the whole hunk was sent without it', () => {
    const { after, summary } = patched(PY, ['@@', ' def b(self):', '-    x = 1', '+    x = 2', '+    if x:', '+        x = 3', '     return -x']);
    expect(after).toBe(PY.replace('    def b(self):\n        x = 1', '    def b(self):\n        x = 2\n        if x:\n            x = 3'));
    expect(summary).toMatch(/indent/);
  });

  it('takes away what the hunk was indented too far by', () => {
    const { after } = patched('a:\n  b: 1\n  c: 2\n', ['@@', '     a:', '-      b: 1', '+      b: 5', '+      d:', '+        e: 1']);
    expect(after).toBe('a:\n  b: 5\n  d:\n    e: 1\n  c: 2\n');
  });

  it('adds lines after context as they were written when only the context lost its leading space', () => {
    const { after } = patched(PY, ['@@', '    def b(self):', '+        """B."""', '        x = 1']);
    expect(after).toBe(PY.replace('    def b(self):\n', '    def b(self):\n        """B."""\n'));
  });

  it('adds them beside the context when each + stands on their first space too', () => {
    // (a space short of the lines around them, they were no Python, and no YAML)
    const { after, summary } = patched(PY, ['@@', '    def b(self):', '        x = 1', '+       if x:', '+           y = 0']);
    expect(after).toBe(PY.replace('x = 1\n        return -x', 'x = 1\n        if x:\n            y = 0\n        return -x'));
    expect(summary).toMatch(/indent/);
    expect(patched('steps:\n  - run: a\n  - run: c\n', ['@@', '  - run: a', '+ - run: b', '  - run: c']).after).toBe('steps:\n  - run: a\n  - run: b\n  - run: c\n');
    // a line further out than its neighbours is meant so
    expect(patched('a {\n  if (x) {\n    y();\n  }\n}\n', ['@@', '    y();', '+  } else {', '+    z();', '  }']).after).toBe('a {\n  if (x) {\n    y();\n  } else {\n    z();\n  }\n}\n');
  });
});

describe('apply_patch, where the lines a hunk takes away are not indented as the file is', () => {
  it("leaves its new lines alone when they have the file's indent already", () => {
    // (moved in again by as much as the line above them was short, they were twice as far in: no Python any more)
    expect(patched(PY, ['@@', '     def b(self):', '         x = 1', '-return -x', '+        return -x * 2']).after).toBe(PY.replace('return -x', 'return -x * 2'));
    expect(patched('a:\n  b: 1\n  c: 2\n', ['@@', '-      b: 1', '+  b: 5']).after).toBe('a:\n  b: 5\n  c: 2\n');
    expect(patched('if a:\n  b()\n', ['@@', ' if a:', '-b()', '+  try:', '+    b()', '+  finally:', '+    c()']).after).toBe('if a:\n  try:\n    b()\n  finally:\n    c()\n');
  });

  it('moves them in with a hunk that was written further out all through, whatever they stand for', () => {
    // `y()` goes on inside the `if`: left where it was sent, it ran whatever `a` was
    const before = 'def f(a):\n    if a:\n        x()\n    else:\n        y()\n    z()\n';
    const { after, summary } = patched(before, ['@@', ' if a:', '     x()', '-else:', '-    y()', '+    y()', ' z()']);
    expect(after).toBe('def f(a):\n    if a:\n        x()\n        y()\n    z()\n');
    expect(summary).toMatch(/indent/);
    // with no context to say so, `y()` could be meant either way
    expect(() => patched(before, ['@@', '-else:', '-    y()', '+    y()'])).toThrow(/cannot be told/);
  });

  it('leaves them alone too when it is the line taken away that is in too far', () => {
    expect(patched('x:\n  a:\n    b: 1\n', ['@@', '-      b: 1', '+    b: 5']).after).toBe('x:\n  a:\n    b: 5\n');
    expect(patched('x:\n  a:\n    b: 1\n', ['@@', '-      b: 1', '+      b: 5']).after).toBe('x:\n  a:\n    b: 5\n');
  });

  it("moves them with the others when any is short of the file's", () => {
    expect(patched('class C {\n  f() {\n  }\n}\n', ['@@', ' f() {', '-}', '+  go();', '+}']).after).toBe('class C {\n  f() {\n    go();\n  }\n}\n');
  });

  it('writes tabs where the file has tabs, and spaces where it has spaces', () => {
    const tabs = 'def f():\n\tif a:\n\t\tx = 1\n\treturn x\n';
    const spaces = tabs.replaceAll('\t', '    ');
    const { after, summary } = patched(tabs, ['@@', '     if a:', '-        x = 1', '+        x = 2', '+        if x:', '+            y = 3']);
    expect(after).toBe('def f():\n\tif a:\n\t\tx = 2\n\t\tif x:\n\t\t\ty = 3\n\treturn x\n');
    expect(summary).toMatch(/indent/);
    expect(patched(spaces, ['@@', ' \tif a:', '-\t\tx = 1', '+\t\tx = 2']).after).toBe(spaces.replace('x = 1', 'x = 2'));
    expect(patched(tabs, ['@@', '-        x = 1', '+\t\tx = 2']).after).toBe(tabs.replace('x = 1', 'x = 2'));
  });

  it('refuses, and changes nothing, when it cannot be told how far in they belong', () => {
    // One line of context sent without its indent: with the new line's own, or without it too?
    expect(() => patched(PY, ['@@', ' def b(self):', '+    y = 0'])).toThrow(/nothing was changed: send it again with the file's own indentation\. The file has:\n6\t    def b\(self\):/);
    // Each line short by as much as it was in.
    expect(() => patched(PY, ['@@', '-def b(self):', '-x = 1', '+def c(self):', '+x = 2'])).toThrow(/cannot be told/);
    // (two lines of context, in by different amounts and short by the same: the hunk was written further out)
    expect(patched(PY, ['@@', ' def b(self):', '+    y = 0', '     x = 1']).after).toBe(PY.replace('b(self):\n', 'b(self):\n        y = 0\n'));
  });
});

describe('apply_patch and the ends of lines', () => {
  it("keeps each line's own where a file has both kinds, and gives a new line its neighbour's", () => {
    expect(patched('one\r\ntwo\nthree\nfour\r\n', ['@@', ' two', '-three', '+THREE']).after).toBe('one\r\ntwo\nTHREE\nfour\r\n');
    expect(patched('one\r\ntwo\nthree\nfour\r\n', ['@@', '-four', '+FOUR', '+five']).after).toBe('one\r\ntwo\nthree\nFOUR\r\nfive\r\n');
    expect(patched('one\r\ntwo\r\n', ['@@', ' one', '+and a half']).after).toBe('one\r\nand a half\r\ntwo\r\n');
  });

  it('adds no newline at the end of a file that has none', () => {
    expect(patched('one\ntwo', ['@@', ' two', '+three']).after).toBe('one\ntwo\nthree');
  });
});

describe('apply_patch finds the place a hunk is for', () => {
  it('does not put lines at the end of the file that a line number says go elsewhere', () => {
    expect(() => patched('one\ntwo\n', ['@@ -1,0 +2,1 @@', '+one and a half'])).toThrow(/line number.*give it the line of \/f they go after/);
    expect(patched('one\ntwo\n', ['@@ -1,2 +1,3 @@', ' one', '+one and a half', ' two']).after).toBe('one\none and a half\ntwo\n');
    expect(patched('', ['@@ -0,0 +1,1 @@', '+one']).after).toBe('one\n');
  });

  it('refuses, and changes nothing, when it fits several places only by passing over the indent', () => {
    expect(() => patched('a:\n  go: 1\nb:\n    go: 1\n', ['@@', '-go: 1', '+go: 2'])).toThrow(/fits 2 places in it but for that \(lines 2, 4\), so nothing was changed/);
  });

  it('says so when the @@ line it was given is there more than once too', () => {
    const { after, summary } = patched('A\n  run() {\n    x = 1\nB\n  run() {\n    x = 1\n', ['@@   run() {', '-    x = 1', '+    x = 2']);
    expect(after).toBe('A\n  run() {\n    x = 2\nB\n  run() {\n    x = 1\n');
    expect(summary).toMatch(/fits 2 places in \/f \(lines 3, 6\)/);
  });

  it('says so when lines only added go after an @@ line that is there more than once', () => {
    const before = 'A\n  run() {\nB\n  run() {\n';
    const { after, summary } = patched(before, ['@@   run() {', '+    x = 1']);
    expect(after).toBe('A\n  run() {\n    x = 1\nB\n  run() {\n');
    expect(summary).toMatch(/fits 2 places in \/f \(lines 2, 4\), and changed the first, line 2/);
    expect(patched(before, ['@@ B', '+  go;']).summary).not.toMatch(/places/);
  });

  it("takes a unified diff's line numbers for no anchor at all", () => {
    const body = (header: string) => [header, ' two', '-three', '+THREE'];
    for (const header of ['@@ -2,2 +2,2 @@', '@@ -2 +2 @@', '@@ -2,2 +2,2 @@ function one() {']) {
      expect(patched('one\ntwo\nthree\n', body(header)).after).toBe('one\ntwo\nTHREE\n');
    }
  });

  it('says so when a hunk with no anchor fits more than one place, and nothing when it fits one or has one', () => {
    const before = 'a() {\n  go();\n}\nb() {\n  go();\n}\n';
    const loose = patched(before, ['@@', '-  go();', '+  stop();']);
    expect(loose.after).toBe('a() {\n  stop();\n}\nb() {\n  go();\n}\n');
    expect(loose.summary).toMatch(/fits 2 places in \/f \(lines 2, 5\)/);
    expect(loose.summary).toMatch(/changed the first, line 2/);
    const anchored = patched(before, ['@@ b() {', '-  go();', '+  stop();']);
    expect(anchored.after).toBe('a() {\n  go();\n}\nb() {\n  stop();\n}\n');
    expect(anchored.summary).not.toMatch(/places/);
    expect(patched(before, ['@@', ' b() {', '-  go();', '+  stop();']).summary).not.toMatch(/places/);
  });
});
