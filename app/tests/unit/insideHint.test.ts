import { describe, expect, it } from 'vitest';
import { insideHint } from '../../src/agent/tools';
import { Vfs } from '../../src/vfs/vfs';

const of = (code: string, error: string) => {
  const vfs = new Vfs();
  vfs.writeFile('/apps/a/app.js', code, { parents: true });
  return insideHint(vfs, 'apps/a', [error]);
};

describe('a fault the sandbox reports where its function was called', () => {
  it('is said to be inside that function', () => {
    const code = "const db = 1;\nfunction render() {\n  rows.forEach(draw);\n}\nconst start = async () => {\n  go();\n};\n\nrender();\nstart();\n";
    expect(of(code, '[SoftN script-startup] app.js:9:13 — undefined is not a function')).toMatch(/^Hint: app\.js:9 is where render\(\) is called; the fault is inside render\(\), which begins at line 2\. .*await db\.all/);
    expect(of(code, 'Script startup error: app.js:10:1 — cannot set property of non-object')).toMatch(/inside start\(\), which begins at line 5\. .*null or undefined/);
  });

  it('is left alone where nothing more is known', () => {
    const code = 'function render() { x.y(); }\nx.nothing();\nother();\n';
    for (const error of ['app.js:1:22 — undefined is not a function', 'app.js:2:1 — undefined is not a function', 'app.js:3:1 — undefined is not a function', 'gone.js:3:1 — undefined is not a function', 'app.js:900:1 — undefined is not a function', 'no such table: n', 'app.js:3:1 — Identifier is taken']) expect(of(code, error), error).toBeNull();
  });
});
