/** White words on the accent colour can be read in both themes, at rest and pointed at (4.5 to 1). */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const css = readFileSync(new URL('../../src/styles.css', import.meta.url), 'utf8');

/** The variables of the rule that starts with `selector`. */
function tokens(selector) {
  const at = css.indexOf(`${selector} {`);
  const body = css.slice(at, css.indexOf('\n}', at));
  return Object.fromEntries([...body.matchAll(/^\s*(--[\w-]+):\s*([^;]+);/gm)].map((m) => [m[1], m[2].trim()]));
}
const dark = tokens(':root');
const themes = { dark, light: { ...dark, ...tokens(":root[data-theme='light']") } };

const channels = (hex) => (hex.length === 4 ? [...hex.slice(1)].map((c) => c + c) : hex.slice(1).match(/../g)).map((c) => parseInt(c, 16));
const luminance = (rgb) => {
  const [r, g, b] = rgb.map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a, b) => {
  const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
};
/** Every colour along a fill: the one, or a gradient's stops and what lies between them. */
function along(fill) {
  const stops = [...fill.matchAll(/#[0-9a-f]{3,6}\b/gi)].map((m) => channels(m[0]));
  return stops.flatMap((from, i) => (stops[i + 1] ? Array.from({ length: 10 }, (_, n) => from.map((v, c) => v + ((stops[i + 1][c] - v) * n) / 10)) : [from]));
}

describe.each(Object.entries(themes))('the %s theme', (_, vars) => {
  it.each(['--badge', '--accent-grad', '--accent-grad-hover'])('keeps white words readable on %s', (name) => {
    const fill = along(vars[name] ?? '');
    expect(fill.length).toBeGreaterThan(0);
    for (const colour of fill) expect(contrast(channels(vars['--on-accent']), colour)).toBeGreaterThanOrEqual(4.5);
  });

  it('keeps words in the accent colour readable on the panel (a link, a file, a tab)', () => {
    expect(contrast(channels(vars['--accent-text']), channels(vars['--panel']))).toBeGreaterThanOrEqual(4.5);
  });
});

it('draws unread counts on the badge colour', () => {
  const rule = /\.combo-badge, \.convo-unread \{([^}]*)\}/.exec(css)[1];
  expect(rule).toContain('background: var(--badge)');
});
