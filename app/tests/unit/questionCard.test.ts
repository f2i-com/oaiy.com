/** The cards the agent waits on (a question, a plan): answered on the card, from the message box, or stopped. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountPlanReviewCard, mountQuestionCard } from '../../src/ui/chat/questionCard';

/** As much of a page as the cards use. */
class El {
  children: (El | string)[] = [];
  attrs: Record<string, string> = {};
  value = '';
  disabled = false;
  innerHTML = '';
  onclick: (() => void) | null = null;
  oninput: (() => void) | null = null;
  onkeydown: ((e: unknown) => void) | null = null;
  constructor(public tagName: string) {}
  get className(): string { return this.attrs.class ?? ''; }
  set className(v: string) { this.attrs.class = v; }
  classList = {
    add: (c: string) => (this.className = [...new Set([...this.className.split(' '), c])].join(' ')),
    remove: (c: string) => (this.className = this.className.split(' ').filter((x) => x !== c).join(' ')),
    contains: (c: string) => this.className.split(' ').includes(c),
  };
  setAttribute(k: string, v: string): void { this.attrs[k] = v; }
  getAttribute(k: string): string | null { return this.attrs[k] ?? null; }
  append(...kids: (El | string)[]): void { this.children.push(...kids); }
  replaceChildren(...kids: (El | string)[]): void { this.children = kids; }
  remove(): void {}
  get textContent(): string { return this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join(''); }
  set textContent(v: string) { this.children = [v]; }
  all(): El[] { return this.children.flatMap((c) => (typeof c === 'string' ? [] : [c, ...c.all()])); }
  find(cls: string): El[] { return this.all().filter((e) => e.classList.contains(cls)); }
  querySelectorAll(selector: string): El[] { return this.find(selector.slice(1)); }
}

beforeEach(() => {
  vi.stubGlobal('document', { createElement: (t: string) => new El(t), createElementNS: (_: string, t: string) => new El(t), createTextNode: (t: string) => t });
  vi.stubGlobal('Node', El);
});

const DB = { id: 'db', question: 'Which database?', options: [{ label: 'SQLite (Recommended)' }, { label: 'Postgres' }] };
const HOST = { id: 'host', question: 'Where does it run?' };
const question = (questions = [DB] as Parameters<typeof mountQuestionCard>[1], signal?: AbortSignal) => {
  const wrap = new El('div');
  return { wrap, card: mountQuestionCard(wrap as unknown as HTMLElement, questions, signal) };
};
const plan = (signal?: AbortSignal) => {
  const wrap = new El('div');
  return { wrap, card: mountPlanReviewCard(wrap as unknown as HTMLElement, { title: 'Add a page', plan: '1. Write it' }, signal) };
};

describe('a question the agent waits on', () => {
  it('takes what is typed in the message box as the answer, as if written on the card', async () => {
    const { wrap, card } = question();
    expect(card.answer('use MariaDB')).toBe(true);
    expect(await card.result).toEqual({ answers: [{ id: 'db', selected: [], custom: 'use MariaDB' }] });
    expect(wrap.find('ask-settled-note')[0].textContent).toBe('use MariaDB');
    // (settled: the next message is a message again)
    expect(card.answer('and one more thing')).toBe(false);
  });

  it('keeps what was chosen and written on the card with it', async () => {
    const { wrap, card } = question();
    wrap.find('ask-opt')[0].onclick!();
    const field = wrap.find('ask-custom-input')[0];
    field.value = 'with backups';
    field.oninput!();
    card.answer('every night');
    expect(await card.result).toEqual({ answers: [{ id: 'db', selected: ['SQLite (Recommended)'], custom: 'with backups\nevery night' }] });
  });

  it('takes no typed message when it has several questions, and none that is empty', () => {
    expect(question([DB, HOST]).card.answer('SQLite, here')).toBe(false);
    expect(question().card.answer('  ')).toBe(false);
  });

  it('names its choices and its field by the question, and says what it asks', () => {
    const { wrap, card } = question([DB, HOST]);
    const [first, second] = wrap.find('ask-q');
    for (const [group, words] of [[first, 'Which database?'], [second, 'Where does it run?']] as const) {
      expect(group.getAttribute('role')).toBe('group');
      expect(wrap.all().find((e) => e.attrs.id === group.getAttribute('aria-labelledby'))?.textContent).toBe(words);
      expect(group.find('ask-custom-input')[0].getAttribute('aria-label')).toContain(words);
    }
    expect(first.getAttribute('aria-labelledby')).not.toBe(second.getAttribute('aria-labelledby'));
    expect(card.asks).toContain('Which database?');
    expect(card.asks).toContain('Where does it run?');
  });

  it('says it was stopped when Stop ends it, and that it was skipped when they skip it', async () => {
    const stop = new AbortController();
    const stopped = question([DB], stop.signal);
    stop.abort();
    expect(await stopped.card.result).toEqual({ answers: [{ id: 'db', selected: [], skipped: true }] });
    expect(stopped.wrap.find('ask-settled-note')[0].textContent).toBe('Stopped before you answered.');

    const skipped = question();
    skipped.wrap.find('ask-btn-ghost')[0].onclick!();
    expect(skipped.wrap.find('ask-settled-note')[0].textContent).toContain('Skipped');
  });
});

describe('a plan the agent waits on', () => {
  it('is sent back with what is typed in the message box, and never approved by it', async () => {
    const { wrap, card } = plan();
    expect(card.answer('yes, but add a footer')).toBe(true);
    expect(await card.result).toEqual({ approved: false, feedback: 'yes, but add a footer' });
    expect(wrap.find('plan-review-verdict')[0].textContent).toBe('Revising: yes, but add a footer');
  });

  it('is approved by its own button only', async () => {
    const { wrap, card } = plan();
    wrap.find('ask-btn-primary')[0].onclick!();
    expect(await card.result).toEqual({ approved: true });
    expect(card.answer('wait')).toBe(false);
  });

  it('says it was stopped, not that it is being revised, when Stop ends it', async () => {
    const stop = new AbortController();
    const { wrap, card } = plan(stop.signal);
    stop.abort();
    expect((await card.result).approved).toBe(false);
    expect(wrap.find('plan-review-verdict')[0].textContent).toBe('Stopped: the plan was not approved.');
  });

  it('names its field, and says there is a plan to approve', () => {
    const { wrap, card } = plan();
    expect(wrap.find('plan-review-feedback')[0].getAttribute('aria-label')).toContain('Add a page');
    expect(card.asks).toContain('Add a page');
  });
});
