/** The message box: what Enter does, what the hint says, and what becomes of a half-written message. */
import { describe, expect, it } from 'vitest';
import main from '../../src/main.ts?raw';
import composer from '../../src/ui/chat/composer.ts?raw';
import { asideAfterLoading, asideAfterPuttingBack, composerHint, isCommand, keySends, waitingPlaceholder } from '../../src/ui/chat/composer';

const enter = (more: Partial<KeyboardEvent> = {}) => ({ key: 'Enter', shiftKey: false, ctrlKey: false, metaKey: false, isComposing: false, ...more });

describe('what Enter does', () => {
  it('sends on a keyboard; Shift+Enter, and Enter that ends a composition, do not', () => {
    expect(keySends(enter(), false)).toBe(true);
    expect(keySends(enter({ shiftKey: true }), false)).toBe(false);
    expect(keySends(enter({ isComposing: true }), false)).toBe(false);
    expect(keySends({ ...enter(), key: 'a' }, false)).toBe(false);
  });

  it('starts a new line on a touch screen, whose keyboard has no other way to; Ctrl+Enter and Cmd+Enter send there too', () => {
    expect(keySends(enter(), true)).toBe(false);
    expect(keySends(enter({ ctrlKey: true }), true)).toBe(true);
    expect(keySends(enter({ metaKey: true }), true)).toBe(true);
  });
});

describe('the hint beside Send', () => {
  const now = { busy: false, written: false, waiting: null, planMode: false, planOffered: true, touch: false } as const;

  it('says Enter sends where it does, and not on a touch screen', () => {
    expect(composerHint(now)).toBe('Enter to send · @file · /plan · /help');
    expect(composerHint({ ...now, touch: true })).toBe('@file · /plan · /help');
    expect(composerHint({ ...now, planMode: true })).toBe('Enter to plan · @file · /plan off');
    expect(composerHint({ ...now, planOffered: false })).toBe('Enter to send · /help');
  });

  it('says what a message does while the agent works, and while it waits for an answer', () => {
    expect(composerHint({ ...now, busy: true })).toBe('Type to steer mid-turn, or Stop');
    expect(composerHint({ ...now, busy: true, written: true })).toBe('Queued for next step');
    expect(composerHint({ ...now, busy: true, written: true, waiting: 'question' })).toBe('Answers the question above');
    expect(composerHint({ ...now, busy: true, written: true, waiting: 'plan' })).toBe('Asks for changes to the plan');
    // (several questions are answered on their card: a message is still queued)
    expect(composerHint({ ...now, busy: true, written: true, waiting: 'questions' })).toBe('Queued for next step');
  });

  it('asks for the answer in the box while a card waits, and for nothing else once it does not', () => {
    expect(waitingPlaceholder('question')).toContain('Answer the question above');
    expect(waitingPlaceholder('plan')).toContain('what to change');
    expect(waitingPlaceholder(null)).toBeNull();
  });
});

describe('a command, told from an answer that starts with a slash', () => {
  it('is one the conversation takes; a path is not', () => {
    for (const command of ['/clear', '/undo list', '/Help', '/ help', '/?', ' /plan off ']) expect(isCommand(command)).toBe(true);
    for (const answer of ['/srv/shop.db', '/', '/clearly not', 'use /clear', '']) expect(isCommand(answer)).toBe(false);
  });

  it('is every one main.ts does, and no other', () => {
    const from = main.indexOf('switch (command.toLowerCase()) {');
    const cases = [...main.slice(from, main.indexOf('default:', from)).matchAll(/case '([^']+)'/g)].map((m) => m[1]);
    expect(cases).toContain('clear');
    expect(cases.filter((name) => !isCommand(`/${name}`))).toEqual([]);
    const known = /const COMMANDS = new Set\(\[([^\]]*)\]/.exec(composer)![1];
    expect([...known.matchAll(/'([^']+)'/g)].map((m) => m[1]).sort()).toEqual([...cases].sort());
  });
});

describe('a sent message loaded into the box to edit (Edit and resend)', () => {
  const written = 'a new request\nin two lines';

  it('sets a half-written message aside, and nothing when nothing would be lost', () => {
    expect(asideAfterLoading(null, written, 'an old one')).toEqual({ text: written, loaded: 'an old one' });
    expect(asideAfterLoading(null, '', 'an old one')).toBeNull();
    expect(asideAfterLoading(null, '  \n', 'an old one')).toBeNull();
    expect(asideAfterLoading(null, 'an old one ', 'an old one')).toBeNull();
  });

  it('keeps it while other messages are loaded over the first, or once the first was sent', () => {
    const aside = asideAfterLoading(null, written, 'an old one');
    expect(asideAfterLoading(aside, 'an old one', 'another')).toEqual({ text: written, loaded: 'another' });
    expect(asideAfterLoading(aside, '', 'another')).toEqual({ text: written, loaded: 'another' });
    // (one they had begun to change is kept with it)
    expect(asideAfterLoading(aside, 'an old one, changed', 'another')?.text).toBe(`${written}\n\nan old one, changed`);
  });

  it('is put back for good, what they had changed meanwhile set aside in its turn', () => {
    const aside = asideAfterLoading(null, written, 'an old one')!;
    expect(asideAfterPuttingBack(aside, 'an old one')).toBeNull();
    expect(asideAfterPuttingBack(aside, '')).toBeNull();
    const swapped = asideAfterPuttingBack(aside, 'an old one, changed')!;
    expect(swapped).toEqual({ text: 'an old one, changed', loaded: written });
    expect(asideAfterPuttingBack(swapped, written)).toBeNull();
  });
});
