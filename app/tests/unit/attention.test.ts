/** News that comes while the person is at something else: a call ringing, the agent finishing. */
import { describe, expect, it } from 'vitest';
import { ATTENTION_WORDS, morePressing, typingElsewhere, type Attention } from '../../src/ui/attention';

const el = (tagName: string, more: Record<string, unknown> = {}) => ({ tagName, isContentEditable: false, ...more }) as unknown as Element;

describe('whether a call that rings may be shown at once', () => {
  const box = el('TEXTAREA');

  it('may on an idle page: nothing has the focus, or only a button, a tab, the page itself or the empty message box', () => {
    for (const active of [null, el('BODY'), el('BUTTON'), el('DIV'), el('SELECT'), box]) expect(typingElsewhere(active, box)).toBe(false);
  });

  it('may not while the person types: in the editor, the terminal, a search field, a card or a dialog', () => {
    expect(typingElsewhere(el('DIV', { isContentEditable: true }), box)).toBe(true);
    expect(typingElsewhere(el('INPUT', { type: 'text' }), box)).toBe(true);
    expect(typingElsewhere(el('INPUT', { type: 'search' }), box)).toBe(true);
    expect(typingElsewhere(el('TEXTAREA'), box)).toBe(true);
  });

  it('may not while the person is in the page or app they are previewing, whose frame does not say what they do in it', () => {
    expect(typingElsewhere(el('IFRAME'), box)).toBe(true);
  });

  it('does not take a tick or a choice for typing', () => {
    for (const type of ['checkbox', 'radio', 'range', 'file']) expect(typingElsewhere(el('INPUT', { type }), box)).toBe(false);
  });
});

describe('what the Agent tab says while the conversation is not on screen', () => {
  it('says the most pressing of what came: a question before a problem, a problem before a finished run', () => {
    const said = (...came: Attention[]) => came.reduce<Attention | null>((now, next) => morePressing(now, next), null);
    expect(said('done')).toBe('done');
    expect(said('problem', 'done')).toBe('problem');
    expect(said('done', 'answer')).toBe('answer');
    expect(said('answer', 'problem', 'done')).toBe('answer');
  });

  it('names the tab for a screen reader, with that the agent needs them', () => {
    expect(ATTENTION_WORDS.answer.tab).toContain('needs you');
    for (const words of Object.values(ATTENTION_WORDS)) expect(words.tab.startsWith('Agent')).toBe(true);
  });
});
