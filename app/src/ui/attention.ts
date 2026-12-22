/**
 * What the page does with news that came by itself (a call ringing, the agent finishing) while the person is at
 * something else: whether they are typing, so nothing is put under their keys, and what the Agent tab and the page's
 * title say while the conversation is not on screen.
 */

/** Inputs that take no typing (a tick, a choice, a colour): focus on one is not someone writing. */
const NOT_TYPED = new Set(['button', 'checkbox', 'color', 'file', 'image', 'radio', 'range', 'reset', 'submit']);

/**
 * Whether the person is typing anywhere but in the chat's message box `box`: the editor, the terminal, a field of a
 * card or a dialog, or the page or app they are previewing (what they do in that frame cannot be seen from here).
 * (What is written in the message box itself is the chat's to say: Chat.hasDraft.)
 */
export function typingElsewhere(active: Element | null, box: Element | null): boolean {
  if (!active || active === box) return false;
  const el = active as HTMLElement & { type?: string };
  if (el.tagName === 'TEXTAREA' || el.tagName === 'IFRAME') return true;
  if (el.tagName === 'INPUT') return !NOT_TYPED.has(el.type ?? 'text');
  return el.isContentEditable === true;
}

/** Why the conversation wants a look: the agent finished, something went wrong, or it waits for an answer. */
export type Attention = 'done' | 'problem' | 'answer';

/** The least pressing first: what is said is the most pressing of what came. */
const PRESSING: readonly Attention[] = ['done', 'problem', 'answer'];

/** What to say when `next` comes while `now` is said already: a finished run does not hide that it failed, or that it asked. */
export function morePressing(now: Attention | null, next: Attention): Attention {
  return now && PRESSING.indexOf(now) > PRESSING.indexOf(next) ? now : next;
}

/** The Agent tab's name with it, and what a screen reader is told. */
export const ATTENTION_WORDS: Record<Attention, { tab: string; said: string }> = {
  done: { tab: 'Agent, finished', said: 'The agent has finished. Its reply is in the Agent tab.' },
  problem: { tab: 'Agent, there is a problem', said: 'There is a problem. It is explained in the Agent tab.' },
  answer: { tab: 'Agent, needs you', said: 'The agent needs your answer. Its question is in the Agent tab.' },
};
