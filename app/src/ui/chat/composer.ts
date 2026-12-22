/**
 * What the message box does and says, apart from the box itself: what Enter does on a keyboard and on a touch screen,
 * the hint beside Send, and what happens to a half-written message when another takes its place.
 */

/** What waits for the person in the conversation: a card with one question, with several, or a plan to review. */
export type Waiting = 'question' | 'questions' | 'plan';

/** Whether the screen is touched rather than pointed at: its keyboard slides up over the page, and has no Shift+Enter. */
export function touchScreen(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
}

/**
 * Whether a key sends the message. Enter does, and Shift+Enter starts a line; on a touch screen Enter starts a line
 * (its keyboard has no other way to), and the button sends. Ctrl+Enter or Cmd+Enter sends anywhere.
 */
export function keySends(e: Pick<KeyboardEvent, 'key' | 'shiftKey' | 'ctrlKey' | 'metaKey' | 'isComposing'>, touch: boolean): boolean {
  if (e.key !== 'Enter' || e.isComposing || e.shiftKey) return false;
  return !touch || e.ctrlKey || e.metaKey;
}

/** The commands a project's conversation takes (main.ts does them), by all their names. */
const COMMANDS = new Set(['plan', 'undo', 'compact', 'softn', 'internet', 'net', 'clear', 'new', 'reset', 'help', '?']);
/** Whether what is written is a command, not words that only start with a slash (a path, given as an answer). */
export function isCommand(written: string): boolean {
  const text = written.trim();
  return text.startsWith('/') && COMMANDS.has(text.slice(1).trim().split(/\s+/)[0].toLowerCase());
}

/** The hint beside Send, for what the box would do now. */
export function composerHint(now: { busy: boolean; written: boolean; waiting: Waiting | null; planMode: boolean; planOffered: boolean; touch: boolean }): string {
  if (now.waiting === 'question') return now.written ? 'Answers the question above' : 'Type your answer, or Stop';
  if (now.waiting === 'plan') return now.written ? 'Asks for changes to the plan' : 'Type what to change, or Stop';
  if (now.busy) return now.written ? 'Queued for next step' : 'Type to steer mid-turn, or Stop';
  const keys = now.planMode && now.planOffered ? 'Enter to plan' : 'Enter to send';
  const rest = now.planMode && now.planOffered ? ['@file', '/plan off'] : now.planOffered ? ['@file', '/plan', '/help'] : ['/help'];
  return [...(now.touch ? [] : [keys]), ...rest].join(' · ');
}

/** What the box asks for while a card waits (null: nothing waits). */
export function waitingPlaceholder(waiting: Waiting | null): string | null {
  switch (waiting) {
    case 'question': return 'Answer the question above, or type it here…';
    case 'questions': return 'Answer the questions above to go on…';
    case 'plan': return 'Approve the plan, or say what to change…';
    default: return null;
  }
}

/** What was half written when a sent message was `loaded` over it to edit: kept, and offered back. */
export interface Aside {
  text: string;
  loaded: string;
}

/** `written` as something to keep: null when it is empty, or only what is in the box anyway. */
function worthKeeping(written: string, ...same: string[]): string | null {
  return written.trim() && !same.some((text) => text.trim() === written.trim()) ? written : null;
}

/**
 * What is set aside once a sent message `text` is loaded into a box that said `written`: that, with what was set aside
 * before it. Nothing, when nothing would be lost (the box was empty, or held only a sent message, not changed).
 */
export function asideAfterLoading(aside: Aside | null, written: string, text: string): Aside | null {
  const kept = [aside?.text, worthKeeping(written, text, aside?.loaded ?? '')].filter((t) => t != null);
  return kept.length ? { text: kept.join('\n\n'), loaded: text } : null;
}

/** What is set aside once `aside` is put back in a box that said `written`: that in its turn, if it was changed or is new. */
export function asideAfterPuttingBack(aside: Aside, written: string): Aside | null {
  const kept = worthKeeping(written, aside.loaded, aside.text);
  return kept === null ? null : { text: kept, loaded: aside.text };
}
