/**
 * Interactive in-chat Question Card (`ask_user_question`) and Plan Review Card
 * (`exit_plan_mode`), styled to match OAIY's elevated card system.
 */
import type { UserQuestionAnswer, UserQuestionItem, UserQuestionResult } from '../../agent/askUser';
import type { PlanReviewDecision, PlanReviewRequest } from '../../agent/planMode';
import { h } from '../dom';
import { icon } from '../icons';
import { renderMarkdown } from '../markdown';

/** A card that waits for the person: what it resolves to, and the same answer given from outside it (the message box). */
export interface PromptCard<T> {
  result: Promise<T>;
  /** What it asks, for a screen reader when the card comes. */
  asks: string;
  /**
   * What they typed in the message box instead, as if written on the card: false when the card cannot take it (it has
   * several questions, or is settled already). On a plan it asks for changes and is never an approval.
   */
  answer: (text: string) => boolean;
}

/** Numbers the questions' ids: a card's fields and choices are named by its question. */
let questionIds = 0;

/** What was written on the card and what was typed after it, as one answer. */
const both = (written: string, typed: string): string => [written.trim(), typed.trim()].filter(Boolean).join('\n');

/**
 * Render an interactive multi-question card in the chat stream and resolve when
 * the user submits or skips (or reject/skip if aborted).
 */
export function mountQuestionCard(
  container: HTMLElement,
  questions: readonly UserQuestionItem[],
  signal?: AbortSignal,
): PromptCard<UserQuestionResult> {
  let answer: PromptCard<UserQuestionResult>['answer'] = () => false;
  const result = new Promise<UserQuestionResult>((resolve) => {
    const selections = new Map<string, Set<string>>();
    const customTexts = new Map<string, string>();
    const card = h('div', { class: 'ask-card' });

    const head = h(
      'div',
      { class: 'ask-card-head' },
      h('span', { class: 'ask-card-badge' }, 'Question'),
      h('span', { class: 'ask-card-title' }, questions.length === 1 ? 'Clarification needed' : `${questions.length} questions`),
    );
    card.append(head);

    const body = h('div', { class: 'ask-card-body' });
    const inputs: HTMLInputElement[] = [];

    for (const q of questions) {
      const sel = new Set<string>();
      selections.set(q.id, sel);

      const asked = `ask-q-${++questionIds}`;
      const block = h('div', { class: 'ask-q', role: 'group', 'aria-labelledby': asked });
      if (q.header) block.append(h('div', { class: 'ask-q-header' }, q.header));
      block.append(h('div', { class: 'ask-q-text', id: asked }, q.question));

      if (q.options?.length) {
        const optsEl = h('div', { class: 'ask-options', 'data-multi': q.multiSelect ? 'true' : 'false' });
        const buttons: HTMLButtonElement[] = [];
        for (const opt of q.options) {
          const isRec = /\(recommended\)/i.test(opt.label);
          const cleanLabel = isRec ? opt.label.replace(/\s*\(recommended\)\s*$/i, '').trim() || opt.label : opt.label;
          const mark = h(
            'span',
            { class: `ask-opt-mark ${q.multiSelect ? 'multi' : 'single'}`, 'aria-hidden': 'true' },
            ...(q.multiSelect ? [icon('check')] : []),
          );
          const btn = h(
            'button',
            { type: 'button', class: `ask-opt${isRec ? ' recommended' : ''}`, 'aria-pressed': 'false' },
            mark,
            h(
              'span',
              { class: 'ask-opt-content' },
              h(
                'span',
                { class: 'ask-opt-head' },
                h('span', { class: 'ask-opt-label' }, cleanLabel),
                ...(isRec ? [h('span', { class: 'ask-opt-rec' }, 'Recommended')] : []),
              ),
              ...(opt.description ? [h('span', { class: 'ask-opt-desc' }, opt.description)] : []),
            ),
          ) as HTMLButtonElement;
          btn.onclick = () => {
            if (q.multiSelect) {
              if (sel.has(opt.label)) {
                sel.delete(opt.label);
                btn.classList.remove('selected');
                btn.setAttribute('aria-pressed', 'false');
              } else {
                sel.add(opt.label);
                btn.classList.add('selected');
                btn.setAttribute('aria-pressed', 'true');
              }
            } else {
              sel.clear();
              for (const b of buttons) {
                b.classList.remove('selected');
                b.setAttribute('aria-pressed', 'false');
              }
              sel.add(opt.label);
              btn.classList.add('selected');
              btn.setAttribute('aria-pressed', 'true');
            }
          };
          buttons.push(btn);
          optsEl.append(btn);
        }
        block.append(optsEl);
      }

      const customInput = h('input', {
        type: 'text',
        class: 'ask-custom-input',
        placeholder: q.options?.length ? 'Or type a custom answer…' : 'Type your answer…',
        'aria-label': `${q.options?.length ? 'Or type your own answer' : 'Your answer'}: ${q.question}`,
      }) as HTMLInputElement;
      customInput.oninput = () => {
        customTexts.set(q.id, customInput.value);
      };
      inputs.push(customInput);
      block.append(customInput);
      body.append(block);
    }

    card.append(body);

    const submitBtn = h('button', { type: 'button', class: 'ask-btn-primary' }, 'Send answer') as HTMLButtonElement;
    const skipBtn = h('button', { type: 'button', class: 'ask-btn-ghost' }, 'Skip (let agent decide)') as HTMLButtonElement;
    const footer = h('div', { class: 'ask-card-footer' }, skipBtn, submitBtn);
    card.append(footer);

    let done = false;
    const finish = (skipped: boolean, stopped = false) => {
      if (done) return;
      done = true;
      signal?.removeEventListener('abort', onAbort);
      const answers: UserQuestionAnswer[] = questions.map((q) => {
        const selected = skipped ? [] : [...(selections.get(q.id) ?? [])];
        const custom = skipped ? '' : (customTexts.get(q.id) ?? '').trim();
        return {
          id: q.id,
          selected,
          ...(custom ? { custom } : {}),
          ...(skipped || (!selected.length && !custom) ? { skipped: true } : {}),
        };
      });
      // Freeze card cleanly into a settled summary pill.
      card.classList.add('settled');
      footer.replaceChildren(
        h(
          'span',
          { class: 'ask-settled-note' },
          stopped
            ? 'Stopped before you answered.'
            : skipped
            ? 'Skipped — agent will choose a sensible default.'
            : answers
                .map((a) => {
                  const parts = [...a.selected, ...(a.custom ? [a.custom] : [])];
                  return parts.length ? parts.join(', ') : 'Skipped';
                })
                .join(' · '),
        ),
      );
      for (const inp of inputs) inp.disabled = true;
      card.querySelectorAll<HTMLButtonElement>('.ask-opt').forEach((b) => {
        b.disabled = true;
      });
      resolve({ answers });
    };

    const onAbort = () => finish(true, true);
    if (signal?.aborted) {
      if (container.classList.contains('ask-wrap')) container.remove();
      onAbort();
      return;
    }
    signal?.addEventListener('abort', onAbort, { once: true });

    submitBtn.onclick = () => finish(false);
    skipBtn.onclick = () => finish(true);
    inputs.forEach((inp, idx) => {
      inp.onkeydown = (e) => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          if (idx < inputs.length - 1) inputs[idx + 1]?.focus();
          else finish(false);
        }
      };
    });

    answer = (text) => {
      const [only] = questions;
      if (done || !only || questions.length > 1 || !text.trim()) return false;
      customTexts.set(only.id, both(customTexts.get(only.id) ?? '', text));
      finish(false);
      return true;
    };

    container.append(card);
  });
  return {
    result,
    asks: questions.length === 1 ? `The agent asks: ${questions[0].question}` : `The agent has ${questions.length} questions: ${questions.map((q) => q.question).join(' ')}`,
    answer: (text) => answer(text),
  };
}

/**
 * Render a Plan Review Card (`exit_plan_mode`) in chat allowing the user to
 * approve and start execution or request revisions while staying in Plan Mode.
 */
export function mountPlanReviewCard(
  container: HTMLElement,
  request: PlanReviewRequest,
  signal?: AbortSignal,
): PromptCard<PlanReviewDecision> {
  let answer: PromptCard<PlanReviewDecision>['answer'] = () => false;
  const result = new Promise<PlanReviewDecision>((resolve) => {
    const card = h('div', { class: 'plan-review-card' });
    card.append(
      h(
        'div',
        { class: 'plan-review-head' },
        h('span', { class: 'plan-review-badge' }, 'Plan Review'),
        h('span', { class: 'plan-review-title' }, request.title),
      ),
    );
    const body = h('div', { class: 'plan-review-body md' });
    body.innerHTML = renderMarkdown(request.plan, true);
    card.append(body);

    const feedback = h('input', {
      type: 'text',
      class: 'ask-custom-input plan-review-feedback',
      placeholder: 'Changes, or leave empty to approve…',
      'aria-label': `What to change in the plan: ${request.title}`,
    }) as HTMLInputElement;

    const reviseBtn = h('button', { type: 'button', class: 'ask-btn-ghost' }, 'Keep planning') as HTMLButtonElement;
    const approveBtn = h('button', { type: 'button', class: 'ask-btn-primary' }, 'Approve & execute') as HTMLButtonElement;
    const footer = h('div', { class: 'plan-review-footer' }, feedback, h('div', { class: 'plan-review-actions' }, reviseBtn, approveBtn));
    card.append(footer);
    feedback.oninput = () => {
      const hasNote = feedback.value.trim().length > 0;
      reviseBtn.textContent = hasNote ? 'Request revision' : 'Keep planning';
      approveBtn.textContent = hasNote ? 'Approve with note' : 'Approve & execute';
    };

    let done = false;
    const settle = (approved: boolean, note?: string, stopped = false) => {
      if (done) return;
      done = true;
      signal?.removeEventListener('abort', onAbort);
      card.classList.add('settled');
      const trimmed = (note ?? feedback.value).trim();
      footer.replaceChildren(
        h(
          'span',
          { class: `plan-review-verdict ${approved ? 'approved' : 'revising'}` },
          stopped ? 'Stopped: the plan was not approved.' : approved ? 'Approved — executing plan' : trimmed ? `Revising: ${trimmed}` : 'Kept in Plan Mode',
        ),
      );
      resolve({ approved, ...(trimmed ? { feedback: trimmed } : {}) });
    };

    const onAbort = () => settle(false, 'Cancelled', true);
    if (signal?.aborted) {
      if (container.classList.contains('plan-review-wrap')) container.remove();
      onAbort();
      return;
    }
    signal?.addEventListener('abort', onAbort, { once: true });

    approveBtn.onclick = () => settle(true);
    reviseBtn.onclick = () => settle(false);
    feedback.onkeydown = (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        settle(feedback.value.trim().length === 0);
      }
    };
    answer = (text) => {
      if (done || !text.trim()) return false;
      settle(false, both(feedback.value, text));
      return true;
    };

    container.append(card);
  });
  return { result, asks: `The agent has a plan for you to approve: ${request.title}`, answer: (text) => answer(text) };
}
