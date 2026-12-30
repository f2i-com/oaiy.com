import { useState } from 'react';
import { typedAmount } from './orchestrationWords';

/** What a model costs while it is being typed, by the model's key. */
export interface PriceDraft {
  text: Record<string, { input: string; output: string; free: boolean }>;
  set: (id: string, change: Partial<{ input: string; output: string; free: boolean }>) => void;
  /** The price as typed so far; null while it is not one. */
  read: (id: string) => { inputUsd: number; outputUsd: number } | null;
}

const EMPTY = { input: '', output: '', free: false };

/** `known` are prices to begin with, by the same keys. */
export function usePriceDraft(known: Record<string, { inputUsd: number; outputUsd: number }> = {}): PriceDraft {
  const [text, setText] = useState<PriceDraft['text']>(() =>
    Object.fromEntries(Object.entries(known).map(([id, p]) => [id, { input: String(p.inputUsd), output: String(p.outputUsd), free: !p.inputUsd && !p.outputUsd }])),
  );
  return {
    text,
    set: (id, change) => setText((t) => ({ ...t, [id]: { ...(t[id] ?? EMPTY), ...change } })),
    read: (id) => {
      const typed = text[id] ?? EMPTY;
      if (typed.free) return { inputUsd: 0, outputUsd: 0 };
      const [inputUsd, outputUsd] = [typedAmount(typed.input), typedAmount(typed.output)];
      return inputUsd === null || outputUsd === null ? null : { inputUsd, outputUsd };
    },
  };
}

/**
 * What a provider's model costs, as its price list says it: dollars for a million tokens in and out. OAIY holds no price
 * list of its own, since a wrong one would let an app past the person's limit.
 */
export function PriceFields({ title, draft, id, disabled }: { title: string; draft: PriceDraft; id: string; disabled?: boolean }) {
  const typed = draft.text[id] ?? EMPTY;
  return (
    <fieldset className="ask-price" disabled={disabled}>
      <legend>{title}, in dollars for a million tokens</legend>
      <label className="form-row form-row-inline">
        <span>In</span>
        <input inputMode="decimal" size={7} value={typed.free ? '0' : typed.input} disabled={typed.free} onChange={(e) => draft.set(id, { input: e.target.value })} />
      </label>
      <label className="form-row form-row-inline">
        <span>Out</span>
        <input inputMode="decimal" size={7} value={typed.free ? '0' : typed.output} disabled={typed.free} onChange={(e) => draft.set(id, { output: e.target.value })} />
      </label>
      <label className="form-row form-row-inline">
        <input type="checkbox" checked={typed.free} onChange={(e) => draft.set(id, { free: e.target.checked })} />
        <span>It costs nothing</span>
      </label>
      <p className="form-hint">You find both on the provider’s price list. OAIY counts with them, and asks this model nothing without them.</p>
    </fieldset>
  );
}
