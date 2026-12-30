import { useState } from 'react';
import type { ModelRate } from './api';
import { isFree, typedAmount } from './orchestrationWords';

type Typed = { input: string; output: string; picture: string; free: boolean };

/** What a model costs while it is being typed, by the model's key. */
export interface PriceDraft {
  text: Record<string, Typed>;
  set: (id: string, change: Partial<Typed>) => void;
  /** The price as typed so far, for tokens or for a picture; null while it is not one. */
  read: (id: string, pictures?: boolean) => ModelRate | null;
}

const EMPTY: Typed = { input: '', output: '', picture: '', free: false };

function typedOf(rate: ModelRate): Typed {
  const amounts = 'pictureUsd' in rate ? { picture: String(rate.pictureUsd) } : { input: String(rate.inputUsd), output: String(rate.outputUsd) };
  return { ...EMPTY, ...amounts, free: isFree(rate) };
}

/** `known` are prices to begin with, by the same keys. */
export function usePriceDraft(known: Record<string, ModelRate> = {}): PriceDraft {
  const [text, setText] = useState<PriceDraft['text']>(() => Object.fromEntries(Object.entries(known).map(([id, rate]) => [id, typedOf(rate)])));
  return {
    text,
    set: (id, change) => setText((t) => ({ ...t, [id]: { ...(t[id] ?? EMPTY), ...change } })),
    read: (id, pictures) => {
      const typed = text[id] ?? EMPTY;
      if (pictures) {
        const pictureUsd = typed.free ? 0 : typedAmount(typed.picture);
        return pictureUsd === null ? null : { pictureUsd };
      }
      const [inputUsd, outputUsd] = typed.free ? [0, 0] : [typedAmount(typed.input), typedAmount(typed.output)];
      return inputUsd === null || outputUsd === null ? null : { inputUsd, outputUsd };
    },
  };
}

/**
 * What a provider's model costs, as its price list says it: dollars for a million tokens in and out, or for a picture it
 * makes. OAIY holds no price list of its own, since a wrong one would let an app past the person's limit.
 */
export function PriceFields({ title, draft, id, pictures, disabled }: { title: string; draft: PriceDraft; id: string; pictures?: boolean; disabled?: boolean }) {
  const typed = draft.text[id] ?? EMPTY;
  const amount = (label: string, key: 'input' | 'output' | 'picture') => (
    <label className="form-row form-row-inline">
      <span>{label}</span>
      <input inputMode="decimal" size={7} value={typed.free ? '0' : typed[key]} disabled={typed.free} onChange={(e) => draft.set(id, { [key]: e.target.value })} />
    </label>
  );
  return (
    <fieldset className="ask-price" disabled={disabled}>
      <legend>
        {title}, in dollars for {pictures ? 'one picture' : 'a million tokens'}
      </legend>
      {pictures ? (
        amount('A picture', 'picture')
      ) : (
        <>
          {amount('In', 'input')}
          {amount('Out', 'output')}
        </>
      )}
      <label className="form-row form-row-inline">
        <input type="checkbox" checked={typed.free} onChange={(e) => draft.set(id, { free: e.target.checked })} />
        <span>It costs nothing</span>
      </label>
      <p className="form-hint">
        {pictures
          ? 'It is on the provider’s price list. Where it depends on the size or the quality, enter the highest you may be charged: OAIY counts with it, and asks this model for no picture without it.'
          : 'You find both on the provider’s price list. OAIY counts with them, and asks this model nothing without them.'}
      </p>
    </fieldset>
  );
}
