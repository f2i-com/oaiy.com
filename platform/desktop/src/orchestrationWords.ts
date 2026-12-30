import type { AskingFrom, ModelChoice, ModelPrice, ModelPlace, OrchestrationAsk } from './api';
import { shownName } from './pairingWords';

/**
 * The words of the two screens where apps are let in to the AI models: the prompt (`OrchestrationPrompt`) and the list on
 * Connections (`OrchestrationApps`). The desktop's `orchestrate/` holds the rules they speak of.
 */

/** An app's own words, to stand between quotation marks: with some of its own it could end them, and go on as OAIY. */
export const quoted = (words: string | null | undefined) => shownName(words).replace(/["“”„‟«»＂]/g, "'");

/** The Agent in OAIY's own window; anywhere else it is a page, and which page is said. */
const OWN_AGENT = /^(http:\/\/oaiy\.localhost|oaiy:\/\/localhost)$/;

/** Who asks, by the part of the request the app did not write (as `pairingWho` says it for a connection). */
export function askingWho(from: AskingFrom): string {
  if (from.kind === 'page') return from.origin;
  if (from.kind === 'preview') return `the app you are building in the Agent${OWN_AGENT.test(from.origin) ? '' : ` at ${from.origin}`} (project “${quoted(from.project) || 'without a name'}”)`;
  return 'a program on this computer';
}

/** Where what an agent is told goes, with that model. */
export function placeWords(place: ModelPlace): string {
  switch (place.kind) {
    case 'engine':
      return 'Stays on this computer, and costs nothing.';
    case 'thisComputer':
      return `Goes to another program on this computer (${place.host}). OAIY cannot see whether that program sends it on.`;
    case 'network':
      return `Goes to a computer on your network (${place.host}).`;
    default:
      return `Goes to a company over the internet (${place.host}).`;
  }
}

/** Dollars, to the cent where cents say it, and to as many places as a small amount needs. */
export function dollars(usd: number): string {
  if (!usd) return '$0';
  if (usd < 0.01) return `$${usd.toPrecision(2).replace(/\.?0+$/, '')}`;
  return `$${usd.toFixed(2)}`;
}

/** One model an agent could have. */
export interface ModelOption extends ModelChoice {
  key: string;
  model: string;
}

const keyOf = (provider: string, model: string) => `${provider}\n${model}`;

/**
 * The models to choose from for a request: the ones that can be used now, and each model the app named of a provider that
 * is there (its own choice is the model it was set up with, which need not be the one named).
 */
export function modelOptions(choices: ModelChoice[], ask: OrchestrationAsk): ModelOption[] {
  const options: ModelOption[] = [];
  const add = (choice: ModelChoice, model: string) => {
    const key = keyOf(choice.provider, model);
    if (model && !options.some((o) => o.key === key)) options.push({ ...choice, model, key });
  };
  for (const choice of choices) if (choice.available) add(choice, choice.model ?? '');
  for (const { wants } of ask.agents) {
    if (!wants.provider || !wants.model || wants.provider === 'oaiy-engine') continue;
    const choice = choices.find((c) => c.provider === wants.provider);
    if (choice) add(choice, wants.model);
  }
  return options;
}

const isHere = (place: ModelPlace) => place.kind === 'engine' || place.kind === 'thisComputer';

/** Whether the desktop would let this agent have that model (it refuses a company's for an agent that asked to stay here). */
export function mayHave(agent: OrchestrationAsk['agents'][number], option: ModelOption): boolean {
  return agent.wants.where !== 'local' || isHere(option.destination);
}

/**
 * The model to offer first for an agent: the one it named, else one of the kind it asked for, else one that stays here. A
 * company's model is never offered first to an agent that did not ask for one: sending data away is chosen, not left as it is.
 */
export function firstChoice(agent: OrchestrationAsk['agents'][number], options: ModelOption[]): string {
  const { wants } = agent;
  const fits = options.filter((o) => mayHave(agent, o));
  const named = wants.model ? fits.find((o) => o.model === wants.model && (!wants.provider || o.provider === wants.provider)) : undefined;
  const provided = wants.provider ? fits.find((o) => o.provider === wants.provider) : undefined;
  const placed = wants.where === 'cloud' ? fits.find((o) => o.destination.kind === 'cloud') : fits.find((o) => isHere(o.destination));
  return (named ?? provided ?? placed)?.key ?? '';
}

/** What the app asked for, where the model chosen is another: said, so that a substitution is approved and not missed. */
export function askedFor(agent: OrchestrationAsk['agents'][number], option: ModelOption | undefined): string | null {
  const { wants } = agent;
  const elsewhere = Boolean(wants.provider && option && option.provider !== wants.provider);
  if (wants.model && (elsewhere || option?.model !== wants.model)) return `It asked for ${quoted(wants.model)}${wants.provider ? ` from ${quoted(wants.provider)}` : ''}.`;
  if (elsewhere) return `It asked for a model from ${quoted(wants.provider)}.`;
  if (wants.where === 'cloud' && option && option.destination.kind !== 'cloud') return 'It asked for a company’s model.';
  return null;
}

export const priceOf = (prices: ModelPrice[], provider: string, model: string) => prices.find((p) => p.provider === provider && p.model === model);

export function priceWords(price: ModelPrice): string {
  if (!price.inputUsd && !price.outputUsd) return 'Costs nothing.';
  return `${dollars(price.inputUsd)} for a million tokens in, ${dollars(price.outputUsd)} for a million out.`;
}

/** A price as it was typed, or null where it is not one. */
export function typedAmount(text: string): number | null {
  const value = Number(text.trim().replace(/^\$/, ''));
  return text.trim() && Number.isFinite(value) && value >= 0 ? value : null;
}
