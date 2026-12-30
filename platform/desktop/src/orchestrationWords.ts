import type { AgentWork, AskingFrom, ModelChoice, ModelPlace, ModelPrice, ModelRate, ModelWay, WorkRoute } from './api';
import { shownName } from './pairingWords';

/**
 * The words of the screens where apps are let in to the AI models and routed: the prompt (`OrchestrationPrompt`) and the
 * Orchestration page (`OrchestrationPanel`). The desktop's `orchestrate/` holds the rules they speak of.
 */

/** An app's own words, to stand between quotation marks: with some of its own it could end them, and go on as OAIY. */
export const quoted = (words: string | null | undefined) => shownName(words).replace(/["“”„‟«»＂]/g, "'");

/** The Agent in OAIY's own window; anywhere else it is a page, and which page is said. */
const OWN_AGENT = /^(http:\/\/oaiy\.localhost|oaiy:\/\/localhost)$/;

/** Who asks, by the part of the request the app did not write (as `pairingWho` says it for a connection). */
export function askingWho(from: AskingFrom): string {
  if (from.kind === 'page') return from.origin;
  if (from.kind === 'preview') return `the app you are building in the Agent${OWN_AGENT.test(from.origin) ? '' : ` at ${from.origin}`} (project “${quoted(from.project) || 'without a name'}”)`;
  return from.kind === 'own' ? 'you' : 'a program on this computer';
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

/** The kinds of work an app can say an agent does, in the order they are shown. */
export const WORK: { id: AgentWork; name: string; short: string; what: string }[] = [
  { id: 'everyday', name: 'Everyday work', short: 'Everyday', what: 'What an app asks for unless it says otherwise.' },
  { id: 'quick', name: 'Quick work', short: 'Quick', what: 'Many small decisions, where a fast answer matters most.' },
  { id: 'careful', name: 'Careful work', short: 'Careful', what: 'Few decisions that are hard to get right.' },
  { id: 'look', name: 'Looking at pictures', short: 'About a picture', what: 'Any question that comes with a picture.' },
  { id: 'picture', name: 'Making pictures', short: 'Make a picture', what: 'A new picture from a description.' },
  { id: 'edit', name: 'Changing pictures', short: 'Change a picture', what: 'A new picture out of others.' },
];

/** Whether what comes of it is pictures: its models are others than those for questions, and are paid for by the picture. */
export const isPictures = (work: AgentWork) => work === 'picture' || work === 'edit';
/** The work whose order `work` goes by without one of its own. */
export const follows = (work: AgentWork): AgentWork | null => (work === 'edit' ? 'picture' : work === 'everyday' || work === 'picture' ? null : 'everyday');
export const workName = (work: AgentWork) => WORK.find((w) => w.id === work)?.name ?? 'Work';

/** `choices` as they stand for `work`: an engine by the model it has for it. */
export const forWork = (choices: ModelChoice[], work: AgentWork): ModelChoice[] => choices.map((c) => ({ ...c, ...c.works?.[work] }));

/** The models to choose from for `work`: those of its kin's orders too. */
export const optionsFor = (choices: ModelChoice[], routes: WorkRoute[], work: AgentWork) =>
  modelOptions(forWork(choices, work), routes.filter((r) => isPictures(r.work) === isPictures(work)));

export const isHere = (place: ModelPlace) => place.kind === 'engine' || place.kind === 'thisComputer';
/** Where a model is, in a word or two. */
export const placeName = (place: ModelPlace) => (isHere(place) ? 'This computer' : place.kind === 'network' ? 'Your network' : 'A company');

/** One model that can be chosen. */
export interface ModelOption extends ModelChoice {
  key: string;
  model: string;
}

/** OAIY's own engine, as the desktop names it among the providers. */
export const ENGINE = 'oaiy-engine';
/** An OAIY's engine: this computer's, or that of one paired with it. It costs nothing, and has whichever model it has. */
export const isOaiy = (provider: string) => provider === ENGINE || provider.startsWith('oaiy-network:');
export const keyOf = (way: { provider: string; model: string }) => (isOaiy(way.provider) ? way.provider : `${way.provider}\n${way.model}`);

/**
 * The models to choose from, each under a key of its own: every engine, whatever model it has, the model each provider was
 * set up with, and those of `routes`, the owner's orders.
 */
export function modelOptions(choices: ModelChoice[], routes: WorkRoute[] = []): ModelOption[] {
  const ordered = routes.flatMap((r) => r.models).filter((w) => !isOaiy(w.provider));
  const theirs = ordered.flatMap((w) => choices.filter((c) => c.provider === w.provider).map((c) => ({ ...c, model: w.model })));
  const all = [...choices, ...theirs].filter((c) => c.model || isOaiy(c.provider)).map((c) => ({ ...c, model: c.model ?? '', key: keyOf({ provider: c.provider, model: c.model ?? '' }) }));
  return all.filter((o, i) => all.findIndex((other) => other.key === o.key) === i);
}

/** What a model is called where it is shown: an engine's by the model it has now. */
export function wayName(way: { provider: string; model: string }, choices: ModelChoice[]): string {
  if (!isOaiy(way.provider)) return way.model;
  return choices.find((c) => c.provider === way.provider)?.model || 'the engine’s model';
}

/**
 * The models of OAIY's order a question may go to: none past this computer for an agent that must stay on it, and no
 * company's for an app that was not allowed one. (The desktop's own rule: `routing.rs`, `Inner::ways`.)
 */
export const waysFor = (models: ModelWay[], local: boolean, cloud: boolean) =>
  models.filter((w) => (local ? isHere(w.destination) : cloud || w.destination.kind !== 'cloud'));

export const routeOf = (routes: WorkRoute[], work: AgentWork) => routes.find((r) => r.work === work)?.models ?? [];

/** What a model costs for `work`; undefined while that is not known. */
export function priceOf(prices: ModelPrice[], provider: string, model: string, work: AgentWork): ModelRate | undefined {
  for (const p of prices) {
    if (p.provider !== provider || p.model !== model) continue;
    if (isPictures(work) ? typeof p.pictureUsd === 'number' : p.inputUsd !== null && p.outputUsd !== null) {
      return isPictures(work) ? { pictureUsd: p.pictureUsd! } : { inputUsd: p.inputUsd!, outputUsd: p.outputUsd! };
    }
  }
  return undefined;
}

export const isFree = (rate: ModelRate) => ('pictureUsd' in rate ? !rate.pictureUsd : !rate.inputUsd && !rate.outputUsd);

/**
 * Whether an order has work to share out: its first model is on one of the owner's computers and costs nothing, and so is
 * another, on another computer. (The desktop's own rule: `routing.rs`, `Inner::shared`.)
 */
export function canShare(models: ModelWay[], prices: ModelPrice[], work: AgentWork): boolean {
  const free = (w: ModelWay) => {
    const price = priceOf(prices, w.provider, w.model, work);
    return w.destination.kind !== 'cloud' && (isOaiy(w.provider) || (price !== undefined && isFree(price)));
  };
  const computer = (w: ModelWay) => (isHere(w.destination) ? 'here' : isOaiy(w.provider) ? w.provider : w.destination.kind !== 'engine' && w.destination.host.replace(/:\d+$/, ''));
  return models.length > 1 && free(models[0]) && new Set(models.filter(free).map(computer)).size > 1;
}

export function priceWords(price: ModelRate): string {
  if (isFree(price)) return 'Costs nothing.';
  if ('pictureUsd' in price) return `${dollars(price.pictureUsd)} for a picture.`;
  return `${dollars(price.inputUsd)} for a million tokens in, ${dollars(price.outputUsd)} for a million out.`;
}

/** A price as it was typed, or null where it is not one. */
export function typedAmount(text: string): number | null {
  const value = Number(text.trim().replace(/^\$/, ''));
  return text.trim() && Number.isFinite(value) && value >= 0 ? value : null;
}
