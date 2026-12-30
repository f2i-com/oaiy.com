import { useCallback, useEffect, useState } from 'react';
import { Bot, Check, X } from 'lucide-react';
import { orchestration, type ModelChoice, type ModelPrice, type ModelRate, type OrchestrationAsk, type WorkRoute } from './api';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';
import { PriceFields, usePriceDraft } from './PriceFields';
import { askingWho, dollars, forWork, isFree, isHere, isOaiy, isPictures, optionsFor, placeWords, priceOf, priceWords, quoted, routeOf, wayName, waysFor, workName } from './orchestrationWords';

/**
 * An app wants to put questions to AI models through OAIY. Nothing reaches a model before the person answers here: whether
 * what it tells its agents may leave for a company, what that costs at most, and for how long. Which model answers is
 * OAIY's to say, by the order on the Orchestration page; the person may fix an agent to one.
 *
 * Shown wherever the person is, as a pairing request is (`PairingPrompt`), and answered in this window alone: the desktop
 * refuses the answer from any page, the Agent's included.
 */

const POLL_MS = 3000;
const HOURS = [1, 4, 8, 24];
/** How long the cards must have stood still before one is approved: a click meant for what was there before is not one. */
const STILL_MS = 700;

export default function OrchestrationPrompt() {
  const [asks, setAsks] = useState<OrchestrationAsk[]>([]);
  const [choices, setChoices] = useState<ModelChoice[]>([]);
  const [prices, setPrices] = useState<ModelPrice[]>([]);
  const [routes, setRoutes] = useState<WorkRoute[]>([]);

  const refresh = useCallback(async () => {
    try {
      const all = await orchestration.overview();
      setAsks(all.requests ?? []);
      setChoices(all.choices ?? []);
      setPrices(all.prices ?? []);
      setRoutes(all.routes ?? []);
    } catch {
      /* as in PairingPrompt: what is shown stays, and the next look tries again */
    }
  }, []);
  useVisiblePoll(() => void refresh(), POLL_MS);

  const shown = asks.map((a) => a.id).join();
  const [still, setStill] = useState('');
  useEffect(() => {
    const timer = window.setTimeout(() => setStill(shown), STILL_MS);
    return () => window.clearTimeout(timer);
  }, [shown]);

  if (asks.length === 0) return null;
  return (
    <div className="pairing-wrap">
      {asks.map((ask) => (
        <Asking key={ask.id} ask={ask} choices={choices} prices={prices} routes={routes} moving={still !== shown} onAnswered={refresh} />
      ))}
    </div>
  );
}

function Asking({ ask, choices, prices, routes, moving, onAnswered }: { ask: OrchestrationAsk; choices: ModelChoice[]; prices: ModelPrice[]; routes: WorkRoute[]; moving: boolean; onAnswered: () => Promise<void> }) {
  const toast = useToast();
  /** The agents fixed to a model, by its key; the others are OAIY's to route. */
  const [picked, setPicked] = useState<Record<string, string>>({});
  const [cloud, setCloud] = useState(false);
  const [ceiling, setCeiling] = useState(ask.budgetUsd ? String(ask.budgetUsd) : '');
  const [hours, setHours] = useState(ask.hours);
  const [busy, setBusy] = useState(false);
  const draft = usePriceDraft();

  const given = ask.agents.map((agent) => {
    const { work, where } = agent.wants;
    const local = where === 'local';
    const order = routeOf(routes, work);
    const options = optionsFor(choices, routes, work).filter((o) => o.available && (!local || isHere(o.destination)));
    return { agent, work, local, order, options, ways: waysFor(order, local, cloud), option: options.find((o) => o.key === picked[agent.id]) };
  });
  const routed = given.filter(({ agent }) => !picked[agent.id]);
  // The companies OAIY's order would send some of this to, if the person lets it.
  const companies = [...new Set(routed.flatMap(({ order, local }) => (local ? [] : order.filter((w) => w.destination.kind === 'cloud').map((w) => `${w.model} (${w.providerName})`))))];
  // A model an agent is fixed to needs a price before it may be asked, each once however many agents have it; one in
  // OAIY's order has had its price since it was put there.
  // (one that answers questions and makes pictures has a price for each)
  const paid = given.flatMap(({ option, work }) => (option && !isOaiy(option.provider) ? [{ option, work, id: `${option.key} ${isPictures(work) ? 'pictures' : 'tokens'}` }] : [])).filter((p, i, all) => all.findIndex((other) => other.id === p.id) === i);
  const priceNow = ({ option, work }: (typeof paid)[number]) => priceOf(prices, option.provider, option.model, work);
  const typedFor = ({ id, work }: (typeof paid)[number]) => draft.read(id, isPictures(work));
  const unpriced = paid.filter((p) => !priceNow(p));
  const isPaid = (price: ModelRate | null | undefined) => !price || !isFree(price);
  const costs =
    paid.some((p) => isPaid(priceNow(p) ?? typedFor(p))) ||
    routed.some(({ ways, work }) => ways.some((w) => !isOaiy(w.provider) && isPaid(priceOf(prices, w.provider, w.model, work))));
  const most = Number(ceiling);
  const missing = given.some(({ agent, option }) => picked[agent.id] && !option)
    ? 'A model you chose is not there any more: choose again.'
    : routed.some(({ ways }) => ways.length === 0)
      ? 'OAIY has no model for one of these agents: choose one, or allow a company’s.'
      : unpriced.some((p) => !typedFor(p))
        ? 'Say what each model costs, so that OAIY can stop at your limit.'
        : costs && !(most > 0)
          ? 'Say the most it may spend.'
          : null;

  const answer = async (what: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await what();
      toast.push({ kind: 'success', title: done });
    } catch (e) {
      toast.push({ kind: 'error', title: 'That did not work', body: e instanceof Error ? e.message : String(e) });
    }
    await onAnswered();
    setBusy(false);
  };
  const approve = () =>
    answer(async () => {
      for (const p of unpriced) await orchestration.setPrice(p.option.provider, p.option.model, typedFor(p));
      await orchestration.approve(ask.id, {
        routing: { agents: Object.fromEntries(given.flatMap(({ agent, option }) => (option ? [[agent.id, { provider: option.provider, model: option.model }]] : []))), cloud: cloud && companies.length > 0 },
        ceilingUsd: costs ? most : 0,
        hours,
      });
    }, `${name} may ask your AI models`);

  const name = quoted(ask.app.name) || ask.app.id;
  const title = `ask-title-${ask.id}`;
  return (
    <div className="pairing-card pairing-pending ask-card" role="alert" aria-labelledby={title}>
      <div className="pairing-head">
        <Bot size={16} aria-hidden />
        <strong id={title}>An app wants to use your AI models</strong>
      </div>
      <div className="pairing-body">
        <span className="pairing-who">
          From <b>{askingWho(ask.from)}</b>
        </span>
        <span>It calls itself “{name}”.{ask.purpose ? ' In its own words:' : ''}</span>
        {ask.purpose && <q className="ask-words">{quoted(ask.purpose)}</q>}
        <span>
          It can put questions to your AI models{ask.agents.some((a) => isPictures(a.wants.work)) && ' and have them make pictures'}, and OAIY sends each to one. It reaches nothing else of OAIY: no files,
          phone, tools or settings.
        </span>
        {ask.resumes && (
          <span>
            It goes on with what it began on {new Date(ask.resumes.openedAtMs).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}, which has cost {dollars(ask.resumes.spentUsd)} so far.
          </span>
        )}
        <span className="pairing-code">
          Confirm the code matches: <code>{ask.code}</code>
        </span>
      </div>

      <ul className="ask-agents" aria-label="Its agents, and who answers each">
        {given.map(({ agent, work, local, order, options, ways, option }) => (
          <li key={agent.id}>
            <label className="form-row">
              <span>{quoted(agent.label) || agent.id}</span>
              <select value={picked[agent.id] ?? ''} disabled={busy} onChange={(e) => setPicked((p) => ({ ...p, [agent.id]: e.target.value }))}>
                <option value="">OAIY chooses</option>
                {picked[agent.id] && !option && <option value={picked[agent.id]}>Not there any more</option>}
                {options.map((o) => (
                  <option key={o.key} value={o.key}>
                    Always {o.model} · {o.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="form-hint">
              {option
                ? placeWords(option.destination)
                : `${workName(work)}: ${ways.length ? ways.map((w) => wayName(w, forWork(choices, work))).join(', then ') : order.length ? 'nothing in OAIY’s order that may answer it' : 'reading OAIY’s order…'}.`}
              {local && ' It asked to stay on this computer.'}
            </p>
          </li>
        ))}
      </ul>

      {companies.length > 0 && (
        <label className="form-row form-row-inline ask-cloud">
          <input type="checkbox" checked={cloud} disabled={busy} onChange={(e) => setCloud(e.target.checked)} />
          <span>OAIY may also send its questions to a company, over the internet: {companies.join(', ')}</span>
        </label>
      )}

      {paid.map((p) => {
        const price = priceNow(p);
        return price ? (
          <p key={p.id} className="form-hint">
            {p.option.model}: {priceWords(price)} You can change this under Connections, Orchestration.
          </p>
        ) : (
          <PriceFields key={p.id} title={`What ${p.option.model} costs (${p.option.name})`} draft={draft} id={p.id} pictures={isPictures(p.work)} disabled={busy} />
        );
      })}

      <div className="ask-limits">
        {costs && (
          <label className="form-row form-row-inline">
            <span>Spend at most $</span>
            <input inputMode="decimal" size={7} value={ceiling} disabled={busy} onChange={(e) => setCeiling(e.target.value)} />
          </label>
        )}
        <label className="form-row form-row-inline">
          <span>For</span>
          <select value={hours} disabled={busy} onChange={(e) => setHours(Number(e.target.value))}>
            {[...new Set([...HOURS, ask.hours])].sort((a, b) => a - b).map((h) => (
              <option key={h} value={h}>
                {h === 1 ? '1 hour' : `${h} hours`}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="pairing-actions">
        <button className="btn btn-primary" disabled={busy || moving || missing !== null} onClick={() => void approve()}>
          <Check size={14} /> Approve
        </button>
        <button className="btn btn-ghost" disabled={busy || moving} onClick={() => void answer(() => orchestration.deny(ask.id), `${name} was turned away`)}>
          <X size={14} /> Deny
        </button>
        {missing && <span className="form-hint">{missing}</span>}
      </div>
    </div>
  );
}
