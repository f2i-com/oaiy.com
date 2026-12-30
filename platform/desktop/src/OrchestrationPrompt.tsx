import { useCallback, useEffect, useState } from 'react';
import { Bot, Check, X } from 'lucide-react';
import { orchestration, type ModelChoice, type ModelPrice, type OrchestrationAsk } from './api';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';
import { PriceFields, usePriceDraft } from './PriceFields';
import { askedFor, askingWho, dollars, firstChoice, mayHave, modelOptions, placeWords, priceOf, priceWords, quoted, type ModelOption } from './orchestrationWords';

/**
 * An app wants to put questions to AI models through OAIY. Nothing reaches a model before the person answers here: which
 * model each of the app's agents gets, where what it is told then goes, what that costs at most, and for how long.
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

  const refresh = useCallback(async () => {
    try {
      const all = await orchestration.overview();
      setAsks(all.requests ?? []);
      setChoices(all.choices ?? []);
      setPrices(all.prices ?? []);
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
        <Asking key={ask.id} ask={ask} choices={choices} prices={prices} moving={still !== shown} onAnswered={refresh} />
      ))}
    </div>
  );
}

function Asking({ ask, choices, prices, moving, onAnswered }: { ask: OrchestrationAsk; choices: ModelChoice[]; prices: ModelPrice[]; moving: boolean; onAnswered: () => Promise<void> }) {
  const toast = useToast();
  const [picked, setPicked] = useState<Record<string, string>>({});
  const [ceiling, setCeiling] = useState(ask.budgetUsd ? String(ask.budgetUsd) : '');
  const [hours, setHours] = useState(ask.hours);
  const [busy, setBusy] = useState(false);
  const draft = usePriceDraft();

  const options = modelOptions(choices, ask);
  // The model offered first is taken down as it is shown: what the list holds may change while the person reads (another
  // model chosen in Engines), and what they approve is what they read. One that is gone since is theirs to choose again.
  useEffect(() => {
    const offered = ask.agents.filter((a) => picked[a.id] === undefined).map((a) => [a.id, firstChoice(a, options)] as const).filter(([, key]) => key);
    if (offered.length) setPicked((p) => ({ ...Object.fromEntries(offered), ...p }));
  });
  const given = ask.agents.map((agent) => ({ agent, option: options.find((o) => o.key === picked[agent.id]) }));
  // Every model beside the engine's needs a price before it may be asked, each once however many agents have it.
  const paid = given.reduce<ModelOption[]>((all, { option }) => (option && option.destination.kind !== 'engine' && !all.some((o) => o.key === option.key) ? [...all, option] : all), []);
  const unpriced = paid.filter((o) => !priceOf(prices, o.provider, o.model));
  const costs = paid.some((o) => {
    const price = priceOf(prices, o.provider, o.model) ?? draft.read(o.key);
    return !price || price.inputUsd > 0 || price.outputUsd > 0;
  });
  const most = Number(ceiling);
  const missing = given.some(({ option }) => !option)
    ? 'Choose a model for each agent.'
    : unpriced.some((o) => !draft.read(o.key))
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
      for (const o of unpriced) await orchestration.setPrice(o.provider, o.model, draft.read(o.key));
      await orchestration.approve(ask.id, {
        agents: Object.fromEntries(given.map(({ agent, option }) => [agent.id, { provider: option!.provider, model: option!.model }])),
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
        <span>It can put questions to the models you choose here, and reaches nothing else of OAIY: no files, phone, tools or settings.</span>
        {ask.resumes && (
          <span>
            It goes on with what it began on {new Date(ask.resumes.openedAtMs).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}, which has cost {dollars(ask.resumes.spentUsd)} so far.
          </span>
        )}
        <span className="pairing-code">
          Confirm the code matches: <code>{ask.code}</code>
        </span>
      </div>

      <ul className="ask-agents" aria-label="Its agents, and the model each gets">
        {given.map(({ agent, option }) => {
          const other = askedFor(agent, option);
          return (
            <li key={agent.id}>
              <label className="form-row">
                <span>{quoted(agent.label) || agent.id}</span>
                <select value={option?.key ?? ''} disabled={busy} onChange={(e) => setPicked((p) => ({ ...p, [agent.id]: e.target.value }))}>
                  {!option && <option value="">Choose a model</option>}
                  {options.filter((o) => mayHave(agent, o)).map((o) => (
                    <option key={o.key} value={o.key}>
                      {o.model} · {o.name}
                    </option>
                  ))}
                </select>
              </label>
              <p className="form-hint">
                {option ? placeWords(option.destination) : agent.wants.where === 'local' ? 'It asks to stay on this computer, and no model here is ready: choose one in Engines.' : 'No model on this computer is ready. Choose one that is, or start one in Engines.'}
                {other && <> {other}</>}
              </p>
            </li>
          );
        })}
      </ul>

      {paid.map((o) => {
        const price = priceOf(prices, o.provider, o.model);
        return price ? (
          <p key={o.key} className="form-hint">
            {o.model}: {priceWords(price)} You can change this on Connections.
          </p>
        ) : (
          <PriceFields key={o.key} title={`What ${o.model} costs (${o.name})`} draft={draft} id={o.key} disabled={busy} />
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
