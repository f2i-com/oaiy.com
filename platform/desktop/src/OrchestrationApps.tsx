import { useCallback, useState } from 'react';
import { Bot } from 'lucide-react';
import { orchestration, type ModelPrice, type OrchestrationOverview, type OrchestrationSession } from './api';
import { ask } from './ask';
import LoadError from './LoadError';
import { PriceFields, usePriceDraft } from './PriceFields';
import { askingWho, dollars, placeWords, priceWords } from './orchestrationWords';
import { shownName } from './pairingWords';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';

/**
 * On Connections: the apps that may ask the AI models now, what each has spent of its limit, the calls whose charge nobody
 * could confirm, and what each provider's model costs. Letting one in is `OrchestrationPrompt`'s.
 */

const POLL_MS = 3000;
/** How many of the sessions that are over are shown, the newest first. */
const ENDED_SHOWN = 5;

const nameOf = (s: OrchestrationSession) => shownName(s.app.name) || s.app.id;
const day = (ms: number) => new Date(ms).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });

export default function OrchestrationApps() {
  const toast = useToast();
  const [all, setAll] = useState<OrchestrationOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setAll(await orchestration.overview());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useVisiblePoll(() => void refresh(), POLL_MS);

  const act = async (what: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await what();
      toast.push({ kind: 'success', title: done });
    } catch (e) {
      toast.push({ kind: 'error', title: 'That did not work', body: e instanceof Error ? e.message : String(e) });
    }
    await refresh();
    setBusy(false);
  };
  const end = async (s: OrchestrationSession) => {
    if (await ask(`Stop “${nameOf(s)}” from using your AI models? What it is asking now is stopped, and it will have to ask you again.`)) {
      await act(() => orchestration.end(s.id), `“${nameOf(s)}” was stopped`);
    }
  };

  const live = all?.sessions.filter((s) => s.live) ?? [];
  const ended = all?.sessions.filter((s) => !s.live) ?? [];
  const uncertain = (all?.sessions ?? []).flatMap((s) => s.uncertain.map((u) => ({ ...u, app: nameOf(s) })));
  return (
    <section className="service-section orchestration-apps">
      <div className="section-title-row">
        <h3 className="section-title"><Bot size={17} aria-hidden />Apps using your AI models</h3>
        {live.length > 0 && <span className="section-count">{live.length} now</span>}
      </div>
      {error && !all ? (
        <LoadError error={error} onRetry={refresh} />
      ) : !all ? (
        <p className="form-hint">Reading the apps…</p>
      ) : live.length === 0 ? (
        <p className="form-hint">
          None now. An app that wants to ask your models appears here first, and you choose the model for each of its agents and the most it may spend.
        </p>
      ) : (
        <ul className="pairing-list">
          {live.map((s) => (
            <li key={s.id}>
              <span>
                <strong className="pairing-from">{askingWho(s.from)}</strong> <span className="pairing-product">calls itself “{nameOf(s)}”</span>
                {s.agents.map((a) => (
                  <small key={a.agent} className="link-line">
                    {shownName(a.label) || a.agent}: {a.model}. {placeWords(a.destination)}
                  </small>
                ))}
                <small className="link-line">
                  {s.ceilingUsd > 0 ? `${dollars(s.spentUsd)} of ${dollars(s.ceilingUsd)} spent${s.heldUsd > 0 ? `, ${dollars(s.heldUsd)} held for calls not settled yet` : ''}. ` : ''}
                  Until {day(s.expiresAtMs)}.
                </small>
              </span>
              <button className="btn-tiny btn-danger" disabled={busy} aria-label={`Stop “${nameOf(s)}” from using your AI models`} onClick={() => void end(s)}>
                Stop
              </button>
            </li>
          ))}
        </ul>
      )}

      {uncertain.length > 0 && (
        <>
          <p className="form-hint">
            These calls were sent and OAIY never learned what they cost: the answer was lost, came too late, or did not say. The most each can have cost
            stays counted against the app’s limit until you have looked at the provider’s own usage page.
          </p>
          <ul className="pairing-list" aria-label="Calls with an unconfirmed charge">
            {uncertain.map((u) => (
              <li key={`${u.runId} ${u.requestId}`}>
                <span>
                  “{u.app}”, {u.requestId}: up to {dollars(u.heldUsd)}
                </span>
                <span className="banner-actions">
                  <button className="btn-tiny" disabled={busy} onClick={() => void act(() => orchestration.settle(u.runId, u.requestId, true), 'Counted as charged')}>
                    It was charged
                  </button>
                  <button className="btn-tiny" disabled={busy} onClick={() => void act(() => orchestration.settle(u.runId, u.requestId, false), 'Counted as not charged')}>
                    It was not
                  </button>
                </span>
              </li>
            ))}
          </ul>
        </>
      )}

      {(all?.prices.length ?? 0) > 0 && (
        <details className="setup-more">
          <summary>What your models cost</summary>
          <ul className="pairing-list">
            {all!.prices.map((p) => (
              <Price key={`${p.provider} ${p.model}`} price={p} busy={busy} act={act} />
            ))}
          </ul>
        </details>
      )}
      {ended.length > 0 && (
        <details className="setup-more">
          <summary>Earlier</summary>
          <ul className="pairing-list">
            {ended.slice(0, ENDED_SHOWN).map((s) => (
              <li key={s.id}>
                <span>
                  “{nameOf(s)}”, from {askingWho(s.from)}
                  <small className="link-line">
                    {day(s.createdAtMs)}. Spent {dollars(s.spentUsd)} in {s.runs.length === 1 ? '1 run' : `${s.runs.length} runs`}.
                  </small>
                </span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}

function Price({ price, busy, act }: { price: ModelPrice; busy: boolean; act: (what: () => Promise<unknown>, done: string) => Promise<void> }) {
  const [editing, setEditing] = useState(false);
  const draft = usePriceDraft();
  const typed = draft.read('price');
  if (editing) {
    return (
      <li>
        <span>
          <PriceFields title={`What ${price.model} costs (${price.provider})`} draft={draft} id="price" disabled={busy} />
        </span>
        <span className="banner-actions">
          <button className="btn-tiny" disabled={busy || !typed} onClick={() => void act(() => orchestration.setPrice(price.provider, price.model, typed), 'The price was changed').then(() => setEditing(false))}>
            Save
          </button>
          <button className="btn-tiny" disabled={busy} onClick={() => setEditing(false)}>
            Cancel
          </button>
        </span>
      </li>
    );
  }
  return (
    <li>
      <span>
        {price.model} ({price.provider})<small className="link-line">{priceWords(price)} Set on {day(price.setAtMs)}.</small>
      </span>
      <button className="btn-tiny" disabled={busy} aria-label={`Change what ${price.model} costs`} onClick={() => setEditing(true)}>
        Change
      </button>
    </li>
  );
}
