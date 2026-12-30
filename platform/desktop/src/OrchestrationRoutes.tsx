import { useState } from 'react';
import { ArrowUp, Plus, Waypoints, X } from 'lucide-react';
import { orchestration, type AgentWork, type ModelPrice, type ModelWay } from './api';
import OrchestrationAdd from './OrchestrationAdd';
import type { Orchestrating } from './OrchestrationPanel';
import { PriceFields, usePriceDraft } from './PriceFields';
import { ENGINE, WORK, canShare, isOaiy, keyOf, placeName, priceOf, priceWords, wayName } from './orchestrationWords';

/** Which model does which work: the order OAIY goes by, and what each model costs. */

type Props = Orchestrating & {
  /** Read everything again: a provider was set up here. */
  refresh: () => Promise<void>;
  onOpenNetwork: () => void;
};

export default function OrchestrationRoutes({ all, busy, act, refresh, onOpenNetwork }: Props) {
  const [adding, setAdding] = useState<AgentWork | null>(null);
  const save = (work: AgentWork, ways: { provider: string; model: string }[], waits: boolean, done: string) =>
    act(() => orchestration.setRoute(work, ways.map(({ provider, model }) => ({ provider, model })), waits), done);

  return (
    <section className="service-section">
      <h3 className="section-title">
        <Waypoints size={17} aria-hidden />
        Which model does what
      </h3>
      <p className="form-hint">
        An app says what kind of work it has, never which model. OAIY sends each question to the first model here that can take it, and to the next when that
        one is off, busy with a call, or over the app’s limit. Changes count from the next question on.
      </p>
      <ul className="route-list">
        {WORK.map(({ id, name, what }) => {
          const route = all.routes.find((r) => r.work === id);
          const ways = route?.models ?? [];
          const waits = route?.waits ?? false;
          const follows = id !== 'everyday' && !route?.own;
          return (
            <li key={id} className="route" aria-label={name}>
              <div className="route-head">
                <strong>{name}</strong>
                <small>{what}</small>
              </div>
              {follows ? (
                <p className="form-hint">Goes to the same models as everyday work.</p>
              ) : (
                <ol className="route-ways">
                  {ways.map((way, i) => (
                    <Way
                      key={keyOf(way)}
                      way={way}
                      all={all}
                      busy={busy}
                      act={act}
                      place={i}
                      onUp={i > 0 ? () => void save(id, [...ways.slice(0, i - 1), way, ways[i - 1], ...ways.slice(i + 1)], waits, `${wayName(way, all.choices ?? [])} moved up`) : undefined}
                      onRemove={
                        id !== 'everyday' || ways.length > 1 ? () => void save(id, ways.filter((_, at) => at !== i), waits, `${wayName(way, all.choices ?? [])} taken out of ${name.toLowerCase()}`) : undefined
                      }
                    />
                  ))}
                </ol>
              )}
              {!follows && canShare(ways, all.prices) && (
                <label className="route-share">
                  <input
                    type="checkbox"
                    checked={!waits}
                    disabled={busy}
                    onChange={(e) => void save(id, ways, !e.target.checked, e.target.checked ? `${name} is shared out` : `${name} waits for its first model`)}
                  />
                  <span>
                    Share it out: while one of your computers is answering, the next free one takes the question
                  </span>
                </label>
              )}
              {adding === id ? (
                <OrchestrationAdd
                  taken={follows ? [] : ways}
                  all={all}
                  busy={busy}
                  refresh={refresh}
                  onCancel={() => setAdding(null)}
                  onOpenNetwork={onOpenNetwork}
                  onAdd={async (way, price) => {
                    const added = await act(async () => {
                      if (price) await orchestration.setPrice(way.provider, way.model, price);
                      await orchestration.setRoute(id, [...(follows ? [] : ways), way].map(({ provider, model }) => ({ provider, model })), !follows && waits);
                    }, `${wayName(way, all.choices ?? [])} added to ${name.toLowerCase()}`);
                    if (added) setAdding(null);
                  }}
                />
              ) : (
                <button className="btn-tiny" disabled={busy} onClick={() => setAdding(id)}>
                  <Plus size={12} aria-hidden /> {follows ? 'Give it models of its own' : 'Add a model'}
                </button>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function Way({ way, all, busy, act, place, onUp, onRemove }: Orchestrating & { way: ModelWay; place: number; onUp?: () => void; onRemove?: () => void }) {
  const [pricing, setPricing] = useState(false);
  const choices = all.choices ?? [];
  const name = wayName(way, choices);
  // (what the desktop says of a provider is said for the model it was set up with, and is true of its others too)
  const choice = choices.find((c) => c.provider === way.provider);
  const price = priceOf(all.prices, way.provider, way.model);
  const off = choice ? !choice.available : choices.length > 0;
  return (
    <li>
      <span className="route-place" aria-hidden>
        {place + 1}
      </span>
      <span className="route-model">
        <strong>{name}</strong> <span className="pairing-product">{way.providerName}</span>
        <small className="link-line">
          {placeName(way.destination)}. {isOaiy(way.provider) ? `Costs nothing. Whichever model ${way.provider === ENGINE ? 'your' : 'its'} engine has is used.` : price ? priceWords(price) : 'Its price is not known, so it is passed over.'}
        </small>
        {off && <small className="link-line is-off">Passed over now: {choice?.why || `${way.providerName} is not set up any more`}.</small>}
        {pricing && <ChangePrice way={way} price={price} busy={busy} act={act} onDone={() => setPricing(false)} />}
      </span>
      <span className="banner-actions">
        {!isOaiy(way.provider) && !pricing && (
          <button className="btn-tiny" disabled={busy} aria-label={`Change what ${name} costs`} onClick={() => setPricing(true)}>
            Price
          </button>
        )}
        {onUp && (
          <button className="btn-tiny btn-icon-tiny" disabled={busy} aria-label={`Ask ${name} earlier`} title="Ask it earlier" onClick={onUp}>
            <ArrowUp size={12} aria-hidden />
          </button>
        )}
        {onRemove && (
          <button className="btn-tiny btn-icon-tiny" disabled={busy} aria-label={`Take ${name} out`} title="Take it out" onClick={onRemove}>
            <X size={12} aria-hidden />
          </button>
        )}
      </span>
    </li>
  );
}

function ChangePrice({ way, price, busy, act, onDone }: { way: ModelWay; price?: ModelPrice; busy: boolean; act: Orchestrating['act']; onDone: () => void }) {
  const draft = usePriceDraft(price ? { price } : {});
  const typed = draft.read('price');
  return (
    <>
      <PriceFields title={`What ${way.model} costs (${way.providerName})`} draft={draft} id="price" disabled={busy} />
      <span className="banner-actions">
        <button className="btn-tiny" disabled={busy || !typed} onClick={() => void act(() => orchestration.setPrice(way.provider, way.model, typed), 'The price was changed').then((did) => did && onDone())}>
          Save
        </button>
        <button className="btn-tiny" disabled={busy} onClick={onDone}>
          Cancel
        </button>
      </span>
    </>
  );
}
