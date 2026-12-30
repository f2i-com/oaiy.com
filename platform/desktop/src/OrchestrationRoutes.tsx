import { useState } from 'react';
import { ArrowUp, FlaskConical, Plus, Waypoints, X } from 'lucide-react';
import { orchestration, type AgentWork, type ModelRate, type ModelWay } from './api';
import OrchestrationAdd from './OrchestrationAdd';
import type { Orchestrating } from './OrchestrationPanel';
import { PriceFields, usePriceDraft } from './PriceFields';
import { ENGINE, WORK, canShare, follows, forWork, isOaiy, isPictures, keyOf, placeName, priceOf, priceWords, wayName, workName } from './orchestrationWords';

/** Which model does which work: the order OAIY goes by, and what each model costs. */

type Props = Orchestrating & {
  /** Read everything again: a provider was set up here. */
  refresh: () => Promise<void>;
  onOpenNetwork: () => void;
  /** Try this kind of work. */
  onTest: (work: AgentWork) => void;
};

const GROUPS = [
  { name: 'Questions', kinds: WORK.filter((w) => !isPictures(w.id)) },
  { name: 'Pictures', kinds: WORK.filter((w) => isPictures(w.id)) },
];

export default function OrchestrationRoutes(props: Props) {
  const [adding, setAdding] = useState<AgentWork | null>(null);
  return (
    <section className="service-section">
      <h3 className="section-title">
        <Waypoints size={17} aria-hidden />
        Which model does what
      </h3>
      <p className="form-hint">
        An app says what kind of work it has, never which model. OAIY sends each job to the first model here that can take it, and to the next when that
        one is off, busy with a call, or over the app’s limit. Changes count from the next job on.
      </p>
      {GROUPS.map((group) => (
        <div key={group.name} className="route-group">
          <h4>{group.name}</h4>
          <ul className="route-list">
            {group.kinds.map((kind) => (
              <Route key={kind.id} {...props} kind={kind} adding={adding === kind.id} setAdding={setAdding} />
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}

function Route({ all, busy, act, refresh, onOpenNetwork, onTest, kind, adding, setAdding }: Props & { kind: (typeof WORK)[number]; adding: boolean; setAdding: (work: AgentWork | null) => void }) {
  const { id, name, what } = kind;
  const choices = forWork(all.choices ?? [], id);
  const route = all.routes.find((r) => r.work === id);
  const ways = route?.models ?? [];
  const waits = route?.waits ?? false;
  const other = follows(id);
  const following = other !== null && !route?.own;
  const save = (models: ModelWay[], waiting: boolean, done: string) => act(() => orchestration.setRoute(id, models.map(({ provider, model }) => ({ provider, model })), waiting), done);

  return (
    <li className={following ? 'route is-following' : 'route'} aria-label={name}>
      <div className="route-head">
        <span>
          <strong>{name}</strong>
          <small>
            {what}
            {following && ` Goes to the same models as ${workName(other).toLowerCase()}.`}
          </small>
        </span>
        <span className="banner-actions">
          <button className="btn-tiny" aria-label={`Test ${name.toLowerCase()}`} onClick={() => onTest(id)}>
            <FlaskConical size={12} aria-hidden /> Test
          </button>
          {!adding && (
            <button className="btn-tiny" disabled={busy} onClick={() => setAdding(id)}>
              <Plus size={12} aria-hidden /> {following ? 'Give it models of its own' : 'Add a model'}
            </button>
          )}
        </span>
      </div>
      {!following && (
        <ol className="route-ways">
          {ways.map((way, i) => (
            <Way
              key={keyOf(way)}
              way={way}
              work={id}
              all={{ ...all, choices }}
              busy={busy}
              act={act}
              place={i}
              onUp={i > 0 ? () => void save([...ways.slice(0, i - 1), way, ways[i - 1], ...ways.slice(i + 1)], waits, `${wayName(way, choices)} moved up`) : undefined}
              onRemove={other || ways.length > 1 ? () => void save(ways.filter((_, at) => at !== i), waits, `${wayName(way, choices)} taken out of ${name.toLowerCase()}`) : undefined}
            />
          ))}
        </ol>
      )}
      {!following && canShare(ways, all.prices, id) && (
        <label className="route-share">
          <input
            type="checkbox"
            checked={!waits}
            disabled={busy}
            onChange={(e) => void save(ways, !e.target.checked, e.target.checked ? `${name} is shared out` : `${name} waits for its first model`)}
          />
          <span>Share it out: while one of your computers is busy with a job, the next free one takes the next</span>
        </label>
      )}
      {adding && (
        <OrchestrationAdd
          work={id}
          taken={following ? [] : ways}
          all={{ ...all, choices }}
          busy={busy}
          refresh={refresh}
          onCancel={() => setAdding(null)}
          onOpenNetwork={onOpenNetwork}
          onAdd={async (way, price) => {
            const added = await act(async () => {
              if (price) await orchestration.setPrice(way.provider, way.model, price);
              await orchestration.setRoute(id, [...(following ? [] : ways), way].map(({ provider, model }) => ({ provider, model })), !following && waits);
            }, `${wayName(way, choices)} added to ${name.toLowerCase()}`);
            if (added) setAdding(null);
          }}
        />
      )}
    </li>
  );
}

function Way({ way, work, all, busy, act, place, onUp, onRemove }: Orchestrating & { way: ModelWay; work: AgentWork; place: number; onUp?: () => void; onRemove?: () => void }) {
  const [pricing, setPricing] = useState(false);
  const choices = all.choices ?? [];
  const name = wayName(way, choices);
  // (what the desktop says of a provider is said for the model it was set up with, and is true of its others too)
  const choice = choices.find((c) => c.provider === way.provider);
  const price = priceOf(all.prices, way.provider, way.model, work);
  const off = choice ? !choice.available : choices.length > 0;
  const kind = work === 'edit' ? 'model for changing pictures' : work === 'picture' ? 'picture model' : 'model';
  return (
    <li>
      <span className="route-place" aria-hidden>
        {place + 1}
      </span>
      <span className="route-model">
        <strong>{name}</strong> <span className="pairing-product">{way.providerName}</span>
        <small className="link-line">
          {placeName(way.destination)}. {isOaiy(way.provider) ? `Costs nothing. Whichever ${kind} ${way.provider === ENGINE ? 'your' : 'its'} engine has is used.` : price ? priceWords(price) : 'Its price is not known, so it is passed over.'}
        </small>
        {off && <small className="link-line is-off">Passed over now: {choice?.why || `${way.providerName} is not set up any more`}.</small>}
        {pricing && <ChangePrice way={way} work={work} price={price} busy={busy} act={act} onDone={() => setPricing(false)} />}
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

function ChangePrice({ way, work, price, busy, act, onDone }: { way: ModelWay; work: AgentWork; price?: ModelRate; busy: boolean; act: Orchestrating['act']; onDone: () => void }) {
  const draft = usePriceDraft(price ? { price } : {});
  const typed = draft.read('price', isPictures(work));
  return (
    <>
      <PriceFields title={`What ${way.model} costs (${way.providerName})`} draft={draft} id="price" pictures={isPictures(work)} disabled={busy} />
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
