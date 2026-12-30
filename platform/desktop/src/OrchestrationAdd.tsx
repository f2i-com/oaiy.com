import { useEffect, useState } from 'react';
import { Loader2, Plug } from 'lucide-react';
import { aiProviders, type AgentWork, type ModelRate, type ModelWay } from './api';
import type { Orchestrating } from './OrchestrationPanel';
import { PriceFields, usePriceDraft } from './PriceFields';
import { ENGINE, isOaiy, isPictures, keyOf, modelOptions, placeName, priceOf } from './orchestrationWords';
import { ANOTHER_SERVER, PROVIDER_PRESETS, connectProvider, notReady, savedAs, type ProviderPreset } from './providerSetup';
import { errorText } from './SetupParts';

/**
 * One more model for a kind of work: OAIY's engine, that of another computer with OAIY, or a provider's. A provider that is
 * not set up yet is set up here, with its key, and is one of the AI providers from then on.
 */

const NEW = 'new:';
/** Another computer with OAIY, before one is paired. */
const PAIR = 'pair';

/** A name that says the model makes pictures: a company's list has all its models in one. */
const PICTURE_MODEL = /image|picture|paint/i;

type Props = Pick<Orchestrating, 'all' | 'busy'> & {
  /** The work it is to do; `all.choices` say how each stands for it. */
  work: AgentWork;
  refresh: () => Promise<void>;
  /** The models the order has already. */
  taken: ModelWay[];
  onAdd: (way: ModelWay, price: ModelRate | null) => Promise<void>;
  onCancel: () => void;
  onOpenNetwork: () => void;
};

export default function OrchestrationAdd({ work, taken, all, busy, refresh, onAdd, onCancel, onOpenNetwork }: Props) {
  const choices = all.choices ?? [];
  const options = modelOptions(choices);
  // (a provider that was set up without a model of its own is one to choose from all the same)
  const providers = choices.filter((c) => !isOaiy(c.provider));
  const [from, setFrom] = useState('');
  const [model, setModel] = useState('');
  /** The models a provider lists, or that it gave no list. */
  const [listed, setListed] = useState<{ of: string; models: string[] | null } | null>(null);
  const draft = usePriceDraft();

  const chosen = choices.find((c) => c.provider === from);
  const preset = from.startsWith(NEW) ? PROVIDER_PRESETS.find((p) => NEW + p.id === from) : undefined;
  const pictures = isPictures(work);
  const presets = PROVIDER_PRESETS.filter((p) => (p.id === ANOTHER_SERVER || !providers.some((c) => c.provider === p.id)) && !(pictures && p.protocol === 'anthropic'));
  const way: ModelWay | null = chosen ? { provider: from, providerName: chosen.name, model: isOaiy(from) ? '' : model.trim(), destination: chosen.destination } : null;
  const key = way ? keyOf(way) : '';
  const priced = !way || isOaiy(from) || Boolean(priceOf(all.prices, from, way.model, work));
  const typed = priced ? null : draft.read(key, pictures);
  const twice = taken.some((w) => keyOf(w) === key);
  const ready = way && (isOaiy(from) || way.model) && !twice && (priced || typed);

  const asks = chosen && !isOaiy(from) && listed?.of !== from ? from : null;
  useEffect(() => {
    if (!asks) return;
    let over = false;
    aiProviders.models(asks).then(
      (models) => { if (!over) setListed({ of: asks, models }); },
      () => { if (!over) setListed({ of: asks, models: null }); },
    );
    return () => { over = true; };
  }, [asks]);

  const choose = (next: string) => {
    setFrom(next);
    setModel(isOaiy(next) ? '' : (choices.find((c) => c.provider === next)?.model ?? ''));
  };
  const option = (c: { provider: string; name: string; destination: ModelWay['destination']; available: boolean }) => (
    <option key={c.provider} value={c.provider}>
      {c.name} · {placeName(c.destination)}
      {c.available ? '' : ' (not ready now)'}
    </option>
  );
  const paired = options.some((o) => isOaiy(o.provider) && o.provider !== ENGINE);
  // (those that make pictures come first where one is to be chosen)
  const models = listed?.of === from ? [...(listed.models ?? [])].sort((a, b) => (pictures ? Number(PICTURE_MODEL.test(b)) - Number(PICTURE_MODEL.test(a)) : 0)) : null;

  return (
    <div className="route-add">
      <label className="form-row">
        <span>From</span>
        <select value={from} disabled={busy} onChange={(e) => choose(e.target.value)}>
          <option value="">Choose</option>
          <optgroup label="OAIY">
            {options.filter((o) => isOaiy(o.provider)).map(option)}
            {!paired && <option value={PAIR}>Another computer with OAIY…</option>}
          </optgroup>
          {providers.length > 0 && <optgroup label="Your AI providers">{providers.map(option)}</optgroup>}
          <optgroup label="Set up a new one">
            {presets.map((p) => (
              <option key={p.id} value={NEW + p.id}>
                {p.name}…
              </option>
            ))}
          </optgroup>
        </select>
      </label>

      {from === PAIR && (
        <>
          <p className="form-hint">
            Its models can answer for this computer once the two are paired. On that computer, open Setup → Networking and switch on Lend this computer. Then
            pair it here.
          </p>
          <span className="banner-actions">
            <button type="button" className="btn-tiny btn-primary" onClick={onOpenNetwork}>
              Open Networking
            </button>
            <button type="button" className="btn-tiny" onClick={onCancel}>
              Cancel
            </button>
          </span>
        </>
      )}

      {preset && (
        <NewProvider
          key={preset.id}
          preset={preset}
          busy={busy}
          onCancel={onCancel}
          onConnected={async (id, given) => {
            setListed({ of: id, models: given });
            await refresh();
            setFrom(id);
            setModel(given.length === 1 && !pictures ? given[0] : '');
          }}
        />
      )}

      {from !== PAIR && !preset && (
        <form
          className="route-add-model"
          onSubmit={(e) => {
            e.preventDefault();
            if (ready) void onAdd(way, typed);
          }}
        >
          {way && isOaiy(from) && (
            <p className="form-hint">
              {from === ENGINE
                ? `Whichever model your engine has for this when a job comes${chosen?.model ? `, now ${chosen.model}` : ''}. You choose it under Engines.`
                : `Whichever model ${way.providerName} has for this when a job comes${chosen?.model ? `, now ${chosen.model}` : ''}. It is chosen on that computer.`}
            </p>
          )}
          {way && chosen && !chosen.available && <p className="form-hint">Not ready now: {chosen.why}.</p>}
          {way && !isOaiy(from) && (
            <label className="form-row">
              <span>Model</span>
              <input value={model} list="route-add-models" placeholder={models?.length ? `Type to find one of ${models.length}` : ''} disabled={busy} spellCheck={false} autoComplete="off" onChange={(e) => setModel(e.target.value)} />
              <datalist id="route-add-models">
                {(models ?? []).map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>
              {models?.length === 0 && <small className="form-hint">{way.providerName} gives no list of its models now, so type the exact name.</small>}
              {Boolean(!pictures && models?.length && way.model && !models.includes(way.model)) && <small className="form-hint">{way.providerName} does not list this one.</small>}
            </label>
          )}
          {way?.model && !priced && <PriceFields title={`What ${way.model} costs (${way.providerName})`} draft={draft} id={key} pictures={pictures} disabled={busy} />}
          <span className="banner-actions">
            <button type="submit" className="btn-tiny btn-primary" disabled={busy || !ready}>
              Add
            </button>
            <button type="button" className="btn-tiny" disabled={busy} onClick={onCancel}>
              Cancel
            </button>
            {twice && <span className="form-hint">It is in this order already.</span>}
          </span>
        </form>
      )}
    </div>
  );
}

/** A provider's address and key, saved once it answers with them. */
function NewProvider({ preset, busy, onConnected, onCancel }: { preset: ProviderPreset; busy: boolean; onConnected: (id: string, models: string[]) => Promise<void>; onCancel: () => void }) {
  const [url, setUrl] = useState(preset.baseUrl);
  const [key, setKey] = useState('');
  const [connecting, setConnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const off = busy || connecting;

  const connect = async () => {
    const missing = notReady(preset, url.trim(), key.trim());
    setError(missing);
    if (missing) return;
    setConnecting(true);
    try {
      const { providers } = await aiProviders.list();
      const { id, name } = savedAs(preset, url.trim(), providers);
      const models = await connectProvider({ id, name, url: url.trim(), key: key.trim(), protocol: preset.protocol }, providers);
      await onConnected(id, models ?? []);
    } catch (e) {
      setError(errorText(e));
      setConnecting(false);
    }
  };

  return (
    <form
      className="route-add-model"
      onSubmit={(e) => {
        e.preventDefault();
        void connect();
      }}
    >
      <p className="form-hint">{preset.help}</p>
      {/* (a company's address is known: it is asked for only where there is one to type) */}
      {preset.key !== 'required' && (
        <label className="form-row">
          <span>Address</span>
          <input className="is-mono" placeholder="http://localhost:8000/v1" value={url} disabled={off} spellCheck={false} onChange={(e) => setUrl(e.target.value)} />
        </label>
      )}
      {preset.key !== 'none' && (
        <label className="form-row">
          <span>API key{preset.key === 'optional' ? ' (if the server asks for one)' : ''}</span>
          <input type="password" className="is-mono" autoComplete="off" value={key} disabled={off} onChange={(e) => setKey(e.target.value)} />
        </label>
      )}
      <span className="banner-actions">
        <button type="submit" className="btn-tiny btn-primary" disabled={off}>
          {connecting ? <Loader2 size={12} className="spin" aria-hidden /> : <Plug size={12} aria-hidden />} Connect
        </button>
        <button type="button" className="btn-tiny" disabled={off} onClick={onCancel}>
          Cancel
        </button>
        {preset.key !== 'none' && <span className="form-hint">The key is kept on this computer, and no app sees it.</span>}
      </span>
      {error && (
        <p className="card-reason" role="alert">
          {error}
        </p>
      )}
    </form>
  );
}
