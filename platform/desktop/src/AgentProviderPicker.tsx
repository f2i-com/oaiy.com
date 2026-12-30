import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, Plug, RotateCcw } from 'lucide-react';
import { aiProviders, type AiProviderPublic } from './api';
import { errorText } from './SetupParts';
import { ANOTHER_SERVER, PROVIDER_PRESETS, connectProvider, didNotAnswer, looksLocal, notReady, sameServer, savedAs } from './providerSetup';

/**
 * An AI provider for the Agent to think with: one already set up in AI
 * providers, or one added here from a preset (LM Studio, Ollama, OpenAI, OpenRouter,
 * Google AI Studio, or any OpenAI-compatible server), and a model
 * from the list it gives. The setup wizard and Settings → Agent both use it.
 *
 * The Agent works with tool calls, which the desktop relays to OpenAI-
 * compatible providers only, so an Anthropic provider is not offered. Keys
 * stay on this computer: they go to the desktop's provider store, which never
 * hands them back.
 */

/** What was chosen: the provider's id, the model, and the provider's name. */
export interface ProviderPick {
  provider: string;
  model: string;
  name: string;
}

/** The providers the Agent can think with: on, and OpenAI-compatible (Anthropic's API carries no tool calls through the desktop yet). */
export function agentCapable(list: AiProviderPublic[]): AiProviderPublic[] {
  return list.filter((p) => p.enabled && p.protocol === 'openai' && (p.capabilities.length === 0 || p.capabilities.includes('chat')));
}

/** The model to start on: the one chosen before, else the one the provider was set up with, else its first. */
export function startingModel(models: string[], chosen: string | null | undefined, configured: string | null | undefined): string | null {
  if (chosen && models.includes(chosen)) return chosen;
  if (configured && models.includes(configured)) return configured;
  return models[0] ?? null;
}

const PRESET = 'preset:';

export function AgentProviderPicker({ value, onPick, disabled }: { value: ProviderPick | null; onPick: (pick: ProviderPick) => void; disabled?: boolean }) {
  const [providers, setProviders] = useState<AiProviderPublic[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const usable = useMemo(() => agentCapable(providers ?? []), [providers]);
  const [selected, setSelected] = useState<string | null>(null);
  /** The address typed for a preset; `null` while it is the preset's own (an emptied field stays empty). */
  const [baseUrl, setBaseUrl] = useState<string | null>(null);
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [models, setModels] = useState<{ id: string; list: string[] } | null>(null);
  /** A provider set up already, its address being changed here (it did not answer at the one it has). */
  const [editing, setEditing] = useState<string | null>(null);
  const mounted = useRef(true);
  const reqSeq = useRef(0);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      reqSeq.current += 1;
    };
  }, []);

  const loadList = useCallback(async () => {
    try {
      const next = (await aiProviders.list()).providers;
      if (!mounted.current) return;
      setProviders(next);
      setListError(null);
    } catch (e) {
      if (!mounted.current) return;
      setListError(errorText(e));
    }
  }, []);
  useEffect(() => {
    void loadList();
  }, [loadList]);

  // The presets to add one from: not one set up already (it is listed above, once), but any other OpenAI-compatible
  // server, which is added under an id of its own.
  const presets = PROVIDER_PRESETS.filter((p) => p.protocol !== 'anthropic' && (p.id === ANOTHER_SERVER || !usable.some((u) => u.id === p.id)));
  // What the select shows: the choice made here, else the one the Agent is on, else the first provider, else LM Studio.
  const current = selected ?? (value && usable.some((p) => p.id === value.provider) ? value.provider : usable[0]?.id ?? `${PRESET}${presets[0].id}`);
  const preset = current.startsWith(PRESET) ? presets.find((p) => `${PRESET}${p.id}` === current) ?? null : null;
  const provider = preset ? null : usable.find((p) => p.id === current) ?? null;

  /**
   * Ask `p` for its models. The model the Agent is on, or the one `p` was set up with, stays chosen; after Connect
   * (`pickFirst`) its first is chosen too. Otherwise the person chooses one: a provider merely looked at does not
   * change the Agent's model (its first listed may be an embedding model).
   */
  const loadModels = useCallback(
    async (p: AiProviderPublic, pickFirst = false) => {
      const seq = ++reqSeq.current;
      setBusy(true);
      setError(null);
      try {
        const list = await aiProviders.models(p.id);
        if (!mounted.current || seq !== reqSeq.current) return;
        setModels({ id: p.id, list });
        const on = value?.provider === p.id ? value.model : null;
        const model = pickFirst ? startingModel(list, on, p.model) : on && list.includes(on) ? on : p.model && list.includes(p.model) ? p.model : null;
        if (model) onPick({ provider: p.id, model, name: p.name });
        else if (list.length === 0) setError(`${p.name} lists no models: load or download one there first.`);
      } catch (e) {
        if (!mounted.current || seq !== reqSeq.current) return;
        setModels(null);
        setError(didNotAnswer(p.name, p.baseUrl, p.allowLocal || looksLocal(p.baseUrl), e));
      } finally {
        if (mounted.current && seq === reqSeq.current) setBusy(false);
      }
    },
    [onPick, value],
  );

  // A provider chosen (or the one the Agent is on): its models.
  const providerId = provider?.id ?? null;
  useEffect(() => {
    if (provider && models?.id !== provider.id) void loadModels(provider);
    // Only when the provider shown changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [providerId]);

  const choose = (id: string) => {
    reqSeq.current += 1;
    setSelected(id);
    setBusy(false);
    setError(null);
    setModels(null);
    setEditing(null);
    const p = id.startsWith(PRESET) ? PROVIDER_PRESETS.find((x) => `${PRESET}${x.id}` === id) : null;
    setBaseUrl(p ? null : '');
    setKey('');
  };

  /** Save a provider at `url`, once it answers there, and show its models. The form stays as typed where it does not. */
  const connectAt = async (id: string, name: string, url: string, keyNow: string) => {
    const seq = ++reqSeq.current;
    const wanted = () => mounted.current && seq === reqSeq.current;
    setBusy(true);
    setError(null);
    let list: string[] | null;
    try {
      list = await connectProvider({ id, name, url, key: keyNow }, providers ?? [], wanted);
    } catch (e) {
      if (wanted()) {
        setError(errorText(e));
        setBusy(false);
      }
      return;
    }
    if (!list) return;
    if (!mounted.current || seq !== reqSeq.current) return;
    try {
      const saved = (await aiProviders.list()).providers;
      if (!mounted.current || seq !== reqSeq.current) return;
      setProviders(saved);
      setSelected(id);
      setEditing(null);
      setKey('');
      setBaseUrl(null);
      const p = saved.find((x) => x.id === id);
      setModels({ id, list });
      if (p) {
        const model = startingModel(list, value?.provider === id ? value.model : null, p.model);
        if (model) onPick({ provider: id, model, name: p.name });
        else if (list.length === 0) setError(`${p.name} lists no models: load or download one there first.`);
      }
    } catch (e) {
      if (mounted.current && seq === reqSeq.current) setError(errorText(e));
    } finally {
      if (mounted.current && seq === reqSeq.current) setBusy(false);
    }
  };

  /** Add the preset as a provider, once it answers. */
  const connect = async () => {
    if (!preset) return;
    const url = (baseUrl ?? preset.baseUrl).trim();
    const missing = notReady(preset, url, key.trim());
    if (missing) {
      setError(missing);
      return;
    }
    const { id, name } = savedAs(preset, url, providers ?? []);
    await connectAt(id, name, url, key.trim());
  };

  /** A provider set up already, at the address typed here (its key too, where one is typed), once it answers there. */
  const reconnect = async () => {
    if (!provider) return;
    const url = (baseUrl ?? provider.baseUrl).trim();
    if (!url) {
      setError('Enter the server’s address (it ends in /v1).');
      return;
    }
    await connectAt(provider.id, provider.name, url, key.trim());
  };

  const off = disabled || busy;
  return (
    <div className="agent-provider">
      <label className="form-row">
        <span>Provider</span>
        <select value={current} disabled={off} onChange={(e) => choose(e.target.value)} aria-label="Provider">
          {usable.length > 0 && (
            <optgroup label="Set up in AI providers">
              {usable.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </optgroup>
          )}
          <optgroup label="Add one">
            {presets.map((p) => (
              <option key={p.id} value={`${PRESET}${p.id}`}>
                {p.name}
              </option>
            ))}
          </optgroup>
        </select>
      </label>
      {listError && <p className="card-warn">The AI providers could not be read: {listError}</p>}
      {preset && (
        <form
          className="agent-provider-add"
          onSubmit={(e) => {
            e.preventDefault();
            void connect();
          }}
        >
          <small className="form-hint">{preset.help}</small>
          <label className="form-row">
            <span>Address</span>
            <input type="text" className="is-mono" aria-label="Address" placeholder="http://localhost:8000/v1" value={baseUrl ?? preset.baseUrl} disabled={off} onChange={(e) => setBaseUrl(e.target.value)} />
          </label>
          {preset.key !== 'none' && (
            <label className="form-row">
              <span>API key{preset.key === 'optional' ? ' (if the server asks for one)' : ''}</span>
              <input type="password" className="is-mono" aria-label="API key" autoComplete="off" value={key} disabled={off} onChange={(e) => setKey(e.target.value)} />
            </label>
          )}
          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={off}>
              {busy ? <Loader2 size={14} className="spin" /> : <Plug size={14} />} Connect
            </button>
          </div>
        </form>
      )}
      {provider && (
        <label className="form-row">
          <span>Model, from {provider.name}</span>
          {models?.id === provider.id && models.list.length > 0 ? (
            <select
              aria-label="Model"
              value={value?.provider === provider.id && models.list.includes(value.model) ? value.model : ''}
              disabled={off}
              onChange={(e) => e.target.value && onPick({ provider: provider.id, model: e.target.value, name: provider.name })}
            >
              {/* (none chosen from this provider yet: the person picks one) */}
              {!(value?.provider === provider.id && models.list.includes(value.model)) && (
                <option value="" disabled>
                  Choose a model…
                </option>
              )}
              {models.list.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          ) : (
            <small className="form-hint">{busy ? `Asking ${provider.name} for its models…` : 'No models listed yet.'}</small>
          )}
        </label>
      )}
      {error && (
        <p className="card-warn" role="alert">
          {error}{' '}
          {provider && (
            <button type="button" className="btn-tiny" disabled={off} onClick={() => void loadModels(provider)}>
              <RotateCcw size={12} /> Try again
            </button>
          )}{' '}
          {provider && editing !== provider.id && (
            <button
              type="button"
              className="btn-tiny"
              disabled={off}
              onClick={() => {
                setEditing(provider.id);
                setBaseUrl(null);
                setKey('');
              }}
            >
              Change its address
            </button>
          )}
        </p>
      )}
      {/* A provider set up already that did not answer: its address (and key) changed here, kept once it answers. */}
      {provider && editing === provider.id && (
        <form
          className="agent-provider-add"
          onSubmit={(e) => {
            e.preventDefault();
            void reconnect();
          }}
        >
          <label className="form-row">
            <span>Address</span>
            <input type="text" className="is-mono" aria-label="Address" value={baseUrl ?? provider.baseUrl} disabled={off} onChange={(e) => setBaseUrl(e.target.value)} />
          </label>
          {(provider.hasKey || !(provider.allowLocal || looksLocal(provider.baseUrl))) && (
            <label className="form-row">
              <span>API key{!provider.hasKey ? '' : sameServer(baseUrl ?? provider.baseUrl, provider.baseUrl) ? ' (leave blank to keep the saved key)' : ' (the saved one is for the old address)'}</span>
              <input type="password" className="is-mono" aria-label="API key" autoComplete="off" value={key} disabled={off} onChange={(e) => setKey(e.target.value)} />
            </label>
          )}
          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={off}>
              {busy ? <Loader2 size={14} className="spin" /> : <Plug size={14} />} Connect
            </button>
            <button type="button" className="btn btn-ghost" disabled={off} onClick={() => setEditing(null)}>
              Cancel
            </button>
          </div>
        </form>
      )}
      <small className="form-hint">The Agent works OAIY with tool calls, so choose a model that supports them: the provider’s own page for a model says whether it does.</small>
    </div>
  );
}
