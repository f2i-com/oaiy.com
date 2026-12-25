import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, Plug, RotateCcw } from 'lucide-react';
import { aiProviders, type AiCapability, type AiProviderInput, type AiProviderPublic } from './api';
import { errorText } from './SetupParts';
import { NEUTRINO_PROVIDER } from './neutrinoProvider';

/**
 * An AI provider for the Agent to think with: one already set up in AI
 * providers, or one added here from a preset (LM Studio, Ollama, Fermion, OpenAI,
 * OpenRouter, Google AI Studio, or any OpenAI-compatible server), and a model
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

export interface ProviderPreset {
  /** The provider id it is saved as (another OpenAI-compatible server gets a free one). */
  id: string;
  name: string;
  baseUrl: string;
  /** A model-specific preset must find this model before it can connect. */
  model?: string;
  /** Whether it needs an API key, may take one, or takes none. */
  key: 'required' | 'optional' | 'none';
  help: string;
}

export const PROVIDER_PRESETS: ProviderPreset[] = [
  { id: 'lm-studio', name: 'LM Studio', baseUrl: 'http://localhost:1234/v1', key: 'none', help: 'In LM Studio, load a model and start its server (Developer → Start Server; it listens on port 1234).' },
  { id: 'ollama', name: 'Ollama', baseUrl: 'http://localhost:11434/v1', key: 'none', help: 'Start Ollama and pull a model first: “ollama pull”, then the model’s name as ollama.com lists it.' },
  NEUTRINO_PROVIDER,
  { id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', key: 'required', help: 'An API key from platform.openai.com. OpenAI charges for what the Agent uses.' },
  { id: 'openrouter', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', key: 'required', help: 'One key for many vendors’ models, from openrouter.ai/keys. Set a spending limit on the key there.' },
  // (named for where its key comes from: the id is the one saved, kept as it was)
  { id: 'gemini', name: 'Google AI Studio', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', key: 'required', help: 'A key from Google AI Studio (aistudio.google.com/apikey), through Google’s OpenAI-compatible address.' },
  { id: 'openai-compatible', name: 'Another OpenAI-compatible server', baseUrl: '', key: 'optional', help: 'vLLM, llama.cpp’s server, Jan, LocalAI or a hosted API: its address ends in /v1. Most local servers need no key.' },
];

/** Is `url` on this computer or a private network (so the desktop may reach it over plain http)? */
export function looksLocal(url: string): boolean {
  let host: string;
  try {
    host = new URL(url).hostname.replace(/^\[|\]$/g, '').toLowerCase();
  } catch {
    return false;
  }
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.lan') ||
    host === '::1'
  ) {
    return true;
  }
  const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (!m) return false;
  const octets = m.slice(1).map(Number);
  if (octets.some((n) => n > 255)) return false;
  const [a, b] = octets;
  return (
    host === '0.0.0.0' ||
    a === 127 ||
    a === 10 ||
    (a === 192 && b === 168) ||
    (a === 172 && b >= 16 && b <= 31)
  );
}

/** The providers the Agent can think with: on, and OpenAI-compatible (Anthropic's API carries no tool calls through the desktop yet). */
export function agentCapable(list: AiProviderPublic[]): AiProviderPublic[] {
  return list.filter((p) => p.enabled && p.protocol === 'openai' && (p.capabilities.length === 0 || p.capabilities.includes('chat')));
}

/** A free id for `base` among `taken` (`base`, `base-2`, …). */
export function freeId(base: string, taken: string[]): string {
  if (!taken.includes(base)) return base;
  for (let i = 2; ; i++) if (!taken.includes(`${base}-${i}`)) return `${base}-${i}`;
}

/** The model to start on: the one chosen before, else the one the provider was set up with, else its first. */
export function startingModel(models: string[], chosen: string | null | undefined, configured: string | null | undefined): string | null {
  if (chosen && models.includes(chosen)) return chosen;
  if (configured && models.includes(configured)) return configured;
  return models[0] ?? null;
}

class ModelNotListed extends Error {}

/**
 * Why a provider did not answer, for a person: what to check, and what it said where it said something in words (a
 * key refused, say); never the HTTP client's own "error sending request for url (…)" or a socket's error.
 */
export function didNotAnswer(name: string, url: string, local: boolean, e: unknown): string {
  if (e instanceof ModelNotListed) return e.message;
  const said = errorText(e).replace(/\s*\(?\bfor url \([^)]*\)\)?/gi, '').trim();
  const plumbing = /error sending request|connection refused|connect(ion)? error|tcp connect|os error|dns error|timed out|did not answer within|isn’t answering|request failed/i.test(said);
  const why = local ? ': is its server running, with a model loaded?' : ': check the address and the key.';
  return `${name} did not answer at ${url}${why}${plumbing || !said ? '' : ` It said: ${said.length > 160 ? `${said.slice(0, 157)}…` : said}`}`;
}

/** A saved provider as it was, to put back. */
function inputOf(p: AiProviderPublic): AiProviderInput {
  return {
    id: p.id,
    name: p.name,
    ...(p.category ? { category: p.category } : {}),
    protocol: p.protocol,
    baseUrl: p.baseUrl,
    ...(p.model ? { model: p.model } : {}),
    capabilities: p.capabilities,
    enabled: p.enabled,
    allowLocal: p.allowLocal,
  };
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
  const presets = PROVIDER_PRESETS.filter((p) => p.id === 'openai-compatible' || !usable.some((u) => u.id === p.id));
  // What the select shows: the choice made here, else the one the Agent is on, else the first provider, else LM Studio.
  const current = selected ?? (value && usable.some((p) => p.id === value.provider) ? value.provider : usable[0]?.id ?? `${PRESET}${presets[0].id}`);
  const preset = current.startsWith(PRESET) ? presets.find((p) => `${PRESET}${p.id}` === current) ?? null : null;
  const provider = preset ? null : usable.find((p) => p.id === current) ?? null;
  const usesNeutrino = provider?.baseUrl === NEUTRINO_PROVIDER.baseUrl && provider.model === NEUTRINO_PROVIDER.model;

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

  /**
   * Save a provider at `url` (with its key), and ask it for its models: kept only if it answers. One that does not is
   * not left behind, its address gone from the form: a new entry is taken out again, one set up before is put back as
   * it was, and the form stays as typed, with why.
   */
  const connectAt = async (id: string, name: string, url: string, keyNow: string, expectedModel?: string) => {
    let parsed: URL;
    try {
      parsed = new URL(url);
    } catch {
      setError('Enter a valid http:// or https:// address (it ends in /v1).');
      return;
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      setError('Enter an http:// or https:// address.');
      return;
    }
    const local = looksLocal(url);
    if (parsed.protocol === 'http:' && !local) {
      setError('Plain http:// is only allowed for servers on this computer or local network; use https:// for remote servers.');
      return;
    }

    const seq = ++reqSeq.current;
    setBusy(true);
    setError(null);
    // (what the entry had is kept: its name, model and what else it is used for, pictures or speech, beside chat)
    const existing = (providers ?? []).find((p) => p.id === id);
    const capabilities: AiCapability[] = existing && existing.capabilities.length > 0 ? [...new Set<AiCapability>([...existing.capabilities, 'chat'])] : ['chat'];
    const candidate: AiProviderInput = {
      id,
      name: existing?.name ?? name,
      ...(existing?.category ? { category: existing.category } : {}),
      protocol: 'openai',
      baseUrl: url,
      model: existing?.model || expectedModel,
      capabilities,
      enabled: true,
      allowLocal: local,
    };

    const probe = async (providerId: string) => {
      const models = await aiProviders.models(providerId);
      if (expectedModel && !models.includes(expectedModel)) {
        throw new ModelNotListed(`The server at ${url} did not list “${expectedModel}”. Check the model and port.`);
      }
      return models;
    };
    let list: string[];
    if (existing?.hasKey && keyNow) {
      // Probe using a temporary provider id first so a failed probe never clobbers the existing working API key.
      const probeBase = `${id.slice(0, 52).replace(/-+$/, '') || 'p'}-probe`;
      const probeId = freeId(probeBase, (providers ?? []).map((p) => p.id));
      let probeCreated = false;
      try {
        try {
          await aiProviders.upsert({ ...candidate, id: probeId });
          probeCreated = true;
          await aiProviders.setKey(probeId, keyNow);
        } catch (e) {
          if (mounted.current && seq === reqSeq.current) {
            setError(errorText(e));
            setBusy(false);
          }
          return;
        }
        try {
          list = await probe(probeId);
        } catch (e) {
          if (mounted.current && seq === reqSeq.current) {
            setError(didNotAnswer(existing.name, url, local, e));
            setBusy(false);
          }
          return;
        }
      } finally {
        if (probeCreated) await aiProviders.delete(probeId).catch(() => undefined);
      }
      if (!mounted.current || seq !== reqSeq.current) return;
      let upserted = false;
      try {
        await aiProviders.upsert(candidate);
        upserted = true;
        await aiProviders.setKey(id, keyNow);
      } catch (e) {
        if (upserted) await aiProviders.upsert(inputOf(existing)).catch(() => undefined);
        if (mounted.current && seq === reqSeq.current) {
          setError(errorText(e));
          setBusy(false);
        }
        return;
      }
    } else {
      let upserted = false;
      let keyWritten = false;
      const rollback = async () => {
        await (existing ? aiProviders.upsert(inputOf(existing)) : aiProviders.delete(id)).catch(() => undefined);
        if (existing && keyWritten) await aiProviders.setKey(id, null).catch(() => undefined);
      };
      try {
        await aiProviders.upsert(candidate);
        upserted = true;
        if (keyNow) {
          await aiProviders.setKey(id, keyNow);
          keyWritten = true;
        }
      } catch (e) {
        if (upserted) await rollback();
        if (mounted.current && seq === reqSeq.current) {
          setError(errorText(e));
          setBusy(false);
        }
        return;
      }
      try {
        list = await probe(id);
      } catch (e) {
        // (put back as it was: a new one out, an old one at its old address)
        await rollback();
        if (mounted.current && seq === reqSeq.current) {
          setError(didNotAnswer(existing?.name ?? name, url, local, e));
          setBusy(false);
        }
        return;
      }
    }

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
    if (preset.model && !providers) {
      setError('Wait for the saved providers to load, then connect again.');
      return;
    }
    const url = (baseUrl ?? preset.baseUrl).trim();
    if (!url) {
      setError('Enter the server’s address (it ends in /v1).');
      return;
    }
    if (preset.key === 'required' && !key.trim()) {
      setError(`Enter your ${preset.name} API key.`);
      return;
    }
    const taken = (providers ?? []).map((p) => p.id);
    // A model-specific server must not inherit the key of an unrelated, disabled provider with the same id.
    const id = preset.id === 'openai-compatible' || preset.model ? freeId(preset.id, taken) : preset.id;
    const name = preset.id === 'openai-compatible' ? (() => { try { return new URL(url).host; } catch { return preset.name; } })() : preset.name;
    await connectAt(id, name, url, key.trim(), preset.model);
  };

  /** A provider set up already, at the address typed here (its key too, where one is typed), once it answers there. */
  const reconnect = async () => {
    if (!provider) return;
    const url = (baseUrl ?? provider.baseUrl).trim();
    if (!url) {
      setError('Enter the server’s address (it ends in /v1).');
      return;
    }
    await connectAt(provider.id, provider.name, url, key.trim(), usesNeutrino ? NEUTRINO_PROVIDER.model : undefined);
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
          {usesNeutrino && (
            <span>{NEUTRINO_PROVIDER.help} </span>
          )}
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
          {(usesNeutrino || !(provider.allowLocal || looksLocal(provider.baseUrl))) && (
            <label className="form-row">
              <span>API key{provider.hasKey ? ' (leave blank to keep the saved key)' : usesNeutrino ? ' (optional)' : ''}</span>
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
