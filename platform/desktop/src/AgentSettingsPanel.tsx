import { useEffect, useRef, useState } from 'react';
import { Check, Cpu, ExternalLink, Loader2, MessageSquare, Network, Plug, RotateCcw, TriangleAlert, X } from 'lucide-react';
import { AgentProviderPicker, type ProviderPick } from './AgentProviderPicker';
import ChatGptConnector from './ChatGptConnector';
import {
  agentPreferences,
  codex,
  codexModels,
  control,
  engineRecommendation,
  engines,
  network,
  type AgentModelSource,
  type AgentPreferences,
  type ControlLogEntry,
} from './api';
import { AgentMaySwitch, useControlSettings } from './AgentAccess';
import { AgentWebSection } from './AgentWeb';
import { codexModelOptions, describeChange, localModelLine, newestFirst } from './setupFlow';
import { modelLineText, pairedDefault, pairedModelText } from './SetupEssentials';
import { answered, errorText, RetryLine, usePoll } from './SetupParts';

/**
 * Settings → Agent: what the Agent may change in OAIY (the switch), the model
 * it thinks with (the engine's, ChatGPT with a model from Codex's catalogue, an
 * AI provider's, or a paired computer's language model over OAIY Network: its
 * own choice, or the engine's default where that is a paired computer's), how it
 * looks things up on the web (AgentWeb.tsx), and
 * every change it made through the MCP API, newest first.
 *
 * Each part reads a route a desktop may not have yet; without it, the part
 * says so plainly (the switch shows as on, the log shows nothing yet).
 */

export default function AgentSettingsPanel({ onOpenEngines }: { onOpenEngines: () => void }) {
  const access = useControlSettings();
  return (
    <div className="panel is-form agent-settings">
      <section className="model-section">
        <h3 className="section-title">What the Agent may do</h3>
        <AgentMaySwitch control={access} />
      </section>
      <ChangeLogSection />
      <AgentModelSection onOpenEngines={onOpenEngines} />
      <AgentWebSection />
    </div>
  );
}

function AgentModelSection({ onOpenEngines }: { onOpenEngines: () => void }) {
  const [prefsAnswer, refreshPrefs, prefsError] = usePoll(() => agentPreferences.get().then((v) => ({ v })), 15000);
  const prefs = answered(prefsAnswer, prefsError);
  const [catalog] = usePoll(() => engines.catalog(), 10000);
  const [rec] = usePoll(() => engineRecommendation().catch(() => null), 60000);
  const [status, refreshStatus] = usePoll(() => codex.status(), 8000);
  const connected = status?.connected === true;
  const [models, refreshModels, modelsError] = usePoll(() => codexModels(), 60000, connected);
  // (a paired worker's language models, OAIY Network: offered where there are any)
  const [nodes] = usePoll(() => network.nodes().catch(() => null), 15000);
  const workerModels = (nodes?.nodes ?? [])
    .filter((n) => n.uses ?? n.role === 'worker')
    .flatMap((n) => n.models.filter((m) => m.kind === 'llm').map((m) => ({ id: m.id, label: `${m.model} · ${n.name}${n.online ? '' : ' (offline)'}` })));
  const [picked, setPicked] = useState<AgentModelSource | 'worker' | null>(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mounted = useRef(true);
  const saveSeq = useRef(0);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      saveSeq.current += 1;
    };
  }, []);
  const onWorker = prefs?.model.source === 'engine' && !!prefs.model.model?.startsWith('engine:llm:node.') ? prefs.model.model : null;
  // (on the engine, whose default language model is a paired computer's, Engines → Other computers: the Agent runs there)
  const paired = onWorker ? null : pairedDefault(prefs);
  const source = picked ?? (onWorker || paired ? 'worker' : prefs?.model.source) ?? 'engine';
  const sourceRef = useRef(source);
  sourceRef.current = source;
  const line = localModelLine(rec, catalog);
  const onProvider = prefs?.model.source === 'provider' && prefs.model.provider && prefs.model.model ? prefs.model : null;
  const providerPick: ProviderPick | null = onProvider ? { provider: onProvider.provider!, model: onProvider.model!, name: prefs?.providerName ?? onProvider.provider! } : null;
  /** A provider and model chosen: the Agent's model, unless it is that already. */
  const pickProvider = (p: ProviderPick) => {
    if (!mounted.current || sourceRef.current !== 'provider') return;
    if (providerPick && providerPick.provider === p.provider && providerPick.model === p.model) return;
    void save({ model: { source: 'provider', provider: p.provider, model: p.model } });
  };

  useEffect(() => {
    if (connected) void refreshModels();
  }, [connected, refreshModels]);

  // The Agent's model changed (saved here, or by the Agent or the setup wizard): the radios follow it, not a choice made before.
  const savedModel = JSON.stringify(prefs?.model ?? null);
  useEffect(() => setPicked(null), [savedModel]);

  /** `revert`: a choice of the radios alone, put back to what the Agent uses when it could not be saved. */
  const save = async (next: AgentPreferences, revert = false) => {
    const seq = ++saveSeq.current;
    setSaving(true);
    setSaved(false);
    setError(null);
    try {
      await agentPreferences.set(next);
      await refreshPrefs();
      if (!mounted.current || seq !== saveSeq.current) return;
      setSaved(true);
    } catch (e) {
      if (!mounted.current || seq !== saveSeq.current) return;
      setError(`Not saved: ${errorText(e)}`);
      if (revert) setPicked(null);
    } finally {
      if (mounted.current && seq === saveSeq.current) setSaving(false);
    }
  };

  /** This computer's own language model the engine's default again: the paired computer's is let go of (as "Use this
   *  computer's" does in Engines → Other computers), for the engine's chats and flows as well as the Agent. */
  const takeDefaultBack = async () => {
    const seq = ++saveSeq.current;
    setSaving(true);
    setSaved(false);
    setError(null);
    try {
      await network.setDefault('llm', null);
      await refreshPrefs();
      if (!mounted.current || seq !== saveSeq.current) return;
      setSaved(true);
    } catch (e) {
      if (!mounted.current || seq !== saveSeq.current) return;
      setError(`Not changed: ${errorText(e)}`);
      setPicked(null);
    } finally {
      if (mounted.current && seq === saveSeq.current) setSaving(false);
    }
  };

  const choose = (next: AgentModelSource | 'worker') => {
    setPicked(next);
    // ChatGPT is set once it is signed in (the Agent could not answer with it before); a provider or a worker's model once
    // one is chosen. This computer, while the engine's default is a paired computer's, takes the engine's default back.
    if (next === 'engine' && paired && prefs?.model.source === 'engine') void takeDefaultBack();
    else if (next === 'engine' && (prefs?.model.source !== 'engine' || onWorker)) void save({ model: { source: 'engine' } }, true);
    if (next === 'chatgpt' && connected && prefs?.model.source !== 'chatgpt') void save({ model: { source: 'chatgpt' } }, true);
  };

  if (prefs === null) {
    return (
      <section className="model-section">
        <h3 className="section-title">The Agent’s model</h3>
        <p className="form-hint">This OAIY can’t choose the Agent’s model yet: the Agent uses the language model chosen in Engines. {modelLineText(line)}</p>
      </section>
    );
  }

  const options = codexModelOptions(models, prefs?.model.source === 'chatgpt' ? prefs.model.model : null);
  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">The Agent’s model</h3>
        {saving && <Loader2 size={14} className="spin" aria-label="Saving" />}
        {saved && !saving && (
          <span className="setup-ok">
            <Check size={13} /> Saved
          </span>
        )}
      </div>
      <p className="form-hint">Choose a model for chats and setup. Phone calls use a separate model configuration.</p>
      {prefs === undefined ? (
        // (a read that failed says so, with another try: not "Checking…" for ever)
        prefsError ? (
          <RetryLine message={`The Agent’s settings could not be read: ${prefsError}`} onRetry={() => void refreshPrefs()} />
        ) : (
          <p className="form-hint">Checking…</p>
        )
      ) : (
        <div className="ai-choices is-compact" role="radiogroup" aria-label="The Agent’s model">
          <div className={`ai-choice${source === 'engine' ? ' is-selected' : ''}`}>
            {/* (the way to Engines beside the choice, not in its label: a button is no part of the radio's name) */}
            <div className="ai-choice-head-row">
              <label className="ai-choice-head">
                <input type="radio" name="agent-model" checked={source === 'engine'} disabled={saving} onChange={() => choose('engine')} />
                <span className="setup-req-icon" aria-hidden>
                  <Cpu size={16} />
                </span>
                <span className="ai-choice-text">
                  <strong>On this computer</strong>
                  <small className="ai-choice-fact">
                    {modelLineText(line)}
                    {paired && ' Choosing it makes this computer’s own model the engine’s default again.'}
                  </small>
                </span>
              </label>
              <button type="button" className="btn-tiny" onClick={onOpenEngines}>
                Engines <ExternalLink size={12} />
              </button>
            </div>
          </div>
          <div className={`ai-choice${source === 'chatgpt' ? ' is-selected' : ''}`}>
            <label className="ai-choice-head">
              <input type="radio" name="agent-model" checked={source === 'chatgpt'} disabled={saving} onChange={() => choose('chatgpt')} />
              <span className="setup-req-icon" aria-hidden>
                <MessageSquare size={16} />
              </span>
              <span className="ai-choice-text">
                <strong>ChatGPT</strong>
                <small className="ai-choice-fact">
                  {connected ? `Signed in${status?.email ? ` as ${status.email}` : ''}.` : status ? 'Not signed in.' : 'Checking…'}
                </small>
              </span>
            </label>
            {source === 'chatgpt' && (
              <div className="ai-choice-body">
                {connected ? (
                  <div className="form-row agent-model-pick">
                    <label className="form-row">
                      <span>Model, from Codex’s catalogue</span>
                      <select
                        value={prefs?.model.source === 'chatgpt' ? prefs.model.model ?? '' : ''}
                        disabled={saving}
                        onChange={(e) => void save({ model: e.target.value ? { source: 'chatgpt', model: e.target.value } : { source: 'chatgpt' } })}
                      >
                        {options.map((o) => (
                          <option key={o.value || 'default'} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    {modelsError && !models && (
                      <small className="card-warn">
                        The catalogue could not be read ({modelsError}).{' '}
                        <button type="button" className="btn-tiny" onClick={() => void refreshModels()}>
                          <RotateCcw size={12} /> Try again
                        </button>
                      </small>
                    )}
                  </div>
                ) : (
                  <ChatGptConnector
                    bare
                    onConnected={() => {
                      void refreshStatus();
                      void save({ model: { source: 'chatgpt' } });
                    }}
                  />
                )}
              </div>
            )}
          </div>
          <div className={`ai-choice${source === 'provider' ? ' is-selected' : ''}`}>
            <label className="ai-choice-head">
              <input type="radio" name="agent-model" checked={source === 'provider'} disabled={saving} onChange={() => choose('provider')} />
              <span className="setup-req-icon" aria-hidden>
                <Plug size={16} />
              </span>
              <span className="ai-choice-text">
                <strong>An AI provider</strong>
                <small className="ai-choice-fact">{providerPick ? `${providerPick.name} · ${providerPick.model}` : 'LM Studio, Ollama, or an API key (OpenAI, OpenRouter, Google).'}</small>
              </span>
            </label>
            {source === 'provider' && (
              <div className="ai-choice-body">
                <AgentProviderPicker value={providerPick} onPick={pickProvider} disabled={saving} />
              </div>
            )}
          </div>
          {(workerModels.length > 0 || onWorker || paired) && (
            <div className={`ai-choice${source === 'worker' ? ' is-selected' : ''}`}>
              <label className="ai-choice-head">
                <input type="radio" name="agent-model" checked={source === 'worker'} disabled={saving} onChange={() => choose('worker')} />
                <span className="setup-req-icon" aria-hidden>
                  <Network size={16} />
                </span>
                <span className="ai-choice-text">
                  <strong>On a paired computer</strong>
                  <small className="ai-choice-fact">
                    {onWorker
                      ? (workerModels.find((m) => m.id === onWorker)?.label ?? onWorker)
                      : paired
                        ? pairedModelText(paired)
                        : 'A paired computer’s language model, over OAIY Network (Setup → Networking).'}
                  </small>
                </span>
              </label>
              {source === 'worker' && (
                <div className="ai-choice-body">
                  <select
                    aria-label="A paired computer's language model"
                    value={onWorker ?? paired?.id ?? ''}
                    disabled={saving}
                    onChange={(e) => e.target.value && void save({ model: { source: 'engine', model: e.target.value } })}
                  >
                    <option value="">Choose a model…</option>
                    {workerModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                    {paired && !workerModels.some((m) => m.id === paired.id) && <option value={paired.id}>{`${paired.model} · ${paired.computer}`}</option>}
                  </select>
                  {paired && (
                    <div className="agent-paired-default" data-testid="agent-paired-default">
                      <small className="form-hint">
                        It is the engine’s default language model, chosen in Engines → Other computers, so the engine’s chats and flows use it too.
                      </small>
                      <button type="button" className="btn-tiny" disabled={saving} onClick={() => void takeDefaultBack()}>
                        <Cpu size={12} aria-hidden /> Use this computer’s model again
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
      {error && (
        <p className="card-warn" role="alert">
          <TriangleAlert size={12} /> {error}
        </p>
      )}
    </section>
  );
}

function when(d: Date | null): string {
  if (!d) return '';
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  return sameDay
    ? d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })
    : d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' });
}

/** The changes shown before "Show all". */
const FIRST_CHANGES = 5;

function ChangeLogSection() {
  // `null` from the desktop: it keeps no log yet ("Nothing yet", like an empty one).
  const [answer, refresh, error] = usePoll(() => control.log(100).then((v) => ({ v })), 10000);
  const [all, setAll] = useState(false);
  const entries = answered(answer, error);
  const newest: ControlLogEntry[] = entries ? newestFirst(entries) : [];
  const list = all ? newest : newest.slice(0, FIRST_CHANGES);
  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">What the Agent changed</h3>
        <button type="button" className="btn-tiny" onClick={() => void refresh()}>
          <RotateCcw size={12} /> Refresh
        </button>
      </div>
      {entries === undefined ? (
        error ? (
          <RetryLine message={`What the Agent changed could not be read: ${error}`} onRetry={() => void refresh()} />
        ) : (
          <p className="form-hint">Checking…</p>
        )
      ) : list.length === 0 ? (
        <p className="form-hint">Nothing yet. Each change the Agent makes to OAIY shows here, newest first.</p>
      ) : (
        <ol className="agent-changes">
          {list.map((e, i) => {
            const row = describeChange(e);
            return (
              <li key={`${String(e.at)}-${e.tool}-${i}`} className={row.ok ? undefined : 'is-failed'}>
                <span className="agent-change-mark" aria-label={row.ok ? 'Done' : 'Failed'}>
                  {row.ok ? <Check size={12} strokeWidth={2.6} /> : <X size={12} strokeWidth={2.6} />}
                </span>
                <span className="agent-change-text">
                  <strong>
                    {row.title}
                    {row.subject && <code>{row.subject}</code>}
                  </strong>
                  <small>
                    {[row.session, row.ok ? null : 'did not work'].filter(Boolean).join(' · ')}
                    {row.session || !row.ok ? ' · ' : ''}
                    <span className="setup-mono">{row.tool}</span>
                  </small>
                </span>
                <time dateTime={row.when?.toISOString()} title={row.when?.toLocaleString()}>
                  {when(row.when)}
                </time>
              </li>
            );
          })}
        </ol>
      )}
      {newest.length > FIRST_CHANGES && (
        <div className="form-actions">
          <button type="button" className="btn-tiny" onClick={() => setAll((a) => !a)}>
            {all ? 'Show the newest' : `Show all ${newest.length}`}
          </button>
        </div>
      )}
    </section>
  );
}
