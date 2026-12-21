/**
 * Guided AI setup. Choose a service, then preview and create the flow.
 * The browser offers this from the empty canvas and Help. Desktop can
 * offer it on first start, including models already available there.
 */
import { useState, useEffect, useCallback, useRef } from 'react';
import { ArrowRight, Cloud, FileText, Image as ImageIcon, MessageSquare, Monitor, Play, Plug, Plus, Server, X } from 'lucide-react';
import type { CustomService } from 'oaiy-core/modules/core-service/examples';
import { v4 as uuidv4 } from 'uuid';
import { markWizardCompleted } from '../../lib/wizardPrefs';
import { SERVICE_PRESETS, listErrorWords, listPresetModels, noModelsWords, presetFields, type ListedModels, type PresetUse, type ServicePreset } from '../../lib/servicePresets';
import Dialog from '../ui/Dialog';

type WizardPreset = ServicePreset;
const PRESETS = SERVICE_PRESETS;
/** A tile's line icon, as every other icon in the editor is one. */
const PRESET_ICONS: Record<ServicePreset['icon'], typeof Cloud> = { cloud: Cloud, server: Server, plug: Plug, monitor: Monitor };

// The providers the wizard offers are lib/servicePresets.ts: where each is and how it is spoken to. None of them
// names a model: the model is chosen here from the provider's own list, after Test.

/** An image preset/service builds an image flow rather than a chat flow. */
function isImageService(svc: Pick<CustomService, 'nodeTypes'>): boolean {
  const tags = svc.nodeTypes ?? [];
  return tags.includes('image_gen') && !tags.includes('ai_llm');
}

// -------------------------------------------------------------------
// Public component API
// -------------------------------------------------------------------
export interface WelcomeWizardProps {
  isOpen: boolean;
  onClose: () => void;
  /** Save a service (caller routes to serviceRegistry.saveService). */
  onSaveService: (svc: CustomService) => void;
  /** Remove a service added during this run (caller routes to serviceRegistry.deleteService). */
  onRemoveService?: (id: string) => void;
  /** Save an API key constant (caller routes to project constants). */
  onSaveApiKey: (constantName: string, value: string) => void;
  /**
   * Create a starter flow and switch to it. Receives the chosen service so the
   * auto-generated node can be wired to it. The host handles navigation.
   */
  onCreateStarterFlow: (svc: CustomService) => void;
  /**
   * Services the user already has (non-built-in). The wizard detects these so a
   * returning user can REUSE one for a starter flow instead of re-creating it —
   * they're listed alongside anything added this run, marked as already saved,
   * and presets that match one are flagged "added".
   */
  existingServices: CustomService[];
  /**
   * Names of API-key constants that ALREADY hold a value (from a prior session,
   * Settings, or earlier in this wizard run). When the picked preset reuses one
   * of these, the key field tells the user it's already set and can be left
   * blank — e.g. add an OpenAI chat service, then GPT Image, without re-typing
   * OPENAI_API_KEY.
   */
  configuredKeyConstants?: string[];
  /**
   * The value of a key constant that is already set, for asking its provider which models it has when the key field
   * is left blank to reuse it. Used for that request alone, and never shown.
   */
  resolveApiKey?: (constantName: string) => string | undefined;
  /** In OAIY's own window: its models are among `existingServices` (group `engine`), there already. */
  inOaiy?: boolean;
}

type Step = 'service' | 'preview';

export default function WelcomeWizard(props: WelcomeWizardProps) {
  const { isOpen, onClose, onSaveService, onRemoveService, onSaveApiKey, onCreateStarterFlow, existingServices, configuredKeyConstants, resolveApiKey, inOaiy } = props;
  const [step, setStep] = useState<Step>('service');
  const testRequest = useRef(0);
  const [removedIds, setRemovedIds] = useState<Set<string>>(() => new Set());
  useEffect(() => {
    if (!isOpen) setRemovedIds(new Set());
  }, [isOpen]);
  // The model the service will run: chosen from the provider's own list, which Test asks for. None is written here.
  const [use, setUse] = useState<PresetUse>('chat');
  const [model, setModel] = useState<string>('');
  const [listed, setListed] = useState<ListedModels | null>(null);

  // Form state for the service currently being configured. Starts with no
  // preset picked so the user explicitly chooses one (the form appears once
  // they do) — avoids accidentally committing a pre-selected default.
  const [presetId, setPresetId] = useState<string>('');
  const [serviceName, setServiceName] = useState<string>('');
  const [endpoint, setEndpoint] = useState<string>('');
  const [apiKey, setApiKey] = useState<string>('');
  const [testState, setTestState] = useState<'idle' | 'testing' | 'ok' | 'err'>('idle');
  const [testMsg, setTestMsg] = useState<string | null>(null);

  // Services the user has added during this wizard run, plus which one the
  // starter flow will be built from.
  const [savedServices, setSavedServices] = useState<CustomService[]>([]);
  const [flowServiceId, setFlowServiceId] = useState<string>('');

  // `undefined` when no preset is selected (the form is hidden / empty).
  const preset = PRESETS.find((p) => p.id === presetId);

  // Key constants that already hold a value — keys configured before this run
  // (Settings / prior session) PLUS ones entered for a service added this run.
  // Lets the form say "already set, leave blank to reuse" for a shared key.
  const providedKeyConstants = new Set<string>([
    ...(configuredKeyConstants ?? []),
    ...(savedServices.map((s) => s.apiKeyConstant).filter(Boolean) as string[]),
  ]);

  // Reset transient state every open so a re-entry is clean.
  useEffect(() => {
    if (isOpen) {
      setStep('service');
      setPresetId('');
      setServiceName('');
      setEndpoint('');
      setApiKey('');
      setTestState('idle');
      setTestMsg(null);
      setSavedServices([]);
      setFlowServiceId('');
      setUse('chat');
      setModel('');
      setListed(null);
    }
  }, [isOpen]);

  // When the user picks a preset, default the form fields to the preset's
  // own values. No-op when no preset is selected (empty "add another" form).
  useEffect(() => {
    testRequest.current++;
    if (!preset) return;
    setServiceName(`My ${preset.label}`);
    setUse(preset.uses[0].use);
    setEndpoint(preset.uses[0].endpoint);
    setApiKey('');
    setTestState('idle');
    setTestMsg(null);
    setModel('');
    setListed(null);
  }, [preset]);

  // Another address or key is another server or account: what was listed is not its list.
  const changeEndpoint = useCallback((value: string) => {
    testRequest.current++;
    setEndpoint(value);
    setListed(null);
    setModel('');
    setTestState('idle');
    setTestMsg(null);
  }, []);
  const changeApiKey = useCallback((value: string) => {
    testRequest.current++;
    setApiKey(value);
    setListed(null);
    setModel('');
    setTestState('idle');
    setTestMsg(null);
  }, []);
  // What to make with it (a provider that can do more than one thing): its address for that, and its models for that.
  const changeUse = useCallback((next: PresetUse) => {
    if (!preset) return;
    const at = preset.uses.find((u) => u.use === next);
    if (!at) return;
    setUse(next);
    setEndpoint(at.endpoint);
    const models = listed?.byUse[next] ?? [];
    setModel(models.length === 1 ? models[0] : '');
  }, [preset, listed]);

  const close = useCallback(() => {
    testRequest.current++;
    markWizardCompleted();
    onClose();
  }, [onClose]);

  // Test asks the provider for its models: that it answers shows the address (and the key) work, and its list is
  // what the Model field offers. (It was a bare probe of the address, and the model was whatever the wizard had
  // written in: the starter flow then asked the person's server for a model it did not have.)
  const runTest = useCallback(async () => {
    if (!endpoint || !preset) return;
    // A late reply belongs to the old address, key or preset.
    const request = ++testRequest.current;
    setTestState('testing');
    setTestMsg(null);
    setListed(null);
    setModel('');
    // The key typed here, or the one already saved under this provider's constant (used for this request, never shown).
    const key = apiKey.trim() || (preset.apiKeyConstant ? resolveApiKey?.(preset.apiKeyConstant) ?? '' : '');
    if (preset.needsApiKey && !key) {
      setTestState('err');
      setTestMsg(`${preset.label} lists its models to a key: paste yours above, then Test.`);
      return;
    }
    try {
      const found = await listPresetModels(preset, endpoint, key);
      if (request !== testRequest.current) return;
      setListed(found);
      const available = preset.uses.find((u) => (found.byUse[u.use] ?? []).length > 0);
      if (!available) {
        // It answered, and has nothing to run: said here, and nothing is built that could not run.
        setTestState('err');
        setTestMsg(noModelsWords(preset));
        return;
      }
      // If only images are available the use switch is hidden. Choose
      // the available mode here so its model can still be selected.
      const selected = found.byUse[use]?.length ? use : available.use;
      if (selected !== use) {
        setUse(selected);
        setEndpoint(available.endpoint);
      }
      const offered = found.byUse[selected] ?? [];
      setTestState('ok');
      setTestMsg(`Connected to ${preset.label}. ${offered.length === 1 ? 'Model selected below.' : 'Choose a model below.'}`);
      if (offered.length === 1) setModel(offered[0]);
    } catch (e) {
      if (request !== testRequest.current) return;
      setTestState('err');
      setTestMsg(listErrorWords(e, endpoint));
    }
  }, [endpoint, preset, apiKey, use, resolveApiKey]);

  // A service is added once it has a model the provider listed: without one its first run could only fail.
  const formValid = !!preset && serviceName.trim() !== '' && endpoint.trim() !== '' && model !== '' && (listed?.byUse[use] ?? []).includes(model);

  const resetForm = useCallback(() => {
    setPresetId('');
    setServiceName('');
    setEndpoint('');
    setApiKey('');
    setTestState('idle');
    setTestMsg(null);
    setModel('');
    setListed(null);
  }, []);

  // Build + persist the service currently in the form. Returns it (or null if
  // the form isn't a valid service). Saves the API key only when one was typed,
  // so adding a second service that reuses an existing key constant can be
  // left blank.
  const commitCurrent = useCallback((): CustomService | null => {
    if (!preset || !formValid) return null;
    const svc: CustomService = {
      id: uuidv4(),
      name: serviceName.trim(),
      endpoint: endpoint.trim(),
      // (with the model chosen from the provider's list: the body takes it as {{model}})
      ...presetFields(preset, use, model),
    };
    onSaveService(svc);
    if (preset.needsApiKey && preset.apiKeyConstant && apiKey.trim()) {
      onSaveApiKey(preset.apiKeyConstant, apiKey.trim());
    }
    return svc;
  }, [preset, formValid, serviceName, endpoint, use, model, apiKey, onSaveService, onSaveApiKey]);

  const addAnother = useCallback(() => {
    const svc = commitCurrent();
    if (!svc) return;
    setSavedServices((prev) => [...prev, svc]);
    setFlowServiceId((prev) => prev || svc.id);
    resetForm();
  }, [commitCurrent, resetForm]);

  // Every service available to build a flow from: the ones added this run PLUS
  // any the user already had — deduped by id, this-run first. Lets a returning
  // user REUSE an existing service instead of re-creating it.
  const flowServices: CustomService[] = (() => {
    const seen = new Set<string>();
    const out: CustomService[] = [];
    for (const s of [...savedServices, ...existingServices]) {
      if (s && s.id && !removedIds.has(s.id) && !seen.has(s.id)) { seen.add(s.id); out.push(s); }
    }
    return out;
  })();
  // Which of the listed services were added during THIS run (so only those get
  // a remove button — existing ones are already saved and stay).
  const savedThisRunIds = new Set(savedServices.map((s) => s.id));
  const canContinue = preset ? formValid : flowServices.length > 0;

  const continueToFlow = useCallback(() => {
    const svc = commitCurrent();
    if (svc) {
      setSavedServices((prev) => [...prev, svc]);
      // Clear the form so going '← Back' from the flow step and clicking
      // Continue again can't re-commit (and re-save the key for) the same
      // service under a fresh id — the duplicate-on-back bug. Mirrors
      // addAnother(), which already resets after committing.
      resetForm();
    }
    // The just-committed service (if any) plus everything already available.
    const targets = svc ? [svc, ...flowServices] : flowServices;
    if (targets.length === 0) return;
    setFlowServiceId((prev) =>
      prev && targets.some((s) => s.id === prev) ? prev : targets[0].id,
    );
    setStep('preview');
  }, [commitCurrent, resetForm, flowServices]);

  const removeService = useCallback((id: string) => {
    onRemoveService?.(id);
    setRemovedIds((prev) => new Set([...prev, id]));
    setSavedServices((prev) => prev.filter((s) => s.id !== id));
    setFlowServiceId((prev) => (prev === id ? '' : prev));
  }, [onRemoveService]);

  if (!isOpen) return null;

  const flowSelected = flowServices.find((x) => x.id === flowServiceId) ?? flowServices[0];
  const preview = step === 'preview' && !!flowSelected;
  const footer = preview ? (
    <>
      <button type="button" onClick={() => setStep('service')} className="btn">Back</button>
      <button type="button" onClick={() => { onCreateStarterFlow(flowSelected); close(); }} className="btn btn-primary">
        Create {isImageService(flowSelected) ? 'image' : 'chat'} flow <ArrowRight size={14} />
      </button>
    </>
  ) : (
    <>
      {formValid ? (
        <button type="button" onClick={addAnother} className="btn"><Plus size={14} /> Add another</button>
      ) : (
        <button type="button" onClick={close} className="btn">Cancel</button>
      )}
      <button type="button" onClick={continueToFlow} disabled={!canContinue} className="btn btn-primary">
        {formValid ? 'Save and continue' : 'Continue'} <ArrowRight size={14} />
      </button>
    </>
  );

  return (
    <Dialog
      open
      onClose={close}
      title={preview ? 'Preview your flow' : 'Set up an AI flow'}
      description={preview
        ? 'Press Run on the canvas to enter a prompt. See the result in the output node and the Queue.'
        : inOaiy
          ? 'Use a model from OAIY or connect a local or cloud service.'
          : 'Choose a local or cloud service. Manage connections later in Settings → Services.'}
      icon={preview ? <Play size={16} /> : <Plug size={16} />}
      tone="accent"
      size="md"
      testId="welcome-wizard"
      footer={footer}
    >
      {!preview && (
        <AddServiceStep
          presets={PRESETS}
          presetId={presetId}
          onPresetChange={setPresetId}
          preset={preset}
          serviceName={serviceName}
          onServiceNameChange={setServiceName}
          endpoint={endpoint}
          onEndpointChange={changeEndpoint}
          apiKey={apiKey}
          onApiKeyChange={changeApiKey}
          use={use}
          onUseChange={changeUse}
          model={model}
          onModelChange={setModel}
          listed={listed}
          testState={testState}
          testMsg={testMsg}
          onTest={runTest}
          services={flowServices}
          savedThisRunIds={savedThisRunIds}
          providedKeyConstants={providedKeyConstants}
          onRemoveService={removeService}
        />
      )}
      {preview && (
        <StarterFlowStep
          services={flowServices}
          selectedId={flowServiceId || flowServices[0]?.id || ''}
          onSelect={setFlowServiceId}
        />
      )}
    </Dialog>
  );
}

// -------------------------------------------------------------------
// Step bodies — kept inline; each is small and only used here. The
// title, the progress and the buttons are the wizard's Dialog's.
// -------------------------------------------------------------------

/** A service's own icon (from its preset), or a plug. */
function ServiceIcon({ icon }: { icon?: string }) {
  return icon ? <span aria-hidden="true" className="shrink-0 text-base leading-none">{icon}</span> : <Plug size={15} className="shrink-0 text-content-faint" />;
}

function AddServiceStep(props: {
  presets: WizardPreset[];
  presetId: string;
  onPresetChange: (id: string) => void;
  preset: WizardPreset | undefined;
  serviceName: string;
  onServiceNameChange: (v: string) => void;
  endpoint: string;
  onEndpointChange: (v: string) => void;
  apiKey: string;
  onApiKeyChange: (v: string) => void;
  /** What the starter flow makes with it, where the provider can do more than one thing. */
  use: PresetUse;
  onUseChange: (use: PresetUse) => void;
  /** The model chosen, from `listed` (the provider's own list, once Test has asked for it). */
  model: string;
  onModelChange: (v: string) => void;
  listed: ListedModels | null;
  testState: 'idle' | 'testing' | 'ok' | 'err';
  testMsg: string | null;
  onTest: () => void;
  /** All services available (existing + added this run), deduped. */
  services: CustomService[];
  /** Ids of services added during this run — only those are removable. */
  savedThisRunIds: Set<string>;
  providedKeyConstants: Set<string>;
  onRemoveService: (id: string) => void;
}) {
  const {
    presets, presetId, onPresetChange, preset, serviceName, onServiceNameChange,
    endpoint, onEndpointChange, apiKey, onApiKeyChange, use, onUseChange, model, onModelChange, listed,
    testState, testMsg, onTest,
    services, savedThisRunIds, providedKeyConstants, onRemoveService,
  } = props;
  const offered = listed?.byUse[use] ?? [];
  // What the provider can do here, where it lists models for more than one thing (replies and pictures).
  const usesListed = preset ? preset.uses.filter((u) => (listed?.byUse[u.use] ?? []).length > 0) : [];

  const keyAlreadyProvided =
    !!preset?.apiKeyConstant && providedKeyConstants.has(preset.apiKeyConstant);

  const choice = (on: boolean) =>
    `flex min-w-0 items-center gap-2 rounded-[var(--r-ctl)] border p-2.5 text-left transition-colors ${
      on ? 'border-accent bg-accent/10' : 'border-edge-primary bg-surface-tertiary/40 hover:border-edge-strong'
    }`;

  return (
    <>
      {/* Services you already have — existing ones (detected) + any added this
          run. Reuse any of them in the starter flow; no need to re-add. */}
      {services.length > 0 && (
        <div className="flex flex-col gap-2">
          <span className="oaiy-label">Your services <span className="font-mono">{services.length}</span></span>
          <div className="flex flex-wrap gap-1.5">
            {services.map((svc) => {
              const removable = savedThisRunIds.has(svc.id);
              return (
                <span
                  key={svc.id}
                  className="inline-flex items-center gap-1.5 rounded-full border border-edge-primary bg-surface-tertiary/60 py-0.5 pl-2 pr-1 text-[12px] text-content-primary"
                >
                  <ServiceIcon icon={svc.icon} />
                  <span className="max-w-[14rem] truncate font-medium" title={svc.name}>{svc.name}</span>
                  {removable ? (
                    <button
                      type="button"
                      onClick={() => onRemoveService(svc.id)}
                      aria-label={`Remove ${svc.name}`}
                      className="grid h-4 w-4 place-items-center rounded-full text-content-faint hover:bg-signal-danger/10 hover:text-signal-danger-ink"
                    >
                      <X size={11} />
                    </button>
                  ) : svc.group === 'engine' ? (
                    <span className="oaiy-pill ok" title="One of OAIY’s own models">In OAIY</span>
                  ) : (
                    <span className="oaiy-pill ok" title="Already saved">Saved</span>
                  )}
                </span>
              );
            })}
          </div>
          <p className="oaiy-help faint">
            Continue to choose a saved service or add another below.
          </p>
        </div>
      )}

      {/* Preset picker */}
      <div className="flex flex-col gap-1.5">
        <span className="oaiy-label">{services.length > 0 ? 'Add another' : 'Pick a service'}</span>
        <div className="grid grid-cols-[repeat(auto-fit,minmax(136px,1fr))] gap-2">
          {presets.map((p) => {
            const selected = p.id === presetId;
            const Icon = PRESET_ICONS[p.icon];
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onPresetChange(selected ? '' : p.id)}
                aria-pressed={selected}
                className={choice(selected)}
                title={p.hint}
              >
                {/* (a line icon, as everywhere else in the editor: the tiles were emoji, and so was the node they made) */}
                <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-[var(--r-sm)] ${selected ? 'bg-accent/15 text-accent' : 'bg-surface-tertiary text-content-secondary'}`} aria-hidden="true"><Icon size={15} /></span>
                <span className="min-w-0">
                  <span className="block text-[12.5px] font-semibold leading-snug text-content-primary">{p.label}</span>
                  {services.some((s) => p.uses.some((u) => u.endpoint === s.endpoint))
                    ? <span className="block text-[11px] text-signal-green">added</span>
                    : p.needsApiKey
                      ? <span className="block text-[11px] text-signal-amber">needs a key</span>
                      : <span className="block text-[11px] text-signal-green">local</span>}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Form — only when a preset is selected */}
      {preset && (
        <div className="flex flex-col gap-3 rounded-[var(--r-ctl)] border border-edge-primary bg-surface-tertiary/40 p-3">
          <p className="oaiy-help faint">{preset.hint}</p>
          <label className="oaiy-field" htmlFor="wizard-service-name">
            <span>Name</span>
            <input
              id="wizard-service-name"
              type="text"
              value={serviceName}
              onChange={(e) => onServiceNameChange(e.target.value)}
              placeholder="A name of your own"
              className="oaiy-input"
            />
          </label>
          {/* (the key before Test, which needs it to ask the provider what it has) */}
          {preset.needsApiKey && (
            <div className="oaiy-field">
              <label htmlFor="wizard-api-key" className="oaiy-label">
                API key{' '}
                {preset.apiKeyDocsUrl && (
                  <a href={preset.apiKeyDocsUrl} target="_blank" rel="noopener noreferrer" className="normal-case tracking-normal text-accent underline">
                    (get one)
                  </a>
                )}
              </label>
              <input
                id="wizard-api-key"
                type="password"
                value={apiKey}
                onChange={(e) => onApiKeyChange(e.target.value)}
                placeholder={keyAlreadyProvided ? 'Already saved: leave blank to reuse it' : 'Your key (kept in this browser, never sent to oaiy.com)'}
                autoComplete="off"
                spellCheck={false}
                className="oaiy-input mono"
              />
              <p className="oaiy-help faint">
                {keyAlreadyProvided ? (
                  <><code className="oaiy-code">{preset.apiKeyConstant}</code> is already set from another service: leave this blank to reuse it.</>
                ) : (
                  <>Saved as <code className="oaiy-code">{preset.apiKeyConstant}</code> in your project. Change it later in <strong>Settings → API keys</strong>.</>
                )}
              </p>
            </div>
          )}
          <div className="oaiy-field">
            <label htmlFor="wizard-endpoint" className="oaiy-label">Address</label>
            <div className="flex gap-2">
              <input
                id="wizard-endpoint"
                type="text"
                value={endpoint}
                onChange={(e) => onEndpointChange(e.target.value)}
                placeholder="https://…"
                className="oaiy-input mono flex-1"
              />
              <button
                type="button"
                onClick={onTest}
                disabled={!endpoint || testState === 'testing'}
                className="btn"
                title="Ask the provider for its models: that it answers shows the address and the key work"
              >
                {testState === 'testing' ? 'Testing…' : 'Test'}
              </button>
            </div>
            {testMsg && (
              <p className={testState === 'ok' ? 'oaiy-ok-text' : 'oaiy-error-text'} role="status">
                {testMsg}
              </p>
            )}
          </div>
          {/* What to make with it, where its key lists models for more than one thing. */}
          {usesListed.length > 1 && (
            <div className="oaiy-field">
              <span className="oaiy-label">Make</span>
              <div className="flex gap-2" role="group" aria-label="What the starter flow makes">
                {usesListed.map((u) => (
                  <button key={u.use} type="button" aria-pressed={u.use === use} onClick={() => onUseChange(u.use)} className={`btn btn-sm ${u.use === use ? 'btn-primary' : ''}`}>
                    {u.use === 'image' ? <><ImageIcon size={13} /> Pictures</> : <><MessageSquare size={13} /> Replies</>}
                  </button>
                ))}
              </div>
            </div>
          )}
          {/* The model: the provider's own list, once Test has asked for it. Nothing is filled in before. */}
          <div className="oaiy-field">
            <label htmlFor="wizard-model" className="oaiy-label">Model</label>
            <select
              id="wizard-model"
              value={model}
              onChange={(e) => onModelChange(e.target.value)}
              disabled={offered.length === 0}
              className="oaiy-select"
            >
              <option value="">
                {offered.length > 0
                  ? 'Choose a model'
                  : testState === 'testing'
                    ? `Asking ${preset.label} for its models…`
                    : listed
                      ? 'No models listed'
                      : `Press Test to list ${preset.label}’s models`}
              </option>
              {offered.map((id) => <option key={id} value={id}>{id}</option>)}
            </select>
            {offered.length > 0 && !model && <p className="oaiy-help faint">The starter flow is built with the one you choose.</p>}
          </div>
        </div>
      )}
    </>
  );
}

function StarterFlowStep(props: {
  services: CustomService[];
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  const { services, selectedId, onSelect } = props;
  const selected = services.find((s) => s.id === selectedId) ?? services[0];
  const image = selected ? isImageService(selected) : false;
  const serviceName = selected?.name ?? 'your service';

  const chain = [
    { icon: <FileText size={17} />, tone: 'bg-signal-green/15 text-signal-green', name: 'Text input', note: 'Your prompt' },
    { icon: <Plug size={17} />, tone: 'bg-accent/12 text-accent', name: 'Service call', note: serviceName },
    { icon: image ? <ImageIcon size={17} /> : <MessageSquare size={17} />, tone: 'bg-signal-cyan/15 text-signal-cyan', name: 'Output', note: image ? 'The image' : 'The response' },
  ];

  return (
    <>
      {/* Service picker — only when there's a choice */}
      {services.length > 1 && (
        <div className="flex flex-col gap-1.5">
          <span className="oaiy-label">Which service?</span>
          <div className="grid grid-cols-2 gap-2">
            {services.map((s) => {
              const sel = s.id === selected?.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSelect(s.id)}
                  aria-pressed={sel}
                  className={`flex min-w-0 items-center gap-2 rounded-[var(--r-ctl)] border p-2 text-left transition-colors ${
                    sel ? 'border-accent bg-accent/10' : 'border-edge-primary bg-surface-tertiary/40 hover:border-edge-strong'
                  }`}
                >
                  <ServiceIcon icon={s.icon} />
                  <span className="truncate text-[12.5px] font-semibold text-content-primary">{s.name}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Tiny preview of the chain */}
      <div className="flex items-center justify-between gap-2 rounded-[var(--r-ctl)] border border-edge-primary bg-surface-tertiary/40 p-4">
        {chain.map((c, i) => (
          <div key={c.name} className="contents">
            {i > 0 && <ArrowRight size={16} className="shrink-0 text-content-faint" />}
            <div className="min-w-0 flex-1 text-center">
              <div className={`mx-auto grid h-10 w-10 place-items-center rounded-[var(--r-ctl)] ${c.tone}`}>{c.icon}</div>
              <div className="mt-1 text-[12px] font-semibold text-content-primary">{c.name}</div>
              <div className="truncate text-[11px] text-content-faint" title={c.note}>{c.note}</div>
            </div>
          </div>
        ))}
      </div>

      {services.length === 0 && (
        <p className="oaiy-warn-text">
          No services yet: go back and add one, or skip for now.
        </p>
      )}
    </>
  );
}
