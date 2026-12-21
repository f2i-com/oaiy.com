import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { AokieDownloads } from './AokieDownloads';
import { Check, Download, FileArchive, FolderOpen, Link2, Loader2, Package, Plug, ShieldCheck, Sparkles } from 'lucide-react';
import {
  agentPreferences,
  appConfig,
  codex,
  DESKTOP_LAUNCH,
  engineRecommendation,
  engines,
  isTauri,
  link,
  pairing,
  plugins as pluginsApi,
  setup as setupApi,
  type AgentModelSource,
  type CatalogPlugin,
  type FirstRunState,
  type PluginRecord,
} from './api';
import { askAgent, useControlSettings } from './AgentAccess';
import type { ProviderPick } from './AgentProviderPicker';
import PluginWizard from './PluginSetup';
import type { PluginNavTarget } from './PluginScreenPage';
import {
  aiReady,
  catalogNote,
  chosenNotInstalled,
  currentStepId,
  firstRunPosition,
  firstRunProgress,
  firstRunSteps,
  initialAiChoice,
  inTheRest,
  localModelLine,
  readSetup,
  recommendationOrFallback,
  withCodexAsItIs,
  type FirstRunStep,
} from './setupFlow';
import { AgentStep, HandoffStep, modelLineText, YourAiStep } from './SetupEssentials';
import { answered, errorText, RetryLine, StepFooter, StepHeader, usePoll, WizardFrame, type EngineAction } from './SetupParts';
import { useToast } from './Toasts';
import { useLiveSetup } from './useLiveSetup';
import { refetchModules } from './useModules';
import { refetchSetup, saveFirstRun, useSetupError, useSetupState } from './useSetupState';

/**
 * The setup page: the first-run wizard, or one plugin's own wizard.
 *
 * First run is the essentials: welcome; your AI (a language model on this
 * computer, or ChatGPT, the recommended one first, or an AI provider such as
 * LM Studio); what the Agent may change
 * (one switch); then "Continue with the Agent", which hands the person to the
 * Agent to set up the rest in a chat. "Set up the rest myself" goes on step by
 * step instead: plugins to install, each chosen plugin's own setup, connecting
 * an app, done. It keeps its place on the desktop, so it can be left and
 * resumed, and every step can be skipped.
 */

export type SetupNav = PluginNavTarget | 'connections' | 'settings';

interface Props {
  /** A plugin's own wizard; null: the first-run wizard. */
  pluginId: string | null;
  /** Open at this step (a navigation from the desktop asked for it). */
  step?: string | null;
  /** Leave the page (it keeps its place). */
  onExit: () => void;
  onNavigate: (view: SetupNav) => void;
}

export default function SetupPage({ pluginId, step, onExit, onNavigate }: Props) {
  if (pluginId) {
    return <PluginWizard key={pluginId} pluginId={pluginId} initialStep={step ?? undefined} layout="page" onFinished={onExit} onLeave={onExit} onNavigate={onNavigate} />;
  }
  return <FirstRunWizard initialStep={step ?? null} onExit={onExit} onNavigate={onNavigate} />;
}

function FirstRunWizard({ initialStep, onExit, onNavigate }: { initialStep: string | null; onExit: () => void; onNavigate: (view: SetupNav) => void }) {
  const toast = useToast();
  const state = useSetupState();
  const setupError = useSetupError();
  const [plugins, refreshPlugins] = usePoll(() => pluginsApi.list().then((s) => s.plugins), 3000);
  const [catalog, refreshCatalog, catalogError] = usePoll(() => engines.catalog(), 3000);
  const [codexStatus, refreshCodex] = usePoll(() => codex.status(), 5000);
  const [paired] = usePoll(() => pairing.paired().then((p) => p.paired), 4000);
  const [linked] = usePoll(() => link.status().then((l) => l.linked), 8000);
  const [recAnswer, , recError] = usePoll(() => engineRecommendation().then((v) => ({ v })), 20000);
  const [prefsAnswer, refreshPrefs, prefsError] = usePoll(() => agentPreferences.get().then((v) => ({ v })), 10000);
  const control = useControlSettings();
  const live = useLiveSetup(plugins, state);
  const codexOn = codexStatus?.connected === true;
  const prefs = answered(prefsAnswer, prefsError);

  // The recommendation, or (a desktop without it, or one that cannot work it out now) local if Engines has a model chosen.
  const recommendation = answered(recAnswer, recError);
  // Until the computer has said what it has, nothing is recommended: the engines take a while to start, and a guess
  // made from their silence ("ChatGPT") was replaced a few seconds later ("On this computer"), with the chosen tile
  // and the main button changing under the pointer. A guess is made only once something has answered (the catalogue),
  // or after half a minute of nothing (engines that are not coming).
  const [waitedLongEnough, setWaitedLongEnough] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setWaitedLongEnough(true), 30_000);
    return () => window.clearTimeout(timer);
  }, []);
  const looking = !recommendation && !catalog && !waitedLongEnough;
  const given = looking ? null : recommendation ? recommendation : (recommendation === null || recError) && (catalog || catalogError) ? recommendationOrFallback(null, catalog, codexOn) : null;
  // (never ChatGPT where Codex is not installed: a first-timer was handed its sign-in, failing, with Next held)
  const rec = given && withCodexAsItIs(given, codexStatus);

  /** "Set up the rest myself" was chosen (or a navigation, or the record's place, is in the rest). */
  const asked = initialStep ? currentStepId(initialStep) : null;
  const [rest, setRest] = useState(() => inTheRest(asked));
  const [aiChoice, setAiChoice] = useState<AgentModelSource | null>(null);
  const choice = aiChoice ?? (rec && prefs !== undefined ? initialAiChoice(rec, prefs, catalog) : null);
  // The provider and model chosen here; until then, the ones the Agent is on.
  const [picked, setPicked] = useState<ProviderPick | null>(null);
  const onProvider = prefs?.model.source === 'provider' && prefs.model.provider && prefs.model.model ? prefs.model : null;
  const providerPick = picked ?? (onProvider ? { provider: onProvider.provider!, model: onProvider.model!, name: prefs?.providerName ?? onProvider.provider! } : null);

  const guide = useMemo(() => ({ codexConnected: codexOn, runtime: null, providers: null, services: null, plugins, connected: paired }), [codexOn, plugins, paired]);
  const steps = useMemo(
    () => firstRunSteps({ state, plugins, catalog, guide, linked: linked === true, prefs, rest, live }),
    [state, plugins, catalog, guide, linked, prefs, rest, live],
  );

  // Opens where it was left (or where a navigation asked); after that it follows the person.
  const [currentId, setCurrentId] = useState<string | null>(null);
  useEffect(() => {
    if (currentId !== null || !state) return;
    // Left in the rest: it stays shown when the person goes back to an essential step.
    if (inTheRest(state.firstRun.position)) setRest(true);
    setCurrentId(asked && steps.some((s) => s.id === asked) ? asked : steps[firstRunPosition(steps, state.firstRun.position)].id);
  }, [currentId, state, steps, asked]);
  const index = Math.max(0, steps.findIndex((s) => s.id === currentId));
  const current = steps[index];
  // The plugins OAIY knows how to install: asked while the Plugins step shows (and Done, which names any not installed).
  const [pluginCatalog, refreshPluginCatalog, pluginCatalogError] = usePoll(
    () => setupApi.catalog().then((c) => c.plugins),
    10000,
    current?.id === 'plugins' || current?.id === 'done',
  );

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  /** What there is to do for the language model offered on "Your AI" (download it; it is downloading): the footer's button. */
  const [engineAction, setEngineAction] = useState<EngineAction | null>(null);

  /** Save the first-run part of the record (its place, skips, choices): on the newest record, one save after another. */
  const save = useCallback(async (change: Partial<FirstRunState> | ((now: FirstRunState) => Partial<FirstRunState>)) => {
    await saveFirstRun(change);
  }, []);

  const goTo = (id: string) => {
    if (inTheRest(id)) setRest(true);
    setCurrentId(id);
    setError(null);
    void save({ position: id }).catch(() => undefined);
  };
  const go = (i: number) => {
    const target = steps[Math.max(0, Math.min(steps.length - 1, i))];
    if (target) goTo(target.id);
  };
  const skip = () => {
    const skippedId = current.id;
    const target = steps[Math.min(steps.length - 1, index + 1)];
    setCurrentId(target.id);
    void save((now) => ({ skipped: [...new Set([...now.skipped.map(currentStepId), skippedId])], position: target.id })).catch((e) => setError(errorText(e)));
  };
  const finish = async () => {
    setBusy(true);
    try {
      await save({ finished: true, position: 'done' });
      toast.push({ kind: 'success', title: 'OAIY is set up', body: 'Setup is in Settings whenever you want to run it again.' });
      onExit();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  /** The Agent's model follows the choice made here (a desktop that keeps none has nothing to set). */
  const commitAi = async (source: AgentModelSource) => {
    // (not read, or not readable now: nothing is decided on a guess)
    if (prefs === undefined) throw new Error(prefsError ? `its settings could not be read (${prefsError}): try again` : 'its settings are still being read: try again in a moment');
    if (!prefs) return;
    if (source === 'provider') {
      const pick = providerPick;
      if (!pick || (prefs.model.source === 'provider' && prefs.model.provider === pick.provider && prefs.model.model === pick.model)) return;
      await agentPreferences.set({ model: { source: 'provider', provider: pick.provider, model: pick.model } });
    } else {
      if (prefs.model.source === source) return;
      await agentPreferences.set({ model: { source } });
    }
    await refreshPrefs();
  };
  const signedIn = () => {
    void refreshCodex();
    setAiChoice('chatgpt');
    // Signed in to ChatGPT here: the Agent thinks with it (Codex's default model).
    if (prefs && prefs.model.source !== 'chatgpt')
      void agentPreferences
        .set({ model: { source: 'chatgpt' } })
        .then(() => refreshPrefs())
        .catch((e) => setError(`The Agent is not set to use ChatGPT: ${errorText(e)}`));
  };

  /** The essentials are done: the Agent sets up the rest, in a "Set up OAIY" conversation. */
  const continueWithAgent = async () => {
    setBusy(true);
    try {
      await save({ finished: true, position: 'handoff' });
    } catch (e) {
      setError(errorText(e));
      setBusy(false);
      return;
    }
    onNavigate('agent');
    const asked = await askAgent('setupWithAgent');
    setBusy(false);
    if (asked) {
      toast.push({ kind: 'success', title: 'The essentials are set up', body: 'The Agent takes it from here. Setup is in Settings whenever you want it again.' });
    } else {
      // (the Agent page did not take the request: the person asks it themselves)
      toast.push({
        kind: 'error',
        title: 'The Agent did not start setting up OAIY',
        body: 'Ask it to “set up OAIY” in a new chat, or run setup again from Settings.',
        timeoutMs: 0,
      });
    }
  };

  const toggleChosen = async (id: string, on: boolean) => {
    await save((now) => {
      const chosen = new Set(now.chosenPlugins);
      if (on) chosen.add(id);
      else chosen.delete(id);
      return { chosenPlugins: [...chosen] };
    }).catch((e) => setError(errorText(e)));
  };

  const installed = async (id: string) => {
    await Promise.all([refreshPlugins(), refetchModules()]);
    await toggleChosen(id, true);
  };

  if (!state || !current) {
    return (
      <div className="setup-page">
        {!state && setupError ? (
          <RetryLine message={`Setup could not be read: ${setupError}`} onRetry={() => void refetchSetup()} />
        ) : (
          <p className="form-hint">Loading setup…</p>
        )}
      </div>
    );
  }

  const progress = firstRunProgress(steps);
  const isPlugin = current.id.startsWith('plugin:') && !!current.pluginId;
  const kicker = `Step ${index + 1} of ${steps.length}`;
  const nextStep = () => go(index + 1);
  const ready = aiReady({ catalog, prefs, codexConnected: codexOn });
  const line = localModelLine(rec, catalog);

  let content: ReactNode;
  let footer: ReactNode = null;
  const status = error ? <span className="card-warn">{error}</span> : current.state === 'done' ? <span className="setup-ok"><Check size={13} /> Done</span> : current.optional ? 'Optional' : null;
  switch (current.id) {
    case 'ai': {
      const chosenReady = choice === 'engine' ? line.kind === 'chosen' : choice === 'chatgpt' ? codexOn : choice === 'provider' ? !!providerPick : false;
      // (the Agent's settings not readable now: said, with a way to ask again, rather than a choice missing)
      const prefsLine = prefs === undefined && prefsError ? <RetryLine message={`The Agent’s settings could not be read: ${prefsError}`} onRetry={() => void refreshPrefs()} /> : null;
      content = (
        <>
          {prefsLine}
          <YourAiStep
            kicker={kicker}
            state={current.state}
            rec={rec}
            catalog={catalog}
            codex={codexStatus}
            choice={choice}
            onChoose={setAiChoice}
            onCatalogChanged={() => void refreshCatalog()}
            onSignedIn={signedIn}
            onOpenEngines={() => onNavigate('engines')}
            providerPick={providerPick}
            onProviderPick={prefs ? setPicked : undefined}
            providerPending={prefs === undefined && !prefsError}
            onEngineAction={setEngineAction}
          />
        </>
      );
      // The footer's button is the next thing to do. On this computer with no model yet, that is the download, by
      // the model's name and size; while it downloads, how far it is; and Next once there is a model.
      const engine = choice === 'engine' && !chosenReady ? engineAction : null;
      const waiting =
        !choice
          ? rec
            ? 'Choose one above to go on'
            : 'Looking at this computer…'
          : choice === 'chatgpt'
          ? codexStatus?.available === false
            ? 'Install the Codex app to use ChatGPT'
            : 'Sign in with ChatGPT above to use it'
          : choice === 'provider'
            ? 'Connect a provider above and choose its model'
            : engine
              ? 'Next opens when the download finishes. You can go on and come back.'
              : 'Choose a language model in Engines to go on';
      const goOn = () => {
        if (!choice) return;
        setBusy(true);
        void commitAi(choice)
          .then(nextStep, (e) => setError(`The Agent’s model was not saved: ${errorText(e)}`))
          .finally(() => setBusy(false));
      };
      footer = (
        <StepFooter
          onBack={index > 0 ? () => go(index - 1) : undefined}
          status={status ?? (chosenReady ? null : waiting)}
          onSkip={chosenReady ? undefined : skip}
          onNext={engine?.kind === 'download' ? engine.run : goOn}
          nextLabel={engine ? engine.label : 'Next'}
          nextIcon={engine?.kind === 'download' ? <Download size={14} /> : engine ? <Loader2 size={14} className="spin" /> : undefined}
          nextDisabled={engine ? engine.kind === 'downloading' : !chosenReady}
          busy={busy || (engine?.busy ?? false)}
        />
      );
      break;
    }
    case 'agent':
      content = <AgentStep kicker={kicker} state={current.state} control={control} />;
      footer = <StepFooter onBack={() => go(index - 1)} status={status} onNext={nextStep} />;
      break;
    case 'handoff': {
      const source = prefs?.model.source ?? (line.kind === 'chosen' ? 'engine' : codexOn ? 'chatgpt' : null);
      const aiLine =
        source === 'chatgpt'
          ? `ChatGPT${codexStatus?.email ? `, signed in as ${codexStatus.email}` : ''}.`
          : source === 'provider' && prefs?.model.provider
            ? `${prefs.providerName ?? prefs.model.provider}: ${prefs.model.model}.`
            : line.kind === 'chosen'
              ? `On this computer: ${line.name}, chosen in Engines.`
              : modelLineText(line);
      content = (
        <HandoffStep
          kicker={kicker}
          state={current.state}
          aiLine={aiLine}
          aiReady={ready}
          mayChange={control.settings === undefined ? null : control.settings === null ? true : control.settings.agentMayChange}
          onPick={(id) => goTo(id)}
        />
      );
      footer = (
        <StepFooter
          onBack={() => go(index - 1)}
          status={status ?? (ready ? null : 'Your AI is not set up yet')}
          onSkip={() => goTo('plugins')}
          skipLabel="Set up the rest myself"
          onNext={() => void continueWithAgent()}
          nextLabel="Continue with the Agent"
          busy={busy}
        />
      );
      break;
    }
    case 'plugins': {
      const chosen = state.firstRun.chosenPlugins;
      // (a ticked plugin not installed has no setup to follow: Next waits, and says why, rather than drop it unsaid)
      const missing = chosenNotInstalled(chosen, plugins, pluginCatalog);
      content = (
        <PluginsStep
          kicker={kicker}
          state={current.state}
          chosen={chosen}
          plugins={plugins}
          catalog={pluginCatalog}
          catalogError={pluginCatalogError}
          onRefreshCatalog={() => void refreshPluginCatalog()}
          onToggle={(id, on) => void toggleChosen(id, on)}
          onInstalled={(id) => void installed(id)}
        />
      );
      footer = (
        <StepFooter
          onBack={() => go(index - 1)}
          status={
            error ? (
              status
            ) : missing.length ? (
              <span className="card-warn">{`${missing.join(' and ')} ${missing.length === 1 ? 'is' : 'are'} ticked but not installed: install ${missing.length === 1 ? 'it' : 'them'}, or untick ${missing.length === 1 ? 'it' : 'them'}, to go on.`}</span>
            ) : (
              status ?? (chosen.length ? `${chosen.length} chosen` : 'None chosen: plugins can be added any time')
            )
          }
          onNext={() => (chosen.length ? nextStep() : skip())}
          nextDisabled={missing.length > 0}
        />
      );
      break;
    }
    case 'connect':
      content = <ConnectStep kicker={kicker} state={current.state} paired={paired} linked={linked === true} onNavigate={onNavigate} />;
      footer = <StepFooter onBack={() => go(index - 1)} status={status} onSkip={current.state === 'done' ? undefined : skip} onNext={nextStep} />;
      break;
    case 'done':
      content = <DoneStep kicker={kicker} steps={steps} notInstalled={chosenNotInstalled(state.firstRun.chosenPlugins, plugins, pluginCatalog)} onPick={(i) => go(i)} />;
      footer = <StepFooter onBack={() => go(index - 1)} status={status} onNext={() => void finish()} nextLabel="Finish setup" busy={busy} />;
      break;
    default:
      if (isPlugin) {
        content = (
          <PluginWizard
            key={current.pluginId}
            pluginId={current.pluginId!}
            layout="embedded"
            onFinished={nextStep}
            onLeave={onExit}
            onBackOut={() => go(index - 1)}
            onSkipOut={skip}
            onNavigate={onNavigate}
          />
        );
      }
  }

  const inRest = steps.some((s) => s.id === 'plugins');
  return (
    <WizardFrame
      title="Set up OAIY"
      subtitle={
        inRest
          ? 'Your AI, the Agent, then your plugins and apps, step by step. Leave any time: setup keeps its place.'
          : 'Choose your AI and what the Agent may do; then the Agent sets up the rest with you. Leave any time: setup keeps its place.'
      }
      progress={progress}
      rail={steps.map((s) => ({ id: s.id, title: s.title, hint: s.hint, state: s.state, optional: s.optional }))}
      current={index}
      onPick={go}
      railLabel="Setup steps"
      onLeave={onExit}
      flush={isPlugin}
      footer={footer}
    >
      {content}
    </WizardFrame>
  );
}

// ---------------------------------------------------------------------------
// The rest, by hand: plugins, connecting an app, done
// ---------------------------------------------------------------------------

function PluginsStep({
  kicker,
  state,
  chosen,
  plugins,
  catalog,
  catalogError,
  onRefreshCatalog,
  onToggle,
  onInstalled,
}: {
  kicker: string;
  state: FirstRunStep['state'];
  chosen: string[];
  plugins: PluginRecord[] | null;
  catalog: CatalogPlugin[] | null;
  catalogError: string | null;
  onRefreshCatalog: () => void;
  onToggle: (id: string, on: boolean) => void;
  onInstalled: (id: string) => void;
}) {
  const others = (plugins ?? []).filter((p) => !(catalog ?? []).some((c) => c.id === p.id));
  const installedNow = (id: string) => {
    onRefreshCatalog();
    onInstalled(id);
  };
  // One install box at a time: a ticked plugin's own, while it is not installed; else one for any other plugin, closed.
  const ownBoxOpen = (catalog ?? []).some((c) => chosen.includes(c.id) && !c.installed && !plugins?.some((p) => p.id === c.id));
  return (
    <div className="setup-plugins">
      <StepHeader
        kicker={kicker}
        title="Plugins"
        state={state}
        description="Plugins bring devices and services to OAIY, such as your business phone. Tick the ones to set up: each one's own setup follows, step by step."
      />
      {catalogError && !catalog && <RetryLine message={`The plugin list could not be read: ${catalogError}`} onRetry={onRefreshCatalog} />}
      <div className="setup-plugin-list">
        {(catalog ?? []).map((c) => (
          <CatalogCard key={c.id} entry={c} record={plugins?.find((p) => p.id === c.id) ?? null} chosen={chosen.includes(c.id)} onToggle={onToggle} onInstalled={installedNow} />
        ))}
        {others.map((p) => {
          const setup = readSetup(p);
          return (
            <div key={p.id} className={`setup-plugin${chosen.includes(p.id) ? ' is-chosen' : ''}`}>
              <label className="setup-plugin-tick">
                <input type="checkbox" checked={chosen.includes(p.id)} disabled={!setup} onChange={(e) => onToggle(p.id, e.target.checked)} />
                <span className="sr-only">Set up {p.manifest?.name ?? p.id}</span>
              </label>
              <div className="setup-plugin-body">
                <strong>
                  {p.manifest?.name ?? p.id} <span className="badge badge-ok">Installed{p.manifest?.version ? ` v${p.manifest.version}` : ''}</span>
                </strong>
                {p.manifest?.description && <p>{p.manifest.description}</p>}
                {!setup && <small className="form-hint">It has nothing to set up.</small>}
              </div>
            </div>
          );
        })}
      </div>
      {!ownBoxOpen && (
        <details className="setup-other-plugin">
          <summary>Another plugin, from a file or folder on this computer</summary>
          <FolderInstall
            hint="A plugin folder, .zip or .tar.gz on this computer. Installing a plugin installs code this computer runs: install only plugins you trust."
            onInstalled={installedNow}
          />
        </details>
      )}
    </div>
  );
}

function CatalogCard({
  entry,
  record,
  chosen,
  onToggle,
  onInstalled,
}: {
  entry: CatalogPlugin;
  record: PluginRecord | null;
  chosen: boolean;
  onToggle: (id: string, on: boolean) => void;
  onInstalled: (id: string) => void;
}) {
  const installed = !!record || entry.installed;
  return (
    <div className={`setup-plugin${chosen ? ' is-chosen' : ''}`}>
      <label className="setup-plugin-tick">
        <input type="checkbox" checked={chosen} onChange={(e) => onToggle(entry.id, e.target.checked)} />
        <span className="sr-only">Set up {entry.name}</span>
      </label>
      <div className="setup-plugin-body">
        <strong>
          {entry.name}
          {installed ? (
            <span className="badge badge-ok">Installed{entry.installedVersion ? ` v${entry.installedVersion}` : ''}</span>
          ) : (
            <span className="badge badge-neutral">Not installed</span>
          )}
        </strong>
        <small className="setup-plugin-meta">
          {entry.plugin ?? entry.id}
          {entry.publisher ? ` · by ${entry.publisher}` : ''}
        </small>
        {entry.description && <p>{entry.description}</p>}
        {((entry.provides?.length ?? 0) > 0 || entry.needs) && (
          <div className="setup-chips">
            {entry.provides?.map((m) => (
              <span key={m} className="setup-chip">
                Brings the {m === 'phone' ? 'phone' : m === 'calendar' ? 'Calendar' : m}
              </span>
            ))}
            {entry.needs && <span className="setup-chip is-need">Needs: {entry.needs}</span>}
          </div>
        )}
        {!installed && chosen && entry.id === 'aokie' && !entry.source.path && <AokieDownloads />}
        {!installed && chosen && (
          <FolderInstall compact initial={entry.source.path ?? ''} hint={entry.source.path ? `Found on this computer.` : catalogNote(entry.source)} onInstalled={onInstalled} expectId={entry.id} />
        )}
        {!installed && !chosen && <small className="form-hint">Tick it to install it{entry.source.path ? ' (found on this computer)' : ' from a file or folder'}.</small>}
      </div>
    </div>
  );
}

/** Install from a folder (or a .zip or .tar.gz) on this computer, through the plugin install route. */
function FolderInstall({
  title,
  hint,
  initial = '',
  compact,
  expectId,
  onInstalled,
}: {
  title?: string;
  hint?: string;
  initial?: string;
  compact?: boolean;
  expectId?: string;
  onInstalled: (id: string) => void;
}) {
  const toast = useToast();
  const [path, setPath] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setPath((p) => p || initial), [initial]);
  const browseFile = async () => {
    try {
      const picked = await appConfig.pickPluginArchive();
      if (picked) {
        setPath(picked);
        setError(null);
      }
    } catch (e) {
      setError(errorText(e));
    }
  };
  const browseFolder = async () => {
    try {
      const picked = await appConfig.pickFolder();
      if (picked) {
        setPath(picked);
        setError(null);
      }
    } catch (e) {
      setError(errorText(e));
    }
  };
  const install = async () => {
    const source = path.trim();
    if (!source) return;
    setBusy(true);
    setError(null);
    try {
      const out = await pluginsApi.install(source);
      if (expectId && out.id !== expectId) toast.push({ kind: 'info', title: `That package held ${out.name}`, body: `Installed it as ${out.id}.` });
      toast.push({ kind: 'success', title: out.replaced ? `Updated ${out.name} to v${out.version}` : `Installed ${out.name} v${out.version}` });
      onInstalled(out.id);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form
      className={compact ? 'setup-folder is-compact' : 'setup-folder'}
      onSubmit={(e) => {
        e.preventDefault();
        void install();
      }}
    >
      {title && <h3 className="section-title">{title}</h3>}
      <div className="setup-folder-row">
        <input
          type="text"
          placeholder="The plugin’s folder, .zip or .tar.gz"
          value={path}
          disabled={busy}
          aria-label="Plugin folder, .zip or .tar.gz"
          onChange={(e) => { setPath(e.target.value); setError(null); }}
        />
        {isTauri() && !DESKTOP_LAUNCH.isolated && (
          <>
            <button type="button" className="btn" disabled={busy} onClick={() => void browseFile()}>
              <FileArchive size={14} /> Choose file
            </button>
            <button type="button" className="btn" disabled={busy} onClick={() => void browseFolder()}>
              <FolderOpen size={14} /> Choose folder
            </button>
          </>
        )}
        <button type="submit" className="btn btn-primary" disabled={busy || !path.trim()}>
          {busy ? <Loader2 size={14} className="spin" /> : <Plug size={14} />} Install
        </button>
      </div>
      {hint && <small className="form-hint">{hint}</small>}
      {error && <p className="card-warn" role="alert">{error}</p>}
    </form>
  );
}

function ConnectStep({ kicker, state, paired, linked, onNavigate }: { kicker: string; state: FirstRunStep['state']; paired: Array<{ id: string; product: string; label?: string; origin?: string | null }> | null; linked: boolean; onNavigate: (v: SetupNav) => void }) {
  return (
    <div className="setup-connect">
      <StepHeader kicker={kicker} title="Connect an app" state={state} description="Optional. An app you approve, such as FormLogic, can run flows on this computer. It asks here, with a code to check, and you approve it." />
      <ol className="setup-instructions">
        <li>In FormLogic, open <strong>Connect your AI</strong> and choose OAIY desktop.</li>
        <li>Choose <strong>Connect</strong> there. A request with a code shows at the top of this page: approve it when the codes match.</li>
        <li>Back in FormLogic, choose your default provider and check the saved setup. Keep OAIY open while you use it.</li>
      </ol>
      <div className="setup-connected">
        <h3 className="section-title">Connected</h3>
        {paired === null ? (
          <p className="form-hint">Checking…</p>
        ) : paired.length === 0 && !linked ? (
          <p className="form-hint">Nothing yet.</p>
        ) : (
          <ul className="setup-perm-list">
            {linked && (
              <li>
                <Link2 size={15} aria-hidden />
                <span>
                  <strong>Your FormLogic account</strong>
                  <small>Linked: this computer can be used from your other devices.</small>
                </span>
              </li>
            )}
            {paired.map((a) => (
              <li key={a.id}>
                <ShieldCheck size={15} aria-hidden />
                <span>
                  <strong>{a.label ?? a.product}</strong>
                  {a.origin && <small className="setup-mono">{a.origin}</small>}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
      <p className="form-hint">
        To use this computer from another laptop or phone, link your FormLogic account in Connections.{' '}
        <button type="button" className="btn-tiny" onClick={() => onNavigate('connections')}>
          Open Connections
        </button>
      </p>
    </div>
  );
}

function DoneStep({ kicker, steps, notInstalled, onPick }: { kicker: string; steps: FirstRunStep[]; notInstalled: string[]; onPick: (i: number) => void }) {
  const counted = steps.filter((s) => s.id !== 'done' && s.id !== 'handoff');
  const left = counted.filter((s) => s.state !== 'done');
  return (
    <div className="setup-done">
      <StepHeader
        kicker={kicker}
        title={left.length ? 'Nearly there' : 'You’re set up'}
        description={left.length ? 'Finish now and come back to the rest any time: setup is in Settings, and the Overview keeps a card for what is left.' : 'OAIY is ready. Setup is in Settings whenever you want to run it again.'}
      />
      <ul className="setup-summary">
        {counted.map((s) => (
          <li key={s.id} className={`is-${s.state}`}>
            <span className="setup-summary-mark" aria-hidden>
              {s.state === 'done' ? <Check size={13} strokeWidth={2.6} /> : s.id === 'ai' ? <Sparkles size={13} /> : <Package size={13} />}
            </span>
            <span>
              <strong>{s.title}</strong>
              <small>
                {s.state === 'done'
                  ? 'Done'
                  : s.id === 'plugins' && notInstalled.length
                    ? `Ticked but not installed: ${notInstalled.join(' and ')}`
                    : s.state === 'skipped'
                      ? 'Skipped for now'
                      : s.optional
                        ? 'Optional, not done'
                        : 'Not done yet'}
              </small>
            </span>
            {s.state !== 'done' && (
              <button type="button" className="btn-tiny" onClick={() => onPick(steps.indexOf(s))}>
                Go to it
              </button>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
