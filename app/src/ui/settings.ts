/**
 * The AI settings dialog: add a provider (a local OpenAI-compatible server,
 * Anthropic, or any OpenAI-compatible API), pick its model, test it, and
 * choose which one the agent uses.
 */
import { testProvider } from '../agent/providers/aiProvider';
import { LOCAL_SERVERS, defaultBaseUrl, listModels, type ModelInfo } from '../agent/providers/providerConnection';
import type { LocalServerKind, ProviderConfig, ProviderType } from '../agent/providers/types';
import { contextWindow, detectContextWindow, formatTokens } from '../agent/context';
import { DEFAULT_AGENT_SETTINGS, INSTRUCTIONS_MAX, THINK_TOKENS_MAX, THINK_TOKENS_MIN, type AgentSettings } from '../settings';
import { EMPTY_MEDIA, OAIY_ORIGIN, defaultImageEditModel, discoverOaiy, listMediaModels, mediaAbilities, mergeDiscovered, originOf, type Discovery, type MediaPinKind, type MediaSettings } from '../agent/media';
import { newId } from '../vfs/projects';
import { looksOnLoad, pageHost } from '@oaiy/shared/capabilities/host';
import { HERE, IN_WINDOW, KEPT_HERE } from './where';
import { clear, h } from './dom';
import { icon } from './icons';
import { confirmAction } from './modal';
import { findOaiyTitle, oaiyFoundWords, oaiyStateOf, pairedTabWords } from './linkWords';

/** Say `text` in a form's note: as a warning (`warn`), or as what was found or done. */
function say(note: HTMLElement, text: string, warn = false): void {
  note.textContent = text;
  note.classList.toggle('warn', warn);
}

export interface SettingsResult {
  providers: ProviderConfig[];
  activeId: string | null;
  agent: AgentSettings;
  media: MediaSettings;
}

/**
 * The chat provider for an OAIY that was found, when none points there yet;
 * null when one does.
 */
export function oaiyProvider(providers: ProviderConfig[], found: Extract<Discovery, { state: 'found' }>): ProviderConfig | null {
  const there = providers.some((p) => {
    try {
      return p.baseUrl && originOf(p.baseUrl) === found.origin;
    } catch {
      return false;
    }
  });
  if (there || !found.llm.models.length) return null;
  return {
    id: newId(),
    type: 'local',
    serverKind: 'oaiy',
    name: 'OAIY',
    apiKey: '',
    baseUrl: found.origin,
    modelId: found.llm.default,
    // The model chosen in OAIY's Engines, whichever that is.
    followEngine: true,
    ...(found.llm.contextTokens && found.llm.default ? { detectedContext: { model: found.llm.default, tokens: found.llm.contextTokens, how: "OAIY's engine", at: Date.now() } } : {}),
  };
}

const KINDS: Array<{ value: string; label: string; type: ProviderType; serverKind?: LocalServerKind }> = [
  { value: 'ollama', label: 'Ollama (local)', type: 'local', serverKind: 'ollama' },
  { value: 'lmstudio', label: 'LM Studio (local)', type: 'local', serverKind: 'lmstudio' },
  { value: 'oaiy', label: 'OAIY (local: chat, images and video)', type: 'local', serverKind: 'oaiy' },
  { value: 'local-other', label: 'Other local OpenAI-compatible server (llama.cpp, vLLM…)', type: 'local', serverKind: 'other' },
  { value: 'anthropic', label: 'Anthropic API', type: 'anthropic' },
  { value: 'openai', label: 'OpenAI API', type: 'openai' },
  { value: 'custom', label: 'Other OpenAI-compatible API (OpenRouter, Groq, …)', type: 'custom' },
];

/** The kinds that are no product of their own ("Other local …", "Other … API"): one of them is told from another by where it is. */
const NAMED_BY_ADDRESS = new Set(['local-other', 'custom']);

/** An address's host as a person reads it ("localhost:8080"); '' for what is not an address. */
export function hostOf(address: string | undefined): string {
  try {
    return address ? new URL(address).host : '';
  } catch {
    return '';
  }
}

/**
 * A provider's name until the person gives it one: the product's where the kind is one (Ollama, LM Studio, OAIY, an
 * API by its company), and for any other server the host of its address. The kind's own words for those ("Other
 * local OpenAI-compatible server") filled the header's chip at any width and said nothing of which server it is.
 */
export function defaultProviderName(kind: string, baseUrl: string | undefined): string {
  const k = KINDS.find((x) => x.value === kind);
  if (NAMED_BY_ADDRESS.has(kind)) return hostOf(baseUrl) || (kind === 'custom' ? 'API' : 'Local server');
  return (k?.label ?? 'AI provider').replace(/ \(.*$/, '');
}

/** Whether a provider's name is one this dialog gave it (any kind's, or an address's host), so it follows the kind and the address still. */
function nameIsDefault(name: string, baseUrl: string | undefined): boolean {
  return !name || name === hostOf(baseUrl) || name === 'API' || name === 'Local server' || KINDS.some((x) => x.label.replace(/ \(.*$/, '') === name || x.label.startsWith(name));
}

/**
 * A provider's name as the header's chip and the list show it: its own, or, for one saved with the kind's long
 * words as its name (before names followed the address), the host of its address.
 */
export function providerLabel(p: Pick<ProviderConfig, 'name' | 'baseUrl'>): string {
  const longDefault = KINDS.some((k) => NAMED_BY_ADDRESS.has(k.value) && k.label.replace(/ \(.*$/, '') === p.name);
  return (longDefault && hostOf(p.baseUrl)) || p.name || hostOf(p.baseUrl) || '(unnamed)';
}

/** Whether the address typed is (at) the origin that was found: an empty one, or one that is not an address, is not. */
export function addressOf(typed: string, origin: string): boolean {
  if (!typed.trim()) return false;
  try {
    return originOf(typed) === origin;
  } catch {
    return false;
  }
}

/** What Forget OAIY leaves: nothing that was found, no address and no key for it. Whether the agent may use media stays as chosen. */
export function forgetOaiy(media: MediaSettings): MediaSettings {
  return { ...EMPTY_MEDIA, imageModels: [], videoModels: [], enabled: media.enabled };
}

function kindOf(p: ProviderConfig): string {
  if (p.type === 'local') return p.serverKind === 'lmstudio' ? 'lmstudio' : p.serverKind === 'ollama' ? 'ollama' : p.serverKind === 'oaiy' ? 'oaiy' : 'local-other';
  return p.type;
}

/** A media service as the dialog says it: OAIY's engines in words (their service is called oaiy-studio), another by its own name. */
export function serviceWords(service: string, version: string): string {
  if (/^oaiy/i.test(service)) return `OAIY's engines${version ? ` (version ${version})` : ''}`;
  return `${service}${version ? ` ${version}` : ''}`;
}

/**
 * How long the model may think before each step (the Agent's settings): a number of tokens, or no limit. Where it thinks
 * (Thinking on, or auto where OAIY's engine thinks by default) it stops there and acts. Changes `agent` as it is set.
 */
export function thinkSetting(agent: AgentSettings): HTMLElement {
  const kept = agent.thinkTokens > 0 ? agent.thinkTokens : DEFAULT_AGENT_SETTINGS.thinkTokens;
  const inRange = (v: number) => Number.isInteger(v) && v >= THINK_TOKENS_MIN && v <= THINK_TOKENS_MAX;
  const tokens = h('input.think-tokens.num-input-sm', { type: 'number', min: THINK_TOKENS_MIN, max: THINK_TOKENS_MAX, step: 256, value: kept, 'aria-label': 'The most tokens of thinking before each step' }) as HTMLInputElement;
  const unlimited = h('input', { type: 'checkbox', checked: agent.thinkTokens === 0 }) as HTMLInputElement;
  const sync = () => {
    tokens.disabled = unlimited.checked;
  };
  tokens.addEventListener('input', () => {
    const v = Number(tokens.value);
    if (!unlimited.checked && inRange(v)) agent.thinkTokens = v;
  });
  // (a number typed past the range is brought into it as the field is left: the field says what is kept, never a
  // number that was kept on the way to it)
  tokens.addEventListener('change', () => {
    if (unlimited.checked) return;
    const v = Number(tokens.value);
    const kept = Number.isFinite(v) && tokens.value.trim() ? Math.min(THINK_TOKENS_MAX, Math.max(THINK_TOKENS_MIN, Math.round(v))) : agent.thinkTokens || DEFAULT_AGENT_SETTINGS.thinkTokens;
    agent.thinkTokens = kept;
    tokens.value = String(kept);
  });
  unlimited.addEventListener('change', () => {
    const v = Number(tokens.value);
    agent.thinkTokens = unlimited.checked ? 0 : inRange(v) ? v : kept;
    sync();
  });
  sync();
  return h(
    'div.agent-think',
    h('div.agent-think-row', h('label', 'Thinking: at most ', tokens, ' tokens before each step'), h('label.agent-think-unlimited', unlimited, ' No limit')),
    h('p.muted', "This limit applies when the model thinks, including in texts and flow tasks. Calls skip thinking. Video scripts can use up to four times this budget. The model always leaves room for its reply."),
  );
}

/** What the OAIY kind's help says in OAIY's own window: it reaches OAIY as it is, so nothing about letting a site in. */
const OAIY_HELP_IN_WINDOW = 'OAIY serves chat, images and video. Settings → Images, video and audio uses the same server.';

/**
 * `pairedDesktop`: the origin of the OAIY Desktop this tab is paired with (null: none). The words about how OAIY is found say what a tab
 * that is paired keeps doing besides. `agentElsewhere`: what the Agent runs on where OAIY chose something other than its
 * engine for it (ChatGPT, one of the desktop's AI providers), said above the providers, which then are not what it runs on.
 */
export function openSettings(initial: SettingsResult, context: { pairedDesktop?: string | null; agentElsewhere?: string; /** In OAIY's window: shows OAIY's own Settings page (where the Agent's AI is chosen). */ openOaiySettings?: () => void } = {}): Promise<SettingsResult | null> {
  return new Promise((resolve) => {
    let providers = initial.providers.map((p) => ({ ...p }));
    let activeId = initial.activeId;
    const agent = { ...initial.agent };
    let media: MediaSettings = {
      ...initial.media,
      imageModels: [...initial.media.imageModels],
      videoModels: [...initial.media.videoModels],
      speechModels: [...(initial.media.speechModels ?? [])],
      musicModels: [...(initial.media.musicModels ?? [])],
      soundModels: [...(initial.media.soundModels ?? [])],
      model3dModels: [...(initial.media.model3dModels ?? [])],
      ...(initial.media.pinnedModels ? { pinnedModels: { ...initial.media.pinnedModels } } : {}),
    };
    let editing: ProviderConfig | null = providers.find((p) => p.id === activeId) ?? providers[0] ?? null;
    // Model lists already fetched, by server address and key, so a re-render
    // (typing a name, switching rows) does not lose them.
    const modelCache = new Map<string, ModelInfo[]>();
    const cacheKey = (p: ProviderConfig) => `${p.type}|${p.baseUrl ?? ''}|${p.apiKey ? p.apiKey.slice(-6) : ''}`;
    /** Newly added or reconfigured servers are contacted only on an explicit request. */
    const added = new Set<string>();

    // (named by its heading, as a screen reader says it when it opens)
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const dialog = h('dialog.settings', { 'aria-labelledby': 'settings-title' });
    const list = h('div.provider-list');
    const form = h('div.provider-form');
    const close = (result: SettingsResult | null) => {
      dialog.close();
      dialog.remove();
      if (previouslyFocused?.isConnected) previouslyFocused.focus();
      resolve(result);
    };

    /**
     * The providers, a row each: a radio for the one the Agent uses, and a button that opens it in the form beside the
     * list (two controls, each with its own name, not a button with a radio inside). The rows are drawn again on every
     * change, so the control that was used is given focus again in the new ones (`focus`): a provider's button, or Add.
     */
    const renderList = (focus?: ProviderConfig | 'add') => {
      clear(list);
      for (const p of providers) {
        const label = providerLabel(p);
        const open = h(
          'button.provider-pick',
          { type: 'button', 'aria-pressed': String(p === editing), title: `Show ${label} in the form`, onclick: () => { editing = p; renderList(p); renderForm(); } },
          h('span', label),
          h('span.muted', p.modelId ? ` — ${p.modelId}` : ' — no model'),
        ) as HTMLButtonElement;
        list.append(
          h(
            'div.provider-row',
            // (a click beside the name opens it too, as the whole row did)
            { class: p === editing ? 'selected' : '', onclick: (e: Event) => { if (e.target === e.currentTarget) open.click(); } },
            h('input', { type: 'radio', name: 'active', checked: p.id === activeId, title: 'Use this one', 'aria-label': `The Agent uses ${label}`, onchange: () => { activeId = p.id; } }),
            open,
          ),
        );
        if (focus === p) open.focus();
      }
      const add = h('button.provider-add', {
        type: 'button',
        onclick: () => {
          const p: ProviderConfig = { id: newId(), type: 'local', serverKind: 'ollama', name: 'Ollama', apiKey: '', baseUrl: LOCAL_SERVERS.ollama.baseUrl };
          added.add(p.id);
          providers.push(p);
          editing = p;
          activeId ??= p.id;
          renderList();
          // (the new provider's form, from its first field: what kind of server it is)
          renderForm(true);
        },
      }, icon('plus'), 'Add a provider') as HTMLButtonElement;
      list.append(add);
      if (!providers.length) {
        list.append(h('button.provider-find', {
          type: 'button', title: 'Ask the OAIY server in Media for its chat and media models',
          onclick: () => void findOaiy(form.querySelector<HTMLElement>('.form-note')!),
        }, icon('search'), 'Find OAIY'));
      }
      if (focus === 'add') add.focus();
    };

    /** The form for the provider being edited; `focusKind`, with focus on its first field (a provider just added, or its kind just changed). */
    const renderForm = (focusKind = false) => {
      clear(form);
      const p = editing;
      if (!p) {
        form.append(
          h('p.muted', 'Add a local server such as Ollama or LM Studio, or use an online provider with an API key.'),
          h('p.muted', 'Already running OAIY? Find OAIY checks the address in Media for chat and media models.'),
          h('div.form-note', { role: 'status' }),
        );
        return;
      }
      const note = h('div.form-note', { role: 'status' });
      const kind = h('select', { onchange: () => {
        const k = KINDS.find((x) => x.value === kind.value)!;
        // A key is for the service it came from: never send it to another one.
        if (k.type !== p.type || k.serverKind !== p.serverKind) {
          p.apiKey = '';
          delete p.modelId;
          // (what the other kind's server said of itself is not this one's: an OAIY that follows its Engines' model
          // sends no model, and another server answers that with an error)
          delete p.followEngine;
          delete p.detectedContext;
          // Changing kind is like adding a provider. Wait for an explicit request before reaching a new server.
          added.add(p.id);
        }
        const named = nameIsDefault(p.name, p.baseUrl);
        p.type = k.type;
        p.serverKind = k.serverKind;
        p.baseUrl = defaultBaseUrl(k.type, k.serverKind);
        if (named) p.name = defaultProviderName(k.value, p.baseUrl);
        renderList();
        // (drawn again for the new kind, with focus where it was)
        renderForm(true);
      } }, ...KINDS.map((k) => h('option', { value: k.value, selected: kindOf(p) === k.value }, k.label)));
      const name = h('input', { value: p.name, oninput: () => { p.name = name.value; renderList(); } }) as HTMLInputElement;
      const base = h('input', { value: p.baseUrl ?? '', placeholder: defaultBaseUrl(p.type, p.serverKind), oninput: () => {
        added.add(p.id);
        // A server named by its address keeps that name as the address is typed, until the person names it.
        const follows = NAMED_BY_ADDRESS.has(kindOf(p)) && nameIsDefault(p.name, p.baseUrl);
        p.baseUrl = base.value.trim() || undefined;
        if (follows) {
          p.name = defaultProviderName(kindOf(p), p.baseUrl);
          name.value = p.name;
          renderList();
        }
      } });
      const key = h('input', { type: 'password', value: p.apiKey, placeholder: p.type === 'local' ? 'usually none' : 'sk-…', oninput: () => { p.apiKey = key.value.trim(); } });
      // The model: a real dropdown of what the server lists, plus "Other…"
      // for a name typed by hand (a server that lists nothing, a new model).
      const OTHER = '\u0000other';
      // OAIY: the model chosen in its Engines, whichever that is (the default for OAIY).
      const ENGINE = '\u0000engine';
      const custom = h('input', { value: p.modelId ?? '', 'aria-label': 'Model name', placeholder: 'type a model name', oninput: () => { p.modelId = custom.value.trim() || undefined; renderList(); } });
      const modelSelect = h('select', { onchange: () => {
        // A model chosen here stays chosen (false, not left unset: unset follows Engines).
        p.followEngine = modelSelect.value === ENGINE;
        if (p.followEngine) {
          custom.hidden = true;
          renderList();
          return;
        }
        if (modelSelect.value === OTHER) {
          custom.hidden = false;
          custom.value = p.modelId ?? '';
          custom.focus();
          return;
        }
        p.modelId = modelSelect.value || undefined;
        custom.hidden = true;
        renderList();
      } });
      const fillModels = (found: ModelInfo[] | undefined) => {
        clear(modelSelect);
        const listed = found ?? [];
        const known = !!p.modelId && listed.some((m) => m.id === p.modelId);
        const engine = p.serverKind === 'oaiy';
        modelSelect.append(h('option', { value: '', selected: !p.modelId && !p.followEngine }, listed.length ? '— choose a model —' : found ? '— the server listed no models —' : '— press List models —'));
        if (engine) modelSelect.append(h('option', { value: ENGINE, selected: !!p.followEngine }, `The model chosen in Engines${p.modelId ? ` (now ${p.modelId})` : ''}`));
        for (const m of listed) modelSelect.append(h('option', { value: m.id, selected: !p.followEngine && m.id === p.modelId }, m.label && m.label !== m.id ? `${m.label} (${m.id})` : m.id));
        modelSelect.append(h('option', { value: OTHER, selected: !p.followEngine && !!p.modelId && !known }, 'Other (type a name)…'));
        custom.hidden = !!p.followEngine || known || (!p.modelId && listed.length > 0);
      };
      const loadModels = async (quiet: boolean) => {
        const source = cacheKey(p);
        if (!quiet) say(note, 'Asking the server for its models…');
        try {
          // (in OAIY's own window an OAIY that does not answer is not answering: nothing about CORS)
          const found = await listModels(p, { ownWindow: pageHost().kind === 'oaiy-window' });
          modelCache.set(source, found);
          if (editing !== p || source !== cacheKey(p)) return;
          fillModels(found);
          say(note, found.length ? `${found.length} model${found.length === 1 ? '' : 's'} available.` : 'The server listed no models; type one under Other.');
        } catch (error) {
          if (source !== cacheKey(p)) return;
          if (editing === p && !quiet) say(note, (error as Error).message, true);
          else if (editing === p) say(note, `Could not list models yet: ${(error as Error).message}`, true);
        }
      };
      const fetchModels = h('button', { type: 'button', onclick: () => void loadModels(false) }, 'List models');
      fillModels(modelCache.get(cacheKey(p)));
      // A provider that was saved is one the Agent already talks to: its models are listed as its form opens. One
      // just added is asked nothing until List models (or Test, or Detect) is pressed: adding a provider asked this
      // computer's Ollama for its models at once, in a dialog that says nothing on the computer is asked unasked.
      if (!modelCache.has(cacheKey(p)) && !added.has(p.id) && (p.type === 'local' || p.apiKey)) void loadModels(true);
      const model = h('div.model-picker', modelSelect, custom);
      // The context window: what the server reports (Detect), or the person's own number.
      const windowNote = h('span.window-note');
      const showWindow = () => {
        const w = contextWindow(p);
        windowNote.textContent = w.source === 'yours' ? 'your setting' : w.source === 'server' ? `${formatTokens(w.tokens)} from ${p.detectedContext?.how ?? 'the server'}` : w.source === 'known' ? `${formatTokens(w.tokens)} (known for this model)` : `${formatTokens(w.tokens)} assumed: press Detect, or type the size`;
      };
      const windowInput = h('input', { type: 'number', min: 1024, step: 1024, value: p.contextTokens ?? '', placeholder: 'auto', title: 'The model\'s context window in tokens. Empty: detected from the server, or known for the model.', oninput: () => {
        const v = Number(windowInput.value);
        p.contextTokens = Number.isFinite(v) && v >= 1024 ? Math.floor(v) : undefined;
        showWindow();
      } }) as HTMLInputElement;
      const detect = h('button', { type: 'button', title: 'Ask the server how big the model\'s context window is', onclick: async () => {
        if (!p.modelId) {
          windowNote.textContent = 'Choose a model first.';
          return;
        }
        windowNote.textContent = 'Asking the server…';
        let found: Awaited<ReturnType<typeof detectContextWindow>>;
        try {
          found = await detectContextWindow(p);
        } catch (error) {
          windowNote.textContent = (error as Error).message;
          return;
        }
        if (found?.guess) {
          windowNote.textContent = `The model is not loaded yet, so its size is not known (Ollama usually loads at ${formatTokens(found.tokens)}). It is read again after the model's first reply; or type the size.`;
          return;
        }
        if (found) {
          p.detectedContext = { model: p.modelId, tokens: found.tokens, how: found.how, at: Date.now() };
          showWindow();
        } else windowNote.textContent = `The server does not say; ${formatTokens(contextWindow(p).tokens)} is assumed. Type the size if you know it.`;
      } }, 'Detect');
      showWindow();
      const test = h('button', { type: 'button', onclick: async () => {
        say(note, 'Testing…');
        const result = await testProvider(p);
        say(note, result.ok ? (result.replied ? `Works: ${p.modelId} answered.` : 'The server answers; choose a model to finish.') : result.message, !result.ok);
      } }, 'Test');
      const remove = h('button.danger', { type: 'button', onclick: () => {
        const at = providers.indexOf(p);
        providers = providers.filter((x) => x !== p);
        if (activeId === p.id) activeId = providers[0]?.id ?? null;
        // (the row that took its place, or the one before it, is shown and has focus; with none left, Add has)
        editing = providers[Math.min(at, providers.length - 1)] ?? null;
        renderList(editing ?? 'add');
        renderForm();
      } }, 'Remove');
      // (in OAIY's own window OAIY answers this page as it is: its gateway's list of sites is not for it)
      const help = p.type === 'local'
        ? p.serverKind === 'oaiy' && pageHost().kind === 'oaiy-window' ? OAIY_HELP_IN_WINDOW : LOCAL_SERVERS[p.serverKind ?? 'other']?.help
        : p.type === 'anthropic' ? `Your key is sent only to Anthropic, straight from ${HERE}.` : `Your key is sent only to this API, straight from ${HERE}.`;
      form.append(
        h('label', 'Kind', kind),
        h('label', 'Name', name),
        h('label', 'Address', base),
        h('label', 'API key', key),
        h('label', 'Model', model),
        // Closed until asked for: how much the model can read at once and how many agents share it are found or
        // set by themselves, and a person choosing a provider needs neither. (Open where a size was typed: it shows.)
        h('details.provider-advanced', { open: p.contextTokens !== undefined || p.parallelAgents !== undefined },
          h('summary', 'Advanced'),
          h('label', 'Context', h('div.window-picker', windowInput, detect, windowNote)),
          h('label', 'Agents', h('div.window-picker', (() => {
            const input = h('input', { type: 'number', min: 1, max: 8, value: p.parallelAgents ?? '', placeholder: p.type === 'local' ? '1' : '3', title: 'How many sub-agents may use this model at once. A local server usually answers one request at a time.', oninput: () => {
              const v = Number(input.value);
              p.parallelAgents = Number.isFinite(v) && v >= 1 ? Math.min(8, Math.floor(v)) : undefined;
            } }) as HTMLInputElement;
            return input;
          })(), h('span.window-note', 'at once (sub-agents wait in a queue for their turn)'))),
        ),
        h('div.form-buttons', fetchModels, test, remove),
        help ? h('p.muted', help) : '',
        note,
      );
      if (focusKind) kind.focus();
    };

    // Images, video and audio: OAIY (found by its discovery document) or any OpenAI-spec media service.
    const mediaSection = h('div.agent-settings.media-settings', { id: 'settings-media', tabIndex: -1 });
    // One explicit discovery request from either section. Keep the result beside the control that asked for it.
    const findOaiy = async (note: HTMLElement) => {
      say(note, 'Looking for OAIY…');
      const { baseUrl, apiKey } = media;
      // Only an empty address chooses the default. An invalid typed address must not send its key there.
      const where = baseUrl || OAIY_ORIGIN;
      const found = await discoverOaiy(where, apiKey).catch((error: unknown) => ({ state: 'absent' as const, origin: where, message: (error as Error).message }));
      if (!note.isConnected) return;
      if (media.baseUrl !== baseUrl || media.apiKey !== apiKey) {
        say(note, 'The address or key changed. Press Find OAIY again.', true);
        return;
      }
      if (found.state !== 'found') {
        say(note, found.message, true);
        return;
      }
      const target = form.contains(note) ? form : mediaSection;
      media = mergeDiscovered(media, found.media);
      const chat = oaiyProvider(providers, found);
      if (chat) {
        providers.push(chat);
        activeId ??= chat.id;
        modelCache.set(cacheKey(chat), found.llm.models.map(id => ({ id })));
        if (!editing) {
          editing = chat;
          renderForm();
        }
        renderList();
      }
      renderMedia();
      const detail = chat ? ' Added a chat provider. Press Save to keep it.' : !found.llm.models.length ? ' No chat models available.' : '';
      say(target.querySelector<HTMLElement>('.form-note')!, `Found ${serviceWords(found.service, found.version)}.${detail} Media available — ${mediaAbilities(media) || 'none yet'}.`);
    };
    const renderMedia = () => {
      clear(mediaSection);
      const note = h('div.form-note', { role: 'status' });
      const abilities = mediaAbilities(media);
      const status = media.discovered
        ? `${serviceWords(media.discovered.service, media.discovered.version)} at ${media.discovered.origin}`
        : media.baseUrl ? 'set up by hand' : 'not set up';
      // What was found when this was drawn: typing another address drops it, and typing the address that was found again gives it back.
      const found = { discovered: media.discovered, endpoints: media.endpoints, pinnedModels: media.pinnedModels ? { ...media.pinnedModels } : undefined };
      const address = h('input', { value: media.baseUrl, placeholder: `${OAIY_ORIGIN}/v1`, title: "OAIY's address, or any service that takes OpenAI's /v1/images/generations, /v1/videos and /v1/audio/speech", oninput: () => {
        media.baseUrl = address.value.trim();
        // The address is what makes this the OAIY that was found: another address, or none, is not that one any more (its routes may
        // differ), and a page that has forgotten it does not ask it again when it opens or send it the key. The same address, retyped, is.
        if (found.discovered && addressOf(media.baseUrl, found.discovered.origin)) {
          media.discovered = found.discovered;
          media.endpoints = found.endpoints;
          if (found.pinnedModels) media.pinnedModels = { ...found.pinnedModels };
        } else if (media.discovered) {
          media.discovered = undefined;
          media.endpoints = undefined;
          delete media.pinnedModels;
        }
      } }) as HTMLInputElement;
      const key = h('input', { type: 'password', value: media.apiKey, placeholder: 'usually none', oninput: () => { media.apiKey = key.value.trim(); } }) as HTMLInputElement;
      const modelInput = (kind: MediaPinKind) => {
        const listId = `media-${kind}-models`;
        const field = `${kind}Model` as 'imageModel' | 'imageEditModel' | 'videoModel' | 'speechModel' | 'musicModel' | 'soundModel' | 'model3dModel';
        const models = (
          kind === 'image' ? media.imageModels
          : kind === 'imageEdit' ? media.imageModels.filter((m) => m.edits !== false)
          : kind === 'video' ? media.videoModels
          : kind === 'speech' ? media.speechModels
          : kind === 'music' ? media.musicModels
          : kind === 'sound' ? media.soundModels
          : media.model3dModels
        ) ?? [];
        const engineDefault = kind === 'imageEdit'
          ? defaultImageEditModel({ ...media, imageModel: undefined, imageEditModel: undefined })
          : (models.find((m) => m.default)?.id ?? models[0]?.id);
        const ids = models.map((m) => m.id);
        const following = !!media.discovered && !media.pinnedModels?.[kind];
        const placeholder = kind === 'imageEdit' && media.discovered && !ids.length
          ? 'no editing-capable image model on server'
          : following && engineDefault
            ? `Engine default (${engineDefault})`
            : ids.length ? 'choose or type a model' : (kind === 'imageEdit' ? 'optional — defaults to Images model' : 'type a model name');
        const input = h('input', {
          list: listId,
          value: following ? '' : (media[field] ?? ''),
          placeholder,
          title: kind === 'imageEdit'
            ? (media.discovered
                ? 'Used automatically when editing images or combining reference images. Leave blank to follow the edit default chosen in OAIY Engines; choose or type an editing-capable model to override it here.'
                : 'Optional model used automatically when editing images or combining reference images.')
            : (media.discovered
                ? 'Leave blank to follow the default chosen in OAIY Engines; choose or type a model to override it here.'
                : undefined),
          oninput: () => {
            const v = input.value.trim();
            if (media.discovered) {
              const nextPinned = { ...(media.pinnedModels ?? {}) };
              if (v) {
                media[field] = v;
                nextPinned[kind] = true;
              } else {
                media[field] = engineDefault;
                delete nextPinned[kind];
              }
              if (Object.keys(nextPinned).length) media.pinnedModels = nextPinned;
              else delete media.pinnedModels;
            } else {
              media[field] = v || undefined;
            }
          },
        }) as HTMLInputElement;
        const reset = media.discovered && !following
          ? [h('button', {
              type: 'button',
              title: 'Follow the default model chosen in OAIY Engines again',
              onclick: () => {
                media[field] = engineDefault;
                if (media.pinnedModels) {
                  delete media.pinnedModels[kind];
                  if (!Object.keys(media.pinnedModels).length) delete media.pinnedModels;
                }
                renderMedia();
              },
            }, 'Use engine default')]
          : [];
        // Breeze TTS 2's weights and what they make are for research and non-commercial use.
        const note = (id: string) => kind === 'speech' && media.speechModels?.find((m) => m.id === id)?.engine === 'breeze-tts-2' ? 'Breeze TTS 2: research and non-commercial use only' : undefined;
        return h('span.model-choice', input, ...reset, h('datalist', { id: listId }, ...ids.map((id) => h('option', { value: id, label: note(id) }))));
      };
      // OAIY's own windows look for OAIY as they start; a tab in a browser only when this button is pressed (agent/lookup.ts).
      // What this tab holds (linkWords.ts): a desktop it is paired with, and an OAIY it found or a media address typed by hand, as the
      // dialog was drawn (Find OAIY, Forget OAIY and a saved change draw it again).
      const oaiyState = oaiyStateOf({ own: looksOnLoad(pageHost()), desktop: context.pairedDesktop ?? null, discovered: media.discovered?.origin, withKey: !!media.apiKey, typed: media.baseUrl });
      const pairedWords = pairedTabWords(oaiyState);
      const find = h('button', { type: 'button', title: findOaiyTitle(oaiyState), onclick: () => void findOaiy(note) }, 'Find OAIY');
      // Shown while an OAIY is found: this page asks it at that address each time it opens, with the key below (if there is one).
      const forget = h('button', { type: 'button', title: 'Forget the OAIY that was found: its address, what it said and the key. This page stops asking it when it opens (once you press Save).', onclick: () => {
        const was = media.discovered?.origin;
        const chatToo = !!was && providers.some((p) => addressOf(p.baseUrl ?? '', was));
        media = forgetOaiy(media);
        renderMedia();
        (mediaSection.querySelector('.form-note') as HTMLElement).textContent = `Forgotten${was ? ` (${was})` : ''}. Press Save to keep that: this page then asks nothing of it.${chatToo ? ' Its chat provider is still in the list above; remove it there too if you do not want it.' : ''}`;
      } }, 'Forget OAIY');
      const listButton = h('button', { type: 'button', title: 'Ask the server which image and video models it has', onclick: async () => {
        if (!media.baseUrl) {
          say(note, 'Give the address first.', true);
          return;
        }
        say(note, 'Asking the server for its models…');
        try {
          const found = await listMediaModels(media);
          media.imageModels = found.image.map((id) => media.imageModels.find((m) => m.id === id) ?? { id });
          media.videoModels = found.video.map((id) => media.videoModels.find((m) => m.id === id) ?? { id });
          media.speechModels = found.speech.map((id) => media.speechModels?.find((m) => m.id === id) ?? { id });
          media.musicModels = found.music.map((id) => media.musicModels?.find((m) => m.id === id) ?? { id });
          media.soundModels = found.sound.map((id) => media.soundModels?.find((m) => m.id === id) ?? { id });
          media.model3dModels = found.model3d.map((id) => media.model3dModels?.find((m) => m.id === id) ?? { id });
          media.speechModel ??= found.speech[0];
          media.musicModel ??= found.music[0];
          media.soundModel ??= found.sound[0];
          media.model3dModel ??= found.model3d[0];
          media.imageModel ??= found.image[0];
          media.videoModel ??= found.video[0];
          renderMedia();
          (mediaSection.querySelector('.form-note') as HTMLElement).textContent = `${found.image.length} image, ${found.video.length} video, ${found.speech.length} speech, ${found.music.length} music, ${found.sound.length} sound effects and ${found.model3d.length} 3D models.`;
        } catch (error) {
          say(note, (error as Error).message, true);
        }
      } }, 'List models');
      const enabled = h('input', { type: 'checkbox', checked: media.enabled, onchange: () => { media.enabled = enabled.checked; } }) as HTMLInputElement;
      mediaSection.append(
        h('strong', 'Images, video and audio'),
        // Two sentences: what this is for, and how OAIY is found (linkWords.ts says the second for each state the page
        // can be in). Then what is set up now, on a line of its own. Which other services work is on the address field.
        h('p.muted', `Pictures, video, speech, music, sound and 3D come from a media service. ${oaiyFoundWords(oaiyState)}.`),
        h('p.muted.media-now', `Now: ${status}${media.baseUrl ? ` (${abilities || 'no models chosen'})` : ''}.`),
        ...(pairedWords ? [h('p.muted.paired-note', pairedWords)] : []),
        h('div.provider-form',
          // Forget OAIY is for a tab: OAIY's own window finds OAIY again at every opening, so the button would do nothing there.
          h('label', 'Address', h('div.window-picker', address, find, listButton, ...(media.discovered && !looksOnLoad(pageHost()) ? [forget] : []))),
          h('label', 'API key', key),
          h('label', 'Images (text to image)', modelInput('image')),
          h('label', 'Image editing', modelInput('imageEdit')),
          h('label', 'Video', modelInput('video')),
          h('label', 'Speech', modelInput('speech')),
          h('label', 'Music', modelInput('music')),
          h('label', 'Sound effects', modelInput('sound')),
          h('label', '3D models', modelInput('model3d')),
        ),
        h('label', enabled, ' Let the agent make images, video, speech, music, sound effects and 3D models'),
        note,
      );
    };
    renderMedia();

    // (Settings, as the gear says: its sections are the AI providers, the agent, and images, video and audio. In OAIY's
    // window they are the Agent's settings, by that name: the window has a Settings of its own, and which AI the Agent
    // runs on is chosen there, in ONE place, which this dialog names before anything else.)
    const chosenInOaiy = IN_WINDOW
      ? [h('p.agent-elsewhere',
          context.agentElsewhere
            ? `The Agent runs on ${context.agentElsewhere}. Which AI it runs on is chosen in one place: OAIY's Settings → Agent (Settings is at the foot of OAIY's sidebar). The providers below are the Agent's own; it uses them when Settings → Agent says OAIY's engine.`
            : "Which AI the Agent runs on is chosen in one place: OAIY's Settings → Agent (Settings is at the foot of OAIY's sidebar). The providers below are the Agent's own; it uses them when Settings → Agent says OAIY's engine.",
          // (OAIY's Settings page takes this page's place in the window: ask first if something here was changed,
          // and navigate only once the person confirmed leaving)
          ...(context.openOaiySettings ? [' ', h('button.link', { type: 'button', onclick: async () => { if (await leave()) context.openOaiySettings?.(); } }, "Open OAIY's Settings")] : []),
        )]
      : context.agentElsewhere
        ? [h('p.agent-elsewhere', `The Agent runs on ${context.agentElsewhere}, as chosen in OAIY's Settings → Agent: change it there. The providers below are this page's own; the Agent uses them when it runs on OAIY's engine.`)]
        : [];
    const jump = (id: string, glyph: string, label: string) => h('button', {
      type: 'button', 'aria-controls': id, onclick: () => {
        const target = dialog.querySelector<HTMLElement>(`#${id}`)!;
        target.focus({ preventScroll: true });
        target.scrollIntoView({ block: 'start' });
      },
    }, icon(glyph), label);
    dialog.append(
      h(
        'div.settings-head',
        h('h2', { id: 'settings-title' }, IN_WINDOW ? 'Agent settings' : 'Settings'),
        h('nav.settings-jump', { 'aria-label': 'Jump to settings section' },
          jump('settings-providers', 'plug', 'AI providers'),
          jump('settings-agent', 'sparkle', 'Agent'),
          jump('settings-media', 'image', 'Media')),
        h('button.settings-close', { type: 'button', title: 'Close settings', 'aria-label': 'Close settings', onclick: () => void leave() }, icon('x')),
      ),
      h(
        'div.settings-body',
        h('strong.settings-section', { id: 'settings-providers', tabIndex: -1 }, IN_WINDOW ? "The Agent's own AI providers" : 'AI providers'),
        ...chosenInOaiy,
        h('p.muted', `Keys are stored encrypted ${KEPT_HERE} and sent only to their own provider. Sandboxed code never sees them.`),
        h('div.settings-grid', list, form),
        h(
          'div.agent-settings',
          { id: 'settings-agent', tabIndex: -1 },
          h('strong', 'Agent'),
          // The person's own instructions, for their own conversations (never the phone's).
          h('label.agent-instructions', h('span', 'Your instructions'), (() => {
            const input = h('textarea', {
              rows: 4,
              maxlength: INSTRUCTIONS_MAX,
              spellcheck: true,
              placeholder: 'How you like the Agent to work: what to call you, which language to answer in, how much to explain…',
              oninput: () => {
                agent.instructions = input.value;
              },
            }) as HTMLTextAreaElement;
            input.value = agent.instructions ?? '';
            return input;
          })()),
          h('p.muted', 'These guide your conversations in projects, Front desk and Set up OAIY. Use Instructions in the project menu to override them. Calls, texts and flow tasks never receive your instructions.'),
          // How long the model may think before each step, where it thinks: it stops there and acts.
          thinkSetting(agent),
          // What it does by itself, in a sentence; the two numbers behind it are for someone tuning a small model, and
          // closed until asked for (as a provider's context size and agents are, above).
          h('p.muted', 'In long conversations, OAIY summarizes older messages and keeps recent ones word for word.'),
          h('details.provider-advanced',
            h('summary', 'Advanced'),
            h('label', 'Shorten the conversation at ', (() => {
              const input = h('input', { type: 'number', min: 40, max: 95, step: 5, value: Math.round(agent.compactAt * 100), oninput: () => {
                const v = Number(input.value);
                if (v >= 40 && v <= 95) agent.compactAt = v / 100;
              } }) as HTMLInputElement;
              return input;
            })(), '% of what the model can read at once'),
            h('label', 'Give each sub-agent ', (() => {
              const input = h('input.num-input-sm', { type: 'number', min: 4096, step: 4096, value: agent.subAgentTokens, oninput: () => {
                const v = Number(input.value);
                if (v >= 4096) agent.subAgentTokens = Math.floor(v);
              } }) as HTMLInputElement;
              return input;
            })(), ' tokens to read (at most what the model can)'),
          ),
        ),
        mediaSection,
      ),
      h('div.dialog-buttons', h('button', { type: 'button', onclick: () => void leave() }, 'Cancel'), h('button.primary', { type: 'button', onclick: () => close({ providers, activeId: providers.some((p) => p.id === activeId) ? activeId : providers[0]?.id ?? null, agent, media }) }, 'Save')),
    );
    // (closed without saving, Escape or Cancel: asked first where something was changed, a key just typed among it)
    let startedAs = '';
    const leave = async (): Promise<boolean> => {
      if (JSON.stringify({ providers, activeId, agent, media }) !== startedAs && !(await confirmAction({ title: 'Close without saving?', message: 'The changes made here are not saved.', ok: 'Close without saving', danger: true }))) return false;
      close(null);
      return true;
    };
    document.body.append(dialog);
    renderList();
    renderForm();
    // (as the form shows it, once drawn)
    startedAs = JSON.stringify({ providers, activeId, agent, media });
    dialog.showModal();
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) void leave();
    });
    dialog.addEventListener('cancel', (e) => {
      e.preventDefault();
      void leave();
    });
  });
}
