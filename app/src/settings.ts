/**
 * Settings, kept in IndexedDB: the AI providers, which one is active, the
 * network gate, and the last open project.
 *
 * API keys are encrypted with an AES-GCM key that is generated in this
 * browser and stored as a non-extractable CryptoKey: the key material never
 * exists as bytes a script can read or copy elsewhere. That protects a key
 * at rest (a copied profile folder, a synced backup); it does not hide it
 * from code running on this page, which can still ask the browser to decrypt.
 * Keys are sent only to their own provider, never to sandboxed code.
 */
import type { CallBackFilter } from './callbacks';
import type { NetGateSettings } from './gate/netgate';
import type { ProviderConfig } from './agent/providers/types';
import { EMPTY_MEDIA, type MediaSettings } from './agent/media';

const DB = 'oaiy-agent';
const LEGACY_DB = 'bot.computer';
const STORE = 'kv';
const MIGRATED_KEY = 'migrated-from-bot-computer';

let dbPending: Promise<IDBDatabase> | null = null;

function db(): Promise<IDBDatabase> {
  dbPending ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE)) {
        request.result.createObjectStore(STORE);
      }
    };
    request.onsuccess = () => {
      const handle = request.result;
      handle.onversionchange = () => {
        handle.close();
        dbPending = null;
      };
      handle.onclose = () => {
        dbPending = null;
      };
      resolve(handle);
    };
    request.onerror = () => {
      dbPending = null;
      reject(request.error ?? new Error('Failed to open settings database'));
    };
    request.onblocked = () => {
      dbPending = null;
      reject(new Error('Settings database open was blocked'));
    };
  });
  return dbPending;
}

async function get<T>(key: string): Promise<T | undefined> {
  const d = await db();
  return new Promise((resolve, reject) => {
    const tx = d.transaction(STORE, 'readonly');
    const r = tx.objectStore(STORE).get(key);
    let settled = false;
    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      reject(err instanceof Error ? err : new Error(String(err ?? `Failed to read ${key}`)));
    };
    r.onsuccess = () => {
      if (settled) return;
      settled = true;
      resolve(r.result as T | undefined);
    };
    r.onerror = () => fail(r.error);
    tx.onerror = () => fail(tx.error);
    tx.onabort = () => fail(tx.error ?? new Error(`Transaction aborted reading ${key}`));
  });
}

async function putMany(entries: Array<[string, unknown]>): Promise<void> {
  if (entries.length === 0) return;
  const d = await db();
  return new Promise((resolve, reject) => {
    const tx = d.transaction(STORE, 'readwrite');
    const store = tx.objectStore(STORE);
    let settled = false;
    const fail = (err: unknown) => {
      if (settled) return;
      settled = true;
      reject(err instanceof Error ? err : new Error(String(err ?? 'Failed to write settings')));
    };
    tx.oncomplete = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    tx.onerror = () => fail(tx.error);
    tx.onabort = () => fail(tx.error ?? new Error('Settings write aborted'));
    for (const [key, value] of entries) {
      const r = store.put(value, key);
      r.onerror = () => fail(r.error);
    }
  });
}

async function put(key: string, value: unknown): Promise<void> {
  await putMany([[key, value]]);
}

async function readLegacyEntries(): Promise<Map<string, unknown> | null> {
  if (typeof indexedDB === 'undefined') return null;
  // Avoid creating a phantom legacy database on fresh installs.
  if (typeof indexedDB.databases === 'function') {
    const dbs = await indexedDB.databases().catch(() => null);
    if (dbs && !dbs.some((info) => info.name === LEGACY_DB)) return null;
  }
  const legacyDb = await new Promise<IDBDatabase | null>((resolve, reject) => {
    let created = false;
    const req = indexedDB.open(LEGACY_DB);
    req.onupgradeneeded = (event) => {
      if (event.oldVersion === 0) {
        created = true;
        req.transaction?.abort();
      }
    };
    req.onsuccess = () => {
      if (created) {
        req.result.close();
        resolve(null);
      } else {
        resolve(req.result);
      }
    };
    req.onerror = () => {
      if (created) resolve(null);
      else reject(req.error ?? new Error('Failed to open legacy settings database'));
    };
    req.onblocked = () => reject(new Error('Legacy settings database open was blocked'));
  });
  if (!legacyDb) return null;
  try {
    if (!legacyDb.objectStoreNames.contains(STORE)) return null;
    const entries = new Map<string, unknown>();
    await new Promise<void>((resolve, reject) => {
      const tx = legacyDb.transaction(STORE, 'readonly');
      const store = tx.objectStore(STORE);
      const req = store.openCursor();
      let settled = false;
      const fail = (err: unknown) => {
        if (settled) return;
        settled = true;
        reject(err instanceof Error ? err : new Error(String(err ?? 'Failed to read legacy settings')));
      };
      req.onsuccess = () => {
        if (settled) return;
        const cursor = req.result;
        if (!cursor) {
          settled = true;
          resolve();
          return;
        }
        if (typeof cursor.key === 'string') entries.set(cursor.key, cursor.value);
        cursor.continue();
      };
      req.onerror = () => fail(req.error);
      tx.onerror = () => fail(tx.error);
      tx.onabort = () => fail(tx.error ?? new Error('Legacy settings read aborted'));
    });
    return entries;
  } finally {
    legacyDb.close();
  }
}

let legacyMigrationPending: Promise<void> | null = null;

function isCryptoKey(value: unknown): value is CryptoKey {
  if (!value || typeof value !== 'object') return false;
  if (typeof CryptoKey !== 'undefined') return value instanceof CryptoKey;
  return 'type' in value && 'algorithm' in value;
}

/**
 * One-time, lossless migration from the pre-rename IndexedDB database
 * (`bot.computer`) into `oaiy-agent`. Preserves any keys already saved in
 * `oaiy-agent`, copies missing keys (including `messages.calls`, `providers`,
 * and `agent-settings`), and re-seals encrypted fields if `oaiy-agent` has
 * already generated its own AES-GCM `secret-key`. Commits all migrated entries
 * and the completion flag in a single transaction; transient open/read errors
 * leave the flag unset so the next start retries cleanly.
 */
async function migrateLegacySettings(): Promise<void> {
  if (await get<boolean>(MIGRATED_KEY)) return;
  try {
    const legacy = await readLegacyEntries();
    if (!legacy || legacy.size === 0) {
      await put(MIGRATED_KEY, true);
      return;
    }
    const existingSecret = await get<CryptoKey>('secret-key');
    const legacySecretRaw = legacy.get('secret-key');
    const legacySecret = isCryptoKey(legacySecretRaw) ? legacySecretRaw : undefined;
    const canCopySealedDirectly = !existingSecret && !!legacySecret;
    const toWrite: Array<[string, unknown]> = [];
    if (canCopySealedDirectly && legacySecret) {
      toWrite.push(['secret-key', legacySecret]);
    }

    const plainKeys = ['messages', 'agent-settings', 'gate', 'active-provider', 'last-project', 'last-kept-project'] as const;
    for (const key of plainKeys) {
      if (legacy.has(key) && (await get<unknown>(key)) === undefined) {
        toWrite.push([key, legacy.get(key)]);
      }
    }

    const reseal = async (sealed: Sealed | null | undefined): Promise<Sealed | null> => {
      if (!sealed) return null;
      if (canCopySealedDirectly) return sealed;
      if (!legacySecret) return null;
      try {
        const plain = await openWithKey(legacySecret, sealed);
        return plain ? await seal(plain) : null;
      } catch {
        return null;
      }
    };

    if (legacy.has('providers') && (await get<unknown>('providers')) === undefined) {
      const legacyProviders = legacy.get('providers');
      if (Array.isArray(legacyProviders)) {
        const migrated: StoredProvider[] = [];
        for (const item of legacyProviders as StoredProvider[]) {
          if (item && typeof item === 'object') {
            migrated.push({ ...item, apiKeySealed: await reseal(item.apiKeySealed) });
          }
        }
        toWrite.push(['providers', migrated]);
      }
    }

    if (legacy.has('media') && (await get<unknown>('media')) === undefined) {
      const legacyMedia = legacy.get('media') as (Omit<MediaSettings, 'apiKey'> & { apiKeySealed?: Sealed | null }) | undefined;
      if (legacyMedia && typeof legacyMedia === 'object') {
        toWrite.push(['media', { ...legacyMedia, apiKeySealed: await reseal(legacyMedia.apiKeySealed) }]);
      }
    }

    if (legacy.has('desktop') && (await get<unknown>('desktop')) === undefined) {
      const legacyDesktop = legacy.get('desktop') as { origin: string; tokenSealed?: Sealed | null } | null | undefined;
      if (legacyDesktop && typeof legacyDesktop === 'object' && typeof legacyDesktop.origin === 'string') {
        const tokenSealed = await reseal(legacyDesktop.tokenSealed);
        if (tokenSealed) toWrite.push(['desktop', { origin: legacyDesktop.origin, tokenSealed }]);
      }
    }

    toWrite.push([MIGRATED_KEY, true]);
    await putMany(toWrite);
    if (canCopySealedDirectly && legacySecret) {
      secretKeyPending = Promise.resolve(legacySecret);
    }
  } catch {
    // A transient or corrupt legacy DB must never block booting with the current DB;
    // leaving MIGRATED_KEY unset allows a clean retry on the next boot.
  }
}

function ensureLegacyMigrated(): Promise<void> {
  legacyMigrationPending ??= migrateLegacySettings().finally(() => {
    legacyMigrationPending = null;
  });
  return legacyMigrationPending;
}

/** Reset cached migration / key / DB state (tests only). */
export function resetSettingsCacheForTests(): void {
  const prevDb = dbPending;
  dbPending = null;
  secretKeyPending = null;
  legacyMigrationPending = null;
  if (prevDb) {
    void prevDb.then((handle) => handle.close()).catch(() => {});
  }
}

let secretKeyPending: Promise<CryptoKey> | null = null;

function secretKey(): Promise<CryptoKey> {
  secretKeyPending ??= (async () => {
    const existing = await get<CryptoKey>('secret-key');
    if (existing) return existing;
    const key = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    await put('secret-key', key);
    return key;
  })().catch((err) => {
    secretKeyPending = null;
    throw err;
  });
  return secretKeyPending;
}

interface Sealed {
  iv: Uint8Array;
  data: ArrayBuffer;
}

async function seal(text: string): Promise<Sealed | null> {
  if (!text) return null;
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const data = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await secretKey(), new TextEncoder().encode(text));
  return { iv, data };
}

async function openWithKey(key: CryptoKey, sealed: Sealed | null | undefined): Promise<string> {
  if (!sealed || !sealed.iv || !sealed.data) return '';
  try {
    const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: sealed.iv as BufferSource }, key, sealed.data);
    return new TextDecoder().decode(plain);
  } catch {
    return '';
  }
}

async function open(sealed: Sealed | null | undefined): Promise<string> {
  if (!sealed) return '';
  try {
    return await openWithKey(await secretKey(), sealed);
  } catch {
    return '';
  }
}

type StoredProvider = Omit<ProviderConfig, 'apiKey'> & { apiKeySealed: Sealed | null };

/** How the agent manages its work, for every provider. */
export interface AgentSettings {
  /** Compact the conversation when the prompt fills this share of the context window. */
  compactAt: number;
  /** The context a sub-agent works in, in tokens (never more than the model's window). */
  subAgentTokens: number;
  /**
   * Whether the model thinks before each step of the person's own conversations (the chat's thinking chip): `auto`
   * as OAIY's engine is set (Think by default), else on or off whatever it says.
   */
  thinking: AgentThinking;
  /**
   * The most tokens the model thinks before each step of the person's own conversations, where it thinks (OAIY's
   * engine): THINK_TOKENS_MIN to THINK_TOKENS_MAX, or 0 for no limit. A step asked to think harder (a video's script)
   * may take four times as many, and a step always keeps room for its answer (see Agent's thinking).
   */
  thinkTokens: number;
  /**
   * The person's own instructions: given to every conversation of theirs (a project, the Front desk's runner, "Set up
   * OAIY"), after OAIY's own; never to the phone's calls, texts or flows' tasks. A project may use its own instead.
   */
  instructions: string;
}

export type AgentThinking = 'auto' | 'on' | 'off';

/** The thinking a step may take, in tokens, as the Agent's settings let it be set (0, no limit, aside). */
export const THINK_TOKENS_MIN = 256;
export const THINK_TOKENS_MAX = 32_768;
/** The person's instructions are at most this long (the phone's are as long). */
export const INSTRUCTIONS_MAX = 20_000;

/** A thinking budget as kept: a whole number in range, or 0 (no limit); undefined for anything else. */
export function thinkTokensOf(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isInteger(v) && (v === 0 || (v >= THINK_TOKENS_MIN && v <= THINK_TOKENS_MAX)) ? v : undefined;
}

export const DEFAULT_AGENT_SETTINGS: AgentSettings = { compactAt: 0.75, subAgentTokens: 32_000, thinking: 'auto', thinkTokens: 2048, instructions: '' };

/** The Agent's settings as kept (from before a setting was added, too): the defaults where one is missing or not of its kind. */
export function agentSettingsOf(kept: Partial<AgentSettings> | null | undefined): AgentSettings {
  const out: AgentSettings = { ...DEFAULT_AGENT_SETTINGS, ...(kept ?? {}) };
  out.thinkTokens = thinkTokensOf(out.thinkTokens) ?? DEFAULT_AGENT_SETTINGS.thinkTokens;
  out.instructions = typeof out.instructions === 'string' ? out.instructions.slice(0, INSTRUCTIONS_MAX) : '';
  return out;
}

/** OAIY Desktop on this computer, once paired: where it is and the token it gave. */
export interface DesktopSettings {
  origin: string;
  token: string;
}

/** How the agent answers the phone's text messages (through Aokie). */
export interface MessageSettings {
  /** Answer text messages as they arrive (off: they are only shown). */
  answer: boolean;
  /** The person's instructions for answering them. */
  instructions: string;
  /** Answer phone calls (Aokie hands the call's audio to OAIY Desktop, and the agent talks). */
  calls: boolean;
  /** The person's instructions for calls, added to the receptionist brief Aokie sends. */
  callInstructions: string;
  /** Ring missed calls back when the receptionist is free (through Aokie, which must allow outbound calls). */
  callBack: boolean;
  /** Which missed calls are rung back: the numbers the receptionist answers, Australian ones, or any (never blocked or private ones). */
  callBackFilter: CallBackFilter;
  /** What the receptionist says first when they answer (empty: the default line). */
  callBackLine: string;
  /**
   * The country a number written without its own is read for ("0491 570 006"
   * is +61 491 570 006 in Australia), so a person's calls and texts are one
   * conversation however the phone writes their number. '' is the computer's
   * own (its time zone, then its language's region, else Australia).
   */
  country: string;
}

export const DEFAULT_MESSAGE_SETTINGS: MessageSettings = {
  // Off until the person turns it on: every text to their phone would be answered.
  answer: false,
  instructions: 'Reply politely and briefly, as my assistant. If you cannot help, say I will get back to them.',
  // Off until turned on, as texts are.
  calls: false,
  callInstructions: '',
  callBack: false,
  callBackFilter: 'answered',
  callBackLine: '',
  country: '',
};

export interface Settings {
  providers: ProviderConfig[];
  activeProviderId: string | null;
  gate: NetGateSettings;
  lastProjectId: string | null;
  /** The last project that is kept (not incognito): where leaving incognito goes. */
  lastKeptProjectId: string | null;
  agent: AgentSettings;
  /** The image and video service (OAIY, or any OpenAI-spec one). */
  media: MediaSettings;
  /** OAIY Desktop, when this page is paired with it. */
  desktop: DesktopSettings | null;
  messages: MessageSettings;
}

export async function loadSettings(): Promise<Settings> {
  await ensureLegacyMigrated();
  const stored = (await get<StoredProvider[]>('providers')) ?? [];
  const providers: ProviderConfig[] = [];
  for (const { apiKeySealed, ...rest } of stored) providers.push({ ...rest, apiKey: await open(apiKeySealed) });
  return {
    providers,
    activeProviderId: (await get<string | null>('active-provider')) ?? providers[0]?.id ?? null,
    gate: (await get<NetGateSettings>('gate')) ?? { mode: 'open', allow: [], deny: [] },
    lastProjectId: (await get<string | null>('last-project')) ?? null,
    lastKeptProjectId: (await get<string | null>('last-kept-project')) ?? null,
    agent: agentSettingsOf(await get<Partial<AgentSettings>>('agent-settings')),
    media: await (async () => {
      const stored = await get<Omit<MediaSettings, 'apiKey'> & { apiKeySealed: Sealed | null }>('media');
      if (!stored) return { ...EMPTY_MEDIA };
      const { apiKeySealed, ...rest } = stored;
      return { ...EMPTY_MEDIA, ...rest, apiKey: await open(apiKeySealed) };
    })(),
    desktop: await (async () => {
      const stored = await get<{ origin: string; tokenSealed: Sealed | null }>('desktop');
      if (!stored) return null;
      const token = await open(stored.tokenSealed);
      return token ? { origin: stored.origin, token } : null;
    })(),
    messages: { ...DEFAULT_MESSAGE_SETTINGS, ...((await get<Partial<MessageSettings>>('messages')) ?? {}) },
  };
}

/** The paired desktop (its token sealed like an API key), or null to forget it. */
export async function saveDesktop(desktop: DesktopSettings | null): Promise<void> {
  await put('desktop', desktop ? { origin: desktop.origin, tokenSealed: await seal(desktop.token) } : null);
}

export async function saveMessages(messages: MessageSettings): Promise<void> {
  await put('messages', messages);
}

export async function saveProviders(providers: ProviderConfig[], activeId: string | null): Promise<void> {
  const stored: StoredProvider[] = [];
  for (const { apiKey, ...rest } of providers) stored.push({ ...rest, apiKeySealed: await seal(apiKey) });
  await put('providers', stored);
  await put('active-provider', activeId);
}

export async function saveAgentSettings(settings: AgentSettings): Promise<void> {
  await put('agent-settings', settings);
}

export async function saveMedia(media: MediaSettings): Promise<void> {
  const { apiKey, ...rest } = media;
  await put('media', { ...rest, apiKeySealed: await seal(apiKey) });
}

export async function saveGate(settings: NetGateSettings): Promise<void> {
  await put('gate', settings);
}

export async function saveLastProject(id: string | null): Promise<void> {
  await put('last-project', id);
}

export async function saveLastKeptProject(id: string | null): Promise<void> {
  await put('last-kept-project', id);
}
