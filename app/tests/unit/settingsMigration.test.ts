import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { loadSettings, resetSettingsCacheForTests, saveMessages } from '../../src/settings';

interface MockDbState {
  version: number;
  stores: Map<string, Map<string, unknown>>;
}

/** Minimal synchronous-microtask IndexedDB mock supporting open, cursor, get, put, abort, and databases(). */
function createMockIndexedDb(initial?: Map<string, MockDbState>): {
  idb: IDBFactory;
  dbs: Map<string, MockDbState>;
} {
  const dbs = initial ?? new Map<string, MockDbState>();

  function makeDbHandle(name: string, state: MockDbState): IDBDatabase {
    const handle = {
      name,
      version: state.version,
      get objectStoreNames() {
        const names = [...state.stores.keys()];
        return {
          contains: (s: string) => state.stores.has(s),
          length: names.length,
          item: (i: number) => names[i] ?? null,
          [Symbol.iterator]: () => names[Symbol.iterator](),
        } as unknown as DOMStringList;
      },
      createObjectStore(storeName: string) {
        if (!state.stores.has(storeName)) state.stores.set(storeName, new Map());
        return {} as IDBObjectStore;
      },
      transaction(_storeName: string, _mode: IDBTransactionMode) {
        const tx: Record<string, unknown> = {
          oncomplete: null,
          onerror: null,
          abort() {
            /* handled in open() */
          },
          objectStore(s: string) {
            const map = state.stores.get(s);
            if (!map) throw new Error(`missing store ${s}`);
            return {
              get(key: string) {
                const req: Record<string, unknown> = { result: undefined, error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  req.result = map.get(key);
                  (req.onsuccess as (() => void) | null)?.();
                  (tx.oncomplete as (() => void) | null)?.();
                });
                return req;
              },
              put(value: unknown, key: string) {
                const req: Record<string, unknown> = { result: key, error: null, onsuccess: null, onerror: null };
                queueMicrotask(() => {
                  map.set(key, value);
                  (req.onsuccess as (() => void) | null)?.();
                  (tx.oncomplete as (() => void) | null)?.();
                });
                return req;
              },
              openCursor() {
                const entries = [...map.entries()];
                let idx = 0;
                const req: Record<string, unknown> = { result: null, error: null, onsuccess: null, onerror: null };
                const step = () => {
                  queueMicrotask(() => {
                    if (idx >= entries.length) {
                      req.result = null;
                      (req.onsuccess as (() => void) | null)?.();
                      return;
                    }
                    const [key, value] = entries[idx++];
                    req.result = { key, value, continue: step };
                    (req.onsuccess as (() => void) | null)?.();
                  });
                };
                step();
                return req;
              },
            };
          },
        };
        return tx as unknown as IDBTransaction;
      },
      close() {
        /* no-op */
      },
    };
    return handle as unknown as IDBDatabase;
  }

  const idb = {
    async databases() {
      return [...dbs.entries()].map(([name, s]) => ({ name, version: s.version }));
    },
    open(name: string, version?: number) {
      const req: Record<string, unknown> = {
        result: null,
        error: null,
        transaction: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
      };
      queueMicrotask(() => {
        const existing = dbs.get(name);
        if (!existing) {
          const state: MockDbState = { version: version ?? 1, stores: new Map() };
          let aborted = false;
          req.result = makeDbHandle(name, state);
          req.transaction = {
            abort() {
              aborted = true;
            },
          };
          (req.onupgradeneeded as ((e: { oldVersion: number }) => void) | null)?.({ oldVersion: 0 });
          if (aborted) {
            req.error = new DOMException('Aborted', 'AbortError');
            (req.onerror as (() => void) | null)?.();
            return;
          }
          dbs.set(name, state);
          (req.onsuccess as (() => void) | null)?.();
          return;
        }
        req.result = makeDbHandle(name, existing);
        (req.onsuccess as (() => void) | null)?.();
      });
      return req as unknown as IDBOpenDBRequest;
    },
  } as unknown as IDBFactory;

  return { idb, dbs };
}

async function sealWith(key: CryptoKey, text: string): Promise<{ iv: Uint8Array; data: ArrayBuffer }> {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const data = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, new TextEncoder().encode(text));
  return { iv, data };
}

describe('settings legacy bot.computer -> oaiy-agent migration', () => {
  const originalIndexedDb = globalThis.indexedDB;

  beforeEach(() => {
    resetSettingsCacheForTests();
  });

  afterEach(() => {
    resetSettingsCacheForTests();
    Object.defineProperty(globalThis, 'indexedDB', { value: originalIndexedDb, configurable: true, writable: true });
  });

  it('does not create a legacy bot.computer database on a fresh install', async () => {
    const { idb, dbs } = createMockIndexedDb();
    Object.defineProperty(globalThis, 'indexedDB', { value: idb, configurable: true, writable: true });

    const settings = await loadSettings();
    expect(settings.messages.calls).toBe(false);
    expect(settings.messages.answer).toBe(false);
    expect(dbs.has('bot.computer')).toBe(false);
    expect(dbs.get('oaiy-agent')?.stores.get('kv')?.get('migrated-from-bot-computer')).toBe(true);
  });

  it('migrates messages.calls, providers, encrypted keys, and agent settings from bot.computer', async () => {
    const legacyKey = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    const legacyKv = new Map<string, unknown>([
      ['secret-key', legacyKey],
      ['messages', { answer: true, calls: true, instructions: 'Be polite', callInstructions: 'Book appointments', callBack: false, callBackFilter: 'answered', callBackLine: '', country: 'AU' }],
      ['providers', [{ id: 'p1', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o', apiKeySealed: await sealWith(legacyKey, 'sk-legacy-secret') }]],
      ['active-provider', 'p1'],
      ['media', { apiKeySealed: await sealWith(legacyKey, 'sk-media-secret'), imageModel: 'qwen-image' }],
      ['desktop', { origin: 'http://127.0.0.1:17972', tokenSealed: await sealWith(legacyKey, 'desk-tok-123') }],
      ['last-project', 'proj-42'],
    ]);
    const initial = new Map<string, MockDbState>([
      ['bot.computer', { version: 1, stores: new Map([['kv', legacyKv]]) }],
    ]);
    const { idb, dbs } = createMockIndexedDb(initial);
    Object.defineProperty(globalThis, 'indexedDB', { value: idb, configurable: true, writable: true });

    const settings = await loadSettings();
    expect(settings.messages.calls).toBe(true);
    expect(settings.messages.answer).toBe(true);
    expect(settings.messages.callInstructions).toBe('Book appointments');
    expect(settings.messages.country).toBe('AU');
    expect(settings.providers).toHaveLength(1);
    expect(settings.providers[0].apiKey).toBe('sk-legacy-secret');
    expect(settings.activeProviderId).toBe('p1');
    expect(settings.media.apiKey).toBe('sk-media-secret');
    expect(settings.desktop).toEqual({ origin: 'http://127.0.0.1:17972', token: 'desk-tok-123' });
    expect(settings.lastProjectId).toBe('proj-42');
    // Original database is preserved losslessly.
    expect(dbs.has('bot.computer')).toBe(true);
  });

  it('preserves keys already written to oaiy-agent and re-seals legacy encrypted fields under oaiy-agent secret-key', async () => {
    const legacyKey = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    const newKey = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
    const legacyKv = new Map<string, unknown>([
      ['secret-key', legacyKey],
      ['messages', { answer: true, calls: true, instructions: 'Legacy sms', callInstructions: 'Legacy calls', callBack: false, callBackFilter: 'answered', callBackLine: '', country: 'AU' }],
      ['last-project', 'old-proj'],
      ['desktop', { origin: 'http://127.0.0.1:17972', tokenSealed: await sealWith(legacyKey, 'legacy-desk-token') }],
    ]);
    const newKv = new Map<string, unknown>([
      ['secret-key', newKey],
      ['last-project', 'new-proj'],
      ['providers', [{ id: 'p-new', name: 'New', baseUrl: 'http://127.0.0.1:8080/v1', model: 'qwen', apiKeySealed: await sealWith(newKey, 'sk-new') }]],
    ]);
    const initial = new Map<string, MockDbState>([
      ['bot.computer', { version: 1, stores: new Map([['kv', legacyKv]]) }],
      ['oaiy-agent', { version: 1, stores: new Map([['kv', newKv]]) }],
    ]);
    const { idb } = createMockIndexedDb(initial);
    Object.defineProperty(globalThis, 'indexedDB', { value: idb, configurable: true, writable: true });

    const settings = await loadSettings();
    // Already-present oaiy-agent keys are kept.
    expect(settings.lastProjectId).toBe('new-proj');
    expect(settings.providers[0].id).toBe('p-new');
    expect(settings.providers[0].apiKey).toBe('sk-new');
    // Missing messages and desktop token were migrated & re-sealed cleanly.
    expect(settings.messages.calls).toBe(true);
    expect(settings.messages.answer).toBe(true);
    expect(settings.desktop).toEqual({ origin: 'http://127.0.0.1:17972', token: 'legacy-desk-token' });

    // Turning calls off afterwards stays off across reloads (migration only runs once).
    await saveMessages({ ...settings.messages, calls: false });
    resetSettingsCacheForTests();
    const after = await loadSettings();
    expect(after.messages.calls).toBe(false);
  });
});
