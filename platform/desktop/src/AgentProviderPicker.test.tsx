// An AI provider for the Agent (AgentProviderPicker.tsx): the providers already set up that it can think with
// (OpenAI-compatible and on), presets to add one (LM Studio, Ollama, an API key), the model from the list it gives,
// and what is said when it does not answer. The setup wizard and Settings → Agent both use it.
//
// Same convention as the other panel tests: raw react-dom/client + act.
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({ list: vi.fn(), upsert: vi.fn(), setKey: vi.fn(), models: vi.fn(), remove: vi.fn() }));

vi.mock('./api', async (importOriginal) => {
  const real = await importOriginal<typeof import('./api')>();
  return { ...real, aiProviders: { ...real.aiProviders, list: m.list, upsert: m.upsert, setKey: m.setKey, models: m.models, delete: m.remove } };
});

import { AgentProviderPicker, agentCapable, didNotAnswer, freeId, looksLocal, startingModel, type ProviderPick } from './AgentProviderPicker';
import type { AiProviderPublic } from './api';

const provider = (over: Partial<AiProviderPublic>): AiProviderPublic => ({
  id: 'x',
  name: 'X',
  protocol: 'openai',
  baseUrl: 'http://localhost:1234/v1',
  capabilities: [],
  enabled: true,
  allowLocal: true,
  hasKey: false,
  ...over,
});

let host: HTMLDivElement;
let root: Root;
const onPick = vi.fn<(p: ProviderPick) => void>();
let saved: AiProviderPublic[] = [];

async function settle() {
  for (let i = 0; i < 6; i++) {
    await act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
  }
}

async function render(value: ProviderPick | null = null) {
  await act(async () => {
    root.render(<AgentProviderPicker value={value} onPick={onPick} />);
  });
  await settle();
}

const select = (label: string) => host.querySelector<HTMLSelectElement>(`select[aria-label="${label}"]`)!;
const input = (label: string) => host.querySelector<HTMLInputElement>(`input[aria-label="${label}"]`)!;
const change = async (el: HTMLSelectElement | HTMLInputElement, value: string) => {
  await act(async () => {
    const proto = el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, value);
    el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }));
  });
  await settle();
};
const button = (label: RegExp) => Array.from(host.querySelectorAll<HTMLButtonElement>('button')).find((b) => label.test((b.textContent ?? '').trim()));
const click = async (el: Element | undefined | null) => {
  expect(el).toBeTruthy();
  await act(async () => (el as HTMLElement).click());
  await settle();
};

beforeEach(() => {
  saved = [];
  for (const f of Object.values(m)) f.mockReset();
  m.list.mockImplementation(async () => ({ providers: saved }));
  m.upsert.mockImplementation(async (input: AiProviderPublic) => {
    saved = [...saved.filter((p) => p.id !== input.id), { ...provider({}), ...input, hasKey: false }];
    return { id: input.id };
  });
  m.setKey.mockResolvedValue(undefined);
  m.remove.mockImplementation(async (id: string) => {
    saved = saved.filter((p) => p.id !== id);
  });
  onPick.mockReset();
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

describe('choosing an AI provider for the Agent', () => {
  it('connects Neutrino-2 locally without a key and picks the advertised model, even when listed second', async () => {
    m.models.mockResolvedValue(['another-model', 'neutrino-2']);
    await render();
    await change(select('Provider'), 'preset:fermion-neutrino-2');
    expect(input('Address').value).toBe('http://127.0.0.1:18112/v1');
    expect(input('API key').value).toBe('');
    expect(host.textContent).toContain('--api-key');
    expect(host.textContent).toContain('fermion serve neutrino-2 --port 18112');
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenCalledWith({
      id: 'fermion-neutrino-2',
      name: 'Neutrino-2 (Fermion)',
      protocol: 'openai',
      baseUrl: 'http://127.0.0.1:18112/v1',
      model: 'neutrino-2',
      capabilities: ['chat'],
      enabled: true,
      allowLocal: true,
    });
    expect(m.setKey).not.toHaveBeenCalled();
    expect(m.models).toHaveBeenCalledWith('fermion-neutrino-2');
    expect(onPick).toHaveBeenCalledWith({ provider: 'fermion-neutrino-2', model: 'neutrino-2', name: 'Neutrino-2 (Fermion)' });
  });

  it('saves an optional Fermion key through the gateway without putting it in the provider record', async () => {
    m.models.mockResolvedValue(['neutrino-2']);
    await render();
    await change(select('Provider'), 'preset:fermion-neutrino-2');
    await change(input('API key'), 'local-test-key');
    await click(button(/Connect/));
    expect(m.setKey).toHaveBeenCalledWith('fermion-neutrino-2', 'local-test-key');
    expect(m.upsert.mock.calls[0][0]).not.toHaveProperty('apiKey');
    expect(input('API key')).toBeNull();
    expect(host.textContent).not.toContain('local-test-key');
  });

  it('keeps the saved Fermion key when the user leaves the key field blank on reconnect', async () => {
    saved = [provider({
      id: 'fermion-neutrino-2', name: 'Neutrino-2 (Fermion)', model: 'neutrino-2', baseUrl: 'http://127.0.0.1:18112/v1', hasKey: true,
    })];
    m.models.mockRejectedValueOnce(new Error('connection refused')).mockResolvedValue(['neutrino-2']);
    await render();
    expect(input('API key')).toBeNull();
    await click(button(/Change its address/));
    expect(input('API key').value).toBe('');
    expect(host.textContent).toContain('leave blank to keep the saved key');
    await click(button(/Connect/));
    expect(m.setKey).not.toHaveBeenCalled();
    expect(onPick).toHaveBeenCalledWith({ provider: 'fermion-neutrino-2', model: 'neutrino-2', name: 'Neutrino-2 (Fermion)' });
  });

  it('never selects an unrelated model or borrows a saved key when another server answers on the Fermion port', async () => {
    const disabled = provider({ id: 'fermion-neutrino-2', hasKey: true, enabled: false });
    saved = [disabled];
    m.models.mockResolvedValue(['another-model']);
    await render();
    await change(select('Provider'), 'preset:fermion-neutrino-2');
    await click(button(/Connect/));
    expect(m.models).toHaveBeenCalledWith('fermion-neutrino-2-2');
    expect(saved).toEqual([disabled]);
    expect(host.querySelector('[role="alert"]')!.textContent).toContain('did not list “neutrino-2”');
    expect(host.querySelector('[role="alert"]')!.textContent).not.toContain('did not answer');
    expect(onPick).not.toHaveBeenCalled();
  });

  it('shows the launch command and retries an offline saved Fermion server without rewriting it', async () => {
    saved = [provider({
      id: 'fermion-neutrino-2', name: 'Neutrino-2 (Fermion)', model: 'neutrino-2', baseUrl: 'http://127.0.0.1:18112/v1',
    })];
    m.models.mockRejectedValueOnce(new Error('connection refused')).mockResolvedValue(['neutrino-2']);
    await render();
    expect(host.querySelector('[role="alert"]')!.textContent).toContain('fermion serve neutrino-2 --port 18112');
    await click(button(/Try again/));
    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(m.upsert).not.toHaveBeenCalled();
    expect(onPick).toHaveBeenCalledWith({ provider: 'fermion-neutrino-2', model: 'neutrino-2', name: 'Neutrino-2 (Fermion)' });
  });

  it('adds LM Studio from its preset, on this computer, and starts on the first model it lists', async () => {
    m.models.mockResolvedValue(['qwen3.5-9b', 'gemma-4-e4b']);
    await render();
    // Nothing set up yet: LM Studio's preset, with its address filled in and no key asked.
    expect(select('Provider').value).toBe('preset:lm-studio');
    expect(input('Address').value).toBe('http://localhost:1234/v1');
    expect(host.querySelector('input[aria-label="API key"]')).toBeNull();
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenCalledWith({
      id: 'lm-studio',
      name: 'LM Studio',
      protocol: 'openai',
      baseUrl: 'http://localhost:1234/v1',
      capabilities: ['chat'],
      enabled: true,
      allowLocal: true,
    });
    expect(m.setKey).not.toHaveBeenCalled();
    expect(m.models).toHaveBeenCalledWith('lm-studio');
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'lm-studio', model: 'qwen3.5-9b', name: 'LM Studio' });
    expect(select('Provider').value).toBe('lm-studio');
    // (its models, to choose another; the placeholder stands until the page it is on saves the choice)
    expect(Array.from(select('Model').options).map((o) => o.value).filter(Boolean)).toEqual(['qwen3.5-9b', 'gemma-4-e4b']);
  });

  it('lets the address be emptied and typed again, and asks for one before connecting', async () => {
    await render();
    await change(input('Address'), '');
    // (an emptied field stays empty: the preset's address does not come back under the caret)
    expect(input('Address').value).toBe('');
    await click(button(/Connect/));
    expect(host.querySelector('[role="alert"]')!.textContent).toContain('Enter the server’s address');
    expect(m.upsert).not.toHaveBeenCalled();
    // Another preset chosen: its own address again.
    await change(select('Provider'), 'preset:ollama');
    expect(input('Address').value).toBe('http://localhost:11434/v1');
  });

  it('asks an API provider for its key, keeps it with the desktop, and not on the open web', async () => {
    m.models.mockResolvedValue(['gpt-5.5']);
    await render();
    await change(select('Provider'), 'preset:openai');
    expect(input('Address').value).toBe('https://api.openai.com/v1');
    await click(button(/Connect/));
    expect(host.querySelector('[role="alert"]')!.textContent).toContain('Enter your OpenAI API key');
    expect(m.upsert).not.toHaveBeenCalled();
    await change(input('API key'), ' sk-test ');
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenCalledWith(expect.objectContaining({ id: 'openai', baseUrl: 'https://api.openai.com/v1', allowLocal: false }));
    expect(m.setKey).toHaveBeenCalledWith('openai', 'sk-test');
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'openai', model: 'gpt-5.5', name: 'OpenAI' });
  });

  it('offers the providers already set up that the Agent can think with, and the model it is on', async () => {
    saved = [
      provider({ id: 'ollama', name: 'Ollama', baseUrl: 'http://localhost:11434/v1', model: 'gemma4' }),
      provider({ id: 'claude', name: 'Claude', protocol: 'anthropic', baseUrl: 'https://api.anthropic.com', allowLocal: false }),
      provider({ id: 'off', name: 'Off', enabled: false }),
    ];
    m.models.mockResolvedValue(['qwen3.5', 'gemma4', 'llama3.3']);
    await render({ provider: 'ollama', model: 'llama3.3', name: 'Ollama' });
    const names = Array.from(select('Provider').querySelectorAll('optgroup')[0].querySelectorAll('option')).map((o) => o.textContent);
    expect(names).toEqual(['Ollama']);
    expect(select('Provider').value).toBe('ollama');
    // The model it is on stays chosen.
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'ollama', model: 'llama3.3', name: 'Ollama' });
    await change(select('Model'), 'gemma4');
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'ollama', model: 'gemma4', name: 'Ollama' });
  });

  it('says a local server is not running, and tries again', async () => {
    saved = [provider({ id: 'lm-studio', name: 'LM Studio' })];
    m.models.mockRejectedValueOnce(new Error('502: request failed: connection refused'));
    await render();
    const alert = host.querySelector('[role="alert"]')!;
    expect(alert.textContent).toContain('LM Studio did not answer at http://localhost:1234/v1: is its server running, with a model loaded?');
    expect(onPick).not.toHaveBeenCalled();
    m.models.mockResolvedValue(['nomic-embed-text', 'qwen3.5-9b']);
    await click(button(/Try again/));
    expect(host.querySelector('[role="alert"]')).toBeNull();
    // A provider merely looked at does not change the Agent's model: the person chooses one (its first may embed).
    expect(onPick).not.toHaveBeenCalled();
    expect(select('Model').value).toBe('');
    await change(select('Model'), 'qwen3.5-9b');
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'lm-studio', model: 'qwen3.5-9b', name: 'LM Studio' });
  });

  it('keeps what a provider set up before had when its preset is added again: its model and its other uses', async () => {
    // (switched off in AI providers: not one the Agent can use, so its preset is offered, and updates its entry)
    saved = [provider({ id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', allowLocal: false, model: 'gpt-5.5', capabilities: ['chat', 'transcription'], enabled: false })];
    m.models.mockResolvedValue(['gpt-5.5']);
    await render();
    await change(select('Provider'), 'preset:openai');
    await change(input('API key'), 'sk-new');
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenCalledWith(expect.objectContaining({ id: 'openai', model: 'gpt-5.5', capabilities: ['chat', 'transcription'], enabled: true }));
  });

  it('gives another OpenAI-compatible server an id of its own, named by its address', async () => {
    saved = [provider({ id: 'openai-compatible', name: 'first' })];
    m.models.mockResolvedValue(['m']);
    await render({ provider: 'openai-compatible', model: 'm', name: 'first' });
    await change(select('Provider'), 'preset:openai-compatible');
    await change(input('Address'), 'http://gpu-box.lan:8000/v1');
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenLastCalledWith(expect.objectContaining({ id: 'openai-compatible-2', name: 'gpu-box.lan:8000', allowLocal: true }));
  });
});

describe('a provider that does not answer', () => {
  it('is not kept: a new one is taken out again, and its address stays in the form to change', async () => {
    m.models.mockRejectedValueOnce(new Error('502: error sending request for url (http://localhost:1234/v1/models)'));
    await render();
    await click(button(/Connect/));
    const alert = host.querySelector('[role="alert"]')!;
    expect(alert.textContent).toContain('LM Studio did not answer at http://localhost:1234/v1: is its server running, with a model loaded?');
    // (the HTTP client's own words are for no one)
    expect(alert.textContent).not.toContain('error sending request');
    expect(m.remove).toHaveBeenCalledWith('lm-studio');
    expect(saved).toEqual([]);
    expect(onPick).not.toHaveBeenCalled();
    // Still the preset, its address to change and connect again.
    expect(select('Provider').value).toBe('preset:lm-studio');
    await change(input('Address'), 'http://localhost:1235/v1');
    m.models.mockResolvedValue(['qwen3.5-9b']);
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenLastCalledWith(expect.objectContaining({ id: 'lm-studio', baseUrl: 'http://localhost:1235/v1' }));
    expect(onPick).toHaveBeenLastCalledWith({ provider: 'lm-studio', model: 'qwen3.5-9b', name: 'LM Studio' });
    // Set up now: listed once, under the providers set up, and no longer offered to add.
    const options = Array.from(select('Provider').querySelectorAll('option')).map((o) => o.textContent);
    expect(options.filter((o) => o === 'LM Studio')).toHaveLength(1);
    expect(select('Provider').value).toBe('lm-studio');
  });

  it('set up before: put back as it was when the address typed does not answer either, and kept at one that does', async () => {
    saved = [provider({ id: 'lm-studio', name: 'LM Studio', model: 'old' })];
    m.models.mockRejectedValueOnce(new Error('502: request failed: connection refused'));
    await render();
    await click(button(/Change its address/));
    expect(input('Address').value).toBe('http://localhost:1234/v1');
    await change(input('Address'), 'http://192.168.1.20:1234/v1');
    m.models.mockRejectedValueOnce(new Error('502: request failed: connection refused'));
    await click(button(/^Connect/));
    expect(m.upsert).toHaveBeenLastCalledWith(expect.objectContaining({ id: 'lm-studio', baseUrl: 'http://localhost:1234/v1', model: 'old' }));
    expect(saved[0].baseUrl).toBe('http://localhost:1234/v1');
    expect(host.querySelector('[role="alert"]')!.textContent).toContain('LM Studio did not answer at http://192.168.1.20:1234/v1');
    m.models.mockResolvedValue(['qwen3.5-9b']);
    await click(button(/^Connect/));
    expect(saved[0].baseUrl).toBe('http://192.168.1.20:1234/v1');
    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(input('Address')).toBeNull();
  });

  it('says what it said in words, where it said something (a key refused), and never a socket’s error', () => {
    expect(didNotAnswer('OpenAI', 'https://api.openai.com/v1', false, new Error('502: the provider answered 401: Incorrect API key provided'))).toBe(
      'OpenAI did not answer at https://api.openai.com/v1: check the address and the key. It said: the provider answered 401: Incorrect API key provided',
    );
    expect(didNotAnswer('Ollama', 'http://localhost:11434/v1', true, new Error('502: error sending request for url (http://localhost:11434/v1/models)'))).toBe(
      'Ollama did not answer at http://localhost:11434/v1: is its server running, with a model loaded?',
    );
  });
});

describe('the helpers', () => {
  it('tell a local address from one on the internet', () => {
    for (const url of ['http://localhost:1234/v1', 'http://127.0.0.1:11434', 'http://[::1]:8000', 'http://0.0.0.0:8000', 'http://192.168.1.20:1234', 'http://10.0.0.5', 'http://box.local:8080', 'http://172.20.0.2'])
      expect(looksLocal(url), url).toBe(true);
    for (const url of [
      'https://api.openai.com/v1',
      'https://openrouter.ai/api/v1',
      'http://172.32.0.1',
      'http://172.15.0.1',
      'http://10.example.com/v1',
      'http://127.example.com/v1',
      'http://192.168.example.com/v1',
      'http://172.16.example.com/v1',
      'http://10.0.0.256/v1',
      'not a url',
    ])
      expect(looksLocal(url), url).toBe(false);
  });

  it('pick a free id, the model to start on, and the providers the Agent can use', () => {
    expect(freeId('a', [])).toBe('a');
    expect(freeId('a', ['a', 'a-2'])).toBe('a-3');
    expect(startingModel(['a', 'b', 'c'], 'c', 'b')).toBe('c');
    expect(startingModel(['a', 'b'], 'gone', 'b')).toBe('b');
    expect(startingModel(['a', 'b'], null, null)).toBe('a');
    expect(startingModel([], 'a', 'b')).toBeNull();
    const list = [provider({ id: 'a' }), provider({ id: 'b', protocol: 'anthropic' }), provider({ id: 'c', enabled: false }), provider({ id: 'd', capabilities: ['transcription'] }), provider({ id: 'e', capabilities: ['chat', 'speech'] })];
    expect(agentCapable(list).map((p) => p.id)).toEqual(['a', 'e']);
  });
});

describe('Wave-3 provider picker hardening', () => {
  it('rejects non-local plain http:// URLs instead of granting allowLocal', async () => {
    await render();
    await change(select('Provider'), 'preset:openai-compatible');
    for (const url of ['http://remote.example.com/v1', 'http://10.example.com/v1', 'http://127.example.com/v1']) {
      await change(input('Address'), url);
      await click(button(/Connect/));
      expect(host.querySelector('[role="alert"]')?.textContent, url).toContain('Plain http:// is only allowed');
      expect(m.upsert).not.toHaveBeenCalled();
    }
  });

  it('rolls back upsert when setKey fails on a new provider', async () => {
    m.setKey.mockRejectedValueOnce(new Error('500: keyring locked'));
    await render();
    await change(select('Provider'), 'preset:openai');
    await change(input('API key'), 'sk-broken');
    await click(button(/Connect/));
    expect(m.upsert).toHaveBeenCalledTimes(1);
    expect(m.remove).toHaveBeenCalledWith('openai');
    expect(saved).toEqual([]);
    expect(host.querySelector('[role="alert"]')?.textContent).toContain('keyring locked');
  });

  it('probes via a temporary id without clobbering an existing working API key if probing fails', async () => {
    saved = [
      provider({
        id: 'openai',
        name: 'OpenAI',
        baseUrl: 'https://api.openai.com/v1',
        allowLocal: false,
        hasKey: true,
        model: 'gpt-5.5',
      }),
    ];
    m.models.mockRejectedValueOnce(new Error('502: transient failure'));
    await render();
    await click(button(/Change its address/));
    await change(input('Address'), 'https://api.openai.com/v1');
    await change(input('API key'), 'sk-bad-replacement');
    m.models.mockRejectedValueOnce(new Error('502: 401 invalid key'));
    await click(button(/^Connect/));
    // Must have probed under a temp probe id and deleted it, NEVER calling setKey('openai', ...).
    expect(m.setKey).not.toHaveBeenCalledWith('openai', expect.anything());
    expect(m.setKey).toHaveBeenCalledWith('openai-probe', 'sk-bad-replacement');
    expect(m.remove).toHaveBeenCalledWith('openai-probe');
    expect(saved).toHaveLength(1);
    expect(saved[0].id).toBe('openai');
    expect(saved[0].hasKey).toBe(true);
  });

  it('does not call onPick after unmounting while models are loading', async () => {
    saved = [provider({ id: 'ollama', name: 'Ollama', baseUrl: 'http://localhost:11434/v1', model: 'gemma4' })];
    let resolveModels!: (list: string[]) => void;
    m.models.mockImplementationOnce(() => new Promise<string[]>((r) => (resolveModels = r)));
    await render({ provider: 'ollama', model: 'gemma4', name: 'Ollama' });
    act(() => root.unmount());
    root = createRoot(host);
    await act(async () => resolveModels(['gemma4']));
    await settle();
    expect(onPick).not.toHaveBeenCalled();
  });
});
