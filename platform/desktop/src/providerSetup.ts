import { aiProviders, type AiCapability, type AiProtocol, type AiProviderInput, type AiProviderPublic } from './api';
import { errorText } from './SetupParts';

/**
 * Setting up an AI provider where a model is chosen: the presets to start from, and saving one only once it answers. The
 * Agent's settings, the setup wizard and Connections → Orchestration share it. Keys go to the desktop's provider store,
 * which never hands them back.
 */

export interface ProviderPreset {
  /** The provider id it is saved as (another OpenAI-compatible server gets a free one). */
  id: string;
  name: string;
  baseUrl: string;
  /** OpenAI's way of asking, unless it says otherwise. */
  protocol?: AiProtocol;
  /** Whether it needs an API key, may take one, or takes none. */
  key: 'required' | 'optional' | 'none';
  help: string;
}

/** Any server that is not one of the named ones: each is added under an id of its own. */
export const ANOTHER_SERVER = 'openai-compatible';

export const PROVIDER_PRESETS: ProviderPreset[] = [
  { id: 'lm-studio', name: 'LM Studio', baseUrl: 'http://localhost:1234/v1', key: 'none', help: 'In LM Studio, load a model and start its server (Developer → Start Server; it listens on port 1234).' },
  { id: 'ollama', name: 'Ollama', baseUrl: 'http://localhost:11434/v1', key: 'none', help: 'Start Ollama and pull a model first: “ollama pull”, then the model’s name as ollama.com lists it.' },
  { id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', key: 'required', help: 'An API key from platform.openai.com. OpenAI charges for what is used.' },
  { id: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com', protocol: 'anthropic', key: 'required', help: 'An API key from console.anthropic.com. Anthropic charges for what is used.' },
  { id: 'openrouter', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', key: 'required', help: 'One key for many vendors’ models, from openrouter.ai/keys. Set a spending limit on the key there.' },
  // (named for where its key comes from: the id is the one saved, kept as it was)
  { id: 'gemini', name: 'Google AI Studio', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', key: 'required', help: 'A key from Google AI Studio (aistudio.google.com/apikey), through Google’s OpenAI-compatible address.' },
  { id: ANOTHER_SERVER, name: 'Another OpenAI-compatible server', baseUrl: '', key: 'optional', help: 'vLLM, llama.cpp’s server, Jan, LocalAI or a hosted API: its address ends in /v1. Most local servers need no key.' },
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

/** A free id for `base` among `taken` (`base`, `base-2`, …). */
export function freeId(base: string, taken: string[]): string {
  if (!taken.includes(base)) return base;
  for (let i = 2; ; i++) if (!taken.includes(`${base}-${i}`)) return `${base}-${i}`;
}

/**
 * Why a provider did not answer, for a person: what to check, and what it said where it said something in words (a
 * key refused, say); never the HTTP client's own "error sending request for url (…)" or a socket's error.
 */
export function didNotAnswer(name: string, url: string, local: boolean, e: unknown): string {
  const said = errorText(e).replace(/\s*\(?\bfor url \([^)]*\)\)?/gi, '').trim();
  const plumbing = /error sending request|connection refused|connect(ion)? error|tcp connect|os error|dns error|timed out|did not answer within|isn’t answering|request failed/i.test(said);
  const words = plumbing || !said ? '' : ` It said: ${said.length > 160 ? `${said.slice(0, 157)}…` : said}`;
  if (!plumbing && /\b40[13]\b/.test(said)) return `${name} ${local ? 'asks for an API key it accepts' : 'did not accept the key'}.${words}`;
  const why = local ? ': is its server running, with a model loaded?' : ': check the address and the key.';
  return `${name} did not answer at ${url}${why}${words}`;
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

/** What a preset is saved as, among the providers there are: its id, and a name to know it by. */
export function savedAs(preset: ProviderPreset, url: string, providers: AiProviderPublic[]): { id: string; name: string } {
  if (preset.id !== ANOTHER_SERVER) return { id: preset.id, name: preset.name };
  let name = preset.name;
  try {
    name = new URL(url).host;
  } catch {
    // (refused below, with the address that is not one)
  }
  return { id: freeId(preset.id, providers.map((p) => p.id)), name };
}

/** What is typed is not enough to try, in words; null where it is. */
export function notReady(preset: ProviderPreset, url: string, key: string): string | null {
  if (!url) return 'Enter the server’s address (it ends in /v1).';
  if (preset.key === 'required' && !key) return `Enter your ${preset.name} API key.`;
  return null;
}

/** Whether two addresses are the same server's. */
export function sameServer(url: string, other: string): boolean {
  try {
    return new URL(other).origin === new URL(url).origin;
  } catch {
    return false;
  }
}

/**
 * Save a provider at `url` (with its key), and give the models it lists: kept only if it answers. One that does not is
 * not left behind, its address gone from the form: a new entry is taken out again, one set up before is put back as it
 * was. A saved key goes to the server it was entered for and to no other. Throws the reason, in words for a person.
 * `wanted` says whether the person still waits for it: null where not.
 */
export async function connectProvider(
  { id, name, url, key, protocol = 'openai' }: { id: string; name: string; url: string; key: string; protocol?: AiProtocol },
  providers: AiProviderPublic[],
  wanted: () => boolean = () => true,
): Promise<string[] | null> {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error('Enter a valid http:// or https:// address (it ends in /v1).');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new Error('Enter an http:// or https:// address.');
  const local = looksLocal(url);
  if (parsed.protocol === 'http:' && !local) {
    throw new Error('Plain http:// is only allowed for servers on this computer or local network; use https:// for remote servers.');
  }
  // (what the entry had is kept: its name, model and what else it is used for, pictures or speech, beside chat)
  const existing = providers.find((p) => p.id === id);
  const capabilities: AiCapability[] = existing && existing.capabilities.length > 0 ? [...new Set<AiCapability>([...existing.capabilities, 'chat'])] : ['chat'];
  const candidate: AiProviderInput = {
    id,
    name: existing?.name ?? name,
    ...(existing?.category ? { category: existing.category } : {}),
    protocol: existing?.protocol ?? protocol,
    baseUrl: url,
    model: existing?.model || undefined,
    capabilities,
    enabled: true,
    allowLocal: local,
  };
  const listed = async (from: string) => {
    try {
      return await aiProviders.models(from);
    } catch (e) {
      throw new Error(didNotAnswer(candidate.name, url, local, e));
    }
  };

  const moved = Boolean(existing?.hasKey) && !sameServer(url, existing!.baseUrl);
  if (existing && (key || moved)) {
    // Tried under a temporary provider id first, so a failed try never clobbers the working key there is, and neither key is
    // ever sent to the other's address.
    const probe = freeId(`${id.slice(0, 52).replace(/-+$/, '') || 'p'}-probe`, providers.map((p) => p.id));
    let probing = false;
    let list: string[];
    try {
      await aiProviders.upsert({ ...candidate, id: probe });
      probing = true;
      if (key) await aiProviders.setKey(probe, key);
      list = await listed(probe);
    } catch (e) {
      throw moved && !key ? new Error(`${errorText(e).replace(/[.\s]*$/, '')}. The saved key is for ${existing.baseUrl}: enter the one for this address.`) : e;
    } finally {
      if (probing) await aiProviders.delete(probe).catch(() => undefined);
    }
    if (!wanted()) return null;
    // (off while its address and its key are not each other's)
    await aiProviders.upsert({ ...candidate, enabled: false });
    try {
      await aiProviders.setKey(id, key || null);
    } catch (e) {
      await aiProviders.upsert(inputOf(existing)).catch(() => undefined);
      throw e;
    }
    await aiProviders.upsert(candidate);
    return list;
  }

  await aiProviders.upsert(candidate);
  try {
    if (key) await aiProviders.setKey(id, key);
    return await listed(id);
  } catch (e) {
    // (put back as it was: a new one out, an old one at its old address)
    await (existing ? aiProviders.upsert(inputOf(existing)) : aiProviders.delete(id)).catch(() => undefined);
    throw e;
  }
}
