/**
 * One agent request, in either wire shape: Anthropic Messages, or the
 * OpenAI-compatible Chat Completions that OpenAI, Ollama, LM Studio,
 * llama.cpp and most gateways speak. Always streamed; a server that ignores
 * `stream` and answers with JSON is read the same way, and one whose stream
 * cannot be read is asked once more without streaming.
 */
import { AIProviderError, isOpenAIHost, isRecord, postProviderJSON, postProviderStream, sanitizeCount, type SSEEvent } from './providers/aiProvider';
import { providerEndpoints } from './providers/providerConnection';
import { AnthropicStream, OpenAIStream, parseToolArgs, type StreamSink } from './providers/stream';
import type { ProviderConfig } from './providers/types';
import type { ImagePart } from './images';

export { parseToolArgs };

let fallbackCallSeq = 0;

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface ToolCall {
  id: string;
  name: string;
  input: Record<string, unknown>;
  /** Why the arguments could not be read, when they could not. */
  parseError?: string;
}

export interface ToolResult {
  id: string;
  name: string;
  content: string;
  isError: boolean;
  /** Images the tool shows the model (view_image). */
  images?: ImagePart[];
  /** Project files the tool shows the person in the chat (present_file); not sent to the model. */
  files?: string[];
  /** The outcome of softn_check, for the agent's record of failing apps; not sent to the model. */
  check?: { root: string; ok: boolean; text: string };
  /** Pictures generate_image made for a scripted video, for the agent to have reviewed; not sent to the model. */
  review?: FrameReview[];
  /** Clips generate_video made, for the agent to split into frames and verify automatically; not sent to the model. */
  videoReview?: VideoReview[];
  /** The tool started calls (SessionTool.startsCalls, asked of what it answered itself, before any flow's note); not sent to the model. */
  startedCalls?: boolean;
  /** The tool waited for something that is still going on (SessionTool.waited); not sent to the model. */
  waited?: boolean;
  /** VFS path where full verbatim tool output was spilled when it exceeded the inline budget; not sent to the model. */
  spillPath?: string;
}

/** A picture made for a scripted video, and what it is checked against. */
export interface FrameReview {
  path: string;
  kind?: 'start' | 'end' | 'background' | 'character' | 'prop' | 'storyboard';
  shot?: string;
  scene?: string;
  /** The reference images it was made from. */
  references: string[];
  /** The story's folder (where script.md is; '' for the project root). */
  story: string;
  /** What the try before it was sent back for, to check it is fixed. */
  fix?: string;
  /** The user flagged it as wrong: what they said, or true when they said nothing. */
  flagged?: string | true;
  /** Extra project images (e.g. previous scene frames or references) to compare against for continuity. */
  compareWith?: string[];
}

/** A video clip to split into sampled frames and verify against its inputs/script. */
export interface VideoReview {
  path: string;
  shot?: string;
  prompt?: string;
  startImage?: string;
  endImage?: string;
  say?: string;
  soundtrack?: string;
  model?: string;
  /** Desired number of evenly spaced sampled frames (default 6, range 3..12). */
  frameCount?: number;
  /** The story's folder (where script.md is; '' when at project root or standalone). */
  story: string | null;
  /** What the try before it was sent back for, to check it is fixed. */
  fix?: string;
  /** The user flagged it as wrong: what they said, or true when they said nothing. */
  flagged?: string | true;
  /** Extra project images (e.g. previous scene frames or references) to compare against for continuity. */
  compareWith?: string[];
}

/** A file attached to a user message, as saved in the project; for the chat only. */
export interface Attachment {
  name: string;
  /** Where it was saved, without a leading slash. */
  path: string;
  /** For a .softn: the folder it was unpacked into. */
  app?: string;
}

/**
 * Where a turn of a person's conversation came from, and when (the phone's
 * conversations keep a person's calls and texts in one order): kept with the
 * turn, never sent to a model.
 */
export interface TurnPlace {
  /** When it happened (ms). */
  at?: number;
  /** Which of the person's agents it belongs to: their calls' or their texts'. */
  via?: 'call' | 'sms';
}

export type Turn =
  | ({ role: 'user'; text: string; /** The user's original message before OAIY-injected project/file/guide wrappers, for UI replay & summaries. */ displayText?: string; images?: ImagePart[]; attachments?: Attachment[]; /** Written by OAIY (a nudge to finish), not the person. */ automatic?: boolean; /** A summary of everything before it: the model reads from the latest one on. */ summary?: boolean; /** A fresh start (a new phone call): the model reads from here on, what came before kept for the chat and for searching. */ fresh?: boolean; /** Guides read with this request (it plainly asked for that kind of work). */ guides?: string[] } & TurnPlace)
  | ({ role: 'assistant'; text: string; calls: ToolCall[]; anthropicContent?: unknown[]; /** What the model thought first: shown in the chat, never sent back. */ thinking?: string } & TurnPlace)
  | ({ role: 'tool'; results: ToolResult[] } & TurnPlace);

export interface Usage {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
}

export interface Reply {
  text: string;
  thinking: string;
  calls: ToolCall[];
  stopReason: string | null;
  truncated: boolean;
  /** The reply was declined: by the model ('model'), or stopped by its provider's content filter ('filter'). */
  refused?: 'model' | 'filter';
  usage: Usage;
  anthropicContent?: unknown[];
}

/** How hard a model thinks before it answers (OAIY's `reasoning_effort`). */
export type Reasoning = 'none' | 'low' | 'medium' | 'high' | 'max';

/**
 * `low` as OAIY's engine is sent it: a number low on each of its scales (GLM's Low, Qwen's "keep your thinking brief",
 * DeepSeek's own 1-100). The word "low" is 50 there, which an engine from before the bands moved took for GLM's High,
 * with no brief thinking.
 */
export const LOW_EFFORT = 25;

export interface RequestOptions {
  signal?: AbortSignal;
  sink?: StreamSink;
  maxOutputTokens?: number;
  timeoutMs?: number;
  /**
   * How long the reply may take to begin, where that is longer than the pause allowed within it: a local server is silent
   * while it loads a model from disk and reads a long prompt.
   */
  beginMs?: number;
  /**
   * How hard the model thinks first (OAIY's `reasoning_effort`). `none`: not at
   * all (a phone call cannot wait), also asked of other local servers through
   * the chat template; APIs are not asked. Undefined: as the engine is set.
   */
  reasoning?: Reasoning;
  /**
   * The most tokens the model may think before it answers, where it thinks (OAIY's `thinking.budget_tokens`; 0: no
   * limit). With `reasoning` it is asked to think (`type: enabled`); without, the engine's own default says whether
   * it thinks, and this caps it where it does. Not sent where it does not think (`none`), nor to any other server.
   */
  thinkBudget?: number;
  /** A reply that is prose to be read as it is written (a summary): no repeat penalty on it (proseFields). */
  plainProse?: boolean;
  /** How the model is to be sampled, where its makers say (a tool set's): asked of a local server, not of an API. */
  sampling?: { temperature?: number; top_p?: number };
  /** A step after the same step again and again: sampled anew where the server can be asked (variedFields). */
  varied?: boolean;
  /** Strip Anthropic thinking / redacted_thinking blocks when replaying turns (used on signature-error fallback or after prefix pruning). */
  stripAnthropicThinking?: boolean;
  /** Called when a broken SSE stream falls back to a non-streaming JSON request so callers can discard partial streamed state. */
  onFallback?: () => void;
}

/** A text block with no words in it, as an empty reply comes: Anthropic refuses a request that holds one. */
const isEmptyText = (block: unknown): boolean => isRecord(block) && block.type === 'text' && typeof block.text === 'string' && !block.text.trim();

function anthropicMessages(turns: Turn[], stripThinking = false): unknown[] {
  const out: Array<{ role: string; content: unknown[] }> = [];
  const push = (role: string, blocks: unknown[]) => {
    const last = out[out.length - 1];
    if (last && last.role === role) last.content.push(...blocks);
    else out.push({ role, content: [...blocks] });
  };
  // Thinking blocks from earlier user turns are ignored by Anthropic and can carry invalidated signatures
  // after pruning or image omission; only retain signed thinking blocks within the active user turn unless
  // full stripping was explicitly requested.
  let lastUserIdx = -1;
  for (let i = turns.length - 1; i >= 0; i--) {
    const t = turns[i]!;
    if (t.role === 'user' && (!t.automatic || t.summary)) {
      lastUserIdx = i;
      break;
    }
  }
  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i]!;
    if (turn.role === 'user') {
      const blocks: unknown[] = [];
      if (turn.text) blocks.push({ type: 'text', text: turn.text });
      for (const img of turn.images ?? []) blocks.push(anthropicImage(img));
      if (!blocks.length) blocks.push({ type: 'text', text: ' ' });
      push('user', blocks);
    } else if (turn.role === 'assistant') {
      const dropThinking = stripThinking || (lastUserIdx >= 0 && i < lastUserIdx);
      if (turn.anthropicContent?.length) {
        const mapped = turn.anthropicContent
          .filter((b) => !isEmptyText(b) && !(dropThinking && isRecord(b) && (b.type === 'thinking' || b.type === 'redacted_thinking')))
          .map((b) => (isRecord(b) ? { ...b } : b));
        if (mapped.length) {
          push('assistant', mapped);
          continue;
        }
      }
      const blocks: unknown[] = [];
      if (turn.text.trim()) blocks.push({ type: 'text', text: turn.text });
      for (const call of turn.calls) blocks.push({ type: 'tool_use', id: call.id, name: call.name, input: call.input });
      if (blocks.length) push('assistant', blocks);
    } else {
      push('user', turn.results.map((r) => {
        if (r.images?.length) {
          const parts: unknown[] = [];
          if (r.content) parts.push({ type: 'text', text: r.content });
          for (const img of r.images) parts.push(anthropicImage(img));
          return { type: 'tool_result', tool_use_id: r.id, content: parts, is_error: r.isError };
        }
        return { type: 'tool_result', tool_use_id: r.id, content: r.content, is_error: r.isError };
      }));
    }
  }
  // Cache the conversation up to its last cacheable block (Anthropic rejects cache_control on thinking blocks).
  const last = out[out.length - 1];
  if (last) {
    for (let i = last.content.length - 1; i >= 0; i--) {
      const block = last.content[i];
      if (isRecord(block) && block.type !== 'thinking' && block.type !== 'redacted_thinking') {
        last.content[i] = { ...block, cache_control: { type: 'ephemeral' } };
        break;
      }
    }
  }
  return out;
}

function anthropicImage(image: ImagePart): unknown {
  return { type: 'image', source: { type: 'base64', media_type: image.mediaType, data: image.data } };
}

function openAIImage(image: ImagePart): unknown {
  return { type: 'image_url', image_url: { url: `data:${image.mediaType};base64,${image.data}` } };
}

function openAIMessages(system: string, turns: Turn[], includeReasoning: boolean | 'when-present' = false): unknown[] {
  const out: unknown[] = [{ role: 'system', content: system }];
  let lastUserIdx = -1;
  if (includeReasoning) {
    for (let i = turns.length - 1; i >= 0; i--) {
      const t = turns[i]!;
      if (t.role === 'user' && (!t.automatic || t.summary)) {
        lastUserIdx = i;
        break;
      }
    }
  }
  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i]!;
    if (turn.role === 'user') {
      const content = turn.images?.length ? [{ type: 'text', text: turn.text }, ...turn.images.map(openAIImage)] : turn.text;
      // Right after a tool's pictures (a user message of their own, below): one user message, the pictures first. Two in
      // a row, a chat template that wants the roles to take turns refuses (wellFormed joins the conversation's own).
      const last = out[out.length - 1] as { role: string; content: unknown };
      if (last.role === 'user' && Array.isArray(last.content)) last.content = [...last.content, ...(typeof content === 'string' ? [{ type: 'text', text: content }] : content)];
      else out.push({ role: 'user', content });
      continue;
    }
    else if (turn.role === 'assistant') {
      // Content may be empty only beside tool calls; some servers refuse null.
      const message: Record<string, unknown> = { role: 'assistant', content: turn.text || (turn.calls.length ? null : '') };
      if (turn.calls.length) {
        message.tool_calls = turn.calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.input) } }));
        // DeepSeek Reasoner requires `reasoning_content` (even empty) on active-turn tool-call turns;
        // OAIY's engine replays non-empty active-turn reasoning (e.g. Qwen4 interleaved thinking + warm KV cache).
        if (includeReasoning === true && i > lastUserIdx) {
          message.reasoning_content = turn.thinking ?? '';
        } else if (includeReasoning === 'when-present' && i > lastUserIdx && turn.thinking) {
          message.reasoning_content = turn.thinking;
        }
      }
      out.push(message);
    } else {
      for (const r of turn.results) out.push({ role: 'tool', tool_call_id: r.id, content: r.content });
      // A tool message carries text only; its images follow as a user message.
      const images = turn.results.flatMap((r) => (r.images ?? []).map((image) => ({ image, tool: r.name })));
      if (images.length) {
        out.push({
          role: 'user',
          content: [{ type: 'text', text: `The image${images.length === 1 ? '' : 's'} returned by ${[...new Set(images.map((i) => i.tool))].join(', ')} above:` }, ...images.map((i) => openAIImage(i.image))],
        });
      }
    }
  }
  return out;
}

export function decodeAnthropic(data: Record<string, unknown>, parseErrors?: Map<string, string>): Reply {
  const rawContent = Array.isArray(data.content) ? data.content : [];
  const content: unknown[] = [];
  let text = '';
  let thinking = '';
  const calls: ToolCall[] = [];
  for (const block of rawContent) {
    if (!isRecord(block)) {
      content.push(block);
      continue;
    }
    if (block.type === 'text' && typeof block.text === 'string') {
      text += block.text;
      content.push(block);
    } else if (block.type === 'thinking' && typeof block.thinking === 'string') {
      thinking += block.thinking;
      content.push(block);
    } else if (block.type === 'tool_use') {
      const rawId = typeof block.id === 'string' ? block.id.trim() : '';
      const id = rawId || `call_${Date.now().toString(36)}_${++fallbackCallSeq}_${calls.length}`;
      const input = isRecord(block.input) ? block.input : {};
      const parseError = parseErrors?.get(id) ?? (typeof block.id === 'string' && block.id !== id ? parseErrors?.get(block.id) : undefined);
      calls.push({ id, name: String(block.name ?? ''), input, parseError });
      content.push(block.id === id && block.input === input ? block : { ...block, id, input });
    } else {
      content.push(block);
    }
  }
  const usage = isRecord(data.usage) ? data.usage : {};
  const stopReason = typeof data.stop_reason === 'string' ? data.stop_reason : null;
  return {
    text,
    thinking,
    calls,
    stopReason,
    truncated: stopReason === 'max_tokens',
    ...(stopReason === 'refusal' ? { refused: 'model' as const } : {}),
    usage: {
      inputTokens: sanitizeCount(usage.input_tokens) + sanitizeCount(usage.cache_creation_input_tokens) + sanitizeCount(usage.cache_read_input_tokens),
      outputTokens: sanitizeCount(usage.output_tokens),
      cacheReadTokens: sanitizeCount(usage.cache_read_input_tokens),
    },
    anthropicContent: content,
  };
}

function decodeOpenAI(data: Record<string, unknown>): Reply {
  const choice = Array.isArray(data.choices) && isRecord(data.choices[0]) ? data.choices[0] : {};
  const message = isRecord(choice.message) ? choice.message : {};
  const calls: ToolCall[] = [];
  const rawCalls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
  for (const [i, raw] of rawCalls.entries()) {
    if (!isRecord(raw)) continue;
    const fn = isRecord(raw.function) ? raw.function : {};
    let input: Record<string, unknown> = {};
    let parseError: string | undefined;
    const args = fn.arguments;
    if (isRecord(args)) input = args;
    else {
      const parsed = parseToolArgs(typeof args === 'string' ? args : '', String(fn.name ?? ''));
      input = parsed.input;
      parseError = parsed.parseError;
    }
    calls.push({ id: typeof raw.id === 'string' && raw.id ? raw.id : `call_${Date.now().toString(36)}_${++fallbackCallSeq}_${i}`, name: String(fn.name ?? ''), input, parseError });
  }
  const reasoning = typeof message.reasoning_content === 'string' ? message.reasoning_content : typeof message.reasoning === 'string' ? message.reasoning : '';
  const usage = isRecord(data.usage) ? data.usage : {};
  const details = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};
  const finish = typeof choice.finish_reason === 'string' ? choice.finish_reason : null;
  // A model that declines says so in `refusal`, its content empty: those are the reply's words.
  const refusal = typeof message.refusal === 'string' ? message.refusal : '';
  const refused = finish === 'content_filter' ? 'filter' : refusal ? 'model' : undefined;
  return {
    text: [typeof message.content === 'string' ? message.content : '', refusal].filter(Boolean).join('\n\n'),
    thinking: reasoning,
    calls,
    stopReason: finish,
    truncated: finish === 'length',
    ...(refused ? { refused } : {}),
    usage: {
      inputTokens: sanitizeCount(usage.prompt_tokens),
      outputTokens: sanitizeCount(usage.completion_tokens),
      cacheReadTokens: sanitizeCount(details.cached_tokens),
    },
  };
}

/**
 * What the server behind a provider takes of a request's thinking:
 * - `oaiy`: OAIY's engine, its own fields.
 * - `effort`: Ollama, whose OpenAI endpoint turns thinking off for `reasoning_effort: "none"` (its documented switch;
 *   it ignores the chat template's).
 * - `lmstudio`: LM Studio, asked through the chat template, which it may not take from a request (its own setting for
 *   the model is what it reads), so the chip says so.
 * - `template`: another local server (llama.cpp, vLLM, one OAIY Desktop does not say the kind of): the chat template's
 *   switch for off, `chat_template_kwargs`. (`reasoning_effort: "none"` is not sent blind: a vLLM refuses any but
 *   low, medium and high.)
 * - `none`: an online API, which is not asked.
 * - `unknown`: the server cannot be told from here (a route of OAIY Desktop's whose server it does not say), so nothing
 *   is sent.
 */
export type ThinksAs = 'oaiy' | 'effort' | 'lmstudio' | 'template' | 'none' | 'unknown';

/**
 * A provider, as far as its thinking goes: a route that hides its server (OAIY Network's to a worker, OAIY Desktop's to
 * one of its AI providers) says what that server takes (`thinksAs`); any other is known by its own kind.
 */
export type ThinkingProvider = Pick<ProviderConfig, 'type' | 'serverKind'> & { thinksAs?: ThinksAs };

/** What `provider`'s server takes of a request's thinking (see ThinksAs). */
export function thinksAs(provider: ThinkingProvider): ThinksAs {
  if (provider.thinksAs) return provider.thinksAs;
  if (provider.serverKind === 'oaiy') return 'oaiy';
  if (provider.type !== 'local') return 'none';
  return provider.serverKind === 'ollama' ? 'effort' : provider.serverKind === 'lmstudio' ? 'lmstudio' : 'template';
}

/** True when `provider` is backed by OAIY's own engine (direct local or routed OAIY Network worker). */
export function isOaiyLike(provider: ThinkingProvider): boolean {
  return thinksAs(provider) === 'oaiy';
}

/** True when `provider` is backed by a local/self-hosted engine, even when routed through a `type: 'custom'` gateway. */
export function isLocalLike(provider: ThinkingProvider): boolean {
  if (provider.type === 'local') return true;
  const kind = thinksAs(provider);
  return kind === 'oaiy' || kind === 'effort' || kind === 'lmstudio' || kind === 'template';
}

/** Whether OpenAI-format requests for `provider` replay active-turn `reasoning_content` on tool calls. */
export function replaysReasoning(provider: Pick<ProviderConfig, 'type' | 'serverKind' | 'baseUrl' | 'modelId'> & { thinksAs?: ThinksAs }): boolean | 'when-present' {
  if (provider.type === 'anthropic') return false;
  const url = provider.baseUrl ?? '';
  const model = provider.modelId ?? '';
  if (/deepseek/i.test(url) || /deepseek[-_]?(?:r1|reasoner)/i.test(model)) return true;
  return isOaiyLike(provider) ? 'when-present' : false;
}

/**
 * What a Chat Completions request says of the model's thinking. OAIY's engine: `reasoning_effort` (`low` as
 * LOW_EFFORT) and, where it may think, `thinking.budget_tokens` (with `type: enabled` where it is asked to think;
 * without a type the engine's default says whether it does). Another local server: only that it must not think, as it
 * takes that (Ollama `reasoning_effort: "none"`; the rest through the chat template, `enable_thinking: false`). An API,
 * or a server that cannot be told: nothing.
 */
export function thinkingFields(provider: ThinkingProvider, options: Pick<RequestOptions, 'reasoning' | 'thinkBudget'>): Record<string, unknown> {
  const { reasoning, thinkBudget } = options;
  const kind = thinksAs(provider);
  if (kind !== 'oaiy') {
    if (reasoning !== 'none') return {};
    if (kind === 'effort') return { reasoning_effort: 'none' };
    return kind === 'template' || kind === 'lmstudio' ? { chat_template_kwargs: { enable_thinking: false } } : {};
  }
  if (reasoning === 'none') return { reasoning_effort: 'none' };
  const budget = thinkBudget !== undefined && Number.isFinite(thinkBudget) ? { budget_tokens: Math.max(0, Math.floor(thinkBudget)) } : null;
  return {
    ...(reasoning ? { reasoning_effort: reasoning === 'low' ? LOW_EFFORT : reasoning } : {}),
    ...(budget ? { thinking: reasoning ? { type: 'enabled', ...budget } : budget } : {}),
  };
}

/**
 * What a request says of its prose's repeat penalty: none, to OAIY's engine, for a reply that is prose to be read as it
 * is written (`plainProse`: a summary, where the same names rightly come again and again). The engine's penalty on a
 * reply's prose (the person's setting, 1.1 over its last 256 tokens) made Nanbeige 4.3 33B's summary of a conversation
 * three times as long as asked, its sentences twice as long and its small words half as many: word salad; with none,
 * plain English in half the time. Nothing to any other server: an API refuses a field it does not know.
 */
export function proseFields(provider: ThinkingProvider, options: Pick<RequestOptions, 'plainProse'>): Record<string, unknown> {
  return options.plainProse && thinksAs(provider) === 'oaiy' ? { repeat_penalty: 1 } : {};
}

/**
 * What a request asks of its sampling where its step came after the same step again and again (`varied`): a temperature
 * of 1 and a seed of its own, to OAIY's engine and to other local servers, so that a model that writes the same call at
 * the server's own temperature samples another. Nanbeige 4.3 33B (its thinking off) sent code_run the same failing script
 * six times, each step's result saying what was wrong and how to change it, and three more after its conversation was
 * compacted. Nothing to an API: OpenAI's reasoning models refuse a temperature.
 */
export function variedFields(provider: ThinkingProvider, options: Pick<RequestOptions, 'varied'>): Record<string, unknown> {
  if (!options.varied || !isLocalLike(provider)) return {};
  return { temperature: 1, seed: Math.floor(Math.random() * 2 ** 31) };
}

/**
 * POST a request for a streamed reply, its events to `onEvent`. One that could not be read as a stream (a gateway that
 * labels a whole JSON reply as text, a stream with an event that is not JSON: AIProviderError.streamFault) is asked once
 * more without streaming, and read whole: the server did answer, and asked again as it was it answered the same way.
 */
async function postStreamed(
  provider: ProviderConfig,
  url: string,
  body: Record<string, unknown>,
  options: RequestOptions,
  stream: { accept(event: SSEEvent): void; readonly begun: boolean },
): Promise<{ streamed: true } | { streamed: false; data: Record<string, unknown> }> {
  try {
    return await postProviderStream(provider, url, body, { signal: options.signal, timeoutMs: options.timeoutMs, beginMs: options.beginMs, begun: () => stream.begun, onEvent: (event) => stream.accept(event) });
  } catch (error) {
    if (!(error instanceof AIProviderError) || !error.streamFault) throw error;
    options.onFallback?.();
    const whole: Record<string, unknown> = { ...body, stream: false };
    // (it goes with a stream only: OpenAI refuses it without one)
    delete whole.stream_options;
    // (whole, it arrives at once at its end: the longer of the two waits is the least it may take)
    return { streamed: false, data: await postProviderJSON(provider, url, whole, { signal: options.signal, timeoutMs: options.timeoutMs ?? options.beginMs }) };
  }
}

/** Send the conversation and read the whole reply, streaming it to `sink`. */
export async function sendTurn(
  provider: ProviderConfig,
  system: string,
  turns: Turn[],
  tools: ToolSpec[],
  options: RequestOptions = {},
): Promise<Reply> {
  const model = provider.modelId?.trim() ?? '';
  const followsEngine = provider.followEngine === true && provider.serverKind === 'oaiy' && provider.type !== 'anthropic';
  if (!model && !followsEngine) throw new AIProviderError('no-model', `${provider.name} has no model chosen. Open settings and pick one of its models.`);
  const url = providerEndpoints(provider).chat;
  const maxTokens = options.maxOutputTokens ?? 16_384;
  if (provider.type === 'anthropic') {
    const body = {
      model,
      max_tokens: maxTokens,
      stream: true,
      system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
      tools: tools.map((t) => ({ name: t.name, description: t.description, input_schema: t.parameters })),
      messages: anthropicMessages(turns, options.stripAnthropicThinking === true),
    };
    const stream = new AnthropicStream(options.sink);
    const outcome = await postStreamed(provider, url, body, options, stream);
    return decodeAnthropic(outcome.streamed ? stream.result() : outcome.data, outcome.streamed ? stream.parseErrors : undefined);
  }
  const includeReasoning = replaysReasoning({ ...provider, baseUrl: url });
  const body: Record<string, unknown> = {
    // Following OAIY's Engines: no model named, so the engine uses the one chosen there (naming the last one seen would load it back).
    ...(followsEngine ? {} : { model }),
    stream: true,
    stream_options: { include_usage: true },
    messages: openAIMessages(system, turns, includeReasoning),
  };
  if (tools.length) body.tools = tools.map((t) => ({ type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters } }));
  // OpenAI's reasoning models take max_completion_tokens; other servers read max_tokens.
  if (isOpenAIHost(url)) body.max_completion_tokens = maxTokens;
  else body.max_tokens = maxTokens;
  Object.assign(body, thinkingFields(provider, options), proseFields(provider, options), isLocalLike(provider) ? options.sampling : {}, variedFields(provider, options));
  const stream = new OpenAIStream(options.sink);
  const outcome = await postStreamed(provider, url, body, options, stream);
  return decodeOpenAI(outcome.streamed ? stream.result() : outcome.data);
}
