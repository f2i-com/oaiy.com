import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, type AgentEvent } from '../../src/agent/agent';
import { OAIY_ENGINE_WINDOW, DEFAULT_LOCAL_WINDOW, contextWindow, detectContextWindow, knownWindow } from '../../src/agent/context';
import { MediaError, generateImage, readDiscovery, type MediaSettings } from '../../src/agent/media';
import { readReviews, writeReviews } from '../../src/agent/review';
import { summarizeCall, toolDoing, toolLabel } from '../../src/ui/chat/tools';
import { applyHunks, parsePatch } from '../../src/agent/patch';
import { isToolBlockedInPlanMode } from '../../src/agent/planMode';
import { pruneOldToolResults } from '../../src/agent/pruner';
import { isLocalLike, isOaiyLike, sendTurn, variedFields, type Turn } from '../../src/agent/protocol';
import { OpenAIStream } from '../../src/agent/providers/stream';
import type { ProviderConfig } from '../../src/agent/providers/types';
import { executeToolBatch, markParallelImageBatches, type BatchCallSpec } from '../../src/agent/toolBatch';
import { mediaTools, runTool, type ToolContext } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';
import { OPENAI } from './fakeProvider';

const ENGINE: ProviderConfig = {
  id: 'e',
  type: 'local',
  serverKind: 'oaiy',
  name: 'OAIY Engine',
  apiKey: '',
  modelId: 'qwen4',
  baseUrl: 'http://127.0.0.1:8080/v1',
};

const WORKER = {
  id: 'w',
  type: 'custom' as const,
  serverKind: 'other' as const,
  thinksAs: 'oaiy' as const,
  name: 'Paired Worker',
  apiKey: 'tok',
  modelId: 'qwen4',
  baseUrl: 'http://127.0.0.1:9000/api/network/nodes/n1/v1',
};

const ROUTED_LOCAL = {
  id: 'rl',
  type: 'custom' as const,
  serverKind: 'other' as const,
  thinksAs: 'template' as const,
  name: 'Desktop vLLM',
  apiKey: 'tok',
  modelId: 'qwen4-35b',
  baseUrl: 'http://127.0.0.1:9000/api/providers/p1/v1',
};

function sseBody(events: Array<Record<string, unknown> | '[DONE]'>): string {
  return events.map((e) => (e === '[DONE]' ? 'data: [DONE]\n\n' : `data: ${JSON.stringify(e)}\n\n`)).join('');
}

function sseResponse(events: Array<Record<string, unknown> | '[DONE]'>): Response {
  return new Response(sseBody(events), { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

describe('OAIY Harness & Qwen4 Regression Fixes', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('recognizes routed local / OAIY Network providers, Qwen4 cloud window, and followEngine discovery', async () => {
    expect(isOaiyLike(ENGINE)).toBe(true);
    expect(isOaiyLike(WORKER)).toBe(true);
    expect(isOaiyLike(ROUTED_LOCAL)).toBe(false);
    expect(isLocalLike(WORKER)).toBe(true);
    expect(isLocalLike(ROUTED_LOCAL)).toBe(true);
    expect(isLocalLike(OPENAI)).toBe(false);

    expect(variedFields(ROUTED_LOCAL, { varied: true })).toMatchObject({ temperature: 1 });
    expect(variedFields(WORKER, { varied: true })).toMatchObject({ temperature: 1 });
    expect(variedFields(OPENAI, { varied: true })).toEqual({});

    expect(knownWindow({ type: 'custom', modelId: 'qwen4-35b-a3b' })).toBe(131_072);
    expect(knownWindow(WORKER)).toBeNull();
    expect(knownWindow(ROUTED_LOCAL)).toBeNull();
    expect(contextWindow(WORKER)).toEqual({ tokens: OAIY_ENGINE_WINDOW, source: 'default' });
    expect(contextWindow(ROUTED_LOCAL)).toEqual({ tokens: DEFAULT_LOCAL_WINDOW, source: 'default' });

    // Empty modelId (`followEngine: true`) still queries /v1/discovery on serverKind: 'oaiy'.
    const seen: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input);
        seen.push(url);
        if (url.endsWith('/v1/discovery')) {
          return new Response(JSON.stringify({ llm: { context_tokens: 32_768 } }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          });
        }
        return new Response('{}', { status: 404 });
      }),
    );
    const detected = await detectContextWindow({ ...ENGINE, modelId: '', followEngine: true });
    expect(detected).toEqual({ tokens: 32_768, how: "OAIY's engine" });
    expect(seen).toContain('http://127.0.0.1:8080/v1/discovery');
  });

  it('replays non-empty active-turn reasoning_content for OAIY engine and omits it when empty or before latest user turn', async () => {
    const sentBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string | URL, init?: RequestInit) => {
        sentBodies.push(JSON.parse(String(init?.body ?? '{}')));
        return sseResponse([
          { choices: [{ index: 0, delta: { content: 'ok' }, finish_reason: 'stop' }] },
          { choices: [], usage: { prompt_tokens: 20, completion_tokens: 1 } },
          '[DONE]',
        ]);
      }),
    );

    const turns: Turn[] = [
      { role: 'user', text: 'First question' },
      { role: 'assistant', text: '', thinking: 'old thought', calls: [{ id: 'c0', name: 'list_files', input: {} }] },
      { role: 'tool', results: [{ id: 'c0', name: 'list_files', content: 'a.txt', isError: false }] },
      { role: 'user', text: 'Second question' },
      { role: 'assistant', text: '', thinking: 'active thought', calls: [{ id: 'c1', name: 'read_file', input: { path: 'a.txt' } }] },
      { role: 'tool', results: [{ id: 'c1', name: 'read_file', content: 'hello', isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c2', name: 'list_files', input: {} }] },
      { role: 'tool', results: [{ id: 'c2', name: 'list_files', content: 'b.txt', isError: false }] },
    ];
    await sendTurn(ENGINE, 'sys', turns, []);
    const msgs = sentBodies[0]!.messages as Array<Record<string, unknown>>;
    const assistants = msgs.filter((m) => m.role === 'assistant');
    expect(assistants[0]!.reasoning_content).toBeUndefined();
    expect(assistants[1]!.reasoning_content).toBe('active thought');
    expect(assistants[2]!.reasoning_content).toBeUndefined();
  });

  it('OpenAIStream splits colliding tool-call index even when id arrives before function.name', () => {
    const started: Array<[number, string, string]> = [];
    const stream = new OpenAIStream({
      text: () => {},
      toolStart: (i, id, name) => started.push([i, id, name]),
      toolArgs: () => {},
    });
    const push = (payload: Record<string, unknown>) => stream.accept({ event: 'message', data: JSON.stringify(payload) });
    push({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'call_1', function: { name: 'list_files', arguments: '{}' } }] } }] });
    // Second call collides on rawIndex 0, sending its new `id` first with no `function.name` yet.
    push({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'call_2', type: 'function' }] } }] });
    push({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { name: 'read_file', arguments: '{"path":"a.ts"}' } }] } }] });
    push({ choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] });
    stream.accept({ event: 'message', data: '[DONE]' });

    const msg = (stream.result().choices as Array<{ message: { tool_calls: Array<{ id: string; function: { name: string; arguments: string } }> } }>)[0]!.message;
    expect(msg.tool_calls).toHaveLength(2);
    expect(msg.tool_calls[0]).toMatchObject({ id: 'call_1', function: { name: 'list_files', arguments: '{}' } });
    expect(msg.tool_calls[1]).toMatchObject({ id: 'call_2', function: { name: 'read_file', arguments: '{"path":"a.ts"}' } });
    expect(started).toEqual([
      [0, 'call_1', 'list_files'],
      [1, 'call_2', 'read_file'],
    ]);
  });

  it('applyHunks preserves trailing newline absence and empty deletion; edit_file preserves CRLF on single-line old_string', async () => {
    const noNl = parsePatch(['*** Begin Patch', '*** Update File: a.txt', '@@', '-hello', '+world', '*** End Patch'].join('\n'))[0]!;
    expect(noNl.kind).toBe('update');
    if (noNl.kind === 'update') {
      const r1 = applyHunks('hello', noNl.hunks);
      expect(r1).toEqual({ ok: true, after: 'world' });
      const r2 = applyHunks('hello\n', noNl.hunks);
      expect(r2).toEqual({ ok: true, after: 'world\n' });
    }
    const delAll = parsePatch(['*** Begin Patch', '*** Update File: a.txt', '@@', '-only', '*** End Patch'].join('\n'))[0]!;
    if (delAll.kind === 'update') {
      expect(applyHunks('only\n', delAll.hunks)).toEqual({ ok: true, after: '' });
    }

    const vfs = new Vfs();
    vfs.writeFile('/win.txt', 'line1\r\nTARGET\r\nline3\r\n');
    const ctx: ToolContext = {
      vfs,
      gate: new NetGate(),
      reads: new Map([['win.txt', vfs.version('/win.txt')]]),
      shell: { cwd: '/', env: {} },
    };
    const editRes = await runTool({ id: 'e1', name: 'edit_file', input: { path: 'win.txt', old_string: 'TARGET', new_string: 'NEW_A\nNEW_B' } }, ctx);
    expect(editRes.isError).toBe(false);
    expect(vfs.readText('/win.txt')).toBe('line1\r\nNEW_A\r\nNEW_B\r\nline3\r\n');
  });

  it('keeps systemPrompt KV-cache stable across charsPerToken shifts and live post-compaction interjections', () => {
    const vfs = new Vfs();
    const provider: ProviderConfig = { ...ENGINE, contextTokens: 16_384 };
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => provider, projectSummary: () => 'proj' });
    const internal = agent as unknown as {
      turns: Turn[];
      charsPerToken: number;
      systemPrompt: string;
    };
    const longReq = 'A'.repeat(20_000);
    internal.turns = [
      { role: 'user', text: longReq },
      { role: 'user', text: '[The user sent this while you worked]\n\ncompacted note' },
      { role: 'assistant', text: 'working', calls: [] },
      { role: 'user', automatic: true, summary: true, text: '[OAIY] The conversation before this point (3 turns) was summarized to fit the model\'s context.\nSummary body.' },
      { role: 'assistant', text: 'continuing', calls: [] },
    ];
    const p1 = internal.systemPrompt;
    expect(p1).toContain('compacted note');

    // Recalibrating charsPerToken must NOT change quoteRoom / systemPrompt length.
    internal.charsPerToken = 2.1;
    expect(internal.systemPrompt).toBe(p1);
    internal.charsPerToken = 6.2;
    expect(internal.systemPrompt).toBe(p1);

    // A live interjection appended AFTER the summary must NOT mutate systemPrompt or duplicate into it.
    internal.turns.push({ role: 'user', text: '[The user sent this while you worked]\n\nlive note still in view' });
    expect(internal.systemPrompt).toBe(p1);
    expect(internal.systemPrompt).not.toContain('live note still in view');
  });

  it('use_tool unwrapping validates name, rejects self-wrapping and non-object arguments, and uses parseToolArgs', () => {
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ENGINE, projectSummary: () => '' });
    const unwrap = (call: { id: string; name: string; input: Record<string, unknown> }) =>
      (agent as unknown as { unwrapped: (c: typeof call) => { name: string; input: Record<string, unknown>; parseError?: string } }).unwrapped(call);

    expect(unwrap({ id: '1', name: 'use_tool', input: { name: '' } }).parseError).toMatch(/non-empty target tool name/);
    expect(unwrap({ id: '2', name: 'use_tool', input: { name: 'use_tool', arguments: {} } }).parseError).toMatch(/cannot wrap itself/);
    expect(unwrap({ id: '3', name: 'use_tool', input: { name: 'read_file', arguments: ['bad'] } }).parseError).toMatch(/JSON object/);
    expect(unwrap({ id: '4', name: 'use_tool', input: { name: 'read_file', arguments: 42 } }).parseError).toMatch(/JSON object/);
    expect(unwrap({ id: '5', name: 'use_tool', input: { name: 'read_file', arguments: '{"path":"a.txt"}' } })).toMatchObject({
      name: 'read_file',
      input: { path: 'a.txt' },
    });
  });

  it('emits stream_reset on mid-stream retry and nudges once on thinking-only empty replies (including truncated)', async () => {
    let callNum = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        callNum++;
        if (callNum === 1) {
          // Stream partial thinking_count then fail with an SSE error carrying tool_contract_error -> triggers retry.
          return sseResponse([
            { oaiy_thinking: { used: 16, budget: 256, done: false } },
            { error: { message: 'tool_contract_error: missing required param path' } },
          ]);
        }
        if (callNum === 2) {
          // Return thinking-only truncated reply (no text, no calls) -> triggers bounded single nudge.
          return sseResponse([
            { choices: [{ index: 0, delta: { reasoning_content: 'still thinking hard...' }, finish_reason: 'length' }] },
            { choices: [], usage: { prompt_tokens: 50, completion_tokens: 256 } },
            '[DONE]',
          ]);
        }
        return sseResponse([
          { choices: [{ index: 0, delta: { content: 'Final concise answer.' }, finish_reason: 'stop' }] },
          { choices: [], usage: { prompt_tokens: 80, completion_tokens: 5 } },
          '[DONE]',
        ]);
      }),
    );

    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ENGINE, projectSummary: () => '' });
    const events: AgentEvent[] = [];
    await agent.run('solve it', (e) => events.push(e));
    expect(events.filter((e) => e.type === 'stream_reset').length).toBeGreaterThanOrEqual(1);
    expect(events.some((e) => e.type === 'nudge' && e.message.includes('thinking'))).toBe(true);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Final concise answer.' });
  });

  it('recounts active pruned ToolResults accurately across undoCheckpoint instead of zeroing blindly', () => {
    const vfs = new Vfs();
    vfs.writeFile('/f.txt', 'v2');
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ENGINE, projectSummary: () => '' });
    const prunedRes = { id: 'c1', name: 'read_file', content: 'very large original output', isError: false };
    const oldPrunedRes = { id: 'c0', name: 'read_file', content: 'older output before summary', isError: false };
    const internal = agent as unknown as {
      turns: Turn[];
      prunedToolContents: WeakMap<object, string>;
      prunedToolCount: number;
      checkpoints: Array<{ id: string; label: string; at: number; files: Array<{ path: string; kind: 'modified'; beforeBytes: Uint8Array | null }> }>;
    };
    internal.prunedToolContents.set(oldPrunedRes, '[pruned]');
    internal.prunedToolContents.set(prunedRes, '[pruned]');
    internal.prunedToolCount = 2;
    internal.turns = [
      { role: 'tool', results: [oldPrunedRes] },
      { role: 'user', automatic: true, summary: true, text: '[OAIY] summary' },
      { role: 'tool', results: [prunedRes] },
    ];
    internal.checkpoints = [
      { id: 'cp-1', label: 'edit f', at: Date.now(), files: [{ path: 'f.txt', kind: 'modified', beforeBytes: new TextEncoder().encode('v1') }] },
    ];
    agent.undoCheckpoint('cp-1');
    expect(internal.prunedToolCount).toBe(1);
    expect(vfs.readText('/f.txt')).toBe('v1');
  });

  it('rename_file and delete_file handle files, binary assets, whole folders, overwrite guards, plan mode, and subtree read caches', async () => {
    expect(isToolBlockedInPlanMode('rename_file')).toBe(true);
    expect(isToolBlockedInPlanMode('delete_file')).toBe(true);

    const vfs = new Vfs();
    vfs.mkdir('/example-app/src', true);
    vfs.mkdir('/example-app/assets', true);
    vfs.writeFile('/example-app/manifest.json', '{"name":"demo"}\n');
    vfs.writeFile('/example-app/src/main.ts', 'export const title = "Old";\n');
    const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x00, 0x01, 0x02]);
    vfs.writeFile('/example-app/assets/logo.png', pngBytes);

    const readSpans = new Map<string, { version: number; start: number; end: number }>([
      ['example-app/src/main.ts\x001:10', { version: vfs.version('/example-app/src/main.ts'), start: 1, end: 10 }],
    ]);
    const ctx: ToolContext = {
      vfs,
      gate: new NetGate(),
      reads: new Map([['example-app/src/main.ts', vfs.version('/example-app/src/main.ts')]]),
      readSpans: readSpans as unknown as ToolContext['readSpans'],
      shell: { cwd: '/', env: {} },
    };

    // Rename whole folder (including binary file & nested subfolders)
    const renDir = await runTool({ id: 'r1', name: 'rename_file', input: { from: 'example-app', to: 'apps/my-app' } }, ctx);
    expect(renDir.isError).toBe(false);
    expect(renDir.content).toContain('renamed folder /example-app -> /apps/my-app');
    expect(vfs.exists('/example-app')).toBe(false);
    expect(vfs.readText('/apps/my-app/manifest.json')).toBe('{"name":"demo"}\n');
    expect(Array.from(vfs.readBytes('/apps/my-app/assets/logo.png'))).toEqual(Array.from(pngBytes));
    // Read version remapped to new path so edit_file succeeds right away without re-reading
    expect(ctx.reads.has('example-app/src/main.ts')).toBe(false);
    expect(ctx.reads.has('apps/my-app/src/main.ts')).toBe(true);
    expect(readSpans.size).toBe(0);
    const editMoved = await runTool(
      { id: 'e2', name: 'edit_file', input: { path: 'apps/my-app/src/main.ts', old_string: '"Old"', new_string: '"New"' } },
      ctx,
    );
    expect(editMoved.isError).toBe(false);
    expect(vfs.readText('/apps/my-app/src/main.ts')).toBe('export const title = "New";\n');

    // Overwrite refusal vs overwrite: true, and self-containment refusal
    vfs.writeFile('/apps/my-app/keep.txt', 'keep');
    const collide = await runTool(
      { id: 'r2', name: 'rename_file', input: { from: 'apps/my-app/manifest.json', to: 'apps/my-app/keep.txt' } },
      ctx,
    );
    expect(collide.isError).toBe(true);
    expect(collide.content).toMatch(/already exists/);

    const intoSelf = await runTool(
      { id: 'r3', name: 'rename_file', input: { from: 'apps/my-app', to: 'apps/my-app/sub' } },
      ctx,
    );
    expect(intoSelf.isError).toBe(true);
    expect(intoSelf.content).toMatch(/inside itself/);

    const over = await runTool(
      { id: 'r4', name: 'rename_file', input: { from: 'apps/my-app/manifest.json', to: 'apps/my-app/keep.txt', overwrite: true } },
      ctx,
    );
    expect(over.isError).toBe(false);
    expect(vfs.readText('/apps/my-app/keep.txt')).toBe('{"name":"demo"}\n');

    // Recursive folder delete clears all descendant read cache entries
    const delDir = await runTool({ id: 'd1', name: 'delete_file', input: { path: 'apps/my-app' } }, ctx);
    expect(delDir.isError).toBe(false);
    expect(delDir.content).toContain('deleted folder /apps/my-app');
    expect(vfs.exists('/apps/my-app')).toBe(false);
    expect(ctx.reads.has('apps/my-app/src/main.ts')).toBe(false);
  });

  it('pruner deduplicates superseded read_file and list_files results while preserving guide markers', () => {
    const big = 'line content here\n'.repeat(40); // > 240 chars
    const turns: Turn[] = [
      { role: 'user', text: 'tidy app' },
      { role: 'assistant', text: '', calls: [{ id: 'c1', name: 'read_file', input: { path: 'src/a.ts' } }] },
      { role: 'tool', results: [{ id: 'c1', name: 'read_file', content: `${big}\n[OAIY] The app guide follows\n`, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c2', name: 'list_files', input: { path: '/' } }] },
      { role: 'tool', results: [{ id: 'c2', name: 'list_files', content: big, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c3', name: 'read_file', input: { path: 'old.ts' } }] },
      { role: 'tool', results: [{ id: 'c3', name: 'read_file', content: big, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c4', name: 'rename_file', input: { from: 'old.ts', to: 'new.ts' } }] },
      { role: 'tool', results: [{ id: 'c4', name: 'rename_file', content: 'renamed file /old.ts -> /new.ts', isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c5', name: 'read_file', input: { path: 'src/a.ts' } }, { id: 'c6', name: 'list_files', input: { path: '/' } }] },
      { role: 'tool', results: [{ id: 'c5', name: 'read_file', content: 'fresh a.ts', isError: false }, { id: 'c6', name: 'list_files', content: 'fresh list', isError: false }] },
    ];
    const res = pruneOldToolResults(turns, 0, { protectRecentTurns: 2 });
    expect(res.prunedResults).toBe(3);
    const t1 = (res.turns[2] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    const t2 = (res.turns[4] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    const t3 = (res.turns[6] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    expect(t1).toContain('[superseded: older read of /src/a.ts (re-read later');
    expect(t1).toContain('[OAIY] The app guide follows');
    expect(t2).toContain('[superseded: older listing of / (listed again later');
    expect(t3).toContain('[superseded: older read of /old.ts (renamed later');
    // Protected tail stays verbatim
    expect((res.turns[10] as Extract<Turn, { role: 'tool' }>).results[0]!.content).toBe('fresh a.ts');
  });

  it('Stage-2 compaction appends verified state snapshot with renames, deletes, plan, and recent errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        sseResponse([
          { choices: [{ index: 0, delta: { content: 'Goal: tidy demo app and fix build.' }, finish_reason: 'stop' }] },
          { choices: [], usage: { prompt_tokens: 100, completion_tokens: 12 } },
          '[DONE]',
        ]),
      ),
    );
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...ENGINE, contextTokens: 16_384 }), projectSummary: () => 'proj' });
    const internal = agent as unknown as {
      turns: Turn[];
      plan: { goal: string; items: Array<{ text: string; status: 'done' | 'active' | 'pending' }> } | null;
    };
    internal.plan = { goal: 'Tidy app', items: [{ text: 'Rename folder', status: 'done' }, { text: 'Fix lint', status: 'active' }] };
    internal.turns = [
      { role: 'user', text: 'tidy example project' },
      { role: 'assistant', text: 'renaming', calls: [{ id: '1', name: 'rename_file', input: { from: 'example', to: 'app' } }, { id: '2', name: 'delete_file', input: { path: 'unused.txt' } }] },
      { role: 'tool', results: [{ id: '1', name: 'rename_file', content: 'renamed folder /example -> /app', isError: false }, { id: '2', name: 'delete_file', content: 'deleted /unused.txt', isError: false }] },
      { role: 'assistant', text: 'editing', calls: [{ id: '3', name: 'edit_file', input: { path: 'app/index.ts', old_string: 'a', new_string: 'b' } }] },
      { role: 'tool', results: [{ id: '3', name: 'edit_file', content: 'Error: old_string not found', isError: true }] },
      { role: 'user', text: 'x'.repeat(16_000) },
      { role: 'assistant', text: 'still working', calls: [] },
    ];
    await agent.compactNow(() => {});
    const summaryTurn = agent.view().find((t) => t.role === 'user' && t.summary) as Extract<Turn, { role: 'user' }> | undefined;
    expect(summaryTurn).toBeDefined();
    expect(summaryTurn!.text).toContain('Verified state snapshot:');
    expect(summaryTurn!.text).toContain('example -> app');
    expect(summaryTurn!.text).toContain('unused.txt');
    expect(summaryTurn!.text).toContain('[done] Rename folder');
    expect(summaryTurn!.text).toContain('edit_file: Error: old_string not found');
  });

  it('markParallelImageBatches overlaps independent generate_image calls in isolated pools without overlapping view_image or dependent edits', async () => {
    const specs: BatchCallSpec[] = [
      { index: 0, call: { id: '1', name: 'generate_image', input: { prompt: 'logo', path: 'assets/logo.png' } }, parallel: false },
      { index: 1, call: { id: '2', name: 'generate_image', input: { prompt: 'hero', path: 'assets/hero.png' } }, parallel: false },
      { index: 2, call: { id: '3', name: 'view_image', input: { path: 'assets/logo.png' } }, parallel: true },
      { index: 3, call: { id: '4', name: 'generate_image', input: { prompt: 'base', path: 'assets/base.png' } }, parallel: false },
      { index: 4, call: { id: '5', name: 'generate_image', input: { prompt: 'edit', path: 'assets/edited.png', reference_images: ['assets/base.png'] } }, parallel: false },
      { index: 5, call: { id: '6', name: 'generate_image', input: { prompt: 'a', path: 'assets/a.png', release: true } }, parallel: false },
      { index: 6, call: { id: '7', name: 'generate_image', input: { prompt: 'b', path: 'assets/b.png' } }, parallel: false },
    ];
    markParallelImageBatches(specs, () => true);
    expect(specs[0]!.parallel).toBe(true);
    expect(specs[1]!.parallel).toBe(true);
    expect(specs[0]!.group).toBe(specs[1]!.group);
    expect(specs[2]!.group).toBeUndefined();
    // Dependent edit: base.png runs alone first (sequential barrier before edited.png).
    expect(specs[3]!.parallel).toBe(false);
    // Once base.png finishes, edited.png and independent a.png (ending with release: true) can batch together,
    // while b.png after release: true stays isolated so it does not race unload.
    expect(specs[4]!.parallel).toBe(true);
    expect(specs[5]!.parallel).toBe(true);
    expect(specs[4]!.group).toBe(specs[5]!.group);
    expect(specs[6]!.parallel).toBe(false);

    // A standalone pair [base.png, edit(ref: base.png)] stays completely sequential.
    const chain: BatchCallSpec[] = [
      { index: 0, call: { id: 'c1', name: 'generate_image', input: { prompt: 'base', path: 'base.png' } }, parallel: false },
      { index: 1, call: { id: 'c2', name: 'generate_image', input: { prompt: 'edit', path: 'out.png', reference_images: ['base.png'] } }, parallel: false },
    ];
    markParallelImageBatches(chain, () => true);
    expect(chain[0]!.parallel).toBe(false);
    expect(chain[1]!.parallel).toBe(false);

    // Confirm view_image strictly waits for both generate_image calls to finish before dispatching.
    const log: string[] = [];
    await executeToolBatch(specs.slice(0, 3), {
      dispatch: async (s) => {
        log.push(`start:${s.call.id}`);
        if (s.call.id === '1') await new Promise((r) => setTimeout(r, 20));
        log.push(`end:${s.call.id}`);
        return s.call.id;
      },
      onCommit: () => {},
      onSkipped: (s) => s.call.id,
    });
    expect(log.indexOf('start:2')).toBeLessThan(log.indexOf('end:1'));
    expect(log.indexOf('start:3')).toBeGreaterThan(log.indexOf('end:1'));
    expect(log.indexOf('start:3')).toBeGreaterThan(log.indexOf('end:2'));
  });

  it('generateImage forwards release: true to local OAIY Studio and omits it by default or for OpenAI', async () => {
    const bodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        bodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>);
        return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }),
    );
    const localMedia: MediaSettings = {
      baseUrl: 'http://127.0.0.1:8080/v1',
      apiKey: '',
      enabled: true,
      imageModel: 'ming-image-0.2-design',
      imageModels: [{ id: 'ming-image-0.2-design' }],
      videoModels: [],
    };
    await generateImage(localMedia, { prompt: 'one' });
    await generateImage(localMedia, { prompt: 'two', release: true });
    const openaiMedia: MediaSettings = { ...localMedia, baseUrl: 'https://api.openai.com/v1', imageModel: 'gpt-image-1' };
    await generateImage(openaiMedia, { prompt: 'three', release: true });

    expect(bodies[0]).not.toHaveProperty('release');
    expect(bodies[1]).toHaveProperty('release', true);
    expect(bodies[2]).not.toHaveProperty('release');
  });

  it('audit fixes: negative_prompt omission/drop, size normalization, pre-flight validation, vision:false, schemeless baseUrl, rename read/review safety, normalized batching, and rename labels', async () => {
    // 1. readDiscovery preserves explicit vision boolean on llm details
    const found = readDiscovery(
      {
        service: 'oaiy-studio',
        version: '0.1',
        models: {
          llm: [
            { id: 'qwen4-35b-a3b', default: true, loaded: true, vision: false, egpu: false },
            { id: 'qwen3-vl', default: false, loaded: false, vision: true, egpu: false },
          ],
          image: [{ id: 'ming', architecture: 'ming-image', negative_prompt: false, edits: false, max_references: 0 }],
        },
      },
      'http://127.0.0.1:8080',
    );
    expect(found.llm.details[0]?.vision).toBe(false);
    expect(found.llm.details[1]?.vision).toBe(true);

    // 2. mediaTools handles schemeless baseUrl and omits negative_prompt when all image models reject it
    const mingMedia: MediaSettings = {
      baseUrl: '127.0.0.1:8080',
      apiKey: '',
      enabled: true,
      imageModel: 'ming',
      imageModels: [{ id: 'ming', architecture: 'ming-image', negativePrompt: false, edits: true, maxReferences: 1 }],
      videoModels: [],
    };
    const specs = mediaTools(mingMedia);
    const genSpec = specs.find((s) => s.name === 'generate_image')!;
    expect(genSpec.description).toContain('127.0.0.1:8080');
    expect((genSpec.parameters.properties as Record<string, unknown>).negative_prompt).toBeUndefined();

    // 3. generate_image normalizes size, drops unsupported negative_prompt with note, respects ctx.images === false, and validates pre-flight
    const seenBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        seenBodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>);
        return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'ming', size: '1248x832' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }),
    );
    const vfs = new Vfs();
    vfs.mkdir('/dir.png', true);
    vfs.writeFile('/ref1.png', new Uint8Array([137, 80, 78, 71]));
    vfs.writeFile('/ref2.png', new Uint8Array([137, 80, 78, 71]));
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => mingMedia, images: false };

    const badEmpty = await runTool({ id: 'e1', name: 'generate_image', input: { prompt: 'x', path: '///' } }, ctx);
    expect(badEmpty.isError).toBe(true);
    const badDir = await runTool({ id: 'e2', name: 'generate_image', input: { prompt: 'x', path: 'dir.png' } }, ctx);
    expect(badDir.isError).toBe(true);
    const badRefs = await runTool({ id: 'e3', name: 'generate_image', input: { prompt: 'x', path: 'out.png', reference_images: ['ref1.png', 'ref2.png'] } }, ctx);
    expect(badRefs.isError).toBe(true);
    expect(seenBodies).toHaveLength(0);

    const okRes = await runTool(
      { id: 'ok1', name: 'generate_image', input: { prompt: 'logo', path: 'assets/logo.png', size: '1248 × 832 px', negative_prompt: 'blurry' } },
      ctx,
    );
    expect(okRes.isError).toBe(false);
    expect(seenBodies[0]?.size).toBe('1248x832');
    expect(seenBodies[0]).not.toHaveProperty('negative_prompt');
    expect(okRes.content).toContain('omitted negative_prompt');
    expect(okRes.content).toContain('text-only');

    // Invalid JSON/base64 raises MediaError
    vi.stubGlobal('fetch', vi.fn(async () => new Response('not-json', { status: 200 })));
    await expect(generateImage(mingMedia, { prompt: 'x' })).rejects.toBeInstanceOf(MediaError);

    // 4. rename_file does not promote stale ctx.reads and remaps/deletes reviews.json entries
    vfs.writeFile('/src/a.txt', 'v1', { parents: true });
    const staleVer = vfs.version('/src/a.txt');
    ctx.reads.set('src/a.txt', staleVer);
    vfs.writeFile('/src/a.txt', 'v2'); // read is now stale!
    writeReviews(vfs, { 'src/shot.png': { hash: 'h', verdict: 'pass', redos: 0, references: ['src/ref.png'] } });
    const mv = await runTool({ id: 'r1', name: 'rename_file', input: { from: 'src', to: 'dst' } }, ctx);
    expect(mv.isError).toBe(false);
    expect(ctx.reads.has('dst/a.txt')).toBe(false);
    expect(readReviews(vfs)['dst/shot.png']?.references).toEqual(['dst/ref.png']);
    expect(readReviews(vfs)['src/shot.png']).toBeUndefined();
    await runTool({ id: 'd1', name: 'delete_file', input: { path: 'dst' } }, ctx);
    expect(readReviews(vfs)['dst/shot.png']).toBeUndefined();

    // 5. pruner records rename destination as overwritten
    const pruned = pruneOldToolResults(
      [
        { role: 'assistant', text: '', calls: [{ id: 'c1', name: 'read_file', input: { path: 'dst.txt' } }] },
        { role: 'tool', results: [{ id: 'c1', name: 'read_file', content: 'x'.repeat(2000), isError: false }] },
        { role: 'assistant', text: '', calls: [{ id: 'c2', name: 'rename_file', input: { from: 'src.txt', to: 'dst.txt', overwrite: true } }] },
        { role: 'tool', results: [{ id: 'c2', name: 'rename_file', content: 'renamed', isError: false }] },
        { role: 'user', text: 't1' },
        { role: 'assistant', text: 'a1', calls: [] },
        { role: 'user', text: 't2' },
        { role: 'assistant', text: 'a2', calls: [] },
        { role: 'user', text: 't3' },
        { role: 'assistant', text: 'a3', calls: [] },
        { role: 'user', text: 't4' },
        { role: 'assistant', text: 'a4', calls: [] },
      ],
      0,
      { protectRecentTurns: 2 },
    );
    expect(pruned.prunedResults).toBe(1);
    expect((pruned.turns[1] as Extract<Turn, { role: 'tool' }>).results[0]!.content).toContain('overwritten');

    // 6. markParallelImageBatches detects path collisions after normalizing `..`
    const colliding: BatchCallSpec[] = [
      { index: 0, call: { id: 'p1', name: 'generate_image', input: { prompt: 'a', path: 'assets/../hero.png' } }, parallel: false },
      { index: 1, call: { id: 'p2', name: 'generate_image', input: { prompt: 'b', path: 'hero.png' } }, parallel: false },
    ];
    markParallelImageBatches(colliding, () => true);
    expect(colliding[0]!.parallel).toBe(false);
    expect(colliding[1]!.parallel).toBe(false);

    // 7. rename_file chat UI labels
    expect(toolLabel('rename_file')).toBe('Renamed');
    expect(toolDoing('rename_file')).toBe('Renaming');
    expect(summarizeCall({ id: 'u1', name: 'rename_file', input: { from: '/old', to: '/new' } })).toBe('/old → /new');
  });
});
