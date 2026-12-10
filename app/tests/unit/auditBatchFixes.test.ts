import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, type AgentEvent } from '../../src/agent/agent';
import { overflowWindow } from '../../src/agent/context';
import type { Turn } from '../../src/agent/protocol';
import { OpenAIStream } from '../../src/agent/providers/stream';
import type { ProviderConfig } from '../../src/agent/providers/types';
import { pruneOldToolResults } from '../../src/agent/pruner';
import { RepeatToolGuard } from '../../src/agent/repeatGuard';
import { runTool, type ToolContext } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';

const ENGINE: ProviderConfig = {
  id: 'oaiy',
  name: 'OAIY Engine',
  type: 'local',
  serverKind: 'oaiy',
  baseUrl: 'http://127.0.0.1:17974/v1',
  apiKey: '',
  modelId: 'qwen4-35b',
  contextTokens: 32_768,
};

function sseResponse(events: unknown[]): Response {
  const body = events.map((e) => (typeof e === 'string' ? `data: ${e}\n\n` : `data: ${JSON.stringify(e)}\n\n`)).join('');
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

describe('OAIY Audit Batch Regression Tests', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('overflowWindow parses Anthropic "tokens > N maximum" error messages', () => {
    const out = overflowWindow('prompt is too long: 250000 tokens > 200000 maximum');
    expect(out.overflow).toBe(true);
    expect(out.tokens).toBe(200_000);
  });

  it('OpenAIStream splits sequential calls emitted at reused index 0 with empty/identical id', () => {
    const stream = new OpenAIStream();
    stream.accept({
      event: '',
      data: JSON.stringify({
        choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_0', function: { name: 'read_file', arguments: '{"path":"a.ts"}' } }] } }],
      }),
    });
    // Server reuses index: 0 with the same id (or empty id) and sends a new function name.
    stream.accept({
      event: '',
      data: JSON.stringify({
        choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_0', function: { name: 'read_file', arguments: '{"path":"b.ts"}' } }] }, finish_reason: 'tool_calls' }],
      }),
    });
    stream.accept({ event: '', data: '[DONE]' });
    const res = stream.result();
    const calls = ((res.choices as Array<{ message: { tool_calls: Array<{ function: { name: string; arguments: string } }> } }>)[0]!.message.tool_calls);
    expect(calls).toHaveLength(2);
    expect(calls[0]!.function.arguments).toBe('{"path":"a.ts"}');
    expect(calls[1]!.function.arguments).toBe('{"path":"b.ts"}');
  });

  it('Agent.run deduplicates colliding tool call IDs within a parallel batch so both results survive', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/a.ts', 'alpha\n');
    vfs.writeFile('/b.ts', 'beta\n');

    let step = 0;
    const seenToolIds: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        step++;
        if (step === 1) {
          // Two parallel tool calls with IDENTICAL call_same id (same-tick collision)
          return sseResponse([
            {
              choices: [
                {
                  index: 0,
                  delta: {
                    tool_calls: [
                      { index: 0, id: 'call_same', function: { name: 'read_file', arguments: '{"path":"a.ts"}' } },
                      { index: 1, id: 'call_same', function: { name: 'read_file', arguments: '{"path":"b.ts"}' } },
                    ],
                  },
                  finish_reason: 'tool_calls',
                },
              ],
            },
            { choices: [], usage: { prompt_tokens: 100, completion_tokens: 20 } },
            '[DONE]',
          ]);
        }
        const body = JSON.parse(String(init?.body ?? '{}')) as { messages?: Array<{ role: string; tool_call_id?: string; content?: string }> };
        const toolMsgs = (body.messages ?? []).filter((m) => m.role === 'tool');
        for (const m of toolMsgs) if (m.tool_call_id) seenToolIds.push(m.tool_call_id);
        expect(toolMsgs).toHaveLength(2);
        expect(toolMsgs[0]!.content).toContain('alpha');
        expect(toolMsgs[1]!.content).toContain('beta');
        return sseResponse([
          { choices: [{ index: 0, delta: { content: 'Read both files.' }, finish_reason: 'stop' }] },
          { choices: [], usage: { prompt_tokens: 120, completion_tokens: 10 } },
          '[DONE]',
        ]);
      }),
    );

    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ENGINE, projectSummary: () => 'proj' });
    const events: AgentEvent[] = [];
    await agent.run('read a.ts and b.ts', (e) => events.push(e));
    expect(seenToolIds).toHaveLength(2);
    expect(seenToolIds[0]).not.toBe(seenToolIds[1]);
    expect(events.some((e) => e.type === 'done')).toBe(true);
  });

  it('pruneOldToolResults unwraps use_tool, preserves spill pointers, and keeps full reads across edit_file', () => {
    const spillLine = '[Full output (40000 chars) saved verbatim to /.oaiy/spill/tool-c1.txt — read with read_file]';
    const turns: Turn[] = [
      { role: 'user', text: 'inspect and edit' },
      { role: 'assistant', text: '', calls: [{ id: 'c1', name: 'use_tool', input: { name: 'read_file', arguments: { path: 'app.ts', offset: 1, limit: 400 } } }] },
      { role: 'tool', results: [{ id: 'c1', name: 'read_file', content: `${'A'.repeat(20_000)}\n${spillLine}`, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c2', name: 'edit_file', input: { path: 'app.ts', old_string: 'a', new_string: 'b' } }] },
      { role: 'tool', results: [{ id: 'c2', name: 'edit_file', content: 'edited /app.ts', isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c3', name: 'read_file', input: { path: 'other.ts' } }] },
      { role: 'tool', results: [{ id: 'c3', name: 'read_file', content: 'B'.repeat(20_000), isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c4', name: 'copy_file', input: { from: 'src.ts', to: 'other.ts', overwrite: true } }] },
      { role: 'tool', results: [{ id: 'c4', name: 'copy_file', content: 'copied /src.ts -> /other.ts', isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c5', name: 'read_file', input: { path: 'app.ts' } }] },
      { role: 'tool', results: [{ id: 'c5', name: 'read_file', content: 'fresh app.ts', isError: false }] },
    ];
    const res = pruneOldToolResults(turns, 0, { protectRecentTurns: 2 });
    const t1 = (res.turns[2] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    const t3 = (res.turns[6] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    // c1 (via use_tool) was superseded by c5 (equivalent default read_file), and preserved its spill line!
    expect(t1).toContain('[superseded: older read of /app.ts (re-read later');
    expect(t1).toContain(spillLine);
    // c3 was superseded by copy_file overwrite!
    expect(t3).toContain('[superseded: older read of /other.ts (overwritten later');

    // Verify edit_file alone does NOT supersede an earlier full read when there is no later re-read.
    const editOnly = pruneOldToolResults(turns.slice(0, 7), 0, { protectRecentTurns: 2, thresholdChars: 50_000 });
    const editOnlyT1 = (editOnly.turns[2] as Extract<Turn, { role: 'tool' }>).results[0]!.content;
    expect(editOnlyT1).not.toContain('[superseded:');
  });

  it('RepeatToolGuard detects Period-4 cycles, target-scoped error streaks, and non-mutating calls', () => {
    const guard = new RepeatToolGuard();
    // Period-4 cycle: A -> B -> C -> D repeated 3 times
    const cycle = [
      { id: '1', name: 'read_file', input: { path: 'a.ts' } },
      { id: '2', name: 'read_file', input: { path: 'b.ts' } },
      { id: '3', name: 'read_file', input: { path: 'c.ts' } },
      { id: '4', name: 'read_file', input: { path: 'd.ts' } },
    ];
    let last = null;
    for (let rep = 0; rep < 3; rep++) {
      for (const c of cycle) last = guard.observe(c, { isError: false, mutated: false });
    }
    expect(last?.kind).toBe('cycle');

    // Target-scoped error streak on same file with varying edit_file payloads -> warn at 4, hardStop at 7
    const guard2 = new RepeatToolGuard();
    let warn4 = null;
    let stop7 = null;
    for (let i = 1; i <= 7; i++) {
      const rem = guard2.observe(
        { name: 'edit_file', input: { path: 'src/app.ts', old_string: `old_${i}`, new_string: `new_${i}` } },
        { isError: true, errorText: `Error: old_${i} not found`, mutated: false },
      );
      if (i === 4) warn4 = rem;
      if (i === 7) stop7 = rem;
    }
    expect(warn4?.kind).toBe('error-repeat');
    expect(warn4?.hardStop).toBeFalsy();
    expect(stop7?.kind).toBe('error-repeat');
    expect(stop7?.hardStop).toBe(true);
  });

  it('multi-round compaction preserves Verified state snapshot paths, avoids nested Earlier summary, and keeps reasoning_content warm', async () => {
    let seenSummarizerBodies: Array<Record<string, unknown>> = [];
    let failSummarize = false;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const parsed = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        seenSummarizerBodies.push(parsed);
        if (failSummarize) {
          return new Response(JSON.stringify({ error: { message: 'boom' } }), { status: 500 });
        }
        return sseResponse([
          {
            choices: [
              {
                index: 0,
                delta: {
                  content: 'Worked on alpha.ts and beta.ts.\n\nVerified state snapshot:\n- Modified/created: stale.ts',
                },
                finish_reason: 'stop',
              },
            ],
          },
          { choices: [], usage: { prompt_tokens: 100, completion_tokens: 20 } },
          '[DONE]',
        ]);
      }),
    );

    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...ENGINE, contextTokens: 32_768 }), projectSummary: () => 'proj' });
    const internal = agent as unknown as { turns: Turn[] };
    internal.turns = [
      { role: 'user', text: 'build project' },
      { role: 'assistant', text: 'writing alpha', thinking: 'active reasoning block', calls: [{ id: 'c1', name: 'write_file', input: { path: '/alpha.ts', content: '1' } }] },
      { role: 'tool', results: [{ id: 'c1', name: 'write_file', content: 'wrote /alpha.ts', isError: false }] },
      { role: 'assistant', text: 'writing beta', calls: [{ id: 'c2', name: 'write_file', input: { path: 'beta.ts', content: '2' } }] },
      { role: 'tool', results: [{ id: 'c2', name: 'write_file', content: 'wrote /beta.ts', isError: false }] },
      { role: 'assistant', text: 'reading big file', calls: [{ id: 'c_tail1', name: 'read_file', input: { path: 'big.ts' } }] },
      { role: 'tool', results: [{ id: 'c_tail1', name: 'read_file', content: 'x'.repeat(24_000), isError: false }] },
    ];

    // Round 1: LLM summary — verify summarizer request kept reasoning_content on active-turn assistant (automatic: true)
    await agent.compactNow(() => {});
    const req1Msgs = (seenSummarizerBodies[0]?.messages ?? []) as Array<{ role: string; reasoning_content?: string }>;
    const assistantMsg = req1Msgs.find((m) => m.role === 'assistant');
    expect(assistantMsg?.reasoning_content).toBe('active reasoning block');

    const sum1 = agent.view().find((t) => t.role === 'user' && t.summary) as Extract<Turn, { role: 'user' }>;
    expect(sum1).toBeDefined();
    // Echoed stale snapshot was stripped and replaced with single verified anchor!
    expect(sum1.text).not.toContain('stale.ts');
    expect(sum1.text).toContain('alpha.ts, beta.ts');

    // Round 2 & Round 3: mechanical fallback deletes beta.ts and carries forward alpha.ts without nesting "Earlier summary:"
    failSummarize = true;
    internal.turns.push(
      { role: 'assistant', text: 'deleting beta', calls: [{ id: 'c3', name: 'delete_file', input: { path: 'beta.ts' } }] },
      { role: 'tool', results: [{ id: 'c3', name: 'delete_file', content: 'deleted /beta.ts', isError: false }] },
      { role: 'user', text: 'y'.repeat(24_000) },
      { role: 'assistant', text: 'working', calls: [] },
    );
    await agent.compactNow(() => {});
    internal.turns.push(
      { role: 'assistant', text: 'writing gamma', calls: [{ id: 'c4', name: 'write_file', input: { path: 'gamma.ts', content: '3' } }] },
      { role: 'tool', results: [{ id: 'c4', name: 'write_file', content: 'wrote /gamma.ts', isError: false }] },
      { role: 'user', text: 'z'.repeat(24_000) },
      { role: 'assistant', text: 'almost done', calls: [] },
    );
    await agent.compactNow(() => {});

    const sum3 = agent.view().find((t) => t.role === 'user' && t.summary) as Extract<Turn, { role: 'user' }>;
    expect(sum3).toBeDefined();
    // Should contain at most one "Earlier summary:" header (never recursively nested!)
    expect((sum3.text.match(/Earlier summary:/g) ?? []).length).toBeLessThanOrEqual(1);
    // Carried forward alpha.ts (still alive), removed deleted beta.ts from changed, recorded beta.ts deleted & gamma.ts changed!
    expect(sum3.text).toContain('alpha.ts');
    expect(sum3.text).toContain('gamma.ts');
    expect(sum3.text).toContain('Deleted: beta.ts');
  });

  it('rename_file remapReadTree preserves #partial freshness checks, list_files handles single file, and read_file guards non-finite limits', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/dir/big.ts', Array.from({ length: 20 }, (_, i) => `line ${i + 1}`).join('\n'), { parents: true });
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), readSpans: new Map(), shell: { cwd: '/', env: {} } };

    // Partial read of /dir/big.ts sets base version + #partial sentinel (1).
    const r1 = await runTool({ id: 'r1', name: 'read_file', input: { path: 'dir/big.ts', offset: 1, limit: 5 } }, ctx);
    expect(r1.isError).toBe(false);
    expect(ctx.reads.get('dir/big.ts#partial')).toBe(1);

    // Rename /dir -> /pkg while fresh: #partial sentinel must be remapped cleanly!
    const ren = await runTool({ id: 'rn1', name: 'rename_file', input: { from: 'dir', to: 'pkg' } }, ctx);
    expect(ren.isError).toBe(false);
    expect(ctx.reads.get('pkg/big.ts')).toBe(vfs.version('/pkg/big.ts'));
    expect(ctx.reads.get('pkg/big.ts#partial')).toBe(1);

    // Externally modify /pkg/big.ts so read is now stale, then rename /pkg -> /pkg2: stale #partial MUST NOT be carried over!
    vfs.writeFile('/pkg/big.ts', 'changed externally\n');
    const ren2 = await runTool({ id: 'rn2', name: 'rename_file', input: { from: 'pkg', to: 'pkg2' } }, ctx);
    expect(ren2.isError).toBe(false);
    expect(ctx.reads.has('pkg2/big.ts')).toBe(false);
    expect(ctx.reads.has('pkg2/big.ts#partial')).toBe(false);

    // list_files on a single file path returns that file instead of "(empty)"
    const lf = await runTool({ id: 'lf1', name: 'list_files', input: { path: 'pkg2/big.ts' } }, ctx);
    expect(lf.isError).toBe(false);
    expect(lf.content).toContain('pkg2/big.ts');

    // read_file with non-finite numeric args does not fail or produce NaN slice
    const rf = await runTool({ id: 'rf1', name: 'read_file', input: { path: 'pkg2/big.ts', offset: Number.NaN, limit: Number.POSITIVE_INFINITY } }, ctx);
    expect(rf.isError).toBe(false);
    expect(rf.content).toContain('changed externally');
  });
});
