import { describe, expect, it } from 'vitest';
import { mediaTools } from '../../src/agent/tools';
import { pruneOldToolResults } from '../../src/agent/pruner';
import { applyHunks, parsePatch } from '../../src/agent/patch';
import { OpenAIStream } from '../../src/agent/providers/stream';
import { markParallelImageBatches, type BatchCallSpec } from '../../src/agent/toolBatch';
import type { Turn } from '../../src/agent/protocol';

describe('second-pass audit fixes', () => {
  it('pruner never lets a read_file dedup stub supersede the original real read', () => {
    const body = 'line\n'.repeat(200);
    const turns: Turn[] = [
      { role: 'user', text: 'read app.ts' },
      { role: 'assistant', text: '', calls: [{ id: 'c1', name: 'read_file', input: { path: 'app.ts' } }] },
      { role: 'tool', results: [{ id: 'c1', name: 'read_file', content: body, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'c2', name: 'read_file', input: { path: 'app.ts' } }] },
      {
        role: 'tool',
        results: [
          {
            id: 'c2',
            name: 'read_file',
            content: '[/app.ts (lines 1-200 of 200) is unchanged since you read it earlier in this conversation. Reuse that content above, or call read_file with force: true to re-read it in full.]',
            isError: false,
          },
        ],
      },
      { role: 'assistant', text: 'ok', calls: [] },
    ];
    const res = pruneOldToolResults(turns, 0, { protectRecentTurns: 2 });
    const first = res.turns[2]!;
    expect(first.role).toBe('tool');
    if (first.role === 'tool') {
      expect(first.results[0]!.content).toBe(body);
    }
  });

  it('pruner distinguishes char_start/char_count reads and list_files depth/include_ignored and reused call IDs', () => {
    const full = 'x'.repeat(400);
    const slice = 'y'.repeat(100);
    const deepList = 'a/b/c\n'.repeat(80);
    const turns: Turn[] = [
      { role: 'assistant', text: '', calls: [{ id: 'call_0', name: 'read_file', input: { path: 'a.txt' } }] },
      { role: 'tool', results: [{ id: 'call_0', name: 'read_file', content: full, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'call_0', name: 'read_file', input: { path: 'a.txt', char_start: 0, char_count: 100 } }] },
      { role: 'tool', results: [{ id: 'call_0', name: 'read_file', content: slice, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'l1', name: 'list_files', input: { path: '', depth: 4, include_ignored: true } }] },
      { role: 'tool', results: [{ id: 'l1', name: 'list_files', content: deepList, isError: false }] },
      { role: 'assistant', text: '', calls: [{ id: 'l2', name: 'list_files', input: { path: '', depth: 1 } }] },
      { role: 'tool', results: [{ id: 'l2', name: 'list_files', content: 'a/\n', isError: false }] },
      { role: 'assistant', text: 'done', calls: [] },
    ];
    const res = pruneOldToolResults(turns, 0, { protectRecentTurns: 1 });
    expect((res.turns[1] as Extract<Turn, { role: 'tool' }>).results[0]!.content).toBe(full);
    expect((res.turns[5] as Extract<Turn, { role: 'tool' }>).results[0]!.content).toBe(deepList);
  });

  it('OpenAIStream routes interleaved chunks with reused index back to matching call id', () => {
    const s = new OpenAIStream();
    s.accept({ event: 'message', data: '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}' });
    s.accept({ event: 'message', data: '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"list_files","arguments":"{}"}}]}}]}' });
    s.accept({ event: 'message', data: '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"arguments":"\\"a.ts\\"}"}}]}}]}' });
    s.accept({ event: 'message', data: '[DONE]' });
    const out = s.result() as { choices: Array<{ message: { tool_calls: Array<{ id: string; function: { name: string; arguments: string } }> } }> };
    const calls = out.choices[0]!.message.tool_calls;
    expect(calls).toHaveLength(2);
    expect(JSON.parse(calls.find((c) => c.id === 'c1')!.function.arguments)).toEqual({ path: 'a.ts' });
    expect(calls.find((c) => c.id === 'c2')!.function.name).toBe('list_files');
  });

  it('markParallelImageBatches does not throw on NUL byte in reference_images', () => {
    const specs: BatchCallSpec[] = [
      { index: 0, call: { id: '1', name: 'generate_image', input: { path: 'a.png', prompt: 'hi' } }, parallel: false },
      { index: 1, call: { id: '2', name: 'generate_image', input: { path: 'b.png', prompt: 'hi', reference_images: ['bad\0.png'] } }, parallel: false },
    ];
    expect(() => markParallelImageBatches(specs, () => true)).not.toThrow();
    expect(specs[0]!.parallel).toBe(false);
    expect(specs[1]!.parallel).toBe(false);
  });

  it('applyHunks preserves trailing blank line before EOF newline', () => {
    const patch = parsePatch([
      '*** Begin Patch',
      '*** Update File: note.txt',
      '@@',
      '-hello',
      '+world',
      '*** End Patch',
    ].join('\n'));
    const op = patch[0]!;
    expect(op.kind).toBe('update');
    if (op.kind === 'update') {
      const out = applyHunks('hello\n\n', op.hunks);
      expect(out.ok).toBe(true);
      if (out.ok) expect(out.after).toBe('world\n\n');
    }
  });

  it('mediaTools advertises MiniMax-H3-Image and MiniMax-H3 video guidance', () => {
    const tools = mediaTools({
      baseUrl: 'http://127.0.0.1:8080/v1',
      apiKey: '',
      enabled: true,
      imageModel: 'h3-img',
      videoModel: 'h3-vid',
      imageModels: [
        { id: 'h3-img', architecture: 'minimax-h3-image', edits: true, maxReferences: 16, sizeStep: 32, defaultSize: '1024x1024', negativePrompt: false },
      ],
      videoModels: [
        { id: 'h3-vid', family: 'minimax-h3', fps: 24, maxFrames: 379, maxSeconds: 15.8, maxSide: 1920, startImage: true, lipSync: false },
      ],
    });
    const imgTool = tools.find((t) => t.name === 'generate_image');
    const vidTool = tools.find((t) => t.name === 'generate_video');
    expect(imgTool?.description).toContain('<Picture 1>');
    expect(imgTool?.description).toContain('16 reference images');
    expect((imgTool?.parameters.properties as Record<string, unknown>).negative_prompt).toBeUndefined();
    expect(vidTool?.description).toContain('32 kHz stereo audio');
    expect(vidTool?.description).toContain('17k+5');
  });
});
