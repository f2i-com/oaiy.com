import { describe, expect, it } from 'vitest';
import { useToolArgs } from '../../src/agent/useTool';

describe('the arguments of a use_tool call', () => {
  it('are read from beside the name where there are none in arguments', () => {
    expect(useToolArgs({ name: 'read_file', arguments: { path: 'a.ts' } })).toEqual({ path: 'a.ts' });
    expect(useToolArgs({ name: 'read_file', path: 'a.ts' })).toEqual({ path: 'a.ts' });
    expect(useToolArgs({ name: 'read_file', arguments: {}, path: 'a.ts' })).toEqual({ path: 'a.ts' });
    expect(useToolArgs({ name: 'read_file', parameters: { path: 'a.ts' } })).toEqual({ path: 'a.ts' });
    expect(useToolArgs({ name: 'bash', args: 'ls' })).toEqual({ args: 'ls' });
  });

  it('stay as they are where they were given, or where there are none at all', () => {
    expect(useToolArgs({ name: 'read_file', arguments: '{"path":"a.ts"}', path: 'b.ts' })).toBe('{"path":"a.ts"}');
    expect(useToolArgs({ name: 'page_check' })).toBeUndefined();
    expect(useToolArgs({ name: 'page_check', arguments: {} })).toEqual({});
    expect(useToolArgs({ name: 'x', arguments: [1], path: 'a' })).toEqual([1]);
  });
});
