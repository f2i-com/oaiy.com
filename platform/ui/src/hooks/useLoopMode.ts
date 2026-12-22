import { useStore } from '@xyflow/react';

export type LoopMode = 'count' | 'foreach' | 'while_true';

/** Mirror the compiler for older flows without a saved mode, without writing a mode on open. */
export function useLoopMode(id: string | undefined, saved: unknown): LoopMode {
  return useStore(({ edges }) => {
    if (saved === 'foreach' || saved === 'while_true') return saved;
    if (saved || !id) return 'count';
    let list = false;
    for (const edge of edges) {
      if (edge.target !== id) continue;
      if (edge.targetHandle === 'count') return 'count';
      if (edge.targetHandle === 'array' || edge.targetHandle === 'items') list = true;
    }
    return list ? 'foreach' : 'count';
  });
}
