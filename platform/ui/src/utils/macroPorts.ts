/**
 * A macro's inputs and outputs: its Macro Input and Macro Output nodes, and the copies of them others are drawn from
 * (`macroMetadata`, which the palette and Run macro read; `_macroInputs` and `_macroOutputs` on each node that uses the
 * macro, which are its handles).
 */
import type { Flow, WorkflowGraph } from 'oaiy-core';

/** A macro's inputs and outputs, from its Macro Input and Macro Output nodes (what the palette shows of it). */
export function macroMetadataOf(nodes: Flow['graph']['nodes']): NonNullable<Flow['macroMetadata']> {
  const named = (n: Flow['graph']['nodes'][number], field: string, fallback: string) => String((n.data as Record<string, unknown> | undefined)?.[field] || fallback);
  return {
    inputs: nodes
      .filter((n) => n.type === 'macro_input')
      .map((n) => {
        const data = (n.data ?? {}) as Record<string, unknown>;
        return { id: n.id, name: named(n, 'name', 'input'), type: named(n, 'inputType', 'any'), required: Boolean(data.required), defaultValue: data.defaultValue ? String(data.defaultValue) : undefined };
      }),
    outputs: nodes.filter((n) => n.type === 'macro_output').map((n) => ({ id: n.id, name: named(n, 'name', 'output'), type: named(n, 'outputType', 'any') })),
  };
}

type Port = { id: string; name: string; type?: string; required?: boolean; defaultValue?: string };

const samePorts = (a: Port[], b: Port[]): boolean => {
  const plain = (ports: Port[]) => JSON.stringify(ports.map((p) => [p.id, p.name, p.type, !!p.required, p.defaultValue || '']));
  return plain(a) === plain(b);
};

/** What a port the macro no longer has is called while a wire is still on it. */
const GONE = ' (removed)';

/**
 * The project's flows with each step that uses one of the macros `ids` given that macro's inputs and outputs as they are
 * now. Each is known there by the id of its node, so a renamed one keeps its wire. A wire whose port went away goes to
 * the one of the same name (its node was replaced, by one added with its usual name and renamed since: a macro is given
 * its values by their names, so the wire goes on working); else that port stays, said to be removed, while the wire is
 * on it. The wire was drawn nowhere and still saved, and the step after it was handed all the macro answered.
 */
export function withMacroPorts(flows: Flow[], ids: ReadonlySet<string>): Flow[] {
  const macros = new Map(flows.filter((f) => f.isMacro && ids.has(f.id)).map((f) => [f.id, f.macroMetadata]));
  return flows.map((f) => {
    if (!f.graph?.nodes?.some((n) => macros.has(String(n.data?._macroWorkflowId)))) return f;
    let edges = f.graph.edges ?? [];
    let changed = false;
    const nodes = f.graph.nodes.map((n) => {
      const macro = macros.get(String(n.data?._macroWorkflowId));
      if (!macro) return n;
      const ports = (field: '_macroInputs' | '_macroOutputs', now: Port[], end: 'target' | 'source', handle: 'targetHandle' | 'sourceHandle'): Port[] => {
        const had = Array.isArray(n.data?.[field]) ? (n.data[field] as Port[]) : [];
        const left: Port[] = [];
        for (const port of had) {
          if (now.some((p) => p.id === port.id) || !edges.some((e) => e[end] === n.id && e[handle] === port.id)) continue;
          const name = port.name.replace(GONE, '');
          // (an output takes any number of wires, an input that has its own keeps it)
          const instead = now.find((p) => p.name === name && (end === 'source' || !edges.some((e) => e.target === n.id && e.targetHandle === p.id)));
          if (instead) edges = edges.map((e) => (e[end] === n.id && e[handle] === port.id ? { ...e, [handle]: instead.id } : e));
          else left.push({ ...port, name: name + GONE, required: false });
        }
        const next = [...now, ...left];
        if (samePorts(had, next)) return had;
        changed = true;
        return next;
      };
      const _macroInputs = ports('_macroInputs', macro.inputs, 'target', 'targetHandle');
      const _macroOutputs = ports('_macroOutputs', macro.outputs, 'source', 'sourceHandle');
      return _macroInputs === n.data?._macroInputs && _macroOutputs === n.data?._macroOutputs ? n : { ...n, data: { ...n.data, _macroInputs, _macroOutputs } };
    });
    // (not an edit of that flow: its time, and the list's order, stay)
    return changed ? { ...f, graph: { ...f.graph, nodes, edges } } : f;
  });
}

/**
 * The project's flows with the graph of one replaced. A macro's inputs and outputs follow its nodes: on the macro, and on
 * the steps that use it in the other flows. They followed neither, and an input added to a macro could not be wired or
 * asked for.
 */
export function withFlowGraph(flows: Flow[], flowId: string, graph: WorkflowGraph, now: string): Flow[] {
  const isMacro = !!flows.find((f) => f.id === flowId)?.isMacro;
  // (what else is known of the macro, its description, stays)
  const next = flows.map((f) => (f.id === flowId ? { ...f, graph, ...(isMacro ? { macroMetadata: { ...f.macroMetadata, ...macroMetadataOf(graph.nodes) } } : {}), updatedAt: now } : f));
  return isMacro ? withMacroPorts(next, new Set([flowId])) : next;
}
