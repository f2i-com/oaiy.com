/**
 * A setting left out does what the node's definition says is its default. The Agent reads the defaults in its list of
 * node types and leaves out what it is content with; the compilers had fallbacks of their own, so a Condition with no
 * operator tested "contains" where the list and the card said "equals", and a Template with no text gave nothing.
 *
 * Every node is compiled with no settings and with its definition's defaults written out: the two scripts are the same.
 */
import { OAIYCompiler } from 'oaiy-core/src/compiler';
import { MAX_WORKFLOW_LOOP_ITERATIONS } from 'oaiy-core/src/constants';
import type { WorkflowGraph } from 'oaiy-core';
import { runFlow } from '../src/engine';
import { loadNodeBundledModules } from '../src/generated/bundled-modules';

let failed = 0;
let passed = 0;
function check(name: string, ok: boolean, detail?: string): void {
  if (ok) passed++;
  else {
    failed++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ''}`);
  }
}

/** Nodes whose two scripts differ and do the same: each says how that is known. */
const SAME_ANSWER = new Set(['logic_block']); // (run below, both ways)

async function main(): Promise<void> {
  const loader = await loadNodeBundledModules();
  const step = (id: string, type: string, data: Record<string, unknown> = {}) => ({ id, type, position: { x: 0, y: 0 }, data });
  const wire = (source: string, target: string, sourceHandle: string, targetHandle: string) => ({ id: `${source}-${target}-${targetHandle}`, source, target, sourceHandle, targetHandle });

  const notBuilt: string[] = [];
  for (const def of loader.getAllNodeDefinitions()) {
    // (a definition nothing here compiles is refused by name when a flow holds it; there is no default to compare)
    if (!loader.getCompilerForNode(def.id)?.getNodeTypes?.().includes(def.id)) {
      notBuilt.push(def.id);
      continue;
    }
    const defaults = Object.fromEntries((def.properties ?? []).filter((p) => p.default !== undefined).map((p) => [p.id, p.default]));
    for (const wired of [true, false]) {
      const script = (data: Record<string, unknown>): string => {
        const compiler = new OAIYCompiler();
        compiler.setModuleRegistry(loader);
        const nodes = [step('X', 'logic_block', { code: 'return 1;' }), step('N', def.id, data)];
        const edges = wired ? (def.inputs ?? []).map((i) => wire('X', 'N', 'output', i.id)) : [];
        // (a loop is compiled from its two ends)
        if (def.id === 'loop_start') {
          nodes.push(step('E', 'loop_end'));
          edges.push(wire('N', 'E', 'loop', 'loop'), wire('N', 'E', 'item', 'input'));
        }
        if (def.id === 'loop_end') {
          nodes.push(step('S', 'loop_start'));
          edges.push(wire('S', 'N', 'loop', 'loop'), wire('S', 'N', 'item', 'input'));
        }
        return compiler.compile({ nodes, edges } as unknown as WorkflowGraph).replace(/\/\/ Generated at:.*/, '');
      };
      const bare = script({}).split('\n');
      const full = script(defaults).split('\n');
      const at = full.findIndex((line, i) => line !== bare[i]);
      check(
        `${def.id} ${wired ? 'with its inputs wired' : 'alone'} does the same with no settings as with its defaults`,
        SAME_ANSWER.has(def.id) || (at === -1 && bare.length === full.length),
        `with its defaults: ${full[at]?.trim().slice(0, 160)} | with none: ${bare[at]?.trim().slice(0, 160)}`,
      );
    }
  }

  const code = (loader.getNodeDefinition('logic_block')?.properties ?? []).find((p) => p.id === 'code')?.default;
  for (const data of [{}, { code }]) {
    const r = await runFlow({
      nodes: [step('X', 'input_text', { value: 'as it is' }), step('N', 'logic_block', data), step('O', 'output')],
      edges: [wire('X', 'N', 'text', 'input'), wire('N', 'O', 'output', 'result')],
    } as unknown as WorkflowGraph, { timeoutMs: 60_000 });
    check(`a Logic Block with ${'code' in data ? 'its default code' : 'no code'} gives its input`, r.output === 'as it is', `${r.status} ${JSON.stringify(r.output)}`);
  }

  const iterations = loader.getNodeDefinition('loop_start')?.properties?.find((p) => p.id === 'iterations');
  check('Loop Start says how many times a loop runs at most', iterations?.max === MAX_WORKFLOW_LOOP_ITERATIONS, `${iterations?.max} said, ${MAX_WORKFLOW_LOOP_ITERATIONS} run`);

  if (notBuilt.length) console.log(`node-defaults: defined and not compiled here: ${notBuilt.join(', ')}`);
  console.log(`node-defaults: ${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
