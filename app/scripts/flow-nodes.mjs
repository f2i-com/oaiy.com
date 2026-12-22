// The flow editor's node types, compact, for the agent's flow tools: `npm run flow-nodes` writes
// src/agent/flowNodes.json from platform/ui/src/bundled-modules/*/nodes/*.json. Run it when a node changes:
// tests/unit/flowNodes.test.ts fails while the file is not what this makes.
import { readFileSync, readdirSync, writeFileSync, existsSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const modules = join(here, '../../platform/ui/src/bundled-modules');
const out = join(here, '../src/agent/flowNodes.json');

const oneLine = (s) => String(s ?? '').replace(/\s+/g, ' ').trim();

/** The engine's kind of model each node runs, from the editor's own table (core-service/contract.ts). */
function engineKinds() {
  const source = readFileSync(join(modules, 'core-service/contract.ts'), 'utf8');
  const table = /export const NODE_ENGINE_KIND[^{]*\{([^}]*)\}/.exec(source);
  if (!table) throw new Error('core-service/contract.ts has no NODE_ENGINE_KIND: flow-nodes.mjs reads the engine\'s kinds from it');
  return Object.fromEntries([...table[1].matchAll(/(\w+):\s*'(\w+)'/g)].map((m) => [m[1], m[2]]));
}

/**
 * The service id OAIY itself answers for a node of `kind`: its engine's default model of the kind. Speech is written
 * out by OAIY Voice, not the engine: `engine:transcription` names nothing (the editor starts a node on neither).
 */
const engineService = (kind) => (kind === 'transcription' ? 'voice:transcribe' : `engine:${kind}`);

/** The node types as src/agent/flowNodes.json holds them. */
export function buildFlowNodes() {
  const kinds = engineKinds();
  const nodes = [];
  for (const mod of readdirSync(modules).sort()) {
    const dir = join(modules, mod, 'nodes');
    if (!existsSync(dir)) continue;
    for (const file of readdirSync(dir).filter((f) => f.endsWith('.json')).sort()) {
      const d = JSON.parse(readFileSync(join(dir, file), 'utf8'));
      nodes.push({
        type: d.id,
        name: d.name,
        module: mod,
        description: oneLine(d.description).slice(0, 220),
        // (a node that runs on a service, whose choices are read as the editor opens: OAIY's own one)
        ...(kinds[d.id] ? { engine: engineService(kinds[d.id]) } : {}),
        inputs: (d.inputs ?? []).map((i) => ({ id: i.id, type: i.type ?? 'any' })),
        outputs: (d.outputs ?? []).map((o) => ({ id: o.id, type: o.type ?? 'any' })),
        properties: (d.properties ?? [])
          .filter((p) => p.id)
          .map((p) => ({
            id: p.id,
            type: p.type,
            ...(p.default !== undefined && p.default !== '' ? { default: p.default } : {}),
            ...(p.options ? { options: p.options.map((o) => (typeof o === 'object' ? o.value : o)).slice(0, 12) } : {}),
            ...(p.advanced ? { advanced: true } : {}),
            ...(p.showIf ? { showIf: p.showIf } : {}),
          })),
      });
    }
  }
  return nodes;
}

/** The file's text. */
export const flowNodesText = () => `${JSON.stringify(buildFlowNodes(), null, 1)}\n`;

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  writeFileSync(out, flowNodesText());
  console.log(`${buildFlowNodes().length} node types → ${out}`);
}
