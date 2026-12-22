/**
 * Structural check: every input handle a node DECLARES must actually be read by
 * the module compiler that handles it.
 *
 *     npm run test:contracts
 *
 * Why this exists. The core compiler keys a node's inputs map strictly on
 * `edge.targetHandle` (vendor/oaiy-core/src/compiler.ts). So if a node's JSON and
 * its React component declare a handle called `text` but the module compiler
 * reads `inputs.get('input')`, the lookup silently misses, the generated code
 * falls back to the literal `null`, and the node processes nothing — while the
 * flow compiles, runs and reports success. That is exactly what had happened to
 * `text_chunker`, and to `input_folder`'s documented "optional dynamic path".
 *
 * Nothing else catches this: it type-checks, it builds, and it produces a
 * successful run with wrong output.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MODULES = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'src', 'bundled-modules');

/**
 * Nodes whose inputs are deliberately consumed somewhere other than their own
 * module compiler. Each entry must say WHERE, so an entry can be re-checked
 * rather than trusted forever.
 */
const HANDLED_ELSEWHERE = {
  loop_start: 'the core compiler owns loop structure — it reads the `array`/`count` handles directly in generateLoopCode (vendor/oaiy-core/src/compiler.ts, `targetHandle === \'array\'`)',
  loop_end: 'same as loop_start — structure is emitted by the core compiler, not the module',
  macro_input: 'a macro boundary marker; its value is injected by the macro runner, not read from an edge',
  macro_output: 'a macro boundary marker; the core compiler wires it',
  subflow: 'inputs are mapped by name into the subflow call, not read as handles',
  macro: 'inputs are mapped by name into the macro call, not read as handles',
};

/**
 * And the other way round: every handle a node's card DRAWS is in its definition. A flow is saved with the drawn
 * handles, and the Agent's flow check, the editor's quick connect and its wire types read the definitions: with
 * `output`, `count` or `loop` drawn and not defined, the Agent refused the editor's own flows.
 *
 * Handles drawn that no compiler reads, so nothing should offer them. Each entry is a dead port to take off its card.
 */
const DRAWN_AND_UNREAD = {
  ai_llm: ['headers', 'apiKey'],
  image_gen: ['apiKey', 'body'],
  file_read: ['info'],
};

/** The handles a card draws, by the literal ids in its source (`{ id: 'x', type: 'target' ... }`), and by list. */
function drawnHandles(moduleDir, id) {
  const card = `${id === 'ai_llm' ? 'AILLM' : id.split('_').map((s) => s[0].toUpperCase() + s.slice(1)).join('')}Node.tsx`;
  const file = path.join(moduleDir, 'ui', card);
  if (!fs.existsSync(file)) return [];
  const src = fs.readFileSync(file, 'utf8');
  const handles = [...src.matchAll(/\bid:\s*'([\w-]+)',\s*type:\s*'(target|source)'/g)].map((m) => ({ id: m[1], side: m[2] === 'target' ? 'inputs' : 'outputs' }));
  const listed = /LOGIC_INPUT_IDS = \[([^\]]+)\]/.exec(src);
  if (listed) for (const m of listed[1].matchAll(/'(\w+)'/g)) handles.push({ id: m[1], side: 'inputs' });
  return handles;
}

let pass = 0;
const problems = [];
let drawn = 0;

const modules = fs.readdirSync(MODULES, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .map((d) => d.name)
  .sort();

for (const mod of modules) {
  const compilerFile = path.join(MODULES, mod, 'compiler.ts');
  const nodesDir = path.join(MODULES, mod, 'nodes');
  if (!fs.existsSync(compilerFile) || !fs.existsSync(nodesDir)) continue;

  const src = fs.readFileSync(compilerFile, 'utf8');
  const read = new Set([...src.matchAll(/inputs\.get\(\s*'([^']+)'\s*\)/g)].map((m) => m[1]));
  // The types the module's compiler takes. One it does not take fails every run, and was offered all the same (Extend Videos).
  const compiled = /getNodeTypes\(\)[^{]*\{([\s\S]*?)\]/.exec(src)?.[1] ?? '';

  for (const file of fs.readdirSync(nodesDir).filter((f) => f.endsWith('.json')).sort()) {
    const def = JSON.parse(fs.readFileSync(path.join(nodesDir, file), 'utf8'));
    const id = def.id ?? file.replace(/\.json$/, '');
    if (!compiled.includes(`'${id}'`)) {
      problems.push(`${mod}/${file}: the compiler of ${mod} does not take "${id}", so every flow with it fails. Compile it, or do not offer it.`);
      console.log(`  ✗ ${id.padEnd(24)} is not in its compiler's getNodeTypes()`);
    }
    const undefinedHandles = drawnHandles(path.join(MODULES, mod), id)
      .filter((h) => ++drawn && !(def[h.side] ?? []).some((d) => d.id === h.id) && !DRAWN_AND_UNREAD[id]?.includes(h.id));
    if (undefinedHandles.length > 0) {
      const names = undefinedHandles.map((h) => `${h.side === 'inputs' ? 'input' : 'output'} "${h.id}"`).join(', ');
      problems.push(`${mod}/${file}: the card of "${id}" draws ${names}, which its definition does not list. The Agent and quick connect read the definition.`);
      console.log(`  ✗ ${id.padEnd(24)} draws ${names}, not in its definition`);
    }

    const declared = (def.inputs ?? []).map((i) => i.id ?? i.name).filter(Boolean);
    if (declared.length === 0) continue;

    if (id in HANDLED_ELSEWHERE) {
      pass++;
      console.log(`  – ${id.padEnd(24)} skipped: ${HANDLED_ELSEWHERE[id]}`);
      continue;
    }

    // The failure that matters is a node whose handles are ALL unread — that is
    // the "silently does nothing" shape. A node reading some but not all of its
    // handles is usually an optional input, so report it as informational.
    const unread = declared.filter((h) => !read.has(h));
    if (unread.length === declared.length) {
      problems.push(
        `${mod}/${file}: node "${id}" declares ${JSON.stringify(declared)} but its compiler reads ` +
        `none of them (it reads ${JSON.stringify([...read].sort())}). Edges to this node are dropped.`,
      );
      console.log(`  ✗ ${id.padEnd(24)} declares ${JSON.stringify(declared)}, compiler reads none`);
    } else if (unread.length > 0) {
      pass++;
      console.log(`  ✓ ${id.padEnd(24)} reads ${declared.length - unread.length}/${declared.length} handles (unread: ${JSON.stringify(unread)})`);
    } else {
      pass++;
      console.log(`  ✓ ${id.padEnd(24)} all ${declared.length} declared handle(s) read`);
    }
  }
}

console.log(`\n${'-'.repeat(60)}`);
if (problems.length) {
  console.log(`node contracts: ${problems.length} problem(s): inputs a node would silently drop, handles its card draws and its definition does not list, or nodes nothing compiles\n`);
  for (const p of problems) console.log(`  - ${p}`);
  process.exit(1);
}
// (a card written another way would leave nothing to check, and this would pass)
if (drawn < 100) {
  console.log(`node contracts: only ${drawn} drawn handles were found in the cards; how they are written has changed`);
  process.exit(1);
}
console.log(`node contracts: clean (${pass} nodes checked, ${drawn} drawn handles)`);
