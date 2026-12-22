/**
 * The flow editor's own hooks, run by React: what an edit on the canvas saves, and what an import, a macro or a copy
 * does to the project. (The audit of 2026-12-22 ran them so and found people's work lost; this keeps it kept.)
 *
 *     node tests/flow-editor-hooks.mjs
 *
 * - Picking another model, address, provider or key in a step was not saved, while the header said Saved
 *   (utils/savedGraph.ts, hooks/useWorkflow.ts).
 * - A long text pasted into a step was taken for a run's result and dropped from the saved flow.
 * - Importing a project whose first flow is the one open left the old flow on the canvas (hooks/useProject.ts).
 * - Tidy put grouped steps outside their box (utils/WorkflowIO.ts).
 * - A copied step lost its Max tokens and its long texts (hooks/useClipboard.ts).
 * - A macro's inputs and outputs did not follow its edits (hooks/useProject.ts, utils/macroPorts.ts).
 * - An imported flow ran restricted for good: the person can trust it, one flow at a time (lib/restricted.ts).
 * - A wire on a macro's input or output that was taken away vanished and was still saved (utils/macroPorts.ts).
 * - A flow trusted after an import was replaced by OAIY Desktop's own copy of it, and the texts of the flows, kept a
 *   second time for the desktop's sake, filled the storage (hooks/useDesktopFlows.ts); so did a long copied text.
 *
 * The hooks draw nothing, so the page React needs is a handful of names (below), not a DOM library.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as esbuild from 'esbuild';

const UI = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

let pass = 0;
const failures = [];
async function check(name, fn) {
  try {
    await fn();
    pass++;
    console.log(`  ok  ${name}`);
  } catch (e) {
    failures.push(`${name} — ${e.message}`);
    console.log(`  FAIL ${name} — ${e.stack || e.message}`);
  }
}

// ---------------------------------------------------------------------------
// A page with storage and no OAIY around it, as much of it as React asks for.
// ---------------------------------------------------------------------------

const store = new Map();
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  key: (i) => [...store.keys()][i] ?? null,
  get length() { return store.size; },
};
globalThis.sessionStorage = globalThis.localStorage;
const quiet = { addEventListener() {}, removeEventListener() {}, dispatchEvent() { return true; } };
globalThis.HTMLIFrameElement = class {};
globalThis.HTMLElement = class {};
globalThis.document = { ...quiet, nodeType: 9, activeElement: null, body: null, documentElement: { style: {}, classList: { contains: () => false } }, visibilityState: 'visible' };
globalThis.window = {
  ...quiet,
  document: globalThis.document,
  localStorage: globalThis.localStorage,
  HTMLIFrameElement: globalThis.HTMLIFrameElement,
  HTMLElement: globalThis.HTMLElement,
  setTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  cancelAnimationFrame: clearTimeout,
  matchMedia: () => ({ matches: false, ...quiet }),
  location: { protocol: 'https:', origin: 'https://oaiy.com', href: 'https://oaiy.com/app.html', search: '', hash: '', pathname: '/app.html' },
};
globalThis.FileReader = class {
  readAsText(blob) { void blob.text().then((text) => { this.result = text; this.onload?.({ target: this }); }); }
};
globalThis.requestAnimationFrame = globalThis.window.requestAnimationFrame;
globalThis.cancelAnimationFrame = clearTimeout;
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
const container = () => ({ ...quiet, nodeType: 1, nodeName: 'DIV', tagName: 'DIV', namespaceURI: 'http://www.w3.org/1999/xhtml', ownerDocument: globalThis.document, textContent: '', firstChild: null, lastChild: null });
// Nothing here reaches the network, OAIY's own ports least of all.
globalThis.fetch = async (url) => { throw new Error(`this test may not reach ${url}`); };

const stub = path.join(os.tmpdir(), `oaiy-hooks-stub-${process.pid}.mjs`);
fs.writeFileSync(stub, `export function invalidateDynamicOptions() {}
export function subscribeToDynamicOptionsInvalidation() { return () => {}; }
export function getNodeNotice() { return null; }
export const useNodeNotice = () => null;
export const invoke = async (command) => (command === 'load_all_macros' ? [] : {});
export const listen = async () => () => {};
export const open = async () => null;
export default {};
`);
const exists = (p) => (fs.existsSync(p) ? p : `${p}.ts`);
const aliases = {
  name: 'oaiy-aliases',
  setup(build) {
    build.onResolve({ filter: /^(oaiy-ui-components|@tauri-apps\/)/ }, () => ({ path: stub }));
    build.onResolve({ filter: /^oaiy-core\/modules\// }, (a) => ({ path: path.join(UI, 'src/bundled-modules', `${a.path.slice('oaiy-core/modules/'.length)}.ts`) }));
    build.onResolve({ filter: /^oaiy-core$/ }, () => ({ path: path.join(UI, 'vendor/oaiy-core/src/index.ts') }));
    build.onResolve({ filter: /^oaiy-core\// }, (a) => ({ path: exists(path.join(UI, 'vendor/oaiy-core', a.path.slice('oaiy-core/'.length))) }));
    build.onResolve({ filter: /^@oaiy\/shared\// }, (a) => ({ path: exists(path.join(UI, '../../shared', a.path.slice('@oaiy/shared/'.length))) }));
  },
};
const MODS = ['core-input', 'core-utility', 'core-flow-control', 'core-ai', 'core-image', 'core-service'];
const nodesOf = (m) => fs.readdirSync(path.join(UI, 'src/bundled-modules', m, 'nodes'));
const bundlePath = path.join(os.tmpdir(), `oaiy-hooks-${process.pid}.mjs`);
await esbuild.build({
  stdin: {
    contents: `export * as React from 'react';
export { createRoot } from 'react-dom/client';
export { useWorkflow, runIsUntrusted } from './src/hooks/useWorkflow.ts';
export { restrictionOf, trustQuestion } from './src/lib/restricted.ts';
export { useProject } from './src/hooks/useProject.ts';
export { flowKey } from './src/hooks/useDesktopFlows.ts';
export { useNodeGrouping } from './src/hooks/useNodeGrouping.ts';
export { defaultSettings } from './src/utils/ProjectDefaults.ts';
export { savedGraphOf, savedGraphKey, withInheritedDefaults, KEPT_CHARS } from './src/utils/savedGraph.ts';
export { registerBundledModules, getModuleLoader, loadBundledModules } from 'oaiy-core';
${MODS.map((m, i) => `import manifest${i} from './src/bundled-modules/${m}/module.json';
${nodesOf(m).map((n, j) => `import node${i}_${j} from './src/bundled-modules/${m}/nodes/${n}';`).join('\n')}`).join('\n')}
export const MODULES = [${MODS.map((m, i) => `{ manifest: manifest${i}, nodes: [${nodesOf(m).map((_, j) => `node${i}_${j}`).join(', ')}] }`).join(', ')}];`,
    resolveDir: UI,
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  platform: 'node',
  outfile: bundlePath,
  logLevel: 'error',
  jsx: 'automatic',
  define: { 'import.meta.glob': '__oaiyNoGlob', 'import.meta.env': '__oaiyEnv', 'process.env.NODE_ENV': '"development"' },
  banner: { js: "import { createRequire as __oaiyRequire } from 'node:module'; const require = __oaiyRequire(import.meta.url); const __oaiyNoGlob = () => ({}); const __oaiyEnv = { DEV: false };" },
  loader: { '.css': 'empty' },
  plugins: [aliases],
});
const M = await import(pathToFileURL(bundlePath).href);
fs.rmSync(bundlePath, { force: true });
fs.rmSync(stub, { force: true });
const { React } = M;
const { act } = React;
M.registerBundledModules(M.MODULES);
await M.loadBundledModules(M.getModuleLoader(), M.MODULES);

const copy = (v) => JSON.parse(JSON.stringify(v));

/** A hook, run by React; `run.now` is what it returned last. */
async function mount(useHook) {
  const run = { now: null };
  const root = M.createRoot(container());
  function Host() { run.now = useHook(); return null; }
  await act(async () => { root.render(React.createElement(Host)); });
  run.unmount = () => act(async () => { root.unmount(); });
  return run;
}

/** The canvas of one flow: `saved` is every graph it handed over to be saved, `notKept` what it said it could not keep. */
async function openFlow(graph, settings = M.defaultSettings) {
  const saved = [];
  const notKept = [];
  const run = await mount(() => {
    const flow = M.useWorkflow({
      flowId: 'f', availableFlows: [], initialGraph: graph, projectSettings: settings,
      onGraphChange: (g) => saved.push(copy(g)),
      onNotKept: (fields) => notKept.push(...fields.map((f) => `${f.nodeId}.${f.field}`)),
    });
    return { ...flow, ...M.useNodeGrouping({ nodes: flow.nodes, setNodes: flow.setNodes }) };
  });
  return {
    saved,
    notKept,
    get now() { return run.now; },
    do: (fn) => act(async () => { fn(run.now); }),
    edit: (id, patch) => act(async () => { run.now.updateNodeData(id, patch); }),
    data: (id) => run.now.nodes.find((n) => n.id === id)?.data,
    savedData: (id) => saved.at(-1)?.nodes.find((n) => n.id === id)?.data,
    close: () => run.unmount(),
  };
}
const node = (id, type, data = {}, x = 0, y = 0) => ({ id, type, position: { x, y }, data });

// ---------------------------------------------------------------------------
// 1. A step's model, address, provider and key.
// ---------------------------------------------------------------------------

await check('another model, address, provider or key in a step is saved, each on its own', async () => {
  const flow = await openFlow({ nodes: [node('svc', 'service_call', { service: 'my-openai', provider: 'openai', model: 'model-a', endpoint: 'https://one.example/v1', apiKeyConstant: 'OPENAI_API_KEY' })], edges: [] });
  assert.equal(flow.saved.length, 0, 'opening a flow is no edit');
  for (const [field, value] of Object.entries({ model: 'model-b', endpoint: 'https://two.example/v1', provider: 'custom', apiKeyConstant: 'OTHER_KEY' })) {
    const before = flow.saved.length;
    await flow.edit('svc', { [field]: value });
    assert.equal(flow.saved.length, before + 1, `${field} was saved`);
    assert.equal(flow.savedData('svc')[field], value);
  }
  await flow.close();
});

const SETTINGS = { ...M.defaultSettings, defaultAIProvider: 'openai', defaultAIEndpoint: 'https://ai.example/v1', defaultAIModel: 'house-model', defaultAIApiKeyConstant: 'HOUSE_KEY', defaultImageProvider: 'openai', defaultImageEndpoint: 'https://images.example/v1', defaultImageModel: 'house-image', defaultImageApiKeyConstant: 'HOUSE_KEY' };

await check("a step shown the project's defaults is not saved with them, nor counted as edited for having them", async () => {
  for (const settings of [SETTINGS, { ...M.defaultSettings, defaultAIProvider: undefined, defaultImageProvider: undefined, defaultVideoEndpoint: undefined }]) {
    const flow = await openFlow({ nodes: [node('ai', 'ai_llm', { systemPrompt: 'Hi' }), node('pic', 'image_gen', {}, 300), node('vid', 'video_gen', { apiFormat: 'wan2gp' }, 600), node('mem', 'comfyui_free_memory', {}, 900)], edges: [] }, settings);
    assert.ok(flow.data('ai').provider, 'the canvas shows the default');
    assert.equal(flow.saved.length, 0);
    await flow.edit('ai', { systemPrompt: 'Hello' });
    assert.equal(flow.saved.length, 1);
    assert.deepEqual(flow.savedData('ai'), { systemPrompt: 'Hello' });
    assert.deepEqual(flow.savedData('pic'), {});
    assert.deepEqual(flow.savedData('vid'), { apiFormat: 'wan2gp' });
    assert.deepEqual(flow.savedData('mem'), {});
    await flow.close();
  }
});

await check('a model picked on a step that had the defaults is saved with the provider it was picked for', async () => {
  const flow = await openFlow({ nodes: [node('ai', 'ai_llm', { systemPrompt: 'Hi' }), node('pic', 'image_gen', {}, 300)], edges: [] }, SETTINGS);
  await flow.edit('ai', { model: 'another' });
  assert.deepEqual(flow.savedData('ai'), { systemPrompt: 'Hi', endpoint: 'https://ai.example/v1', model: 'another', apiKeyConstant: 'HOUSE_KEY', provider: 'openai' });
  await flow.edit('pic', { model: 'another-image' });
  assert.equal(flow.savedData('pic').apiFormat, 'openai');
  assert.equal(flow.savedData('pic').model, 'another-image');
  // and opened again, under other defaults, it is what was picked
  const again = await openFlow(flow.saved.at(-1), M.defaultSettings);
  assert.equal(again.data('ai').model, 'another');
  assert.equal(again.data('ai').endpoint, 'https://ai.example/v1');
  assert.equal(again.data('pic').model, 'another-image');
  assert.equal(again.saved.length, 0);
  await flow.close();
  await again.close();
});

await check('a saved key choice survives inherited models, an unrelated edit and a reload', async () => {
  const flow = await openFlow({ nodes: [
    node('ai', 'ai_llm', { apiKeyConstant: 'TEAM_KEY' }),
    node('pic', 'image_gen', { apiKeyConstant: 'PICTURE_KEY' }, 300),
    node('terminal', 'terminal_ai_control', { apiKeyConstant: 'SHELL_KEY' }, 600),
    node('legacy', 'ai_llm', { apiKey: 'LEGACY_KEY' }, 900),
  ], edges: [] }, SETTINGS);
  assert.equal(flow.data('ai').model, 'house-model');
  assert.equal(flow.data('ai').apiKeyConstant, 'TEAM_KEY');
  assert.equal(flow.data('pic').apiKeyConstant, 'PICTURE_KEY');
  assert.equal(flow.data('terminal').apiKeyConstant, 'SHELL_KEY');
  assert.equal(flow.data('legacy').apiKeyConstant, undefined);
  await flow.edit('ai', { systemPrompt: 'Hello' });
  assert.deepEqual(flow.savedData('ai'), { systemPrompt: 'Hello', apiKeyConstant: 'TEAM_KEY' });
  assert.deepEqual(flow.savedData('pic'), { apiKeyConstant: 'PICTURE_KEY' });
  assert.deepEqual(flow.savedData('terminal'), { apiKeyConstant: 'SHELL_KEY' });
  const again = await openFlow(flow.saved.at(-1), SETTINGS);
  assert.equal(again.data('pic').apiKeyConstant, 'PICTURE_KEY');
  await again.close();
  await flow.close();
});

await check('a picture model saved alone (by the editor before this) is not replaced by the default when the flow opens', async () => {
  const flow = await openFlow({ nodes: [node('pic', 'image_gen', { model: 'mine' })], edges: [] }, SETTINGS);
  assert.equal(flow.data('pic').model, 'mine');
  assert.equal(flow.data('pic').apiFormat, 'openai');
  assert.equal(flow.saved.length, 0);
  await flow.close();
});

await check('opening a card out, and folding it, is saved; a run\'s marks and results are not', async () => {
  const flow = await openFlow({ nodes: [node('in', 'input_text', { value: 'hi' })], edges: [] });
  await flow.edit('in', { _collapsed: false });
  assert.equal(flow.savedData('in')._collapsed, false);
  await flow.edit('in', { _collapsed: true });
  assert.equal(flow.saved.length, 2);
  await flow.edit('in', { _status: 'completed', _updateKey: 5, outputValue: 'x', imageUrl: 'https://x.example/a.png' });
  assert.equal(flow.saved.length, 2);
  await flow.close();
});

// ---------------------------------------------------------------------------
// 3. A long text is the person's, not a run's result.
// ---------------------------------------------------------------------------

const LONG = 'word '.repeat(14_000); // 70,000 characters
const PICTURE = `data:image/png;base64,${'A'.repeat(100_000)}`;

await check('a long text pasted into a step, and a big ComfyUI workflow, are saved with the flow', async () => {
  const flow = await openFlow({ nodes: [node('in', 'input_text', { label: 'Document', value: 'short' }), node('pic', 'image_gen', { apiFormat: 'comfyui', endpoint: 'http://localhost:8188' }, 300)], edges: [] });
  await flow.edit('in', { value: LONG });
  await flow.edit('pic', { comfyWorkflow: JSON.stringify({ x: LONG }), comfyWorkflowName: 'wf.json' });
  assert.equal(flow.savedData('in').value, LONG);
  assert.equal(flow.savedData('pic').comfyWorkflow.length, JSON.stringify({ x: LONG }).length);
  assert.deepEqual(flow.notKept, []);
  await flow.close();
});

await check("a run's results are left out of the flow whatever their size, and nobody is warned of it", async () => {
  const flow = await openFlow({ nodes: [node('in', 'input_text', { value: 'a' }), node('out', 'output', {}, 300), node('pic', 'image_gen', { apiFormat: 'openai' }, 600)], edges: [] });
  await flow.edit('out', { outputValue: LONG });
  await flow.edit('out', { outputValue: [PICTURE, PICTURE], imageUrl: PICTURE });
  await flow.edit('pic', { lastResult: PICTURE });
  await flow.edit('in', { value: 'b' });
  assert.deepEqual(flow.savedData('out'), {});
  assert.equal('lastResult' in flow.savedData('pic'), false, 'a picture in a field the step does not have as its own');
  assert.deepEqual(flow.notKept, []);
  await flow.close();
});

await check('what is too big to keep is said, once, with the step it is in; the rest of the step is saved', async () => {
  const flow = await openFlow({ nodes: [node('in', 'input_text', { label: 'Document', value: 'short' }), node('file', 'input_file', {}, 300)], edges: [] });
  const huge = 'x'.repeat(M.KEPT_CHARS + 1);
  await flow.edit('in', { value: huge });
  await flow.edit('in', { label: 'Book' });
  assert.deepEqual(flow.savedData('in'), { label: 'Book' });
  await flow.edit('file', { fileName: 'a.png', fileContent: PICTURE, imagePreview: PICTURE });
  assert.equal(flow.savedData('file').fileContent, PICTURE, 'a file under the limit is kept');
  assert.equal('imagePreview' in flow.savedData('file'), false, 'and not twice');
  await flow.edit('file', { fileName: 'b.png', fileContent: huge, imagePreview: huge });
  assert.deepEqual(flow.notKept, ['in.value', 'file.fileContent']);
  // shortened, then too long again: said again
  await flow.edit('in', { value: 'short' });
  await flow.edit('in', { value: huge });
  assert.deepEqual(flow.notKept, ['in.value', 'file.fileContent', 'in.value']);
  await flow.close();
});

// ---------------------------------------------------------------------------
// 2. A project imported over the one open.
// ---------------------------------------------------------------------------

const file = (value) => new File([JSON.stringify(value)], 'project.json', { type: 'application/json' });
/** The project hook on empty storage. `canvas` is the key the builder is drawn with: another key, a canvas drawn anew. */
async function openProject() {
  store.clear();
  const run = await mount(() => M.useProject());
  return {
    get now() { return run.now; },
    get canvas() { return `${run.now.activeFlowId}-${run.now.resetCounter}`; },
    flow: (id) => run.now.project.flows.find((f) => f.id === id),
    do: async (fn) => { let out; await act(async () => { out = await fn(run.now); }); return out; },
    close: () => run.unmount(),
  };
}

await check('importing a project whose first flow is the one open draws the imported flow, not the one before', async () => {
  const project = await openProject();
  const flow = await project.do((p) => p.createFlow('Mine', { nodes: [node('in', 'input_text', { value: 'as exported' })], edges: [] }));
  const backup = copy(project.now.project);
  await project.do((p) => p.updateFlowGraph(flow.id, { nodes: [node('in', 'input_text', { value: 'broken since' })], edges: [] }));
  const before = project.canvas;
  await project.do((p) => p.importProject(file(backup)));
  assert.equal(project.now.activeFlowId, flow.id, 'the same flow is open');
  assert.equal(project.flow(flow.id).graph.nodes[0].data.value, 'as exported');
  assert.notEqual(project.canvas, before);
  await project.close();
});

// ---------------------------------------------------------------------------
// 7. A macro's inputs and outputs.
// ---------------------------------------------------------------------------

await check("a macro's inputs and outputs follow its nodes, and so do the steps that use it, wires and all", async () => {
  const project = await openProject();
  const input = (id, name) => node(id, 'macro_input', { name, inputType: 'text' });
  const output = node('out', 'macro_output', { name: 'poem' }, 600);
  const macro = await project.do((p) => p.createFlow('Write', { nodes: [input('i1', 'topic'), output], edges: [] }));
  await project.do((p) => p.saveAsMacro(macro.id));
  await project.do((p) => p.updateFlow(macro.id, { macroMetadata: { ...project.flow(macro.id).macroMetadata, description: 'Writes a poem' } }));
  const uses = { nodes: [node('t', 'input_text', { value: 'sea' }), node('m', 'macro', { _macroWorkflowId: macro.id, _macroName: 'Write', _macroInputs: [{ id: 'i1', name: 'topic', type: 'text' }], _macroOutputs: [{ id: 'out', name: 'poem', type: 'any' }] }, 300)], edges: [{ source: 't', sourceHandle: 'text', target: 'm', targetHandle: 'i1' }] };
  const caller = await project.do((p) => p.createFlow('Uses it', uses));
  const other = await project.do((p) => p.createFlow('Does not', { nodes: [node('t', 'input_text')], edges: [] }));
  const [callerBefore, otherBefore] = [project.flow(caller.id), project.flow(other.id)];

  // moved about: nothing but the macro's own places
  await project.do((p) => p.updateFlowGraph(macro.id, { nodes: [{ ...input('i1', 'topic'), position: { x: 9, y: 9 } }, output], edges: [] }));
  assert.equal(project.flow(caller.id), callerBefore);

  await project.do((p) => p.updateFlowGraph(macro.id, { nodes: [input('i1', 'subject'), input('i2', 'tone'), output], edges: [] }));
  const meta = project.flow(macro.id).macroMetadata;
  assert.deepEqual(meta.inputs.map((i) => i.name), ['subject', 'tone']);
  assert.equal(meta.description, 'Writes a poem');
  const step = project.flow(caller.id).graph.nodes.find((n) => n.id === 'm').data;
  assert.deepEqual(step._macroInputs.map((i) => [i.id, i.name]), [['i1', 'subject'], ['i2', 'tone']], 'known by the same id, so its wire stays');
  assert.deepEqual(step._macroOutputs.map((o) => o.name), ['poem']);
  assert.deepEqual(project.flow(caller.id).graph.edges, uses.edges);
  assert.equal(project.flow(caller.id).updatedAt, callerBefore.updatedAt, 'the person did not edit it');
  assert.equal(project.flow(other.id), otherBefore);
  await project.close();
});

/** A macro (one input, one output) and a flow with it wired on both sides. */
async function openMacro() {
  const project = await openProject();
  const input = (id, name) => node(id, 'macro_input', { name, inputType: 'text' });
  const output = (id, name) => node(id, 'macro_output', { name }, 600);
  const macro = await project.do((p) => p.createFlow('Write', { nodes: [input('i1', 'topic'), output('o1', 'poem')], edges: [] }));
  await project.do((p) => p.saveAsMacro(macro.id));
  const { inputs, outputs } = project.flow(macro.id).macroMetadata;
  const caller = await project.do((p) => p.createFlow('Uses it', {
    nodes: [node('t', 'input_text', { value: 'sea' }), node('m', 'macro', { _macroWorkflowId: macro.id, _macroInputs: inputs, _macroOutputs: outputs }, 300), node('out', 'output', {}, 600)],
    edges: [{ source: 't', sourceHandle: 'text', target: 'm', targetHandle: 'i1' }, { source: 'm', sourceHandle: 'o1', target: 'out', targetHandle: 'result' }],
  }));
  const names = (ports) => ports.map((p) => `${p.id} ${p.name}`);
  return {
    project, macro, caller, input, output,
    change: (nodes) => project.do((p) => p.updateFlowGraph(macro.id, { nodes, edges: [] })),
    ports: () => { const d = project.flow(caller.id).graph.nodes.find((n) => n.id === 'm').data; return [names(d._macroInputs), names(d._macroOutputs)]; },
    wires: () => project.flow(caller.id).graph.edges.map((e) => (e.target === 'm' ? e.targetHandle : e.sourceHandle)),
  };
}

await check('a wire on an input or output the macro no longer has: moved to the new one of its name, else seen where it is', async () => {
  const m = await openMacro();
  await m.change([m.input('i2', 'topic'), m.output('o1', 'poem')]);
  assert.deepEqual([m.ports(), m.wires()], [[['i2 topic'], ['o1 poem']], ['i2', 'o1']], 'its node was replaced by one of the same name');
  await m.change([m.input('i2', 'topic'), m.output('o2', 'song')]);
  assert.deepEqual([m.ports(), m.wires()], [[['i2 topic'], ['o2 song', 'o1 poem (removed)']], ['i2', 'o1']]);
  await m.change([m.input('i2', 'topic'), m.output('o1', 'poem'), m.output('o2', 'song')]);
  assert.deepEqual([m.ports()[1], m.wires()[1]], [['o1 poem', 'o2 song'], 'o1'], 'undone in the macro, it is as it was');
  await m.change([m.input('i2', 'topic'), m.output('o2', 'song')]);
  const { nodes, edges } = m.project.flow(m.caller.id).graph;
  await m.project.do((p) => p.updateFlowGraph(m.caller.id, { nodes, edges: edges.slice(0, 1) }));
  await m.change([m.input('i2', 'topic'), m.input('i3', 'tone'), m.output('o2', 'song')]);
  assert.deepEqual(m.ports(), [['i2 topic', 'i3 tone'], ['o2 song']], 'with the wire taken off, so is the port');
  await m.project.close();
});

await check('a wire goes to the new node of its name also when that was added with another name and renamed', async () => {
  const m = await openMacro();
  await m.change([m.output('o1', 'poem')]);
  await m.change([m.input('i2', 'input'), m.output('o1', 'poem')]);
  assert.deepEqual([m.ports()[0], m.wires()[0]], [['i2 input', 'i1 topic (removed)'], 'i1']);
  await m.change([m.input('i2', 'topic'), m.output('o1', 'poem')]);
  assert.deepEqual([m.ports()[0], m.wires()[0]], [['i2 topic'], 'i2']);
  await m.change([m.input('i2', 'topic'), m.output('o2', 'output')]);
  await m.change([m.input('i2', 'topic'), m.output('o2', 'poem')]);
  assert.deepEqual([m.ports()[1], m.wires()[1]], [['o2 poem'], 'o2']);
  // (one that has a wire of its own keeps it, and the other is seen where it is)
  await m.change([m.input('i2', 'topic'), m.input('i3', 'tone'), m.output('o2', 'poem')]);
  const { nodes, edges } = m.project.flow(m.caller.id).graph;
  await m.project.do((p) => p.updateFlowGraph(m.caller.id, { nodes, edges: [...edges, { source: 't', sourceHandle: 'text', target: 'm', targetHandle: 'i3' }] }));
  await m.change([m.input('i3', 'topic'), m.output('o2', 'poem')]);
  assert.deepEqual([m.ports()[0], m.wires()], [['i3 topic', 'i2 topic (removed)'], ['i2', 'o2', 'i3']]);
  await m.project.close();
});

await check('a flow made a macro again after a change gives the steps that use it what it has now', async () => {
  const m = await openMacro();
  await m.project.do((p) => p.unmakeMacro(m.macro.id));
  await m.change([m.input('i1', 'topic'), m.input('i2', 'tone'), m.output('o1', 'poem')]);
  await m.project.do((p) => p.saveAsMacro(m.macro.id));
  assert.deepEqual(m.ports()[0], ['i1 topic', 'i2 tone']);
  await m.project.close();
});

await check('a macro whose step runs another model has changed; one only moved about has not', () => {
  const graph = { nodes: [node('ai', 'ai_llm', { service: 'my-openai', model: 'a' })], edges: [] };
  const key = (patch, at = 0) => M.savedGraphKey({ nodes: [node('ai', 'ai_llm', { ...graph.nodes[0].data, ...patch }, at)], edges: [] }, { layout: false });
  assert.equal(key({}, 500), key({}));
  assert.equal(key({ _collapsed: false }), key({}));
  assert.equal(key({ endpoint: '' }), key({}), 'a blank field is one with nothing in it');
  assert.notEqual(key({ model: 'b' }), key({}));
  assert.notEqual(key({ _macroWorkflowId: 'x' }), key({}));
});

// ---------------------------------------------------------------------------
// 5. Tidy, and a group.
// ---------------------------------------------------------------------------

await check('Tidy moves a group as one card: what is in it stays where it is, and nothing lies over the box', async () => {
  const wire = (source, target) => ({ source, target });
  const flow = await openFlow({
    nodes: [node('a', 'input_text', { value: '1' }), node('b', 'template', { template: '{{x}}' }, 400), node('c', 'template', { template: '{{x}}' }, 800), node('d', 'output', {}, 1200)],
    edges: [wire('a', 'b'), wire('b', 'c'), wire('c', 'd')],
  });
  await flow.do((f) => f.setNodes((nodes) => nodes.map((n) => ({ ...n, selected: n.id === 'b' || n.id === 'c' }))));
  await flow.do((f) => f.handleGroupSelected());
  const at = (id) => { const n = flow.now.nodes.find((x) => x.id === id); return { ...n.position, parent: n.parentId }; };
  const [b, c] = [at('b'), at('c')];
  assert.ok(b.parent && b.parent === c.parent, 'the two are grouped');
  for (const direction of ['LR', 'TB']) {
    await flow.do((f) => f.autoLayout(direction));
    assert.deepEqual([at('b'), at('c')], [b, c]);
    const box = flow.now.nodes.find((n) => n.id === b.parent);
    const far = direction === 'LR' ? box.position.x + box.style.width : box.position.y + box.style.height;
    const along = direction === 'LR' ? 'x' : 'y';
    assert.ok(at('a')[along] < box.position[along], `${direction}: the first step is before the box`);
    assert.ok(at('d')[along] >= far, `${direction}: and the last after it`);
  }
  await flow.close();
});

// ---------------------------------------------------------------------------
// 6. A copy, and a duplicate.
// ---------------------------------------------------------------------------

const STEPS = {
  nodes: [
    node('ai', 'ai_llm', { service: 'engine:llm', systemPrompt: 'Be brief', maxTokens: 4096, contextLength: 8192, temperature: 0.2, apiKey: 'sk-mine', apiKeyConstant: 'MY_KEY', _status: 'completed' }),
    node('in', 'input_text', { label: 'Doc', value: LONG }, 0, 300),
    node('file', 'input_file', { fileName: 'a.png', fileContent: PICTURE }, 0, 600),
    node('out', 'output', { outputValue: 'a result' }, 0, 900),
    node('mem', 'memory', { key: 'last' }, 0, 1200),
  ],
  edges: [{ source: 'in', sourceHandle: 'text', target: 'ai', targetHandle: 'prompt' }],
};
const selectAll = (f) => f.setNodes((nodes) => nodes.map((n) => ({ ...n, selected: true })));

await check('a pasted step has its Max tokens and its long text; no key, picture or result went into storage', async () => {
  store.clear();
  const flow = await openFlow(STEPS);
  await flow.do(selectAll);
  await flow.do((f) => f.copySelected());
  await flow.do((f) => f.pasteClipboard());
  const [ai, text, picture, output, memory] = flow.now.nodes.slice(5).map((n) => n.data);
  assert.deepEqual(ai, { service: 'engine:llm', systemPrompt: 'Be brief', maxTokens: 4096, contextLength: 8192, temperature: 0.2, apiKeyConstant: 'MY_KEY' });
  assert.deepEqual(text, { label: 'Doc', value: LONG });
  assert.deepEqual(picture, { fileName: 'a.png' });
  assert.deepEqual(output, {});
  assert.deepEqual(memory, { key: 'last' });
  assert.ok(![...store.values()].some((v) => v.includes('sk-mine')));
  await flow.do((f) => f.setNodes((nodes) => nodes.map((n) => ({ ...n, selected: n.id === 'ai' }))));
  await flow.edit('ai', { apiKeyConstant: 'a key pasted where its name goes' });
  await flow.do((f) => f.copySelected());
  assert.ok(![...store.values()].some((v) => v.includes('a key pasted')));
  await flow.close();
});

await check('a duplicate has all its original has but the results, and leaves the clipboard as it was', async () => {
  store.clear();
  const flow = await openFlow({ nodes: [...STEPS.nodes, node('plain', 'ai_llm', { systemPrompt: 'Hi' }, 0, 1500)], edges: STEPS.edges }, SETTINGS);
  await flow.do((f) => f.setNodes((nodes) => nodes.map((n) => ({ ...n, selected: n.id === 'mem' }))));
  await flow.do((f) => f.copySelected());
  const clipboard = [...store.values()].join();
  await flow.do(selectAll);
  await flow.do((f) => f.duplicateSelected());
  const copies = flow.now.nodes.slice(6);
  assert.equal(copies.length, 6);
  assert.equal(copies[0].data.apiKey, 'sk-mine');
  assert.equal(copies[2].data.fileContent, PICTURE);
  assert.deepEqual(copies[3].data, {});
  assert.ok(copies.every((n) => n.selected), 'the copies are what is selected');
  assert.equal(flow.now.edges.length, 2);
  assert.equal([...store.values()].join(), clipboard);
  // (a step on the project's default provider: its duplicate is on it too, not held to what it was today)
  assert.equal(copies[5].data.model, 'house-model');
  assert.deepEqual(flow.savedData(copies[5].id), { systemPrompt: 'Hi' });
  await flow.close();
});

/** Storage as a browser gives it: about five million characters for the page. */
async function withLittleStorage(fn) {
  const { setItem } = globalThis.localStorage;
  globalThis.localStorage.setItem = (k, v) => {
    const others = [...store].reduce((sum, [key, value]) => sum + (key === k ? 0 : key.length + value.length), 0);
    if (others + k.length + String(v).length > 5 * 1024 * 1024) throw new DOMException('full', 'QuotaExceededError');
    setItem(k, v);
  };
  try { await fn(); } finally { globalThis.localStorage.setItem = setItem; }
}
const savedFlow = (id) => JSON.parse(store.get('oaiy_project')).flows.find((f) => f.id === id);

await check('a long text copied and pasted is saved: the copy in storage gives up its room', () => withLittleStorage(async () => {
  const project = await openProject();
  const flow = await project.do((p) => p.createFlow('Mine', { nodes: [node('in', 'input_text', { value: 'w'.repeat(1_900_000) })], edges: [] }));
  await project.do((p) => p.saveNow());
  const canvas = await openFlow(project.flow(flow.id).graph);
  await canvas.do(selectAll);
  await canvas.do((c) => c.copySelected());
  await canvas.do((c) => c.pasteClipboard());
  await project.do((p) => p.updateFlowGraph(flow.id, canvas.saved.at(-1)));
  assert.equal(await project.do((p) => p.saveNow()), true);
  assert.equal(savedFlow(flow.id).graph.nodes.length, 2);
  await canvas.close();
  await project.close();
}));

// ---------------------------------------------------------------------------
// 8. In OAIY's window, where the flows are OAIY Desktop's too.
// ---------------------------------------------------------------------------

/** `fn` with a desktop to keep flows with: `there` is what it has, `look` the editor's next look at it. */
async function withDesktop(fn) {
  const there = new Map();
  let look = null;
  const { fetch } = globalThis;
  const { setInterval: every } = globalThis.window;
  globalThis.window.__OAIY_DESKTOP__ = { origin: 'http://desktop.test', token: 'test' };
  globalThis.window.setInterval = (pull) => { look = pull; return 0; };
  globalThis.fetch = async (url, { method = 'GET', body } = {}) => {
    const id = String(url).replace('http://desktop.test/api/bridge/flows', '').slice(1);
    const answer = (status, value) => ({ ok: status < 300, status, json: async () => value });
    if (!id) return answer(200, { flows: [...there.keys()].map((flowId) => ({ flowId })) });
    if (method === 'PUT') there.set(id, JSON.parse(body));
    if (method === 'DELETE') there.delete(id);
    return method !== 'GET' || there.has(id) ? answer(200, there.get(id) ?? {}) : answer(404, {});
  };
  const wait = (ms) => act(async () => { await new Promise((done) => setTimeout(done, ms)); });
  try {
    await fn({ there, look: async () => { look(); await wait(30); }, sent: () => wait(1300), wait });
  } finally {
    globalThis.fetch = fetch;
    globalThis.window.setInterval = every;
    delete globalThis.window.__OAIY_DESKTOP__;
  }
}
const text = (value) => ({ nodes: [node('in', 'input_text', { value })], edges: [] });

await check("a backup trusted after it was worked on goes to the desktop, whose own copy of it does not come in over it", () => withDesktop(async ({ there, look, sent, wait }) => {
  const project = await openProject();
  await wait(30);
  const flow = await project.do((p) => p.createFlow('Mine', text('as exported')));
  const backup = copy(project.now.project);
  await project.do((p) => p.updateFlowGraph(flow.id, text('on the desktop')));
  await sent();
  assert.equal(there.get(flow.id).nodes[0].data.value, 'on the desktop');
  await project.do((p) => p.importProject(file(backup)));
  await project.do((p) => p.updateFlowGraph(flow.id, text('worked on since')));
  await look();
  assert.equal(there.get(flow.id).nodes[0].data.value, 'on the desktop', 'a restricted flow is not sent');
  await project.do((p) => p.updateFlow(flow.id, { untrusted: false }));
  await look(); // (before the change is sent)
  assert.equal(project.flow(flow.id).graph.nodes[0].data.value, 'worked on since');
  await sent();
  assert.equal(there.get(flow.id).nodes[0].data.value, 'worked on since');
  await project.close();
}));

await check('a flow the Agent changed on the desktop comes here, and the one before it does not go back over it', () => withDesktop(async ({ there, look, sent, wait }) => {
  const project = await openProject();
  await wait(30);
  const flow = await project.do((p) => p.createFlow('Mine', text('mine')));
  await sent();
  const puts = [];
  const { fetch } = globalThis;
  globalThis.fetch = (url, init) => { if (init?.method === 'PUT') puts.push(JSON.parse(init.body).nodes[0].data.value); return fetch(url, init); };
  there.set(flow.id, { ...there.get(flow.id), nodes: text("the Agent's").nodes });
  await look();
  assert.equal(project.flow(flow.id).graph.nodes[0].data.value, "the Agent's");
  await sent();
  assert.deepEqual(puts, [], 'nothing changed here, so nothing is sent');
  await project.close();
}));

await check('a flow deleted on the desktop goes here too: it is not sent back there', () => withDesktop(async ({ there, look, sent, wait }) => {
  const project = await openProject();
  await wait(30);
  const flow = await project.do((p) => p.createFlow('Mine', text('mine')));
  await sent();
  there.delete(flow.id);
  await look();
  await sent();
  await look();
  assert.deepEqual([there.has(flow.id), project.flow(flow.id)], [false, undefined]);
  await project.close();
}));

await check('a macro changed on the desktop: the steps that use it here follow', () => withDesktop(async ({ there, look, sent, wait }) => {
  const m = await openMacro();
  await wait(30);
  await sent();
  const doc = there.get(m.macro.id);
  there.set(m.macro.id, { ...doc, nodes: [...doc.nodes, m.input('i2', 'tone')] });
  await look();
  assert.deepEqual(m.ports()[0], ['i1 topic', 'i2 tone']);
  await m.project.close();
}));

await check("a long text is saved in OAIY's window too, and what was agreed before is still known", () => withLittleStorage(() => withDesktop(async ({ there, sent, wait }) => {
  const project = await openProject();
  await wait(30);
  const flow = await project.do((p) => p.createFlow('Mine', text('w'.repeat(2_300_000))));
  await sent();
  await project.do((p) => p.updateFlowGraph(flow.id, text('w'.repeat(3_000_000))));
  await sent();
  assert.ok(there.has(flow.id));
  assert.equal(await project.do((p) => p.saveNow()), true);
  const agreed = [...store.keys()].find((k) => k.startsWith('oaiy-desktop-flows-synced'));
  assert.equal(JSON.parse(store.get(agreed))[flow.id], M.flowKey(savedFlow(flow.id)));
  await project.do((p) => p.updateFlowGraph(flow.id, text('short')));
  await sent();
  await project.do((p) => p.saveNow());
  await project.close();

  // (what an earlier version kept: the flow's whole text. The agent changed the flow while the editor was closed.)
  const f = savedFlow(flow.id);
  store.set(agreed, JSON.stringify({ [f.id]: JSON.stringify([f.name, '', [], false, false, f.graph.nodes, f.graph.edges]) }));
  there.set(f.id, { ...there.get(f.id), nodes: text('by the agent').nodes });
  const again = await mount(() => M.useProject());
  await wait(30);
  assert.equal(again.now.project.flows.find((x) => x.id === f.id).graph.nodes[0].data.value, 'by the agent');
  await again.unmount();
})));

// ---------------------------------------------------------------------------
// 4. An imported flow, restricted until the person trusts it.
// ---------------------------------------------------------------------------

await check('an imported project is restricted flow by flow, and trusting one frees that one alone', async () => {
  const project = await openProject();
  const inner = await project.do((p) => p.createFlow('Inner', { nodes: [node('b', 'logic_block', { code: 'return 1' })], edges: [] }));
  const outer = await project.do((p) => p.createFlow('Outer', { nodes: [node('s', 'subflow', { flowId: inner.id })], edges: [] }));
  const plain = await project.do((p) => p.createFlow('Plain', { nodes: [node('t', 'input_text')], edges: [] }));
  const why = (id) => M.restrictionOf(project.flow(id), project.now.project.flows);
  const runs = (id) => (M.runIsUntrusted(id, project.flow(id).graph, project.now.project.flows) ? 'restricted' : 'free');
  assert.equal(why(outer.id), null, 'a flow made here is not');

  // (as a file from a person who set the mark off themselves: the importer's own mark is what counts)
  const backup = copy(project.now.project);
  for (const f of backup.flows) f.untrusted = false;
  await project.do((p) => p.importProject(file(backup)));
  for (const f of [inner, outer, plain]) assert.deepEqual([why(f.id)?.why, runs(f.id)], ['imported', 'restricted'], f.name);

  await project.do((p) => p.updateFlow(outer.id, { untrusted: false }));
  assert.deepEqual(why(outer.id), { why: 'uses', flow: { id: inner.id, name: 'Inner' } }, 'it still uses one that came from outside');
  assert.equal(runs(outer.id), 'restricted');
  assert.equal(why(plain.id).why, 'imported', 'the others are as they were');

  await project.do((p) => p.updateFlow(inner.id, { untrusted: false }));
  assert.deepEqual([why(outer.id), runs(outer.id), why(plain.id).why, runs(plain.id)], [null, 'free', 'imported', 'restricted']);
  await project.close();
});

await check('trust is never offered for a package, nor for one flow of a project marked whole', () => {
  const flow = { id: 'a', name: 'A', graph: { nodes: [], edges: [] }, untrusted: true };
  assert.equal(M.restrictionOf({ ...flow, packageId: 'pkg' }, []), null);
  assert.deepEqual(M.restrictionOf({ ...flow, untrusted: false }, [], true), { why: 'project' });
  assert.equal(M.restrictionOf(null, []), null);
  const loop = { id: 'l', name: 'L', graph: { nodes: [node('s', 'subflow', { flowId: 'm' })], edges: [] } };
  assert.equal(M.restrictionOf(loop, [loop, { id: 'm', name: 'M', graph: { nodes: [node('s', 'subflow', { flowId: 'l' })], edges: [] } }]), null, 'two flows that call each other');
  const { title, message } = M.trustQuestion('Backup', true);
  assert.equal(title, 'Trust “Backup”?');
  for (const allowed of ['run its code', 'saved keys', 'files and services on this computer', 'the Agent can run it']) assert.ok(message.includes(allowed), allowed);
  assert.ok(!M.trustQuestion('Backup', false).message.includes('Agent'), 'a browser has no Agent');
});

console.log(`\n${pass} passed, ${failures.length} failed`);
if (failures.length) for (const f of failures) console.log(`  - ${f}`);
process.exit(failures.length ? 1 : 0);
