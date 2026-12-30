import { afterEach, describe, expect, it, vi } from 'vitest';
import { NODE_TYPES, checkFlow, flowBuilderTools, layOut, nameTemplateInputs } from '../../src/desktop/flowBuilder';
import type { AgentKind } from '../../src/desktop/agentModel';
import { Desktop } from '../../src/desktop/bridge';

const signal = new AbortController().signal;

const greeting = {
  nodes: [
    { id: 'in1', type: 'input_text', data: { label: 'person' } },
    { id: 'tpl1', type: 'template', data: { template: 'Hello {{input}}!' } },
    { id: 'out1', type: 'output', data: { label: 'Output' } },
  ],
  edges: [
    { source: 'in1', sourceHandle: 'text', target: 'tpl1', targetHandle: 'input' },
    { source: 'tpl1', sourceHandle: 'result', target: 'out1', targetHandle: 'result' },
  ],
};

describe('the agent builds flows', () => {
  it("knows the editor's node types, from their own definitions", () => {
    expect(NODE_TYPES.length).toBeGreaterThan(40);
    const template = NODE_TYPES.find((n) => n.type === 'template')!;
    expect(template.outputs.map((o) => o.id)).toEqual(['result']);
    expect(NODE_TYPES.find((n) => n.type === 'ai_llm')!.inputs.map((i) => i.id)).toContain('prompt');
  });

  it("checks a flow against the node types: types, ids and handles", () => {
    expect(checkFlow(greeting.nodes, greeting.edges)).toEqual([]);
    const problems = checkFlow(
      [...greeting.nodes, { id: 'x', type: 'teleporter', data: {} }, { id: 'in1', type: 'input_text', data: {} }],
      [...greeting.edges, { source: 'tpl1', sourceHandle: 'text', target: 'out1', targetHandle: 'result' }, { source: 'nope', sourceHandle: 'a', target: 'out1', targetHandle: 'result' }],
    );
    expect(problems).toContain('node x: there is no node type "teleporter" (see flow_nodes)');
    expect(problems).toContain('two nodes are called in1');
    expect(problems.some((p) => p.startsWith('tpl1 (template) has no output "text"; its outputs: result'))).toBe(true);
    expect(problems).toContain('an edge comes from nope, which is not a node');
  });

  it('lays a flow out in columns from its inputs, keeping positions it was given', () => {
    const placed = layOut([...greeting.nodes, { id: 'p', type: 'output', data: {}, position: { x: 5, y: 6 } }], greeting.edges);
    const at = Object.fromEntries(placed.map((n) => [n.id, n.position]));
    expect(at.in1!.x).toBeLessThan(at.tpl1!.x);
    expect(at.tpl1!.x).toBeLessThan(at.out1!.x);
    expect(at.p).toEqual({ x: 5, y: 6 });
  });

  it("names a template's inputs after its handles, as many as it uses, so the editor knows its placeholders", () => {
    const [, tpl] = nameTemplateInputs(greeting.nodes, greeting.edges);
    expect(tpl.data).toMatchObject({ inputCount: 1, inputNames: ['input'] });
    const two = nameTemplateInputs([{ id: 't', type: 'template', data: { template: '{{input}} and {{input3}}' } }], []);
    expect(two[0].data.inputNames).toEqual(['input', 'input2', 'input3']);
    const named = { id: 't', type: 'template', data: { inputNames: ['who'] } };
    expect(nameTemplateInputs([named], [])[0]).toBe(named);
  });

  it('writes a checked flow to the desktop (a tool when asked), refuses a broken one, and runs one', async () => {
    const stored: Array<[string, Record<string, unknown>]> = [];
    const desktop = {
      agentMayChange: async () => true,
      putFlow: async (id: string, doc: Record<string, unknown>) => void stored.push([id, doc]),
      flows: async () => [{ id: 'greet-a-person', name: 'Greet a person' }],
      flow: async () => ({ name: 'Greet a person', ...greeting }),
      runFlow: async (_id: string, input: Record<string, unknown>) => ({ status: 'succeeded', output: { engine: 'zipp', output: `Hello ${String(input.person)}!` } }),
    } as unknown as Desktop;
    let looked = 0;
    const tools = Object.fromEntries(flowBuilderTools(() => desktop, async () => void looked++).map((t) => [t.spec.name, t]));
    expect(Object.keys(tools)).toEqual(['flow_nodes', 'flow_list', 'flow_read', 'flow_write', 'flow_run', 'flow_run_status', 'flow_run_stop', 'flow_runs']);
    expect(await tools.flow_nodes.run({ types: ['template'] }, signal)).toContain('template — ');
    const out = await tools.flow_write.run({ name: 'Greet a person', ...greeting, tool: { name: 'greet', description: 'Greets someone' } }, signal);
    expect(out).toContain('Wrote flow greet-a-person ("Greet a person"): 3 nodes, 2 edges; its inputs: person');
    // Made a tool: the agent's tools are looked at again at once.
    expect(out).toContain('greet is one of your tools from your next step');
    expect(looked).toBe(1);
    const [id, doc] = stored[0];
    expect(id).toBe('greet-a-person');
    expect(doc.oaiyTool).toEqual({ name: 'greet', description: 'Greets someone' });
    expect((doc.nodes as Array<{ position?: unknown }>).every((n) => n.position)).toBe(true);
    await expect(tools.flow_write.run({ name: 'Broken', nodes: [{ id: 'a', type: 'teleporter' }], edges: [] }, signal)).rejects.toThrow('the flow was not written');
    expect(await tools.flow_run.run({ id: 'greet-a-person', input: { person: 'Sam' } }, signal)).toBe('Hello Sam!');
    expect(await tools.flow_list.run({}, signal)).toBe('greet-a-person: Greet a person');
  });

  it('lists a macro as one (the desktop marks it), so it is not taken for a flow to run on its own', async () => {
    const desktop = { flows: async () => [{ id: 'greet', name: 'Greet', macro: false }, { id: 'shout', name: 'Shout', macro: true }] } as unknown as Desktop;
    const tools = Object.fromEntries(flowBuilderTools(() => desktop).map((t) => [t.spec.name, t]));
    expect(await tools.flow_list.run({}, signal)).toBe('greet: Greet\nshout: Shout (macro)');
  });

  it("changes a stored flow keeping what it is not given, and never writes over another flow of a like name", async () => {
    const stored: Array<[string, Record<string, unknown>]> = [];
    const saved = { name: 'Greet a person', description: 'Says hello', tags: ['demo'], oaiyRemote: true, oaiyTool: { name: 'greet', description: 'Greets' }, nodes: greeting.nodes.map((n, i) => ({ ...n, position: { x: 900 + i, y: 7 } })), edges: greeting.edges };
    const desktop = {
      agentMayChange: async () => true,
      putFlow: async (id: string, doc: Record<string, unknown>) => void stored.push([id, doc]),
      flows: async () => [{ id: 'greet-a-person', name: 'Greet a person' }, { id: 'greet', name: 'Greet' }],
      flow: async (id: string) => (id === 'greet-a-person' ? saved : { name: 'Greet', nodes: [], edges: [] }),
    } as unknown as Desktop;
    const tools = Object.fromEntries(flowBuilderTools(() => desktop).map((t) => [t.spec.name, t]));
    await tools.flow_write.run({ id: 'greet-a-person', name: 'Greet a person', ...greeting }, signal);
    const [, doc] = stored[0];
    expect(doc).toMatchObject({ description: 'Says hello', tags: ['demo'], oaiyRemote: true, oaiyTool: { name: 'greet', description: 'Greets' } });
    expect((doc.nodes as Array<{ position: { x: number } }>)[0].position.x).toBe(900);
    // the read gives the positions back
    expect(await tools.flow_read.run({ id: 'greet-a-person' }, signal)).toContain('"position"');
    // Its time zone too, which it can be given, and have taken away again; one nobody knows is not written.
    const zoned = { ...saved, timeZone: 'America/New_York' };
    desktop.flow = async () => zoned;
    expect(await tools.flow_read.run({ id: 'greet-a-person' }, signal)).toContain('"timeZone": "America/New_York"');
    const write = async (more: object) => (await tools.flow_write.run({ id: 'greet-a-person', name: 'Greet a person', ...greeting, ...more }, signal), stored.at(-1)![1].timeZone);
    expect(await write({})).toBe('America/New_York');
    expect(await write({ timeZone: 'UTC' })).toBe('UTC');
    expect(await write({ timeZone: '' })).toBeUndefined();
    await expect(write({ timeZone: 'Mars/Base' })).rejects.toThrow('"Mars/Base" is not a time zone this computer knows');
    desktop.flow = async (id: string) => (id === 'greet-a-person' ? saved : { name: 'Greet', nodes: [], edges: [] });
    // "Greet!" makes "greet", which another flow ("Greet") has: a number of its own
    const out = await tools.flow_write.run({ name: 'Greet!', ...greeting }, signal);
    expect(out).toContain('Wrote flow greet-2 ');
  });
});

type Node = { id: string; type: string; data?: Record<string, unknown> };
type Edge = { source: string; sourceHandle: string; target: string; targetHandle: string };
const wire = (from: string, to: string): Edge => {
  const [source, sourceHandle] = from.split('.');
  const [target, targetHandle] = to.split('.');
  return { source, sourceHandle, target, targetHandle };
};

/** A desktop holding `flows` (by id), which keeps what is written to it. */
function store(flows: Record<string, Record<string, unknown>> = {}, over: Partial<Desktop> = {}) {
  const written: Array<[string, { name?: string; nodes: Array<Required<Node>>; edges: Edge[] }]> = [];
  const desktop = {
    agentMayChange: async () => true,
    flows: async () => Object.entries(flows).map(([id, doc]) => ({ id, name: String(doc.name), macro: false })),
    flow: async (id: string) => flows[id] ?? null,
    putFlow: async (id: string, doc: Record<string, unknown>) => {
      flows[id] = doc;
      written.push([id, doc as (typeof written)[number][1]]);
    },
    ...over,
  } as unknown as Desktop;
  const tools = Object.fromEntries(flowBuilderTools(() => desktop).map((t) => [t.spec.name, t]));
  return {
    tools,
    written,
    write: (nodes: Node[], edges: Edge[], more: Record<string, unknown> = {}) => tools.flow_write.run({ name: 'Test', nodes, edges, ...more }, signal),
    /** The settings node `id` was last written with. */
    data: (id: string) => written.at(-1)![1].nodes.find((n) => n.id === id)!.data,
  };
}

const input = { id: 'in', type: 'input_text', data: { label: 'Words' } };
const output = { id: 'out', type: 'output', data: {} };

describe("the editor's own handles", () => {
  it('are taken, in either of their spellings, whatever the node definitions list', () => {
    const nodes = [
      input,
      { id: 'code', type: 'logic_block', data: { code: 'input + style', inputNames: ['words', 'style'] } },
      { id: 'start', type: 'loop_start', data: { loopMode: 'count' } },
      { id: 'end', type: 'loop_end', data: {} },
      { id: 'if', type: 'condition', data: {} },
      { id: 'sub', type: 'subflow', data: { flowId: 'x' } },
      { id: 'svc', type: 'service_call', data: { service: 'mine' } },
      output,
    ];
    const edges = [
      wire('in.text', 'code.input'), wire('in.text', 'code.input2'), wire('in.text', 'code.style'), wire('code.output', 'if.input'), wire('code.default', 'if.value'),
      wire('in.text', 'start.count'), wire('in.text', 'start.items'), wire('start.loop', 'end.loop'), wire('start.item', 'end.input'), wire('if.true', 'end.stop'),
      wire('in.text', 'sub.input_0'), wire('in.text', 'sub.input_1'), wire('sub.output', 'svc.document'), wire('svc.anything', 'out.result'),
    ];
    expect(checkFlow(nodes, edges)).toEqual([]);
    const wrong = checkFlow(nodes, [wire('code.answer', 'out.result'), wire('in.text', 'code.input9'), wire('start.items', 'out.result')]);
    expect(wrong).toHaveLength(3);
    // what it says instead is what the editor draws
    expect(wrong[0]).toBe('code (logic_block) has no output "answer"; its outputs: output');
    expect(wrong[1]).toContain('its inputs: input, input2 … input8');
  });

  it('are what flow_nodes shows', async () => {
    const { tools } = store();
    const text = String(await tools.flow_nodes.run({ types: ['logic_block', 'loop_start', 'loop_end', 'condition', 'subflow'] }, signal));
    const line = (type: string) => text.split('\n').slice(text.split('\n').findIndex((l) => l.startsWith(`${type} — `)))[1];
    expect(line('logic_block')).toMatch(/in: input:any, input2:any.*input8:any; out: output:any$/);
    expect(line('loop_start')).toMatch(/^(?=.*array:)(?=.*count:).*; out: (?=.*item:)(?=.*index:)(?=.*loop:)/);
    expect(line('loop_end')).toMatch(/^(?=.*input:)(?=.*loop:)(?=.*stop:).*; out:/);
    expect(line('condition')).toMatch(/in: input:any; out: true:/);
    expect(line('subflow')).toMatch(/in: input_0:any.*; out: output:any$/);
  });

  it("an output a card draws and nothing fills is not shown, and a stored flow that has it is still taken", async () => {
    const { tools } = store();
    const text = String(await tools.flow_nodes.run({ types: ['file_read'] }, signal));
    expect(text).toMatch(/out: content:/);
    expect(text).not.toMatch(/info:/);
    expect(checkFlow([{ id: 'read', type: 'file_read', data: {} }, output], [wire('read.info', 'out.result')])).toEqual([]);
  });

  it('a flow as it is stored is taken back with whatever it already had, and only what a change adds is refused', async () => {
    const odd = { name: 'Odd', nodes: [input, { id: 'old', type: 'http_v1', data: {} }, output], edges: [wire('in.text', 'old.body'), wire('in.value', 'out.result')] };
    const { write, written } = store({ odd });
    await write([{ ...input, data: { label: 'Sentence' } }, odd.nodes[1], output], odd.edges, { id: 'odd', name: 'Odd' });
    expect(written).toHaveLength(1);
    await expect(write(odd.nodes, [...odd.edges, wire('in.nothing', 'out.result')], { id: 'odd', name: 'Odd' })).rejects.toThrow('in (input_text) has no output "nothing"');
    await expect(write([...odd.nodes, { id: 'new', type: 'http_v1' }], odd.edges, { id: 'odd', name: 'Odd' })).rejects.toThrow('there is no node type "http_v1"');
    expect(written).toHaveLength(1);
  });
});

describe('what flow_write fills in', () => {
  it('settings left out are given the defaults flow_nodes shows for them, and the reply says so', async () => {
    const { write, data, written } = store();
    const said = await write(
      [input, { id: 'if', type: 'condition', data: { compareValue: 'urgent' } }, { id: 'mem', type: 'memory', data: { operation: 'set', key: 'last' } }, output],
      [wire('in.text', 'if.input'), wire('if.true', 'mem.value'), wire('mem.value', 'out.result')],
    );
    // (it compiled as "contains", so "not urgent" went down the True branch)
    expect(data('if')).toEqual({ compareValue: 'urgent', operator: 'equals' });
    expect(said).toContain('if: operator=equals');
    // what was given stands, and a label or an empty default is not made up
    expect(data('mem')).toEqual({ operation: 'set', key: 'last' });
    expect(data('out')).toEqual({});
    expect(written[0][1].nodes.find((n) => n.id === 'in')!.data).toEqual({ label: 'Words' });
  });

  it("not where a wire gives the value, a setting has the older name for it, or the editor would not show it", async () => {
    const { write, data } = store();
    await write(
      [input, { id: 'old', type: 'condition', data: { expression: 'input > 3' } }, { id: 'song', type: 'music_gen', data: {} }, { id: 'web', type: 'browser_action', data: { action: 'type', text: 'hi' } }],
      [wire('in.text', 'song.prompt')],
    );
    expect(data('old')).toEqual({ expression: 'input > 3' });
    expect(data('song')).not.toHaveProperty('prompt');
    expect(data('song')).toMatchObject({ service: 'engine:music', duration: 60 });
    expect(data('song')).not.toHaveProperty('apiUrl');
    // scrollTo is shown for the scroll action alone
    expect(data('web')).toEqual({ action: 'type', text: 'hi' });
  });

  it('a list wired into a loop makes it go over the list', async () => {
    const { write, data } = store();
    const loop = (type = 'array') => [wire(`in.text`, `each.${type}`), wire('each.loop', 'end.loop'), wire('each.item', 'end.input')];
    await write([input, { id: 'each', type: 'loop_start' }, { id: 'end', type: 'loop_end' }], loop());
    expect(data('each')).toEqual({ loopMode: 'foreach' });
    await write([input, { id: 'each', type: 'loop_start' }, { id: 'end', type: 'loop_end' }], loop('count'));
    expect(data('each')).toMatchObject({ loopMode: 'count' });
    await write([input, { id: 'each', type: 'loop_start', data: { loopMode: 'count', iterations: 5 } }, { id: 'end', type: 'loop_end' }], loop());
    expect(data('each')).toMatchObject({ loopMode: 'count', iterations: 5 });
  });

  it('a stored node keeps running as it did: what it already lacked is not filled in, and what the change left out stays as it was', async () => {
    const flow = { name: 'Test', nodes: [input, { id: 'if', type: 'condition', data: { compareValue: 'a' } }, { id: 'set', type: 'condition', data: { compareValue: 'b', operator: 'contains' } }], edges: [] };
    const { write, data } = store({ test: flow });
    const said = await write([input, { id: 'if', type: 'condition', data: { compareValue: 'c' } }, { id: 'set', type: 'condition', data: { compareValue: 'b' } }], [], { id: 'test' });
    expect(data('if')).toEqual({ compareValue: 'c' });
    // (given the default instead, the person's "contains" became "equals": the flow answered otherwise)
    expect(data('set')).toEqual({ compareValue: 'b', operator: 'contains' });
    expect(said).not.toContain('if: operator');
    expect(said).toContain('set: operator');
  });

  it("a stored node's own service, address, name and whatever else the change does not mention stay the person's", async () => {
    const flow = {
      name: 'Test',
      nodes: [
        { id: 'in', type: 'input_text', data: { label: 'Topic' } },
        { id: 'draw', type: 'image_gen', data: { service: 'my-comfy', width: 512, negativePrompt: 'text', somethingNewer: 7 } },
        { id: 'ask', type: 'ai_llm', data: { endpoint: 'http://10.0.0.5:8000/v1', model: 'own', systemPrompt: 'Be kind.', temperature: 0.1 } },
        { id: 'code', type: 'logic_block', data: { code: 'title', inputNames: ['title', 'style'] } },
        { id: 'call', type: 'service_call', data: { service: 'crm', operation: 'find' } },
      ],
      // (an input wired by the name the person gave it, which the change leaves out with the rest)
      edges: [wire('in.text', 'draw.prompt'), wire('in.text', 'ask.prompt'), wire('in.text', 'code.style')],
    };
    const { write, data } = store({ test: flow });
    const said = await write(
      [{ id: 'in', type: 'input_text' }, { id: 'draw', type: 'image_gen', data: { width: 768 } }, { id: 'ask', type: 'ai_llm', data: { systemPrompt: '' } }, { id: 'code', type: 'logic_block', data: { code: 'title + 1' } }, { id: 'call', type: 'service_call', data: { operation: 'add' } }],
      flow.edges,
      { id: 'test' },
    );
    expect(data('in')).toEqual({ label: 'Topic' });
    expect(said).toContain('its inputs: Topic');
    expect(data('draw')).toEqual({ service: 'my-comfy', width: 768, negativePrompt: 'text', somethingNewer: 7 });
    expect(data('ask')).toEqual({ endpoint: 'http://10.0.0.5:8000/v1', model: 'own', systemPrompt: '', temperature: 0.1 });
    expect(data('code')).toEqual({ code: 'title + 1', inputNames: ['title', 'style'] });
    expect(data('call')).toEqual({ service: 'crm', operation: 'add' });
    expect(said).not.toContain('has no service');
    expect(said).not.toContain('filled in');
  });

  it('a stored node given another service, or an address of its own, does not keep the other', async () => {
    const flow = { name: 'Test', nodes: [{ id: 'a', type: 'image_gen', data: { service: 'my-comfy', width: 512 } }, { id: 'b', type: 'image_gen', data: { endpoint: 'http://10.0.0.5/draw', width: 512 } }], edges: [] };
    const { write, data } = store({ test: flow });
    await write([{ id: 'a', type: 'image_gen', data: { endpoint: 'http://10.0.0.5/draw' } }, { id: 'b', type: 'image_gen', data: { service: 'engine:image' } }], [], { id: 'test' });
    expect(data('a')).toEqual({ endpoint: 'http://10.0.0.5/draw', width: 512 });
    expect(data('b')).toEqual({ service: 'engine:image', width: 512 });
    // The same service again is no other one: the model the person chose for it stays.
    const mine = { name: 'Test', nodes: [{ id: 'a', type: 'image_gen', data: { service: 'my-comfy', model: 'flux', width: 512 } }], edges: [] };
    const again = store({ test: mine });
    await again.write([{ id: 'a', type: 'image_gen', data: { service: 'my-comfy', width: 768 } }], [], { id: 'test' });
    expect(again.data('a')).toEqual({ service: 'my-comfy', model: 'flux', width: 768 });
  });

  it('a setting changed by another name the compiler reads is not overruled by the stored one', async () => {
    const cases: Array<[string, Record<string, unknown>, Record<string, unknown>]> = [
      ['logic_block', { code: 'input + 1' }, { script: 'input + 2' }],
      ['condition', { expression: 'input > 3' }, { operator: 'contains', compareValue: 'yes' }],
      ['condition', { operator: 'equals', compareValue: 'a' }, { conditionType: 'contains', conditionValue: 'b' }],
      ['database', { collection_name: 'a' }, { table: 'b' }],
      ['file_write', { createDirectory: false }, { createDirectories: true }],
    ];
    for (const [type, before, change] of cases) {
      const { write, data } = store({ test: { name: 'Test', nodes: [{ id: 'n', type, data: before }], edges: [] } });
      const said = await write([{ id: 'n', type, data: change }], [], { id: 'test' });
      expect(data('n'), type).toEqual(change);
      expect(said, type).not.toContain('kept as they were stored');
    }
    // (one given as blank says nothing of the other)
    const { write, data } = store({ test: { name: 'Test', nodes: [{ id: 'n', type: 'condition', data: { operator: 'equals', compareValue: 'a' } }], edges: [] } });
    await write([{ id: 'n', type: 'condition', data: { expression: '', compareValue: 'b' } }], [], { id: 'test' });
    expect(data('n')).toEqual({ operator: 'equals', compareValue: 'b', expression: '' });
  });

  it('a stored picture step that takes fewer pictures than are wired to it goes on doing so, and the reply says so', async () => {
    // (the person took the second picture away in the editor, which leaves its wire)
    const flow = { name: 'Test', nodes: [input, { id: 'edit', type: 'image_gen', data: { service: 'mine', imageInputCount: 1 } }], edges: [wire('in.text', 'edit.image_0'), wire('in.text', 'edit.image_1')] };
    const { write, data } = store({ test: flow });
    const said = await write(flow.nodes, flow.edges, { id: 'test' });
    expect(data('edit').imageInputCount).toBe(1);
    expect(said).toMatch(/edit \(image_gen\) has inputs wired past its imageInputCount/);
    // One wired by the change itself is taken, and said.
    expect(await write(flow.nodes, [...flow.edges, wire('in.text', 'edit.image_2')], { id: 'test' })).toContain('edit: imageInputCount=3');
    expect(data('edit').imageInputCount).toBe(3);
  });

  it("a stored template given another input names it for the editor beside the person's own", async () => {
    const flow = { name: 'Test', nodes: [input, { id: 'tpl', type: 'template', data: { template: '{{title}}', inputNames: ['title'], inputCount: 1 } }], edges: [wire('in.text', 'tpl.input')] };
    const { write, data } = store({ test: flow });
    await write([input, { id: 'tpl', type: 'template', data: { template: '{{title}} {{input2}}' } }], [...flow.edges, wire('in.text', 'tpl.input2')], { id: 'test' });
    expect(data('tpl')).toEqual({ template: '{{title}} {{input2}}', inputNames: ['title', 'input2'], inputCount: 2 });
  });

  it("OAIY's engine is the service of a node given none, unless it is told to call something else", async () => {
    const { write, data } = store();
    const said = await write(
      [input, { id: 'draw', type: 'image_gen' }, { id: 'ask', type: 'ai_llm', data: { service: '', systemPrompt: 'Be brief.' } }, { id: 'own', type: 'image_gen', data: { endpoint: 'http://127.0.0.1:7860/x' } }, { id: 'hear', type: 'speech_to_text' }, { id: 'call', type: 'service_call' }],
      [wire('in.text', 'draw.prompt'), wire('in.text', 'ask.prompt'), wire('in.text', 'own.prompt')],
    );
    expect(data('draw')).toMatchObject({ service: 'engine:image', width: 1024 });
    // (no picture is wired in: nothing is said of how many it takes)
    expect(data('draw')).not.toHaveProperty('imageInputCount');
    expect(data('ask')).toMatchObject({ service: 'engine:llm', systemPrompt: 'Be brief.' });
    // (what only the node's own request takes is not given to one that runs on the engine)
    expect(data('ask')).not.toHaveProperty('format');
    expect(data('own')).not.toHaveProperty('service');
    expect(data('hear').service).toBe('voice:transcribe');
    expect(data('call')).not.toHaveProperty('service');
    expect(said).toContain('draw: service=engine:image');
  });

  it('a stored picture step with no service is left as it is, and the reply says it has none', async () => {
    const flow = { name: 'Test', nodes: [input, { id: 'draw', type: 'image_gen', data: { width: 512 } }], edges: [] };
    const { write, data } = store({ test: flow });
    const said = await write(flow.nodes, [wire('in.text', 'draw.prompt')], { id: 'test' });
    expect(data('draw')).toEqual({ width: 512 });
    expect(said).toMatch(/draw \(image_gen\) has no service.*engine:image/);
  });

  it('as many picture, subflow and logic block inputs as are wired, so none is ignored', async () => {
    const { write, data } = store();
    await write(
      [input, { id: 'edit', type: 'image_gen', data: { imageInputCount: 1 } }, { id: 'see', type: 'ai_llm' }, { id: 'sub', type: 'subflow', data: { flowId: 'x', inputCount: 4 } }, { id: 'code', type: 'logic_block', data: { code: 'input3' } }],
      [wire('in.text', 'edit.image_0'), wire('in.text', 'edit.image_2'), wire('in.text', 'see.image'), wire('in.text', 'see.image_1'), wire('in.text', 'sub.input_1'), wire('in.text', 'code.input3')],
    );
    expect(data('edit').imageInputCount).toBe(3);
    expect(data('see').imageInputCount).toBe(2);
    expect(data('sub').inputCount).toBe(4);
    expect(data('code').inputCount).toBe(3);
  });

  it('flow_nodes names the service, and says what is only shown with another setting', async () => {
    const { tools } = store();
    const text = String(await tools.flow_nodes.run({ types: ['image_gen'] }, signal));
    expect(text).toContain('service:select="engine:image"');
    expect(text).toMatch(/endpoint:string \(when service is blank\)/);
  });
});

describe('writing a flow only when it may and can', () => {
  it('writes nothing while "Let the Agent change OAIY" is off, in the words the desktop says it with', async () => {
    const { write, written } = store({}, { agentMayChange: async () => false });
    await expect(write([input, output], [])).rejects.toThrow('The Agent may not change OAIY: switch it on in Settings → Agent');
    expect(written).toEqual([]);
  });

  it('writes nothing when the switch cannot be read', async () => {
    const { write, written } = store({}, { agentMayChange: async () => { throw new Error('OAIY Desktop did not answer'); } });
    await expect(write([input, output], [])).rejects.toThrow(/^nothing was changed: .*OAIY Desktop did not answer/);
    expect(written).toEqual([]);
  });

  it('writes nothing over a stored flow it could not read', async () => {
    const { write, written } = store({ test: { name: 'Test', oaiyRemote: true, nodes: [], edges: [] } }, { flow: async () => { throw new Error('the desktop is busy'); } });
    await expect(write([input, output], [], { id: 'test' })).rejects.toThrow('the flow could not be read, so it was not changed: the desktop is busy');
    expect(written).toEqual([]);
    const damaged = store({ test: 'half a fi' as unknown as Record<string, unknown> });
    await expect(damaged.write([input, output], [], { id: 'test' })).rejects.toThrow('the flow could not be read, so it was not changed');
    expect(damaged.written).toEqual([]);
  });

  it("only the person's own conversations write flows and list everyone's runs", () => {
    const names = (kind: AgentKind) => flowBuilderTools(() => null, undefined, kind).map((t) => t.spec.name);
    const all = ['flow_nodes', 'flow_list', 'flow_read', 'flow_write', 'flow_run', 'flow_run_status', 'flow_run_stop', 'flow_runs'];
    expect(names('project')).toEqual(all);
    expect(names('setup')).toEqual(all);
    for (const kind of ['runner', 'task', 'call', 'sms'] as const) expect(names(kind)).toEqual(all.filter((n) => n !== 'flow_write' && n !== 'flow_runs'));
  });
});

describe("following a flow's runs", () => {
  const run = { runId: 'run_1', status: 'failed', flowId: 'digest', callerProduct: 'oaiy-trigger', caller: { product: 'oaiy-trigger', label: 'Every morning' }, reservedAt: '2026-12-21T21:00:00.000Z', startedAt: '2026-12-21T21:00:01.000Z', finishedAt: '2026-12-21T21:00:13.000Z', error: { code: 'node_failed', message: 'AI chat: no model\nis installed' } };

  it('flow_runs lists them with why one failed, and nothing of what they were given or made', async () => {
    const asked: unknown[] = [];
    const { tools } = store({}, { flowRuns: async (which: unknown) => (asked.push(which), { runs: [run, { ...run, runId: 'run_0', status: 'succeeded', error: undefined, input: { Text: 'private words' }, output: { output: 'private answer' } }], more: true }) } as unknown as Partial<Desktop>);
    const text = String(await tools.flow_runs.run({ flow: 'digest', failed: true }, signal));
    expect(asked).toEqual([{ flowId: 'digest', states: ['failed', 'timed_out'], limit: 20 }]);
    expect(text).toMatch(/^run_1: digest failed, 2026-12-2\d \d\d:\d\d, 12 s, asked by Every morning: AI chat: no model is installed$/m);
    expect(text).toContain('run_0: digest succeeded');
    expect(text).not.toContain('private');
    expect(text).toContain('older');
    await tools.flow_runs.run({}, signal);
    expect(asked[1]).toEqual({ limit: 20 });
  });

  it('flow_run_status gives a run as it stands, or waits for it to end', async () => {
    const waited: number[] = [];
    const { tools } = store({}, {
      flowRun: async () => ({ runId: 'run_2', flowId: 'film', status: 'running', startedAt: '2026-12-21T21:00:01.000Z' }),
      followRun: async (_id: string, ms: number) => (waited.push(ms), { runId: 'run_2', flowId: 'film', status: 'succeeded', output: { output: 'film.mp4' } }),
    } as unknown as Partial<Desktop>);
    expect(await tools.flow_run_status.run({ id: 'run_2' }, signal)).toMatch(/^Run run_2 of flow film is running/);
    expect(await tools.flow_run_status.run({ id: 'run_2', waitSeconds: 5000 }, signal)).toMatch(/^Run run_2 of flow film succeeded.*\nfilm\.mp4$/s);
    expect(waited).toEqual([600_000]);
  });

  it('flow_run_status says why a run failed (an answer, not a tool that failed)', async () => {
    const { tools } = store({}, { flowRun: async () => run } as unknown as Partial<Desktop>);
    expect(await tools.flow_run_status.run({ id: 'run_1' }, signal)).toMatch(/^Run run_1 of flow digest failed.*AI chat: no model/s);
  });

  it('flow_run_stop stops one, and says which it was', async () => {
    const stopped: string[] = [];
    const over = (status: string, more: Record<string, unknown> = {}) => ({ flowRun: async () => ({ runId: 'r', flowId: 'film', callerProduct: 'oaiy-app', status, ...more }), cancelRun: async (id: string) => (stopped.push(id), true) }) as unknown as Partial<Desktop>;
    expect(await store({}, over('queued')).tools.flow_run_stop.run({ id: 'r' }, signal)).toBe('Run r of flow film will not start.');
    expect(await store({}, over('running')).tools.flow_run_stop.run({ id: 'r' }, signal)).toContain('was asked to stop');
    expect(stopped).toEqual(['r', 'r']);
    // (it began between being looked at and being stopped: it cannot be said that it will not start)
    let looks = 0;
    const began = { ...over('queued'), flowRun: async () => ({ runId: 'r', flowId: 'film', callerProduct: 'oaiy-app', ...(looks++ ? { status: 'running', startedAt: '2026-12-21T21:00:01.000Z', cancelRequested: true } : { status: 'queued' }) }) } as unknown as Partial<Desktop>;
    expect(await store({}, began).tools.flow_run_stop.run({ id: 'r' }, signal)).toContain('was asked to stop');
    stopped.pop();
    expect(await store({}, over('succeeded')).tools.flow_run_stop.run({ id: 'r' }, signal)).toContain('had already ended (succeeded)');
    expect(stopped).toHaveLength(2);
  });

  it("the Front desk's and a flow's task follow and stop the runs this app started, and no others", async () => {
    const stopped: string[] = [];
    const over = (callerProduct: string) => () => ({ agentMayChange: async () => true, flowRun: async () => ({ runId: 'r', flowId: 'film', callerProduct, status: 'running', output: 'private' }), cancelRun: async (id: string) => (stopped.push(id), true) }) as unknown as Desktop;
    const toolsOf = (callerProduct: string) => Object.fromEntries(flowBuilderTools(over(callerProduct), undefined, 'task').map((t) => [t.spec.name, t]));
    for (const tool of ['flow_run_status', 'flow_run_stop']) await expect(toolsOf('oaiy-trigger')[tool].run({ id: 'r' }, signal)).rejects.toThrow('run r is not one of yours');
    expect(stopped).toEqual([]);
    expect(await toolsOf('oaiy-app').flow_run_status.run({ id: 'r' }, signal)).toContain('is running');
    await toolsOf('oaiy-app').flow_run_stop.run({ id: 'r' }, signal);
    expect(stopped).toEqual(['r']);
  });

  it("flow_run_stop leaves another program's run alone while the Agent may not change OAIY", async () => {
    const stopped: string[] = [];
    const over = (callerProduct: string) => ({ agentMayChange: async () => false, flowRun: async () => ({ runId: 'r', flowId: 'film', callerProduct, status: 'running' }), cancelRun: async (id: string) => (stopped.push(id), true) }) as unknown as Partial<Desktop>;
    await expect(store({}, over('formlogic')).tools.flow_run_stop.run({ id: 'r' }, signal)).rejects.toThrow('The Agent may not change OAIY');
    expect(stopped).toEqual([]);
    // its own runs it may always stop
    await store({}, over('oaiy-app')).tools.flow_run_stop.run({ id: 'r' }, signal);
    expect(stopped).toEqual(['r']);
  });
});

describe('a run that outlasts the wait', () => {
  afterEach(() => vi.unstubAllGlobals());
  const answer = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

  /** A desktop whose run stays in `state`; a cancel answers `cancel`. The calls made to it. */
  const desktopWith = (state: string, cancel: () => Response) => {
    const seen: string[] = [];
    vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => {
      seen.push(`${init.method ?? 'GET'} ${new URL(url).pathname}`);
      if (url.endsWith('/cancel')) return cancel();
      if (init.method === 'POST') return answer(201, { runId: 'run_9', status: 'queued' });
      return answer(200, { runId: 'run_9', flowId: 'film', status: state });
    });
    return { desktop: new Desktop('http://127.0.0.1:17972', 'tok'), seen };
  };
  // (runFlow waits five seconds over what it is given for the run's own time limit to end it)
  const runOnce = (desktop: Desktop) => desktop.runFlow('film', {}, -4_970, undefined, 5);
  const said = (result: Record<string, unknown>) => flowBuilderTools(() => ({ runFlow: async () => result }) as unknown as Desktop).find((t) => t.spec.name === 'flow_run')!.run({ id: 'film' }, signal);

  it('still queued: is taken back, so it does not run later unseen, and the Agent is told it did not run', async () => {
    const { desktop, seen } = desktopWith('queued', () => answer(200, { runId: 'run_9', status: 'cancelled' }));
    const result = await runOnce(desktop);
    expect(seen.at(-1)).toBe('POST /api/bridge/runs/run_9/cancel');
    expect(result).toMatchObject({ status: 'queued', takenBack: true });
    await expect(said(result)).rejects.toThrow(/did not run.*will not start later/);
  });

  it('still queued and the desktop could not take it back: the Agent is told it may still start, and what stops it', async () => {
    const { desktop } = desktopWith('queued', () => answer(500, { error: 'busy' }));
    const result = await runOnce(desktop);
    expect(result.takenBack).toBeUndefined();
    expect(await said(result)).toMatch(/waiting to start \(run run_9\).*flow_run_status.*flow_run_stop/s);
  });

  it('started in the very moment it was to be taken back: the Agent is told it began and was asked to stop, not that it never ran', async () => {
    // (what the desktop answers for a run that is going: 202, `running`)
    const { desktop } = desktopWith('queued', () => answer(202, { runId: 'run_9', status: 'running', cancelRequested: true }));
    const result = await runOnce(desktop);
    expect(result.takenBack).toBeUndefined();
    const text = await said(result);
    expect(text).toMatch(/run_9.*asked to stop/s);
    expect(text).toContain('flow_run_status');
    expect(text).not.toMatch(/did not run|Run it again/);
  });

  it('already going: is left alone, and the Agent is told what follows it', async () => {
    const { desktop, seen } = desktopWith('running', () => answer(500, {}));
    const result = await runOnce(desktop);
    expect(seen.some((s) => s.endsWith('/cancel'))).toBe(false);
    expect(await said(result)).toMatch(/still running \(run run_9\).*flow_run_status/s);
  });

  it('the runs, the switch and an older desktop without one are asked for by their routes', async () => {
    const urls: string[] = [];
    let settings = answer(200, { agentMayChange: false });
    vi.stubGlobal('fetch', async (url: string) => {
      urls.push(url.replace('http://127.0.0.1:17972', ''));
      return url.includes('/control/') ? settings : answer(200, { runs: [{ runId: 'a' }], more: false });
    });
    const d = new Desktop('http://127.0.0.1:17972', 'tok');
    expect(await d.flowRuns({ flowId: 'film', states: ['failed', 'timed_out'], limit: 5 })).toEqual({ runs: [{ runId: 'a' }], more: false });
    await d.flowRuns({ limit: 20 });
    expect(await d.agentMayChange()).toBe(false);
    settings = answer(404, { error: 'not found' });
    expect(await d.agentMayChange()).toBe(true);
    settings = answer(403, { error: 'this token may not read that' });
    await expect(d.agentMayChange()).rejects.toThrow('this token may not read that');
    expect(urls.slice(0, 3)).toEqual(['/api/bridge/runs?status=failed%2Ctimed_out&limit=5&flowId=film', '/api/bridge/runs?status=all&limit=20', '/api/control/settings']);
  });
});
