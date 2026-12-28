/**
 * Flows whose answers were wrong while they reported success, each run on the real engine (ZIPP) and its answer
 * checked: the Memory node, a subflow's and a macro's outputs, branches and loops, the values a run is given.
 *
 * Found by running flows of every node type end to end (2026-10-18): each case is the smallest flow that showed it.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { runFlow } from '../src/engine';
import { unknownInputs } from '../src/flow-io';
import { DATA_DIR, confineAbsolute, desktopRouteAllowed, isSecretStore, localNetworkAllowed, namesStream, resolvePath } from '../src/node-host/context';
import { invoke } from '../src/node-host/core';
import type { Flow, WorkflowGraph } from 'oaiy-core';

let failed = 0;
let passed = 0;

function check(name: string, ok: boolean, detail?: string): void {
  if (ok) {
    passed++;
  } else {
    failed++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ''}`);
  }
}

type Node = WorkflowGraph['nodes'][number];
const node = (id: string, type: string, data: Record<string, unknown> = {}): Node =>
  ({ id, type, position: { x: 0, y: 0 }, data }) as Node;
const lb = (id: string, code: string, data: Record<string, unknown> = {}) => node(id, 'logic_block', { code, ...data });
const out = (id: string) => node(id, 'output', {});
const e = (source: string, target: string, sourceHandle?: string, targetHandle?: string) =>
  ({ id: `${source}-${target}-${sourceHandle ?? ''}-${targetHandle ?? ''}`, source, target, sourceHandle, targetHandle });
const graph = (nodes: Node[], edges: ReturnType<typeof e>[]) => ({ nodes, edges }) as WorkflowGraph;

async function answer(name: string, g: WorkflowGraph, opts: Parameters<typeof runFlow>[1] = {}): Promise<unknown> {
  const r = await runFlow(g, { timeoutMs: 60_000, ...opts });
  if (r.status !== 'completed') {
    check(`${name} completes`, false, `status=${r.status} error=${r.error ?? ''}`);
    return undefined;
  }
  return r.output;
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

async function main(): Promise<void> {
  // The Memory node: the builtin read the first argument as the list of all of them, so set("k1", v) kept "1" under "k".
  {
    const got = await answer('memory', graph(
      [lb('X', 'return "blue";'), node('MS', 'memory', { key: 'color', operation: 'set' }), lb('Y', 'return "other";'),
        node('MG', 'memory', { key: 'color', operation: 'get' }), out('O')],
      [e('X', 'MS'), e('MS', 'Y'), e('Y', 'MG'), e('MG', 'O')],
    ));
    check('a value the Memory node keeps is the one read back', got === 'blue', JSON.stringify(got));
  }

  // A subflow's answer is its Output node's value, not its whole context.
  {
    const child: Flow = {
      id: 'child', name: 'child', createdAt: '', updatedAt: '',
      graph: graph([node('in', 'input_text', { label: 'Text' }), node('t', 'template', { template: 'sub({{input}})' }), out('o')],
        [e('in', 't', 'text', 'input'), e('t', 'o', 'result', 'result')]),
    };
    const got = await answer('subflow', graph(
      [lb('X', 'return "hi";'), node('SF', 'subflow', { flowId: 'child' }), out('O')],
      [e('X', 'SF', undefined, 'input'), e('SF', 'O', 'default')],
    ), { availableFlows: [child] });
    check("a subflow gives its Output node's value", got === 'sub(hi)', JSON.stringify(got));
  }

  // A macro's output handles are each one output, under either spelling of the node's fields.
  {
    const macro: Flow = {
      id: 'mac', name: 'mac', isMacro: true, createdAt: '', updatedAt: '',
      graph: graph([node('mi', 'macro_input', { name: 'x' }), lb('a', 'return input + "!";'), lb('b', 'return input + "?";'),
        node('moa', 'macro_output', { name: 'a' }), node('mob', 'macro_output', { name: 'b' })],
        [e('mi', 'a'), e('mi', 'b'), e('a', 'moa', undefined, 'value'), e('b', 'mob', undefined, 'value')]),
    } as Flow;
    const fields = [{ _macroWorkflowId: 'mac', _macroInputs: [{ id: 'in_x', name: 'x' }], _macroOutputs: [{ id: 'out_a', name: 'a' }, { id: 'out_b', name: 'b' }] },
      { macroId: 'mac', macroInputs: [{ id: 'in_x', name: 'x' }], macroOutputs: [{ id: 'out_a', name: 'a' }, { id: 'out_b', name: 'b' }] }];
    for (const data of fields) {
      const got = await answer('macro', graph(
        [lb('X', 'return "hi";'), node('M', 'macro', data), lb('P', 'return { a: a, b: b };', { inputNames: ['a', 'b'] }), out('O')],
        [e('X', 'M', undefined, 'in_x'), e('M', 'P', 'out_a', 'input'), e('M', 'P', 'out_b', 'input2'), e('P', 'O')],
      ), { availableFlows: [macro] });
      check(`a macro's outputs are each its own (${Object.keys(data)[0]})`, same(got, { a: 'hi!', b: 'hi?' }), JSON.stringify(got));
    }
  }

  // A node on a branch runs only when the branch is taken, whatever else is wired to it; two branches still merge.
  {
    const cond = node('C', 'condition', { operator: 'equals', compareValue: 'yes' });
    const got = await answer('gate', graph(
      [lb('X', 'return "no";'), cond, lb('K', 'return "data";'), lb('T', 'return "ran";', { inputNames: ['v', 'k'] }), out('O')],
      [e('X', 'C', undefined, 'input'), e('C', 'T', 'true', 'input'), e('K', 'T', undefined, 'input2'), e('T', 'O')],
    ));
    check('a branch not taken does not run its node, an unconditional input beside it or not', got === undefined, JSON.stringify(got));
    const merged = await answer('merge', graph(
      [lb('X', 'return "no";'), cond, lb('T', 'return "yes path";'), lb('F', 'return "no path";'),
        lb('M', 'return yes ?? no;', { inputNames: ['yes', 'no'] }), out('O')],
      [e('X', 'C', undefined, 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'), e('T', 'M', undefined, 'input'), e('F', 'M', undefined, 'input2'), e('M', 'O')],
    ));
    check('two branches into two inputs of one node still merge', merged === 'no path', JSON.stringify(merged));
  }

  // In a loop, an iteration whose branch is not taken gives nothing, not the last iteration's value.
  {
    const got = await answer('loop branches', graph(
      [lb('L', 'return [3, 1, 4, 2];'), node('S', 'loop_start', { loopMode: 'foreach' }), node('C', 'condition', { operator: 'greater', compareValue: '2' }),
        lb('T', 'return "big" + input;'), lb('F', 'return "small" + input;'), lb('M', 'return big ?? small;', { inputNames: ['big', 'small'] }),
        node('E', 'loop_end'), out('O')],
      [e('L', 'S', undefined, 'array'), e('S', 'C', 'item', 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'),
        e('T', 'M', undefined, 'input'), e('F', 'M', undefined, 'input2'), e('M', 'E', undefined, 'input'), e('E', 'O')],
    ));
    check('each iteration takes its own branch', same(got, ['big3', 'small1', 'big4', 'small2']), JSON.stringify(got));
  }

  // Loops: a side branch of the body runs each iteration; two loops in any node order; what a loop is given.
  {
    const side = await answer('side branch', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 3 }), lb('A', 'return input * 10;'), lb('F', 'return "side" + input;'), node('E', 'loop_end'), out('O')],
      [e('S', 'A'), e('S', 'E', 'loop', 'loop'), e('A', 'E', undefined, 'input'), e('A', 'F'), e('E', 'O')],
    ));
    check('a loop body with a side branch runs', same(side, [10, 20, 30]), JSON.stringify(side));
    const S = (id: string) => node(id, 'loop_start', { loopMode: 'count', iterations: 2 });
    const two = await answer('two loops', graph(
      [S('S1'), S('S2'), lb('A1', 'return "a" + input;'), lb('A2', 'return "b" + input;'), node('E1', 'loop_end'), node('E2', 'loop_end'),
        lb('J', 'return [x, y];', { inputNames: ['x', 'y'] }), out('O')],
      [e('S1', 'A1'), e('A1', 'E1', undefined, 'input'), e('S2', 'A2'), e('A2', 'E2', undefined, 'input'), e('E1', 'J', undefined, 'input'), e('E2', 'J', undefined, 'input2'), e('J', 'O')],
    ));
    check('two loops whose nodes interleave both run', same(two, [['a1', 'a2'], ['b1', 'b2']]), JSON.stringify(two));
    const over = (value: string) => graph(
      [lb('L', `return ${value};`), node('S', 'loop_start', { loopMode: 'foreach' }), lb('A', 'return input;'), node('E', 'loop_end'), out('O')],
      [e('L', 'S', undefined, 'array'), e('S', 'A'), e('A', 'E', undefined, 'input'), e('E', 'O')],
    );
    check('a loop over nothing runs no iteration', same(await answer('foreach null', over('null')), []));
    check('a loop over one object runs once, on it', same(await answer('foreach object', over('{ a: 1 }')), [{ a: 1 }]));
    const zero = await answer('count 0', graph(
      [lb('N', 'return 0;'), node('S', 'loop_start', { loopMode: 'count', iterations: 3 }), lb('A', 'return input;'), node('E', 'loop_end'), out('O')],
      [e('N', 'S', undefined, 'count'), e('S', 'A'), e('A', 'E', undefined, 'input'), e('E', 'O')],
    ));
    check('a count of 0 runs no iteration', same(zero, []), JSON.stringify(zero));
    const gated = await answer('gated loop', graph(
      [lb('X', 'return "no";'), node('C', 'condition', { operator: 'equals', compareValue: 'yes' }), lb('L', 'return [1, 2];'),
        node('S', 'loop_start', { loopMode: 'foreach' }), lb('A', 'return input;'), node('E', 'loop_end'), lb('Z', 'return "fallback";'), out('O')],
      [e('X', 'C', undefined, 'input'), e('C', 'S', 'true', 'array'), e('S', 'A'), e('A', 'E', undefined, 'input'), e('C', 'Z', 'false'), e('E', 'O'), e('Z', 'O')],
    ));
    check('a loop on a branch not taken does not run', gated === 'fallback', JSON.stringify(gated));
  }

  // What follows a loop runs when the loop did, whichever branch its last item took: the gate of a node after the loop
  // was the condition in its body, so the flow's Output was skipped when the last item went the other way.
  {
    const over = (items: unknown[], opts: { loopEdge?: boolean; straight?: boolean } = {}) => graph(
      [lb('L', `return ${JSON.stringify(items)};`), node('S', 'loop_start', { loopMode: 'foreach' }),
        node('C', 'condition', { operator: 'contains', compareValue: 'apple' }), lb('A', 'return input + "!";'),
        node('E', 'loop_end'), lb('Z', 'return "after: " + JSON.stringify(input);'), out('O')],
      [e('L', 'S', undefined, 'array'), e('S', 'C', 'item', 'input'),
        ...(opts.straight ? [e('C', 'E', 'true', 'input')] : [e('C', 'A', 'true'), e('A', 'E', undefined, 'input')]),
        ...(opts.loopEdge ? [e('S', 'E', 'loop', 'loop')] : []), e('E', 'Z', 'results', 'input'), e('Z', 'O')],
    );
    for (const loopEdge of [false, true]) {
      const drawn = loopEdge ? ', its loop link drawn' : '';
      check(`the steps after a loop run, its first item on the other branch${drawn}`, same(await answer('first', over(['kiwi', 'apple', 'apple'], { loopEdge })), 'after: [null,"apple!","apple!"]'));
      check(`the steps after a loop run, its middle item on the other branch${drawn}`, same(await answer('middle', over(['apple', 'kiwi', 'apple'], { loopEdge })), 'after: ["apple!",null,"apple!"]'));
      const last = await answer('last', over(['apple', 'kiwi'], { loopEdge }));
      check(`the steps after a loop run, its last item on the other branch${drawn}`, last === 'after: ["apple!",null]', JSON.stringify(last));
      const none = await answer('none', over(['kiwi', 'fig'], { loopEdge }));
      check(`the steps after a loop run, no item on the branch${drawn}`, none === 'after: [null,null]', JSON.stringify(none));
      const empty = await answer('empty', over([], { loopEdge }));
      check(`the steps after a loop over an empty list run${drawn}`, empty === 'after: []', JSON.stringify(empty));
      const straight = await answer('straight', over(['apple', 'kiwi'], { loopEdge, straight: true }));
      check(`the steps after a loop run, its condition wired straight to its end${drawn}`, straight === 'after: ["apple",null]', JSON.stringify(straight));
    }
    // A second loop over the first one's results, and one on a branch: the outer condition still decides.
    const chained = await answer('chained loops', graph(
      [lb('L', 'return ["apple", "kiwi"];'), node('S1', 'loop_start', { loopMode: 'foreach' }), node('C1', 'condition', { operator: 'contains', compareValue: 'apple' }),
        lb('A1', 'return input + "!";'), node('E1', 'loop_end'), node('S2', 'loop_start', { loopMode: 'foreach' }), lb('A2', 'return "<" + input + ">";'), node('E2', 'loop_end'), out('O')],
      [e('L', 'S1', undefined, 'array'), e('S1', 'C1', 'item', 'input'), e('C1', 'A1', 'true'), e('A1', 'E1', undefined, 'input'),
        e('E1', 'S2', 'results', 'array'), e('S2', 'A2', 'item'), e('A2', 'E2', undefined, 'input'), e('E2', 'O')],
    ));
    check("a loop over another loop's results runs, the first one's last item on the other branch", same(chained, ['<apple!>', '<null>']), JSON.stringify(chained));
    for (const said of ['yes', 'no']) {
      const gated = await answer(`loop on a branch (${said})`, graph(
        [lb('X', `return "${said}";`), node('C', 'condition', { operator: 'equals', compareValue: 'yes' }), node('S', 'loop_start', { loopMode: 'count', iterations: 2 }),
          node('D', 'condition', { operator: 'equals', compareValue: 1 }), lb('A', 'return "one";'), node('E', 'loop_end'),
          lb('Y', 'return "the loop ran: " + JSON.stringify(input);'), lb('N', 'return "no loop";'), out('O')],
        [e('X', 'C', undefined, 'input'), e('C', 'S', 'true', 'array'), e('S', 'D', 'item', 'input'), e('D', 'A', 'true'), e('A', 'E', undefined, 'input'),
          e('E', 'Y', 'results', 'input'), e('C', 'N', 'false'), e('Y', 'O'), e('N', 'O')],
      ));
      check(`what follows a loop on a branch runs only when the branch is taken (${said})`, gated === (said === 'yes' ? 'the loop ran: ["one",null]' : 'no loop'), JSON.stringify(gated));
    }
    // A loop in a loop is refused by name, before anything runs, not run wrongly.
    const nested = await runFlow(graph(
      [node('S1', 'loop_start', { loopMode: 'count', iterations: 2 }), node('S2', 'loop_start', { loopMode: 'count', iterations: 2 }), lb('A', 'return input;'), node('E2', 'loop_end'), node('E1', 'loop_end'), out('O')],
      [e('S1', 'S2', 'item', 'count'), e('S1', 'E1', 'loop', 'loop'), e('S2', 'A'), e('S2', 'E2', 'loop', 'loop'), e('A', 'E2', undefined, 'input'), e('E2', 'E1', 'results', 'input'), e('E1', 'O')],
    ), { timeoutMs: 60_000 });
    check('a loop inside a loop is refused, saying what to do', nested.status === 'failed' && /Nested loops are not supported/.test(nested.error ?? '') && /Subflow step/.test(nested.error ?? ''), `${nested.status} ${nested.error}`);
    // (what it says to do works)
    const inner: Flow = {
      id: 'inner', name: 'inner', createdAt: '', updatedAt: '',
      graph: graph([node('I', 'input_text', { label: 'Row' }), node('S', 'loop_start', { loopMode: 'count', iterations: 2 }), node('T', 'template', { template: '{{input}}{{input2}}' }), node('E', 'loop_end'), out('o')],
        [e('I', 'T', 'text', 'input'), e('S', 'T', 'item', 'input2'), e('S', 'E', 'loop', 'loop'), e('T', 'E', 'result', 'input'), e('E', 'o', 'results', 'result')]),
    };
    const byFlow = await answer('a loop in a subflow in a loop', graph(
      [lb('L', 'return ["a", "b"];'), node('S', 'loop_start', { loopMode: 'foreach' }), node('SF', 'subflow', { flowId: 'inner', inputMappings: [{ handleId: 'input_0', targetNodeId: 'I' }] }), node('E', 'loop_end'), out('O')],
      [e('L', 'S', 'output', 'array'), e('S', 'SF', 'item', 'input_0'), e('S', 'E', 'loop', 'loop'), e('SF', 'E', 'output', 'input'), e('E', 'O', 'results', 'result')],
    ), { availableFlows: [inner] });
    check('and its inner loop runs in a flow of its own', same(byFlow, [['a1', 'a2'], ['b1', 'b2']]), JSON.stringify(byFlow));
  }

  // Branches that meet at a loop's own inputs: each gives its value there, as anywhere else.
  {
    const sorted = (items: unknown[]) => graph(
      [lb('L', `return ${JSON.stringify(items)};`), node('S', 'loop_start', { loopMode: 'foreach' }), node('C', 'condition', { operator: 'greater', compareValue: '2' }),
        lb('T', 'return "big" + input;'), lb('F', 'return "small" + input;'), node('E', 'loop_end'), out('O')],
      [e('L', 'S', undefined, 'array'), e('S', 'C', 'item', 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'), e('T', 'E', undefined, 'input'), e('F', 'E', undefined, 'input'), e('E', 'O')],
    );
    const met = await answer('branches at loop end', sorted([3, 1, 4, 2]));
    check("two branches wired to a loop's end both give their results", same(met, ['big3', 'small1', 'big4', 'small2']), JSON.stringify(met));
    check('and over an empty list there are none', same(await answer('branches at loop end, empty', sorted([])), []));
    for (const [said, want] of [['yes', ['got1', 'got2']], ['no', ['got7', 'got8', 'got9']]] as const) {
      const chosen = await answer(`branches at loop start (${said})`, graph(
        [lb('X', `return "${said}";`), node('C', 'condition', { operator: 'equals', compareValue: 'yes' }), lb('T', 'return [1, 2];'), lb('F', 'return [7, 8, 9];'),
          node('S', 'loop_start', { loopMode: 'foreach' }), lb('A', 'return "got" + input;'), node('E', 'loop_end'), out('O')],
        [e('X', 'C', undefined, 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'), e('T', 'S', undefined, 'array'), e('F', 'S', undefined, 'array'), e('S', 'A', 'item'), e('A', 'E', undefined, 'input'), e('E', 'O')],
      ));
      check(`a loop goes over the list of the branch that was taken (${said})`, same(chosen, want), JSON.stringify(chosen));
      const counted = await answer(`branches at loop count (${said})`, graph(
        [lb('X', `return "${said}";`), node('C', 'condition', { operator: 'equals', compareValue: 'yes' }), lb('T', 'return 2;'), lb('F', 'return 3;'),
          node('S', 'loop_start', { loopMode: 'count', iterations: 5 }), lb('A', 'return "got" + input;'), node('E', 'loop_end'), out('O')],
        [e('X', 'C', undefined, 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'), e('T', 'S', undefined, 'count'), e('F', 'S', undefined, 'count'), e('S', 'A', 'item'), e('A', 'E', undefined, 'input'), e('E', 'O')],
      ));
      check(`a loop counts to the number of the branch that was taken (${said})`, same(counted, said === 'yes' ? ['got1', 'got2'] : ['got1', 'got2', 'got3']), JSON.stringify(counted));
    }
    // (what stops it, from two branches: "go" on the first two, "halt" on the third)
    const stopped = await answer('branches at stop', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 6 }), node('C', 'condition', { operator: 'less', compareValue: '3' }), lb('T', 'return "go";'), lb('F', 'return "halt";'),
        lb('R', 'return input;'), node('E', 'loop_end', { stopCondition: 'equals', stopValue: 'halt' }), out('O')],
      [e('S', 'C', 'item', 'input'), e('C', 'T', 'true'), e('C', 'F', 'false'), e('S', 'R', 'item'), e('R', 'E', undefined, 'input'), e('T', 'E', undefined, 'stop'), e('F', 'E', undefined, 'stop'), e('E', 'O')],
    ));
    check("two branches wired to a loop's stop are both read", same(stopped, [1, 2, 3]), JSON.stringify(stopped));
  }

  // A loop given a list and no mode goes over the list; one with a mode keeps it.
  {
    const listed = (data: Record<string, unknown>, handle?: string) => graph(
      [lb('L', 'return ["a", "b", "c", "d", "e"];'), node('S', 'loop_start', data), lb('A', 'return "got " + input;'), node('E', 'loop_end'), out('O')],
      [e('L', 'S', undefined, handle), e('S', 'A', 'item'), e('A', 'E', undefined, 'input'), e('E', 'O')],
    );
    const items = ['got a', 'got b', 'got c', 'got d', 'got e'];
    const none = await answer('list, no mode', listed({}, 'array'));
    check('a list wired into a loop with no mode is what it goes over', same(none, items), JSON.stringify(none));
    check('a loop set to count still counts, a list wired in or not', same(await answer('list, count', listed({ loopMode: 'count', iterations: 2 }, 'array')), ['got 1', 'got 2']));
    const unnamed = await answer('list on no named input', listed({ loopMode: 'foreach' }));
    check('a For Each loop takes a list wired to no named input', same(unnamed, items), JSON.stringify(unnamed));
  }

  // A loop's history is the loop's: its size does not stop the flow, and the Memory kept under "history" is the person's.
  {
    const big = await answer('large results', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 4 }), lb('A', 'return String(input).repeat(200000);'), node('E', 'loop_end'), lb('Z', 'return input.map((s) => s.length);'), out('O')],
      [e('S', 'A', 'item'), e('A', 'E', undefined, 'input'), e('E', 'Z', 'results', 'input'), e('Z', 'O')],
    ));
    check('a loop whose results are 800,000 characters completes', same(big, [200000, 200000, 200000, 200000]), JSON.stringify(big)?.slice(0, 200));
    const pictures = await answer('pictures in the history', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 3 }), lb('A', 'return { n: input, picture: "data:image/png;base64," + "iVBOR".repeat(200000) };'),
        node('T', 'template', { template: '{{history}}' }), node('E', 'loop_end'), lb('Z', 'return input[2];'), out('O')],
      [e('S', 'A', 'item'), e('S', 'T', 'item', 'input'), e('T', 'E', 'result', 'input'), e('A', 'Y'), e('E', 'Z', 'results', 'input'), e('Z', 'O')].filter((x) => x.target !== 'Y'),
    ));
    check('a loop with pictures in it completes', typeof pictures === 'string', JSON.stringify(pictures)?.slice(0, 200));
    const seen = await answer('history of pictures', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 2 }), node('T', 'template', { template: '{{history}}' }),
        lb('A', 'return { n: input, picture: "data:image/png;base64," + "iVBOR".repeat(200000), before: input2 };', { inputCount: 2 }),
        node('E', 'loop_end'), lb('Z', 'return input[1].before;'), out('O')],
      [e('S', 'T', 'item', 'input'), e('S', 'A', 'item'), e('T', 'A', 'result', 'input2'), e('A', 'E', undefined, 'input'), e('E', 'Z', 'results', 'input'), e('Z', 'O')],
    ));
    // (and a large one: a photo's 4 million letters were too many for the pattern that shortens it, which ended the run)
    const large = await answer('a large picture in the history', graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 2 }), node('T', 'template', { template: '{{history}}' }),
        lb('P', 'const p = "data:image/jpeg;base64," + "/9j/4AAQ".repeat(1000000); return {pictures: [p, "data:image/png;base64,AA=="], words: "at data:text/plain;base64, and ;base64,AAAA", before: input};'),
        node('E', 'loop_end'), lb('Z', 'return input[1].before;'), out('O')],
      [e('S', 'T'), e('T', 'P'), e('P', 'E'), e('E', 'Z', 'results'), e('Z', 'O')],
    ));
    check('{{history}} names a picture of 8 million letters, and leaves words about one as they are', large === 'Step 1: {"pictures":["data:image/jpeg;base64,(8000023 characters)","data:image/png;base64,(26 characters)"],"words":"at data:text/plain;base64, and ;base64,AAAA","before":"(no previous actions)"}', JSON.stringify(large)?.slice(0, 400));
    check('{{history}} names a picture by its kind and length, not its bytes', seen === 'Step 1: {"n":1,"picture":"data:image/png;base64,(1000022 characters)","before":"(no previous actions)"}', JSON.stringify(seen)?.slice(0, 300));
    const kept = (key: string) => answer(`memory ${key}`, graph(
      [node('S', 'loop_start', { loopMode: 'count', iterations: 2 }), lb('A', 'return "draft" + input;'), node('E', 'loop_end'),
        lb('V', 'return "mine";'), node('M', 'memory', { key, operation: 'append' }), node('C', 'memory', { key, operation: 'clear' }), lb('Z', 'return input;', { inputCount: 2 }), out('O')],
      [e('S', 'A', 'item'), e('A', 'E', undefined, 'input'), e('E', 'V', 'results', 'input'), e('V', 'M', undefined, 'value'), e('M', 'C', 'value', 'value'), e('C', 'Z', 'value', 'input'), e('Z', 'O')],
    ), { flowId: `flow-nodes-memory-${key}` });
    const history = await kept('history');
    check("a Memory named 'history' beside a loop holds only what the flow kept there", same(history, ['mine']), JSON.stringify(history));
    check("as one named 'chat' does", same(await kept('chat'), ['mine']));
  }

  // Values as they are: no unboxing by key name, an awaited promise's value, an awaiting block's early return.
  {
    const boxed = await answer('boxed', graph([lb('A', 'return { text: "hello", lang: "en" };'), out('O')], [e('A', 'O')]));
    check('an object with a `text` key is kept whole', same(boxed, { text: 'hello', lang: 'en' }), JSON.stringify(boxed));
    const awaited = await answer('await', graph([lb('A', 'let v = await Promise.resolve(42); return "v=" + v;'), out('O')], [e('A', 'O')]));
    check('await gives a promise its value', awaited === 'v=42', JSON.stringify(awaited));
    const early = await answer('early return', graph(
      [lb('A', 'const x = await Promise.resolve(""); if (!x) return "empty; said"; return "full";'), out('O')], [e('A', 'O')],
    ));
    check("an awaiting block's return under an if returns only when the if holds", early === 'empty; said', JSON.stringify(early));
    const inLoop = await answer('return in a loop', graph(
      [lb('A', 'await Promise.resolve(0); for (const n of [1, 2, 3]) { if (n === 2) return "found " + n; } return "none";'), out('O')], [e('A', 'O')],
    ));
    check("an awaiting block's return inside a loop leaves the block", inLoop === 'found 2', JSON.stringify(inLoop));
  }

  // A run's inputs are the inputs: not the flow's answer, nor a step's value.
  {
    const g = graph([node('I', 'input_text', { label: 'Name', value: 'x' }), node('T', 'template', { template: 'hi {{input}}' }), out('O')],
      [e('I', 'T', 'text', 'input'), e('T', 'O', 'result', 'result')]);
    const r = await runFlow(g, { timeoutMs: 60_000, inputs: { Name: 'Ann', __output__: 'forged', T: 'forged' } });
    check("an input named __output__ does not set the flow's answer", r.output === 'hi Ann', JSON.stringify(r.output));
  }

  // An input with no label answers to its kind's ("Input", "File"), as its card shows it, but not where another input is
  // called that: both took the one value.
  for (const [type, handle, name, field] of [['input_text', 'text', 'Input', 'value'], ['input_file', 'content', 'File', 'fileContent']] as const) {
    const two = (label?: string) => answer(`two of ${type}`, graph(
      [node('A', type, label === undefined ? { [field]: 'a' } : { label, [field]: 'a' }), node('B', type, { [field]: 'b' }), lb('J', 'return [input, input2];', { inputCount: 2 }), out('O')],
      [e('A', 'J', handle, 'input'), e('B', 'J', handle, 'input2'), e('J', 'O')],
    ), { inputs: { [name]: 'given' } });
    check(`a value given for the ${name} of that name goes to it alone`, same(await two(name), ['given', 'b']), JSON.stringify(await two(name)));
    check(`and to one with no label where none has it`, same(await two('Other'), ['a', 'given']), JSON.stringify(await two('Other')));
    // (the Desktop lists an input with no label by its node's id, and that name is one input's too)
    const byId = await answer(`${type} with the id ${name}`, graph(
      [node(name, type, { label: 'Other', [field]: 'a' }), node('B', type, { [field]: 'b' }), lb('J', 'return [input, input2];', { inputCount: 2 }), out('O')],
      [e(name, 'J', handle, 'input'), e('B', 'J', handle, 'input2'), e('J', 'O')],
    ), { inputs: { [name]: 'given' } });
    check(`and to the one whose node is ${name} alone`, same(byId, ['given', 'b']), JSON.stringify(byId));
  }

  // A label with a space typed after it is given as it is listed (the Desktop's list of inputs, and the CLI's), or without.
  for (const [type, handle, field] of [['input_text', 'text', 'value'], ['input_file', 'content', 'fileContent'], ['input_audio', 'audio', 'filePath']] as const) {
    const g = graph([node('A', type, { label: 'My "Topic" ', [field]: 'saved' }), out('O')], [e('A', 'O', handle, 'result')]);
    for (const name of ['My "Topic" ', 'My "Topic"']) {
      const r = await answer(`${type} by ${name}`, g, { inputs: { [name]: 'given' } });
      check(`${type} takes the value given for ${JSON.stringify(name)}`, r === 'given' && unknownInputs(g, { [name]: 'x' }).length === 0, JSON.stringify(r));
    }
  }

  {
    const bare = graph([node('A', 'input_text', { value: 'a' }), out('O')], [e('A', 'O', 'text', 'result')]);
    check('the CLI does not say an input is unused that the run reads by its kind', same(unknownInputs(bare, { Input: 'x', Inptu: 'y' }), ['Inptu']), JSON.stringify(unknownInputs(bare, { Input: 'x', Inptu: 'y' })));
  }

  // File Read outside a loop, and a file input given a value by the run.
  {
    // (a real path that no virtual root names: on Linux the temporary folder is /tmp, which a flow's path takes as
    // OAIY's own tmp folder (resolvePath), so the file is put in the home folder there)
    const base = path.resolve(os.tmpdir()).replace(/\\/g, '/');
    const virtual = ['/tmp', '/oaiy', '/downloads'].some((root) => base === root || base.startsWith(`${root}/`));
    const dir = fs.mkdtempSync(path.join(virtual ? os.homedir() : os.tmpdir(), 'oaiy-flow-nodes-'));
    const file = path.join(dir, 'notes.txt');
    fs.writeFileSync(file, 'notes ✓');
    try {
      const read = await answer('file read', graph([node('P', 'input_text', { label: 'Path', value: file }), node('R', 'file_read', { readAs: 'text' }), out('O')],
        [e('P', 'R', 'text', 'path'), e('R', 'O', 'content', 'result')]));
      check('File Read gives the file', read === 'notes ✓', JSON.stringify(read));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
    const given = await runFlow(graph([node('F', 'input_file', { label: 'File', fileContent: 'saved' }), out('O')], [e('F', 'O', 'content', 'result')]),
      { timeoutMs: 60_000, inputs: { File: 'given' } });
    check('a file input takes the content a run gives it', given.output === 'given', JSON.stringify(given.output));
  }

  // Files on this computer: what a flow lists, writes, and is given the path of.
  {
    const base = path.resolve(os.tmpdir()).replace(/\\/g, '/');
    const virtual = ['/tmp', '/oaiy', '/downloads'].some((root) => base === root || base.startsWith(`${root}/`));
    const dir = fs.mkdtempSync(path.join(virtual ? os.homedir() : os.tmpdir(), 'oaiy-flow-files-'));
    const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64');
    const picture = `data:image/png;base64,${png.toString('base64')}`;
    fs.mkdirSync(path.join(dir, 'in', 'sub'), { recursive: true });
    fs.writeFileSync(path.join(dir, 'in', 'one.txt'), 'first');
    fs.writeFileSync(path.join(dir, 'in', 'two.TXT'), 'second');
    fs.writeFileSync(path.join(dir, 'in', 'photo.png'), png);
    fs.writeFileSync(path.join(dir, 'in', 'sub', 'three.txt'), 'third');
    try {
      // Folder Input -> Loop -> File Read: the files its pattern fits, no sub-folder among them.
      const listing = (data: Record<string, unknown>) => graph(
        [node('D', 'input_folder', { path: path.join(dir, 'in'), ...data }), node('S', 'loop_start', { loopMode: 'foreach' }), node('R', 'file_read', { readAs: 'text' }), node('E', 'loop_end'), out('O')],
        [e('D', 'S', 'files', 'array'), e('S', 'R', 'item', 'path'), e('R', 'E', 'content', 'input'), e('E', 'O', 'results', 'result')],
      );
      const flat = await answer('folder', listing({ recursive: false, includePatterns: '*.txt' }));
      check('Folder Input gives the files its patterns fit', same(flat, ['first', 'second']), JSON.stringify(flat));
      const deep = await answer('folder, recursive', listing({ recursive: true, includePatterns: '*.txt' }));
      check('and those in its sub-folders when Recursive is on', same(deep, ['first', 'second', 'third']), JSON.stringify(deep));
      const some = await answer('folder, most', listing({ recursive: true, includePatterns: '*.txt', maxFiles: 1 }));
      check('and no more than Max Files', same(some, ['first']), JSON.stringify(some));

      // File Write as it is added: text is text, a picture is a picture, and neither has to be said.
      const target = path.join(dir, 'out.bin');
      const written = async (name: string, code: string, data: Record<string, unknown> = {}) => {
        fs.rmSync(target, { force: true });
        await answer(name, graph([lb('X', code), node('W', 'file_write', { targetPath: dir, filenamePattern: 'out.bin', ...data }), out('O')],
          [e('X', 'W', undefined, 'content'), e('W', 'O', 'path', 'result')]));
        return fs.existsSync(target) ? fs.readFileSync(target) : Buffer.from('(no file)');
      };
      const prose = 'Meeting notes: Sam said hello, and the café opens at 9.';
      for (const [how, data] of [['with no type', {}], ['on Auto', { contentType: 'auto' }], ['on Text', { contentType: 'text' }], ['saved as Base64', { contentType: 'base64' }]] as const) {
        const got = (await written(`file write, text ${how}`, `return ${JSON.stringify(prose)};`, data)).toString('utf-8');
        check(`File Write ${how} writes text as text`, got === prose, JSON.stringify(got));
        const kept = (await written(`file write, a list ${how}`, 'return [{ name: "Ann" }, 2];', data)).toString('utf-8');
        check(`File Write ${how} writes a list as JSON`, kept.replace(/\s/g, '') === '[{"name":"Ann"},2]', JSON.stringify(kept));
      }
      for (const [how, data] of [['with no type', {}], ['on Auto', { contentType: 'auto' }], ['on Base64', { contentType: 'base64' }]] as const) {
        check(`File Write ${how} writes a picture as its bytes`, png.equals(await written(`file write, picture ${how}`, `return ${JSON.stringify(picture)};`, data)));
      }
      check('File Write on Base64 writes base64 as its bytes', png.equals(await written('file write, base64', `return ${JSON.stringify(png.toString('base64'))};`, { contentType: 'base64' })));
      check('File Write on Auto writes a data URL in plain letters as what it says', (await written('file write, plain data URL', 'return "data:text/csv;charset=utf-8,a%2Cb%0A1%2C2";', { contentType: 'auto' })).toString('utf-8') === 'a,b\n1,2');
      const about = `${picture} is how a picture is written in a page.`;
      check('File Write on Auto writes text that begins with a data URL as text', (await written('file write, about a data URL', `return ${JSON.stringify(about)};`)).toString('utf-8') === about);

      // A File Input given a path is given the file, as when the path is the step's own setting.
      const input = (value: unknown, opts: Parameters<typeof runFlow>[1] = {}) => runFlow(
        graph([node('F', 'input_file', { label: 'Document' }), node('T', 'template', { template: '{{input}}' }), out('O')], [e('F', 'T', 'content', 'input'), e('T', 'O', 'result', 'result')]),
        { timeoutMs: 60_000, inputs: { Document: value }, ...opts },
      );
      const one = path.join(dir, 'in', 'one.txt');
      for (const [how, given, want] of [
        ['the path of a text file', one, 'first'],
        ['a path with forward slashes', one.replace(/\\/g, '/'), 'first'],
        ['a path with spaces round it', ` ${one}\n`, 'first'],
        ['a path in quotes, as Windows copies one', `"${one}"`, 'first'],
        ['the path of a picture', path.join(dir, 'in', 'photo.png'), picture],
        ['text', 'Dear team, see C:\\notes.txt', 'Dear team, see C:\\notes.txt'],
        ['text of several lines that begins with a path', `${one}\nis the file`, `${one}\nis the file`],
        ['a word after a slash', '/help', '/help'],
        ['a word after a slash that is a folder on Linux', '/home', '/home'],
        ['a picture', picture, picture],
        ['an address', 'https://127.0.0.1/a.txt', 'https://127.0.0.1/a.txt'],
      ] as const) {
        const r = await input(given);
        check(`a file input given ${how} gives what it stands for`, r.status === 'completed' && r.output === want, `${r.status} ${r.error ?? ''} ${JSON.stringify(r.output)?.slice(0, 120)}`);
      }
      // (a recording is neither text nor a picture, and the steps that take one take its path: its bytes, read as text,
      // went to them as the name of a file)
      const recording = path.join(dir, 'in', 'talk.wav');
      fs.writeFileSync(recording, Buffer.concat([Buffer.from('RIFF'), Buffer.from([36, 125, 0, 0]), Buffer.from('WAVEfmt '), Buffer.from([16, 0, 0, 0, 1, 0, 1, 0])]));
      const heard = await input(recording);
      check('a file input given the path of a recording passes the path on', heard.status === 'completed' && heard.output === recording, `${heard.status} ${heard.error ?? ''} ${JSON.stringify(heard.output)}`);
      const missing = await input(path.join(dir, 'in', 'not-there.txt'));
      check('a file input given the path of no file fails, naming it', missing.status === 'failed' && (missing.error ?? '').includes('not-there.txt') && /could not (be )?read/.test(missing.error ?? ''), `${missing.status} ${missing.error} ${JSON.stringify(missing.output)}`);
      const folder = await input(path.join(dir, 'in'));
      check('nor is a folder passed on as text', folder.status === 'failed', `${folder.status} ${JSON.stringify(folder.output)}`);

      // (text that only begins as a path does is the text it is)
      for (const words of ['C:\\ is the drive', 'D:/ lol', '/usr is a folder', '\\d+ matches digits', '/* a comment */']) {
        const r = await input(words);
        check(`a file input given ${JSON.stringify(words)} takes it as text`, r.status === 'completed' && r.output === words, `${r.status} ${r.error ?? ''} ${JSON.stringify(r.output)}`);
      }
      // (a package's flow reads a file only with the permission to, and takes text of any kind without it: the step was
      // refused outright, whatever the text, when it began with a slash)
      const packaged = (value: unknown, ...grantedPermissions: string[]) => runFlow(
        graph([node('F', 'input_file', { label: 'Document' }), out('O')], [e('F', 'O', 'content', 'result')]),
        { inputs: { Document: value }, packageContext: { packageId: 'pkg', grantedPermissions }, timeoutMs: 60_000 },
      );
      for (const words of ['/* a comment */', '/help', '\\d+']) {
        const r = await packaged(words);
        check(`a package's file input given ${words} takes it as text`, r.status === 'completed' && r.output === words, `${r.status} ${r.error ?? ''}`);
      }
      const barred = await packaged(one);
      check("a package's file input given a path reads nothing without the permission", barred.status === 'failed' && /filesystem:read/.test(barred.error ?? ''), `${barred.status} ${barred.error} ${JSON.stringify(barred.output)}`);
      check('and the file with it', (await packaged(one, 'filesystem:read')).output === 'first');

      // (only what the run was given: a value a step made, a page's words or a model's, names no file to read)
      const reader: Flow = {
        id: 'reader', name: 'reader', createdAt: '', updatedAt: '',
        graph: graph([node('F', 'input_file', { label: 'Document' }), out('o')], [e('F', 'o', 'content', 'result')]),
      };
      const passed = await answer('a path passed to a subflow', graph(
        [lb('X', `return ${JSON.stringify(one)};`), node('SF', 'subflow', { flowId: 'reader', inputMappings: [{ handleId: 'input_0', targetNodeId: 'F' }] }), out('O')],
        [e('X', 'SF', undefined, 'input_0'), e('SF', 'O', 'output', 'result')],
      ), { availableFlows: [reader] });
      check("a subflow's File Input is given a step's words as they are, a path or not", passed === one, JSON.stringify(passed));

      // A confined run reads no path it is given, inside its own folders or out: whoever sends the value gains nothing.
      const inside = path.join(DATA_DIR, 'flow-nodes-inside.txt');
      fs.mkdirSync(DATA_DIR, { recursive: true });
      fs.writeFileSync(inside, 'the run\'s own');
      const before = process.env.OAIY_FS_CONFINE;
      const allowed = process.env.OAIY_FS_ALLOW_ABSOLUTE;
      process.env.OAIY_FS_CONFINE = '1';
      delete process.env.OAIY_FS_ALLOW_ABSOLUTE;
      try {
        for (const [where, given] of [['outside its folders', one], ['in its own folder', inside], ['that is not there', path.join(dir, 'nope.txt')]] as const) {
          const r = await input(given);
          check(`a confined run given a path ${where} refuses it, saying what to do`, r.status === 'failed' && /run the flow from the Flows page/.test(r.error ?? '') && r.output !== 'first' && r.output !== "the run's own", `${r.status} ${r.error} ${JSON.stringify(r.output)}`);
        }
        for (const named of ['/oaiy/flow-nodes-inside.txt', '/etc/hosts']) {
          const r = await input(named);
          check(`a confined run given ${named} reads nothing`, r.status === 'failed' || r.output === named, `${r.status} ${JSON.stringify(r.output)}`);
        }
        const plain = await input('Dear team');
        check('and takes text as it does elsewhere', plain.output === 'Dear team', JSON.stringify(plain.output));
      } finally {
        if (before === undefined) delete process.env.OAIY_FS_CONFINE;
        else process.env.OAIY_FS_CONFINE = before;
        if (allowed !== undefined) process.env.OAIY_FS_ALLOW_ABSOLUTE = allowed;
        fs.rmSync(inside, { force: true });
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }

  // Text Chunker: text is text unless it says otherwise, a file's ending decides as the card shows it, and batches are
  // batches of whatever is counted.
  {
    const chunk = (value: unknown, data: Record<string, unknown> = {}) => answer('text chunker', graph(
      [lb('X', `return ${JSON.stringify(value)};`), node('K', 'text_chunker', data), out('O')],
      [e('X', 'K', undefined, 'text'), e('K', 'O', 'chunks', 'result')],
    )) as Promise<Array<Record<string, unknown>>>;
    const letter = 'Dear team,\nThanks, and see you then.\n\nWe meet at 9, at the usual place.\nSam';
    const asAdded = { chunkSize: 2000, overlap: 200 }; // (what the editor gives a new one)
    const prose = await chunk(letter, asAdded);
    check('a letter with commas in it is chunked as text, not as a table', prose?.length === 1 && prose[0].text === letter, JSON.stringify(prose));
    const listed = await chunk([{ a: 1 }, { a: 2 }], asAdded);
    check('a list with no type said is still its items', same(listed, [{ item: { a: 1 }, index: 0 }, { item: { a: 2 }, index: 1 }]), JSON.stringify(listed));

    const table = 'name,said\nAnn,"hi, all"\nBob,yes\nCy,no\nDi,ok\nEd,bye';
    const rows = await chunk(table, { contentType: 'csv', chunkSize: 2 });
    check('CSV rows come one by one, whatever chunk size a saved flow holds', rows?.length === 5 && same(rows[0], { index: 0, row: ['Ann', 'hi, all'], data: { name: 'Ann', said: 'hi, all' } }), JSON.stringify(rows));
    const batched = await chunk(table, { contentType: 'csv', batchSize: 2 });
    check('CSV rows are batched by Items per Batch, each batch with the header', same(batched, [
      { rows: [{ name: 'Ann', said: 'hi, all' }, { name: 'Bob', said: 'yes' }], text: 'name,said\nAnn,"hi, all"\nBob,yes', index: 0, count: 2 },
      { rows: [{ name: 'Cy', said: 'no' }, { name: 'Di', said: 'ok' }], text: 'name,said\nCy,no\nDi,ok', index: 1, count: 2 },
      { rows: [{ name: 'Ed', said: 'bye' }], text: 'name,said\nEd,bye', index: 2, count: 1 },
    ]), JSON.stringify(batched));
    const bare = await chunk('1,2\n3,4', { contentType: 'csv', csvHasHeader: false, batchSize: 5 });
    check('and with no header, each row is its columns', same(bare, [{ rows: [['1', '2'], ['3', '4']], text: '1,2\n3,4', index: 0, count: 2 }]), JSON.stringify(bare));
    const lines = await chunk('one\n\ntwo\nthree', { contentType: 'lines', batchSize: 2 });
    check('lines are batched by Items per Batch', same(lines, [{ lines: ['one', 'two'], text: 'one\ntwo', index: 0, count: 2 }, { lines: ['three'], text: 'three', index: 1, count: 1 }]), JSON.stringify(lines));
    const single = await chunk('one\n\ntwo', { contentType: 'lines' });
    check('and come one by one without it', same(single, [{ text: 'one', index: 0 }, { text: 'two', index: 2 }]), JSON.stringify(single));
    const items = await chunk([1, 2, 3], { contentType: 'json_array', batchSize: 2 });
    check('a JSON list is batched by Items per Batch', same(items, [{ items: [1, 2], index: 0, count: 2 }, { items: [3], index: 1, count: 1 }]), JSON.stringify(items));
    check('and by the batch size a saved flow holds', same(await chunk([1, 2, 3], { contentType: 'json_array', chunkSize: 2 }), items));
    check('an empty list has no chunks', same(await chunk([], asAdded), []), JSON.stringify(await chunk([], asAdded)));
    check('nor has nothing', same(await chunk(null, asAdded), []), JSON.stringify(await chunk(null, asAdded)));

    // The kind the card shows for a File Input's file is the kind the run uses.
    const ofFile = (fileName: string, fileContent: string, data: Record<string, unknown> = asAdded) => answer('chunks of a file', graph(
      [node('F', 'input_file', { fileName, fileContent }), node('K', 'text_chunker', data), out('O')], [e('F', 'K', 'content', 'text'), e('K', 'O', 'chunks', 'result')],
    )) as Promise<Array<Record<string, unknown>>>;
    const csv = await ofFile('people.CSV', 'name\nAnn\nBob');
    check('a .csv file is chunked by its rows', same(csv?.map((c) => c.data), [{ name: 'Ann' }, { name: 'Bob' }]), JSON.stringify(csv));
    const tsv = await ofFile('people.tsv', 'name\tsaid\nAnn\thi, all');
    check('a .tsv file by its rows, their columns parted by tabs', same(tsv?.map((c) => c.data), [{ name: 'Ann', said: 'hi, all' }]), JSON.stringify(tsv));
    const log = await ofFile('today.log', 'started, ok\nstopped');
    check('a .log file by its lines', same(log?.map((c) => c.text), ['started, ok', 'stopped']), JSON.stringify(log));
    const said = await ofFile('people.csv', 'name\nAnn', { ...asAdded, contentType: 'raw' });
    check('and by the type set on the step when there is one', said?.length === 1 && said[0].text === 'name\nAnn', JSON.stringify(said));
  }

  // A Template on the branch that was taken gives its text whatever was tested, and the other one does not run: it took
  // the empty value the condition passed on for the branch not taken, and gave nothing.
  for (const [value, said] of [['null', 'nothing found'], ['""', 'nothing found'], ['"a.txt"', 'found a.txt']] as const) {
    const got = await answer(`template after a condition (${value})`, graph(
      [lb('X', `return ${value};`), node('C', 'condition', { operator: 'is_empty' }), node('N', 'template', { template: 'nothing found' }), node('F', 'template', { template: 'found {{input}}' }), out('O')],
      [e('X', 'C', undefined, 'input'), e('C', 'N', 'true', 'input'), e('C', 'F', 'false', 'input'), e('N', 'O', 'result', 'result'), e('F', 'O', 'result', 'result')],
    ));
    check(`a Template on the branch taken for ${value} gives its text`, got === said, JSON.stringify(got));
  }

  // A Template's places: with spaces or without, each filled once, with the value as it is.
  {
    const filled = (template: string, one: unknown, two: unknown = null, data: Record<string, unknown> = {}) => answer('template', graph(
      [lb('X', `return ${JSON.stringify(one)};`), lb('Y', `return ${JSON.stringify(two)};`), node('T', 'template', { template, ...data }), out('O')],
      [e('X', 'T', undefined, 'input'), e('Y', 'T', undefined, 'input2'), e('T', 'O', 'result', 'result')],
    ));
    for (const [how, got, want] of [
      ['fills a place with spaces in it', await filled('{{input}} | {{ input }} | {{  input2 }}', 'a', 'b'), 'a | a | b'],
      ['fills no place inside a value', await filled('A: {{input}} | {{input2}}', 'use {{input2}} here', 'SECRET'), 'A: use {{input2}} here | SECRET'],
      ['keeps a value that holds itself', await filled('{{input2}}{{input}}', '{{input}}', '$& $1'), '$& $1{{input}}'],
      ['leaves a place nothing fills', await filled('{{input}} {{nobody}} {{ }} {{{input}}}', 'a'), 'a {{nobody}} {{ }} {a}'],
      ['keeps 0, false and lists', await filled('{{input}} {{input2}}', 0, [1, { a: 2 }]), '0 [1,{"a":2}]'],
      ['gives nothing for no value', await filled('<{{input}}>', null), '<>'],
      ["takes the names given to its inputs", await filled('Hi {{ name }}, {{the age}}', 'Ann', 30, { inputNames: ['name', 'the age'] }), 'Hi Ann, 30'],
      ['keeps the letters round a place', await filled('"q" \\n `b` ${x}\n{{input}}\u2028', 'a'), '"q" \\n `b` ${x}\na\u2028'],
    ] as const) check(`a Template ${how}`, got === want, JSON.stringify(got));

    const looped = (template: string) => answer('template in a loop', graph(
      [lb('L', 'return ["apple", "red pear"];'), node('S', 'loop_start', { loopMode: 'foreach' }), node('T', 'template', { template }), node('E', 'loop_end'), out('O')],
      [e('L', 'S', undefined, 'array'), e('S', 'T', 'item', 'input'), e('T', 'E', 'result', 'input'), e('E', 'O', 'results', 'result')],
    ));
    const words = await looped('{{index}}. Write about {{item}} ({{ item }})');
    check('{{item}} in a text is the item, with no quotes round it', same(words, ['1. Write about apple (apple)', '2. Write about red pear (red pear)']), JSON.stringify(words));
    // (as JSON it is what flows already saved were given, and is what makes the text JSON)
    const json = await looped('{"fruit": {{item}}, "said": "{{item}}"}');
    check('{{item}} in JSON is still a JSON value', same(json, ['{"fruit": "apple", "said": "apple"}', '{"fruit": "red pear", "said": "red pear"}']), JSON.stringify(json));
    // (and in JSON inside a text: a prompt's example, one record a line)
    const example = await looped('Answer as {"fruit": {{item}}, "ripe": true}, for {{item}}:\n{"n": {{index}}, "fruit": {{ item }} }\n');
    check('and in JSON inside a text', same((example as string[] | undefined)?.[1], 'Answer as {"fruit": "red pear", "ripe": true}, for red pear:\n{"n": 2, "fruit": "red pear" }\n'), JSON.stringify(example));
    const before = await looped('{{ history }}');
    check('{{ history }} is read with spaces too', same(before, ['(no previous actions)', 'Step 0: (no previous actions)']), JSON.stringify(before));
  }

  // A picture step with nothing to make pictures with fails, saying so: it gave `mock://generated-image-1.png`, and the
  // flow went on with that as its picture.
  for (const [how, data] of [['no service', {}], ['a service that is not here', { service: 'my-own-service' }]] as const) {
    const r = await runFlow(graph([node('T', 'input_text', { value: 'a dog' }), node('P', 'image_gen', data), out('O')], [e('T', 'P', 'text', 'prompt'), e('P', 'O', 'image', 'result')]), { timeoutMs: 60_000 });
    check(`a picture step with ${how} fails, saying what to pick`, r.status === 'failed' && /Service/.test(r.error ?? '') && /engine:image/.test(r.error ?? ''), `${r.status} ${r.error ?? ''} ${JSON.stringify(r.output)}`);
  }

  // A compare value of 0 is 0.
  {
    const got = await answer('compare 0', graph(
      [lb('X', 'return 0;'), node('C', 'condition', { operator: 'equals', compareValue: 0 }), lb('T', 'return "zero";'), out('O')],
      [e('X', 'C', undefined, 'input'), e('C', 'T', 'true'), e('T', 'O')],
    ));
    check('a condition comparing with 0 compares with 0', got === 'zero', JSON.stringify(got));
  }

  // Where a confined run may reach on this computer: the Desktop that started it, nothing else.
  {
    const env = { OAIY_FS_CONFINE: '1', OAIY_SERVER_URL: 'http://127.0.0.1:17972' } as NodeJS.ProcessEnv;
    check('a confined run reaches its Desktop', localNetworkAllowed('127.0.0.1:17972', env) && localNetworkAllowed('localhost:17972', env));
    check('a confined run reaches no other port', !localNetworkAllowed('127.0.0.1:8188', env));
    check('a confined run reaches no other host', !localNetworkAllowed('169.254.169.254:80', env) && !localNetworkAllowed('192.168.1.2:17972', env));
    check('an unconfined run reaches all', localNetworkAllowed('127.0.0.1:8188', { OAIY_SERVER_URL: 'http://127.0.0.1:17972' } as NodeJS.ProcessEnv));
    check("the operator's way out holds", localNetworkAllowed('127.0.0.1:8188', { ...env, OAIY_HTTP_ALLOW_LOCAL: '1' }));
  }

  // The secret store by any of its names. The guard compared paths as text, so on Windows (and a Mac's default
  // volume) `SECRETS.JSON`, `secrets.json.` and `secrets.json::$DATA` each gave a confined run every stored key.
  {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-secrets-'));
    const secret = path.join(dir, 'secrets.json');
    fs.writeFileSync(secret, '{"OPENAI_API_KEY":"sk-test"}');
    const folds = process.platform === 'win32' || process.platform === 'darwin';
    try {
      check('the secret store is itself', isSecretStore(secret, secret));
      check('a file beside it is not', !isSecretStore(path.join(dir, 'notes.json'), secret));
      fs.linkSync(secret, path.join(dir, 'kept.txt'));
      check('a hard link to it is it', isSecretStore(path.join(dir, 'kept.txt'), secret));
      if (folds) check('its name in another case is it', isSecretStore(path.join(dir, 'SECRETS.JSON'), secret));
      if (process.platform === 'win32') {
        check('its name with a trailing dot or space is it', isSecretStore(`${secret}.`, secret) && isSecretStore(`${secret} `, secret));
      }
      // Not there yet (a confined run must not write it either): by name, without case where the system has none.
      const absent = path.join(dir, 'later', 'secrets.json');
      const other = path.join(dir, 'later', 'Secrets.Json');
      check('a store not made yet, named in another case on Windows and a Mac', isSecretStore(other, absent, 'win32') && isSecretStore(other, absent, 'darwin'));
      check('and on Linux, where the case is the name', !isSecretStore(other, absent, 'linux'));
      check("on Windows a path naming a file's stream", namesStream('C:\\data\\secrets.json::$DATA', 'win32') && namesStream('C:\\data\\notes.txt:hidden', 'win32'));
      check('and not a plain one, or elsewhere', !namesStream('C:\\data\\notes.txt', 'win32') && !namesStream('/data/a:b', 'linux'));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }

    const refusal = (fn: () => unknown): string => {
      try {
        fn();
        return '';
      } catch (err) {
        return err instanceof Error ? err.message : String(err);
      }
    };
    const was = process.env.OAIY_FS_CONFINE;
    process.env.OAIY_FS_CONFINE = '1';
    try {
      check('a confined run reads no /oaiy/secrets.json', refusal(() => resolvePath('/oaiy/secrets.json')).includes('secret store'));
      if (folds) {
        check('nor its name in another case', refusal(() => confineAbsolute(path.join(DATA_DIR, 'SECRETS.JSON'))).includes('secret store'));
        check('nor that through /oaiy', refusal(() => resolvePath('/oaiy/Secrets.json')).includes('secret store'));
      }
      if (process.platform === 'win32') {
        check('nor the store as a stream', refusal(() => confineAbsolute(path.join(DATA_DIR, 'secrets.json::$DATA'))).includes('stream'));
        check('nor with a trailing dot', refusal(() => resolvePath('/oaiy/secrets.json.')).includes('secret store'));
      }
      check('a file of its own it still reads', refusal(() => resolvePath('/oaiy/notes.json')) === '');
    } finally {
      if (was === undefined) delete process.env.OAIY_FS_CONFINE;
      else process.env.OAIY_FS_CONFINE = was;
    }
  }

  // At the Desktop's address a confined run reaches what a flow does there (its AI, speech, connectors, Agent), not
  // the rest of its API: a mutation with no Origin and no token passes the Desktop's guard unless it is privileged,
  // and an HTTP Request node given `…/api/services/<id>/stop` by a text stopped that service.
  {
    const at = 'http://127.0.0.1:17972';
    for (const [method, route] of [
      ['POST', '/api/ai/v1/chat/completions'],
      ['POST', '/api/ai/providers/oaiy-engine/v1/chat/completions'],
      ['GET', '/api/ai/engine/services'],
      ['POST', '/api/ai/engine/gateway/v1/images/generations'],
      ['POST', '/api/network/nodes/abc123/v1/chat/completions'],
      ['POST', '/api/voice/transcribe'],
      ['POST', '/api/bridge/connectors/aokie.sms/request'],
      ['POST', '/api/agent/tasks'],
      ['GET', '/api/agent/tasks/t1'],
      ['GET', '/api/services'],
      ['HEAD', '/api/health'],
    ]) {
      check(`a confined run reaches ${method} ${route}`, desktopRouteAllowed(method, `${at}${route}`));
    }
    for (const [method, route] of [
      ['POST', '/api/services/voice/stop'],
      ['POST', '/api/services/voice/start'],
      ['POST', '/api/services/ensure-by-port'],
      ['POST', '/api/plugins/aokie/stop'],
      ['POST', '/api/bridge/runs'],
      ['PUT', '/api/bridge/flows/greeting'],
      ['POST', '/api/ai/providers'],
      ['POST', '/api/ai/providers/openai/key'],
      ['PUT', '/api/voice/settings'],
      ['GET', '/api/services/voice/logs'],
      ['POST', '/api/ai/v1/../../services/voice/stop'],
      ['POST', '/api/ai/v1/%2e%2e/%2e%2e/services/voice/stop'],
      ['POST', '/api/ai/engine/x%2f..%2f..%2fservices'],
    ]) {
      check(`a confined run does not reach ${method} ${route}`, !desktopRouteAllowed(method, `${at}${route}`));
    }

    // Through the host itself: a Desktop that answers, and what reaches it.
    const heard: string[] = [];
    const desktop = http.createServer((req, res) => {
      heard.push(`${req.method} ${req.url}`);
      res.setHeader('content-type', 'application/json');
      res.end('{"ok":true}');
    });
    await new Promise<void>((done) => desktop.listen(0, '127.0.0.1', done));
    const port = (desktop.address() as AddressInfo).port;
    const saved = { confine: process.env.OAIY_FS_CONFINE, url: process.env.OAIY_SERVER_URL };
    process.env.OAIY_FS_CONFINE = '1';
    process.env.OAIY_SERVER_URL = `http://127.0.0.1:${port}`;
    try {
      const ask = (method: string, route: string) =>
        invoke('http_request', { url: `http://127.0.0.1:${port}${route}`, method, allow_private_networks: true }).then(
          () => '',
          (err: unknown) => (err instanceof Error ? err.message : String(err)),
        );
      check('the HTTP Request node is refused a service stop at the Desktop', (await ask('POST', '/api/services/voice/stop')).includes('refused'));
      check('and reaches its AI gateway', (await ask('POST', '/api/ai/v1/chat/completions')) === '');
      check('only the AI call reached the Desktop', same(heard, ['POST /api/ai/v1/chat/completions']), JSON.stringify(heard));
      const started = (await invoke('ensure_service_ready', { service: 'voice' })) as { success: boolean; error?: string };
      check('a confined run starts no service by its id', !started.success && /outside input/.test(started.error ?? ''), JSON.stringify(started));
      const byPort = (await invoke('ensure_service_ready_by_port', { port: 8781 })) as { success: boolean };
      check('nor by its port', !byPort.success && heard.length === 1, JSON.stringify(heard));
    } finally {
      for (const [name, value] of [['OAIY_FS_CONFINE', saved.confine], ['OAIY_SERVER_URL', saved.url]] as const) {
        if (value === undefined) delete process.env[name];
        else process.env[name] = value;
      }
      await new Promise((done) => desktop.close(done));
    }
  }

  console.log(`flow-nodes: ${passed} passed, ${failed} failed`);
  process.exit(failed > 0 ? 1 : 0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
