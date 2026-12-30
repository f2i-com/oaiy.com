/**
 * The agent builds and runs flows: the same flows the flow editor (Flows, in
 * OAIY's window) opens, stored on OAIY Desktop. It reads the node types
 * (`flow_nodes`, from the editor's own node definitions), the stored flows
 * (`flow_list`, `flow_read`), writes one (`flow_write`, checked against the
 * node types, its left-out settings filled in as the editor fills a new node's,
 * and laid out so the editor shows it tidily), runs one (`flow_run`, its inputs
 * by their labels), and follows, stops and lists runs (`flow_run_status`,
 * `flow_run_stop`, `flow_runs`). A flow written with `tool` becomes one of the
 * agent's tools at once, as one made a tool in the editor does.
 */
import type { SessionTool } from '../agent/agent';
import type { AgentKind } from './agentModel';
import type { Desktop } from './bridge';
import { FLOW_TOOL_WAIT_MS, runOutcome } from './flowTools';
import catalog from '../agent/flowNodes.json';

export interface NodeType {
  type: string;
  name: string;
  module: string;
  description: string;
  /** A node that runs on a service: the id of OAIY's own (`engine:image`). */
  engine?: string;
  inputs: Handle[];
  outputs: Handle[];
  properties: Setting[];
}
interface Handle {
  id: string;
  type: string;
}
interface Setting {
  id: string;
  type: string;
  default?: unknown;
  options?: unknown[];
  advanced?: boolean;
  /** When the editor shows it: one setting's value (`{property, equals}` and the like), or several's (`{provider: 'internal'}`). */
  showIf?: Record<string, unknown>;
}

export const NODE_TYPES: NodeType[] = catalog as unknown as NodeType[];
const BY_TYPE = new Map(NODE_TYPES.map((n) => [n.type, n]));
/** Node types whose handles come from their settings, not their definition (a macro's own inputs, a service's). */
const DYNAMIC = new Set(['macro', 'service_call']);

const numbered = (from: number, to: number, name: (n: number) => string) => Array.from({ length: to - from + 1 }, (_, i) => ({ id: name(from + i), type: 'any' }));
const any = (...ids: string[]): Handle[] => ids.map((id) => ({ id, type: 'any' }));

/**
 * The handles the editor draws, and saves a flow's edges with, that a node's
 * definition does not list or spells another way (the compiler reads both).
 * `instead`: the definition's spelling, taken but not shown. `takes`: inputs
 * the editor draws or the compiler reads in some cases only, taken but not
 * shown. `gives`: outputs the card draws and nothing fills, taken the same
 * way.
 */
const EDITOR_HANDLES: Record<string, { inputs?: Handle[]; outputs?: Handle[]; instead?: string[]; takes?: string[]; gives?: string[] }> = {
  logic_block: { inputs: [...any('input'), ...numbered(2, 8, (n) => `input${n}`)], outputs: any('output'), instead: ['default'] },
  condition: { inputs: any('input'), instead: ['value'] },
  subflow: { inputs: numbered(0, 9, (n) => `input_${n}`), outputs: any('output'), instead: ['input', 'default'] },
  loop_start: { inputs: [{ id: 'array', type: 'array' }, { id: 'count', type: 'number' }], outputs: any('item', 'index', 'loop'), takes: ['items'] },
  loop_end: { inputs: any('input', 'loop', 'stop') },
  file_read: { gives: ['info'] },
  ai_llm: { takes: ['headers', 'apiKey', 'history'] },
  image_gen: { takes: ['image', 'apiKey', 'body'] },
  video_gen: { takes: numbered(0, 9, (n) => `image_${n}`).map((h) => h.id) },
  template: { takes: ['input6'] },
  browser_request: { takes: ['body'] },
};

const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** A node type's handles on one side, as the editor draws them. */
function drawn(type: NodeType, side: 'inputs' | 'outputs'): Handle[] {
  const editor = EDITOR_HANDLES[type.type];
  const own = type[side].filter((h) => !editor?.instead?.includes(h.id));
  return [...own, ...(editor?.[side] ?? []).filter((h) => !own.some((o) => o.id === h.id))];
}

/** Whether an edge may go to `handle` of `node` (by any of its spellings, or the name the node gives that input), or come from it. */
function hasHandle(node: FlowNode, type: NodeType, side: 'inputs' | 'outputs', handle: string): boolean {
  if (DYNAMIC.has(type.type) || type[side].some((h) => h.id === handle) || drawn(type, side).some((h) => h.id === handle)) return true;
  if (side === 'outputs') return !!EDITOR_HANDLES[type.type]?.gives?.includes(handle);
  if (EDITOR_HANDLES[type.type]?.takes?.includes(handle)) return true;
  return (type.type === 'logic_block' || type.type === 'template') && Array.isArray(node.data?.inputNames) && node.data.inputNames.includes(handle);
}

/** Handles as the model reads them: a long numbered run by its first and last (`input2 … input8`). */
function handleList(handles: Handle[], show: (h: Handle) => string): string {
  const number = (h: Handle) => /^(.*?)(\d+)$/.exec(h.id);
  const parts: string[] = [];
  for (let i = 0; i < handles.length; i++) {
    let last = i;
    for (let a = number(handles[i]), n = 1; a && last + 1 < handles.length; n++) {
      const b = number(handles[last + 1]);
      if (!b || b[1] !== a[1] || Number(b[2]) !== Number(a[2]) + n || handles[last + 1].type !== handles[i].type) break;
      last++;
    }
    if (last - i >= 3) {
      parts.push(`${show(handles[i])} … ${show(handles[last])}`);
      i = last;
    } else parts.push(show(handles[i]));
  }
  return parts.join(', ');
}

interface FlowNode {
  id: string;
  type: string;
  position?: { x: number; y: number };
  data: Record<string, unknown>;
}
interface FlowEdge {
  id?: string;
  source: string;
  sourceHandle: string;
  target: string;
  targetHandle: string;
}

/** A flow's nodes and edges out of what the model gave, or the desktop kept. */
function readGraph(from: Record<string, unknown>): { nodes: FlowNode[]; edges: FlowEdge[] } {
  return {
    nodes: (Array.isArray(from.nodes) ? from.nodes : []).filter(isRecord).map((n) => ({ id: String(n.id ?? ''), type: String(n.type ?? ''), data: isRecord(n.data) ? n.data : {}, ...(isRecord(n.position) ? { position: n.position as { x: number; y: number } } : {}) })),
    edges: (Array.isArray(from.edges) ? from.edges : []).filter(isRecord).map((e, i) => ({ id: String(e.id ?? `e${i + 1}`), source: String(e.source ?? ''), sourceHandle: String(e.sourceHandle ?? ''), target: String(e.target ?? ''), targetHandle: String(e.targetHandle ?? '') })),
  };
}

/** What is wrong with a flow's nodes and edges, against the node types (empty: nothing). */
export function checkFlow(nodes: FlowNode[], edges: FlowEdge[]): string[] {
  const problems: string[] = [];
  const byId = new Map<string, FlowNode>();
  for (const n of nodes) {
    if (!n.id || typeof n.id !== 'string') problems.push('a node has no id');
    else if (byId.has(n.id)) problems.push(`two nodes are called ${n.id}`);
    else byId.set(n.id, n);
    if (!BY_TYPE.has(n.type)) problems.push(`node ${n.id}: there is no node type "${n.type}" (see flow_nodes)`);
  }
  for (const e of edges) {
    const from = byId.get(e.source);
    const to = byId.get(e.target);
    if (!from) problems.push(`an edge comes from ${e.source}, which is not a node`);
    if (!to) problems.push(`an edge goes to ${e.target}, which is not a node`);
    const fromType = from && BY_TYPE.get(from.type);
    const toType = to && BY_TYPE.get(to.type);
    if (from && fromType && !hasHandle(from, fromType, 'outputs', e.sourceHandle)) {
      problems.push(`${e.source} (${fromType.type}) has no output "${e.sourceHandle}"; its outputs: ${handleList(drawn(fromType, 'outputs'), (h) => h.id) || 'none'}`);
    }
    if (to && toType && !hasHandle(to, toType, 'inputs', e.targetHandle)) {
      problems.push(`${e.target} (${toType.type}) has no input "${e.targetHandle}"; its inputs: ${handleList(drawn(toType, 'inputs'), (h) => h.id) || 'none'}`);
    }
  }
  return problems;
}

/** A template node's handles, in order: its placeholders are named after them ({{input}}, {{input2}}…). */
const TEMPLATE_INPUTS = ['input', 'input2', 'input3', 'input4', 'input5'];

/**
 * What the editor needs to show a template node as it runs: its inputs named
 * after its handles, as many as its edges and placeholders use (the editor's
 * own compiler does the same), so none of its placeholders shows as unknown.
 */
export function nameTemplateInputs(nodes: FlowNode[], edges: FlowEdge[]): FlowNode[] {
  return nodes.map((n) => {
    if (n.type !== 'template') return n;
    const names = Array.isArray(n.data.inputNames) ? (n.data.inputNames as unknown[]) : [];
    const used = [
      ...edges.filter((e) => e.target === n.id).map((e) => e.targetHandle),
      ...[...String(n.data.template ?? '').matchAll(/\{\{(\w+)\}\}/g)].map((m) => m[1]),
    ];
    const count = Math.max(1, ...used.map((id) => TEMPLATE_INPUTS.indexOf(id) + 1));
    // (the names it was given stay: only an input past them is named here)
    if (names.length >= count) return n;
    return { ...n, data: { ...n.data, inputCount: count, inputNames: [...names, ...TEMPLATE_INPUTS.slice(names.length, count)] } };
  });
}

/** Settings a compiler also reads by an older name: given by it, the setting is not one left out. */
const OLDER_NAMES: Record<string, Record<string, string[]>> = {
  condition: { operator: ['conditionType', 'expression', 'expr'], compareValue: ['conditionValue'] },
  logic_block: { code: ['expr', 'script'] },
  database: { collection_name: ['collectionName', 'table'] },
  database_query: { collectionName: ['collection_name'], filterJson: ['filter_json'] },
  memory: { operation: ['mode'] },
  file_write: { createDirectories: ['createDirectory'] },
};

/** `showIf` as `[setting, test, value]`: all of them must hold for the setting to be shown. */
function conditions(showIf: Record<string, unknown> | undefined): Array<[string, string, unknown]> {
  if (!showIf) return [];
  if (typeof showIf.property !== 'string') return Object.entries(showIf).map(([id, value]) => [id, 'equals', value]);
  const test = ['equals', 'notEquals', 'in', 'startsWith', 'notStartsWith'].find((t) => showIf[t] !== undefined);
  return test ? [[showIf.property, test, showIf[test]]] : [];
}

/** Whether the editor shows a setting, given the node's other settings (shouldShowProperty, in its PropertyField.tsx). */
function shown(setting: Setting, valueOf: (id: string) => unknown): boolean {
  return conditions(setting.showIf).every(([id, test, want]) => {
    const value = valueOf(id);
    if (test === 'equals') return value === want;
    if (test === 'notEquals') return value !== want;
    if (test === 'in') return Array.isArray(want) && want.includes(value);
    return String(value ?? '').startsWith(String(want)) === (test === 'startsWith');
  });
}

/** Whether this computer knows a time zone of that name. */
function knownZone(name: string): boolean {
  try {
    new Intl.DateTimeFormat('en-US', { timeZone: name });
    return true;
  } catch {
    return false;
  }
}

/** When a setting is one the editor shows only then, in words. */
function when(setting: Setting): string {
  const words: Record<string, string> = { equals: 'is', notEquals: 'is not', in: 'is', startsWith: 'starts with', notStartsWith: 'does not start with' };
  const all = conditions(setting.showIf).map(([id, test, want]) => `${id} ${words[test]} ${want === '' ? 'blank' : Array.isArray(want) ? want.join(' or ') : String(want)}`);
  return all.length ? ` (when ${all.join(' and ')})` : '';
}

/**
 * Whether a setting is for the request a node makes itself, to a server or
 * account it is told of, where it has no service. The compilers work those out
 * from each other (a format from its provider), so none is filled in.
 */
function ownRequest(type: NodeType, setting: Setting): boolean {
  if (!type.engine) return false;
  return setting.id === 'endpoint' || setting.id === 'apiUrl' || conditions(setting.showIf).some(([id, test, want]) => id === 'service' && test === 'equals' && want === '');
}

const missing = (v: unknown) => v === undefined || v === null || v === '';

/** A node as it is stored, and its inputs that have an edge there. */
interface Stored {
  data: Record<string, unknown>;
  wired: Set<string>;
}

/** What `flow_write` filled in on a node, which settings it kept as they were stored, and what it left for the agent to see to. */
interface Filled {
  data: Record<string, unknown>;
  settings: string[];
  kept: string[];
  note?: string;
}

/**
 * A stored node's settings the change does not mention (left out, or a choice
 * given as blank): they stay as the person has them. But not one the change
 * gives by another name (`script` for `code`): a compiler reads one of the two,
 * and it could be the stored one. Nor the service of a node now given its own
 * address, nor its own request's settings where it is now given another service;
 * nor what a loop goes over, once other inputs are wired.
 */
function notMentioned(node: FlowNode, wired: Set<string>, before: Stored): Record<string, unknown> {
  const type = BY_TYPE.get(node.type);
  const setting = (id: string) => type?.properties.find((p) => p.id === id);
  const own = (id: string) => !!type && !!setting(id) && ownRequest(type, setting(id)!);
  const given = (id: string) => node.data[id] !== undefined && node.data[id] !== null && !(node.data[id] === '' && id !== 'service' && setting(id)?.type === 'select');
  const toOwn = Object.keys(node.data).some((id) => own(id) && !missing(node.data[id]));
  const toService = !missing(node.data.service) && node.data.service !== before.data.service;
  const names = Object.entries(OLDER_NAMES[node.type] ?? {}).map(([name, older]) => [name, ...older]);
  const renamed = (id: string) => names.some((all) => all.includes(id) && all.some((name) => name !== id && !missing(node.data[name])));
  const goesOver = (inputs: Set<string>) => [inputs.has('array') || inputs.has('items'), inputs.has('count')].join();
  return Object.fromEntries(Object.entries(before.data).filter(([id]) => {
    if (given(id) || renamed(id) || (id === 'service' && toOwn) || (own(id) && toService)) return false;
    return !(node.type === 'loop_start' && id === 'loopMode' && goesOver(wired) !== goesOver(before.wired));
  }));
}

/**
 * A node's settings with the ones left out given the default `flow_nodes`
 * shows, as the editor gives them to a node dropped on the canvas: a compiler
 * falls back to something else for some (a Condition compared with "contains",
 * a picture step with no service made nothing). `wired`: its inputs that have
 * an edge. `before`: the node as it is stored; what it has and the change does
 * not mention it keeps, and what it lacked it still lacks, so a flow that works
 * is not changed under the person.
 */
export function withDefaults(node: FlowNode, wired: Set<string>, before?: Stored): Filled {
  const type = BY_TYPE.get(node.type);
  const stays = before ? notMentioned(node, wired, before) : {};
  const data = { ...node.data, ...stays };
  const kept = Object.keys(stays);
  // (a service call's settings are its service's, not its definition's)
  if (!type || node.type === 'service_call') return { data, settings: [], kept };
  const settings: string[] = [];
  let note: string | undefined;
  const fill = (id: string, value: unknown) => {
    data[id] = value;
    settings.push(`${id}=${typeof value === 'string' ? value : JSON.stringify(value)}`.slice(0, 60));
  };
  if (type.engine && missing(data.service) && !type.properties.some((p) => ownRequest(type, p) && !missing(data[p.id]))) {
    if (before && missing(before.data.service)) note = `${node.id} (${node.type}) has no service: give it service ${type.engine} to run it on OAIY's own`;
    else fill('service', type.engine);
  }
  const defaults = new Map(type.properties.map((p) => [p.id, p.default]));
  const valueOf = (id: string) => data[id] ?? defaults.get(id) ?? '';
  for (const p of type.properties) {
    // (how many inputs it has is counted from its wires: countInputs)
    if (p.id === 'service' || p.id === 'label' || p.advanced || p.id === INPUT_COUNTS[node.type]?.setting || ownRequest(type, p)) continue;
    // (how often it counts says nothing of a loop over a list)
    if (node.type === 'loop_start' && p.id === 'iterations' && data.loopMode === 'foreach') continue;
    let value = p.default;
    // A list wired into a loop is what it goes over: counting, it never read the list.
    if (node.type === 'loop_start' && p.id === 'loopMode' && (wired.has('array') || wired.has('items')) && !wired.has('count')) value = 'foreach';
    if (missing(value) || (typeof value === 'object' && !Object.keys(value as object).length)) continue;
    // (a choice given as blank is one left out; a text given as blank is meant)
    const given = p.type === 'select' ? !missing(data[p.id]) : data[p.id] !== undefined && data[p.id] !== null;
    if (given || wired.has(p.id) || (OLDER_NAMES[node.type]?.[p.id] ?? []).some((id) => !missing(data[id]))) continue;
    if ((before && missing(before.data[p.id])) || !shown(p, valueOf)) continue;
    fill(p.id, value);
  }
  return { data, settings, kept, ...(note ? { note } : {}) };
}

/** The settings that say how many numbered inputs a node has, and which of them (from 1) a handle is: the compiler or the editor passes over the ones past the count. */
const INPUT_COUNTS: Record<string, { setting: string; nth: (handle: string) => number; from: number }> = {
  image_gen: { setting: 'imageInputCount', nth: (h) => (h === 'image' ? 1 : Number(/^image_(\d+)$/.exec(h)?.[1] ?? -1) + 1), from: 1 },
  ai_llm: { setting: 'imageInputCount', nth: (h) => (h === 'image' ? 1 : Number(/^image_(\d+)$/.exec(h)?.[1] ?? -1) + 1), from: 1 },
  // (these have one without being told)
  subflow: { setting: 'inputCount', nth: (h) => Number(/^input_(\d+)$/.exec(h)?.[1] ?? -1) + 1, from: 2 },
  logic_block: { setting: 'inputCount', nth: (h) => Number(/^input(\d+)$/.exec(h)?.[1] ?? 0), from: 2 },
};

/**
 * A node's settings with room for every numbered input that is wired. A stored
 * node with none wired further than it had is left as it was: an input taken
 * away in the editor keeps its wire, and the flow runs without it.
 */
function countInputs(node: FlowNode, wired: Set<string>, before?: Stored): { data: Record<string, unknown>; setting?: string; note?: string } {
  const count = INPUT_COUNTS[node.type];
  if (!count) return { data: node.data };
  const last = (inputs: Set<string>) => Math.max(0, ...[...inputs].map(count.nth));
  const needed = last(wired);
  const room = (data: Record<string, unknown>) => needed < count.from || Number(data[count.setting]) >= needed;
  if (room(node.data)) return { data: node.data };
  if (before && last(before.wired) >= needed && !room(before.data)) {
    return { data: node.data, note: `${node.id} (${node.type}) has inputs wired past its ${count.setting}, which it runs without, as it did: give it ${count.setting} ${needed} to use them` };
  }
  return { data: { ...node.data, [count.setting]: needed }, setting: `${count.setting}=${needed}` };
}

/** Positions for the editor: a column per step from the inputs, nodes stacked in each. */
export function layOut(nodes: FlowNode[], edges: FlowEdge[]): FlowNode[] {
  const depth = new Map<string, number>(nodes.map((n) => [n.id, 0]));
  for (let pass = 0; pass < nodes.length; pass++) {
    let moved = false;
    for (const e of edges) {
      const d = (depth.get(e.source) ?? 0) + 1;
      if (depth.has(e.target) && d > (depth.get(e.target) ?? 0) && d < nodes.length + 1) {
        depth.set(e.target, d);
        moved = true;
      }
    }
    if (!moved) break;
  }
  const row = new Map<number, number>();
  return nodes.map((n) => {
    if (n.position && Number.isFinite(n.position.x) && Number.isFinite(n.position.y)) return n;
    const col = depth.get(n.id) ?? 0;
    const r = row.get(col) ?? 0;
    row.set(col, r + 1);
    return { ...n, position: { x: 80 + col * 340, y: 80 + r * 220 } };
  });
}

/** A node type as the model reads it. */
function describe(n: NodeType, full: boolean): string {
  const side = (which: 'inputs' | 'outputs') => handleList(drawn(n, which), (h) => `${h.id}:${h.type}`) || (DYNAMIC.has(n.type) ? 'its own' : '-');
  const handles = `in: ${side('inputs')}; out: ${side('outputs')}`;
  if (!full) return `${n.type} — ${n.name}: ${n.description} (${handles})`;
  const props = n.properties
    .filter((p) => !p.advanced)
    .map((p) => {
      // (the defaults flow_write gives: an input's label is not made up, and a node's own request is left to its compiler)
      const value = p.id === 'service' && n.engine ? n.engine : p.id === 'label' || ownRequest(n, p) ? undefined : p.default;
      return `${p.id}:${p.type}${value !== undefined ? `=${JSON.stringify(value)}` : ''}${p.options ? ` [${p.options.join('|')}]` : ''}${when(p)}`;
    })
    .join('; ');
  return `${n.type} — ${n.name} (${n.module}): ${n.description}\n  ${handles}\n  data: ${props || '-'}`;
}

function connected(desktop: () => Desktop | null): Desktop {
  const d = desktop();
  if (!d) throw new Error('OAIY Desktop is not connected, so flows cannot be reached');
  return d;
}

/** What a change is refused with while the person has the Agent's changes switched off: the desktop's own words (SWITCHED_OFF, control/mod.rs). */
export const SWITCHED_OFF = 'The Agent may not change OAIY: switch it on in Settings → Agent';

/** Refuses a change while the person has the Agent's changes switched off, or when whether they have cannot be told. */
async function mayChange(d: Desktop, signal?: AbortSignal): Promise<void> {
  const may = await d.agentMayChange(signal).catch((error: unknown) => {
    if (signal?.aborted) throw error;
    throw new Error(`nothing was changed: whether the Agent may change OAIY could not be checked (${(error as Error)?.message ?? String(error)})`);
  });
  if (!may) throw new Error(SWITCHED_OFF);
}

/** What the runs this app asks for are kept under (Desktop.runFlow's caller). */
const APP_PRODUCT = 'oaiy-app';
/** The states a run ends in that are not the person's doing and not a success. */
const FAILED_STATES = ['failed', 'timed_out'];
/** How many runs flow_runs lists when it is not told. */
const RUNS_LISTED = 20;

/** A run's state in words. */
const stateOf = (run: Record<string, unknown>) => String(run.status ?? 'unknown').replace(/_/g, ' ');

/** When a run started (or was asked for), in this computer's time, and how long it took. */
function timesOf(run: Record<string, unknown>): string {
  const at = (v: unknown) => (typeof v === 'string' ? Date.parse(v) : NaN);
  const began = Number.isNaN(at(run.startedAt)) ? at(run.reservedAt) : at(run.startedAt);
  if (Number.isNaN(began)) return '';
  const d = new Date(began);
  const two = (n: number) => String(n).padStart(2, '0');
  const seconds = Math.round((at(run.finishedAt) - began) / 1000);
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}${Number.isNaN(seconds) ? '' : seconds < 120 ? `, ${seconds} s` : `, ${Math.round(seconds / 60)} min`}`;
}

/** Why a run failed, on one line ('' for one that did not). */
function errorOf(run: Record<string, unknown>): string {
  const error = isRecord(run.error) ? String(run.error.message ?? run.error.code ?? '') : String(run.error ?? '');
  return error.replace(/\s+/g, ' ').trim().slice(0, 500);
}

/** A run as flow_run_status answers it: its state, and what it made or why it failed. */
function runReport(id: string, run: Record<string, unknown>): string {
  const at = timesOf(run) && ` (${timesOf(run)})`;
  const head = `Run ${id} of flow ${String(run.flowId ?? '?')}`;
  if (run.status === 'succeeded') return `${head} succeeded${at}. What it returned:\n${runOutcome(run)}`;
  if (run.status === 'running') return `${head} is running${at}${run.cancelRequested ? ', and was asked to stop' : ''}. With waitSeconds this waits for it.`;
  if (run.status === 'queued') return `${head} has not started: it waits for another run to end${at}. With waitSeconds this waits for it.`;
  const error = errorOf(run);
  return `${head} ${run.status === 'timed_out' ? 'ran out of time' : run.status === 'cancelled' ? 'was cancelled' : stateOf(run)}${at}${error ? `: ${error}` : '.'}`;
}

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'flow';

/**
 * `toolsChanged`: looks at the flows made tools again, so a flow written as a
 * tool is one of the agent's at its next step (not only at the next minute's
 * look). `kind`: the conversation they are for. Writing a flow, and the runs
 * other programs asked for, are for the person's own ("Set up OAIY" and a
 * project's): the Front desk's and a flow's task read what other people wrote,
 * and are given the rest, with the runs this app started. (The desktop gives
 * its flow_create and flow_update to the same two alone: control/tools.rs.)
 */
export function flowBuilderTools(desktop: () => Desktop | null, toolsChanged: () => Promise<void> = async () => {}, kind: AgentKind = 'project'): SessionTool[] {
  const persons = kind === 'project' || kind === 'setup';
  /** The run `id`, where this conversation may know of it. */
  const runOf = async (d: Desktop, id: string, signal?: AbortSignal) => {
    const run = await d.flowRun(id, signal);
    if (!persons && run.callerProduct !== APP_PRODUCT) throw new Error(`run ${id} is not one of yours`);
    return run;
  };
  const tools: SessionTool[] = [
    {
      spec: {
        name: 'flow_nodes',
        description: 'The flow editor\'s node types: all of them in brief, or those named in full (their inputs, outputs and data settings). Read before writing a flow.',
        parameters: { type: 'object', properties: { types: { type: 'array', items: { type: 'string' }, description: 'Node types to show in full (omit for the list)' } } },
      },
      run: async (input) => {
        const wanted = Array.isArray(input.types) ? input.types.map(String) : [];
        if (!wanted.length) return `${NODE_TYPES.length} node types (flow_nodes with types for their settings):\n${NODE_TYPES.map((n) => describe(n, false)).join('\n')}`;
        return wanted.map((t) => (BY_TYPE.has(t) ? describe(BY_TYPE.get(t)!, true) : `${t}: no such node type`)).join('\n');
      },
    },
    {
      spec: { name: 'flow_list', description: 'The flows stored on OAIY Desktop (the ones the flow editor shows): id and name. A macro (a step other flows use, run as part of them) is marked so.', parameters: { type: 'object', properties: {} } },
      run: async (_input, signal) => {
        const flows = await connected(desktop).flows(signal);
        return flows.length ? flows.map((f) => `${f.id}: ${f.name}${f.macro ? ' (macro)' : ''}`).join('\n') : 'No flows are stored yet.';
      },
    },
    {
      spec: { name: 'flow_read', description: 'A stored flow, as JSON: its nodes (id, type, data) and edges (source, sourceHandle, target, targetHandle).', parameters: { type: 'object', required: ['id'], properties: { id: { type: 'string' } } } },
      run: async (input, signal) => {
        const doc = await connected(desktop).flow(String(input.id), signal);
        if (!isRecord(doc)) return 'No such flow.';
        // (with where each node is in the editor, so writing it back keeps the layout the person made)
        const nodes = Array.isArray(doc.nodes) ? doc.nodes.filter(isRecord).map((n) => ({ id: n.id, type: n.type, data: n.data, ...(isRecord(n.position) ? { position: n.position } : {}) })) : [];
        return JSON.stringify({ name: doc.name, ...(doc.oaiyTool ? { tool: doc.oaiyTool } : {}), ...(doc.timeZone ? { timeZone: doc.timeZone } : {}), nodes, edges: doc.edges }, null, 1);
      },
    },
    {
      spec: {
        name: 'flow_write',
        description:
          'Write a flow to OAIY Desktop (made; or, given the id of one, changed: what you do not pass, its description, tags, sharing, tool, time zone, node positions and the settings you leave out of a node it has, is kept): it then opens in the flow editor, and flow_run runs it. Nodes are {id, type, data} (data holds the node\'s settings by their ids; an input node\'s data.label names its input); edges are {source, sourceHandle, target, targetHandle}, the handles being the node types\' output and input ids. It is checked against the node types first, and a new node\'s settings you leave out get the defaults flow_nodes shows. Give tool {name, description} to make it one of your tools.',
        parameters: {
          type: 'object',
          required: ['name', 'nodes', 'edges'],
          properties: {
            id: { type: 'string', description: "Its id, to change a stored flow (default: a new id from the name, never another flow's)" },
            name: { type: 'string' },
            nodes: { type: 'array', items: { type: 'object' } },
            edges: { type: 'array', items: { type: 'object' } },
            tool: { type: 'object', description: '{name, description}: make it a tool of yours', properties: { name: { type: 'string' }, description: { type: 'string' } } },
            timeZone: { type: 'string', description: 'The time zone its code runs in, like America/New_York or UTC, when it is not to be this computer\'s own ("" for that again)' },
          },
        },
      },
      run: async (input, signal) => {
        const { nodes, edges } = readGraph(input);
        if (!nodes.length) throw new Error('a flow needs nodes');
        const d = connected(desktop);
        // The person's switch, as the desktop holds its own tools to it (the editor writes by the same route, so the check is here).
        await mayChange(d, signal);
        const name = String(input.name);
        const zone = typeof input.timeZone === 'string' ? input.timeZone.trim() : undefined;
        if (zone && !knownZone(zone)) throw new Error(`the flow was not written: "${zone}" is not a time zone this computer knows. Use a name like Australia/Sydney, America/New_York or UTC, or leave timeZone out for this computer's own.`);
        const given = typeof input.id === 'string' && input.id.trim() ? input.id.trim() : null;
        // A flow of its own: an id made from its name that a flow of another name has gets a number (one of this
        // name is this flow, written again).
        const listed = await d.flows(signal);
        const stored = new Set(listed.map((f) => f.id));
        let id = given ?? slug(name);
        if (!given) for (let n = 2; listed.some((f) => f.id === id && f.name !== name); n++) id = `${slug(name)}-${n}`;
        // A flow written again keeps what it is not given: its description, tags, sharing, tool and hooks, and where
        // its nodes were in the editor. (Not read, it is not written over: all of that would be lost.)
        const before = stored.has(id)
          ? await d.flow(id, signal).catch((error: unknown) => {
              if (signal?.aborted) throw error;
              throw new Error(`the flow could not be read, so it was not changed: ${(error as Error)?.message ?? String(error)}`);
            })
          : null;
        if (stored.has(id) && !isRecord(before)) throw new Error('the flow could not be read, so it was not changed: what is stored under its id is not a flow');
        const kept: Record<string, unknown> = isRecord(before) ? { ...before } : {};
        const was = readGraph(kept);
        const placed = new Map<string, { x: number; y: number }>();
        for (const n of was.nodes) if (n.position) placed.set(n.id, n.position);
        const settings: string[] = [];
        const stays: string[] = [];
        const notes: string[] = [];
        const wiredTo = (id: string, by: FlowEdge[]) => new Set(by.filter((e) => e.target === id).map((e) => e.targetHandle));
        const laid = nodes.map((n) => {
          const wired = wiredTo(n.id, edges);
          const old = was.nodes.find((w) => w.id === n.id && w.type === n.type);
          const stored = old && { data: old.data, wired: wiredTo(n.id, was.edges) };
          const filled = withDefaults(n, wired, stored);
          const counted = countInputs({ ...n, data: filled.data }, wired, stored);
          const added = counted.setting ? [...filled.settings, counted.setting] : filled.settings;
          if (added.length) settings.push(`${n.id}: ${added.join(', ')}`);
          if (filled.kept.length) stays.push(`${n.id}: ${filled.kept.join(', ')}`);
          for (const note of [filled.note, counted.note]) if (note) notes.push(note);
          const position = n.position ?? placed.get(n.id);
          return { ...n, data: counted.data, ...(position ? { position } : {}) };
        });
        // (what the stored flow has already, an older node type or handle, is the person's: only what this adds is held against it)
        const known = new Set(checkFlow(was.nodes, was.edges));
        const problems = checkFlow(laid, edges).filter((p) => !known.has(p));
        if (problems.length) throw new Error(`the flow was not written:\n- ${problems.join('\n- ')}`);
        const tool = isRecord(input.tool) && typeof input.tool.name === 'string' ? { name: input.tool.name, description: String(input.tool.description ?? '') } : null;
        if (zone === '') delete kept.timeZone;
        await d.putFlow(id, { ...kept, name, ...(tool ? { oaiyTool: tool } : {}), ...(zone ? { timeZone: zone } : {}), nodes: layOut(nameTemplateInputs(laid, edges), edges), edges }, signal);
        const listing = (of: string[]) => (of.join('; ').length > 800 ? `${of.join('; ').slice(0, 800)}… (flow_read shows them all)` : of.join('; '));
        const inputs = laid.filter((n) => n.type.startsWith('input_')).map((n) => String(n.data.label ?? n.id));
        // A tool: it is the agent's from its next step.
        if (tool) await toolsChanged().catch(() => {});
        return `Wrote flow ${id} ("${name}"): ${nodes.length} nodes, ${edges.length} edges${inputs.length ? `; its inputs: ${inputs.join(', ')}` : ''}. It is in the flow editor now${tool ? `, and ${tool.name} is one of your tools from your next step` : ''}.${settings.length ? ` Settings you left out were filled in: ${listing(settings)}.` : ''}${stays.length ? ` Settings you left out were kept as they were stored: ${listing(stays)}.` : ''}${notes.map((n) => ` ${n}.`).join('')} Run it with flow_run.`;
      },
    },
    {
      spec: {
        name: 'flow_run',
        description: 'Run a stored flow on OAIY Desktop and wait for what it returns (up to 10 minutes: one that loads picture or video models takes minutes). input: its inputs by their labels.',
        parameters: { type: 'object', required: ['id'], properties: { id: { type: 'string' }, input: { type: 'object', description: 'The inputs, by label' } } },
      },
      run: async (input, signal) => {
        const result = await connected(desktop).runFlow(String(input.id), isRecord(input.input) ? input.input : {}, FLOW_TOOL_WAIT_MS, signal);
        return runOutcome(result);
      },
    },
    {
      spec: {
        name: 'flow_run_status',
        description: `How a run of a flow stands (queued, running, or how it ended), with what it returned or why it failed: one flow_run or a flow's tool was still waiting for${persons ? ', or one flow_runs lists' : ''}.`,
        parameters: { type: 'object', required: ['id'], properties: { id: { type: 'string', description: "The run's id" }, waitSeconds: { type: 'integer', description: 'Wait up to this long for it to end (at most 600; default: answer at once)' } } },
      },
      run: async (input, signal) => {
        const id = String(input.id);
        const wait = Math.min(Math.max(0, Number(input.waitSeconds) || 0) * 1000, FLOW_TOOL_WAIT_MS);
        const d = connected(desktop);
        const run = await runOf(d, id, signal);
        return runReport(id, wait ? await d.followRun(id, wait, signal, undefined, run) : run);
      },
      waited: (input, result) => Number(input.waitSeconds) > 0 && /^Run \S+ of flow \S+ (?:is running|has not started)/.test(result),
    },
    {
      spec: { name: 'flow_run_stop', description: 'Stop a run of a flow, by its id: one still waiting never starts, one that is going is asked to stop.', parameters: { type: 'object', required: ['id'], properties: { id: { type: 'string', description: "The run's id" } } } },
      run: async (input, signal) => {
        const id = String(input.id);
        const d = connected(desktop);
        const run = await runOf(d, id, signal);
        const which = `Run ${id} of flow ${String(run.flowId ?? '?')}`;
        if (run.status !== 'queued' && run.status !== 'running') return `${which} had already ended (${stateOf(run)}).`;
        // (a run another program or a trigger asked for is a change to OAIY; its own it may always stop)
        if (run.callerProduct !== APP_PRODUCT) await mayChange(d, signal);
        if (!(await d.cancelRun(id))) throw new Error(`${which} could not be stopped: see how it stands with flow_run_status`);
        // (one that waited may have begun before the desktop was asked: looked at again, rather than said never to start)
        const now = run.status === 'queued' ? await d.flowRun(id, signal).catch(() => run) : run;
        return now.status !== 'running' && !now.startedAt ? `${which} will not start.` : `${which} was asked to stop: a step it is in the middle of may finish first (flow_run_status says when it has).`;
      },
    },
    {
      spec: {
        name: 'flow_runs',
        description: 'The latest runs of the flows on this computer, whoever started them (you, the person, a trigger, an app), the newest first: id, flow, state, when, and why one failed. flow_run_status with an id shows what a run returned.',
        parameters: { type: 'object', properties: { flow: { type: 'string', description: "One flow's runs only, by the flow's id" }, failed: { type: 'boolean', description: 'Only runs that failed or ran out of time' }, limit: { type: 'integer', description: `How many (default ${RUNS_LISTED}, at most 100)` } } },
      },
      run: async (input, signal) => {
        const flow = typeof input.flow === 'string' ? input.flow.trim() : '';
        const limit = Math.min(Math.max(1, Math.floor(Number(input.limit) || RUNS_LISTED)), 100);
        const { runs, more } = await connected(desktop).flowRuns({ ...(flow ? { flowId: flow } : {}), ...(input.failed === true ? { states: FAILED_STATES } : {}), limit }, signal);
        if (!runs.length) return `No ${input.failed === true ? 'failed ' : ''}runs${flow ? ` of flow ${flow}` : ''} are kept.`;
        const lines = runs.map((r) => {
          const by = isRecord(r.caller) && r.caller.label ? String(r.caller.label) : String(r.callerProduct ?? '');
          return `${String(r.runId)}: ${String(r.flowId ?? '?')} ${stateOf(r)}${[timesOf(r), by && `asked by ${by}`].filter(Boolean).map((x) => `, ${x}`).join('')}${errorOf(r) ? `: ${errorOf(r).slice(0, 300)}` : ''}`;
        });
        return `${lines.join('\n')}${more ? '\n[there are older ones: ask for more with limit, or for one flow\'s]' : ''}`;
      },
    },
  ];
  return persons ? tools : tools.filter((t) => t.spec.name !== 'flow_write' && t.spec.name !== 'flow_runs');
}
