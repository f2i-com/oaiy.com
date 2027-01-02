/**
 * The tools a model is offered, where it was trained on others than OAIY's: a model that knows `bash` and
 * `private_browser` is given those, by those names, and each runs the tool of OAIY's that does the same.
 *
 * A tool set is a list and nothing more: it gives a tool its name, its words and its parameters, and says which of OAIY's
 * tools runs it. It can run nothing OAIY's Agent could not, and every check that tool has (the sandbox, `/internet`, Plan
 * Mode, the person's flows, a form's approval) holds for it, as it is the same tool that runs. OAIY brings the sets in
 * [`BUILT_IN`]; any other is the model's own, an `oaiy-tools.json` beside its files or the one chosen for it in Engines
 * (docs/TOOL-SETS.md).
 */
import type { ToolCall, ToolSpec } from './protocol';

/** How a call of the model's becomes one of OAIY's. */
interface Mapping {
  /** OAIY's tool. */
  runs: string;
  /** The model's argument -> OAIY's. Any other goes by its own name. */
  rename?: Record<string, string>;
  /** Arguments it is always given. */
  set?: Record<string, unknown>;
}

export interface ToolSetTool extends Mapping {
  name: string;
  description: string;
  parameters: ToolSpec['parameters'];
  /** An argument whose value says more of how it runs (`action`), and what for each value. */
  by?: string;
  cases?: Record<string, Partial<Mapping>>;
}

type Sampling = { temperature?: number; top_p?: number };

export interface ToolSet {
  name: string;
  /** What the model is told of them, in its instructions. */
  notes?: string;
  /** How the model is to be sampled, where its server can be asked; `coding`: what is otherwise while it builds an app or a page. */
  sampling?: Sampling & { coding?: Sampling };
  /** Whether it may find and run OAIY's other tools too (find_tools, use_tool): yes unless it says no. */
  others: boolean;
  tools: ToolSetTool[];
}

const NAME = /^[A-Za-z_][A-Za-z0-9_.-]{0,63}$/;
const MAX_TOOLS = 64;
const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** A tool set from a list someone wrote, or what is wrong with it. */
export function parseToolSet(value: unknown): ToolSet | { error: string } {
  const wrong = (error: string) => ({ error });
  if (!isRecord(value)) return wrong('it is not a list of tools ({"tools": [...]})');
  if (!Array.isArray(value.tools) || !value.tools.length) return wrong('it has no "tools"');
  if (value.tools.length > MAX_TOOLS) return wrong(`it has ${value.tools.length} tools: ${MAX_TOOLS} at most`);
  const text = (v: unknown, most: number) => (typeof v === 'string' ? v.trim().slice(0, most) : '');
  const mapping = (v: Record<string, unknown>, where: string): Partial<Mapping> | string => {
    if (v.runs !== undefined && (typeof v.runs !== 'string' || !NAME.test(v.runs))) return `${where}: "runs" is not the name of a tool`;
    if (v.rename !== undefined && (!isRecord(v.rename) || Object.values(v.rename).some((x) => typeof x !== 'string'))) return `${where}: "rename" is not {"theirs": "OAIY's"}`;
    if (v.set !== undefined && !isRecord(v.set)) return `${where}: "set" is not {"argument": value}`;
    return { ...(v.runs ? { runs: v.runs } : {}), ...(v.rename ? { rename: v.rename as Record<string, string> } : {}), ...(v.set ? { set: v.set } : {}) };
  };
  const tools: ToolSetTool[] = [];
  for (const [i, t] of value.tools.entries()) {
    if (!isRecord(t) || typeof t.name !== 'string' || !NAME.test(t.name)) return wrong(`tool ${i + 1} has no name a model can call (letters, digits, _ . -)`);
    if (tools.some((x) => x.name === t.name)) return wrong(`there are two tools named ${t.name}`);
    const own = mapping(t, t.name);
    if (typeof own === 'string') return wrong(own);
    if (!own.runs) return wrong(`${t.name}: say which of OAIY's tools runs it ("runs")`);
    const parameters = t.parameters ?? { type: 'object', properties: {} };
    if (!isRecord(parameters) || (parameters.type !== undefined && parameters.type !== 'object')) return wrong(`${t.name}: "parameters" is not a JSON Schema of an object`);
    const cases: Record<string, Partial<Mapping>> = {};
    if (t.cases !== undefined) {
      if (typeof t.by !== 'string' || !isRecord(t.cases)) return wrong(`${t.name}: "cases" needs "by", the argument whose value picks one`);
      for (const [key, c] of Object.entries(t.cases)) {
        const one = isRecord(c) ? mapping(c, `${t.name}, ${key}`) : `${t.name}, ${key}: not a case`;
        if (typeof one === 'string') return wrong(one);
        cases[key] = one;
      }
    }
    tools.push({ name: t.name, description: text(t.description, 2000) || t.name, parameters: { ...parameters, type: 'object' } as ToolSpec['parameters'], ...(own as Mapping), ...(t.cases !== undefined ? { by: t.by as string, cases } : {}) });
  }
  const between = (v: unknown, low: number, high: number) => (typeof v === 'number' && v >= low && v <= high ? v : undefined);
  const sampled = (v: unknown): Sampling => {
    const [temperature, top_p] = isRecord(v) ? [between(v.temperature, 0, 2), between(v.top_p, 0, 1)] : [];
    return { ...(temperature !== undefined ? { temperature } : {}), ...(top_p !== undefined ? { top_p } : {}) };
  };
  const coding = isRecord(value.sampling) ? sampled(value.sampling.coding) : {};
  const sampling = { ...sampled(value.sampling), ...(Object.keys(coding).length ? { coding } : {}) };
  return {
    name: text(value.name, 60) || 'its own',
    ...(text(value.notes, 4000) ? { notes: text(value.notes, 4000) } : {}),
    ...(Object.keys(sampling).length ? { sampling } : {}),
    others: value.others !== false,
    tools,
  };
}

/** What a tool of OAIY's takes beside what its parameters say: a checklist as other agents write one (`readPlan`). */
const TAKES_TOO: Record<string, readonly string[] | undefined> = { update_plan: ['plan', 'todos'] };

/** Every tool of OAIY's that `tool` may run. */
export function runsOf(tool: ToolSetTool): string[] {
  return [...new Set([tool.runs, ...Object.values(tool.cases ?? {}).flatMap((c) => (c.runs ? [c.runs] : []))])];
}

/** The set's tools as the model is given them: those of which what runs them is there (`usable`). */
export function setSpecs(set: ToolSet, usable: ReadonlySet<string>): ToolSpec[] {
  return set.tools.filter((t) => runsOf(t).some((name) => usable.has(name))).map(({ name, description, parameters }) => ({ name, description, parameters }));
}

/**
 * A call of one of the set's tools as the call of OAIY's that runs it (null: it is none of the set's). Arguments that
 * tool does not have (`specs`) are left out: the model was trained on them, and they mean nothing here.
 */
export function ownCall(set: ToolSet, call: ToolCall, specs: readonly ToolSpec[]): ToolCall | null {
  const tool = set.tools.find((t) => t.name === call.name);
  if (!tool) return null;
  const one = tool.by && tool.cases ? tool.cases[String(call.input[tool.by] ?? '')] : undefined;
  const runs = one?.runs ?? tool.runs;
  const rename = { ...tool.rename, ...one?.rename };
  const has = specs.find((s) => s.name === runs)?.parameters as { properties?: Record<string, unknown> } | undefined;
  const input: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(call.input)) {
    const name = Object.hasOwn(rename, key) ? rename[key]! : key;
    // (one that was given by its own name, or an earlier of two that mean the same, stays)
    if (value !== undefined && value !== null && value !== '' && (!has?.properties || Object.hasOwn(has.properties, name) || TAKES_TOO[runs]?.includes(name)) && !(name in input && name !== key)) input[name] = value;
    else if (value === '' && name === key && !(key in input)) input[key] = value;
  }
  return { ...call, name: runs, input: { ...input, ...tool.set, ...one?.set } };
}

const s = { type: 'string' } as const;
const n = { type: 'integer' } as const;
const b = { type: 'boolean' } as const;
const params = (properties: Record<string, unknown>, ...required: string[]) => ({ type: 'object', properties, ...(required.length ? { required } : {}) }) as ToolSpec['parameters'];

/**
 * Ajax's: the names and arguments it was trained to call (those of the tools of Odysseus, the app it was made for), each
 * described as what runs it here does it.
 */
const AJAX: ToolSet = {
  name: 'ajax',
  others: true,
  // (1.0 is what Ajax's makers start it with; 0.6 for web pages is what those of Qwen3.5 9B, which it is made from, say)
  sampling: { temperature: 1, top_p: 0.95, coding: { temperature: 0.6 } },
  notes:
    'bash and python run in a sandbox on the project\'s files: nothing can be installed there, and python has the standard library\'s common modules only. Files are the project\'s, "/" its root. web_search finds pages and web_fetch reads them; use private_browser only for a page that has to be used or that web_fetch cannot read. Say where facts from the web came from.',
  tools: [
    { name: 'bash', runs: 'sandbox_shell', description: 'Run a shell command on the project\'s files: pipes, redirects, grep, sed, awk, find, jq, git (local), zip and the like. The folder and variables stay as they are between calls.', parameters: params({ command: s }, 'command') },
    { name: 'python', runs: 'code_run', set: { language: 'python' }, description: 'Run Python 3 code, for sums, data and files. Print what you want to see.', parameters: params({ code: s }, 'code') },
    { name: 'web_search', runs: 'web_search', rename: { time_filter: 'period' }, description: 'Search the web: titles, addresses and summaries. time_filter keeps to recent results.', parameters: params({ query: s, time_filter: { ...s, enum: ['day', 'week', 'month', 'year'] } }, 'query') },
    { name: 'web_fetch', runs: 'web_fetch', description: 'Read a web page as text, or up to five at once with urls. query gives only the parts that speak of it.', parameters: params({ url: s, urls: { type: 'array', items: s }, query: s }) },
    {
      name: 'private_browser',
      runs: 'browser',
      rename: { selector: 'target', value: 'text', find: 'text' },
      by: 'action',
      cases: { snapshot: { set: { action: 'look' } } },
      description:
        'Use a real browser, signed in nowhere unless the user chose their own Chrome: open a page (url), snapshot (what is on it, each control with its ref), read (all of its text), find (text), click (target), fill (target, text), press (key), scroll (direction), wait (for text), screenshot, close. target is a ref from the last snapshot, such as @e12. For what has no ref: screenshot, then click with x and y, its place on that picture (0 to 1000 each way).',
      parameters: params({ action: { ...s, enum: ['open', 'snapshot', 'read', 'find', 'click', 'fill', 'press', 'scroll', 'wait', 'screenshot', 'close'] }, url: s, target: s, text: s, key: s, direction: { ...s, enum: ['up', 'down', 'left', 'right'] }, amount: { type: 'number' }, x: { type: 'number' }, y: { type: 'number' } }, 'action'),
    },
    { name: 'read_file', runs: 'read_file', description: 'Read a text file, its lines numbered from 1 (400 at most a call: go on with offset). Read a file before you change it.', parameters: params({ path: s, offset: n, limit: n }, 'path') },
    { name: 'write_file', runs: 'write_file', description: 'Create a file, or replace one you have read.', parameters: params({ path: s, content: s }, 'path', 'content') },
    { name: 'edit_file', runs: 'edit_file', description: 'Replace old_string, exactly as it is in a file you have read, with new_string: where it is once, or everywhere with replace_all.', parameters: params({ path: s, old_string: s, new_string: s, replace_all: b }, 'path', 'old_string', 'new_string') },
    { name: 'grep', runs: 'grep', description: 'Search the files\' text with a regular expression.', parameters: params({ pattern: s, path: s, glob: s, ignore_case: b, max_results: n }, 'pattern') },
    { name: 'glob', runs: 'glob', description: 'Find files by name, such as src/**/*.ts.', parameters: params({ pattern: s, path: s }, 'pattern') },
    { name: 'ls', runs: 'list_files', description: 'List a folder.', parameters: params({ path: s }) },
    { name: 'inspect_media', runs: 'view_image', description: 'Look at a picture in the project.', parameters: params({ path: s }, 'path') },
    { name: 'update_plan', runs: 'update_plan', description: 'The checklist the user watches, for work of several steps: the whole list each time, a line a step ("- [x]" done, "- [>]" being done, "- [ ]" to do).', parameters: params({ plan: s }, 'plan') },
  ],
};

/** The sets OAIY brings, each with how its models are known by their names. */
const BUILT_IN: Record<string, { set: ToolSet; model: RegExp }> = {
  ajax: { set: AJAX, model: /(^|[^a-z])ajax([^a-z]|$)/i },
};

/** The set a model's name says it was trained on (the last part of it: `someone/Ajax-9B-GGUF`), or null. */
export function toolSetFor(model: string | undefined): ToolSet | null {
  const last = (model ?? '').replace(/[\\/]+$/, '').split(/[\\/]/).pop() ?? '';
  return Object.values(BUILT_IN).find((x) => x.model.test(last))?.set ?? null;
}

/** What Engines says of a model's tools (discovery's `tool_set`): a set's name, `oaiy` for none, a list, or what was wrong with one. */
export function chosenToolSet(said: unknown, model: string | undefined): ToolSet | null | { error: string } {
  if (said === undefined || said === null || said === '') return toolSetFor(model);
  if (said === 'oaiy') return null;
  if (typeof said === 'string') return Object.hasOwn(BUILT_IN, said) ? BUILT_IN[said]!.set : { error: `OAIY has no tool set called "${said}"` };
  if (isRecord(said) && typeof said.error === 'string') return { error: said.error };
  return parseToolSet(said);
}
