/**
 * What of the canvas is saved with a flow, and whether a flow differs from the one last saved.
 *
 * The two go together. The comparison once left out a step's model, address, provider and key, because the project's
 * defaults are written into those fields for show and an opened flow must not count as edited. So a person's own
 * change to one of them was not saved either, while the header said Saved. Now the defaults a step was shown are
 * noted on the step (`_inheritedDefaults`), exactly those are left out of what is saved, and everything that is saved
 * is compared.
 */

import type { Node, Edge } from '@xyflow/react';
import type { NodeType, ProjectSettings, WorkflowGraph } from 'oaiy-core';
import { getModuleLoader } from 'oaiy-core';
import { withoutProviderSeeds } from './NodeDefaults';
import { RUN_OUTPUT_FIELDS } from './runOutputs';
import { PERSISTENT_UNDERSCORE_FIELDS } from './WorkflowIO';

/** The largest text or file one field of a step keeps with the flow, in characters: about 3 MB of picture. */
export const KEPT_CHARS = 4 * 1024 * 1024;

/** On a step of the canvas: the project's defaults it was shown, by field. Never saved. */
export const INHERITED = '_inheritedDefaults';

const blank = (value: unknown): boolean => value === undefined || value === null || String(value).trim() === '';

/** The project's defaults a step takes for the fields it says nothing in, or null where it has its own. */
function defaultsFor(type: string, data: Record<string, unknown>, settings: ProjectSettings): Record<string, unknown> | null {
  switch (type) {
    case 'ai_llm':
    case 'terminal_ai_control':
      if (!blank(data.endpoint) || !blank(data.model) || !blank(data.provider)) return null;
      return {
        endpoint: settings.defaultAIEndpoint || '',
        model: settings.defaultAIModel || '',
        // A flow can inherit its provider while naming its own key. The compiler
        // also accepts the older apiKey field when there is no key constant.
        ...(blank(data.apiKeyConstant) && blank(data.apiKey) ? { apiKeyConstant: settings.defaultAIApiKeyConstant || '' } : {}),
        provider: settings.defaultAIProvider || 'huggingface',
      };
    case 'image_gen':
      if (!blank(data.endpoint) || !blank(data.apiFormat)) return null;
      return {
        endpoint: settings.defaultImageEndpoint || '',
        // (a model alone is one the person picked, saved without the provider it was picked for: kept)
        ...(blank(data.model) ? { model: settings.defaultImageModel || '' } : {}),
        ...(blank(data.apiKeyConstant) ? { apiKeyConstant: settings.defaultImageApiKeyConstant || '' } : {}),
        apiFormat: settings.defaultImageProvider || 'wan2gp',
      };
    case 'video_gen':
      if (!blank(data.endpoint)) return null;
      return {
        endpoint: data.apiFormat === 'wan2gp' ? 'http://127.0.0.1:8773' : settings.defaultVideoEndpoint || 'http://localhost:8188',
      };
    case 'comfyui_free_memory':
      if (!blank(data.comfyuiUrl)) return null;
      return { comfyuiUrl: settings.defaultVideoEndpoint || 'http://127.0.0.1:8188' };
    default:
      return null;
  }
}

/** A flow as the canvas shows it: a step with no provider of its own shows the project's. They are not saved with it. */
export function withInheritedDefaults(graph: WorkflowGraph, settings: ProjectSettings | undefined): WorkflowGraph {
  if (!settings) return graph;
  return {
    ...graph,
    nodes: graph.nodes.map((node) => {
      // A node with a service picked (OAIY's engine, one of the desktop's or the person's own) takes its address and
      // model from it: given the project's default endpoint here as well, that endpoint won over the service when the
      // flow compiled, and a flow on `engine:llm` called Ollama on localhost:11434.
      // (and an AI LLM node saved with Ollama's defaults under its service has them left out: utils/NodeDefaults.ts)
      if ((node.type === 'ai_llm' || node.type === 'image_gen' || node.type === 'video_gen')
        && typeof node.data.service === 'string' && node.data.service.trim()) {
        return withoutProviderSeeds([node])[0];
      }
      const inherited = defaultsFor(node.type, node.data, settings);
      return inherited ? { ...node, data: { ...node.data, ...inherited, [INHERITED]: inherited } } : node;
    }),
  };
}

/**
 * A step's data without the defaults it was shown. All of them or none: they name one provider together, so once the
 * person has changed one (another model) the rest are what that choice was made for, and a model saved without its
 * provider opened again on another provider.
 */
function withoutInherited(data: Record<string, unknown>): Record<string, unknown> {
  const inherited = data[INHERITED] as Record<string, unknown> | undefined;
  if (!inherited) return data;
  const own = { ...data };
  delete own[INHERITED];
  const fields = Object.keys(inherited);
  if (fields.some((field) => (own[field] ?? '') !== (inherited[field] ?? ''))) return own;
  for (const field of fields) delete own[field];
  return own;
}

/** A picture, clip or sound as text: a data: URL, or bare base64 known by the format's first bytes (`b64_json`). */
export function isMedia(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(isMedia);
  if (typeof value !== 'string') return false;
  return /^data:(image|video|audio)\//i.test(value) || (value.length > 4096 && /^(iVBORw0KGgo|\/9j\/|R0lGOD|UklGR)/.test(value));
}

/** How much text a field holds. */
function charsOf(value: unknown): number {
  if (typeof value === 'string') return value.length;
  return Array.isArray(value) ? value.reduce<number>((sum, v) => sum + charsOf(v), 0) : 0;
}

/**
 * Why a field of a step is not saved with the flow, or null when it is:
 *
 * - `run`: a run's result (the picture an Output shows). It comes back on the next run, and a few of them fill this
 *   browser's storage. The canvas keeps it for the session.
 * - `size`: what the person put there, and more of it than storage can hold. They are told (`notKept`, below).
 *
 * Text is the person's whatever its length: a long document pasted into a step was once taken for a result, dropped
 * without a word, and gone on the next open.
 */
export function whyNotKept(type: string, key: string, value: unknown, data: Record<string, unknown>): 'run' | 'size' | null {
  if (RUN_OUTPUT_FIELDS.has(key)) return 'run';
  const input = type.startsWith('input_');
  // (an input file's preview is the same picture again)
  if (input && key === 'imagePreview' && value === data.fileContent) return 'run';
  const given = (input && key === 'fileContent')
    || !!getModuleLoader().getNodeDefinition(type)?.properties?.some((property) => property.id === key);
  if (!given && isMedia(value)) return 'run';
  return charsOf(value) > KEPT_CHARS ? 'size' : null;
}

/** What of a canvas node's layout is kept with the flow: the group box it sits in, and a box's size. */
function layoutOf(n: Node): { parentId?: string; extent?: 'parent'; style?: { width?: number; height?: number } } {
  const out: { parentId?: string; extent?: 'parent'; style?: { width?: number; height?: number } } = {};
  if (n.parentId) out.parentId = n.parentId;
  if (n.extent === 'parent') out.extent = 'parent';
  if (n.type === 'group') {
    const style = (n.style ?? {}) as { width?: unknown; height?: unknown };
    const width = typeof n.width === 'number' ? n.width : typeof style.width === 'number' ? style.width : n.measured?.width;
    const height = typeof n.height === 'number' ? n.height : typeof style.height === 'number' ? style.height : n.measured?.height;
    if (typeof width === 'number' && typeof height === 'number') out.style = { width, height };
  }
  return out;
}

/** A field a step holds more in than is saved with a flow. */
export interface NotKept {
  nodeId: string;
  type: string;
  field: string;
}

/**
 * The flow saved from what is on the canvas: a run's results, temporary fields and the defaults a step was only shown
 * left out. (The same for what was opened, so an unchanged flow compares equal and is not rewritten.) With it, what the
 * person put into a step and could not be kept.
 */
export function savedGraphOf(nodes: readonly Node[], edges: readonly Edge[]): { graph: WorkflowGraph; notKept: NotKept[] } {
  const notKept: NotKept[] = [];
  const graph: WorkflowGraph = {
    nodes: nodes.map((n) => {
      const type = String(n.type);
      const data = withoutInherited(n.data);
      return {
        id: n.id,
        type: n.type as NodeType,
        data: Object.fromEntries(
          Object.entries(data).filter(([key, value]) => {
            // (temporary underscore fields, like _status; a macro's link and an open card stay)
            if (key.startsWith('_') && !PERSISTENT_UNDERSCORE_FIELDS.includes(key)) return false;
            const why = whyNotKept(type, key, value, data);
            if (why === 'size') notKept.push({ nodeId: n.id, type, field: key });
            return why === null;
          }),
        ),
        position: n.position,
        // A grouped node's box (Ctrl+G), and a box's size: kept, or the group falls apart on reload.
        ...layoutOf(n),
      };
    }),
    edges: edges.map((e) => ({
      source: e.source,
      target: e.target,
      sourceHandle: e.sourceHandle || undefined,
      targetHandle: e.targetHandle || undefined,
    })),
  };
  return { graph, notKept };
}

/** The fields the project's defaults fill: left blank or left out, a step has none of its own. */
const PROVIDER_FIELDS: ReadonlySet<string> = new Set(['endpoint', 'model', 'apiKeyConstant', 'provider', 'apiFormat', 'comfyuiUrl']);

/**
 * A saved flow as a string to compare: two flows are the same when theirs is. Positions are whole pixels, so a drag or
 * Tidy counts and a rounding does not. `layout: false` leaves out what only the canvas shows (where a step is, whether
 * its card is open): a macro moved about is still the macro it was.
 */
export function savedGraphKey(graph: WorkflowGraph, { layout = true }: { layout?: boolean } = {}): string {
  const nodes = graph.nodes.map((n) => ({
    id: n.id,
    type: n.type,
    ...(layout
      ? {
          position: n.position ? { x: Math.round(n.position.x), y: Math.round(n.position.y) } : undefined,
          parentId: n.parentId,
          size: n.style ? [Math.round(n.style.width ?? 0), Math.round(n.style.height ?? 0)] : undefined,
        }
      : {}),
    data: Object.fromEntries(
      Object.entries(n.data || {}).filter(([key, value]) => {
        if (RUN_OUTPUT_FIELDS.has(key)) return false;
        if (PROVIDER_FIELDS.has(key)) return !blank(value);
        // (a card is folded unless it says it is open)
        if (key === '_collapsed') return layout && value === false;
        return !key.startsWith('_') || PERSISTENT_UNDERSCORE_FIELDS.includes(key);
      }).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)),
    ),
  }));
  nodes.sort((a, b) => a.id.localeCompare(b.id));

  const edges = graph.edges.map((e) => [e.source, e.target, e.sourceHandle || null, e.targetHandle || null]);
  edges.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));

  return JSON.stringify({ nodes, edges });
}
