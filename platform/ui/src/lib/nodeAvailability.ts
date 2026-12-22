/**
 * Which service-driven nodes the palette offers, and what a node on the
 * canvas says when the service it uses is not there.
 *
 * In OAIY's window the palette shows a media node (Image Gen, Music Gen, 3D
 * Model, …) only when something installed can run it: an OAIY engine model of
 * its kind whose files are here, an installed desktop service (a Python rig,
 * ComfyUI …) tagged for it, or one of the user's own services tagged for it.
 * No music model and no music service → no Music Gen in the palette. It asks
 * only once the desktop's list has answered, so nothing is hidden on a guess,
 * and it follows the list as it changes (installing a model shows its node).
 *
 * Outside OAIY (the plain web editor) the palette keeps its own rules: the
 * typed AI nodes stay folded into Service Call + a preset, as before, and the
 * new service nodes appear only when a service is tagged for them.
 *
 * The nodes that only work with OAIY Desktop behind the editor (the browser
 * nodes, Ask the Agent, Folder input) follow the same rule by where the editor
 * is (lib/caps.ts): offered where a desktop is behind it (OAIY's window, or a
 * tab linked to one), left out of the palette where none is.
 *
 * A node already in a flow is never hidden or dropped: it is registered
 * either way, opens and compiles, and says what is missing on the node.
 */
import type { CustomService } from 'oaiy-core/modules/core-service/examples';
import { whyMissing, type FeatureId } from '@oaiy/shared/capabilities/features';
import {
  ENGINE_KIND_LABEL,
  NODE_ENGINE_KIND,
  describeService,
  engineDefault,
  isOaiyServiceId,
  resolveService,
  servesNode,
} from 'oaiy-core/modules/core-service/contract';

/** Nodes that run on a service (their palette entry depends on one being there). */
export const SERVICE_NODE_TYPES: ReadonlySet<string> = new Set(Object.keys(NODE_ENGINE_KIND));

/**
 * Typed nodes the plain web editor keeps out of its palette (Service Call +
 * a preset stands in for them there). In OAIY they show when they can run.
 */
export const WEB_TYPED_NODE_IDS: ReadonlySet<string> = new Set([
  'ai_llm',
  'image_gen',
  'video_gen',
  'text_to_speech',
  'music_gen',
  'speech_to_text',
]);

/** The service a node uses when none is picked: the new nodes default to the engine. */
export const DEFAULT_SERVICE: Readonly<Record<string, string>> = {
  sound_effect: 'engine:sound',
  model_3d: 'engine:model3d',
  background_removal: 'engine:background',
  image_upscale: 'engine:upscale',
};

/** `data.service` values that are the node's own request code, not a preset. */
const LEGACY_SERVICE_VALUES: ReadonlySet<string> = new Set(['ace-step', 'heartmula', 'qwen3-tts', 'chatterbox-tts']);

const KIND_LABEL = ENGINE_KIND_LABEL;

/**
 * The nodes that need OAIY Desktop, and the feature each needs (shared/capabilities/features.ts). `browser_request` is not one:
 * it is a plain HTTP request, made by the page.
 */
export const DESKTOP_NODE_FEATURE: Readonly<Record<string, FeatureId>> = {
  browser_session: 'browserNodes',
  browser_page: 'browserNodes',
  browser_extract: 'browserNodes',
  browser_action: 'browserNodes',
  ask_agent: 'askAgent',
  input_folder: 'inputFolder',
};

export interface AvailabilityEnv {
  /** In OAIY's window (`window.__OAIY_DESKTOP__`). */
  inOaiy: boolean;
  /**
   * Which of the desktop's features are on here (lib/caps.ts). Absent: all are, as they were before the editor knew where it was.
   * A node that needs one that is off is not offered, and says what it needs.
   */
  features?: Readonly<Partial<Record<FeatureId, boolean>>>;
  /** The desktop's list has answered at least once. */
  loaded: boolean;
  /** The user's own services (`oaiy.customServices`). */
  custom: CustomService[];
  /** The desktop's services and OAIY's engine (`oaiy.desktopServices`). */
  desktop: CustomService[];
}

/**
 * Whether a service is offered in lists (the palette and the Service
 * dropdowns): the user's own, OAIY's engine (its models that are switched on
 * and on disk), and desktop services in use (running, or set to start with
 * OAIY). An installed one that is stopped is left out, but still resolves,
 * so a flow that uses it runs as before.
 */
export function isListed(s: CustomService): boolean {
  return s.group !== 'desktop' || s.inUse !== false;
}

/** The feature of the desktop's that node type `id` needs and this editor does not have, or null. */
function missingFeature(id: string, env: AvailabilityEnv): FeatureId | null {
  const feature = DESKTOP_NODE_FEATURE[id];
  return feature && env.features?.[feature] === false ? feature : null;
}

/** Whether the palette offers node type `id`. */
export function paletteShowsNode(id: string, env: AvailabilityEnv): boolean {
  if (missingFeature(id, env)) return false;
  if (!SERVICE_NODE_TYPES.has(id)) return true;
  const all = [...env.custom, ...env.desktop].filter(isListed);
  if (env.inOaiy) return env.loaded && servesNode(all, id as never);
  if (WEB_TYPED_NODE_IDS.has(id)) return false;
  return servesNode(all, id as never);
}

/** What `engine:<kind>[:<model>]` / `voice:*` names, for a message (a paired worker's model by its name and computer). */
function describeOaiyId(id: string, list: CustomService[]): { kind: string; model: string } {
  const [, kind = '', ...rest] = id.split(':');
  if (id.startsWith('voice:')) return { kind: 'transcription', model: rest.join(':') };
  return { kind, model: rest.length ? describeService(id, list).text : '' };
}

/**
 * What a node on the canvas says about its service, or null when all is well
 * (or when the desktop has not answered yet, so nothing is claimed missing on
 * a guess). Covers the service-driven nodes and Service Call.
 */
export function nodeNotice(nodeType: string, data: Record<string, unknown>, env: AvailabilityEnv): string | null {
  return nodeNoticeDetail(nodeType, data, env)?.text ?? null;
}

/**
 * `nodeNotice`, with the few words a folded card shows beside its warning mark (`short`): the whole notice is on the
 * mark, on the expanded card and in Properties.
 */
export function nodeNoticeDetail(nodeType: string, data: Record<string, unknown>, env: AvailabilityEnv): { text: string; short: string } | null {
  const missing = missingFeature(nodeType, env);
  if (missing) return { text: `${whyMissing(missing)} Connect it in Settings → Services, or use another node.`, short: 'Needs OAIY Desktop' };
  if (!SERVICE_NODE_TYPES.has(nodeType) && nodeType !== 'service_call') return null;
  const picked = typeof data.service === 'string' ? data.service.trim() : '';
  const id = picked || DEFAULT_SERVICE[nodeType] || '';
  if (!id || LEGACY_SERVICE_VALUES.has(id)) return null;
  const found = resolveService(id, { custom: env.custom, desktop: env.desktop });
  // A paired worker's model is there, but its computer does not answer now (OAIY Network): said, as a run would fail.
  if (found?.nodeId && found.ready === false) {
    const { text, worker } = describeService(found.id, env.desktop);
    return {
      text: `“${text.replace(/ on .*$/, '')}” runs on ${worker}, which does not answer now (OAIY Network). Check it in OAIY → Networking, or pick another model.`,
      short: `${worker} is offline`,
    };
  }
  if (found) return null;
  if (isOaiyServiceId(id)) {
    if (!env.inOaiy) return { text: 'This uses OAIY\'s own engine, which flows reach in the OAIY app. Open the flow there, or pick another service.', short: 'Runs in the OAIY app only' };
    if (!env.loaded) return null;
    if (id.startsWith('voice:')) {
      return { text: 'OAIY Voice is not installed, so nothing here writes out recordings. Install it in OAIY → Services, or pick another service.', short: 'OAIY Voice is not installed' };
    }
    const { kind, model } = describeOaiyId(id, env.desktop);
    const what = KIND_LABEL[kind] || `${kind} model`;
    return model
      ? { text: `The ${what} “${model}” is not installed in OAIY's engine (or its files are missing). Add it in OAIY → Engines, or pick another service.`, short: `“${model}” is not installed` }
      : { text: `OAIY's engine has no ${what} installed. Add one in OAIY → Engines, or pick another service (your own Python rigs are in OAIY → Services).`, short: `No ${what} installed` };
  }
  if (id.startsWith('companion:')) {
    if (!env.loaded) return null;
    const name = id.slice('companion:'.length);
    return { text: `The service “${name}” is not installed in OAIY. Install it in OAIY → Services, or pick another service.`, short: `“${name}” is not installed` };
  }
  return { text: `The service “${id}” is not in this editor's services. Add it in Settings → Services, or pick another service.`, short: `“${id}” is not in your services` };
}

/**
 * What a node says that works in the flow and not in a run started here, or null: a run from the editor is the page's
 * own, and a page cannot list a folder. (Folder Input was offered in OAIY's window, and its run failed telling the person
 * to use the desktop app they were in.) The Agent's runs and a trigger's list only what is in the flow's own files: they
 * have outside input (the node host's `confineAbsolute`). Not where the node cannot be had at all: `nodeNotice` says that.
 */
export function editorRunNotice(nodeType: string | undefined, features: AvailabilityEnv['features']): string | null {
  if (nodeType !== 'input_folder' || features?.inputFolder === false) return null;
  return 'Folder Input works when the oaiy command runs this flow, or, for a folder among the flow’s own files, the Agent or a trigger, not when you press Run here. Type the folder’s full path: Browse gives only its name.';
}

/**
 * The service a node dropped from the palette starts with (in OAIY): the
 * engine's default for its kind, else the first service offered for it, else
 * none (the node's own default).
 */
export function initialServiceFor(nodeType: string, env: AvailabilityEnv): string | null {
  if (!SERVICE_NODE_TYPES.has(nodeType)) return null;
  const all = [...env.desktop, ...env.custom].filter((s) => s.nodeTypes?.includes(nodeType as never));
  // (a paired worker's model that does not answer now is not started on)
  const engine = all.filter((s) => s.group === 'engine' && s.ready !== false);
  // `engine:<kind>` follows the default set in OAIY → Engines, where there is one: where only a paired worker has
  // a model of the kind (not chosen as the default), `engine:<kind>` names nothing, and the node starts on that model.
  const kind = engine[0]?.kind;
  const byDefault = kind ? engineDefault(all, kind) : null;
  if (kind && kind !== 'transcription' && byDefault && byDefault.ready !== false) return `engine:${kind}`;
  const pick = engine.find((s) => !s.nodeId) ?? engine[0] ?? all.find((s) => s.group !== 'engine' && s.ready !== false);
  return pick ? pick.id : null;
}

/**
 * The node a service dropped from the palette becomes: the typed node it is
 * offered for first (Music Gen for an engine music model), when it runs as
 * a contract and that node is registered; otherwise Service Call.
 */
export function nodeTypeForService(service: CustomService | null, isRegistered: (type: string) => boolean): string {
  const typed = service?.nodeTypes?.find((t) => t !== 'service_call');
  if (service && typed && (service.group === 'engine' || service.output) && isRegistered(typed)) return typed;
  return 'service_call';
}
