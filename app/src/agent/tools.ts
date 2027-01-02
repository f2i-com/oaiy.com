/**
 * The agent's tools. Everything happens inside the browser tab: files are the
 * project's virtual filesystem, code runs on the Zipp VM in a Worker, and
 * network requests go through the network gate.
 *
 * Editing rules adapted from softn Studio (Apache-2.0): a file must be read
 * before it is edited or replaced, an edit must match exactly once (or say
 * replace_all), and a file that changed since it was read is refused.
 */
import type { NetGate } from '../gate/netgate';
import { SandboxHost, globRegex, summarize } from '../sandbox/host';
import { runInSandbox } from '../sandbox/runner';
import { VfsError, normalizePath, parentOf, type Vfs } from '../vfs/vfs';
import type { FrameReview, ToolCall, ToolResult, ToolSpec, Turn, VideoReview } from './protocol';
import { appFiles, appHolding, appLabel, checkProject, describeApp, findApps, formatFindings, guideFor, importSoftn, isWebApp, logicSyntax, readManifest, resolveApp, softnAppOf } from '../softn/softn';
import { faultIsAt, sqlClock } from '../softn/webHabits';
import { previewActions, shorterWaits, WATCHED_AT_MOST } from './previewActions';
import type { AppUse } from './appUse';
import { VIEWPORTS, targetLabel, type PageReport, type PreviewAction, type PreviewResult, type PreviewTarget, type ModelView, type Problem, type Shot, type Viewport, type ViewportInfo } from '../preview/preview';
import { findPages, resolvePage } from '../preview/page';
import { findModels, isModelPath, resolveModel } from '../preview/model';
import { SMALL_APP_FILES, SMALL_APP_TAKES, checkEvents, describeExample, docsMap, installExample, listExamples, lookupComponents, readTopic, searchKnowledge } from '../softn/knowledge';
import { executeSqlite, inspectSqliteSchema, listSqliteDatabases, querySqlite, validateAppDatabases } from '../softn/sqlite';
import { DEFAULT_VIEW_SIZE, MAX_VIEW_SIZE, imageMimeFor, imageSize, viewImage, type ImagePart } from './images';
import { BROWSER, PICTURE_SIDE, WEB_SEARCH, useBrowser, webFetch, webSearch, type WebAccess, type WebContext, type WebSight } from './web';
import { DEFAULT_VIDEO_REVIEW_FRAMES, FRAME_KINDS, MAX_REDOS, MAX_REVIEW_FAILURES, MAX_VIDEO_REDOS, awaitingReview, contentHash, readReviews, reviewOf, storyFolder, writeReviews, type FrameKind } from './review';
import { VOICES_FILE, keepVoice, ownVoice, projectVoiceList, readProjectVoices, savedName, voiceFor, writeProjectVoices, type ProjectVoices } from './voices';
import { SOUNDTRACK_FORMATS, SPEECH_FORMATS, applyNoSubtitleDefaults, createVoice, defaultImageEditModel, defaultMediaModel, generate3dModel, generateImage, generateMusic, generateSoundEffect, generateSpeech, generateVideo, mediaBase, mediaReady, removeBackground, upscaleImage, upscaleVideo, type MediaFile, type MediaKind, type MediaSettings, type SpeechFormat } from './media';
import { maybeSpillOutput, safeTextSlice } from './spill';
import { applyPatchToVfs, nearestBlockHint, refuseRunaway, runawayNesting } from './patch';
import { ASK_USER_SPEC, ASK_USER_TOOL } from './askUser';
import { EXIT_PLAN_MODE_TOOL } from './planMode';
import { withToolTimeout } from './repair';
import { TRANSITION_VALUES, VIDEO_TOOL_SPECS, formatComposeSummary, parseComposeOverlay, parseFlip, parseImageAdjust, parseRectInput, parseTransition, parseZoom, recordProgrammaticRedo, runProgrammaticClipAudit, runVideoTool } from './videoTools';
import { checkShotCharacterReferences, checkShotDialogue, findProjectReferences, isCharacterReferenceImage, isStoryboardConceptImage, recordGeneratedClip, recordGeneratedImage, remapProjectPaths } from '../media/project';

export { runawayNesting };

const READ_LINES = 400;
const READ_CHARS = 40_000;
/** A line longer than this is cut in a line read; char_start reads the rest. */
const LINE_CHARS = 2_000;
const SEARCH_RESULTS = 100;
/** Hard memory ceiling before spill-to-VFS bounds the inline copy. */
const OUTPUT_CHARS = 250_000;
const DEFAULT_TIMEOUT_S = 30;
const MAX_TIMEOUT_S = 300;

/** Tools a sub-agent does not get: it does not delegate further, change the plan, or prompt the user interactively. */
export const MAIN_AGENT_ONLY = new Set(['delegate', 'update_plan', ASK_USER_TOOL, EXIT_PLAN_MODE_TOOL]);

/** Image editing & media inspection tools (loaded on demand when working with images, audio, or video). */
export const IMAGE_EDIT_TOOLS = new Set(['edit_image', 'media_info']);
/** Video & audio timeline editing, inspection, and lip-sync tools (loaded on demand when working with video or audio). */
export const VIDEO_EDIT_TOOLS = new Set(['video_frames', 'video_split', 'media_compose', 'inspect_video', 'check_lipsync', 'apply_lipsync', 'video_project']);
/** All in-browser image, video, and sound editing tools: loaded on demand when the task uses media, and omitted on small context windows. */
export const EDIT_TOOLS = new Set([...IMAGE_EDIT_TOOLS, ...VIDEO_EDIT_TOOLS]);
/** The smallest window that gets the editing tools, in tokens. */
export const EDIT_TOOLS_WINDOW = 16_000;

/** The tasks of a delegate call, or an error saying what is wrong with them. */
export function readTasks(input: Record<string, unknown>): Array<{ title: string; instructions: string; planStep?: number }> {
  const raw = Array.isArray(input.tasks) ? input.tasks : [];
  const tasks = raw
    .filter((t): t is Record<string, unknown> => !!t && typeof t === 'object')
    .map((t) => ({
      title: String(t.title ?? '').trim().slice(0, 120),
      instructions: String(t.instructions ?? t.task ?? '').trim(),
      planStep: typeof t.plan_step === 'number' && t.plan_step >= 1 ? Math.floor(t.plan_step) : undefined,
    }))
    .filter((t) => t.instructions);
  if (!tasks.length) throw new Error('tasks is empty: give each task a title and self-contained instructions, e.g. [{"title": "Write the settings page", "instructions": "..."}]');
  if (tasks.length > 8) throw new Error(`${tasks.length} tasks in one call; give at most 8 (call delegate again for the rest)`);
  return tasks.map((t, i) => ({ ...t, title: t.title || `Task ${i + 1}` }));
}

/** The checklist the person watches: the goal of the request and its steps. */
export interface Plan {
  goal: string;
  items: Array<{ text: string; status: 'pending' | 'active' | 'done' }>;
}
type PlanStatus = Plan['items'][number]['status'];

/** The most steps a plan holds. */
export const MAX_PLAN_STEPS = 16;

function readStatus(value: unknown): PlanStatus {
  const status = String(value ?? 'pending').trim().toLowerCase().replace(/[\s-]+/g, '_');
  return status === 'done' || status === 'completed' || status === 'complete' || status === 'finished' || status === 'skipped' || status === 'cancelled' || status === 'canceled'
    ? 'done'
    : status === 'active' || status === 'in_progress' || status === 'doing' || status === 'running' || status === 'working' || status === 'started' || status === 'current'
      ? 'active'
      : 'pending';
}

/**
 * A plan from update_plan's arguments, or an error saying what is wrong with
 * them: the whole checklist (items), or one step of the current plan changed
 * (step, with its new status or text).
 */
export function readPlan(input: Record<string, unknown>, current: Plan | null = null): Plan {
  // (a checklist written as text, or under the name other agents' tools give it: a model trained on those)
  if (input.items === undefined) {
    if (Array.isArray(input.todos)) input = { ...input, items: input.todos };
    else if (typeof input.plan === 'string') {
      const written = planText(input.plan);
      // (a title and some words, with no step: what was finished is, and the list stays as it was)
      if (!written.items.length && written.words && current?.items.length) return { ...current, items: written.done ? current.items.map((item) => ({ ...item, status: 'done' })) : current.items };
      if (!written.items.length && written.words) throw new Error('there are no steps in it: write each on a line of its own, e.g. "- [>] Write the page" and "- [ ] Check it". For work with no steps left, leave the plan out');
      input = { goal: undefined, ...input, items: written.items, ...(written.goal ? { goal: written.goal } : {}) };
    }
  }
  const hasItems = Array.isArray(input.items) || (typeof input.items === 'string' && input.items.trim() !== '');
  if (!hasItems && input.step !== undefined) return changeStep(input, current);
  const raw = Array.isArray(input.items) ? input.items : typeof input.items === 'string' ? (() => {
    try {
      return JSON.parse(input.items as string) as unknown[];
    } catch {
      return [];
    }
  })() : [];
  const items = raw
    .map((item): Record<string, unknown> => (typeof item === 'string' ? { text: item, status: 'pending' } : { ...(item as Record<string, unknown>), text: (item as Record<string, unknown> | null)?.text ?? (item as Record<string, unknown> | null)?.content }))
    .filter((item) => typeof item?.text === 'string' && item.text.trim())
    .map((item) => standing({ text: String(item.text).trim().slice(0, 200), status: readStatus(item.status) }))
    .slice(0, MAX_PLAN_STEPS);
  if (!items.length) throw new Error('items is empty: give the whole checklist, e.g. [{"text": "Write the page", "status": "active"}, {"text": "Check it", "status": "pending"}], or change one step of the plan with step and status');
  const goal = typeof input.goal === 'string' && input.goal.trim() ? input.goal.trim().slice(0, 300) : current && input.goal === undefined ? current.goal : '';
  return { goal, items };
}

/** Whether a heading says that what is under it is finished: "Done", "Steps completed:", "The page - Complete", "# The page complete", not "Complete the page". */
const saysDone = (heading: string) => /^#.*\b(?:complete|completed|done|finished)[\s).:!✓✔✅]*$/i.test(heading) || /(?:^|[-–—:(]\s*|\bsteps\s+|\ball\s+)(?:done|completed?|finished)(?:\s+and\s+(?:tested|checked|working|verified))?[\s).:!✓✔✅]*$/i.test(heading);

/** Whether a line under such a heading goes on about what is finished: "The app works with:", "## Features", not "## Next" or "Still to test:". */
const goesOn = (line: string) => /\b(?:complete|completed|done|finished|works?|working|with|has|have|includes?|including|features?|tested|verified|built|made|implemented|created|written|added|ready)\b/i.test(line) && !/\b(?:next|remaining|left|to[- ]?do|to (?:add|change|check|make|test|write)|still|open|pending|not|now|then|must|should|will|need|needs)\b/i.test(line);

/**
 * A checklist written as text ("- [x] Read it", "2. Write it", its heading the goal). A heading is no step, and what
 * stands under one that says Done is done: Ajax ends its work with a plan of what it made, and a last one that is only
 * the title, and was sent back to "# Bill Splitter" as its open step a dozen times. What is set in under a step, with no
 * mark of its own, says more of that step: its seven steps were counted as ten.
 */
function planText(text: string): { items: Array<{ text: string; status: string }>; goal?: string; words: boolean; done: boolean } {
  const written = text.split('\n').filter((l) => l.trim());
  // ("**Goal:** a list of…" is a heading in bold: its first star was taken for a bullet, and it for the first step)
  const lines = written.map((l) => l.trim().replace(/(\*\*|__)(?=\S)([^*_\n]+?)\1/g, '$2'));
  const step = /^(?:[-*+•]|\d+[.)])\s*(?:\[(.?)\]\s*)?([✓✔✅☑]\uFE0F?\s*)?(.+?)(\s*[✓✔✅☑]\uFE0F?)?$/;
  let under = false;
  let level = 0;
  let indent = Infinity;
  const steps = lines.flatMap((l, i) => {
    const m = /^#|^-{3,}$/.test(l) ? null : step.exec(l);
    if (!m && (/^#/.test(l) || /:$/.test(l))) {
      // (a line that ends in a colon stands below every heading)
      const at = /^#+/.exec(l)?.[0].length ?? 9;
      if (saysDone(l)) [under, level] = [true, at];
      else if (!(under && at > level && goesOn(l))) under = false;
      indent = Infinity;
    }
    if (!m) return [];
    const marked = m[1] !== undefined && m[1] !== '';
    const ticked = !!(m[2] || m[4]);
    const at = /^\s*/.exec(written[i]!)![0].length;
    if (at > indent && !marked && !ticked) return [];
    indent = Math.min(indent, at);
    return [{ text: m[3]!, status: marked ? (m[1] === ' ' ? 'pending' : /[xX✓✔]/.test(m[1]!) ? 'done' : 'active') : ticked || under ? 'done' : 'pending' }];
  });
  const headed = lines.some((l) => /^#/.test(l));
  const goal = lines.find((l) => !step.test(l))?.replace(/^#+\s*|:$/g, '');
  // (and the last line may say it of all of them)
  const all = lines.length > 1 && /^(?:all|everything)(?: (?:the )?steps)?(?: (?:is|are))?(?: now)? (?:done|completed?|finished)[\s.!✓✔✅]*$/i.test(lines.at(-1)!);
  const items = steps.length || headed ? steps : all ? lines.slice(0, -1).map((text) => ({ text, status: 'done' })) : lines.map(inProse);
  return { items, ...(steps.length && goal ? { goal } : {}), words: lines.length > 0, done: lines.some((l) => saysDone(l)) };
}

/**
 * A line of a plan that is no list. "Step 1 complete. Now try the app" is the next step, and "Step 1 complete. The app
 * works" is none: Ajax was held to that one as an open step until its run was stopped for saying the same again.
 */
function inProse(line: string): { text: string; status: string } {
  const m = /^(?:step \d+|all (?:the )?steps|everything|the (?:plan|app|task|work))\s*(?:(?:is|are)\s+)?(?:now\s+)?(?:complete|completed|done|finished)\b[\s.:!,;–—-]*(.*)$/i.exec(line)
    // ("Step 1: Done. The page is there", and not "Step 1: Complete the page")
    ?? /^step \d+(?:\s*[-–]\s*\d+)?\s*[:.)–—-]\s*(?:done|completed?|finished)\s*(?:$|[.!,;:–—✓✔✅-]\s*(.*)$)/i.exec(line);
  if (!m) return { text: line, status: 'pending' };
  return m[1] && /\b(?:now|next|then|still|remaining|to do|must|needs?|will)\b|^step \d/i.test(m[1]) ? { text: m[1], status: 'pending' } : { text: line, status: 'done' };
}

/** A step's own words for how it stands, where it begins with them: "[DONE] Read the page" is done, as "[x]" says it. */
const STANDS = /^\[\s*([a-z][a-z _-]{2,14})\s*\]\s*[:–—-]?\s*(?=\S)/i;
const STANDINGS = /^(?:done|completed?|finished|skipped|cancell?ed|active|in[_ -]progress|doing|running|working|started|current|pending|to[_ -]?do|open|not[_ -]started|waiting|next)$/i;
function standing(item: { text: string; status: PlanStatus }): { text: string; status: PlanStatus } {
  const said = STANDS.exec(item.text);
  if (!said || !STANDINGS.test(said[1]!.trim())) return item;
  return { text: item.text.slice(said[0].length), status: readStatus(said[1]) };
}

/** One step of the current plan given a new status or wording. */
function changeStep(input: Record<string, unknown>, current: Plan | null): Plan {
  if (!current) throw new Error('there is no plan yet: give the whole checklist in items, e.g. {"goal": "...", "items": [{"text": "Write the page", "status": "active"}, {"text": "Check it", "status": "pending"}]}');
  const step = Number(input.step);
  if (!Number.isInteger(step) || step < 1 || step > current.items.length) throw new Error(`step ${String(input.step)} is not in the plan: it has steps 1 to ${current.items.length}`);
  const text = typeof input.text === 'string' && input.text.trim() ? input.text.trim().slice(0, 200) : null;
  if (input.status === undefined && !text) throw new Error('say what changes: a status ("pending", "active" or "done") or new text for the step');
  const items = current.items.map((item, i) => (i === step - 1 ? { text: text ?? item.text, status: input.status === undefined ? item.status : readStatus(input.status) } : item));
  const goal = typeof input.goal === 'string' && input.goal.trim() ? input.goal.trim().slice(0, 300) : current.goal;
  return { goal, items };
}

/** The plan with a step in progress: while steps are left and none is active, the first one left is. */
export function settlePlan(plan: Plan): Plan {
  if (plan.items.some((i) => i.status === 'active')) return plan;
  const next = plan.items.findIndex((i) => i.status === 'pending');
  return next < 0 ? plan : { ...plan, items: plan.items.map((item, i) => (i === next ? { ...item, status: 'active' as const } : item)) };
}

/**
 * The plan as it stood after these turns: each update_plan applied in order,
 * as the agent took it (one it refused is skipped). A saved conversation
 * gives the plan back this way.
 */
export function planAfter(turns: Turn[]): Plan | null {
  let plan: Plan | null = null;
  for (const turn of turns) {
    if (turn.role !== 'assistant') continue;
    for (const call of turn.calls) {
      if (call.name !== 'update_plan') continue;
      try {
        plan = settlePlan(readPlan(call.input, plan));
      } catch {
        /* refused: the plan stayed as it was */
      }
    }
  }
  return plan;
}

/**
 * What changed from one plan to the next: the steps finished and the steps
 * started, by index in the new plan, matched by their wording (a step may
 * have moved). A new plan's steps (or one for another goal) marked done
 * from the start were not finished by it.
 */
export function planChanges(before: Plan | null, after: Plan): { done: number[]; started: number[] } {
  // Another goal is another plan.
  if (before && after.goal && before.goal && after.goal !== before.goal) before = null;
  const was = new Map((before?.items ?? []).map((i) => [i.text, i.status]));
  const done: number[] = [];
  const started: number[] = [];
  after.items.forEach((item, i) => {
    const old = was.get(item.text);
    if (item.status === 'done' && old !== 'done' && before) done.push(i);
    if (item.status === 'active' && old !== 'active') started.push(i);
  });
  return { done, started };
}

/** The live preview (SoftN apps and web pages), as the tools use it. */
export interface PreviewHost {
  check(target?: PreviewTarget, signal?: AbortSignal): Promise<PreviewResult>;
  inspect(target?: PreviewTarget, signal?: AbortSignal): Promise<PageReport>;
  act(target: PreviewTarget | undefined, actions: PreviewAction[], signal?: AbortSignal): Promise<PageReport>;
  screenshot(target: PreviewTarget | undefined, options: { fullPage?: boolean; view?: ModelView; signal?: AbortSignal }): Promise<Shot & { problems: Problem[]; since?: number }>;
  setViewport(size: Viewport | null): ViewportInfo;
  viewport(): ViewportInfo;
  /** Forget what an app or a page saved: it starts empty the next time it is checked. */
  forget?(target: PreviewTarget): void;
  /** The same for a while: what it saved is put back as it was. */
  setAside?(target: PreviewTarget): { had: boolean; putBack: () => void };
  /** What it has saved, and that set to something else. */
  saved?(target: PreviewTarget): Record<string, string>[];
  save?(target: PreviewTarget, stores: Record<string, string>[]): void;
  /** What it shows now. */
  readonly target: PreviewTarget | null;
}

export interface ReadSpanRecord {
  version: number;
  callId: string;
  consecutiveStubs: number;
  summary: string;
  bodyChars: number;
}

export interface ToolContext {
  vfs: Vfs;
  /** Unwrapped project VFS for internal harness bookkeeping (spill storage under `/.oaiy/spill/`). */
  rawVfs?: Vfs;
  /** When true (read-only call/SMS sessions), never write oversized outputs to VFS spill files; truncate inline instead. */
  disableSpill?: boolean;
  gate: NetGate;
  /** Versions of the files read in this conversation: path -> version when read. */
  reads: Map<string, number>;
  /** Previously read file spans for unchanged-file deduplication (`path\0span` -> record). */
  readSpans?: Map<string, ReadSpanRecord>;
  /** Returns whether a previous tool result `callId` is still verbatim (unpruned) in the active context window. */
  isToolResultActive?: (callId: string) => boolean;
  /** The emulated shell's state, kept between calls. */
  shell: { cwd: string; env: Record<string, string> };
  /** The live preview of SoftN apps and web pages, when the page has one. */
  preview?: PreviewHost;
  signal?: AbortSignal;
  /** False when the model has refused images: view_image then says so instead of sending one. */
  images?: boolean;
  /** The largest side view_image shows (a reviewer's quick looks are smaller, so they are quicker for the model). */
  viewSize?: number;
  /** The image and video service, when one is set up: generate_image and generate_video. */
  media?: () => MediaSettings | null;
  /** A line for the chat's status while a long tool works ("making the video: 40%"). */
  progress?: (message: string) => void;
  /** The words of each speech file generate_speech saved, by project path: a clip that follows one is told what is said. */
  spoken?: Map<string, string>;
  /** The web as OAIY Desktop opens it, when one is there (web_search, browser, and any site's page), and this conversation's name for its browser. */
  web?: () => WebAccess | null;
  webSession?: string;
  /** The last picture of the browser the model was shown: places it clicks are on that one. */
  webSight?: WebSight;
  /** What came of using the apps and pages in the preview, in this run. */
  appUse?: AppUse;
  /** How long each app was watched (ms) as its files are now. */
  watched?: Map<string, { files: string; ms: number }>;
}

/** Put the active default model first while preserving the relative order of the rest. */
function orderDefaultFirst<T extends { id: string }>(models: readonly T[], chosen: string | undefined): T[] {
  if (!chosen) return [...models];
  const idx = models.findIndex((m) => m.id === chosen);
  if (idx <= 0) return [...models];
  return [models[idx], ...models.slice(0, idx), ...models.slice(idx + 1)];
}

/** Treat empty or placeholder `"default"` / `"auto"` model strings as omitting `model`, unless literally listed. */
function resolveRequestedModel(raw: unknown, media: MediaSettings, kind: MediaKind): string | undefined {
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const lower = trimmed.toLowerCase();
  if (lower === 'default' || lower === 'auto') {
    const list =
      kind === 'image' ? media.imageModels
      : kind === 'video' ? media.videoModels
      : kind === 'speech' ? (media.speechModels ?? [])
      : kind === 'music' ? (media.musicModels ?? [])
      : kind === 'sound' ? (media.soundModels ?? [])
      : (media.model3dModels ?? []);
    if (!list.some((m) => m.id.toLowerCase() === lower)) return undefined;
  }
  return trimmed;
}

/** Gentle reminder appended to a tool result when a non-default model was chosen without a capability requirement. */
function nonDefaultReminder(kind: string, chosen: string | undefined, requested: string | undefined, used: string, neededCapability = false): string {
  if (!requested || !chosen || neededCapability || used === chosen || requested === chosen) return '';
  return ` (Note: the user's configured default ${kind} model is ${chosen}; strongly prefer omitting \`model\` on subsequent calls unless the user explicitly asked for ${used}.)`;
}

/** Concise one-line summary of the user's currently configured default media models, for guides and `find_tools`. */
export function mediaDefaultsNote(media: MediaSettings | null | undefined): string {
  const ready = mediaReady(media);
  if (!media) return '';
  const img = ready.image ? defaultMediaModel(media, 'image') : undefined;
  const imgEdit = ready.image ? defaultImageEditModel(media) : undefined;
  const pairs: Array<[string, string | undefined]> = [
    ['image', img],
    ...(img && imgEdit && imgEdit !== img ? ([['image editing', imgEdit]] as Array<[string, string | undefined]>) : []),
    ['video', ready.video ? defaultMediaModel(media, 'video') : undefined],
    ['speech', ready.speech ? defaultMediaModel(media, 'speech') : undefined],
    ['music', ready.music ? defaultMediaModel(media, 'music') : undefined],
    ['sound', ready.sound ? defaultMediaModel(media, 'sound') : undefined],
    ['3D', ready.model3d ? defaultMediaModel(media, 'model3d') : undefined],
  ];
  const active = pairs.filter((p): p is [string, string] => Boolean(p[1]));
  if (!active.length) return '';
  return `Active default media models (STRONGLY RECOMMENDED — omit \`model\` to use these; only specify another model if the user explicitly asks for it by name or a specific call needs a capability the default lacks): ${active.map(([k, id]) => `${k}: ${id}`).join(', ')}.`;
}

/** Upfront default-model lead sentence placed right at the start of each media tool description. */
function leadDefault(chosen: string | undefined, count: number, extra = ''): string {
  if (!chosen || count <= 1) return '';
  return ` Strongly recommended default model: ${chosen} — omit \`model\` to use it; only pass another model if the user explicitly asks for it by name${extra}.`;
}

/** Format default model(s) first, clearly separated from non-default overrides so LLMs don't comparison-shop away from Engines defaults. */
function formatModelList(lines: string[], otherExtra = '', defaultCount = 1): string {
  const headCount = Math.min(Math.max(1, defaultCount), lines.length);
  if (lines.length <= headCount) return `Models: ${lines.join('; ')}.`;
  return `Models: ${lines.slice(0, headCount).join('; ')}. Other installed models (non-default — do not pick these on your own; only use if the user explicitly asks for one by name${otherExtra}): ${lines.slice(headCount).join('; ')}.`;
}

/** A model's abilities in a few words, for the tool descriptions. */
function describeModels(media: MediaSettings, kind: 'image' | 'video' | 'speech' | 'music' | 'sound' | 'model3d'): string {
  const defaultHint = (chosen: string | undefined, count: number, extra = '') =>
    count > 1 && chosen ? ` Default model: ${chosen} (strongly recommended) — omit \`model\` to use it unless the user explicitly asks for another model by name${extra}.` : '';
  if (kind === 'model3d') {
    const chosen = defaultMediaModel(media, 'model3d');
    const models = orderDefaultFirst(media.model3dModels ?? [], chosen);
    if (!models.length) return chosen ? ` Model: ${chosen}.` : '';
    const about = (m: (typeof models)[number]) => [
      m.resolutions?.length ? `resolution ${m.resolutions.join(' or ')}` : '',
      m.faces ? `${m.faces} faces by default` : '',
      m.ready === false ? 'not ready on the service yet' : '',
    ].filter(Boolean).join(', ');
    const lines = models.map((m) => `${m.id}${m.id === chosen ? ' (default)' : ''}${about(m) ? `: ${about(m)}` : ''}`);
    return `${defaultHint(chosen, models.length)} ${formatModelList(lines)}`;
  }
  if (kind === 'speech' || kind === 'music' || kind === 'sound') {
    const chosen = defaultMediaModel(media, kind);
    const models = orderDefaultFirst((kind === 'speech' ? media.speechModels : kind === 'music' ? media.musicModels : media.soundModels) ?? [], chosen);
    if (!models.length) return chosen ? ` Model: ${chosen}.` : '';
    const about = (m: (typeof models)[number]) => [
      'maxSeconds' in m && m.maxSeconds ? `up to ${m.maxSeconds} s` : '',
      'engine' in m && m.engine === 'breeze-tts-2' ? 'Breeze TTS 2' : '',
      'license' in m && m.license && m.license !== 'apache-2.0' ? `${m.license} use only` : '',
    ].filter(Boolean).join(', ');
    const lines = models.map((m) => `${m.id}${m.id === chosen ? ' (default)' : ''}${about(m) ? `: ${about(m)}` : ''}`);
    return `${defaultHint(chosen, models.length)} ${formatModelList(lines)}`;
  }
  const chosen = defaultMediaModel(media, kind);
  const chosenEdit = kind === 'image' ? defaultImageEditModel(media) : undefined;
  const splitEdit = kind === 'image' && !!chosenEdit && chosenEdit !== chosen;
  const imageModels = kind === 'image'
    ? (splitEdit
        ? [
            ...media.imageModels.filter((m) => m.id === chosen),
            ...media.imageModels.filter((m) => m.id === chosenEdit),
            ...media.imageModels.filter((m) => m.id !== chosen && m.id !== chosenEdit),
          ]
        : orderDefaultFirst(media.imageModels, chosen))
    : [];
  const videoModels = kind === 'video' ? orderDefaultFirst(media.videoModels, chosen) : [];
  const noEdit = kind === 'image' && !chosenEdit && imageModels.find((m) => m.id === chosen)?.edits === false && imageModels.some((m) => m.edits);
  const noLipSync = kind === 'video' && videoModels.some((m) => m.lipSync) && !videoModels.find((m) => m.id === chosen)?.lipSync;
  const extra = noEdit
    ? ' (or pick an `edits` model strictly on a call that passes `reference_images`)'
    : noLipSync
      ? ' (or pick a model with lip-synced speech strictly when using `say`)'
      : '';
  const otherExtra = noEdit
    ? ' or when passing `reference_images`'
    : noLipSync
      ? ' or when using `say`'
      : '';
  // Give rich architecture taglines only to the active default model(s) so non-default models
  // don't advertise flashy descriptors that pull the agent away from the user's Engines choice.
  const lines = kind === 'image'
    ? imageModels.map((m) => {
      const isDef = m.id === chosen;
      const isEditDef = splitEdit && m.id === chosenEdit;
      const bits = [
        isDef && m.architecture === 'ming-image' && 'design & typography, native RGBA, 2K buckets up to 2048x2048 / 2560x1440',
        isDef && m.architecture === 'minimax-h3-image' && '6-step PDD distilled, photoreal & multi-reference editing up to 2048x2048',
        isDef && m.architecture === 'ideogram-4.6' && '12-step CFG-free, crisp typography & multi-reference editing up to 4096x4096',
        m.defaultSize && `default size ${m.defaultSize}`,
        m.sizeStep && `sides in steps of ${m.sizeStep}`,
        m.edits ? `edits: up to ${m.maxReferences ?? 1} reference image${(m.maxReferences ?? 1) === 1 ? '' : 's'}` : m.edits === false ? 'no edits' : '',
        m.negativePrompt ? 'takes negative_prompt' : '',
      ].filter(Boolean);
      const badge = isDef ? ' (default)' : isEditDef ? ' (edit default)' : '';
      return `${m.id}${badge}${bits.length ? `: ${bits.join(', ')}` : ''}`;
    })
    : videoModels.map((m) => {
      const isDef = m.id === chosen;
      const bits = [
        isDef && m.family === 'minimax-h3' && 'native synchronized 32 kHz stereo audio (17k+5 frame grid, omit negative_prompt)',
        m.maxSeconds && `up to ${m.maxSeconds} s`,
        m.fps && `${m.fps} fps`,
        m.maxSide && `longest side up to ${m.maxSide} px`,
        m.startImage && m.endImage ? 'supports start_image and end_image' : m.startImage ? 'can animate a start_image' : m.startImage === false ? 'no start image' : '',
        m.lipSync ? 'lip-synced speech' : '',
      ].filter(Boolean);
      return `${m.id}${isDef ? ' (default)' : ''}${bits.length ? `: ${bits.join(', ')}` : ''}`;
    });
  if (!lines.length) return chosen ? ` Model: ${chosen}.` : '';
  const lead = splitEdit && chosen
    ? ` Default model: ${chosen} (text-to-image); editing default: ${chosenEdit} (used automatically for \`reference_images\`) — omit \`model\` unless the user explicitly asks for another model by name.`
    : defaultHint(chosen, lines.length, extra);
  return `${lead} ${formatModelList(lines, otherExtra, splitEdit ? 2 : 1)}`;
}

/** generate_image and generate_video, described for the service that is set up (none when there is none). `voices` are the project's own saved voices (see voices.ts). */
export function mediaTools(media: MediaSettings | null | undefined, voices?: ProjectVoices): ToolSpec[] {
  const ready = mediaReady(media);
  if (!media || (!ready.image && !ready.video && !ready.speech && !ready.music && !ready.sound && !ready.model3d && !ready.background && !ready.upscale)) return [];
  // The saved voices this project may use, by the names the agent knows.
  if (voices) media = { ...media, voices: projectVoiceList(voices, media.voices ?? []) };
  let mediaHost = media.baseUrl;
  try {
    mediaHost = new URL(mediaBase(media.baseUrl)).host;
  } catch {
    /* keep raw address when unparseable */
  }
  const where = media.discovered ? `OAIY at ${media.discovered.origin}` : mediaHost;
  const tools: ToolSpec[] = [];
  const ids = (list: Array<{ id: string }>, chosen?: string) => (list.length ? { enum: orderDefaultFirst(list, chosen).map((m) => m.id) } : {});
  const optionalModel = (list: Array<{ id: string }> | undefined, kind: string, chosen?: string) =>
    (list?.length ?? 0) > 1 || !media!.discovered
      ? {
          model: {
            type: 'string',
            ...(chosen ? { default: chosen } : {}),
            description: chosen
              ? `Optional ${kind} model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosen}). Do not switch models on your own; only pass another model if the user explicitly asks for it by name.`
              : `Optional ${kind} model id (defaults to the configured model).`,
            ...ids(list ?? [], chosen),
          },
        }
      : {};
  if (ready.image) {
    const chosenImage = defaultMediaModel(media, 'image');
    const chosenImageEdit = defaultImageEditModel(media);
    const chosenImageInfo = media.imageModels.find((m) => m.id === chosenImage);
    const chosenImageEditInfo = media.imageModels.find((m) => m.id === chosenImageEdit);
    const splitImageEdit = !!chosenImage && !!chosenImageEdit && chosenImageEdit !== chosenImage;
    const defaultImageNoEdit = !!chosenImage && !chosenImageEdit && chosenImageInfo?.edits === false && media.imageModels.some((m) => m.edits);
    // Only expand long T2I architecture essays when that architecture IS the text-to-image default,
    // so non-default T2I models don't draw the agent away from the user's Engines choice.
    const defaultIsMing = chosenImageInfo?.architecture === 'ming-image';
    const defaultIsH3Image = chosenImageInfo?.architecture === 'minimax-h3-image';
    const defaultIsIdeogram46 = chosenImageInfo?.architecture === 'ideogram-4.6';
    const editOnlyIsH3Image = splitImageEdit && !defaultIsH3Image && chosenImageEditInfo?.architecture === 'minimax-h3-image';
    const editOnlyIsIdeogram46 = splitImageEdit && !defaultIsIdeogram46 && chosenImageEditInfo?.architecture === 'ideogram-4.6';
    const qwenEditInfo = [chosenImageEditInfo, chosenImageInfo].find((m) => m?.architecture === 'qwen-image' && m.edits);
    const supportsNegative = !media.imageModels.length || media.imageModels.some((m) => m.negativePrompt !== false);
    const qwenImageGuide = qwenEditInfo
      ? ` For Qwen-Image editing (${qwenEditInfo.maxReferences ? `up to ${qwenEditInfo.maxReferences}` : 'multiple'} reference_images): pass the scene background and visible character reference sheet(s) in reference_images, and state pose/expression/camera while keeping each character's face, hair, and outfit identical to their reference image.`
      : '';
    const mingGuide = defaultIsMing
      ? ' For Ming-Image design models: spell out EVERY visible text string verbatim in quotes (nav links, headlines, subheadings, buttons, badges, card titles and body copy — unspecified text slots become garbled placeholder text), use literal UTF-8 symbols (·, —, →, ±, °) rather than \\uXXXX escapes, and end text-bearing prompts with "Render all text exactly as written. Do not invent additional copy." For multi-section UI, web pages, dashboards or posters, specify sections/rows/columns, hex colors, typography and spacing explicitly, or supply a single Figma-style JSON object with `canvas_settings` (`aspect_ratio`, `ambient_lighting`, `image_style`) and back-to-front `layers` (`description`, `coordinates` string `"cx: 0.500, cy: 0.500, w: 1.000, h: 1.000"`, `hierarchy_and_relation`, `color_specs` hex array). For isolated logos, icons, stickers or product cutouts needing transparency, ask directly for a completely transparent background with no backdrop, floor or cast shadow outside the edge (Ming-Image outputs native 4-channel RGBA PNGs without needing remove_background). Use 2K sizes (2048x2048, 2560x1440, 2432x1824, 1664x2496) when crisp small UI text matters; use 1024x1024 (or 1248x832 / 832x1248) for faster drafts, logos or bold single-hero graphics. When editing an image containing text, re-quote the exact visible strings to preserve. Omit negative_prompt for Ming-Image.'
      : '';
    const h3ImageGuide = defaultIsH3Image
      ? ' For MiniMax-H3-Image models (6-step PDD distilled, sizes in multiples of 32 up to 2048x2048): supports up to 16 reference images; refer to each supplied image in the prompt as <Picture 1>, <Picture 2>, etc. in order, and omit negative_prompt.'
      : editOnlyIsH3Image
        ? ` When editing with reference_images (${chosenImageEdit}): refer to each supplied image in the prompt as <Picture 1>, <Picture 2>, etc. in order.`
        : '';
    const ideogram46Guide = defaultIsIdeogram46
      ? ' For Ideogram 4.6 models (12-step CFG-free, sizes in multiples of 16 up to 4096x4096): quote all visible text verbatim for crisp typography, pass up to 16 reference_images for editing/composition, and omit negative_prompt.'
      : editOnlyIsIdeogram46
        ? ` When editing with reference_images (${chosenImageEdit}): supports up to 16 reference images and crisp verbatim quoted text; omit negative_prompt.`
        : '';
    const imgLead = splitImageEdit
      ? ` Strongly recommended default model: ${chosenImage} for text-to-image, and ${chosenImageEdit} for image editing (\`reference_images\`) — omit \`model\` so OAIY routes automatically; only pass another model if the user explicitly asks for it by name.`
      : leadDefault(
          chosenImage,
          media.imageModels.length,
          defaultImageNoEdit ? ' (or pick an `edits` model strictly on a call that passes `reference_images`)' : '',
        );
    tools.push({
      name: 'generate_image',
      description:
        `Create an image from a text prompt (${where}) and save it as a PNG.${imgLead} ` +
        'Prompt concretely: one decisive moment, clear framing (CU/medium/wide), readable separated limbs/hands, expressive face fitting the emotion or joke, setting, lighting, colour mood, style, and visible sign text verbatim in quotes. ' +
        'To edit or combine pictures, pass reference_images and state clearly what stays identical vs changes (editing model). For a picture from a picture the user attached (in uploads/), a cartoon of them say, give that picture as reference_images, keeping face, features, hair, skin tone and build while changing style/pose/clothes/place. ' +
        'For multi-shot stories, make one reference image for each recurring character (only them, full length, facing the camera, neutral expression, on a blank white background), key prop (alone on white), and empty place; generate frames with them in reference_images, stating pose and expression. A reference image is never used as a picture of the story itself. (Single-shot clips can go straight to the shot frame.) Inspect with view_image and remake broken faces/hands/bodies. ' +
        'In a scripted video folder (with script.md), each saved picture is auto-reviewed: pass `frame` (`shot`/`scene`) and end with the Style line. An optional end frame (frame: end) edits the start frame (start frame first in reference_images). ' +
        `Model stays warm across calls; batch independent calls or use n, pass release: true only on the last image.${mingGuide}${h3ImageGuide}${ideogram46Guide}${qwenImageGuide}${describeModels(media, 'image')}`,
      parameters: {
        type: 'object',
        required: ['prompt', 'path'],
        properties: {
          prompt: str,
          path: { type: 'string', description: 'Where to save it in the project, e.g. assets/hero.png. Several images get -1, -2, … added.' },
          model: {
            type: 'string',
            ...(chosenImage ? { default: chosenImage } : {}),
            description: chosenImage
              ? splitImageEdit
                ? `Optional image model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosenImage}) for text-to-image; calls with reference_images automatically use their editing default (${chosenImageEdit}). Do not switch models on your own; only pass another model if the user explicitly asks for it by name.`
                : defaultImageNoEdit
                  ? `Optional image model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosenImage}) for text-to-image. Do not switch models on your own; only pass another model if the user explicitly asks for it by name, or pick an editing-capable model strictly when giving reference_images.`
                  : `Optional image model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosenImage}). Do not switch models on your own; only pass another model if the user explicitly asks for it by name.`
              : 'Optional image model id (omit to use the configured default).',
            ...ids(media.imageModels, chosenImage),
          },
          size: { type: 'string', description: 'WIDTHxHEIGHT, e.g. 1024x1024 or 1344x768' },
          n: { ...int, minimum: 1, maximum: 4, description: 'How many images (default 1)' },
          ...(supportsNegative ? { negative_prompt: { type: 'string', description: 'What to keep out of the picture (models that take it)' } } : {}),
          seed: int,
          reference_images: { type: 'array', items: str, description: 'Project paths of pictures to edit or combine' },
          frame: { type: 'string', enum: [...FRAME_KINDS], description: 'Scripted video picture role: storyboard concept (never animated directly), final start or optional end frame, scene background, character ref, or prop ref' },
          shot: { type: 'string', description: 'For a storyboard concept, start frame, or end frame: its shot in the script, e.g. 3' },
          scene: { type: 'string', description: 'For a background: its scene in the script, e.g. 2' },
          release: { type: 'boolean', description: 'Set true only on your final image when done generating/regenerating and you want the server to unload the image model from VRAM immediately. Omit or leave false while making multiple images so the model stays warm in VRAM.' },
        },
      },
    });
  }
  // Video models that speak `say` in a saved voice with the picture, lips in sync.
  const lipSync = media.videoModels.some((m) => m.lipSync);
  if (ready.video) {
    const chosenVideo = defaultMediaModel(media, 'video');
    const chosenVideoInfo = media.videoModels.find((m) => m.id === chosenVideo);
    const defaultVideoNoLipSync = lipSync && !!chosenVideo && !chosenVideoInfo?.lipSync;
    const defaultIsH3Video = chosenVideoInfo?.family === 'minimax-h3';
    const h3VideoGuide = defaultIsH3Video
      ? ' MiniMax-H3: native 24 fps video + 32 kHz stereo audio; supports start_image only (I2VA), optional start_image + end_image (FL2VA keyframing), text-only, `audio: false`, and lip sync via `say`/`soundtrack` (auto-wrapped in `<d>...</d>` and auto-extended if speech exceeds `seconds`). Always run ONE `generate_video` call at a time (never batch multiple in parallel). For talking shots: MUST be a solo close-up of ONLY the speaker\'s face, start speaking FIRST in the prompt (or pass `audio_offset` to delay speech after a reaction beat!). Leave native audio ON (`audio: true`) for frame-synced Foley/SFX (pen clicks, mug clinks, stamps, clock ticks). Omit negative_prompt (OAIY auto-appends clean no-subtitle/no-caption framing so the model does not render unwanted subtitles).'
      : '';
    const vidLead = leadDefault(
      chosenVideo,
      media.videoModels.length,
      defaultVideoNoLipSync ? ' (or pick a lip-synced model strictly when using `say`)' : '',
    );
    tools.push({
      name: 'generate_video',
      description:
        `Create a short video (MP4) (${where}): from text, a start_image alone, or start_image + optional end_image.${vidLead} ` +
        'Prompt with 1–2 concrete chronological physical motion beats in order (setup → action → reaction/settle), sized for 2–5 s: actions, speed, prop contact, expressions, gaze, camera (static deadpan hold, push-in, whip pan, shake, tracking), plus desired ambience/SFX (or quiet room tone, no music) to avoid stray native audio — or set `audio: false` for a silent clip. Focus on motion/sound, not repeating what keyframes already show. For comedy, leave beats for pauses, slow blinks, double-takes and reaction holds. ' +
        'Keep every clip to 5 seconds or less (`seconds` <= 5). For scripted stories, make each clip from its shot in the script (pass `shot`). ' +
        'Give negative_prompt with what must not appear (watermark, text, logo, subtitles, captions, extra limbs) where supported (OAIY automatically defaults anti-subtitle suppression on every video — omit negative_prompt for MiniMax-H3). ' +
        (media.discovered
          ? 'Speech: pass `say` (+ `voice`) or `soundtrack` (+ `transcript`). Without `seconds`, length fits the line (<= 5 s; one short sentence per clip). ' +
            'Only one person may be in the frame while someone speaks — every talking shot MUST be a solo close-up of ONLY the speaker\'s face (no wide/two-shots, no other faces, so there is zero confusion about whose lips move). '
          : '') +
        (media.discovered && ready.speech && lipSync
          ? 'Give each recurring speaker a saved voice (create_voice once), then give `say` (the line) and `voice` (their saved voice) with a model that has lip-synced speech; describe them speaking with lips moving. '
          : media.discovered && ready.speech
            ? 'Give each recurring speaker a saved voice (create_voice once), speak lines with generate_speech in that character\'s saved voice, and pass as `soundtrack` + `transcript`. '
            : '') +
        (ready.image
          ? 'Keyframes (your choice per shot): `start_image` only (no `end_image` needed!) for open motion, dialogue, reactions and gags; `start_image` + optional `end_image` (edited from start frame; use 4–5 s for big pose jumps) for a specific ending pose/reveal; or prompt-only for standalone B-roll. ' +
            'For recurring characters, build start frames from the scene\'s background (the place with no people in it) and the reference images of the characters and props in it; never give a character\'s blank-white reference image itself as a frame. ' +
            'Continuous shots: pass `save_last_frame` (or `video_frames` with `last: true` and `save_as`) and use that PNG as the next clip\'s `start_image` (no frame review needed; trim `start: 0.04` in media_compose). Whether a clip is a cut or continues the one before is your choice, clip by clip. '
          : '') +
        `Saved clips are auto-split into frames and verified (see review_video). Join clips and audio with media_compose.${h3VideoGuide}${describeModels(media, 'video')}`,
      parameters: {
        type: 'object',
        required: ['prompt', 'path'],
        properties: {
          prompt: str,
          path: { type: 'string', description: 'Output path, e.g. media/intro.mp4' },
          model: {
            type: 'string',
            ...(chosenVideo ? { default: chosenVideo } : {}),
            description: chosenVideo
              ? defaultVideoNoLipSync
                ? `Optional video model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosenVideo}). Do not switch models on your own; only pass another if asked by name or when using say.`
                : `Optional video model id. STRONGLY RECOMMENDED: Omit to use the user's default (${chosenVideo}). Do not switch models on your own; only pass another if asked by name.`
              : 'Optional video model id.',
            ...ids(media.videoModels, chosenVideo),
          },
          seconds: { type: 'number', description: 'Length in s, <= 5 (OMIT for `say`/`soundtrack` so lines never truncate; 4–5 s for big pose transitions)' },
          size: { type: 'string', description: 'WIDTHxHEIGHT (omit with start_image to match frame)' },
          start_image: { type: 'string', description: 'Optional first-frame PNG (`end_image` optional; can be previous clip\'s last frame)' },
          end_image: { type: 'string', description: 'Optional last-frame PNG for a target ending pose' },
          audio: { type: 'boolean', description: 'Set false for a silent clip (avoid unwanted native audio; leave on with say/soundtrack or for synced native Foley SFX)' },
          seed: { ...int, description: 'Optional integer seed (change when retrying a failed take)' },
          shot: { type: 'string', description: 'Optional script shot number (e.g. "2") for review_video & project.json' },
          save_last_frame: { type: 'string', description: 'Optional PNG path to save the exact final frame for a continuous next shot' },
          negative_prompt: { type: 'string', description: 'What to avoid (omit for MiniMax-H3)' },
          ...(media.discovered
            ? {
                say: { type: 'string', description: 'Words spoken by the character (lip-synced inline TTS; do NOT pre-generate the same line with generate_speech)' },
                voice: { type: 'string', description: `Voice for \`say\`: ${voiceNames(media)}` },
                voice_description: { type: 'string', description: 'Voice described in words' },
                soundtrack: { type: 'string', description: `Existing audio file path to follow (${SOUNDTRACK_FORMATS.join(', ')})` },
                transcript: { type: 'string', description: 'Exact words spoken in `soundtrack` (improves lip-sync)' },
                audio_offset: { type: 'number', minimum: 0, maximum: 15, description: 'Leading silence (seconds) before `say`/`soundtrack` begins, when a silent action/reaction comes first' },
                soundtrack_mode: { type: 'string', enum: ['frozen', 'inpaint', 'guide'], description: 'Audio conditioning mode (default `frozen`; try `inpaint` if lips are subtle)' },
              }
            : {}),
        },
      },
    });
  }
  if (ready.speech) {
    const saved = media.voices ?? [];
    const chosenSpeech = defaultMediaModel(media, 'speech');
    tools.push({
      name: 'generate_speech',
      description:
        `Speak text aloud with the user's speech service (${where}) and save the audio in the project (mp3, wav, opus, aac or flac, from the path).${leadDefault(chosenSpeech, media.speechModels?.length ?? 0)} ` +
        'Use a saved voice by name, an OpenAI voice name, or describe a voice in `voice_description` (age, gender, accent, tone, pace). For the same character across many lines, save a voice with create_voice once and use its name. ' +
        (media.discovered && ready.video
          ? media.videoModels.some((m) => m.lipSync)
            ? 'For a video clip with dialogue, give the words to generate_video as `say` with the saved `voice` instead: it speaks them with the picture, lips in sync. '
            : 'For a video clip with dialogue, speak the line here in the character\'s saved voice and give the file to generate_video as `soundtrack`. '
          : '') +
        `Voices: ${voiceNames(media)}.${saved.length ? ` Saved: ${saved.map((v) => `${v.name}${v.description ? ` (${v.description})` : ''}`).join('; ')}.` : ''}${describeModels(media, 'speech')}`,
      parameters: {
        type: 'object',
        required: ['text', 'path'],
        properties: {
          text: { type: 'string', description: 'What to say' },
          path: { type: 'string', description: 'Where to save it, e.g. audio/line-1.mp3' },
          ...optionalModel(media.speechModels, 'speech', defaultMediaModel(media, 'speech')),
          voice: { type: 'string', description: 'A saved voice or an OpenAI voice name' },
          voice_description: { type: 'string', description: 'A voice described in words, or how to say the line' },
          language: str,
          speed: { type: 'number', minimum: 0.25, maximum: 4 },
          seed: int,
        },
      },
    });
    if (media.discovered) {
      tools.push({
        name: 'create_voice',
        description: 'Design a voice from a description and save it on the speech service under a name, to speak in it again and again (generate_speech, or `voice` in generate_video). It takes a little while; the user can hear its sample in the chat.',
        parameters: {
          type: 'object',
          required: ['name', 'description'],
          properties: {
            name: { type: 'string', description: 'A short name, e.g. Captain' },
            description: { type: 'string', description: 'Who speaks: age, gender, accent, tone, pace, character' },
            sample_text: { type: 'string', description: 'A line the sample says' },
            language: str,
            replace: { type: 'boolean', description: 'Design it again although this project already has a voice of that name (it then sounds different from the lines already made)' },
          },
        },
      });
    }
  }
  if (ready.music) {
    const chosenMusic = defaultMediaModel(media, 'music');
    tools.push({
      name: 'generate_music',
      description:
        `Make a song or an instrumental with the user's music service (${where}) and save it in the project (wav or mp3, from the path).${leadDefault(chosenMusic, media.musicModels?.length ?? 0)} ` +
        'Describe the style: genre, instruments, mood, tempo, the singer. Give lyrics with [Verse], [Chorus] and [Bridge] sections, or instrumental: true. ' +
        `It takes minutes; the user sees its progress in the chat.${describeModels(media, 'music')}`,
      parameters: {
        type: 'object',
        required: ['style', 'path'],
        properties: {
          style: { type: 'string', description: 'Genre, instruments, mood, tempo, singer' },
          lyrics: { type: 'string', description: 'The words, in [Verse] / [Chorus] sections' },
          instrumental: { type: 'boolean' },
          seconds: { type: 'number', description: 'Length in seconds' },
          path: { type: 'string', description: 'Where to save it, e.g. audio/theme.mp3' },
          ...optionalModel(media.musicModels, 'music', defaultMediaModel(media, 'music')),
          seed: int,
        },
      },
    });
  }
  if (ready.sound) {
    const chosenSound = defaultMediaModel(media, 'sound');
    tools.push({
      name: 'generate_sound_effect',
      description:
        `Make a sound effect with the user's sound effects service (${where}) and save it in the project (wav or mp3, from the path): ambience, weather, crowds, creatures, machines, footsteps, impacts, short musical stings.${leadDefault(chosenSound, media.soundModels?.length ?? 0)} ` +
        'Describe what makes the sound, where, and how it sounds ("heavy rain on a tin roof with distant thunder", "a wooden door creaking open slowly"), not speech or a song. ' +
        `Up to 30 seconds; it takes about half a minute. Lay it under clips or other sound with media_compose.${describeModels(media, 'sound')}`,
      parameters: {
        type: 'object',
        required: ['description', 'path'],
        properties: {
          description: { type: 'string', description: 'What makes the sound, where, and how it sounds' },
          seconds: { type: 'number', description: 'Length in seconds, up to 30 (default 10)' },
          path: { type: 'string', description: 'Where to save it, e.g. audio/rain.wav' },
          ...optionalModel(media.soundModels, 'sound effect', defaultMediaModel(media, 'sound')),
          seed: int,
        },
      },
    });
  }
  if (ready.model3d) {
    // What the chosen model's service does to the picture first.
    const chosenModel3d = defaultMediaModel(media!, 'model3d');
    const model3d = media!.model3dModels?.find((m) => m.id === chosenModel3d) ?? media!.model3dModels?.[0];
    const cuts = !!model3d?.removesBackground;
    const background = cuts ? 'on any background (the service removes it; a plain one gives the cleanest edges)' : 'on a plain white or grey background (or a transparent one)';
    tools.push({
      name: 'generate_3d_model',
      description:
        `Make a 3D model (a GLB mesh) of one object from a picture of it, with the user's 3D model service (${where}), and save it in the project, with the object as the service cut it out, on a transparent background, beside it (NAME.cutout.png).${leadDefault(chosenModel3d, media.model3dModels?.length ?? 0)} ` +
        `The model is only as good as the picture: ${ready.image ? 'first make a picture for it with generate_image' : 'give it a picture'} of the object alone: the whole object in view and centred, ${background}, in soft even light, from a three-quarter view (its front and one side visible), with no text and no other objects in it. ` +
        `${model3d?.upscales ? 'A small picture is fine: the service enlarges it first. ' : ''}` +
        `${ready.image ? 'Look at that picture with view_image, then make the model from it with generate_3d_model. ' : ''}A picture the user attached (in uploads/) works too when it shows the object that way${cuts ? ', whatever its background' : ''}. ` +
        'The model is glTF 2.0 with Y up, its front (the side the picture shows) facing +Z, fitted in a unit cube centred on the origin (-0.5 to 0.5 on each axis): scale and place it where it is used. ' +
        `It takes about a minute and a half; the user sees its progress in the chat. Look at the model with preview_screenshot before using it.${describeModels(media, 'model3d')}`,
      parameters: {
        type: 'object',
        required: ['image', 'path'],
        properties: {
          image: { type: 'string', description: 'Project path of the picture of the object alone (png, jpg or webp)' },
          path: { type: 'string', description: 'Where to save the model, e.g. assets/models/lamp.glb (always .glb)' },
          ...optionalModel(media.model3dModels, '3D', chosenModel3d),
          faces: { ...int, minimum: 1000, maximum: 2_000_000, description: 'Triangles in the mesh (default 200000); fewer for a small or far-off object, e.g. 20000' },
          resolution: { ...int, enum: [1024, 1536], description: '1536 for finer detail, and slower (default 1024)' },
          seed: int,
        },
      },
    });
  }
  if (ready.background) {
    tools.push({
      name: 'remove_background',
      description:
        `Remove a picture's background with the user's media service (${where}): the object or person is kept, and the rest becomes transparent. Saves a PNG at the picture's own size. ` +
        'Use it for game sprites, icons, product shots, stickers and cut-outs to place on a page or in a scene; look at the result with view_image. ' +
        'Pictures made for it come out cleanest with the subject whole, in view and on a plain background.',
      parameters: {
        type: 'object',
        required: ['image', 'path'],
        properties: {
          image: { type: 'string', description: 'Project path of the picture (png, jpg or webp)' },
          path: { type: 'string', description: 'Where to save the result, e.g. assets/sprites/knight.png (always .png)' },
        },
      },
    });
  }
  if (ready.upscale) {
    const up = media.upscaleModels?.[0];
    const most = up?.maxPixels ? ` Pictures up to ${(up.maxPixels / 1_048_576).toFixed(0)} megapixels.` : '';
    tools.push({
      name: 'upscale_image',
      description:
        `Make a picture larger with the user's media service (${where}), restoring detail rather than blurring it (Real-ESRGAN): twice or four times its width and height. Saves a PNG; a transparent picture stays transparent. ` +
        `Use it when a picture is too small for where it goes (a hero image, a print, a texture), or to sharpen a small generated picture.${most}`,
      parameters: {
        type: 'object',
        required: ['image', 'path'],
        properties: {
          image: { type: 'string', description: 'Project path of the picture (png, jpg or webp)' },
          path: { type: 'string', description: 'Where to save the result, e.g. images/hero@4x.png (always .png)' },
          scale: { type: 'integer', enum: [2, 4], description: 'How much larger (default 4)' },
        },
      },
    });
  }
  if (ready.video && ready.upscale) {
    tools.push({
      name: 'upscale_video',
      description: `Upscale an MP4/WebM/MOV 2× or 4× with Real-ESRGAN (${where}), keeping audio. Best run once on an approved clip or final composed movie for sharper HD output.`,
      parameters: {
        type: 'object',
        required: ['video', 'path'],
        properties: {
          video: { type: 'string', description: 'Project path of the video' },
          path: { type: 'string', description: 'Output MP4 path, e.g. video/final@2x.mp4' },
          scale: { type: 'integer', enum: [2, 4], description: 'Scale factor (default 2)' },
        },
      },
    });
  }
  if (ready.image) {
    tools.push({
      name: 'review_frame',
      description:
        `Review any image for quality, script fit, and cross-frame continuity (pass optional \`compare_with\` paths to compare against earlier frames/refs). Scripted video images auto-review on creation; with \`accept: true\`, takes a frame after ${MAX_REDOS} tries or ${MAX_REVIEW_FAILURES} inconclusive reviews.`,
      parameters: {
        type: 'object',
        required: ['path'],
        properties: {
          path: str,
          compare_with: { type: 'array', items: str, description: 'Optional earlier frames/backgrounds/refs to compare against for continuity' },
          accept: { type: 'boolean', description: `Take it as it is (only after ${MAX_REDOS} tries)` },
          notes: { type: 'string', description: 'With accept: what is still off' },
        },
      },
    });
  }
  if (ready.video) {
    tools.push({
      name: 'review_video',
      description:
        `Split a video into evenly spaced frames (plus contact sheet) and verify motion, start/end transition, anatomy/extra limbs, faces, and audio metadata. Works on scripted or standalone clips. With accept: true, keeps a clip after ${MAX_VIDEO_REDOS} retries or ${MAX_REVIEW_FAILURES} inconclusive checks.`,
      parameters: {
        type: 'object',
        required: ['path'],
        properties: {
          path: str,
          frames: { ...int, minimum: 3, maximum: 12, description: `Evenly spaced frames (default ${DEFAULT_VIDEO_REVIEW_FRAMES})` },
          start_image: str,
          end_image: str,
          prompt: str,
          shot: str,
          accept: { type: 'boolean', description: `Accept after ${MAX_VIDEO_REDOS} retries` },
          notes: { type: 'string', description: 'With accept: what is still off' },
        },
      },
    });
  }
  return tools;
}

/** The voices a speech service takes, in a few words. */
function voiceNames(media: MediaSettings): string {
  const names = [...(media.voices ?? []).map((v) => v.name), ...(media.openaiVoices ?? [])];
  return names.length ? names.join(', ') : 'the service\'s default, or one described in words';
}

const str = { type: 'string' };
const int = { type: 'integer' };

export const TOOLS: ToolSpec[] = [
  {
    name: 'list_files',
    description: 'List the project\'s files and folders under a path ("/" is the project root). Skips dependency and build folders unless include_ignored.',
    parameters: { type: 'object', properties: { path: str, depth: { ...int, description: 'How many levels (default 3)' }, include_ignored: { type: 'boolean' } } },
  },
  {
    name: 'read_file',
    description: `Read a text file with numbered lines (at most ${READ_LINES} lines per call; page with offset). Lines over ${LINE_CHARS} characters are cut, with where they continue; char_start/char_count read raw characters instead (for minified or single-line files). For a large file, use file_info first and search_file to find the part you need. Read a file before editing or replacing it. Images: use view_image.`,
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        offset: { ...int, description: 'First line (1-based)' },
        limit: int,
        char_start: { ...int, description: 'Read raw characters from this offset (0-based) instead of lines' },
        char_count: { ...int, description: `How many characters with char_start (default and max ${READ_CHARS})` },
        force: { type: 'boolean', description: 'Re-read in full even if the file has not changed since you read it earlier' },
      },
    },
  },
  {
    name: 'file_info',
    description: 'Size and shape of a file before reading it: bytes, text or binary, line count, longest line, the first lines; for an image, its dimensions. Use it to plan reading a large file.',
    parameters: { type: 'object', required: ['path'], properties: { path: str } },
  },
  {
    name: 'search_file',
    description: 'Search inside one file (any size) with a JavaScript regular expression; returns each match with its line number, column, character offset and surrounding lines. Use it to navigate a large file, then read_file around the match.',
    parameters: {
      type: 'object',
      required: ['path', 'pattern'],
      properties: {
        path: str,
        pattern: str,
        context: { ...int, description: 'Lines of context around each match (default 2)' },
        ignore_case: { type: 'boolean' },
        literal: { type: 'boolean', description: 'Treat pattern as plain text' },
        max_results: int,
      },
    },
  },
  {
    name: 'delegate',
    description:
      'Hand parts of the work to sub-agents: each task runs in a fresh agent with its own, smaller context and the same tools (except delegate and update_plan), and reports back what it did. ' +
      'Use it for work that splits into independent parts (separate files, pages, modules, investigations), so each part gets a clear head and the main conversation stays small. ' +
      'Each task must be self-contained: say exactly what to do, which files it may change, and what to report; the sub-agent sees nothing of this conversation. Keep tasks on separate files: they may run at the same time. ' +
      'Tasks wait in a queue and run as many at a time as the model server allows; this call returns when all of them are finished. Give plan_step (the 1-based number of the plan step a task completes) so the plan updates as tasks finish. Up to 8 tasks per call.',
    parameters: {
      type: 'object',
      required: ['tasks'],
      properties: {
        tasks: {
          type: 'array',
          items: {
            type: 'object',
            required: ['title', 'instructions'],
            properties: { title: str, instructions: str, plan_step: int },
          },
        },
      },
    },
  },
  {
    name: 'update_plan',
    description:
      'The checklist the user watches while you work: the goal of their request and 3 to 8 concrete steps to reach it. Call it with goal and items before you start work that takes several steps (building or changing an app, a site, a feature, a fix across files). ' +
      'Make each step one piece of the result that can be finished and checked on its own (a page, a section, a feature), not one step for everything. ' +
      'Work through the steps one at a time. When a step is finished, mark it done: {"step": 2, "status": "done"}. You are then asked to review it, and the next step becomes active. ' +
      'Change the plan whenever it should change: when the user asks for something different, or you find a mistake or something missing. Send the whole list again (items) to add, drop, reword or reorder steps, or set a done step back to "active" to redo it. ' +
      'The work is finished when every step is done and the result is checked.',
    parameters: {
      type: 'object',
      properties: {
        goal: { ...str, description: 'What the user asked for, as the outcome to reach, in one sentence' },
        items: { type: 'array', description: 'The whole checklist, replacing the one before', items: { type: 'object', properties: { text: str, status: { type: 'string', description: 'pending, active, or done' } }, required: ['text'] } },
        step: { type: 'integer', minimum: 1, description: 'Instead of items: the number of one step to change (1 is the first)' },
        status: { type: 'string', description: 'With step: its new status (pending, active, or done)' },
        text: { ...str, description: 'With step: its new wording' },
      },
    },
  },
  {
    name: 'present_file',
    description: 'Show the user a file from the project in the chat: an image is displayed, audio and video get a player, anything else a link that opens it. Use it to hand over something you made or found (a generated image or sound, a report). It does not show you the file: use view_image or read_file for that.',
    parameters: { type: 'object', required: ['path'], properties: { path: str, caption: str } },
  },
  {
    name: 'view_image',
    description:
      `Look at an image in the project (png, jpg, gif, webp, svg, bmp, avif). The whole image is shown scaled to fit ${DEFAULT_VIEW_SIZE} px (max_size up to ${MAX_VIEW_SIZE}). ` +
      'To see detail, zoom: pass a region x, y, width, height in the ORIGINAL image\'s pixels and that region is shown at up to max_size, so a smaller region shows more real detail. ' +
      'grid: true overlays labelled coordinates (original pixels) to aim the next zoom. The reply states the original size, the region shown and the scale.',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        x: int,
        y: int,
        width: int,
        height: int,
        max_size: { ...int, minimum: 64, maximum: MAX_VIEW_SIZE },
        grid: { type: 'boolean' },
      },
    },
  },
  {
    name: 'media_info',
    description: 'What a video, audio or image file in the project holds: duration, size, frame rate and frame count, codecs, sample rate and channels.',
    parameters: { type: 'object', required: ['path'], properties: { path: str } },
  },
  {
    name: 'video_frames',
    description:
      'Extract video frames as PNGs: evenly spaced (`count`), at `times` (s), by `frames` index, every N s (`every`), or `first`/`last`. Use `last: true` + `save_as` to chain continuous shots, or `sheet: true` for a labelled contact sheet.',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        count: { ...int, minimum: 1, maximum: 60 },
        times: { type: 'array', items: { type: 'number' } },
        frames: { type: 'array', items: int },
        every: { type: 'number' },
        first: { type: 'boolean' },
        last: { type: 'boolean' },
        save_as: { type: 'string', description: 'Direct PNG output path for single frame.' },
        sheet: { type: 'boolean', description: 'Also save contact sheet (<output_dir>/sheet.png).' },
        output_dir: str,
        max_size: int,
      },
    },
  },
  {
    name: 'video_split',
    description: 'Cut a video at `at` (seconds) or `frames` into frame-exact `<name>-part-N.mp4` files.',
    parameters: {
      type: 'object',
      required: ['path'],
      properties: {
        path: str,
        at: { type: 'array', items: { type: 'number' } },
        frames: { type: 'array', items: int },
        output_dir: str,
      },
    },
  },
  {
    name: 'media_compose',
    description:
      'Compose videos, images, audio/SFX, and burnt-in text/image overlays on a timeline (.mp4/.webm, or .wav/.m4a with no clips to mix or extract audio). ' +
      'clips: sequential videos/stills with `id`, start/end trim, hold_start/hold_end, speed (0.25–4×), reverse, crop, zoom (Ken Burns), rotate, flip, adjust (color grade/vignette), fit, background, fades, transitions, volume/mute. ' +
      'audio: place by `at` OR lock to `at_clip` + `anchor` (`start|end|motion_peak`) + `offset` + `align_peak: true`, with start/end, speed, reverse, pan (-1..1), muted, loop/until, volume, fades, duck (0–1). ' +
      'overlays: burnt-in text/subtitles/lower-thirds (`kind: "text"`, animation `none|pop|slide_up|typewriter`) or image/logo/PiP (`kind: "image"`). `preview: true` renders fast 480p 12fps.',
    parameters: {
      type: 'object',
      required: ['output'],
      properties: {
        output: { type: 'string', description: '.mp4, .webm, .wav, or .m4a' },
        clips: {
          type: 'array',
          items: {
            type: 'object',
            required: ['path'],
            properties: {
              id: str,
              path: str,
              start: { type: 'number' },
              end: { type: 'number' },
              duration: { type: 'number' },
              hold_start: { type: 'number' },
              hold_end: { type: 'number' },
              speed: { type: 'number', minimum: 0.25, maximum: 4 },
              reverse: { type: 'boolean' },
              crop: { type: 'object', description: '{x,y,width,height,normalized?}' },
              zoom: { type: 'object', description: '{start,end,from_x?,from_y?,to_x?,to_y?}' },
              rotate: { type: 'number' },
              flip: { type: 'string', enum: ['horizontal', 'vertical', 'both'] },
              adjust: { type: 'object', description: '{brightness?,contrast?,saturation?,hue?,blur?,grayscale?,sepia?,invert?,opacity?,vignette?}' },
              fit: { type: 'string', enum: ['contain', 'cover'] },
              background: str,
              fade_in: { type: 'number' },
              fade_out: { type: 'number' },
              transition: { type: 'string', enum: [...TRANSITION_VALUES] },
              transition_duration: { type: 'number' },
              volume: { type: 'number' },
              mute: { type: 'boolean' },
            },
          },
        },
        audio: {
          type: 'array',
          items: {
            type: 'object',
            required: ['path'],
            properties: {
              path: str,
              at: { type: 'number' },
              at_clip: str,
              anchor: { type: 'string', enum: ['start', 'end', 'motion_peak'] },
              offset: { type: 'number' },
              peak_window: { type: 'array', items: { type: 'number' } },
              align_peak: { type: 'boolean' },
              start: { type: 'number' },
              end: { type: 'number' },
              volume: { type: 'number' },
              muted: { type: 'boolean' },
              speed: { type: 'number', minimum: 0.25, maximum: 4 },
              reverse: { type: 'boolean' },
              pan: { type: 'number', minimum: -1, maximum: 1 },
              fade_in: { type: 'number' },
              fade_out: { type: 'number' },
              loop: { type: 'boolean' },
              until: { type: 'number' },
              duck: { type: 'number' },
            },
          },
        },
        overlays: {
          type: 'array',
          description: 'Text/image overlays: {kind?:text|image, id?, start?, end?, duration?, at_clip?, anchor?:start|end, offset?, fade_in?, fade_out?, opacity?, text?, position?, size?, color?, stroke_color?, stroke_width?, background?, padding?, radius?, bold?, italic?, align?, animation?:none|pop|slide_up|typewriter, image_path?, path?, x?, y?, width?, height?, rotate?, flip?, layer_anchor?}.',
          items: { type: 'object' },
        },
        preview: { type: 'boolean' },
        background: str,
        keep_clip_audio: { type: 'boolean' },
        volume: { type: 'number' },
        fade_in: { type: 'number' },
        fade_out: { type: 'number' },
        width: int,
        height: int,
        fps: { type: 'number' },
        fit: { type: 'string', enum: ['contain', 'cover'] },
        duration: { type: 'number' },
      },
    },
  },
  ...VIDEO_TOOL_SPECS,
  {
    name: 'write_file',
    description: 'Create a file, or replace one you have read in full. Parent folders are created.',
    parameters: { type: 'object', required: ['path', 'content'], properties: { path: str, content: str } },
  },
  {
    name: 'append_file',
    description:
      'Add text to the end of a file (created with its folders if missing; no read needed). Write a long document in parts with it: one section per call, each continuing where the file ends. A newline is put between the old end and the new text when neither has one.',
    parameters: { type: 'object', required: ['path', 'content'], properties: { path: str, content: str } },
  },
  {
    name: 'edit_file',
    description: 'Replace exact text in a file you have read. old_string must match exactly once unless replace_all is true; include enough surrounding lines to make it unique.',
    parameters: { type: 'object', required: ['path', 'old_string', 'new_string'], properties: { path: str, old_string: str, new_string: str, replace_all: { type: 'boolean' } } },
  },
  {
    name: 'apply_patch',
    description:
      'Apply an atomic multi-file patch (add, update, move, or delete files in one call). ' +
      'Format:\n*** Begin Patch\n*** Update File: path/to/file.ts\n@@ optional anchor line\n context line\n-old line\n+new line\n*** Add File: path/to/new.ts\n+line 1\n*** Delete File: path/to/old.ts\n*** End Patch\n' +
      'Every update target must have been read with read_file first; if any hunk fails to match, no file is modified.',
    parameters: {
      type: 'object',
      required: ['patch'],
      properties: {
        patch: { ...str, description: 'Complete patch text wrapped in *** Begin Patch ... *** End Patch' },
      },
    },
  },
  ASK_USER_SPEC,
  {
    name: 'rename_file',
    description:
      'Rename or move a file or folder (including binary images/videos/audio and whole folders recursively; creates missing destination parent folders). Automatically updates matching paths inside review metadata, spoken transcript maps, and any video `project.json` timeline files unless `update_references` is false. Refuses to replace an existing destination unless overwrite is true.',
    parameters: {
      type: 'object',
      required: ['from', 'to'],
      properties: {
        from: { ...str, description: 'Existing file or folder path to move/rename.' },
        to: { ...str, description: 'New file or folder path.' },
        overwrite: { type: 'boolean', description: 'Replace destination if it already exists (default false).' },
        update_references: { type: 'boolean', description: 'Update matching paths in video project.json files (default true).' },
      },
    },
  },
  {
    name: 'copy_file',
    description:
      'Copy a file or folder recursively (works on binary videos, images, and audio — ideal for backing up a take like clips/shot2.mp4 -> clips/shot2-take1.mp4 before editing or regenerating). Creates missing parent folders; refuses to replace an existing destination unless overwrite is true.',
    parameters: {
      type: 'object',
      required: ['from', 'to'],
      properties: {
        from: { ...str, description: 'Existing file or folder path to copy.' },
        to: { ...str, description: 'Destination file or folder path.' },
        overwrite: { type: 'boolean', description: 'Replace destination if it already exists (default false).' },
      },
    },
  },
  {
    name: 'delete_file',
    description: 'Delete a file or folder (folders recursively).',
    parameters: { type: 'object', required: ['path'], properties: { path: str } },
  },
  {
    name: 'grep',
    description: 'Search file contents with a JavaScript regular expression (or literal string when literal: true). Returns matches grouped by file, or matching paths only when files_only: true.',
    parameters: {
      type: 'object',
      required: ['pattern'],
      properties: {
        pattern: str,
        path: str,
        glob: { ...str, description: 'Only files whose name or path matches, e.g. *.ts' },
        ignore_case: { type: 'boolean' },
        literal: { type: 'boolean', description: 'Match pattern as plain literal text instead of regex' },
        context: { ...int, minimum: 0, maximum: 5, description: 'Lines of surrounding context to include (0-5)' },
        files_only: { type: 'boolean', description: 'Return only matching file paths' },
        max_results: int,
      },
    },
  },
  {
    name: 'glob',
    description: 'Find files by glob, e.g. src/**/*.ts.',
    parameters: { type: 'object', required: ['pattern'], properties: { pattern: str, path: { ...str, description: 'The folder to look in (default: the whole project)' } } },
  },
  {
    name: 'code_run',
    // (what a script that reaches for a page is told: browserHint below; one that reaches for exec: execHint. What the
    // Python part says was tried on Zipp's engine with the file map host.ts gives it: sentCode.test.ts)
    description:
      'Run JavaScript or Python on the Zipp VM, sandboxed in a Worker, to compute, transform data or answer with code. Paths are project-relative ("/" is the root). ' +
      'JavaScript: Node-style require("fs"|"path"), fs.readFileSync/writeFileSync/readdirSync/statSync, fs.walkSync, fs.grepSync, global fetch(), process.argv; top-level await works; the last expression\'s value is returned as `result`. ' +
      'Python 3 subset (math, json, re, csv, collections, itertools, dataclasses, statistics, fractions, hashlib; no pip, and no exec, eval, compile or runpy; its clock is UTC, where JavaScript and the shell have local time): open() sees the project\'s files (one over 2 MiB is read as it is opened; `files` picks which ones listings show) and files it writes are saved back. ' +
      'Python `code` runs at the project root, where a project module imports by its path (from apps.game import main loads /apps/game/main.py; sys.path changes nothing); a script run with `file` imports the modules beside it by name, and one named test_*.py runs its test_ functions as pytest does. ' +
      'Network requests go through the /internet gate and only reach sites that allow cross-origin requests from a browser.',
    parameters: {
      type: 'object',
      properties: {
        language: { type: 'string', enum: ['javascript', 'python'] },
        code: str,
        file: { ...str, description: 'Run this project file instead of code' },
        args: { type: 'array', items: str },
        files: { type: 'array', items: str, description: 'Python only: globs of files open() should see' },
        stdin: str,
        timeout_secs: { ...int, minimum: 1, maximum: MAX_TIMEOUT_S },
      },
    },
  },
  {
    name: 'sandbox_shell',
    description:
      'Run shell commands in OAIY\'s emulated POSIX-style shell (on the Zipp VM, confined to the project; "/" is the project root). ' +
      'Bash syntax (pipes, && || ;, redirects, heredocs, $VAR/$(...)/$((...)), arrays, brace expansion, globs, if/for/while/case, functions) and built-in ls cat head tail grep find sed awk sort uniq cut tr wc diff patch mkdir cp mv rm touch tree xargs tee printf echo, ' +
      'jq, tar zip unzip gzip, md5sum/sha256sum, xxd, file, column, bc, and git (a local repository in .git/: init status add commit log diff show branch switch merge stash reset restore tag; no remotes), ' +
      'curl/wget (through the /internet gate; CORS applies), and node/js FILE and python FILE / -m / -c on Zipp. ' +
      'There are no real processes: npm install, pip install and compilers are not available. The working directory and exported variables persist between calls. Run `help` for details.',
    parameters: { type: 'object', required: ['command'], properties: { command: str, timeout_secs: { ...int, minimum: 1, maximum: MAX_TIMEOUT_S } } },
  },
  {
    name: 'softn_docs',
    description:
      'The SoftN reference: how to write SoftN apps. With no arguments: the map of everything there is (the writing guide\'s sections, the published guides, every component, the example apps). ' +
      '`topic` reads one: "web-starters" for Vanilla JS, React and Vue projects, "guide" for the current app\'s writing guide (read it before your first app), "guide#<words from a heading>" for one section (e.g. "guide#mistakes"), or a published guide\'s slug, optionally "#section" (e.g. "xdb-data", "state-events#events"). ' +
      '`search` finds words across the guide, the guides, the component reference and the example apps\' source, best first, each with a snippet and how to open it: use it when you need to know how something is done (e.g. "timer interval", "@change Select", "save to storage").',
    parameters: { type: 'object', properties: { topic: str, search: str, app: { ...str, description: 'The app folder, so the guide matches its language (JavaScript or Python logic)' } } },
  },
  {
    name: 'softn_components',
    description: 'The exact reference for SoftN components you are about to use: every prop with its type and allowed values, events (@name), children, and a usage example. Generated from the component sources, so it is authoritative: check here instead of guessing a prop.',
    parameters: { type: 'object', required: ['names'], properties: { names: { type: 'array', items: { type: 'string' }, description: 'Component names, e.g. ["Table", "Tabs"]; up to 12' } } },
  },
  {
    name: 'softn_examples',
    description:
      'Small apps that work as they stand, to change into another: kept-list (a form and a list that is kept: add, tick, delete, totals) , calculator (fields and an answer) and timer (a time that runs: a countdown, work and breaks, a stopwatch). Editable Container v2 starters (vanilla-js, react, vue, react-php with a PHP backend + XDB SQLite, fullstack-sqlite with a JS one), two-agents (an app whose agents are AI models, asked through OAIY) and complete classic SoftN apps. ' +
      'No arguments: the list. `name`: an app\'s files and manifest. `name` + `file`: read one of its files. `name` + `install_to`: copy the whole app into the project, into the new folder named, such as apps/shopping (it then shows in the preview; start from it or take parts of it).',
    parameters: { type: 'object', properties: { name: str, file: str, install_to: str } },
  },
  {
    name: 'softn_check',
    description: 'Check a SoftN app (classic or Container v2 full-stack): its files (manifest.json, backend config, SQLite schemas/seeds via XDB WASM, listed files, JSON, permissions, logic syntax) and a real render in the live preview, which switches to show it, returning load and render errors. Run it after every change to a SoftN app, and fix what it reports. With several apps in the project, name the one with `app` (its folder; "/" for the project root).',
    parameters: { type: 'object', properties: { app: { ...str, description: 'The app\'s folder, e.g. "apps/tasks"; optional when the project has one app' } } },
  },
  {
    name: 'softn_inspect',
    description: 'Describe what a SoftN app (classic or Container v2) shows in the live preview right now, as text: headings, text, buttons, inputs with their values, checkboxes, selects, links, images and canvases, plus any errors the app reported. Use it to confirm the page looks as intended.',
    parameters: { type: 'object', properties: { app: { ...str, description: 'The app\'s folder; optional when the project has one app' } } },
  },
  {
    name: 'softn_interact',
    description:
      'Exercise a SoftN app (classic or Container v2, including full-stack backend & XDB SQLite flows) in the live preview: a list of actions, run in order, then the page as text and any errors the app raised. ' +
      'Actions: {"click": "<button or link text or label>"}, {"fill": "<input label or placeholder>", "value": "..."}, {"select": "<select label>", "value": "<option>"} (a select that takes several: "value": ["<option>", "<option>"], exactly those chosen), {"key": "Enter" | "ArrowUp" | "a" …}, {"wait": 500}. Add "nth": 2 to pick the second match. ' +
      'To repeat a key or a click add "times": {"key": "ArrowRight", "times": 10}; to keep a key down, as a game needs to move, add "hold" in ms: {"key": "ArrowRight", "hold": 400} (a few hundred ms moves a step or two; a call holds keys 8 s at most in all). At most 20 actions a call. ' +
      'State carries over between calls until the app is changed or re-rendered.',
    parameters: {
      type: 'object',
      required: ['actions'],
      properties: { app: { ...str, description: 'The app\'s folder; optional when the project has one app' }, actions: { type: 'array', items: { type: 'object' } } },
    },
  },
  {
    name: 'sqlite_list_databases',
    description: 'List SQLite databases (.db/.sqlite files, manifest.json `databases` entries, and .sql / .json seed files) in a SoftN app or project.',
    parameters: {
      type: 'object',
      properties: { app: { ...str, description: 'The app\'s folder, e.g. "apps/tracker"; optional when the project has one app (use "/" for project root)' } },
    },
  },
  {
    name: 'sqlite_schema',
    description: 'Inspect the schema of a SoftN app\'s XDB SQLite database (tables, columns, types, primary keys, constraints, indexes, views, triggers, and row counts) using the bundled XDB SQLite WASM engine.',
    parameters: {
      type: 'object',
      properties: {
        app: { ...str, description: 'The app\'s folder; optional when the project has one app' },
        database: { ...str, description: 'Database name or file path (e.g. "app", "db/app.db"); defaults to the app\'s primary database' },
        table: { ...str, description: 'Optional single table name to inspect' },
      },
    },
  },
  {
    name: 'sqlite_query',
    description: 'Run a read-only SQL query (SELECT, WITH, EXPLAIN, PRAGMA, VALUES) against a SoftN app\'s XDB SQLite database in the project (its file or seeds) and return columns and rows. The running preview has its own copy: see what was entered there with softn_inspect.',
    parameters: {
      type: 'object',
      required: ['sql'],
      properties: {
        app: { ...str, description: 'The app\'s folder; optional when the project has one app' },
        database: { ...str, description: 'Database name or file path; defaults to the app\'s primary database' },
        sql: { ...str, description: 'Read-only SQL query (use ? placeholders with `params`)' },
        params: { type: 'array', description: 'Optional positional bind parameters' },
        limit: { ...int, minimum: 1, maximum: 500, description: 'Maximum rows to return (default 100, max 500)' },
      },
    },
  },
  {
    name: 'sqlite_execute',
    description: 'Execute DDL or DML SQL (CREATE TABLE, ALTER TABLE, INSERT, UPDATE, DELETE, multi-statement scripts) against a SoftN app\'s XDB SQLite database via XDB WASM and save the updated SQLite .db binary into the app.',
    parameters: {
      type: 'object',
      required: ['sql'],
      properties: {
        app: { ...str, description: 'The app\'s folder; optional when the project has one app' },
        database: { ...str, description: 'Database name or file path (default "db/app.db" or manifest primary)' },
        sql: { ...str, description: 'SQL statement(s) to execute' },
        params: { type: 'array', description: 'Optional positional bind parameters' },
        register_in_manifest: { type: 'boolean', description: 'Register a newly created database in manifest.json `databases` (default true for Container v2 apps)' },
      },
    },
  },
  {
    name: 'page_check',
    description:
      'Check a web page (an .html file of the project, with its CSS, images and JavaScript) in the live preview, which switches to show it: it renders the page, runs its scripts and returns script errors and files that did not load. ' +
      'The page\'s JavaScript runs on the Zipp VM against the page\'s real DOM, so classic browser JavaScript works (DOM, events, timers, canvas, localStorage, fetch of the project\'s own files) and bundled offline Three.js <script type="module"> imports (three, three/addons/...) work; arbitrary ES module imports between files, JSX, and the internet (other CDN scripts, web fonts, remote images) do not. Errors inside async code other than handlers may go unreported. Run it after every change to a page. ' +
      'A SoftN app\'s pages (its index.html, pages/*.html) are the app\'s, not web pages: softn_check checks them.',
    parameters: { type: 'object', properties: { path: { ...str, description: 'The page, e.g. "site/index.html" (a folder means its index.html); optional when the project has one page' } } },
  },
  {
    name: 'page_inspect',
    description: 'Describe what a web page shows in the live preview right now, as text: headings, text, buttons and other clickable things, inputs with their values, links, images and canvases, plus errors the page reported.',
    parameters: { type: 'object', properties: { path: { ...str, description: 'The page; optional when the project has one page or the preview shows one' } } },
  },
  {
    name: 'page_interact',
    description:
      'Use a web page in the live preview the way a person would, to test that it works: a list of actions, run in order, then the page as text and any errors it raised. ' +
      'Actions: {"click": "<button, link or clickable text, or a label>"}, {"fill": "<input label or placeholder>", "value": "..."}, {"select": "<select label>", "value": "<option>"} (a select that takes several: "value": ["<option>", "<option>"], exactly those chosen), {"key": "Enter" | "ArrowUp" | "a" …}, {"wait": 500}. Add "nth": 2 to pick the second match. ' +
      'To repeat a key or a click add "times": {"key": "ArrowRight", "times": 10}; to keep a key down, as a game needs to move, add "hold" in ms: {"key": "ArrowRight", "hold": 400} (a few hundred ms moves a step or two; a call holds keys 8 s at most in all). At most 20 actions a call. ' +
      'State carries over between calls until the page is changed or re-rendered.',
    parameters: {
      type: 'object',
      required: ['actions'],
      properties: { path: { ...str, description: 'The page; optional when the project has one page or the preview shows one' }, actions: { type: 'array', items: { type: 'object' } } },
    },
  },
  {
    name: 'preview_screenshot',
    description:
      'See how a web page, SoftN app or 3D model looks: a screenshot of the live preview at its current screen size (preview_viewport sets it), shown to you as an image. Look at it and fix what looks wrong: layout, spacing, overflow, alignment, contrast, text that is cut off. ' +
      '`full_page` captures the whole scrolling page instead of one screen; `save_to` also saves the PNG in the project (then view_image can zoom into parts of it). ' +
      'A 3D model (a .glb or .gltf path) is shown from four sides in one image (front, right, back, top), with its size, triangles, colours and textures in the text; `yaw` and `pitch` (degrees) show it from one angle instead: yaw 0 is its front (+Z), 90 its right side, 180 its back; pitch 90 looks down on it.',
    parameters: {
      type: 'object',
      properties: {
        path: { ...str, description: 'A web page, e.g. "index.html", or a 3D model, e.g. "assets/models/lamp.glb"; or leave it out for what the preview shows' },
        app: { ...str, description: 'A SoftN app\'s folder, instead of a page' },
        full_page: { type: 'boolean' },
        yaw: { type: 'number', description: 'A 3D model: the angle around it, in degrees' },
        pitch: { type: 'number', description: 'A 3D model: the angle above it (-90 to 90), in degrees' },
        save_to: { ...str, description: 'A .png path in the project, e.g. "screenshots/home-phone.png"' },
      },
    },
  },
  {
    name: 'preview_viewport',
    description:
      `Set the screen size the live preview shows pages and apps at, for responsive design: a preset (${Object.entries(VIEWPORTS).map(([k, v]) => `${k} ${v.width}×${v.height}`).join(', ')}), "fit" (the preview pane's own size), or width and height in CSS pixels (200-3840). ` +
      'The page lays out at that size (media queries, innerWidth), and the size stays for later checks and screenshots until changed. With no arguments it reports the current size.',
    parameters: { type: 'object', properties: { preset: { type: 'string', enum: [...Object.keys(VIEWPORTS), 'fit'] }, width: int, height: int } },
  },
  {
    name: 'softn_import',
    description: 'Unpack a .softn file (a zipped SoftN app) that is in the project into a new folder of its own, named after the app (never over existing files), and list what it holds. Uploaded .softn files are unpacked already; use this for one that is not, or to get a fresh copy of the original to compare with or start again from. Then change the unpacked app in place, or read it and write a new app in another folder, as the user asks.',
    parameters: { type: 'object', required: ['path'], properties: { path: { ...str, description: 'The .softn (or .zip) file, e.g. "uploads/Tasks.softn"' }, parent: { ...str, description: 'Folder to unpack under (default: the project root)' } } },
  },
  {
    name: 'web_fetch',
    description: 'Fetch a URL as text through the /internet gate. From a browser only sites that allow cross-origin requests (CORS) answer.',
    parameters: { type: 'object', required: ['url'], properties: { url: str, max_chars: int } },
  },
  WEB_SEARCH,
  BROWSER,
];

/**
 * What code_run says of a script that reached for a page, or null: it runs scripts with no page, no browser and no
 * timers, and a model with its thinking off ran a web game's script there eight times over, each time another
 * thing "not defined" (document, setInterval, …), never trying the page's own tools.
 */
export function browserHint(output: string): string | null {
  const missing = /\b(document|window|navigator|localStorage|sessionStorage|requestAnimationFrame|cancelAnimationFrame|HTMLElement|HTMLCanvasElement|Image|Audio|alert|location|setInterval|setTimeout|clearInterval|clearTimeout) is not defined\b/.exec(output);
  if (!missing) return null;
  return `${missing[1]} belongs to a browser: code_run runs scripts with no page, no browser and no timers, so running a page's script here only finds what is missing. Test a web page in the preview (page_check, page_interact, preview_screenshot) and a SoftN app with softn_check and softn_interact.`;
}

/** The names Zipp's Python gives code it was given as text (code_run's `code`, python -c, a pipe), where it says an error was raised. */
export const SENT_CODE_FILE = /^(?:__main__\.py|__oaiy_main__\.py|<stdin>|<string>)$/;

/**
 * What code_run or sandbox_shell says of Python that reached for exec, eval or compile (`stderr`: its errors), or null.
 * The sandbox's Python (Zipp's) has none of them, nor runpy: Nanbeige 4.3 33B, loading a snake game's
 * main.py to test it, sent code_run a script that exec'd its text six times over, told each time to fix "the file the
 * error points to". `source`: the code or command that ran, for the module it was after (a quoted path to a .py file).
 * What it says to do instead was tried on Zipp's engine (sentCode.test.ts): code given as text runs at the project root,
 * where a project file imports by its path; a script run as a file, or `python -c` in a folder, imports the modules beside
 * it by name; a file named test_*.py runs its test_ functions as pytest does; a syntax error is reported on import.
 */
export function execHint(stderr: string, source: string, tool: 'code_run' | 'sandbox_shell'): string | null {
  const missing = /NameError: name '(exec|eval|compile)' is not defined(?: \(([^()\n]+?):(\d+)(?::\d+)?\))?/.exec(stderr);
  if (!missing) return null;
  // (the shell's own py_compile and compileall call compile())
  const checker = tool === 'sandbox_shell' ? /-m\s*(py_compile|compileall)\b/.exec(source) : null;
  if (checker) return `python -m ${checker[1]} needs compile(), which this sandbox's Python does not have, so it cannot run here. To check that a file parses, import it (a syntax error is reported with its file and line) or run it.`;
  const [, called, where, line] = missing;
  // Called in a file of the project rather than in the code sent: that file, and the module for the example.
  const inFile = !!where && !SENT_CODE_FILE.test(where);
  const wanted = /["'`]\/?((?:[A-Za-z_]\w*\/)*)([A-Za-z_]\w*)\.py["'`]/.exec(source) ?? (inFile && where.includes('/') ? /^\/?((?:[A-Za-z_]\w*\/)*)([A-Za-z_]\w*)\.py$/.exec(where) : null);
  // (a module, not __main__ or a package's __init__; else an example)
  const [dir, name] = wanted && !/^__\w+__$/.test(wanted[2]) ? [wanted[1].replace(/\/$/, ''), wanted[2]] : ['apps/game', 'main'];
  const byPath = dir ? `from ${dir.replace(/\//g, '.')} import ${name}` : `import ${name}`;
  const file = `/${dir ? `${dir}/` : ''}${name}.py`;
  const beside = `/${dir ? `${dir}/` : ''}test_${name}.py`;
  const how = tool === 'code_run'
    ? `code given as text runs at the project's root, where a project file imports by its path (${byPath} loads ${file}; changing sys.path does not change where imports are found). Or write the test as a file beside the module, named test_*.py (${beside}, which can import ${name}), and run it with code_run's file: its test_ functions run as pytest runs them.`
    : `python FILE imports the modules beside FILE by name, and python -c imports those of the working folder (${dir ? `cd /${dir}, then ` : ''}import ${name}); from the project's root a project file imports by its path (${byPath}). A file named test_*.py run with python runs its test_ functions as pytest runs them.`;
  const why = inFile ? `, and ${where} calls ${called} on its line ${line}: write that part without it. To load another file's code, import it as a module:` : `, so a script cannot run another file's code from its text. Import the module instead:`;
  return `exec, eval and compile do not exist in this sandbox's Python (nor does runpy)${why} ${how}`;
}

/**
 * What code_run's (or the shell's) Python is told when code given as text cannot import a module of the project by its
 * name (`ModuleNotFoundError: No module named 'main'`): it is the project's file of that name, and code given as text runs
 * at the project's root, where changing sys.path does nothing, so it imports by its path. Told only that the error was in
 * its code, Nanbeige 4.3 33B sent `sys.path.insert(0, "/apps/snake"); importlib.import_module("main")` six times, and three
 * more after its conversation was compacted. `filesNamed`: the project's files of a name (`main.py`), as paths from its
 * root; the one sys.path was pointed at where there are several. Null where the module is no file of the project, or the
 * import that failed is a project file's own.
 */
export function moduleHint(stderr: string, source: string, tool: 'code_run' | 'sandbox_shell', filesNamed: (file: string) => string[]): string | null {
  const missing = /ModuleNotFoundError: No module named '([A-Za-z_]\w*)'(?: \(([^()\n]+?):\d+(?::\d+)?\))?/.exec(stderr);
  if (!missing) return null;
  const [, name, where] = missing;
  if (where && !SENT_CODE_FILE.test(where)) return null;
  const found = filesNamed(`${name}.py`).map((p) => p.replace(/^\/+/, ''));
  if (!found.length) return null;
  const pointed = /sys\.path\.(?:insert|append)\([^)]*?["'`]\/?([^"'`]+?)\/?["'`]\s*\)/.exec(source)?.[1];
  const path = found.find((p) => p === `${pointed}/${name}.py`) ?? found[0];
  const dir = path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '';
  // (a folder whose names are Python's imports by its path; another, such as my-game, only beside it)
  const byPath = /^[A-Za-z_]\w*(\/[A-Za-z_]\w*)*$/.test(dir) ? `from ${dir.replace(/\//g, '.')} import ${name}` : null;
  const beside = `/${dir ? `${dir}/` : ''}test_${name}.py`;
  if (tool === 'sandbox_shell') {
    return `${name} is the project's /${path}. python -c imports the modules of its working folder by name: cd /${dir} first, then import ${name}${byPath ? `; or, from the project's root, ${byPath}` : ''}. Changing sys.path does not change where imports are found here.`;
  }
  return `${name} is the project's /${path}. Code given to code_run as text runs at the project's root, and changing sys.path does not change where imports are found here: ${byPath ? `import it by its path, ${byPath}. Or ` : ''}write the test as a file beside it (${beside}, which imports ${name} by name) and run that file with code_run's file.`;
}

/** A file a search passed over, and why (its size, or that it is not text). */
interface SkippedFile {
  path: string;
  why: string;
}

/** What a search says of the files it could not look in ('' for none): without it, "no matches" reads as "not there". */
function notSearched(skipped: SkippedFile[] | undefined): string {
  if (!skipped?.length) return '';
  const named = skipped.slice(0, 5).map((f) => `${f.path} (${f.why})`).join(', ');
  return `\n[${skipped.length === 1 ? '1 file was' : `${skipped.length} files were`} not searched: ${named}${skipped.length > 5 ? `, and ${skipped.length - 5} more` : ''}]`;
}

function cut(text: string, max = OUTPUT_CHARS): string {
  if (text.length <= max) return text;
  const head = text.slice(0, Math.floor(max * 0.7));
  const tail = text.slice(-Math.floor(max * 0.25));
  return `${head}\n\n[... ${text.length - head.length - tail.length} characters omitted ...]\n\n${tail}`;
}

/** A project file's bytes, or an error naming it. */
/** The project's files of a name (`main.py`), as paths from its root: what [`moduleHint`] looks a module up in. */
function pyFilesNamed(vfs: Vfs): (file: string) => string[] {
  return (file) =>
    vfs
      .walk('/', { limit: 50_000 })
      .entries.filter((e) => e.type === 'file' && (e.path.replace(/^\/+/, '') === file || e.path.endsWith(`/${file}`)))
      .map((e) => e.path.replace(/^\/+/, ''))
      .slice(0, 20);
}

function projectBytes(vfs: Vfs, path: string): Uint8Array {
  if (vfs.stat(`/${path}`)?.type !== 'file') throw new Error(`/${path} does not exist`);
  return vfs.readBytes(`/${path}`);
}

/** The output format media_compose writes, from the path. */
function edit_format(path: string): 'mp4' | 'webm' | 'wav' | 'm4a' | 'ogg' {
  const ext = path.slice(path.lastIndexOf('.') + 1).toLowerCase();
  if (ext === 'mp4' || ext === 'webm' || ext === 'wav' || ext === 'm4a') return ext;
  if (ext === 'ogg' || ext === 'opus') return 'ogg';
  throw new Error(`write .mp4 or .webm for a video, .wav or .m4a for sound (not .${ext})`);
}

/** A file in the project, sent to a service as it is. */
function projectFile(vfs: Vfs, raw: string): MediaFile {
  const key = normalizePath(raw);
  if (vfs.stat(`/${key}`)?.type !== 'file') throw new Error(`/${key} does not exist`);
  const ext = key.split('.').pop()!.toLowerCase();
  return { bytes: vfs.readBytes(`/${key}`), mime: ext === 'mp3' ? 'audio/mpeg' : `audio/${ext}`, name: key.split('/').pop()! };
}

/** An image in the project, for a reference or a start frame. */
function projectImage(vfs: Vfs, raw: string): MediaFile {
  const key = normalizePath(raw);
  const mime = imageMimeFor(key);
  if (!mime || mime === 'image/svg+xml') throw new Error(`/${key} is not a picture the service can take (png, jpg, webp, gif)`);
  if (vfs.stat(`/${key}`)?.type !== 'file') throw new Error(`/${key} does not exist`);
  return { bytes: vfs.readBytes(`/${key}`), mime, name: key.split('/').pop()! };
}

function need(input: Record<string, unknown>, key: string): string {
  const value = input[key];
  if (typeof value !== 'string') throw new Error(`expected \`${key}\` as a string`);
  return value;
}

function timeoutOf(input: Record<string, unknown>): number {
  const secs = typeof input.timeout_secs === 'number' ? input.timeout_secs : DEFAULT_TIMEOUT_S;
  return Math.min(Math.max(Math.round(secs), 1), MAX_TIMEOUT_S) * 1000;
}

/** Describe leading whitespace concisely (e.g. `2 spaces`, `1 tab`, `0 spaces`). */
function describeIndent(line: string): string {
  const m = /^[ \t]*/.exec(line);
  const ws = m ? m[0] : '';
  if (!ws) return 'no leading indent';
  const tabs = (ws.match(/\t/g) ?? []).length;
  const spaces = ws.length - tabs;
  if (tabs && spaces) return `${tabs} tab${tabs === 1 ? '' : 's'} + ${spaces} space${spaces === 1 ? '' : 's'}`;
  if (tabs) return `${tabs} tab${tabs === 1 ? '' : 's'}`;
  return `${spaces} space${spaces === 1 ? '' : 's'}`;
}

/** An edit whose text was escaped once too often, as it was meant: null where that is not in the file either. */
function spelledOut(text: string, oldString: string, newString: string): [string, string] | null {
  if (!/\\[nt"']/.test(oldString)) return null;
  const read = (words: string) => words.replace(/\\([nrt"'`\\])/g, (_, c: string) => ({ n: '\n', r: '\r', t: '\t' })[c] ?? c);
  const crlf = text.includes('\r\n');
  const fits = (words: string) => (crlf ? words.replace(/\r?\n/g, '\r\n') : words);
  for (const stray of ['', '"']) {
    if (stray && !oldString.endsWith(stray)) break;
    const was = fits(read(oldString.slice(0, oldString.length - stray.length)));
    if (!was.trim() || !text.includes(was)) continue;
    const left = stray && newString.endsWith(stray) ? newString.slice(0, -1) : newString;
    // (one with line breaks of its own was written as it is meant: a "\n" in it is the code's)
    return [was, left.includes('\n') ? left : read(left)];
  }
  return null;
}

/**
 * Diagnose why `old_string` was not found in `text`:
 *   Stage A: exact match ignoring leading/trailing horizontal whitespace -> report exact line range,
 *            indentation mismatch, and verbatim numbered lines.
 *   Stage B: multi-line bigram sliding-window match across all non-empty needle lines.
 */
function diagnoseEditMismatch(text: string, needle: string): string {
  const fileLines = text.split('\n').map((l) => l.replace(/\r$/, ''));
  const needleLines = needle.split('\n').map((l) => l.replace(/\r$/, ''));

  // Stage A: indentation / horizontal-whitespace-only mismatch
  const normNeedle = needleLines.map((l) => l.trim());
  if (normNeedle.some((l) => l.length > 0) && normNeedle.length <= fileLines.length) {
    const normFile = fileLines.map((l) => l.trim());
    for (let start = 0; start <= normFile.length - normNeedle.length; start++) {
      let ok = true;
      for (let j = 0; j < normNeedle.length; j++) {
        if (normFile[start + j] !== normNeedle[j]) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      // Find first line with an indentation or trailing-whitespace difference.
      let diffNote = 'different whitespace';
      for (let j = 0; j < needleLines.length; j++) {
        const expected = needleLines[j]!;
        const actual = fileLines[start + j]!;
        if (expected === actual) continue;
        const expLead = /^[ \t]*/.exec(expected)?.[0] ?? '';
        const actLead = /^[ \t]*/.exec(actual)?.[0] ?? '';
        if (expLead !== actLead) {
          diffNote = `different indentation (expected ${describeIndent(expected)}, file has ${describeIndent(actual)})`;
        } else {
          diffNote = 'different trailing whitespace';
        }
        break;
      }
      const from = start + 1;
      const to = start + needleLines.length;
      const span = from === to ? `line ${from}` : `lines ${from}-${to}`;
      const shown = fileLines
        .slice(start, Math.min(fileLines.length, start + Math.min(needleLines.length + 1, 10)))
        .map((l, i) => `${start + i + 1}\t${l}`)
        .join('\n');
      return `. Found matching text at ${span} with ${diffNote}. Verbatim lines:\n${shown}`;
    }
  }

  // Stage B: multi-line fuzzy window across all non-empty needle lines
  const near = nearestBlockHint(fileLines, needleLines, 8);
  return near ? `. The closest lines are:\n${near}` : '';
}

/**
 * The place an edit means where only its spacing is not the file's: whole lines that are the same but for how far in they
 * stand, in one place of the file and no other. Gives the file's own lines, and the new ones set in as those are. A
 * third of a small model's edits were refused, many over a `</html>` written two spaces in; refused three times, it
 * wrote the page again from memory and lost half of it. In Python, where how far in a line stands is what it means, only
 * where all of them are out by the same.
 */
export function spacingAside(text: string, oldString: string, newString: string, strict = false): [was: string, now: string] | null {
  const lines = (s: string) => s.replace(/\r/g, '').split('\n');
  const bare = (line: string) => line.trim().replace(/[ \t]+/g, ' ');
  const lead = (line: string) => /^[ \t]*/.exec(line)![0];
  const trimmed = (all: string[]) => {
    const from = all.findIndex((l) => l.trim());
    return from < 0 ? [] : all.slice(from, all.length - [...all].reverse().findIndex((l) => l.trim()));
  };
  const file = lines(text);
  const old = trimmed(lines(oldString));
  if (!old.some((l) => /[\p{L}\p{N}]/u.test(l)) || old.join('').trim().length < 6 || old.length > file.length) return null;
  const want = old.map(bare);
  const places: number[] = [];
  for (let at = 0; at + want.length <= file.length && places.length < 2; at++) if (want.every((l, j) => bare(file[at + j]!) === l)) places.push(at);
  if (places.length !== 1) return null;
  const was = file.slice(places[0], places[0]! + old.length);
  const filled = old.flatMap((l, i) => (l.trim() ? [i] : []));
  const first = filled[0]!;
  const shifts = new Map(filled.map((i) => [lead(old[i]!), lead(was[i]!)] as const).reverse());
  // (how far the first line is out, for a line set in as none of the old ones was)
  const [from, to] = [lead(old[first]!), lead(was[first]!)];
  if (strict && filled.some((i) => lead(was[i]!).length - lead(old[i]!).length !== to.length - from.length)) return null;
  const now = (newString.trim() ? trimmed(lines(newString)) : []).map((line) => {
    if (!line.trim()) return '';
    const same = old.findIndex((l) => l === line);
    if (same >= 0) return was[same]!;
    const own = lead(line);
    return (shifts.get(own) ?? (own.startsWith(from) ? to + own.slice(from.length) : to.endsWith(from) && own.length < from.length ? to.slice(0, Math.max(0, to.length - (from.length - own.length))) : own)) + line.slice(own.length);
  });
  const nl = text.includes('\r\n') ? '\r\n' : '\n';
  // (taken by line: the same words may begin in the middle of a longer line before)
  return [was.join(nl), now.join(nl)];
}

/** The one other file of the same folder that has this text: a model with two files before it names the wrong one. */
function besides(vfs: Vfs, key: string, needle: string): string | null {
  const wanted = needle.trim().replace(/\r\n/g, '\n');
  if (wanted.length < 12) return null;
  const folder = key.split('/').slice(0, -1).join('/');
  const found = vfs.list(`/${folder}`).filter((f) => f.type === 'file').map((f) => (folder ? `${folder}/${f.name}` : f.name)).filter((path) => {
    if (path === key || !/\.\w+$/.test(path) || /\.(?:png|jpe?g|webp|gif|glb|wasm|mp[34]|wav|zip|softn|pdf|db|sqlite3?)$/i.test(path)) return false;
    return vfs.stat(`/${path}`)!.size < 300_000 && vfs.readText(`/${path}`).replace(/\r\n/g, '\n').includes(wanted);
  });
  return found.length === 1 ? found[0]! : null;
}

/** 1-based line numbers where `needle` starts inside `text` (up to `limit` positions). */
function occurrenceLines(text: string, needle: string, limit = 10): number[] {
  const lines: number[] = [];
  let pos = 0;
  let lineNo = 1;
  let scanned = 0;
  while (lines.length < limit) {
    const idx = text.indexOf(needle, pos);
    if (idx < 0) break;
    for (let i = scanned; i < idx; i++) {
      if (text.charCodeAt(i) === 10) lineNo++;
    }
    scanned = idx;
    lines.push(lineNo);
    pos = idx + Math.max(1, needle.length);
  }
  return lines;
}

const MAX_READ_SPANS = 512;

function invalidateReadSpans(ctx: ToolContext, key: string): void {
  if (!ctx.readSpans?.size) return;
  const prefix = `${key}\0`;
  for (const spanKey of [...ctx.readSpans.keys()]) {
    if (spanKey.startsWith(prefix)) ctx.readSpans.delete(spanKey);
  }
}

/** Clear read-version and read-span caches for `key` and every descendant under `key/`. */
function invalidateReadTree(ctx: ToolContext, key: string): void {
  const dirPrefix = `${key}/`;
  for (const k of [...ctx.reads.keys()]) {
    if (k === key || k === `${key}#partial` || k.startsWith(dirPrefix)) {
      ctx.reads.delete(k);
    }
  }
  if (!ctx.readSpans?.size) return;
  for (const spanKey of [...ctx.readSpans.keys()]) {
    const fileKey = spanKey.slice(0, spanKey.indexOf('\0'));
    if (fileKey === key || fileKey.startsWith(dirPrefix)) {
      ctx.readSpans.delete(spanKey);
    }
  }
}

/** Snapshot current VFS versions for any `ctx.reads` entries under `fromKey` before a rename. */
function snapshotReadVersions(ctx: ToolContext, fromKey: string, vfs: Vfs): Map<string, number> {
  const dirPrefix = `${fromKey}/`;
  const versions = new Map<string, number>();
  for (const k of ctx.reads.keys()) {
    const isPartial = k.endsWith('#partial');
    const raw = isPartial ? k.slice(0, -'#partial'.length) : k;
    if ((raw === fromKey || raw.startsWith(dirPrefix)) && !versions.has(raw) && vfs.exists(`/${raw}`)) {
      versions.set(raw, vfs.version(`/${raw}`));
    }
  }
  return versions;
}

/** Remap prior fresh `ctx.reads` versions from `fromKey` (file or folder subtree) to `toKey` after a rename. */
function remapReadTree(ctx: ToolContext, fromKey: string, toKey: string, vfs: Vfs, prevVersions?: Map<string, number>): void {
  const dirPrefix = `${fromKey}/`;
  const snapshotReads = new Map(ctx.reads);
  const moved: Array<[string, number]> = [];
  for (const [k, ver] of snapshotReads.entries()) {
    if (k === fromKey || k === `${fromKey}#partial`) {
      const isPartial = k.endsWith('#partial');
      const baseVer = isPartial ? snapshotReads.get(fromKey) : ver;
      const wasFresh = baseVer !== undefined && (!prevVersions || prevVersions.get(fromKey) === baseVer);
      if (wasFresh) {
        moved.push([
          isPartial ? `${toKey}#partial` : toKey,
          isPartial ? 1 : vfs.exists(`/${toKey}`) ? vfs.version(`/${toKey}`) : ver,
        ]);
      }
      ctx.reads.delete(k);
    } else if (k.startsWith(dirPrefix)) {
      const rest = k.slice(dirPrefix.length);
      const isPartial = rest.endsWith('#partial');
      const rel = isPartial ? rest.slice(0, -'#partial'.length) : rest;
      const srcPath = `${fromKey}/${rel}`;
      const nextPath = `${toKey}/${rel}`;
      const baseVer = isPartial ? snapshotReads.get(srcPath) : ver;
      const wasFresh = baseVer !== undefined && (!prevVersions || prevVersions.get(srcPath) === baseVer);
      if (wasFresh) {
        const nextVer = isPartial ? 1 : vfs.exists(`/${nextPath}`) ? vfs.version(`/${nextPath}`) : ver;
        moved.push([isPartial ? `${nextPath}#partial` : nextPath, nextVer]);
      }
      ctx.reads.delete(k);
    }
  }
  invalidateReadTree(ctx, toKey);
  invalidateReadTree(ctx, fromKey);
  for (const [k, ver] of moved) ctx.reads.set(k, ver);
}

/** Invalidate cached read spans/trees for files written or deleted by sandbox execution (`code_run` / `sandbox_shell`). */
function invalidateSandboxChanges(ctx: ToolContext, changes: { written: Set<string>; deleted: Set<string> }): void {
  for (const raw of changes.deleted) {
    try {
      const k = normalizePath(raw);
      if (k) invalidateReadTree(ctx, k);
    } catch {
      /* ignore invalid paths */
    }
  }
  for (const raw of changes.written) {
    try {
      const k = normalizePath(raw);
      if (!k) continue;
      invalidateReadSpans(ctx, k);
      ctx.reads.delete(`${k}#partial`);
    } catch {
      /* ignore invalid paths */
    }
  }
}

/** Remap or delete `/.oaiy/reviews.json` keys (and reference paths) when a file or folder is renamed or deleted. */
function updateReviewPaths(vfs: Vfs, fromKey: string, toKey: string | null): void {
  const reviews = readReviews(vfs);
  const keys = Object.keys(reviews);
  if (!keys.length) return;
  const dirPrefix = `${fromKey}/`;
  const dstPrefix = toKey ? `${toKey}/` : null;
  const mapPath = (p: string): string | null => {
    if (p === fromKey) return toKey;
    if (p.startsWith(dirPrefix)) return toKey ? `${toKey}/${p.slice(dirPrefix.length)}` : null;
    return p;
  };
  let changed = false;
  const next: typeof reviews = {};
  for (const [k, entry] of Object.entries(reviews)) {
    // Drop overwritten destination entries on rename before moving source keys into place.
    if (toKey && (k === toKey || (dstPrefix && k.startsWith(dstPrefix)))) {
      changed = true;
      continue;
    }
    const mapped = mapPath(k);
    if (mapped === null) {
      changed = true;
      continue;
    }
    if (mapped !== k) changed = true;
    let refs = entry.references;
    if (refs?.length) {
      const nextRefs = refs.map((r) => mapPath(r)).filter((r): r is string => r !== null);
      if (nextRefs.length !== refs.length || nextRefs.some((r, idx) => r !== refs![idx])) {
        refs = nextRefs;
        changed = true;
      }
    }
    next[mapped] = refs === entry.references ? entry : { ...entry, references: refs };
  }
  if (changed) writeReviews(vfs, next);
}

function requireFreshRead(ctx: ToolContext, key: string, what: string): void {
  const seen = ctx.reads.get(key);
  if (seen === undefined) throw new Error(`read /${key} before you ${what} it`);
  if (seen !== ctx.vfs.version(`/${key}`)) throw new Error(`/${key} changed since you read it; read it again before you ${what} it`);
}

/**
 * What a tool produces besides its text, collected per call (agents run
 * tools concurrently, so nothing of this is shared between calls).
 */
interface ToolOut {
  /** Images for the model (view_image). */
  images: ImagePart[];
  /** Files shown to the person (present_file). */
  files: string[];
  /** softn_check's outcome. */
  check: ToolResult['check'] | null;
  /** Pictures to have reviewed (generate_image in a scripted video's folder). */
  review: FrameReview[];
  /** Videos to split into frames and verify automatically (generate_video when vision is enabled). */
  videoReview: VideoReview[];
}

/** Whether an edit's old text shows that the file is known: a whole line or more of it, with something in it, that is there once. */
const knowsIt = (text: string, oldString: string): boolean => {
  const old = oldString.replace(/\r/g, '').trim();
  const at = `\n${text.replace(/\r/g, '').replace(/[ \t]+$/gm, '')}\n`;
  return old.length >= 16 && new RegExp(`\\n[ \\t]*${old.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\n`).test(at) && at.split(old).length === 2;
};

/** What a small app's own files may come to, shown where an example was asked for in its folder. */
const SHOWN_APP_CHARS = 16_000;

/**
 * Why no example is copied into an app that is there, and the app's own page and scripts to go on with: the next step is
 * the change, as it is after an example. A larger app's files are named, to be read as they are needed.
 */
function appThere(ctx: ToolContext, root: string): string {
  const { vfs } = ctx;
  const name = readManifest(vfs, root)?.name;
  const own = appFiles(vfs, root).map(([path]) => path).filter((path) => /\.(?:html?|[cm]?[jt]sx?|vue|ui|logic|css|py|php)$/i.test(path) && !/(?:^|\/)(?:vendor|lib)\/|\.min\./i.test(path));
  const texts = own.map((path) => `${root}/${path}:\n${vfs.readText(`/${root}/${path}`)}`);
  const head = `${appLabel(root)} is an app already${typeof name === 'string' && name.trim() ? `, "${name.trim().slice(0, 80)}"` : ''}: nothing was copied into it. An example is for a new app, in a folder of its own. To change this one, edit its own files with edit_file, and keep what the user did not ask about.`;
  if (texts.join('').length > SHOWN_APP_CHARS) return `${head} Read those the change is about first.\n${describeApp(vfs, root)}`;
  for (const path of own) ctx.reads.set(`${root}/${path}`, vfs.version(`/${root}/${path}`));
  return `${head} They are now:\n\n${texts.join('\n\n')}`;
}

async function execute(call: ToolCall, ctx: ToolContext, out: ToolOut): Promise<string> {
  // (an app's folder is its `app`, which models call its path, as every other tool does)
  const input = /^(softn_(check|inspect|interact)|sqlite_)/.test(call.name) && call.input.app === undefined && typeof call.input.path === 'string' ? { ...call.input, app: call.input.path } : call.input;
  const vfs = ctx.vfs;
  switch (call.name) {
    case 'list_files': {
      const start = normalizePath(typeof input.path === 'string' ? input.path : '/');
      const depth = typeof input.depth === 'number' ? Math.max(1, input.depth) : 3;
      // Walk wide, then keep the shallow entries: a deep folder must not crowd out the top levels.
      const walked = vfs.walk(`/${start}`, { includeIgnored: input.include_ignored === true, limit: 50_000 });
      const lines: string[] = [];
      let more = 0;
      for (const e of walked.entries) {
        const rel = !start ? e.path : e.path === start ? e.path : e.path.slice(start.length + 1);
        if (e.path !== start && rel.split('/').length > depth) continue;
        if (lines.length >= 2000) {
          more++;
          continue;
        }
        lines.push(e.type === 'dir' ? `${rel}/` : `${rel}  (${e.size} B)`);
      }
      if (!lines.length) return `/${start} is empty`;
      return lines.join('\n') + (more ? `\n[${more} more entries not shown: list a subfolder, or lower depth]` : walked.truncated ? '\n[listing truncated]' : '');
    }
    case 'read_file': {
      const key = normalizePath(need(input, 'path'));
      if (imageMimeFor(key) && !/\.svg$/i.test(key)) throw new Error(`/${key} is an image: look at it with view_image`);
      const text = vfs.readText(`/${key}`);
      const currentVersion = vfs.version(`/${key}`);
      const force = input.force === true;
      // Editing needs a read; replacing needs the whole file read. What the agent knows of the file as it is now, whole
      // (it wrote or read all of it, and it has not changed since), a read of part of it takes nothing from: Nanbeige 4.3
      // 33B wrote a file whole, read ten lines of it, and was refused when it wrote the file again.
      const knownWhole = ctx.reads.get(key) === currentVersion && !ctx.reads.has(`${key}#partial`);
      const readAs = (whole: boolean) => {
        ctx.reads.set(key, currentVersion);
        if (whole) ctx.reads.delete(`${key}#partial`);
        else if (!knownWhole) ctx.reads.set(`${key}#partial`, 1);
      };
      const maybeDedup = (spanKey: string): string | null => {
        if (force || !ctx.readSpans) return null;
        const prev = ctx.readSpans.get(spanKey);
        if (!prev || prev.version !== currentVersion || prev.bodyChars < 1_200) return null;
        if (ctx.isToolResultActive && !ctx.isToolResultActive(prev.callId)) return null;
        if (prev.consecutiveStubs >= 1) return null;
        prev.consecutiveStubs++;
        // Refresh LRU position on hit.
        ctx.readSpans.delete(spanKey);
        ctx.readSpans.set(spanKey, prev);
        return `[/${key} (${prev.summary}) is unchanged since you read it earlier in this conversation. Reuse that content above, or call read_file with force: true to re-read it in full.]`;
      };
      const recordSpan = (spanKey: string, summary: string, bodyChars: number) => {
        if (!ctx.readSpans) return;
        ctx.readSpans.delete(spanKey);
        ctx.readSpans.set(spanKey, {
          version: currentVersion,
          callId: call.id,
          consecutiveStubs: 0,
          summary,
          bodyChars,
        });
        while (ctx.readSpans.size > MAX_READ_SPANS) {
          const oldest = ctx.readSpans.keys().next().value;
          if (oldest === undefined) break;
          ctx.readSpans.delete(oldest);
        }
      };
      if (typeof input.char_start === 'number' && Number.isFinite(input.char_start)) {
        const start = Math.max(0, Math.floor(input.char_start));
        const count =
          typeof input.char_count === 'number' && Number.isFinite(input.char_count)
            ? Math.min(Math.max(1, Math.floor(input.char_count)), READ_CHARS)
            : READ_CHARS;
        const spanKey = `${key}\0char:${start}:${count}`;
        const slice = text.slice(start, start + count);
        readAs(start === 0 && slice.length === text.length);
        const stub = maybeDedup(spanKey);
        if (stub) return stub;
        const lineNo = text.slice(0, start).split('\n').length;
        const result = `[characters ${start}-${start + slice.length} of ${text.length}, starting on line ${lineNo}]\n${slice}${start + slice.length < text.length ? `\n[continue with char_start ${start + slice.length}]` : ''}`;
        recordSpan(spanKey, `chars ${start}-${start + slice.length} of ${text.length}`, result.length);
        return result;
      }
      const lines = text.split('\n');
      const offset = typeof input.offset === 'number' && Number.isFinite(input.offset) ? Math.max(1, Math.floor(input.offset)) : 1;
      const limit =
        typeof input.limit === 'number' && Number.isFinite(input.limit)
          ? Math.min(Math.max(1, Math.floor(input.limit)), READ_LINES)
          : READ_LINES;
      // (past the end: said so, where it was a TypeError, three of which in a row stopped a run whose model looked for
      // the end of a line that ran on for 6,831 characters)
      if (offset > lines.length) {
        // (the last line with text: a file that ends with a line break has an empty one after it)
        const at = lines.length > 1 && lines[lines.length - 1] === '' ? lines.length - 2 : lines.length - 1;
        const lastRaw = lines[at]!.replace(/\r$/, '');
        const long = lastRaw.length > LINE_CHARS ? `${at + 1 === lines.length ? ',' : `; line ${at + 1} is`} ${lastRaw.length} characters long: read it with char_start` : '';
        return `[/${key} has ${lines.length} line${lines.length === 1 ? '' : 's'}, so there is nothing from line ${offset} on. Its last line is ${lines.length}${long}.]`;
      }
      const spanKey = `${key}\0line:${offset}:${limit}`;
      const slice = lines.slice(offset - 1, offset - 1 + limit);
      let charAt = 0;
      for (let i = 0; i < offset - 1; i++) charAt += lines[i]!.length + 1;
      let linesCut = false;
      let body = slice
        .map((rawLine, i) => {
          const at = charAt;
          charAt += rawLine.length + 1;
          const l = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
          if (l.length > LINE_CHARS) linesCut = true;
          return l.length > LINE_CHARS ? `${offset + i}\t${safeTextSlice(l, LINE_CHARS, false)} [line continues: ${l.length - LINE_CHARS} more characters; char_start ${at + LINE_CHARS}]` : `${offset + i}\t${l}`;
        })
        .join('\n');
      const bodyTooLong = body.length > READ_CHARS;
      if (bodyTooLong) body = `${safeTextSlice(body, READ_CHARS, false)}\n[cut at ${READ_CHARS} characters]`;
      readAs(offset === 1 && slice.length === lines.length && !bodyTooLong && !linesCut);
      const stub = maybeDedup(spanKey);
      if (stub) return stub;
      const more = offset - 1 + slice.length < lines.length ? `\n[lines ${offset}-${offset - 1 + slice.length} of ${lines.length}; continue with offset ${offset + slice.length}]` : '';
      const result = body + more;
      recordSpan(spanKey, `lines ${offset}-${offset - 1 + slice.length} of ${lines.length}`, result.length);
      return result;
    }
    case 'file_info': {
      const key = normalizePath(need(input, 'path'));
      const st = vfs.stat(`/${key}`);
      if (!st) throw new Error(`ENOENT: no such file or directory, '/${key}'`);
      if (st.type === 'dir') {
        const kids = vfs.list(`/${key}`);
        return `/${key}: folder, ${kids.length} entries (${kids.filter((k) => k.type === 'dir').length} folders)`;
      }
      const head = `/${key}: ${st.size.toLocaleString()} bytes`;
      const mime = imageMimeFor(key);
      if (mime) {
        try {
          const size = await imageSize(vfs.readBytes(`/${key}`), mime);
          return `${head}, image ${mime}, ${size.width}×${size.height} px. Look at it with view_image (zoom with a region).`;
        } catch (error) {
          return `${head}, ${mime}, but it could not be decoded: ${(error as Error).message}`;
        }
      }
      if (!vfs.isText(`/${key}`)) return `${head}, binary (not UTF-8 text).`;
      const text = vfs.readText(`/${key}`);
      const lines = text.split('\n');
      let longest = 0;
      let longestAt = 0;
      lines.forEach((l, i) => {
        if (l.length > longest) {
          longest = l.length;
          longestAt = i + 1;
        }
      });
      const preview = lines.slice(0, 5).map((l, i) => `${i + 1}\t${l.length > 200 ? `${l.slice(0, 200)}…` : l}`).join('\n');
      return `${head}, text, ${text.length.toLocaleString()} characters, ${lines.length.toLocaleString()} lines; longest line ${longest.toLocaleString()} characters (line ${longestAt}).${longest > LINE_CHARS ? ' Long lines: read them with char_start.' : ''}\nFirst lines:\n${preview}`;
    }
    case 'search_file': {
      const key = normalizePath(need(input, 'path'));
      const text = vfs.readText(`/${key}`);
      const raw = need(input, 'pattern');
      let re: RegExp;
      try {
        // (^ and $ are a line's start and end, as in grep: what is found is told by its line)
        re = new RegExp(input.literal === true ? raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') : raw, input.ignore_case === true ? 'gim' : 'gm');
      } catch (error) {
        throw new Error(`invalid regular expression: ${(error as Error).message}`);
      }
      const context = typeof input.context === 'number' ? Math.min(Math.max(0, Math.floor(input.context)), 20) : 2;
      const max = typeof input.max_results === 'number' ? Math.min(Math.max(1, input.max_results), 1000) : SEARCH_RESULTS;
      const lines = text.split('\n');
      const starts: number[] = [];
      let at = 0;
      for (const l of lines) {
        starts.push(at);
        at += l.length + 1;
      }
      const lineOf = (offset: number) => {
        let lo = 0;
        let hi = starts.length - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >> 1;
          if (starts[mid] <= offset) lo = mid;
          else hi = mid - 1;
        }
        return lo;
      };
      const out: string[] = [];
      let count = 0;
      let m: RegExpExecArray | null;
      while ((m = re.exec(text)) !== null) {
        if (m[0] === '') re.lastIndex++;
        count++;
        if (count > 100_000) break;
        if (count > max) continue;
        const li = lineOf(m.index);
        const col = m.index - starts[li];
        const clip = (l: string) => (l.length > 300 ? `${l.slice(Math.max(0, col - 120), col + 180)}…` : l);
        const from = Math.max(0, li - context);
        const to = Math.min(lines.length - 1, li + context);
        const block: string[] = [`match ${count}: line ${li + 1}, column ${col + 1}, char ${m.index}`];
        for (let j = from; j <= to; j++) block.push(`${j === li ? '>' : ' '}${j + 1}\t${clip(lines[j])}`);
        out.push(block.join('\n'));
      }
      if (!count) return `no matches in /${key} (${lines.length.toLocaleString()} lines)`;
      return cut(`${count.toLocaleString()} match${count === 1 ? '' : 'es'} in /${key}${count > max ? ` (showing the first ${max})` : ''}\n\n${out.join('\n\n')}`);
    }
    case 'write_file': {
      const key = normalizePath(need(input, 'path'));
      const content = need(input, 'content');
      if (vfs.exists(`/${key}`)) {
        requireFreshRead(ctx, key, 'replace');
        if (ctx.reads.has(`${key}#partial`)) throw new Error(`read all of /${key} before replacing it, or use edit_file`);
      }
      refuseRunaway(content);
      vfs.writeFile(`/${key}`, content, { parents: true });
      // (it knows all it wrote: a mark of a part read before, of a file deleted since, is gone with it)
      ctx.reads.set(key, vfs.version(`/${key}`));
      ctx.reads.delete(`${key}#partial`);
      invalidateReadSpans(ctx, key);
      return `wrote /${key} (${content.split('\n').length} lines)`;
    }
    case 'append_file': {
      const key = normalizePath(need(input, 'path'));
      const content = need(input, 'content');
      refuseRunaway(content);
      const before = vfs.exists(`/${key}`) ? vfs.readText(`/${key}`) : '';
      // A fresh read stays fresh (the agent knows what it added), and a new file is known in full.
      const fresh = ctx.reads.get(key) === vfs.version(`/${key}`);
      const gap = before && !before.endsWith('\n') && !content.startsWith('\n') ? '\n' : '';
      vfs.writeFile(`/${key}`, gap + content, { parents: true, append: true });
      if (!before) ctx.reads.delete(`${key}#partial`);
      if (fresh || !before) ctx.reads.set(key, vfs.version(`/${key}`));
      invalidateReadSpans(ctx, key);
      const lines = (before + gap + content).split('\n').length;
      return `appended ${content.split('\n').length} lines to /${key} (now ${lines.toLocaleString()} lines)`;
    }
    case 'edit_file': {
      const key = normalizePath(need(input, 'path'));
      const oldString = need(input, 'old_string');
      const newString = need(input, 'new_string');
      // (one it knows by other means, as `cat` shows it: whole lines it gives, that stand there once, are what it has seen)
      const unread = ctx.reads.get(key) === undefined && vfs.exists(`/${key}`) && knowsIt(vfs.readText(`/${key}`), oldString);
      if (!unread) requireFreshRead(ctx, key, 'edit');
      refuseRunaway(newString);
      const text = vfs.readText(`/${key}`);
      if (!oldString) throw new Error('old_string is empty');
      if (oldString === newString) throw new Error(`old_string and new_string are identical (no-op edit): nothing would change.${oldString.includes('\n') ? ' You copied the text and left out the change. Take only the line that is to change as old_string, and write it as it should be as new_string.' : ' Write in new_string how the line should be.'} Or call write_file with the whole file.`);
      let oldText = oldString;
      let newText = newString;
      let count = text.split(oldText).length - 1;
      // Written with its line breaks spelled out (`});\\n}"`, a stray quote at the end): read as it was meant, where that is
      // in the file and what was written is not. 26 of 282 edits of Ajax's were such, and it sent one of them four times.
      let meant = '';
      if (count === 0) {
        const [was, now] = spelledOut(text, oldString, newString) ?? [];
        if (was !== undefined && now !== undefined) {
          [oldText, newText] = [was, now];
          count = text.split(oldText).length - 1;
          meant = '; the \\n and \\" in it were read as line breaks and quotes';
        }
      }
      // A file with Windows line endings: match the model's \n lines against its \r\n and keep inserted newlines CRLF even for single-line old_string matches.
      const hasCrlf = text.includes('\r\n');
      if (count === 0 && hasCrlf && oldString.includes('\n')) {
        oldText = oldString.replace(/\r?\n/g, '\r\n');
        count = text.split(oldText).length - 1;
      }
      if (count > 0 && hasCrlf && newText.includes('\n')) {
        newText = newText.replace(/\r?\n/g, '\r\n');
      }
      if (count === 0) {
        const placed = spacingAside(text, oldString, newString, /\.(?:py|ya?ml)$/i.test(key));
        if (placed && placed[0] !== placed[1] && text.split(placed[0]).length === 2) {
          [oldText, newText] = placed;
          count = 1;
          meant = '; its lines were found with another indentation, and the file kept its own';
        }
      }
      if (count === 0) {
        const beside = besides(vfs, key, oldString);
        if (beside) throw new Error(`old_string was not found in /${key}: that text is in /${beside}. Nothing was changed. If it is the one to change, give that path.`);
        const diag = diagnoseEditMismatch(text, oldString);
        throw new Error(`old_string was not found in /${key}${diag}`);
      }
      if (count > 1 && input.replace_all !== true) {
        const atLines = occurrenceLines(text, oldText, 10);
        const lineHint = atLines.length ? ` (lines ${atLines.join(', ')}${count > atLines.length ? ', …' : ''})` : '';
        throw new Error(`old_string matches ${count} places in /${key}${lineHint}; add surrounding lines to make it unique, or set replace_all`);
      }
      const next = input.replace_all === true ? text.split(oldText).join(newText) : text.replace(oldText, () => newText);
      vfs.writeFile(`/${key}`, next);
      ctx.reads.set(key, vfs.version(`/${key}`));
      invalidateReadSpans(ctx, key);
      // (the rest of it may not have been seen: it is not to be written over from memory)
      if (unread) ctx.reads.set(`${key}#partial`, ctx.reads.get(key)!);
      return `edited /${key} (${count} replacement${count === 1 ? '' : 's'}${meant})`;
    }
    case 'apply_patch': {
      const outcome = applyPatchToVfs(need(input, 'patch'), vfs, ctx.reads);
      for (const file of outcome.files) {
        invalidateReadSpans(ctx, file.path);
        if (file.moveTo) {
          invalidateReadSpans(ctx, file.moveTo);
          updateReviewPaths(vfs, file.path, file.moveTo);
          remapProjectPaths(vfs, file.path, file.moveTo);
        } else if (file.kind === 'delete') {
          updateReviewPaths(vfs, file.path, null);
        }
      }
      return outcome.summary;
    }
    case 'rename_file': {
      const fromKey = normalizePath(need(input, 'from'));
      const toKey = normalizePath(need(input, 'to'));
      if (!fromKey) throw new Error('refusing to move the project root /');
      if (!toKey) throw new Error('refusing to move onto the project root /');
      if (fromKey === toKey) throw new Error(`from and to are identical (/${fromKey})`);
      if (toKey.startsWith(`${fromKey}/`)) throw new Error(`cannot move /${fromKey} inside itself (/${toKey})`);
      const srcInfo = vfs.stat(`/${fromKey}`);
      if (!srcInfo) throw new VfsError('ENOENT', `no such file or directory, '/${fromKey}'`);
      const overwrite = input.overwrite === true;
      if (vfs.exists(`/${toKey}`)) {
        if (!overwrite) {
          throw new Error(`destination /${toKey} already exists; pick another path or pass overwrite: true`);
        }
        if (fromKey.startsWith(`${toKey}/`)) {
          throw new Error(`cannot overwrite ancestor folder /${toKey} with /${fromKey}`);
        }
        vfs.remove(`/${toKey}`, true);
      }
      const dstParent = parentOf(toKey);
      if (dstParent) {
        const parentInfo = vfs.stat(`/${dstParent}`);
        if (parentInfo) {
          if (parentInfo.type !== 'dir') {
            throw new Error(`parent path /${dstParent} is a file, not a folder`);
          }
        } else {
          vfs.mkdir(`/${dstParent}`, true);
        }
      }
      const itemCount = srcInfo.type === 'dir' ? vfs.walk(`/${fromKey}`, { includeIgnored: true, limit: Number.MAX_SAFE_INTEGER }).entries.length : 0;
      const prevVersions = snapshotReadVersions(ctx, fromKey, vfs);
      vfs.rename(`/${fromKey}`, `/${toKey}`);
      remapReadTree(ctx, fromKey, toKey, vfs, prevVersions);
      updateReviewPaths(vfs, fromKey, toKey);
      if (ctx.spoken?.size) {
        const prefix = `${fromKey}/`;
        const updates: Array<[string, string, string]> = [];
        for (const [k, line] of ctx.spoken.entries()) {
          if (k === fromKey) updates.push([k, toKey, line]);
          else if (k.startsWith(prefix)) updates.push([k, `${toKey}/${k.slice(prefix.length)}`, line]);
        }
        for (const [oldK, newK, line] of updates) {
          ctx.spoken.delete(oldK);
          ctx.spoken.set(newK, line);
        }
      }
      const projSync = input.update_references === false
        ? { updatedProjects: [], updatedRefs: 0 }
        : remapProjectPaths(vfs, fromKey, toKey);
      for (const projPath of projSync.updatedProjects) {
        invalidateReadSpans(ctx, projPath);
        ctx.reads.delete(projPath);
        ctx.reads.delete(`${projPath}#partial`);
      }
      const syncNote = projSync.updatedRefs > 0
        ? ` (updated ${projSync.updatedRefs} path reference${projSync.updatedRefs === 1 ? '' : 's'} in ${projSync.updatedProjects.map((p) => `/${p}`).join(', ')})`
        : '';
      return srcInfo.type === 'dir'
        ? `renamed folder /${fromKey} -> /${toKey} (${itemCount} item${itemCount === 1 ? '' : 's'})${syncNote}`
        : `renamed file /${fromKey} -> /${toKey}${syncNote}`;
    }
    case 'copy_file': {
      const fromKey = normalizePath(need(input, 'from'));
      const toKey = normalizePath(need(input, 'to'));
      if (!fromKey) throw new Error('refusing to copy the project root /');
      if (!toKey) throw new Error('refusing to copy onto the project root /');
      if (fromKey === toKey) throw new Error(`from and to are identical (/${fromKey})`);
      if (toKey.startsWith(`${fromKey}/`)) throw new Error(`cannot copy /${fromKey} inside itself (/${toKey})`);
      const srcInfo = vfs.stat(`/${fromKey}`);
      if (!srcInfo) throw new VfsError('ENOENT', `no such file or directory, '/${fromKey}'`);
      if (vfs.exists(`/${toKey}`)) {
        if (input.overwrite !== true) {
          throw new Error(`destination /${toKey} already exists; pick another path or pass overwrite: true`);
        }
        if (fromKey.startsWith(`${toKey}/`)) {
          throw new Error(`cannot overwrite ancestor folder /${toKey} with /${fromKey}`);
        }
        vfs.remove(`/${toKey}`, true);
      }
      const dstParent = parentOf(toKey);
      if (dstParent) {
        const parentInfo = vfs.stat(`/${dstParent}`);
        if (parentInfo) {
          if (parentInfo.type !== 'dir') throw new Error(`parent path /${dstParent} is a file, not a folder`);
        } else {
          vfs.mkdir(`/${dstParent}`, true);
        }
      }
      const itemCount = srcInfo.type === 'dir' ? vfs.walk(`/${fromKey}`, { includeIgnored: true, limit: Number.MAX_SAFE_INTEGER }).entries.length : 0;
      vfs.copy(`/${fromKey}`, `/${toKey}`);
      invalidateReadTree(ctx, toKey);
      if (ctx.spoken?.size) {
        const prefix = `${fromKey}/`;
        for (const [k, line] of [...ctx.spoken.entries()]) {
          if (k === fromKey) ctx.spoken.set(toKey, line);
          else if (k.startsWith(prefix)) ctx.spoken.set(`${toKey}/${k.slice(prefix.length)}`, line);
        }
      }
      return srcInfo.type === 'dir'
        ? `copied folder /${fromKey} -> /${toKey} (${itemCount} item${itemCount === 1 ? '' : 's'})`
        : `copied file /${fromKey} -> /${toKey}`;
    }
    case 'delete_file': {
      const key = normalizePath(need(input, 'path'));
      if (!key) throw new Error('refusing to remove the project root /');
      const info = vfs.stat(`/${key}`);
      if (!info) throw new VfsError('ENOENT', `no such file or directory, '/${key}'`);
      const itemCount = info.type === 'dir' ? vfs.walk(`/${key}`, { includeIgnored: true, limit: Number.MAX_SAFE_INTEGER }).entries.length : 0;
      vfs.remove(`/${key}`, true);
      invalidateReadTree(ctx, key);
      updateReviewPaths(vfs, key, null);
      const dangling = findProjectReferences(vfs, key);
      const warn = dangling.length
        ? ` (Warning: still referenced in ${dangling.map((d) => `/${d.projectPath} [${d.items.join(', ')}]`).join('; ')} — update or remove those entries with video_project.)`
        : '';
      return info.type === 'dir'
        ? `deleted folder /${key} (${itemCount} item${itemCount === 1 ? '' : 's'})${warn}`
        : `deleted /${key}${warn}`;
    }
    case 'grep': {
      const pattern = need(input, 'pattern');
      if (!pattern) throw new Error('pattern must not be empty');
      const host = new SandboxHost(vfs, ctx.gate, 'grep', 10_000);
      host.signal = ctx.signal;
      const filesOnly = input.files_only === true;
      const context = typeof input.context === 'number' && Number.isFinite(input.context) ? Math.min(Math.max(Math.floor(input.context), 0), 5) : 0;
      const found = JSON.parse(
        await host.call('fs.grep', [
          JSON.stringify({
            pattern,
            path: typeof input.path === 'string' ? input.path : '/',
            glob: input.glob ?? null,
            ignore_case: input.ignore_case === true,
            literal: input.literal === true,
            context,
            files_only: filesOnly,
            max_results: typeof input.max_results === 'number' ? Math.min(Math.max(1, input.max_results), 1000) : 200,
          }),
        ]),
      ) as { matches: Array<{ path: string; line: number; text: string; isContext?: boolean }>; files?: string[]; truncated: boolean; skipped?: SkippedFile[] };
      const unread = notSearched(found.skipped);
      if (filesOnly) {
        const matchedFiles = found.files ?? [];
        if (!matchedFiles.length) return `no matches${unread}`;
        return cut(matchedFiles.join('\n') + (found.truncated ? '\n[more files not shown]' : '')) + unread;
      }
      if (!found.matches.length) return `no matches${unread}`;
      // Group matches by file to avoid repeating the full path on every line.
      const outLines: string[] = [];
      let currentPath = '';
      let prevLine = -1;
      for (const m of found.matches) {
        if (m.path !== currentPath) {
          if (currentPath) outLines.push('');
          outLines.push(m.path);
          currentPath = m.path;
          prevLine = -1;
        } else if (context > 0 && prevLine >= 0 && m.line > prevLine + 1) {
          outLines.push('  --');
        }
        const sep = m.isContext ? '-' : ':';
        const snippet = m.text.length > 300 ? `${m.text.slice(0, 300)}…` : m.text;
        outLines.push(`  ${m.line}${sep} ${snippet}`);
        prevLine = m.line;
      }
      return cut(outLines.join('\n') + (found.truncated ? '\n[more matches not shown]' : '')) + unread;
    }
    case 'glob': {
      const pattern = need(input, 'pattern').replace(/^\.?\//, '');
      const re = globRegex(pattern, true);
      const folder = typeof input.path === 'string' ? normalizePath(input.path) : '';
      const hits = vfs
        .walk(`/${folder}`, { includeIgnored: /node_modules|\.git|dist|build|target/.test(`${folder}/${pattern}`) })
        // (in a folder, the pattern is from there; one written from the project's root is taken too)
        .entries.filter((e) => e.type === 'file' && (re.test(e.path) || (folder !== '' && re.test(e.path.slice(folder.length + 1)))));
      if (!hits.length) return `no files match${folder ? ` in /${folder}` : ''}`;
      return hits.slice(0, 1000).map((e) => e.path).join('\n') + (hits.length > 1000 ? `\n[${(hits.length - 1000).toLocaleString()} more not shown]` : '');
    }
    case 'code_run': {
      const timeoutMs = timeoutOf(input);
      const host = new SandboxHost(vfs, ctx.gate, 'code_run', timeoutMs);
      host.signal = ctx.signal;
      const file = typeof input.file === 'string' ? normalizePath(input.file) : undefined;
      const language = typeof input.language === 'string' ? input.language : file?.endsWith('.py') ? 'python' : 'javascript';
      const lang = /^py/i.test(language) ? 'python' : 'js';
      // Both: one of them runs, and the file was run with the code never read. Nanbeige 4.3 33B sent a test of its game
      // as code with file: its main.py, which ran, printed nothing and said ok; 28 tests over, none of them ever ran.
      if (file !== undefined && typeof input.code === 'string' && input.code.trim()) {
        const dir = file.includes('/') ? file.slice(0, file.lastIndexOf('/')) : '';
        const name = (file.split('/').pop() ?? file).replace(/\.(py|m?js)$/i, '');
        const byPath = lang === 'python' && /^[A-Za-z_]\w*(\/[A-Za-z_]\w*)*$/.test(dir) && /^[A-Za-z_]\w*$/.test(name) ? `: from ${dir.replace(/\//g, '.')} import ${name}` : '';
        throw new Error(`code_run takes code or file, not both: given both, it runs the file and never reads the code. To test /${file}, send the code alone${byPath ? ` (it imports the file by its path${byPath})` : ''}, or write the test as a file beside it and send that file alone.`);
      }
      const source = file !== undefined ? vfs.readText(`/${file}`) : need(input, 'code');
      const outcome = await host.runProgram({
        lang,
        source,
        fileName: file ?? (lang === 'python' ? 'main.py' : 'main.js'),
        entryPath: file,
        argv: Array.isArray(input.args) ? input.args.map(String) : [],
        stdin: typeof input.stdin === 'string' ? input.stdin : '',
        preload: Array.isArray(input.files) ? input.files.map(String) : undefined,
      });
      const { stdout, stderr, exitCode } = summarize(outcome);
      const report: Record<string, unknown> = { ok: exitCode === 0, exit_code: exitCode, stdout: cut(stdout), stderr: cut(stderr), elapsed_ms: outcome.elapsedMs };
      if (outcome.result?.value !== undefined) report.result = cut(outcome.result.value);
      if (outcome.timedOut) report.timed_out = true;
      const hint = browserHint(`${stderr}\n${stdout}`) ?? (lang === 'python' ? execHint(stderr, source, 'code_run') ?? (file === undefined ? moduleHint(stderr, source, 'code_run', pyFilesNamed(vfs)) : null) : null);
      if (hint) report.hint = hint;
      reportChanges(report, host.changes);
      keepDeleted(ctx, report, host.changes);
      invalidateSandboxChanges(ctx, host.changes);
      return JSON.stringify(report, null, 1);
    }
    case 'sandbox_shell': {
      const timeoutMs = timeoutOf(input);
      const host = new SandboxHost(vfs, ctx.gate, 'sandbox_shell', timeoutMs);
      host.signal = ctx.signal;
      const cwd = vfs.stat(ctx.shell.cwd)?.type === 'dir' ? ctx.shell.cwd : '/';
      const command = need(input, 'command');
      const outcome = await runInSandbox({ lang: 'shell', source: command, cwd, env: ctx.shell.env, limits: { maxSteps: 2_000_000_000 } }, host, { timeoutMs, signal: ctx.signal });
      const shell = outcome.result?.shell;
      const report: Record<string, unknown> = {};
      let errors: string;
      if (shell && !outcome.timedOut && !outcome.result?.error) {
        ctx.shell.cwd = shell.cwd;
        ctx.shell.env = shell.env;
        errors = shell.stderr;
        Object.assign(report, { exit_code: shell.exit_code, stdout: cut(shell.stdout), stderr: cut(shell.stderr), cwd: shell.cwd });
      } else {
        const { stdout, stderr, exitCode } = summarize(outcome);
        errors = stderr;
        Object.assign(report, { exit_code: exitCode || 1, stdout: cut(stdout), stderr: cut(stderr), cwd });
        if (outcome.timedOut) report.timed_out = true;
      }
      const hint = execHint(errors, command, 'sandbox_shell') ?? (/\bpython3?\s+-c\b/.test(command) ? moduleHint(errors, command, 'sandbox_shell', pyFilesNamed(vfs)) : null);
      if (hint) report.hint = hint;
      reportChanges(report, host.changes);
      keepDeleted(ctx, report, host.changes);
      invalidateSandboxChanges(ctx, host.changes);
      return JSON.stringify(report, null, 1);
    }
    case 'view_image': {
      if (ctx.images === false) throw new Error('this model does not take images, so view_image cannot show it one; use file_info for the size, or ask the user to describe the image');
      const key = normalizePath(need(input, 'path'));
      const mime = imageMimeFor(key);
      if (!mime) throw new Error(`/${key} is not an image this tool can show (png, jpg, gif, webp, svg, bmp, avif)`);
      const num = (k: string) => (typeof input[k] === 'number' ? (input[k] as number) : undefined);
      const view = await viewImage(vfs.readBytes(`/${key}`), mime, {
        x: num('x'),
        y: num('y'),
        width: num('width'),
        height: num('height'),
        maxSize: Math.min(num('max_size') ?? ctx.viewSize ?? DEFAULT_VIEW_SIZE, ctx.viewSize ?? MAX_VIEW_SIZE),
        grid: input.grid === true,
        label: key,
      });
      out.images.push(view.image);
      const r = view.region;
      const whole = r.x === 0 && r.y === 0 && r.width === view.width && r.height === view.height;
      const scale = view.shownWidth / r.width;
      const alphaNote = view.transparentPercent ? ` Transparent pixels: ~${view.transparentPercent}% (shown over a neutral checkerboard).` : '';
      return `/${key}: ${view.width}×${view.height} px. Showing ${whole ? 'the whole image' : `region x=${r.x}, y=${r.y}, ${r.width}×${r.height}`} at ${view.shownWidth}×${view.shownHeight} (scale ${scale >= 1 ? scale.toFixed(2) : `1/${(1 / scale).toFixed(1)}`}).${alphaNote}${scale < 0.9 ? ' Zoom into a region to see more detail.' : ''}`;
    }
    case 'softn_docs': {
      const target = typeof input.app === 'string' ? resolveApp(vfs, input.app) : null;
      const guide = guideFor(vfs, target?.ok ? target.root : (findApps(vfs)[0] ?? ''));
      if (typeof input.search === 'string' && input.search.trim()) return searchKnowledge(input.search, guide);
      // `section` is the older way to ask for part of the writing guide.
      const topic = typeof input.topic === 'string' && input.topic.trim() ? input.topic : typeof input.section === 'string' && input.section.trim() ? `guide#${input.section}` : '';
      if (!topic) return docsMap(guide);
      const read = await readTopic(topic, guide);
      if (!read.ok) throw new Error(read.text);
      return read.text;
    }
    case 'softn_components': {
      const names = Array.isArray(input.names) ? input.names.map(String) : typeof input.names === 'string' ? input.names.split(/[\s,]+/).filter(Boolean) : [];
      if (!names.length) throw new Error('give the component names, e.g. names: ["Button", "Table"]');
      const found = await lookupComponents(names);
      if (!found.ok) throw new Error(found.text);
      return found.text;
    }
    case 'softn_examples': {
      const name = typeof input.name === 'string' ? input.name.trim() : '';
      if (!name) return listExamples();
      if (typeof input.install_to === 'string') {
        // (asked to add a field to "my shopping list app", Ajax copied an example into that app's folder, changed the
        // copy, and said it was done: the app itself was as before)
        const made = appHolding(vfs, normalizePath(input.install_to));
        if (made) throw new Error(appThere(ctx, made));
        const installed = await installExample(vfs, name, normalizePath(input.install_to)).catch((err) => {
          // (the new app's own name given for the example's: told only which examples there are, Ajax said "kept-list is
          // what is needed" and made the same call three times more)
          if (!/^There is no example/.test(String(err?.message))) throw err;
          const call = (example: string) => JSON.stringify({ name: example, install_to: input.install_to });
          throw new Error(`${err.message} "name" is the example to copy, and "install_to" the folder of your new app. For a list that is kept, call softn_examples with ${call('kept-list')}; for something that is worked out, with ${call('calculator')}; for a time that runs, with ${call('timer')}.`);
        });
        if (installed.root) invalidateReadTree(ctx, installed.root);
        // (a small app says what is to be changed, and shows it: the next step is the change)
        const change = SMALL_APP_FILES[installed.slug];
        if (change) {
          const at = (file: string) => `${installed.root}/${file}`;
          for (const file of change) ctx.reads.set(at(file), vfs.version(`/${at(file)}`));
          return `Copied the example into ${appLabel(installed.root)}. It works as it stands. To make another app of it, change three files and no other: index.html (the title, the words, and a field for each thing), app.js (what is done with them), and the "name" and "description" in manifest.json. They are now:\n\n${change.map((file) => `${at(file)}:\n${vfs.readText(`/${at(file)}`)}`).join('\n\n')}${SMALL_APP_TAKES[installed.slug] ? `\n\n${SMALL_APP_TAKES[installed.slug]}` : ''}`;
        }
        return `Copied the example into ${appLabel(installed.root)} (${installed.files} files).\n${describeApp(vfs, installed.root)}\nRun softn_check with app "${installed.root}" to see it in the preview. It is the example "${installed.name}" as it stands: when you make another app of it, change its files in this folder, its name in manifest.json, and its title and sample content with them.`;
      }
      const shown = await describeExample(name, typeof input.file === 'string' && input.file.trim() ? input.file : undefined);
      if (!shown.ok) throw new Error(shown.text);
      return shown.text;
    }
    case 'softn_check': {
      const target = resolveApp(vfs, input.app);
      if (!target.ok) {
        const root = typeof input.app === 'string' ? input.app : '/';
        const findings = checkProject(vfs, normalizePath(root));
        return `Not a SoftN app yet: ${target.reason}\nFiles in ${root}: ${formatFindings(findings)}`;
      }
      const checked = await checkApp(ctx, target.root);
      out.check = { root: target.root, ok: checked.ok, text: checked.text };
      return checked.text;
    }
    case 'softn_inspect': case 'softn_interact': {
      const target = resolveApp(vfs, input.app);
      if (!target.ok) throw new Error(target.reason);
      if (!ctx.preview) throw new Error('there is no live preview in this session');
      const app: PreviewTarget = { kind: 'app', root: target.root };
      let actions = call.name === 'softn_inspect' ? null : previewActions(input, 'softn_inspect');
      let watched: string | null = null;
      if (actions?.some((a) => 'wait' in a)) {
        const files = appFiles(vfs, target.root).map(([path]) => `${path}:${vfs.version(target.root ? `/${target.root}/${path}` : `/${path}`)}`).join();
        const all = ctx.watched ?? new Map();
        const before = all.get(target.root);
        const shorter = shorterWaits(actions, before?.files === files ? before.ms : 0);
        actions = shorter.actions;
        all.set(target.root, { files, ms: shorter.waited });
        if (shorter.cut) watched = `OAIY waited no longer: this app has been watched for ${WATCHED_AT_MOST / 1000} seconds as it is now, and a countdown takes as long as it says. Do not wait for its end. To see that, put a short time into its field (0.05 minutes) and start it anew; where there is no such field, go by the code. Otherwise finish.`;
      }
      const report = actions ? await ctx.preview.act(app, actions, ctx.signal) : await ctx.preview.inspect(app, ctx.signal);
      // (text that was meant as a button: in classic SoftN that is most often a handler on a component that takes none)
      if (report.error && !isWebApp(vfs, target.root) && /nothing takes a click there/.test(report.error)) report.error += ' In a SoftN app only some components take @click (Button, Box, Card, …); softn_check names a handler that is ignored.';
      const at = faultsOf(vfs, target.root);
      return pageReport(`App: ${appLabel(target.root)}`, { ...report, problems: report.problems.map((p) => (p.level === 'error' ? { ...p, message: at(p.message) } : p)) }, [watched, actions && ctx.appUse?.used(appLabel(target.root), actions, report)].filter(Boolean).join('\n'));
    }
    case 'sqlite_list_databases': {
      const target = resolveApp(vfs, input.app);
      const root = target.ok ? target.root : typeof input.app === 'string' && input.app.trim() ? normalizePath(input.app) : '';
      const info = listSqliteDatabases(vfs, root);
      return JSON.stringify({ app: appLabel(root), ...info }, null, 2);
    }
    case 'sqlite_schema': {
      const target = resolveApp(vfs, input.app);
      const root = target.ok ? target.root : typeof input.app === 'string' && input.app.trim() ? normalizePath(input.app) : '';
      const schema = await inspectSqliteSchema(vfs, root, {
        database: typeof input.database === 'string' ? input.database : undefined,
        table: typeof input.table === 'string' ? input.table : undefined,
        signal: ctx.signal,
      });
      return JSON.stringify(schema, null, 2);
    }
    case 'sqlite_query': {
      const target = resolveApp(vfs, input.app);
      const root = target.ok ? target.root : typeof input.app === 'string' && input.app.trim() ? normalizePath(input.app) : '';
      const sql = typeof input.sql === 'string' ? input.sql : '';
      const res = await querySqlite(vfs, root, sql, {
        database: typeof input.database === 'string' ? input.database : undefined,
        params: Array.isArray(input.params) ? input.params : undefined,
        limit: typeof input.limit === 'number' ? input.limit : undefined,
        signal: ctx.signal,
      });
      return JSON.stringify(res, null, 2);
    }
    case 'sqlite_execute': {
      const target = resolveApp(vfs, input.app);
      const root = target.ok ? target.root : typeof input.app === 'string' && input.app.trim() ? normalizePath(input.app) : '';
      const sql = typeof input.sql === 'string' ? input.sql : '';
      const manifestKey = root ? `${root}/manifest.json` : 'manifest.json';
      const beforeVer = vfs.exists(`/${manifestKey}`) ? vfs.version(`/${manifestKey}`) : null;
      const res = await executeSqlite(vfs, root, sql, {
        database: typeof input.database === 'string' ? input.database : undefined,
        params: Array.isArray(input.params) ? input.params : undefined,
        registerInManifest: input.register_in_manifest !== false,
        signal: ctx.signal,
      });
      const afterVer = vfs.exists(`/${manifestKey}`) ? vfs.version(`/${manifestKey}`) : null;
      if (afterVer !== beforeVer) {
        invalidateReadSpans(ctx, manifestKey);
        ctx.reads.delete(manifestKey);
        ctx.reads.delete(`${manifestKey}#partial`);
      }
      const clock = sqlClock(sql);
      return JSON.stringify(clock ? { ...res, note: clock.message } : res, null, 2);
    }
    case 'page_check': {
      if (!ctx.preview) throw new Error('there is no live preview in this session');
      const page = pageTarget(ctx, input.path, false);
      const result = await ctx.preview.check(page, ctx.signal);
      const lines = [`Page: /${page.path} (${viewportText(ctx.preview.viewport())})`];
      if (result.ok) lines.push('Render: the page loaded and its scripts ran without reported errors (the user sees it in the preview).');
      else lines.push(`Errors:\n${result.errors.map((e) => `- ${e}`).join('\n')}`);
      if (result.warnings?.length) lines.push(`Warnings:\n${[...new Set(result.warnings)].slice(0, 12).map((w) => `- ${w}`).join('\n')}`);
      const text = lines.join('\n');
      if (!result.ok) throw new Error(text);
      return `${text}\npage_inspect shows what it displays, page_interact tries it, preview_screenshot shows how it looks.`;
    }
    case 'page_inspect': case 'page_interact': {
      if (!ctx.preview) throw new Error('there is no live preview in this session');
      const page = pageTarget(ctx, input.path, true);
      const actions = call.name === 'page_inspect' ? null : previewActions(input, 'page_inspect');
      const report = actions ? await ctx.preview.act(page, actions, ctx.signal) : await ctx.preview.inspect(page, ctx.signal);
      return pageReport(`Page: /${page.path}`, report, actions && ctx.appUse?.used(`/${page.path}`, actions, report));
    }
    case 'preview_viewport': {
      if (!ctx.preview) throw new Error('there is no live preview in this session');
      const preset = typeof input.preset === 'string' ? input.preset : '';
      const width = typeof input.width === 'number' ? input.width : undefined;
      const height = typeof input.height === 'number' ? input.height : undefined;
      let info: ViewportInfo;
      if (preset === 'fit') info = ctx.preview.setViewport(null);
      else if (preset) {
        if (!VIEWPORTS[preset]) throw new Error(`no preset "${preset}": ${Object.keys(VIEWPORTS).join(', ')} or fit`);
        info = ctx.preview.setViewport(VIEWPORTS[preset]);
      } else if (width !== undefined || height !== undefined) {
        const now = ctx.preview.viewport();
        info = ctx.preview.setViewport({ width: width ?? now.width, height: height ?? now.height });
      } else info = ctx.preview.viewport();
      return `The preview shows pages at ${viewportText(info)}.`;
    }
    case 'preview_screenshot': {
      if (!ctx.preview) throw new Error('there is no live preview in this session');
      let target: PreviewTarget | undefined;
      if (typeof input.app === 'string') {
        const app = resolveApp(vfs, input.app);
        if (!app.ok) throw new Error(app.reason);
        target = { kind: 'app', root: app.root };
      } else if (typeof input.path === 'string' && isModelPath(input.path.trim())) {
        const model = resolveModel(vfs, input.path);
        if (!model.ok) throw new Error(model.reason);
        target = { kind: 'model', path: model.path };
      } else if (typeof input.path === 'string' && input.path.trim() && softnAppOf(vfs, input.path.trim()) !== null) {
        // A page of a SoftN app (its index.html) is shown as the app draws it.
        target = { kind: 'app', root: softnAppOf(vfs, input.path.trim())! };
      } else if (typeof input.path === 'string' && input.path.trim()) target = pageTarget(ctx, input.path, false);
      else if (!ctx.preview.target) {
        const pages = findPages(vfs);
        const apps = findApps(vfs);
        const models = findModels(vfs);
        if (pages.length + apps.length + models.length === 0) throw new Error('there is no web page, SoftN app or 3D model to show yet');
        target = apps.length ? { kind: 'app', root: apps[0] } : pages.length ? { kind: 'page', path: pages[0] } : { kind: 'model', path: models[0] };
      }
      const fullPage = input.full_page === true;
      const model = (target ?? ctx.preview.target)?.kind === 'model';
      const angle = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
      const [yaw, pitch] = [angle(input.yaw), angle(input.pitch)];
      const sideView = model && (yaw !== undefined || pitch !== undefined) ? { yaw: yaw ?? 0, pitch: Math.max(-90, Math.min(90, pitch ?? 0)) } : undefined;
      if (ctx.images === false) {
        const report = await ctx.preview.inspect(target, ctx.signal);
        return `This model does not take images, so here is the page as text instead.\n${pageReport(target ? targetLabel(target) : 'The preview', report)}`;
      }
      const shot = await ctx.preview.screenshot(target, { fullPage, view: sideView, signal: ctx.signal });
      const shown = ctx.preview.target ? targetLabel(ctx.preview.target) : 'the preview';
      const lines = model
        ? [`Screenshot of the 3D model ${shown}: ${shot.width}×${shot.height} px, ${sideView ? `from yaw ${sideView.yaw}°, pitch ${sideView.pitch}°` : 'from four sides (front, right, back, top; labelled)'}.`, ...(shot.about ? [shot.about] : [])]
        : [`Screenshot of ${shown}: ${shot.width}×${shot.height} px at ${viewportText(ctx.preview.viewport())}${fullPage ? `, the whole page${shot.cut ? ` (cut at ${shot.height} of ${shot.pageHeight} px)` : ''}` : shot.pageHeight > shot.height ? `, one screen of a ${shot.pageHeight} px page (full_page shows it all)` : ''}.`];
      if (typeof input.save_to === 'string' && input.save_to.trim()) {
        let path = normalizePath(input.save_to);
        if (!/\.png$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`;
        vfs.writeFile(`/${path}`, shot.png, { parents: true });
        out.files.push(path);
        lines.push(`Saved /${path}.`);
      }
      const view = await viewImage(shot.png, 'image/png', { maxSize: Math.min(ctx.viewSize ?? MAX_VIEW_SIZE, MAX_VIEW_SIZE), label: shown });
      out.images.push(view.image);
      if (view.shownWidth < shot.width * 0.9) lines.push(`Shown at ${view.shownWidth}×${view.shownHeight}; save_to and view_image zoom into parts.`);
      const problems = formatProblems(shot.problems, shot.since);
      if (problems) lines.push(problems);
      return lines.join('\n');
    }
    case 'delegate':
      throw new Error('delegate is not available here: sub-agents do the work themselves');
    case 'update_plan': {
      const plan = settlePlan(readPlan(input));
      const done = plan.items.filter((i) => i.status === 'done').length;
      const next = plan.items.find((i) => i.status === 'active') ?? plan.items.find((i) => i.status === 'pending');
      return done === plan.items.length ? `Plan updated: all ${done} steps done. Check the result, then tell the user what you did.` : `Plan updated: ${done} of ${plan.items.length} done.${next ? ` Next: ${next.text}` : ''}`;
    }
    case 'generate_image': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).image) throw new Error('no image service is set up (the user can add one in Settings, under Images, video and audio)');
      const prompt = need(input, 'prompt');
      const rawPath = normalizePath(need(input, 'path'));
      if (!rawPath) throw new Error('path must be a file path, e.g. assets/hero.png');
      let path = rawPath;
      if (!/\.png$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`;
      const n = typeof input.n === 'number' && Number.isFinite(input.n) ? Math.min(4, Math.max(1, Math.floor(input.n))) : 1;
      const plannedPaths = n === 1 ? [path] : Array.from({ length: n }, (_, i) => path.replace(/\.png$/i, `-${i + 1}.png`));
      for (const p of plannedPaths) {
        if (vfs.stat(`/${p}`)?.type === 'dir') throw new Error(`/${p} is a folder; give a file path ending in .png`);
      }
      const referencePaths = (Array.isArray(input.reference_images) ? input.reference_images : []).map((r) => normalizePath(String(r)));
      const isEdit = referencePaths.length > 0;
      const editDefault = defaultImageEditModel(media);
      const chosenDefault = isEdit ? (editDefault ?? defaultMediaModel(media, 'image')) : defaultMediaModel(media, 'image');
      const requestedModel = resolveRequestedModel(input.model, media, 'image');
      const model = requestedModel ?? chosenDefault;
      const modelInfo = media.imageModels.find((m) => m.id === model);
      const defaultInfo = media.imageModels.find((m) => m.id === chosenDefault);
      if (isEdit && modelInfo?.edits === false) {
        const hint = editDefault && editDefault !== modelInfo.id ? ` — omit \`model\` to use the image editing default (${editDefault})` : '';
        throw new Error(`${modelInfo.id} does not support reference_images / image editing${hint}`);
      }
      if (modelInfo?.maxReferences !== undefined && referencePaths.length > modelInfo.maxReferences) {
        throw new Error(`${modelInfo.id} accepts at most ${modelInfo.maxReferences} reference image${modelInfo.maxReferences === 1 ? '' : 's'} (got ${referencePaths.length})`);
      }
      const references = referencePaths.map((r) => projectImage(vfs, r));
      // Scripted video folder (independent of vision: reference-image ordering & end-frame checks apply even to text-only LLMs!).
      const storyDir = storyFolder(vfs, path);
      // Visual frame review runs only when the model can accept images.
      const story = ctx.images === false ? null : storyDir;
      const explicitKind = typeof input.frame === 'string' && (FRAME_KINDS as readonly string[]).includes(input.frame) ? (input.frame as FrameKind) : undefined;
      const inferredKind: FrameKind | undefined =
        explicitKind ??
        (storyDir !== null
          ? isStoryboardConceptImage(path)
            ? 'storyboard'
            : /(?:^|\/)(?:refs|characters)\//i.test(path) && !/prop/i.test(path)
              ? 'character'
              : /(?:^|\/)props\//i.test(path)
                ? 'prop'
                : undefined
          : undefined);
      const kind = inferredKind;
      const label = (k: string) => (typeof input[k] === 'number' ? String(input[k]) : typeof input[k] === 'string' && (input[k] as string).trim() ? (input[k] as string).trim() : undefined);
      let refConsistencyNote = '';
      if (storyDir !== null) {
        const reviews = vfs.exists('/.oaiy/reviews.json') ? readReviews(vfs) : {};
        const again = new RegExp(`^${path.replace(/\.png$/i, '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(-\\d+)?\\.png$`, 'i');
        if (story !== null) {
          // Making the waiting picture again is its remake; anything else waits for the review.
          const waiting = awaitingReview(vfs, reviews).filter((p) => !again.test(p));
          if (waiting.length) throw new Error(`${waiting.map((p) => `/${p}`).join(', ')} ${waiting.length === 1 ? 'is' : 'are'} still waiting for review: run review_frame on ${waiting.length === 1 ? 'it' : 'them'} before making another picture`);
          // A picture sent back is made again where it is: a fix under another name
          // would leave the old one in place, the one the script, its review and the clips use.
          const sentBack = Object.keys(reviews).filter((p) => reviews[p].media !== 'video' && reviews[p].verdict === 'redo' && !again.test(p) && storyFolder(vfs, p) === story && reviewOf(vfs, reviews, p));
          if (sentBack.length) {
            const p = sentBack[0];
            const r = reviews[p];
            throw new Error(`/${p} was sent back (${r.notes ?? 'see its review'}): make it again first, at the same path (/${p}), fixing that. A remake under another name leaves the old picture in place.${r.redos >= MAX_REDOS && !r.flagged ? ` It has had ${r.redos} tries: if it is the best of them, take it with review_frame and accept instead.` : ''}`);
          }
        } else {
          // On text-only models, if a character/prop reference failed its programmatic sheet check and still has retries left, recreate it before building scenes from it!
          const failedRef = Object.keys(reviews).find((p) => {
            const r = reviews[p];
            return (
              r.media !== 'video' &&
              (r.kind === 'character' || r.kind === 'prop') &&
              r.verdict === 'redo' &&
              r.redos < MAX_REDOS &&
              !again.test(p) &&
              storyFolder(vfs, p) === storyDir &&
              Boolean(reviewOf(vfs, reviews, p))
            );
          });
          if (failedRef) {
            const r = reviews[failedRef]!;
            throw new Error(
              `/${failedRef} failed its ${r.kind} reference review (${r.notes ?? 'needs remake'}, try ${r.redos}/${MAX_REDOS}): recreate it first at the same path (/${failedRef}) with generate_image (pure white background, full figure with clean margins, new seed) or clean it up with remove_background / edit_image before making other images.`,
            );
          }
        }
        const first = referencePaths[0] ? reviews[referencePaths[0]]?.kind : undefined;
        if (kind === 'end' && (!referencePaths.length || first === 'character' || first === 'prop' || first === 'background')) {
          throw new Error("an end frame is its shot's start frame edited: give the start frame as the first reference image (then the characters and props in view), and say in the prompt what has changed");
        }
        // Enforce character-ref consistency when the active model edits, OR when `model` was omitted
        // and an editing default is configured (passing `reference_images` will auto-route to it).
        const editCapableInfo = modelInfo?.edits === true
          ? modelInfo
          : (!requestedModel && editDefault ? media.imageModels.find((m) => m.id === editDefault && m.edits === true) : undefined);
        if (editCapableInfo) {
          const reviewKinds = Object.fromEntries(Object.entries(reviews).map(([k, v]) => [k, v.kind]));
          const check = checkShotCharacterReferences(vfs, {
            storyDir,
            path,
            kind,
            shot: label('shot'),
            scene: label('scene'),
            prompt,
            referencePaths,
            maxReferences: editCapableInfo.maxReferences,
            reviewKinds,
          });
          if (check.error) throw new Error(check.error);
          if (check.note) refConsistencyNote = check.note;
        }
      }
      const rawSize = typeof input.size === 'string' && input.size.trim()
        ? input.size.trim().replace(/\s*[×xX]\s*/g, 'x').replace(/\s*px$/i, '')
        : undefined;
      const rawNegative = typeof input.negative_prompt === 'string' && input.negative_prompt.trim()
        ? input.negative_prompt
        : undefined;
      const droppedNegative = Boolean(rawNegative && modelInfo?.negativePrompt === false);
      ctx.progress?.(`${references.length ? 'editing' : 'generating'} ${n > 1 ? `${n} images` : 'an image'}${model ? ` with ${model}` : ''}…`);
      const result = await generateImage(media, {
        prompt,
        model,
        size: rawSize,
        n,
        negativePrompt: droppedNegative ? undefined : rawNegative,
        seed: typeof input.seed === 'number' ? input.seed : undefined,
        references,
        release: input.release === true ? true : undefined,
      }, ctx.signal);
      const paths = result.images.map((_, i) => (result.images.length === 1 ? path : path.replace(/\.png$/i, `-${i + 1}.png`)));
      paths.forEach((p, i) => {
        vfs.writeFile(`/${p}`, result.images[i], { parents: true });
        out.files.push(p);
        recordGeneratedImage(vfs, { path: p, kind, shot: label('shot'), prompt });
      });
      let charReviewNote = '';
      const isStoryboard = kind === 'storyboard' || isStoryboardConceptImage(path, kind);
      if (story !== null) {
        const reviews = readReviews(vfs);
        const shot = label('shot');
        const scene = label('scene');
        for (const p of paths) {
          if (isStoryboard) {
            // Storyboard concepts are quick composition guides (not animated directly), so record without heavy blocking review.
            reviews[p] = { hash: contentHash(result.images[paths.indexOf(p)]), verdict: 'pass', redos: 0, kind: 'storyboard', shot, scene, references: referencePaths };
            continue;
          }
          // Tries at the same picture add up: after MAX_REDOS it may be taken as it is.
          const before = reviews[p];
          // What the last try was sent back for (by the reviewer or the user), for this review to check.
          const fix = before?.verdict === 'redo' ? before.notes : before?.verdict === 'waiting' ? before.fix : undefined;
          reviews[p] = { hash: contentHash(result.images[paths.indexOf(p)]), verdict: 'waiting', redos: before?.redos ?? 0, kind, shot, scene, references: referencePaths, ...(fix ? { fix } : {}) };
          out.review.push({ path: p, kind, shot, scene, references: referencePaths, story, ...(fix ? { fix } : {}) });
        }
        writeReviews(vfs, reviews);
      } else if (storyDir !== null && isStoryboard) {
        const reviews = readReviews(vfs);
        const shot = label('shot');
        const scene = label('scene');
        for (const p of paths) {
          reviews[p] = { hash: contentHash(result.images[paths.indexOf(p)]), verdict: 'pass', redos: 0, kind: 'storyboard', shot, scene, references: referencePaths };
        }
        writeReviews(vfs, reviews);
      } else if (storyDir !== null && (kind === 'character' || kind === 'prop')) {
        // Programmatic reference-sheet review for text-only models (checks clean white background, subject visibility, and margins).
        const reviews = readReviews(vfs);
        const notes: string[] = [];
        const analyze = await import('../media/analyze').catch(() => null);
        for (let i = 0; i < paths.length; i++) {
          const p = paths[i]!;
          const bytes = result.images[i]!;
          const before = reviews[p];
          const sheet = analyze ? await analyze.inspectCharacterSheet(bytes, 'image/png').catch(() => null) : null;
          if (sheet && !sheet.pass) {
            const redos = (before?.redos ?? 0) + 1;
            const reason = sheet.issues.join('; ');
            reviews[p] = {
              hash: contentHash(bytes),
              verdict: redos >= MAX_REDOS ? 'pass' : 'redo',
              redos,
              kind,
              references: referencePaths,
              notes: reason,
              fix: reason,
            };
            notes.push(
              redos >= MAX_REDOS
                ? `[${kind} review (${redos}/${MAX_REDOS}, max tries reached)]: ${sheet.summary} Proceeding with current sheet, or refine with edit_image / remove_background.`
                : `[${kind} review FAILED (try ${redos}/${MAX_REDOS})]: ${sheet.summary} Recreate /${p} at the same path with generate_image (pure solid white #FFFFFF background, full body/whole object centered with clean white margins, new seed) or clean up with remove_background + edit_image.`,
            );
          } else {
            reviews[p] = {
              hash: contentHash(bytes),
              verdict: 'pass',
              redos: before?.redos ?? 0,
              kind,
              references: referencePaths,
              ...(sheet ? { notes: sheet.summary } : {}),
            };
            notes.push(
              sheet
                ? `[${kind} review]: ${sheet.summary} You can still recreate /${p} with generate_image (new prompt/seed) or refine with edit_image if needed.`
                : `[${kind} reference saved]: You can recreate /${p} at the same path with generate_image (new prompt/seed) or refine with edit_image if needed.`,
            );
          }
        }
        writeReviews(vfs, reviews);
        if (notes.length) charReviewNote = ` ${notes.join(' ')}`;
      }
      const size = await imageSize(result.images[0], 'image/png').catch(() => null);
      const negNote = droppedNegative ? ` (Note: omitted negative_prompt because ${modelInfo!.id} does not support negative prompts.)` : '';
      const storyboardNote = isStoryboard
        ? ' Storyboard concept saved (blocking/motion guide only — not animated directly; when producing this shot, render its final frame: "start" [and optional frame: "end" if this shot needs a guided start→end transition] using this concept + previous clip last frame + background + character refs, clean up any clutter with edit_image, then animate).'
        : '';
      const lookNote = ctx.images === false
        ? 'Shown to the user in the chat (current model is text-only, so skip view_image).'
        : `Shown to the user in the chat; use view_image to look at ${paths.length > 1 ? 'them' : 'it'}.`;
      const defaultNote = nonDefaultReminder(isEdit ? 'image editing' : 'image', chosenDefault, requestedModel, result.model, isEdit && defaultInfo?.edits === false);
      return `Saved ${paths.map((p) => `/${p}`).join(', ')}: ${size ? `${size.width}×${size.height} px` : result.size ?? 'PNG'}, made with ${result.model}. ${lookNote}${charReviewNote}${storyboardNote}${refConsistencyNote}${negNote}${defaultNote}`;
    }
    case 'generate_video': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).video) throw new Error('no video service is set up (the user can add one in Settings, under Images, video and audio)');
      const prompt = need(input, 'prompt');
      let path = normalizePath(need(input, 'path'));
      if (!/\.mp4$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.mp4`;
      const text = (k: string) => (typeof input[k] === 'string' && (input[k] as string).trim() ? (input[k] as string).trim() : undefined);
      const startPath = text('start_image') ?? text('first_frame') ?? text('input_reference') ?? text('image');
      const endPath = text('end_image') ?? text('last_frame');
      // A frame made for a scripted video is animated only once it has passed its review.
      if (ctx.images !== false) {
        const reviews = readReviews(vfs);
        for (const frame of [startPath, endPath]) {
          const key = frame ? normalizePath(frame) : '';
          const review = key ? reviewOf(vfs, reviews, key) : undefined;
          if (!review || review.verdict === 'pass') continue;
          throw new Error(review.verdict === 'waiting'
            ? `/${key} is still waiting for its review: run review_frame on it first`
            : `/${key} was sent back by its review${review.notes ? ` (${review.notes})` : ''}: make it again, or after ${MAX_REDOS} tries take it with review_frame and accept`);
        }
      }
      for (const framePath of [startPath, endPath]) {
        if (!framePath) continue;
        const frameNorm = normalizePath(framePath);
        const frameRevKind = vfs.exists('/.oaiy/reviews.json') ? readReviews(vfs)[frameNorm]?.kind : undefined;
        if (isCharacterReferenceImage(vfs, frameNorm, frameRevKind)) {
          throw new Error(`/${frameNorm} is a character reference sheet (blank white background), not a shot frame: generate a shot frame first (generate_image with frame: "start" and reference_images: [background, "${frameNorm}"]) and pass that frame instead`);
        }
        if (isStoryboardConceptImage(frameNorm, frameRevKind)) {
          const isEndTarget = framePath === endPath;
          throw new Error(`/${frameNorm} is a storyboard concept image (blocking guide), not a final shot ${isEndTarget ? 'end' : 'start'} frame: render the final frame: "${isEndTarget ? 'end' : 'start'}" first with generate_image (combining ${isEndTarget ? 'the final start frame + ' : 'the previous clip\'s last frame + '}"${frameNorm}" + visible character refs), review/edit out any clutter with edit_image, then animate that final frame`);
        }
      }
      const startImage = startPath ? projectImage(vfs, startPath) : undefined;
      const endImage = endPath ? projectImage(vfs, endPath) : undefined;
      const say = text('say');
      if (say && text('soundtrack')) throw new Error('give `say` or `soundtrack`, not both');
      const soundtrack = text('soundtrack') ? projectFile(vfs, text('soundtrack')!) : undefined;
      // The words in the soundtrack: without them the picture barely moves its lips.
      const transcript = soundtrack ? text('transcript') ?? ctx.spoken?.get(normalizePath(text('soundtrack')!)) : undefined;
      const nativeAudio = typeof input.audio === 'boolean' ? input.audio : undefined;
      const shotLabel = typeof input.shot === 'number' ? String(input.shot) : text('shot');
      const clipStoryDir = storyFolder(vfs, path);
      let resolvedVoice: string | undefined;
      if (clipStoryDir !== null && (media.discovered || mediaReady(media).speech)) {
        const projVoices = readProjectVoices(vfs);
        const savedVoices = [
          ...new Set([
            ...Object.keys(projVoices.local),
            ...Object.keys(projVoices.voices),
            ...projectVoiceList(projVoices, media.voices ?? []).map((v) => v.name),
          ]),
        ];
        const dlgCheck = checkShotDialogue(vfs, {
          storyDir: clipStoryDir,
          path,
          shot: shotLabel,
          prompt,
          say,
          soundtrack: text('soundtrack'),
          voice: text('voice'),
          voiceDescription: text('voice_description'),
          nativeAudio,
          savedVoices,
        });
        if (dlgCheck.error) throw new Error(dlgCheck.error);
        resolvedVoice = dlgCheck.resolvedVoice;
      }
      const effectiveVoice = text('voice') ?? resolvedVoice;
      const chosenDefault = defaultMediaModel(media, 'video');
      const requestedModel = resolveRequestedModel(input.model, media, 'video');
      const model = requestedModel ?? chosenDefault;
      const modelInfo = media.videoModels.find((m) => m.id === model);
      const defaultInfo = media.videoModels.find((m) => m.id === chosenDefault);
      // A size whose shape differs from the start frame's would crop the frame
      // (a portrait close-up loses its top and bottom): the frame's shape wins.
      let size = text('size');
      let reshaped = '';
      const asked = size ? /^(\d+)\s*x\s*(\d+)$/i.exec(size) : null;
      if (startImage && asked) {
        const frame = await imageSize(startImage.bytes, startImage.mime).catch(() => null);
        if (frame && Math.abs(Math.log((Number(asked[1]) / Number(asked[2])) / (frame.width / frame.height))) > 0.03) {
          reshaped = ` The size ${size} did not have the start frame's shape (${frame.width}×${frame.height}), so the clip took the frame's shape instead.`;
          size = undefined;
        }
      }
      if (nativeAudio === false && (say || soundtrack)) throw new Error('the soundtrack / speech is the clip\'s audio; omit `audio: false` when passing `say` or `soundtrack`');
      const saveLastRaw = text('save_last_frame');
      const saveLastPath = saveLastRaw
        ? (/\.png$/i.test(normalizePath(saveLastRaw)) ? normalizePath(saveLastRaw) : `${normalizePath(saveLastRaw).replace(/\.[a-z0-9]{1,5}$/i, '')}.png`)
        : undefined;
      const rawSeed = typeof input.seed === 'number' && Number.isFinite(input.seed) ? Math.round(input.seed) : undefined;
      const audioOffset = typeof input.audio_offset === 'number' && Number.isFinite(input.audio_offset) && input.audio_offset > 0
        ? Math.min(15, input.audio_offset)
        : undefined;
      const rawMode = text('soundtrack_mode');
      const soundtrackMode = rawMode === 'frozen' || rawMode === 'inpaint' || rawMode === 'guide' ? rawMode : undefined;
      const cleanVideo = applyNoSubtitleDefaults({
        prompt,
        negativePrompt: text('negative_prompt'),
        modelInfo,
        hasSpeech: Boolean(say || soundtrack),
      });
      ctx.progress?.(`starting the video${model ? ` with ${model}` : ''}…`);
      const result = await generateVideo(media, {
        prompt: cleanVideo.prompt,
        model,
        seconds: typeof input.seconds === 'number' ? input.seconds : typeof input.seconds === 'string' && Number(input.seconds) > 0 ? Number(input.seconds) : undefined,
        size,
        startImage,
        endImage,
        negativePrompt: cleanVideo.negativePrompt,
        nativeAudio,
        seed: rawSeed,
        audioOffset,
        soundtrackMode,
        speech: say ? { input: say, voice: voiceFor(vfs, effectiveVoice), instructions: text('voice_description') } : undefined,
        audio: soundtrack,
        transcript,
      }, (message) => ctx.progress?.(message), ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      out.files.push(path);
      const normStart = startPath ? normalizePath(startPath) : undefined;
      const normEnd = endPath ? normalizePath(endPath) : undefined;
      const normSoundtrack = text('soundtrack') ? normalizePath(text('soundtrack')!) : undefined;
      const actualSecs = result.seconds ? Number(result.seconds) : undefined;
      const projRec = recordGeneratedClip(vfs, {
        clipPath: path,
        shot: shotLabel,
        prompt,
        model: result.model,
        seed: result.seed,
        seconds: actualSecs && Number.isFinite(actualSecs) ? actualSecs : undefined,
        startImage: normStart,
        endImage: normEnd,
        audio: nativeAudio,
        audioOffset,
        soundtrackMode,
        say,
        voice: effectiveVoice,
        soundtrack: normSoundtrack,
      });
      // Programmatic motion / cutoff / lip-sync check runs automatically (even on text-only LLMs!).
      let autoAuditNote = '';
      if (ctx.images === false) {
        const audit = await runProgrammaticClipAudit(vfs, path, {
          hasSpeech: Boolean(say || normSoundtrack),
          audioPath: normSoundtrack,
        });
        if (audit?.failedReason) {
          const { redos, budget } = recordProgrammaticRedo(vfs, path, audit.failedReason, {
            shot: shotLabel,
            prompt,
            say,
            soundtrack: normSoundtrack,
            model: result.model,
          });
          autoAuditNote = `\n[Auto-check FAILED (try ${redos}/${budget})]: ${audit.failedReason}` +
            (redos >= budget
              ? ' (Budget reached: you may accept with review_video accept: true.)'
              : ' Auto-fix: use `apply_lipsync` for speech sync/cutoff, `video_project` `edit_timeline` (`trim_end`/`crop`/`speed`) for minor tail or framing issues, `edit_scene_frame` for a bad start frame, or `regenerate_scene` for frozen/broken motion.');
        } else if (audit?.note) {
          autoAuditNote = `\n[Auto-check]: ${audit.note}`;
        }
      }
      if (ctx.images !== false) {
        const story = storyFolder(vfs, path);
        const reviews = readReviews(vfs);
        const before = reviews[path]?.media === 'video' ? reviews[path] : undefined;
        const fix = before?.verdict === 'redo' ? before.notes : before?.verdict === 'waiting' ? before.fix : undefined;
        reviews[path] = {
          hash: contentHash(result.bytes),
          verdict: 'waiting',
          media: 'video',
          redos: before?.redos ?? 0,
          shot: shotLabel,
          prompt,
          startImage: normStart,
          endImage: normEnd,
          say,
          soundtrack: normSoundtrack,
          model: result.model,
          ...(fix ? { fix } : {}),
        };
        writeReviews(vfs, reviews);
        out.videoReview.push({
          path,
          shot: shotLabel,
          prompt,
          startImage: normStart,
          endImage: normEnd,
          say,
          soundtrack: normSoundtrack,
          model: result.model,
          story,
          ...(fix ? { fix } : {}),
        });
      }
      let lastFrameNote = '';
      const autoLastPath =
        !saveLastPath && clipStoryDir !== null
          ? shotLabel
            ? `${clipStoryDir ? `${clipStoryDir}/` : ''}frames/shot${shotLabel.replace(/[^a-z0-9_-]/gi, '')}-last.png`
            : `${path.replace(/\.mp4$/i, '')}-last.png`
          : undefined;
      const targetLastPath = saveLastPath ?? autoLastPath;
      if (targetLastPath) {
        try {
          const edit = await import('../media/edit');
          const extracted = await edit.videoFrames(result.bytes, path, { last: true });
          const last = extracted.frames.at(-1);
          if (last) {
            vfs.writeFile(`/${targetLastPath}`, last.png, { parents: true });
            // Clear any stale frame review on that path so reuse is never blocked.
            const reviews = readReviews(vfs);
            if (reviews[targetLastPath]) {
              delete reviews[targetLastPath];
              writeReviews(vfs, reviews);
            }
            if (saveLastPath) {
              out.files.push(saveLastPath);
              lastFrameNote = ` Saved exact last frame (frame ${last.frame}, ${last.time} s) to /${saveLastPath} — ready to pass directly as the next shot's start_image (trim start: 0.04 in media_compose).`;
            } else {
              lastFrameNote = ` Captured clip last frame at /${targetLastPath} (for the next shot: pass it directly as start_image to continue seamlessly, pass it in reference_images for same-scene visual continuity on a cut, or start a new scene from its background + storyboard concept).`;
            }
          }
        } catch (err) {
          if (saveLastPath) {
            lastFrameNote = ` Could not auto-extract last frame to /${saveLastPath} (${(err as Error).message}); use video_frames with last: true if needed.`;
          }
        }
      }
      const dialogueFact = say
        ? `dialogue (${effectiveVoice ?? 'voice'})`
        : normSoundtrack
          ? `soundtrack (/${normSoundtrack})`
          : nativeAudio === false
            ? 'silent'
            : '';
      const facts = [result.seconds && `${result.seconds} s`, result.size, result.seed !== undefined ? `seed ${result.seed}` : '', dialogueFact, `${(result.bytes.byteLength / 1e6).toFixed(1)} MB`].filter(Boolean).join(', ');
      const frameNote = normStart && normEnd
        ? ` (start: /${normStart}, end: /${normEnd})`
        : normStart
          ? ` (start: /${normStart}, no end frame)`
          : normEnd
            ? ` (end: /${normEnd})`
            : ' (prompt only, no start/end image)';
      const projNote = projRec ? ` Recorded in /${projRec.projectPath} (${projRec.sceneId}, rev ${projRec.revisions}/${projRec.budget}).` : '';
      const defaultNote = nonDefaultReminder('video', chosenDefault, requestedModel, result.model, Boolean((say || soundtrack) && defaultInfo?.lipSync === false));
      return `Saved /${path} (${facts}), made with ${result.model}${frameNote}. The user has a player for it in the chat.${projNote}${lastFrameNote}${reshaped}${defaultNote}${autoAuditNote}`;
    }
    case 'generate_speech': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).speech) throw new Error('no speech service is set up (the user can add one in Settings, under Images, video and audio)');
      const words = need(input, 'text');
      let path = normalizePath(need(input, 'path'));
      let format = (path.split('.').pop() ?? '').toLowerCase() as SpeechFormat;
      if (format === ('ogg' as SpeechFormat)) format = 'opus';
      if (!SPEECH_FORMATS.includes(format)) {
        format = 'mp3';
        path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.mp3`;
      }
      const named = typeof input.voice === 'string' && input.voice.trim() ? input.voice.trim() : undefined;
      // This project's voice of that name, as the service saved it.
      const voice = voiceFor(vfs, named);
      ctx.progress?.(`speaking${named ? ` as ${named}` : ''}…`);
      const chosenDefault = defaultMediaModel(media, 'speech');
      const requestedModel = resolveRequestedModel(input.model, media, 'speech');
      const result = await generateSpeech(media, {
        input: words,
        model: requestedModel,
        voice,
        instructions: typeof input.voice_description === 'string' && input.voice_description.trim() ? input.voice_description.trim() : undefined,
        language: typeof input.language === 'string' ? input.language : undefined,
        speed: typeof input.speed === 'number' ? input.speed : undefined,
        seed: typeof input.seed === 'number' ? input.seed : undefined,
        format,
      }, ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      ctx.spoken?.set(path, words);
      out.files.push(path);
      const defaultNote = nonDefaultReminder('speech', chosenDefault, requestedModel, requestedModel ?? chosenDefault ?? '');
      return `Saved /${path} (${(result.bytes.byteLength / 1024).toFixed(0)} KB ${format}). The user has a player for it in the chat.${defaultNote}`;
    }
    case 'create_voice': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).speech) throw new Error('no speech service is set up (the user can add one in Settings, under Images, video and audio)');
      const name = need(input, 'name').trim();
      ctx.progress?.(`designing the voice ${name}…`);
      // Saved under this project's key, so another project's voice of the same
      // name neither blocks it nor is used in its place.
      // The key is kept before the service is asked, so voices made at the same time share it.
      const project = readProjectVoices(vfs);
      if (!vfs.exists(VOICES_FILE)) writeProjectVoices(vfs, project);
      // The service replaces a voice of the same name: keep a character's voice unless asked to change it.
      const known = ownVoice(project, name);
      const kept = known ? project.local[known] : undefined;
      const onService = kept ? vfs.exists(`/${kept.path}`) : !media.voices || media.voices.some((v) => v.name === project.voices[known ?? '']);
      if (known && onService && input.replace !== true) {
        return `"${known}" is already this project's voice: speak in it with voice: "${known}". Designing it again would make ${known} sound different from the lines already made; give replace: true only when that is wanted.`;
      }
      const description = need(input, 'description');
      // Asked to hand the voice back, to keep in the project; a service that
      // cannot keeps it under the project's key instead.
      const voice = await createVoice(media, {
        name: savedName(project, name),
        description,
        sampleText: typeof input.sample_text === 'string' ? input.sample_text : undefined,
        language: typeof input.language === 'string' ? input.language : undefined,
        keep: false,
      }, ctx.signal);
      // Read again: other voices may have been saved while this one was made.
      const now = readProjectVoices(vfs);
      if (voice.handed) {
        const files = keepVoice(vfs, now, name, voice.handed, voice.description ?? description);
        writeProjectVoices(vfs, now);
        out.files.push(files.sample);
        return `Saved the voice "${name}" in the project (/${files.path}; its sample, /${files.sample}, is in the chat to hear). Speak in it with voice: "${name}" in generate_speech, or in generate_video with say.`;
      }
      const before = ownVoice(now, name);
      if (before) delete now.voices[before];
      now.voices[name] = voice.name;
      writeProjectVoices(vfs, now);
      // The next tool descriptions offer it by name.
      media.voices = [...(media.voices ?? []).filter((v) => v.name !== voice.name), voice];
      return `Saved the voice "${name}"${voice.description ? ` (${voice.description})` : ''}. Speak in it with voice: "${name}" in generate_speech, or in generate_video with say.`;
    }
    case 'generate_music': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).music) throw new Error('no music service is set up (the user can add one in Settings, under Images, video and audio)');
      const style = need(input, 'style');
      let path = normalizePath(need(input, 'path'));
      let format = (path.split('.').pop() ?? '').toLowerCase() as 'wav' | 'mp3';
      if (format !== 'wav' && format !== 'mp3') {
        format = 'mp3';
        path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.mp3`;
      }
      const instrumental = input.instrumental === true;
      const lyrics = typeof input.lyrics === 'string' && input.lyrics.trim() ? input.lyrics : undefined;
      if (!instrumental && !lyrics) throw new Error('give lyrics (in [Verse] / [Chorus] sections), or instrumental: true');
      ctx.progress?.('starting the song…');
      const chosenDefault = defaultMediaModel(media, 'music');
      const requestedModel = resolveRequestedModel(input.model, media, 'music');
      const result = await generateMusic(media, {
        prompt: style,
        lyrics,
        instrumental,
        seconds: typeof input.seconds === 'number' ? input.seconds : undefined,
        model: requestedModel,
        seed: typeof input.seed === 'number' ? input.seed : undefined,
        format,
      }, (message) => ctx.progress?.(message), ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      out.files.push(path);
      const defaultNote = nonDefaultReminder('music', chosenDefault, requestedModel, result.model);
      return `Saved /${path} (${result.seconds ? `${Math.round(result.seconds)} s, ` : ''}${(result.bytes.byteLength / 1e6).toFixed(1)} MB), made with ${result.model}. The user has a player for it in the chat.${defaultNote}`;
    }
    case 'generate_sound_effect': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).sound) throw new Error('no sound effects service is set up (the user can add one in Settings, under Images, video and audio)');
      const description = need(input, 'description');
      let path = normalizePath(need(input, 'path'));
      let format = (path.split('.').pop() ?? '').toLowerCase() as 'wav' | 'mp3';
      if (format !== 'wav' && format !== 'mp3') {
        format = 'wav';
        path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.wav`;
      }
      const seconds = typeof input.seconds === 'number' ? Math.min(30, Math.max(0.5, input.seconds)) : undefined;
      ctx.progress?.('starting the sound effect…');
      const chosenDefault = defaultMediaModel(media, 'sound');
      const requestedModel = resolveRequestedModel(input.model, media, 'sound');
      const result = await generateSoundEffect(media, {
        prompt: description,
        seconds,
        model: requestedModel,
        seed: typeof input.seed === 'number' ? input.seed : undefined,
        format,
      }, (message) => ctx.progress?.(message), ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      out.files.push(path);
      const defaultNote = nonDefaultReminder('sound effect', chosenDefault, requestedModel, result.model);
      return `Saved /${path} (${result.seconds ? `${result.seconds.toFixed(1)} s, ` : ''}${(result.bytes.byteLength / 1e6).toFixed(1)} MB), made with ${result.model}. The user has a player for it in the chat.${defaultNote}`;
    }
    case 'remove_background': case 'upscale_image': {
      const media = ctx.media?.();
      const upscale = call.name === 'upscale_image';
      if (!media || !mediaReady(media)[upscale ? 'upscale' : 'background']) throw new Error(`no ${upscale ? 'upscaling' : 'background removal'} service is set up (OAIY has it when BiRefNet or Real-ESRGAN is added on its Models page)`);
      const imagePath = normalizePath(need(input, 'image'));
      if (!/\.(png|jpe?g|webp)$/i.test(imagePath)) throw new Error(`/${imagePath} is not a picture (png, jpg or webp)`);
      const image = projectImage(vfs, imagePath);
      let path = normalizePath(need(input, 'path'));
      if (!/\.png$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`;
      const scale = input.scale === 2 ? 2 : 4;
      ctx.progress?.(upscale ? `making /${imagePath} ${scale}× larger…` : `removing the background of /${imagePath}…`);
      const result = upscale ? await upscaleImage(media, image, scale, ctx.signal) : await removeBackground(media, image, ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      out.files.push(path);
      const size = result.width && result.height ? `${result.width}×${result.height}, ` : '';
      const mb = result.bytes.byteLength < 1e6 ? `${Math.max(1, Math.round(result.bytes.byteLength / 1024))} KB` : `${(result.bytes.byteLength / 1e6).toFixed(1)} MB`;
      return upscale
        ? `Saved /${path} (${size}${mb}): /${imagePath} made ${scale}× larger with ${result.model}. Look at it with view_image.`
        : `Saved /${path} (${size}${mb}): /${imagePath} with its background removed (transparent) by ${result.model}. Look at it with view_image.`;
    }
    case 'upscale_video': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).video || !mediaReady(media).upscale) {
        throw new Error('no video upscaling service is set up (add Real-ESRGAN under media.picture.upscaler)');
      }
      const videoPath = normalizePath(need(input, 'video'));
      if (!/\.(mp4|webm|mov|mkv|m4v)$/i.test(videoPath)) throw new Error(`/${videoPath} is not a video (mp4, webm, mov, mkv or m4v)`);
      if (vfs.stat(`/${videoPath}`)?.type !== 'file') throw new Error(`/${videoPath} does not exist`);
      let path = normalizePath(need(input, 'path'));
      if (!/\.mp4$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.mp4`;
      const scale: 2 | 4 = input.scale === 4 ? 4 : 2;
      const bytes = vfs.readBytes(`/${videoPath}`);
      if (bytes.byteLength > 45 * 1024 * 1024) throw new Error(`/${videoPath} is over 45 MB; upscale individual clips first or trim`);
      const name = videoPath.split('/').pop() ?? 'video.mp4';
      ctx.progress?.(`upscaling /${videoPath} ${scale}×…`);
      const result = await upscaleVideo(media, { bytes, name, mime: 'video/mp4' }, scale, (m) => ctx.progress?.(m), ctx.signal);
      vfs.writeFile(`/${path}`, result.bytes, { parents: true });
      out.files.push(path);
      const sz = result.size ? `${result.size}, ` : '';
      const mb = (result.bytes.byteLength / 1e6).toFixed(1);
      return `Saved /${path} (${sz}${mb} MB): /${videoPath} upscaled ${scale}× with ${result.model} (audio preserved).`;
    }
    case 'generate_3d_model': {
      const media = ctx.media?.();
      if (!media || !mediaReady(media).model3d) throw new Error('no 3D model service is set up (the user can add one in Settings, under Images, video and audio)');
      const imagePath = normalizePath(need(input, 'image'));
      if (!/\.(png|jpe?g|webp)$/i.test(imagePath)) throw new Error(`/${imagePath} is not a picture the 3D model service takes (png, jpg or webp)`);
      const image = projectImage(vfs, imagePath);
      let path = normalizePath(need(input, 'path'));
      if (!/\.glb$/i.test(path)) path = `${path.replace(/\.[a-z0-9]{1,5}$/i, '')}.glb`;
      // The picture as the service cut the object out, beside the model: what it was made from.
      const cutoutPath = path.replace(/\.glb$/i, '.cutout.png');
      const faces = typeof input.faces === 'number' ? Math.round(Math.min(2_000_000, Math.max(1000, input.faces))) : undefined;
      const asked = Number(input.resolution);
      const resolution = input.resolution === undefined || !Number.isFinite(asked) ? undefined : asked > 1280 ? 1536 : 1024;
      ctx.progress?.('starting the 3D model…');
      const chosenDefault = defaultMediaModel(media, 'model3d');
      const requestedModel = resolveRequestedModel(input.model, media, 'model3d');
      const result = await generate3dModel(media, {
        image,
        faces,
        resolution,
        model: requestedModel,
        seed: typeof input.seed === 'number' ? input.seed : undefined,
      }, (message) => ctx.progress?.(message), ctx.signal);
      vfs.writeFile(`/${path}`, result.glb, { parents: true });
      out.files.push(path);
      if (result.cutout) {
        vfs.writeFile(`/${cutoutPath}`, result.cutout, { parents: true });
        out.files.push(cutoutPath);
      }
      const count = (n: number | undefined, one: string, many: string) => (n === undefined ? '' : `${n.toLocaleString('en')} ${n === 1 ? one : many}`);
      const bytes = result.glb.byteLength;
      const facts = [
        count(result.faces, 'face', 'faces'),
        count(result.vertices, 'vertex', 'vertices'),
        bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1e6).toFixed(1)} MB`,
        result.seconds !== undefined && `made in ${Math.round(result.seconds)} s`,
      ].filter(Boolean).join(', ');
      const prepared = [
        result.matte === 'birefnet' ? 'its background removed' : result.matte === 'background' ? 'its plain background cut away' : result.matte === 'alpha' ? "cut out by the picture's own transparency" : '',
        result.upscaled && result.upscaled[0] < result.upscaled[1] ? `enlarged from ${result.upscaled[0]} to ${result.upscaled[1]} px` : '',
      ].filter(Boolean).join(', ');
      const defaultNote = nonDefaultReminder('3D', chosenDefault, requestedModel, result.model);
      return `Saved /${path} (${facts}), made with ${result.model}${result.cutout ? `, and beside it the object as the service cut it out (a PNG with a transparent background${prepared ? `: ${prepared}` : ''}), /${cutoutPath}` : ''}. Its front faces +Z, Y is up, and it fits a unit cube. Look at it with preview_screenshot (path: ${path}) before using it.${defaultNote}`;
    }
    case 'media_info': {
      const path = normalizePath(need(input, 'path'));
      const edit = await import('../media/edit');
      const info = await edit.mediaInfo(projectBytes(vfs, path), path);
      const lines = [`/${path}: ${info.kind}${info.container ? ` (${info.container})` : ''}`];
      if (info.duration !== undefined) lines.push(`duration ${info.duration} s`);
      if (info.video) lines.push(`video ${info.video.width}×${info.video.height}, ${info.video.fps} fps, ${info.video.frames} frames, ${info.video.codec ?? 'unknown codec'}`);
      else if (info.width) lines.push(`${info.width}×${info.height} px`);
      if (info.audio) lines.push(`audio ${info.audio.codec ?? 'unknown codec'}, ${info.audio.sampleRate} Hz, ${info.audio.channels} channel${info.audio.channels === 1 ? '' : 's'}`);
      else if (info.kind === 'video') lines.push('no sound');
      return lines.join('\n');
    }
    case 'video_frames': {
      const path = normalizePath(need(input, 'path'));
      const edit = await import('../media/edit');
      const nums = (k: string) => (Array.isArray(input[k]) ? (input[k] as unknown[]).map(Number).filter((n) => Number.isFinite(n)) : undefined);
      ctx.progress?.('taking frames out of the video…');
      const result = await edit.videoFrames(projectBytes(vfs, path), path, {
        count: typeof input.count === 'number' && Number.isFinite(input.count) ? Math.min(60, Math.max(1, Math.round(input.count))) : undefined,
        times: nums('times'),
        frames: nums('frames'),
        every: typeof input.every === 'number' ? input.every : undefined,
        first: input.first === true,
        last: input.last === true,
        maxSize: typeof input.max_size === 'number' ? input.max_size : undefined,
      });
      const stem = path.replace(/\.[a-z0-9]+$/i, '');
      const dir = typeof input.output_dir === 'string' && input.output_dir.trim() ? normalizePath(input.output_dir) : `${stem}-frames`;
      const rawSaveAs = typeof input.save_as === 'string' && input.save_as.trim() ? normalizePath(input.save_as.trim()) : undefined;
      const saveAs = rawSaveAs
        ? (/\.png$/i.test(rawSaveAs) ? rawSaveAs : `${rawSaveAs.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`)
        : undefined;
      const writtenPaths: string[] = [];
      const saved = result.frames.map((f, idx) => {
        const file = saveAs && result.frames.length === 1
          ? saveAs
          : saveAs
            ? saveAs.replace(/\.png$/i, `-${idx + 1}.png`)
            : `${dir}/frame-${String(f.frame).padStart(5, '0')}.png`;
        vfs.writeFile(`/${file}`, f.png, { parents: true });
        writtenPaths.push(file);
        return `/${file} (frame ${f.frame}, ${f.time} s)`;
      });
      // Extracted clip frames are real video pixels, never unreviewed generated images; clear any stale review entry on overwritten paths.
      if (vfs.exists('/.oaiy/reviews.json')) {
        const reviews = readReviews(vfs);
        let cleared = false;
        for (const p of writtenPaths) {
          if (reviews[p]) {
            delete reviews[p];
            cleared = true;
          }
        }
        if (cleared) writeReviews(vfs, reviews);
      }
      let sheetNote = '';
      if (input.sheet === true && result.frames.length > 0) {
        try {
          const sheet = await edit.framesContactSheet(result.frames);
          const sheetPath = `${dir}/sheet.png`;
          vfs.writeFile(`/${sheetPath}`, sheet.png, { parents: true });
          out.files.push(sheetPath);
          sheetNote = `\nContact sheet: /${sheetPath} (${sheet.width}×${sheet.height})`;
        } catch (err) {
          sheetNote = `\n(Contact sheet unavailable: ${(err as Error).message})`;
        }
      }
      if (writtenPaths.length <= 4) out.files.push(...writtenPaths);
      return `/${path}: ${result.count} frames at ${result.fps} fps, ${result.duration} s. Saved ${saved.length} (${result.frames[0]?.width}×${result.frames[0]?.height}):\n${saved.join('\n')}${sheetNote}`;
    }
    case 'video_split': {
      const path = normalizePath(need(input, 'path'));
      const edit = await import('../media/edit');
      const bytes = projectBytes(vfs, path);
      let points = Array.isArray(input.at) ? (input.at as unknown[]).map(Number).filter((n) => Number.isFinite(n)) : [];
      if (Array.isArray(input.frames)) {
        const info = await edit.mediaInfo(bytes, path);
        const fps = info.video?.fps || 30;
        points = points.concat((input.frames as unknown[]).map(Number).filter((n) => Number.isFinite(n)).map((f) => f / fps));
      }
      if (!points.length) throw new Error('give the cut points: at (seconds) or frames');
      const parts = await edit.splitVideo(bytes, path, points, (m) => ctx.progress?.(m));
      const name = path.split('/').pop()!.replace(/\.[a-z0-9]+$/i, '');
      const ext = edit.extOf(path) === 'webm' ? 'webm' : 'mp4';
      const dir = typeof input.output_dir === 'string' && input.output_dir.trim() ? normalizePath(input.output_dir) : path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '';
      const saved = parts.map((p, i) => {
        const file = `${dir ? `${dir}/` : ''}${name}-part-${i + 1}.${ext}`;
        vfs.writeFile(`/${file}`, p.bytes, { parents: true });
        return `/${file}: ${p.start} s to ${p.end} s (about ${p.frames} frames)`;
      });
      return `Cut /${path} into ${parts.length} parts:\n${saved.join('\n')}`;
    }
    case 'media_compose': {
      const outputPath = normalizePath(need(input, 'output'));
      const format = edit_format(outputPath);
      const edit = await import('../media/edit');
      const num = (o: Record<string, unknown>, k: string) => (typeof o[k] === 'number' && Number.isFinite(o[k]) ? (o[k] as number) : undefined);
      const items = (k: string) => (Array.isArray(input[k]) ? (input[k] as unknown[]).filter((x): x is Record<string, unknown> => !!x && typeof x === 'object') : []);
      const file = (o: Record<string, unknown>) => {
        const p = normalizePath(String(o.path ?? ''));
        return { bytes: projectBytes(vfs, p), name: p };
      };
      const clipItems = items('clips');
      const isPreview = input.preview === true;
      if (!isPreview && vfs.exists('/.oaiy/reviews.json')) {
        const reviews = readReviews(vfs);
        for (const c of clipItems) {
          const p = normalizePath(String(c.path ?? ''));
          const rev = p ? reviewOf(vfs, reviews, p) : undefined;
          if (rev?.media === 'video' && rev.verdict === 'redo') {
            throw new Error(`/${p} failed video verification${rev.notes ? ` (${rev.notes})` : ''}: fix it with apply_lipsync or regenerate it at /${p}${rev.redos >= MAX_VIDEO_REDOS && !rev.flagged ? `, or take it as it is with review_video and accept: true` : ''}`);
          }
        }
      }
      const clips = clipItems.map((c) => ({
        ...file(c),
        id: typeof c.id === 'string' && c.id.trim() ? c.id.trim() : undefined,
        start: num(c, 'start'),
        end: num(c, 'end'),
        duration: num(c, 'duration'),
        holdStart: num(c, 'hold_start'),
        holdEnd: num(c, 'hold_end'),
        speed: num(c, 'speed'),
        reverse: c.reverse === true,
        crop: parseRectInput(c.crop),
        zoom: parseZoom(c.zoom),
        rotate: num(c, 'rotate'),
        flip: parseFlip(c.flip),
        adjust: parseImageAdjust(c.adjust),
        fit: c.fit === 'cover' ? ('cover' as const) : c.fit === 'contain' ? ('contain' as const) : undefined,
        background: typeof c.background === 'string' && c.background.trim() ? c.background.trim() : undefined,
        fadeIn: num(c, 'fade_in'),
        fadeOut: num(c, 'fade_out'),
        transition: parseTransition(c.transition),
        transitionDuration: num(c, 'transition_duration'),
        volume: num(c, 'volume'),
        mute: c.mute === true,
      }));
      const parseWin = (v: unknown): [number, number] | undefined => {
        if (!Array.isArray(v) || v.length < 2) return undefined;
        const a = Number(v[0]);
        const b = Number(v[1]);
        return Number.isFinite(a) && Number.isFinite(b) && b > a ? [Math.max(0, a), b] : undefined;
      };
      const audio = items('audio').map((a) => ({
        ...file(a),
        at: num(a, 'at'),
        atClip: typeof a.at_clip === 'number' ? a.at_clip : typeof a.at_clip === 'string' && a.at_clip.trim() ? a.at_clip.trim() : undefined,
        anchor: a.anchor === 'end' ? ('end' as const) : a.anchor === 'motion_peak' ? ('motion_peak' as const) : a.anchor === 'start' ? ('start' as const) : undefined,
        offset: num(a, 'offset'),
        peakWindow: parseWin(a.peak_window),
        alignPeak: a.align_peak === true,
        start: num(a, 'start'),
        end: num(a, 'end'),
        volume: num(a, 'volume'),
        muted: a.muted === true || a.mute === true,
        speed: num(a, 'speed'),
        reverse: a.reverse === true,
        pan: num(a, 'pan'),
        fadeIn: num(a, 'fade_in'),
        fadeOut: num(a, 'fade_out'),
        loop: a.loop === true,
        until: num(a, 'until'),
        duck: num(a, 'duck'),
      }));
      const overlays = items('overlays')
        .map((o) => parseComposeOverlay(vfs, o))
        .filter((o): o is NonNullable<typeof o> => o !== null);
      ctx.progress?.(isPreview ? 'rendering preview…' : 'composing…');
      const result = await edit.compose({
        clips,
        audio,
        overlays: overlays.length ? overlays : undefined,
        output: format,
        preview: isPreview,
        width: num(input, 'width'),
        height: num(input, 'height'),
        fps: num(input, 'fps'),
        fit: input.fit === 'cover' ? 'cover' : 'contain',
        background: typeof input.background === 'string' && input.background.trim() ? input.background.trim() : undefined,
        clipAudio: input.keep_clip_audio !== false,
        volume: num(input, 'volume'),
        fadeIn: num(input, 'fade_in'),
        fadeOut: num(input, 'fade_out'),
        duration: num(input, 'duration'),
      }, (m) => ctx.progress?.(m));
      vfs.writeFile(`/${outputPath}`, result.bytes, { parents: true });
      out.files.push(outputPath);
      return formatComposeSummary(outputPath, result, isPreview);
    }
    case 'edit_image':
    case 'inspect_video':
    case 'check_lipsync':
    case 'apply_lipsync':
    case 'video_project': {
      const text = await runVideoTool(call.name, input, {
        vfs,
        media: ctx.media,
        progress: ctx.progress,
        signal: ctx.signal,
        spoken: ctx.spoken,
        images: ctx.images,
        outFiles: out.files,
        outReview: out.review,
        outVideoReview: out.videoReview,
      });
      return text ?? '';
    }
    case 'present_file': {
      const path = normalizePath(need(input, 'path'));
      const stat = vfs.stat(`/${path}`);
      if (!stat) throw new Error(`/${path} does not exist`);
      if (stat.type !== 'file') throw new Error(`/${path} is a folder; present a file`);
      out.files.push(path);
      const caption = typeof input.caption === 'string' && input.caption.trim() ? ` (${input.caption.trim()})` : '';
      return `Shown to the user in the chat: /${path}, ${stat.size.toLocaleString()} bytes${caption}.`;
    }
    case 'softn_import': {
      const path = normalizePath(need(input, 'path'));
      const imported = importSoftn(vfs, vfs.readBytes(path), path.split('/').pop()!, typeof input.parent === 'string' ? normalizePath(input.parent) : '');
      if (imported.root) invalidateReadTree(ctx, imported.root);
      return `Unpacked /${path} into ${appLabel(imported.root)} (${imported.files} files).\n${describeApp(vfs, imported.root)}\nRun softn_check with app "${imported.root}" to see it in the preview.`;
    }
    case 'web_search':
      return webSearch(input, webContext(ctx));
    case 'browser': {
      const { text, picture, below } = await useBrowser(input, webContext(ctx));
      if (!picture) {
        if (ctx.webSight) ctx.webSight.now = false;
        return text;
      }
      const view = await viewImage(picture, 'image/jpeg', { maxSize: PICTURE_SIDE, square: true, ...(/\nThe refs drawn on it:/.test(text) ? {} : { ruler: 100 }), label: 'the browser' });
      out.images.push(view.image);
      ctx.webSight = { width: view.shownWidth, height: view.shownHeight, below, now: true };
      return text;
    }
    case 'web_fetch': {
      if (ctx.web?.()) {
        const text = await webFetch(input, webContext(ctx));
        return typeof input.max_chars === 'number' ? cut(text, Math.min(Math.max(1000, input.max_chars), OUTPUT_CHARS)) : text;
      }
      const host = new SandboxHost(vfs, ctx.gate, 'web_fetch', 60_000);
      host.signal = ctx.signal;
      const response = JSON.parse(await host.call('net.fetch', [JSON.stringify({ url: need(input, 'url') })])) as { status: number; url: string; headers: Record<string, string>; body: string; truncated: boolean };
      let body = response.body;
      if (/html/i.test(response.headers['content-type'] ?? '')) body = htmlToText(body);
      // When the caller explicitly requested `max_chars`, honor that inline cap; otherwise preserve up to OUTPUT_CHARS
      // so `maybeSpillOutput` writes the full text verbatim to `/.oaiy/spill/` with head+tail preview & read_file hint.
      const max = typeof input.max_chars === 'number' ? Math.min(Math.max(1000, input.max_chars), OUTPUT_CHARS) : OUTPUT_CHARS;
      return `HTTP ${response.status} ${response.url}\n\n${cut(body, max)}`;
    }
    default:
      throw new Error(`unknown tool \`${call.name}\``);
  }
}

/** What the web's tools work with here; there are none without a desktop to open it. */
function webContext(ctx: ToolContext): WebContext {
  const web = ctx.web?.();
  if (!web) throw new Error('the web is opened by OAIY Desktop, which is not connected to this page');
  return { web, gate: ctx.gate, session: ctx.webSession ?? 'page', signal: ctx.signal, images: ctx.images, sight: ctx.webSight };
}

function htmlToText(html: string): string {
  try {
    const doc = new DOMParser().parseFromString(html, 'text/html');
    doc.querySelectorAll('script,style,noscript,svg').forEach((n) => n.remove());
    return (doc.body?.innerText || doc.body?.textContent || '').replace(/\n{3,}/g, '\n\n').trim();
  } catch {
    return html.replace(/<script[\s\S]*?<\/script>|<style[\s\S]*?<\/style>/gi, '').replace(/<[^>]+>/g, ' ').replace(/\s+\n/g, '\n');
  }
}

function formatProblems(problems: PageReport['problems'], since?: number): string {
  if (!problems.length) return '';
  const errors = problems.filter((p) => p.level === 'error');
  const warnings = problems.filter((p) => p.level === 'warning');
  // (an error raised before this call, since the app last loaded: still the app's, a timer that failed and stopped)
  const earlier = (p: { at: number }) => (since !== undefined && p.at < since ? ' (raised earlier, since the app loaded: still unfixed)' : '');
  return [
    errors.length ? `Errors the app raised (from the running app; fix them first):\n${errors.slice(0, 8).map((p) => `- ${p.message}${earlier(p)}`).join('\n')}` : '',
    warnings.length ? `Warnings:\n${warnings.slice(0, 8).map((p) => `- ${p.message}`).join('\n')}` : '',
  ].filter(Boolean).join('\n');
}

/**
 * Check a SoftN app: the files (manifest, listed files, JSON, permissions,
 * logic syntax) and a real render in the live preview. Used by softn_check
 * and by the automatic check after the agent changes an app.
 */
/** The page a page tool means: the one named, the one the preview shows, or the only one there is. */
function pageTarget(ctx: ToolContext, asked: unknown, preferShown: boolean): { kind: 'page'; path: string } {
  const named = typeof asked === 'string' && asked.trim() ? asked : undefined;
  const shown = ctx.preview?.target;
  if (!named && preferShown && shown?.kind === 'page') return shown;
  const page = resolvePage(ctx.vfs, named);
  if (!page.ok) throw new Error(page.reason);
  return { kind: 'page', path: page.path };
}

function viewportText(info: ViewportInfo): string {
  const preset = Object.entries(VIEWPORTS).find(([, v]) => v.width === info.width && v.height === info.height)?.[0];
  return info.fit ? `the pane's size, ${info.width}×${info.height}` : `${preset ? `${preset} size, ` : ''}${info.width}×${info.height}`;
}

/** An inspect or interact report for the agent (an error when something went wrong). */
function pageReport(title: string, report: PageReport, note?: string | null): string {
  const lines = [title];
  if (report.done?.length) lines.push(`Done: ${report.done.join('; ')}`);
  if (note) lines.push(note);
  if (report.error) lines.push(`Could not: ${report.error}`);
  lines.push(formatProblems(report.problems, report.since) || 'Errors: none reported.');
  lines.push('The page now shows:', report.page || '(nothing)');
  const text = cut(lines.join('\n'));
  if (report.error || report.problems.some((p) => p.level === 'error')) throw new Error(text);
  return text;
}

/**
 * Said beside a render error of something null where the app's logic looks its elements up: browser code reaches the
 * page's plain HTML alone, and what SoftN draws (inside a component, a `{…}` value, `#if` or `#each`) it finds as null.
 * A 33B drew a cat on a bicycle as an SVG inside <Container> and <Stack>, moved its parts from a timer by
 * getElementById, and checked the app again and again on "Cannot read properties of null (reading 'setAttribute')".
 */
const ELEMENTS_HINT = 'Hint: the logic looks elements up (document.getElementById, querySelector), which finds the page\'s plain HTML only. What sits inside a SoftN component (<Container>, <Stack>, <Card>, …), a {…} value, #if or #each is drawn by SoftN and is not found: null. Keep what changes in state and bind it in the markup (transform={`rotate(${angle} 110 222)`} on the SVG element), changing the state in the timer or a <Loop>\'s @tick; or put the element in plain HTML outside the components.';

/**
 * Where a fault is that the sandbox reports at the line its function was called from: it names that line, and not what
 * is missing. Ajax was told of "undefined is not a function" at `render();`, and rewrote Object.keys.
 */
export function insideHint(vfs: Vfs, root: string, errors: string[]): string | null {
  for (const error of errors) {
    const at = /(?:^|[\s(])([\w./-]+\.(?:m?[jt]sx?|html?)):(\d+):\d+/.exec(error);
    if (!at || !/not a function|non-object|of (?:undefined|null)|is (?:undefined|null)|not iterable/.test(error)) continue;
    const path = `/${root ? `${root}/` : ''}${at[1].replace(/^\.?\//, '')}`;
    if (!vfs.exists(path)) continue;
    const lines = vfs.readText(path).split('\n');
    for (const [, name] of (lines[Number(at[2]) - 1] ?? '').matchAll(/(?<![.\w$])([A-Za-z_$][\w$]*)\s*\(/g)) {
      const own = lines.findIndex((line) => new RegExp(`\\bfunction\\s*\\*?\\s*${name.replace(/\$/g, '\\$')}\\s*\\(|\\b(?:const|let|var)\\s+${name.replace(/\$/g, '\\$')}\\s*=\\s*(?:async\\b|function\\b|\\(|[\\w$]+\\s*=>)`).test(line));
      if (own < 0 || own === Number(at[2]) - 1) continue;
      return `Hint: ${at[1]}:${at[2]} is where ${name}() is called; the fault is inside ${name}(), which begins at line ${own + 1}. ${/not a function/.test(error)
        ? 'Something is called there that does not exist: a method its value has not got, often because the value is a promise that was not awaited (await db.all(…), await fetch(…), await response.json()).'
        : 'Something there is null or undefined: often document.getElementById of an id the page does not have, or a value that is not there yet.'}`;
    }
  }
  return null;
}

/** Whether an app's logic looks elements up the way browser code does. */
function looksUpElements(vfs: Vfs, root: string): boolean {
  const decoder = new TextDecoder();
  return appFiles(vfs, root).some(([path, data]) => /\.(js|logic|html)$/.test(path) && /getElementById\(|querySelector(All)?\(/.test(decoder.decode(data)));
}

/** What the preview's bridge (scripts/softn-bridge/bot-bridge.js) says of an empty page. */
const PAGE_SHOWS_NOTHING = '(the page shows nothing)';

/** Whether the app in the preview shows no text, control or picture, now and again a moment later. */
async function showsNothing(ctx: ToolContext, root: string): Promise<boolean> {
  for (const wait of [0, 800]) {
    if (wait) await new Promise((resolve) => setTimeout(resolve, wait));
    ctx.signal?.throwIfAborted();
    const report = await ctx.preview!.inspect({ kind: 'app', root }, ctx.signal).catch(() => null);
    ctx.signal?.throwIfAborted();
    if (!report?.ok || report.page.trim() !== PAGE_SHOWS_NOTHING) return false;
  }
  return true;
}

/** Whether an app that saves shows, now that it has started again, what was typed into it before: a line for the model where it does not. */
async function forgets(ctx: ToolContext, root: string): Promise<string | null> {
  const use = ctx.appUse;
  const at = appLabel(root);
  if (!ctx.preview || !use?.kept(at).length || !appFiles(ctx.vfs, root).some(([path, data]) => data.byteLength < 300_000 && /\.(?:html?|m?[jt]sx?|vue)$/i.test(path) && /\blocalStorage\b/.test(ctx.vfs.readText(`/${root ? `${root}/` : ''}${path}`)))) return null;
  const now = async () => (await ctx.preview!.inspect({ kind: 'app', root }, ctx.signal).catch(() => null))?.page;
  let page = await now();
  // (one that reads what it saved in its own time is given some)
  if (page !== undefined && use.kept(at).some((value) => !page!.includes(value))) {
    await new Promise((resolve) => setTimeout(resolve, 600));
    page = await now();
  }
  return page === undefined ? null : use.startedAgain(at, page);
}

/** An error of an app, with the place it really happened in where the sandbox names another (webHabits.ts). */
export function faultsOf(vfs: Vfs, root: string): (message: string) => string {
  let own: Array<[string, string]> | null = null;
  return (message) => {
    own ??= !isWebApp(vfs, root) ? [] : appFiles(vfs, root).filter(([path, data]) => data.byteLength < 300_000 && /\.(?:m?[jt]sx?|html?)$/i.test(path) && !/^(?:server|backend|private)\/|(?:^|\/)(?:vendors?|node_modules)\/|\.min\.m?js$/i.test(path)).map(([path, data]) => [path, new TextDecoder().decode(data)]);
    return message + faultIsAt(message, own);
  };
}

export async function checkApp(ctx: ToolContext, root: string): Promise<{ ok: boolean; text: string; signature: string }> {
  const dbFindings = isWebApp(ctx.vfs, root)
    ? await validateAppDatabases(ctx.vfs, root, ctx.signal).catch((err) => {
        if (ctx.signal?.aborted) throw err;
        return [];
      })
    : [];
  const syntaxFindings = await logicSyntax(ctx.vfs, root, ctx.signal).catch((err) => {
    if (ctx.signal?.aborted) throw err;
    return [];
  });
  ctx.signal?.throwIfAborted();
  const findings = [...checkProject(ctx.vfs, root), ...dbFindings, ...syntaxFindings, ...(await checkEvents(ctx.vfs, root).catch(() => []))];
  const lines = [`App: ${appLabel(root)}`, `Files: ${formatFindings(findings)}`];
  const problems: string[] = findings.filter((f) => f.level === 'error').map((f) => `${f.file}: ${f.message}`);
  if (problems.length) {
    lines.push('Render: skipped until the file errors above are fixed.');
  } else if (!ctx.preview) {
    lines.push('Render: no live preview in this session.');
  } else {
    const result = await ctx.preview.check({ kind: 'app', root }, ctx.signal);
    problems.push(...result.errors);
    const at = faultsOf(ctx.vfs, root);
    lines.push(result.ok ? 'Render: the app loaded and rendered without reported errors (the user sees it in the preview).' : `Render errors:\n${result.errors.map((e) => `- ${at(e)}`).join('\n')}`);
    // (the frame kept the last version that started: what the page tools see is that one, not the files as they are now)
    // A page that shows nothing has "rendered without errors" too. One that loads something first is given a moment.
    if (result.ok && (await showsNothing(ctx, root))) lines.push('But the page has no text, control or picture on it. Unless it is meant to look like that, look for code that never ran (an event that does not come, an element it did not find) before you say the app works.');
    if (result.ok && !result.kept) {
      const forgot = await forgets(ctx, root);
      if (forgot) lines.push(forgot);
    }
    if (result.kept) lines.push('The preview still shows the last version that worked, because this one does not start: softn_inspect, softn_interact and preview_screenshot see that older version until the errors above are fixed.');
    if (!result.ok && !isWebApp(ctx.vfs, root) && result.errors.some((e) => /of null|is null|of undefined/.test(e)) && looksUpElements(ctx.vfs, root)) lines.push(ELEMENTS_HINT);
    const inside = result.ok ? null : insideHint(ctx.vfs, root, result.errors);
    if (inside) lines.push(inside);
    if (result.warnings?.length) lines.push(`Warnings while it loaded (often a handler or name the logic does not define):\n${[...new Set(result.warnings)].slice(0, 8).map((w) => `- ${w}`).join('\n')}`);
  }
  // The same errors again mean the fixes are not working.
  const signature = problems.map((p) => p.replace(/\d+/g, '#')).sort().join('|');
  return { ok: !problems.length, text: lines.join('\n'), signature };
}

/** The files a run changed, for its report: git's own bookkeeping in .git/ left out, long lists cut. */
function reportChanges(report: Record<string, unknown>, changes: { written: Set<string>; deleted: Set<string> }): void {
  const MAX = 100;
  const list = (paths: Set<string>): string[] => {
    const shown = [...paths].filter((p) => !p.split('/').includes('.git'));
    return shown.length > MAX ? [...shown.slice(0, MAX), `... and ${shown.length - MAX} more`] : shown;
  };
  const written = list(changes.written);
  const deleted = list(changes.deleted);
  if (written.length) report.files_written = written;
  if (deleted.length) report.files_deleted = deleted;
}

/** Where what a program deleted is kept until the request is done. */
const DELETED_DIR = '/.oaiy/deleted';

/**
 * Keep what a program deleted of the project's, and say where: told to run a script with its data file away and put it
 * back, a model ran `rm -f` on the file, and wrote one of made-up rows in its place.
 */
export function keepDeleted(ctx: Pick<ToolContext, 'vfs' | 'rawVfs' | 'disableSpill'>, report: Record<string, unknown>, changes: { gone: ReadonlyMap<string, Uint8Array> }): void {
  const vfs = ctx.rawVfs ?? ctx.vfs;
  if (ctx.disableSpill) return;
  let kept = 0;
  for (const [path, bytes] of changes.gone) {
    if (vfs.exists(`/${path}`)) continue;
    try {
      vfs.writeFile(`${DELETED_DIR}/${path}`, bytes, { parents: true });
      kept++;
    } catch {
      // (no room, or a project that is only read)
    }
  }
  if (kept) report.deleted_kept = `What was deleted is kept in ${DELETED_DIR} until you finish, under the same path. If the user still needs a file, put it back from there (cp): never write its contents from memory.`;
}

/** Let go of what was kept of deleted files: the request they were deleted in is done. */
export function forgetDeleted(vfs: Vfs): void {
  try {
    if (vfs.exists(DELETED_DIR)) vfs.remove(DELETED_DIR, true);
  } catch {
    // (a project that is only read)
  }
}

const DEFAULT_TOOL_TIMEOUT_MS: Record<string, number> = {
  web_fetch: 120_000,
  preview_screenshot: 90_000,
  softn_check: 90_000,
  softn_inspect: 90_000,
  softn_interact: 90_000,
  page_check: 90_000,
  page_inspect: 90_000,
  page_interact: 90_000,
  sqlite_schema: 90_000,
  sqlite_query: 90_000,
  sqlite_execute: 90_000,
};

export async function runTool(call: ToolCall, ctx: ToolContext): Promise<ToolResult> {
  if (call.parseError) return { id: call.id, name: call.name, content: `Error: the tool call's arguments could not be read: ${call.parseError}`, isError: true };
  const out: ToolOut = { images: [], files: [], check: null, review: [], videoReview: [] };
  const explicitTimeoutMs =
    typeof call.input.timeout_ms === 'number' && Number.isFinite(call.input.timeout_ms) && call.input.timeout_ms > 0
      ? Math.min(call.input.timeout_ms, MAX_TIMEOUT_S * 1000)
      : typeof call.input.timeout_secs === 'number' && Number.isFinite(call.input.timeout_secs) && call.input.timeout_secs > 0
        ? Math.min(call.input.timeout_secs * 1000 + 5_000, (MAX_TIMEOUT_S + 5) * 1000)
        : DEFAULT_TOOL_TIMEOUT_MS[call.name];
  try {
    const rawContent = explicitTimeoutMs
      ? await withToolTimeout(call.name, explicitTimeoutMs, ctx.signal, (scopedSignal) =>
          execute(call, { ...ctx, signal: scopedSignal }, out),
        )
      : await execute(call, ctx, out);
    let isError = false;
    if ((call.name === 'code_run' || call.name === 'sandbox_shell') && /"exit_code": (?!0\b)-?\d+/.test(rawContent)) isError = true;
    const spilled = maybeSpillOutput(ctx.rawVfs ?? ctx.vfs, call.name, call.id, rawContent, { allowWrite: !ctx.disableSpill });
    const result: ToolResult = { id: call.id, name: call.name, content: spilled.text, isError };
    if (spilled.spillPath) result.spillPath = spilled.spillPath;
    if (out.images.length) result.images = out.images;
    if (out.files.length) result.files = out.files;
    if (out.check) result.check = out.check;
    if (out.review.length) result.review = out.review;
    if (out.videoReview.length) result.videoReview = out.videoReview;
    return result;
  } catch (error) {
    if (ctx.signal?.aborted) throw error;
    const message = error instanceof VfsError || error instanceof Error ? error.message : String(error);
    return { id: call.id, name: call.name, content: message.startsWith('Error') ? message : `Error: ${message}`, isError: true };
  }
}
