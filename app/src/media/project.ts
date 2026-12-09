/**
 * Persistent structured JSON timeline (`project.json`) for scripted & edited videos.
 *
 * Stores scene/shot IDs, character/prop references, prompts, seeds, dialogue lines,
 * audio/SFX tracks (with clip-relative anchors for automatic resync when edits shift
 * timing), revision history, and a configurable per-scene revision budget so the agent
 * can surgically revise individual scenes in follow-up turns without starting over.
 */
import type { Vfs } from '../vfs/vfs';
import type { LipSyncVerdict } from './analyze';
import type { FlipMode, ImageAdjust, RectInput, TextAnimation, TextPosition } from './imageEdit';

export type ProjectTransition =
  | 'cut'
  | 'crossfade'
  | 'fade_black'
  | 'fade_white'
  | 'wipe_left'
  | 'wipe_right'
  | 'slide_left'
  | 'slide_right'
  | 'zoom_in';

export interface ProjectZoom {
  start?: number;
  end?: number;
  fromX?: number;
  fromY?: number;
  toX?: number;
  toY?: number;
}

export interface ProjectOverlay {
  id: string;
  kind: 'text' | 'image';
  /** Absolute timeline start time (used when `atClip` is omitted). */
  start?: number;
  /** Absolute timeline end time. */
  end?: number;
  /** Duration in seconds (when `end` is omitted; if anchored via `atClip` with neither, spans the clip). */
  duration?: number;
  /** Anchor overlay to a scene's `id`, shot number, path substring, or 0-based index. */
  atClip?: string | number;
  anchor?: 'start' | 'end';
  offset?: number;
  fadeIn?: number;
  fadeOut?: number;
  opacity?: number;
  disabled?: boolean;
  /** Text overlay fields (`kind: 'text'`). */
  text?: string;
  position?: TextPosition;
  x?: number;
  y?: number;
  normalized?: boolean;
  size?: number;
  font?: string;
  bold?: boolean;
  italic?: boolean;
  color?: string;
  strokeColor?: string;
  strokeWidth?: number;
  background?: string;
  padding?: number;
  radius?: number;
  align?: 'left' | 'center' | 'right';
  maxWidth?: number;
  shadow?: boolean;
  animation?: TextAnimation;
  /** Image/logo/PiP overlay fields (`kind: 'image'`). */
  imagePath?: string;
  width?: number;
  height?: number;
  rotate?: number;
  flip?: FlipMode;
  layerAnchor?: 'top_left' | 'center' | 'top_right' | 'bottom_left' | 'bottom_right';
}

export const PROJECT_SCHEMA = 'oaiy-video-project/v1';
export const DEFAULT_REVISION_BUDGET = 3;
export const MAX_REVISION_BUDGET = 5;

export interface ProjectCharacter {
  id: string;
  name: string;
  look?: string;
  voice?: string;
  voiceDescription?: string;
  referenceImage?: string;
}

export interface ProjectProp {
  id: string;
  name: string;
  look?: string;
  referenceImage?: string;
}

export interface ProjectDialogue {
  speaker?: string;
  voice?: string;
  text: string;
  audioPath?: string;
  duration?: number;
}

export interface SceneRevision {
  at: string;
  clipPath?: string;
  prompt?: string;
  seed?: number;
  model?: string;
  verdict?: string;
  notes?: string;
}

export interface ProjectScene {
  id: string;
  shot?: string;
  scene?: number;
  kind?: 'video' | 'image';
  joins?: 'cut' | 'continuous';
  /** Video clip or still image path (relative to VFS root, no leading slash). */
  clipPath?: string;
  /** Upfront storyboard concept image(s) mapping this shot's opening/ending stage (never animated directly). */
  storyboardImage?: string;
  endStoryboardImage?: string;
  startImage?: string;
  endImage?: string;
  prompt?: string;
  model?: string;
  seed?: number;
  /** Target or measured duration in seconds. */
  seconds?: number;
  /** Native audio toggle (`false` for silent clip). */
  audio?: boolean;
  /** Leading silence offset before dialogue begins, seconds. */
  audioOffset?: number;
  soundtrackMode?: 'frozen' | 'inpaint' | 'guide';
  dialogue?: ProjectDialogue;
  soundNotes?: string;
  /** Timeline edit parameters applied during render/preview. */
  disabled?: boolean;
  trimStart?: number;
  trimEnd?: number;
  holdStart?: number;
  holdEnd?: number;
  speed?: number;
  reverse?: boolean;
  crop?: RectInput;
  zoom?: ProjectZoom;
  rotate?: number;
  flip?: FlipMode;
  adjust?: ImageAdjust;
  fit?: 'contain' | 'cover';
  background?: string;
  fadeIn?: number;
  fadeOut?: number;
  volume?: number;
  mute?: boolean;
  transition?: ProjectTransition;
  transitionDuration?: number;
  status: 'pending' | 'generated' | 'pass' | 'redo' | 'accepted';
  revisions: number;
  notes?: string;
  lastCheck?: {
    lipsync?: LipSyncVerdict;
    lipsyncScore?: number;
    lagSeconds?: number;
    truncatedEnd?: boolean;
    motionPeaks?: number[];
    issues?: string[];
  };
  history?: SceneRevision[];
}

export interface ProjectAudioTrack {
  id: string;
  kind: 'dialogue' | 'music' | 'sfx' | 'ambience';
  path: string;
  /** Absolute timeline start time (used when `atClip` is omitted). */
  at?: number;
  /** Anchor this track to a scene's `id`, shot number, path substring, or 0-based clip index. */
  atClip?: string | number;
  /** Which point of `atClip` to anchor to (default `'start'`). */
  anchor?: 'start' | 'end' | 'motion_peak';
  /** Offset in seconds relative to the anchor (can be negative, e.g. `-0.3`). */
  offset?: number;
  /** Optional `[from, to]` seconds inside `atClip` restricting `motion_peak` search. */
  peakWindow?: [number, number];
  /** Align the SFX file's loudest transient onset to the anchor rather than sample 0. */
  alignPeak?: boolean;
  /** Source audio slice trim. */
  start?: number;
  end?: number;
  volume?: number;
  muted?: boolean;
  speed?: number;
  reverse?: boolean;
  /** Stereo pan from `-1` (left) to `+1` (right). */
  pan?: number;
  fadeIn?: number;
  fadeOut?: number;
  loop?: boolean;
  until?: number;
  duck?: number;
}

export interface VideoProject {
  schema: typeof PROJECT_SCHEMA;
  title: string;
  premise?: string;
  style?: string;
  fps: number;
  width?: number;
  height?: number;
  fit?: 'contain' | 'cover';
  background?: string;
  keepClipAudio?: boolean;
  masterVolume?: number;
  revisionBudget: number;
  outputPath: string;
  previewPath: string;
  scriptPath?: string;
  characters: ProjectCharacter[];
  props: ProjectProp[];
  scenes: ProjectScene[];
  audioTracks: ProjectAudioTrack[];
  overlays: ProjectOverlay[];
  updatedAt: string;
}

const cleanPath = (p: string) => p.replace(/\\/g, '/').replace(/^\/+/, '').replace(/\/+$/, '');
const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'item';
const round = (n: number, d = 2) => Math.round(n * 10 ** d) / 10 ** d;

export function resolveProjectPath(raw: string): string {
  const p = cleanPath(raw);
  return /\.json$/i.test(p) ? p : `${p}/project.json`;
}

export function projectDirOf(projectPath: string): string {
  const p = resolveProjectPath(projectPath);
  const slash = p.lastIndexOf('/');
  return slash >= 0 ? p.slice(0, slash) : '';
}

/** Find the nearest `project.json` for any file inside a video project folder. */
export function findNearestProject(vfs: Vfs, filePath: string): string | null {
  const parts = cleanPath(filePath).split('/').slice(0, -1);
  for (let n = parts.length; n >= 0; n--) {
    const dir = parts.slice(0, n).join('/');
    const candidate = dir ? `${dir}/project.json` : 'project.json';
    if (vfs.exists(`/${candidate}`)) return candidate;
  }
  return null;
}

export function readVideoProject(vfs: Vfs, pathOrDir: string): VideoProject | null {
  const p = resolveProjectPath(pathOrDir);
  if (!vfs.exists(`/${p}`)) return null;
  try {
    const parsed = JSON.parse(vfs.readText(`/${p}`)) as Partial<VideoProject>;
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.scenes)) return null;
    const dir = projectDirOf(p);
    return {
      schema: PROJECT_SCHEMA,
      title: String(parsed.title || 'Untitled Video'),
      premise: parsed.premise,
      style: parsed.style,
      fps: typeof parsed.fps === 'number' && parsed.fps > 0 ? parsed.fps : 24,
      width: typeof parsed.width === 'number' ? parsed.width : undefined,
      height: typeof parsed.height === 'number' ? parsed.height : undefined,
      fit: parsed.fit === 'cover' ? 'cover' : 'contain',
      background: typeof parsed.background === 'string' && parsed.background.trim() ? parsed.background.trim() : undefined,
      keepClipAudio: parsed.keepClipAudio !== false,
      masterVolume: typeof parsed.masterVolume === 'number' ? parsed.masterVolume : undefined,
      revisionBudget: clampBudget(parsed.revisionBudget),
      outputPath: parsed.outputPath ? cleanPath(parsed.outputPath) : (dir ? `${dir}/final.mp4` : 'final.mp4'),
      previewPath: parsed.previewPath ? cleanPath(parsed.previewPath) : (dir ? `${dir}/preview.mp4` : 'preview.mp4'),
      scriptPath: parsed.scriptPath ? cleanPath(parsed.scriptPath) : undefined,
      characters: Array.isArray(parsed.characters) ? parsed.characters : [],
      props: Array.isArray(parsed.props) ? parsed.props : [],
      scenes: parsed.scenes.map((s, i) => ({
        ...s,
        id: String(s.id || `shot${s.shot ?? i + 1}`),
        status: s.status ?? (s.clipPath ? 'generated' : 'pending'),
        revisions: typeof s.revisions === 'number' && s.revisions >= 0 ? s.revisions : 0,
      })),
      audioTracks: Array.isArray(parsed.audioTracks) ? parsed.audioTracks : [],
      overlays: Array.isArray(parsed.overlays) ? parsed.overlays : [],
      updatedAt: String(parsed.updatedAt || new Date().toISOString()),
    };
  } catch {
    return null;
  }
}

export function writeVideoProject(vfs: Vfs, pathOrDir: string, project: VideoProject): string {
  const p = resolveProjectPath(pathOrDir);
  project.schema = PROJECT_SCHEMA;
  project.revisionBudget = clampBudget(project.revisionBudget);
  project.updatedAt = new Date().toISOString();
  vfs.writeFile(`/${p}`, `${JSON.stringify(project, null, 2)}\n`, { parents: true });
  return p;
}

export function clampBudget(n: unknown): number {
  if (typeof n !== 'number' || !Number.isFinite(n)) return DEFAULT_REVISION_BUDGET;
  return Math.max(1, Math.min(MAX_REVISION_BUDGET, Math.round(n)));
}

/** Create a new empty or populated project structure (optionally importing `script.md`). */
export function createVideoProject(opts: {
  dir: string;
  title?: string;
  premise?: string;
  style?: string;
  fps?: number;
  width?: number;
  height?: number;
  revisionBudget?: number;
  outputPath?: string;
  previewPath?: string;
  scriptPath?: string;
  scriptMarkdown?: string;
  characters?: ProjectCharacter[];
  props?: ProjectProp[];
  scenes?: ProjectScene[];
  audioTracks?: ProjectAudioTrack[];
  overlays?: ProjectOverlay[];
}): VideoProject {
  const dir = cleanPath(opts.dir);
  const parsed = opts.scriptMarkdown ? parseScriptMarkdown(opts.scriptMarkdown, dir) : null;
  return {
    schema: PROJECT_SCHEMA,
    title: opts.title?.trim() || parsed?.title || (dir.split('/').pop() || 'Untitled Video'),
    premise: opts.premise?.trim() || parsed?.premise,
    style: opts.style?.trim() || parsed?.style,
    fps: opts.fps && opts.fps > 0 ? Math.round(opts.fps) : 24,
    width: opts.width,
    height: opts.height,
    fit: 'contain',
    keepClipAudio: true,
    revisionBudget: clampBudget(opts.revisionBudget),
    outputPath: opts.outputPath ? cleanPath(opts.outputPath) : (dir ? `${dir}/final.mp4` : 'final.mp4'),
    previewPath: opts.previewPath ? cleanPath(opts.previewPath) : (dir ? `${dir}/preview.mp4` : 'preview.mp4'),
    scriptPath: opts.scriptPath ? cleanPath(opts.scriptPath) : undefined,
    characters: opts.characters?.length ? opts.characters : (parsed?.characters ?? []),
    props: opts.props?.length ? opts.props : [],
    scenes: opts.scenes?.length ? opts.scenes : (parsed?.scenes ?? []),
    audioTracks: opts.audioTracks ?? [],
    overlays: opts.overlays ?? [],
    updatedAt: new Date().toISOString(),
  };
}

const META_LABELS = new Set([
  'look', 'appearance', 'voice', 'voice name', 'voice description', 'from', 'style',
  'role', 'goal', 'wants', 'personality', 'clothes', 'outfit', 'age', 'build', 'hair',
  'props', 'note', 'notes', 'background', 'total', 'none', 'n/a', 'description', 'ref', 'reference',
]);

const OFFSCREEN_ROLES = /\b(off[- ]?screen|narrator|voice[- ]?over|announcer)\b/i;
const IMAGE_EXT_RE = /\.(png|jpe?g|webp)$/i;
const SKIP_REF_FILE_RE = /(?:^|\/)(?:storyboard\/|shot[-_]?\d|scene[-_]?\d+[-_]?(?:bg|background|shot)|bg[-_\d.]|background|title[-_]?card|end[-_]?card|credits|sheet\.png$|frame-\d+\.png$|release\.png$|.*[-_](?:concept|storyboard|last)\.(?:png|jpe?g|webp)$)/i;
const SHOT_FRAME_FILE_RE = /(?:^|\/)(?:shot|scene[-_]?\d+[-_]?shot|scene)[-_]?\w+(?:[-_](?:start|frame|key|opening))?\.png$/i;
const TITLE_STOP = new Set(['mr', 'mrs', 'ms', 'miss', 'dr', 'prof', 'sir', 'lady', 'the', 'a', 'an', 'old', 'young', 'little', 'big', 'captain', 'officer', 'agent', 'detective', 'doctor', 'professor']);

/** Extract distinct searchable tokens (e.g. `"Dr. Sue Chen"` -> `["dr. sue chen", "sue", "chen"]`) for a character name. */
function nameTokens(name: string): string[] {
  const clean = name.replace(/[*_`"'()[\]]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!clean) return [];
  const out = new Set<string>([clean.toLowerCase()]);
  for (const raw of clean.split(/[\s-]+/)) {
    const t = raw.replace(/[^a-z0-9]/gi, '').toLowerCase();
    if (t.length >= 2 && !TITLE_STOP.has(t)) out.add(t);
  }
  return [...out];
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const FIXTURE_GROUPS: readonly (readonly string[])[] = [
  ['fridge', 'refrigerator', 'icebox'],
  ['tv', 'television'],
  ['sofa', 'couch'],
  ['oven', 'stove', 'range'],
  ['microwave'],
  ['toaster'],
  ['vending machine'],
  ['coffee maker', 'coffee machine', 'espresso machine'],
  ['washing machine', 'washer'],
  ['dryer'],
  ['dishwasher'],
  ['lamp', 'floor lamp', 'desk lamp'],
  ['mirror'],
  ['clock', 'grandfather clock'],
  ['bookshelf', 'bookcase'],
  ['armchair', 'recliner'],
  ['robot'],
  ['computer', 'monitor'],
  ['arcade machine', 'arcade cabinet', 'jukebox'],
  ['mailbox'],
  ['bathtub', 'toilet'],
  ['car', 'sedan', 'truck', 'van', 'automobile'],
  ['potted plant', 'houseplant'],
  ['aquarium', 'fish tank'],
];

/** True when `haystack` mentions `term` without an immediate negation ("no fridge", "without the fridge", "empty space for the fridge"). */
function textMentionsUnnegated(haystack: string, term: string): boolean {
  const re = new RegExp(`\\b${escapeRe(term)}\\b`, 'gi');
  let m: RegExpExecArray | null;
  while ((m = re.exec(haystack)) !== null) {
    const before = haystack.slice(Math.max(0, m.index - 44), m.index);
    const negated = /\b(?:no|not|without|sans|minus|omitting|excluding|empty\s+(?:spot|space|corner|alcove|gap|wall|area)\s+(?:for|where)(?:\s+the)?|space\s+for|spot\s+for|where\s+the)\s+(?:a|an|the|any|visible)?\s*$/i.test(before);
    if (!negated) return true;
  }
  return false;
}

/**
 * Terms that identify a character as a room/set fixture (e.g. a character named "Fridge", or "Chilly (talking fridge)").
 * Human characters like "Gary: fifties, red chef jacket" return only their name tokens (never ordinary furniture).
 */
function characterFixtureTerms(char: ProjectCharacter): { nameTerms: string[]; fixtureTerms: string[] } {
  const nameTerms = nameTokens(char.name);
  const fixtureSet = new Set<string>();
  const nameLow = char.name.toLowerCase();
  const look = (char.look ?? '').toLowerCase();
  const parenthetical = /^\(([^)]+)\)/.exec(look)?.[1] ?? '';
  // Identity phrases in `look` that indicate the character *is* the object itself (not merely standing near one).
  const identityChunk = [nameLow, parenthetical, look.split(/[.;\n]/)[0] ?? ''].join(' | ');
  for (const group of FIXTURE_GROUPS) {
    const inNameOrParen = group.some((t) => new RegExp(`\\b${escapeRe(t)}\\b`, 'i').test(`${nameLow} ${parenthetical}`));
    const isObjectLook =
      !inNameOrParen &&
      group.some((t) =>
        new RegExp(
          `(?:^|\\|\\s*|\\b(?:is\\s+a|is\\s+an|sentient|talking|living|anthropomorphic|animated|speaking|cartoon|retro|vintage|smart|haunted|magical|grumpy|cheerful|friendly)\\b[^.,;|]{0,28})\\b${escapeRe(t)}\\b`,
          'i',
        ).test(identityChunk),
      );
    if (inNameOrParen || isObjectLook) {
      for (const alias of group) fixtureSet.add(alias);
    }
  }
  return { nameTerms, fixtureTerms: [...fixtureSet] };
}

function textMentionsCharacter(haystack: string, name: string): boolean {
  const low = haystack.toLowerCase();
  for (const tok of nameTokens(name)) {
    if (new RegExp(`\\b${escapeRe(tok)}\\b`, 'i').test(low)) return true;
  }
  return false;
}

function fileMatchesCharacter(filePath: string, name: string): boolean {
  const base = cleanPath(filePath).split('/').pop()?.replace(IMAGE_EXT_RE, '').toLowerCase() ?? '';
  if (!base) return false;
  const parts = base.split(/[^a-z0-9]+/).filter(Boolean);
  const fullSlug = slug(name);
  if (base === fullSlug || base.startsWith(`${fullSlug}-`) || base.startsWith(`${fullSlug}_`) || base.endsWith(`-${fullSlug}`) || base.endsWith(`_${fullSlug}`)) {
    return true;
  }
  for (const tok of nameTokens(name)) {
    if (tok.includes(' ')) continue;
    if (parts.includes(tok)) return true;
  }
  return false;
}

/** Parse character entries from a `## Characters` markdown block (`### NAME`, `- **Name**:`, or `Name: desc`). */
export function parseScriptCharacters(charBlock: string): ProjectCharacter[] {
  const characters: ProjectCharacter[] = [];
  const seen = new Set<string>();
  const add = (rawName: string, look?: string, voice?: string, voiceDescription?: string) => {
    const name = rawName.replace(/[*_`]/g, '').replace(/\s*\([^)]*\)\s*$/, '').replace(/[:\-–—]+$/, '').trim();
    if (!name || name.length > 48) return;
    if (META_LABELS.has(name.toLowerCase())) return;
    if (/^none\b/i.test(name)) return;
    const id = slug(name);
    if (!id || seen.has(id)) return;
    seen.add(id);
    characters.push({ id, name, look, voice: voice || name, voiceDescription });
  };

  // Style 1: `### DAVE (the candidate)` subsections
  if (/^###\s+/m.test(charBlock)) {
    const sub = charBlock.split(/\r?\n(?=###\s+)/);
    for (const part of sub) {
      const m = /^###\s+([^\n]+)/.exec(part.trim());
      if (!m) continue;
      if (OFFSCREEN_ROLES.test(m[1]!) && !/\*\*Look\*\*/i.test(part)) continue;
      const paren = /\(([^)]+)\)\s*$/.exec(m[1]!.replace(/[*_`]/g, '').trim())?.[1]?.trim();
      const rawLook = /\*\*Look\*\*:\s*([^\n]+)/i.exec(part)?.[1]?.trim();
      const look = paren && rawLook && !rawLook.toLowerCase().includes(paren.toLowerCase())
        ? `(${paren}) ${rawLook}`
        : (rawLook ?? (paren ? `(${paren})` : undefined));
      const voice = /\*\*Voice name\*\*:\s*([^\n]+)/i.exec(part)?.[1]?.trim();
      const voiceDescription = /\*\*Voice\*\*:\s*([^\n]+)/i.exec(part)?.[1]?.trim();
      add(m[1]!, look, voice, voiceDescription);
    }
    if (characters.length) return characters;
  }

  // Style 2 & 3: `- **Dave** (candidate): late 30s...` or `Gary: fifties, grey stubble...`
  for (const rawLine of charBlock.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    // Skip indented sub-bullets of metadata under a parent bullet.
    if (/^\s{2,}[-*]/.test(rawLine)) continue;
    const bm = /^[-*•]\s+\*\*([^*:\n]+?)\*\*\s*(?:\(([^)]*)\))?\s*[:\-–—]?\s*(.*)$/.exec(line)
      ?? /^[-*•]\s+([A-Z][A-Za-z0-9 .'-]{1,36}?)\s*(?:\(([^)]*)\))?\s*:\s*(.+)$/.exec(line)
      ?? /^([A-Z][A-Za-z0-9 .'-]{1,36}?)\s*(?:\(([^)]*)\))?\s*:\s*(.+)$/.exec(line);
    if (!bm) continue;
    const [, rawName, paren, rest] = bm;
    if (OFFSCREEN_ROLES.test(`${rawName} ${paren ?? ''}`) && !/wears|hair|face|eyes|suit|shirt|jacket|dress|build/i.test(rest ?? '')) {
      continue;
    }
    const voice = /\bvoice(?:\s+name)?:\s*([^.;,\n]+)/i.exec(rest ?? '')?.[1]?.trim();
    const trimmedRest = rest?.trim() || '';
    const trimmedParen = paren?.trim() || '';
    const look = trimmedParen
      ? (trimmedRest ? `(${trimmedParen}) ${trimmedRest}` : `(${trimmedParen})`)
      : (trimmedRest || undefined);
    add(rawName!, look, voice);
  }
  return characters;
}

/** Parse a `Dialogue:` value from `script.md` into structured speaker, voice and spoken text (or `undefined` for `none`/silent). */
export function parseDialogueLine(raw: string | undefined, characters?: readonly ProjectCharacter[]): ProjectDialogue | undefined {
  if (!raw) return undefined;
  const cleaned = raw.trim().replace(/^[\s\-–—]+$/, '').trim();
  if (!cleaned) return undefined;
  if (/^(?:\*\*)?(?:none|n\/a|silent|no\s+dialogue|no\s+speech|off)(?:\*\*)?(?:\b|$|\s*\()/i.test(cleaned)) {
    return undefined;
  }
  const resolveVoice = (speaker: string | undefined, explicitVoice: string | undefined): string | undefined => {
    const cleanExplicit = explicitVoice?.replace(/[*_`"'()]/g, '').trim();
    if (cleanExplicit) return cleanExplicit;
    if (!speaker) return undefined;
    const match = characters?.find((c) => c.name.toLowerCase() === speaker.toLowerCase() || nameTokens(c.name).includes(speaker.toLowerCase()));
    return match?.voice?.trim() || match?.name || speaker;
  };
  const stripMd = (s: string) => s.replace(/[*_`]/g, '').trim();

  // Pattern 1: `[**]SPEAKER[**] [(voice: X | notes)] [says][:|-|—] "spoken line"` (or curly quotes)
  const quoted = /^(?:\*{1,2}|_{1,2})?([A-Za-z0-9 .'_/-]+?)(?:\*{1,2}|_{1,2})?(?:\s*\(([^)]+)\))?(?:\s+says)?\s*(?:[:—–-]|\s+says)\s*["“](.+?)["”]\s*(?:\(([^)]+)\))?/i.exec(cleaned);
  if (quoted) {
    const speaker = stripMd(quoted[1]!);
    const paren = `${quoted[2] ?? ''} ${quoted[4] ?? ''}`;
    const explicitVoice = /\bvoice(?:\s+name)?\s*[:=]\s*([^;,)]+)/i.exec(paren)?.[1];
    const text = quoted[3]!.trim();
    if (text && !/^none$/i.test(text)) {
      return {
        speaker: speaker || undefined,
        voice: resolveVoice(speaker || undefined, explicitVoice),
        text,
      };
    }
  }

  // Pattern 2: `"spoken line" — SPEAKER (voice: X)` or `"spoken line" (SPEAKER, voice: X)` or bare `"spoken line"`
  const quoteFirst = /^["“](.+?)["”]\s*(?:[-—–]\s*([A-Za-z0-9 .'_/*-]+?)(?:\s*\(([^)]+)\))?|\(([^)]+)\))?\s*$/i.exec(cleaned);
  if (quoteFirst) {
    const text = quoteFirst[1]!.trim();
    const afterDash = quoteFirst[2] ? stripMd(quoteFirst[2]) : undefined;
    const paren = quoteFirst[3] ?? quoteFirst[4] ?? '';
    const explicitVoice = /\bvoice(?:\s+name)?\s*[:=]\s*([^;,)]+)/i.exec(paren)?.[1];
    const speakerFromParen = !afterDash && paren
      ? stripMd(paren.replace(/\bvoice(?:\s+name)?\s*[:=]\s*[^;,)]+/i, '').replace(/^[,;\s]+|[,;\s]+$/g, '')) || undefined
      : undefined;
    const speaker = afterDash || speakerFromParen;
    if (text && !/^none$/i.test(text)) {
      return {
        ...(speaker ? { speaker } : {}),
        ...(speaker || explicitVoice ? { voice: resolveVoice(speaker, explicitVoice) } : {}),
        text,
      };
    }
  }

  // Pattern 3: Unquoted `SPEAKER (voice: X): Spoken words without quotes`
  const unquoted = /^(?:\*{1,2}|_{1,2})?([A-Za-z0-9 .'_/-]{1,36}?)(?:\*{1,2}|_{1,2})?(?:\s*\(([^)]+)\))?(?:\s+says)?\s*:\s*(.+)$/i.exec(cleaned);
  if (unquoted) {
    const speaker = stripMd(unquoted[1]!);
    const paren = unquoted[2] ?? '';
    const explicitVoice = /\bvoice(?:\s+name)?\s*[:=]\s*([^;,)]+)/i.exec(paren)?.[1];
    const text = unquoted[3]!.trim().replace(/^["“]|["”]$/g, '').trim();
    if (text && !/^(?:none|n\/a|silent)\b/i.test(text)) {
      return {
        speaker: speaker || undefined,
        voice: resolveVoice(speaker || undefined, explicitVoice),
        text,
      };
    }
  }

  // Fallback: any quoted line inside the field
  const anyQuote = /["“](.+?)["”]/.exec(cleaned);
  if (anyQuote && anyQuote[1]!.trim()) {
    const explicitVoice = /\bvoice(?:\s+name)?\s*[:=]\s*([^;,)]+)/i.exec(cleaned)?.[1];
    return {
      ...(explicitVoice ? { voice: explicitVoice.trim() } : {}),
      text: anyQuote[1]!.trim(),
    };
  }
  return undefined;
}

/** Parse OAIY's standard `script.md` headings (`## Premise`, `## Style`, `## Characters`, `### Shot N`) into structured scenes. */
export function parseScriptMarkdown(
  md: string,
  dir: string,
): { title?: string; premise?: string; style?: string; characters: ProjectCharacter[]; scenes: ProjectScene[] } {
  const lines = md.split(/\r?\n/);
  const h1 = lines.find((l) => /^#\s+/.test(l))?.replace(/^#\s+/, '').trim();
  const blockOf = (re: RegExp): string | undefined => {
    const start = lines.findIndex((l) => /^##\s+/.test(l) && re.test(l.replace(/^##\s+/, '')));
    if (start < 0) return undefined;
    let end = start + 1;
    while (end < lines.length && !/^##\s+/.test(lines[end]!)) end++;
    return lines.slice(start + 1, end).join('\n').trim() || undefined;
  };
  const premise = blockOf(/^Premise\b/i);
  const styleBlock = blockOf(/^Style\b/i);
  const styleLine = styleBlock?.split(/\r?\n/).find((l) => /^\**Style\**:/i.test(l.trim()))?.replace(/^\**Style\**:\s*/i, '').trim() ?? styleBlock;

  const charBlock = blockOf(/^Characters\b/i);
  const characters: ProjectCharacter[] = charBlock ? parseScriptCharacters(charBlock) : [];

  const scenes: ProjectScene[] = [];
  for (let i = 0; i < lines.length; i++) {
    const hm = /^###\s+Shot\s+(\w+)\s*(?:\(([^)]*)\))?/i.exec(lines[i]!);
    if (!hm) continue;
    const shot = hm[1]!;
    const meta = hm[2] ?? '';
    const sceneNum = /scene\s+(\d+)/i.exec(meta)?.[1];
    const secStr = /(\d+(?:\.\d+)?)\s*s\b/i.exec(meta)?.[1];
    let end = i + 1;
    while (end < lines.length && !/^#{2,3}\s+/.test(lines[end]!)) end++;
    const body = lines.slice(i + 1, end).join('\n');
    const field = (label: string) =>
      new RegExp(`^\\s*(?:[-*•]\\s+)?(?:\\*{1,2}|_{1,2})?${label}(?:\\*{1,2}|_{1,2})?:\\s*(?:\\*{1,2}|_{1,2})?\\s*(.+)$`, 'im')
        .exec(body)?.[1]?.trim();
    const joinsRaw = field('Joins') ?? '';
    const joins: 'cut' | 'continuous' = /continuous/i.test(joinsRaw) ? 'continuous' : 'cut';
    const endFrameRaw = field('End frame');
    const hasEndFrame = Boolean(endFrameRaw && !/^(?:none|n\/a|optional|skip)\b/i.test(endFrameRaw.replace(/[*_`]/g, '').trim()));
    const videoPrompt = field('Video');
    const dlgRaw = field('Dialogue');
    const dialogue = parseDialogueLine(dlgRaw, characters);
    const soundNotes = field('Sound');
    const prefix = dir ? `${dir}/` : '';
    scenes.push({
      id: `shot${shot}`,
      shot,
      scene: sceneNum ? Number(sceneNum) : 1,
      kind: 'video',
      joins,
      clipPath: `${prefix}clips/shot${shot}.mp4`,
      startImage: `${prefix}frames/shot${shot}-start.png`,
      ...(hasEndFrame ? { endImage: `${prefix}frames/shot${shot}-end.png` } : {}),
      prompt: videoPrompt,
      seconds: secStr ? Number(secStr) : 5,
      audio: dialogue ? true : (/audio:\s*false/i.test(soundNotes ?? '') ? false : true),
      dialogue,
      soundNotes,
      trimStart: joins === 'continuous' ? 0.04 : undefined,
      status: 'pending',
      revisions: 0,
    });
    i = end - 1;
  }
  return { title: h1, premise, style: styleLine, characters, scenes };
}

/** Find a scene by exact `id`, `shot` number, clip path/basename, or 0-based index. */
export function findSceneIndex(project: VideoProject, key: string | number): number {
  if (typeof key === 'number' && Number.isInteger(key)) {
    return key >= 0 && key < project.scenes.length ? key : -1;
  }
  const raw = String(key).trim();
  if (!raw) return -1;
  const low = raw.toLowerCase();
  const byId = project.scenes.findIndex((s) => s.id.toLowerCase() === low || (s.shot && s.shot.toLowerCase() === low));
  if (byId >= 0) return byId;
  const stripped = low.replace(/^shot[-_\s]*/, '');
  const byShot = project.scenes.findIndex((s) => s.shot?.toLowerCase() === stripped);
  if (byShot >= 0) return byShot;
  const norm = cleanPath(raw).toLowerCase();
  const byPath = project.scenes.findIndex((s) => s.clipPath && (cleanPath(s.clipPath).toLowerCase() === norm || cleanPath(s.clipPath).toLowerCase().endsWith(`/${norm}`) || cleanPath(s.clipPath).toLowerCase().includes(norm)));
  if (byPath >= 0) return byPath;
  if (/^\d+$/.test(raw)) {
    const idx = Number(raw);
    if (idx >= 0 && idx < project.scenes.length) return idx;
  }
  return -1;
}

/** Effective rendered length of one scene on the timeline (`0` when disabled). */
export function sceneRenderedDuration(s: ProjectScene): number {
  if (s.disabled) return 0;
  const base = Math.max(0.1, s.seconds ?? (s.kind === 'image' ? 3 : 5));
  const speed = typeof s.speed === 'number' && Number.isFinite(s.speed) && s.speed > 0 ? Math.max(0.25, Math.min(4, s.speed)) : 1;
  const trimmed = s.kind === 'image'
    ? base
    : Math.max(0.05, Math.min(s.trimEnd ?? base, base) - Math.max(0, s.trimStart ?? 0)) / speed;
  return round(trimmed + Math.max(0, s.holdStart ?? 0) + Math.max(0, s.holdEnd ?? 0), 3);
}

/** Auto-record a generated reference or shot frame image into the nearest `project.json` when one exists. */
export function recordGeneratedImage(
  vfs: Vfs,
  info: { path: string; kind?: string; shot?: string; prompt?: string },
): void {
  const projectPath = findNearestProject(vfs, info.path);
  if (!projectPath) return;
  const project = readVideoProject(vfs, projectPath);
  if (!project) return;
  const norm = cleanPath(info.path);
  let changed = false;

  if (info.kind === 'character' || (!info.kind && /(?:^|\/)(?:refs|characters)\//i.test(norm) && !/prop/i.test(norm))) {
    const match = project.characters.find((c) => fileMatchesCharacter(norm, c.name));
    if (match) {
      match.referenceImage = norm;
      changed = true;
    } else if (info.kind === 'character') {
      const stem = norm.split('/').pop()!.replace(IMAGE_EXT_RE, '').replace(/[-_](?:ref|reference|sheet|char|character)$/i, '');
      if (stem) {
        project.characters.push({ id: slug(stem), name: stem, referenceImage: norm });
        changed = true;
      }
    }
  } else if (info.kind === 'prop') {
    const match = project.props.find((p) => fileMatchesCharacter(norm, p.name));
    if (match) {
      match.referenceImage = norm;
      changed = true;
    }
  } else if (info.kind === 'storyboard' || isStoryboardConceptImage(norm, info.kind)) {
    const key = info.shot ?? (/(?:shot|s)[-_]?(\w+)/i.exec(norm)?.[1]);
    if (key) {
      const idx = findSceneIndex(project, key);
      if (idx >= 0) {
        const isEndConcept = /[-_]end(?:[-_]|$)/i.test(norm.replace(IMAGE_EXT_RE, ''));
        if (isEndConcept) project.scenes[idx]!.endStoryboardImage = norm;
        else project.scenes[idx]!.storyboardImage = norm;
        changed = true;
      }
    }
  } else if (info.kind === 'start' || info.kind === 'end') {
    const key = info.shot ?? (/shot[-_]?(\w+)/i.exec(norm)?.[1]);
    if (key) {
      const idx = findSceneIndex(project, key);
      if (idx >= 0) {
        if (info.kind === 'start') project.scenes[idx]!.startImage = norm;
        else project.scenes[idx]!.endImage = norm;
        changed = true;
      }
    }
  }
  if (changed) writeVideoProject(vfs, projectPath, project);
}

/** Find an existing character reference image inside `storyDir` via `project.json`, `reviews`, or filename match. */
function findCharacterRef(
  vfs: Vfs,
  char: ProjectCharacter,
  storyImages: readonly string[],
  reviewKinds: Readonly<Record<string, string | undefined>>,
): string | null {
  if (char.referenceImage) {
    const p = cleanPath(char.referenceImage);
    if (vfs.exists(`/${p}`)) return p;
  }
  // Prefer images explicitly recorded with `frame: "character"`
  const reviewed = storyImages.find((p) => reviewKinds[p] === 'character' && fileMatchesCharacter(p, char.name));
  if (reviewed) return reviewed;
  // Next prefer files inside `refs/` or `characters/`
  const inRefs = storyImages.find(
    (p) => /(?:^|\/)(?:refs|characters)\//i.test(p) && !SKIP_REF_FILE_RE.test(p) && fileMatchesCharacter(p, char.name),
  );
  if (inRefs) return inRefs;
  // Finally any non-shot image inside the story folder matching the character's name (e.g. `video/film/gary.png`)
  const anyMatch = storyImages.find(
    (p) => reviewKinds[p] !== 'start' && reviewKinds[p] !== 'end' && reviewKinds[p] !== 'background' && !SKIP_REF_FILE_RE.test(p) && fileMatchesCharacter(p, char.name),
  );
  return anyMatch ?? null;
}

/** Find an existing scene background image inside `storyDir` matching `sceneNum` (never mismatches a numbered other scene). */
function findSceneBackground(
  storyImages: readonly string[],
  reviewKinds: Readonly<Record<string, string | undefined>>,
  sceneNum?: number,
): string | null {
  const isBg = (p: string) =>
    reviewKinds[p] === 'background' || /(?:^|\/)(?:scene[-_]?\d+[-_]?)?(?:bg|background)(?:[-_.\d]|$)/i.test(p);
  const bgs = storyImages.filter(isBg);
  if (!bgs.length) return null;
  if (sceneNum !== undefined) {
    const exact = bgs.find((p) => new RegExp(`scene[-_]?0*${sceneNum}\\b`, 'i').test(p));
    if (exact) return exact;
    // Only fall back to an unnumbered background (never attach scene1-bg.png to Scene 2!).
    const unnumbered = bgs.find((p) => !/scene[-_]?\d+\b/i.test(p));
    return unnumbered ?? null;
  }
  return bgs[0]!;
}

/** True when `imagePath` is a rough storyboard concept guide (must render final start frame before animating). */
export function isStoryboardConceptImage(
  imagePath: string,
  reviewKind?: string,
): boolean {
  if (reviewKind === 'storyboard') return true;
  const norm = cleanPath(imagePath);
  return /(?:^|\/)storyboard\//i.test(norm) || /[-_](?:concept|storyboard)\.(?:png|jpe?g|webp)$/i.test(norm);
}

/** Find a saved storyboard concept image for `shotKey` inside `storyImages` (`stage`: `'start'` default or `'end'`). */
export function findShotStoryboardConcept(
  storyImages: readonly string[],
  reviewKinds: Readonly<Record<string, string | undefined>>,
  shotKey?: string,
  stage: 'start' | 'end' = 'start',
): string | null {
  if (!shotKey) return null;
  const numRe = new RegExp(`(?:shot|s)[-_]?0*${escapeRe(shotKey)}(?:[^\\d]|$)`, 'i');
  const matches = storyImages.filter((p) => isStoryboardConceptImage(p, reviewKinds[p]) && numRe.test(p));
  if (!matches.length) return null;
  const isEndFile = (p: string) => /[-_]end(?:[-_]|$)/i.test(p.replace(IMAGE_EXT_RE, ''));
  if (stage === 'end') {
    return matches.find(isEndFile) ?? null;
  }
  return matches.find((p) => !isEndFile(p)) ?? matches[0]!;
}

/** Find the saved last frame from the previous clip (shot N-1) inside `storyImages`. */
export function findPreviousClipLastFrame(
  storyImages: readonly string[],
  shotKey?: string,
): string | null {
  if (!shotKey || !/^\d+$/.test(shotKey)) return null;
  const prevNum = Number(shotKey) - 1;
  if (prevNum < 1) return null;
  const prevRe = new RegExp(`(?:shot|s)[-_]?0*${prevNum}[-_]last\\.(?:png|jpe?g|webp)$`, 'i');
  return storyImages.find((p) => prevRe.test(p)) ?? null;
}

/** True when `imagePath` is a saved blank-white character reference sheet (never animate directly as a shot start_image). */
export function isCharacterReferenceImage(
  vfs: Vfs,
  imagePath: string,
  reviewKind?: string,
): boolean {
  if (reviewKind === 'character') return true;
  const norm = cleanPath(imagePath);
  const projPath = findNearestProject(vfs, norm);
  if (!projPath) return false;
  const proj = readVideoProject(vfs, projPath);
  if (!proj) return false;
  return proj.characters.some((c) => c.referenceImage && cleanPath(c.referenceImage).toLowerCase() === norm.toLowerCase());
}

const NON_CLOSEUP_FRAMING_RE = /\b(?:wide\s+shot|wide[- ]angle|establishing(?:\s+shot)?|long\s+shot|full[- ]body|full[- ]length|head[- ]to[- ]toe|two[- ]shot|group\s+shot|over[- ]the[- ]shoulder|from\s+behind|back\s+view|wide\s+framing|distant\s+shot)\b/i;
const CLOSEUP_CUE_RE = /\b(?:close[- ]?up|cu\b|mcu\b|extreme\s+close|tight\s+(?:shot|frame|framing|angle|view|portrait|crop)|head[- ]and[- ]shoulders|shoulders[- ]up|chest[- ]up|bust\s+shot|portrait|front\s+view\s+of\s+[^.,;]{0,28}(?:face|head|mouth|eyes|door|front)|face\s+(?:close|centered|filling|clearly|visible|facing|towards?|in\s+frame)|zoomed\s+in|macro)\b/i;

/** Match a dialogue line's speaker/voice to a defined character in `chars`. */
function findTalkingSpeaker(
  dialogue: ProjectDialogue,
  chars: readonly ProjectCharacter[],
): ProjectCharacter | undefined {
  const candidates = [dialogue.speaker, dialogue.voice].filter((s): s is string => Boolean(s?.trim()));
  for (const cand of candidates) {
    const low = cand.trim().toLowerCase();
    const exact = chars.find((c) => c.name.toLowerCase() === low || c.id.toLowerCase() === slug(cand));
    if (exact) return exact;
    const tokMatch = chars.find((c) => nameTokens(c.name).includes(low));
    if (tokMatch) return tokMatch;
  }
  return undefined;
}

/** True when `haystack` mentions `name` visibly in frame (not negated and not marked off-screen/off-camera). */
function textMentionsOnScreenCharacter(haystack: string, name: string): boolean {
  for (const tok of nameTokens(name)) {
    const re = new RegExp(`\\b${escapeRe(tok)}\\b`, 'gi');
    let m: RegExpExecArray | null;
    while ((m = re.exec(haystack)) !== null) {
      const before = haystack.slice(Math.max(0, m.index - 44), m.index);
      const after = haystack.slice(m.index + m[0].length, Math.min(haystack.length, m.index + m[0].length + 34));
      const negated = /\b(?:no|not|without|sans|minus|omitting|excluding|absent|off[- ]?(?:screen|camera)|out\s+of\s+frame)\s+(?:a|an|the|any|visible)?\s*$/i.test(before);
      const offScreenAfter = /^\s*(?:\([^)]*off[- ]?(?:screen|camera)[^)]*\)|(?:is\s+)?off[- ]?(?:screen|camera)|out\s+of\s+frame|not\s+(?:in\s+frame|visible|shown))\b/i.test(after);
      if (!negated && !offScreenAfter) return true;
    }
  }
  return false;
}

/**
 * Enforce solo close-up face framing for every talking/dialogue shot so there is never confusion
 * about which character is speaking (and the video model animates the exact speaker's mouth).
 */
export function checkTalkingShotFraming(opts: {
  shotKey?: string;
  dialogue: ProjectDialogue;
  speaker?: ProjectCharacter;
  allChars: readonly { char: ProjectCharacter; ref: string | null }[];
  prompt: string;
  referencePaths: readonly string[];
  kind: 'storyboard' | 'start' | 'end' | 'video';
  isEndConcept?: boolean;
}): string | undefined {
  const label = opts.shotKey ? `Shot ${opts.shotKey}` : 'This dialogue shot';
  const speakerName = opts.speaker?.name ?? opts.dialogue.speaker ?? opts.dialogue.voice ?? 'the speaker';
  const givenSet = new Set(opts.referencePaths.map((p) => cleanPath(p).toLowerCase()));

  // 1. Block non-speaking characters in reference_images or visibly in frame on talking shots!
  if (opts.speaker && opts.allChars.length > 1) {
    const others = opts.allChars.filter((r) => r.char.id !== opts.speaker!.id);
    const badRefs = others.filter((r) => r.ref && givenSet.has(r.ref.toLowerCase()));
    const badMentions = others.filter((r) => textMentionsOnScreenCharacter(opts.prompt, r.char.name));
    const offending = [...new Map([...badRefs, ...badMentions].map((r) => [r.char.id, r])).values()];
    if (offending.length) {
      const otherNames = offending.map((r) => r.char.name).join(', ');
      const refHint = badRefs.length ? ` Remove ${badRefs.map((r) => `/${r.ref}`).join(', ')} from reference_images and keep only ${speakerName}'s reference.` : '';
      return (
        `${label} is a talking shot spoken by ${speakerName} (${JSON.stringify(opts.dialogue.text)}), ` +
        `so it MUST be a solo close-up of ONLY ${speakerName}'s face with NO other characters (${otherNames}) visible in frame — otherwise the video model can move the wrong character's lips!${refHint} ` +
        `Describe a close-up of ONLY ${speakerName}'s face facing camera (cut back to wide/reaction shots between spoken lines).`
      );
    }
  }

  // 2. Reject wide/two-shot/full-body/over-the-shoulder/back-view framing on talking shots!
  const nonCu = NON_CLOSEUP_FRAMING_RE.exec(opts.prompt);
  if (nonCu) {
    return (
      `${label} is a talking shot spoken by ${speakerName} (${JSON.stringify(opts.dialogue.text)}), ` +
      `so do NOT use "${nonCu[0]}" framing — every talking shot MUST be a solo close-up of ${speakerName}'s face (head-and-shoulders / close-up facing camera with mouth clearly visible, no other characters in view) so there is zero confusion about who is talking.`
    );
  }

  // 3. Require an explicit close-up / face framing cue on talking shot start frames & start storyboard concepts.
  if ((opts.kind === 'start' || (opts.kind === 'storyboard' && !opts.isEndConcept)) && !CLOSEUP_CUE_RE.test(opts.prompt)) {
    return (
      `${label} is a talking shot spoken by ${speakerName} (${JSON.stringify(opts.dialogue.text)}), ` +
      `so its prompt MUST specify a solo close-up of ${speakerName}'s face (e.g. "Close-up of ${speakerName}'s face facing camera, head-and-shoulders, mouth clearly visible, alone in frame") so there is zero confusion about which character is speaking.`
    );
  }
  return undefined;
}

/**
 * Enforce character-reference-first order, talking-shot solo close-up framing, and `reference_images` consistency
 * when generating scripted video frames on an editing-capable image model.
 * Works identically for both vision and text-only LLMs.
 */
export function checkShotCharacterReferences(
  vfs: Vfs,
  opts: {
    storyDir: string;
    path: string;
    kind?: string;
    shot?: string;
    scene?: string;
    prompt: string;
    referencePaths: readonly string[];
    maxReferences?: number;
    reviewKinds?: Readonly<Record<string, string | undefined>>;
  },
): { error?: string; note?: string } {
  const normPath = cleanPath(opts.path);
  const isBackground =
    opts.kind === 'background' ||
    (opts.kind === undefined && /(?:^|\/)(?:scene[-_]?\d+[-_]?)?(?:bg|background)(?:[-_.\d]|$)/i.test(normPath));
  const isStoryboard = opts.kind === 'storyboard' || isStoryboardConceptImage(normPath, opts.kind);
  const isExplicitRef = opts.kind === 'character' || opts.kind === 'prop';
  if (isExplicitRef) return {};
  const isShotEnd =
    !isBackground &&
    !isStoryboard &&
    (opts.kind === 'end' || (opts.kind === undefined && /[-_]end\.(?:png|jpe?g|webp)$/i.test(normPath)));
  const isShotStart =
    !isBackground &&
    !isStoryboard &&
    !isShotEnd &&
    (opts.kind === 'start' ||
      (opts.kind === undefined &&
        SHOT_FRAME_FILE_RE.test(normPath) &&
        !/(?:^|\/)(?:refs|characters|props)\//i.test(normPath) &&
        !/(?:[-_]end\.png$|title[-_]?card|end[-_]?card|bg\.png$|background)/i.test(normPath)));
  if (!isShotStart && !isShotEnd && !isBackground && !isStoryboard) return {};

  const prefix = opts.storyDir ? `${cleanPath(opts.storyDir)}/` : '';
  const scriptPath = `${prefix}script.md`;
  const scriptMd = vfs.exists(`/${scriptPath}`) ? vfs.readText(`/${scriptPath}`) : '';
  const parsed = scriptMd ? parseScriptMarkdown(scriptMd, opts.storyDir) : null;
  const proj = readVideoProject(vfs, opts.storyDir);

  // Merge characters from project.json + script.md (deduplicated by slug id).
  const chars: ProjectCharacter[] = [];
  const seenIds = new Set<string>();
  for (const c of [...(proj?.characters ?? []), ...(parsed?.characters ?? [])]) {
    const id = slug(c.name);
    if (!id || seenIds.has(id)) continue;
    seenIds.add(id);
    chars.push(c);
  }

  // List existing images inside the story folder.
  const reviewKinds = opts.reviewKinds ?? {};
  const walked = vfs.exists(`/${cleanPath(opts.storyDir)}`)
    ? vfs.walk(`/${cleanPath(opts.storyDir)}`, { limit: 500 }).entries
    : [];
  const storyImages = walked
    .filter((e) => e.type === 'file' && IMAGE_EXT_RE.test(e.path) && cleanPath(e.path).toLowerCase() !== normPath.toLowerCase())
    .map((e) => cleanPath(e.path));

  const resolved = chars.map((c) => ({ char: c, ref: findCharacterRef(vfs, c, storyImages, reviewKinds) }));
  const givenSet = new Set(opts.referencePaths.map((p) => cleanPath(p).toLowerCase()));
  const maxRefs = opts.maxReferences !== undefined && opts.maxReferences > 0 ? opts.maxReferences : Number.POSITIVE_INFINITY;

  // Background check: if a character (or key prop with a ref) is a room fixture depicted in the background
  // (e.g. a talking fridge in a kitchen), require passing its reference image OR omitting it so the background
  // never invents a different conflicting version of that character/fixture.
  if (isBackground) {
    const bgHaystack = opts.prompt;
    const hitChars = resolved
      .map((r) => {
        const { nameTerms, fixtureTerms } = characterFixtureTerms(r.char);
        const matchedTerm =
          nameTerms.find((t) => textMentionsUnnegated(bgHaystack, t)) ??
          fixtureTerms.find((t) => textMentionsUnnegated(bgHaystack, t));
        return matchedTerm ? { ...r, matchedTerm } : null;
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (hitChars.length) {
      const missingCreation = hitChars.filter((h) => !h.ref);
      if (missingCreation.length) {
        const examples = missingCreation
          .map((h) => `${h.char.name} -> path: "${prefix}refs/${slug(h.char.name)}-ref.png", frame: "character"`)
          .join('; ');
        return {
          error:
            `Background /${normPath} depicts character fixture(s) ${missingCreation.map((h) => `${h.char.name} ("${h.matchedTerm}")`).join(', ')} whose reference sheet does not exist yet. ` +
            `Generate the character reference FIRST (${examples}), then either pass it in reference_images when generating this background (so the background includes the exact same ${missingCreation[0]!.char.name}) OR leave an empty spot for it in the background prompt (e.g. "empty space, no ${missingCreation[0]!.matchedTerm}").`,
        };
      }
      const missingRefs = hitChars.filter((h) => h.ref && !givenSet.has(h.ref.toLowerCase()));
      if (missingRefs.length && opts.referencePaths.length < maxRefs) {
        const suggested = [
          ...opts.referencePaths.map(cleanPath),
          ...missingRefs.map((h) => h.ref!).filter((r) => !givenSet.has(r.toLowerCase())),
        ].slice(0, Number.isFinite(maxRefs) ? maxRefs : undefined);
        return {
          error:
            `Background /${normPath} includes character fixture(s) ${missingRefs.map((h) => `${h.char.name} ("${h.matchedTerm}")`).join(', ')} without passing their reference image(s) (${missingRefs.map((h) => `/${h.ref}`).join(', ')}) in reference_images — otherwise the background will invent a different version. ` +
            `Re-run with reference_images: ${JSON.stringify(suggested)} so the exact same character is built into the background, OR remove "${missingRefs[0]!.matchedTerm}" from the background prompt (leaving an empty spot) so there is no conflicting duplicate.`,
        };
      }
    }

    // Also guard existing prop references explicitly placed in the background.
    const propRefs = (proj?.props ?? [])
      .map((p) => {
        const ref = p.referenceImage && vfs.exists(`/${cleanPath(p.referenceImage)}`)
          ? cleanPath(p.referenceImage)
          : storyImages.find((img) => reviewKinds[img] === 'prop' && fileMatchesCharacter(img, p.name)) ?? null;
        return ref ? { prop: p, ref } : null;
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
    const missingProps = propRefs.filter(
      (pr) => !givenSet.has(pr.ref.toLowerCase()) && nameTokens(pr.prop.name).some((t) => textMentionsUnnegated(bgHaystack, t)),
    );
    if (missingProps.length && opts.referencePaths.length < maxRefs) {
      const suggested = [
        ...opts.referencePaths.map(cleanPath),
        ...missingProps.map((p) => p.ref),
      ].slice(0, Number.isFinite(maxRefs) ? maxRefs : undefined);
      return {
        error:
          `Background /${normPath} includes key prop(s) ${missingProps.map((p) => p.prop.name).join(', ')} without passing their reference image(s) (${missingProps.map((p) => `/${p.ref}`).join(', ')}) in reference_images. ` +
          `Re-run with reference_images: ${JSON.stringify(suggested)}, or omit them from the background prompt so there is no conflicting duplicate.`,
      };
    }
    return {};
  }

  if (isStoryboard) {
    const shotKey = opts.shot ?? /(?:shot|s)[-_]?(\w+)/i.exec(normPath)?.[1];
    const isEndConcept = /[-_]end(?:[-_]|$)/i.test(normPath.replace(IMAGE_EXT_RE, ''));
    const shotDlg = shotKey ? findShotDialogue(vfs, { storyDir: opts.storyDir, path: normPath, shot: shotKey }).dialogue : undefined;
    const talkingSpeaker = shotDlg?.text ? findTalkingSpeaker(shotDlg, chars) : undefined;

    let sbExcerpt = '';
    let sbSceneNum: number | undefined;
    if (shotKey && scriptMd) {
      const lines = scriptMd.split(/\r?\n/);
      const re = new RegExp(`^#{2,4}\\s+Shot\\s+${escapeRe(shotKey)}\\b`, 'i');
      const st = lines.findIndex((l) => re.test(l));
      if (st >= 0) {
        sbSceneNum = /scene\s+(\d+)/i.exec(lines[st]!)?.[1] ? Number(/scene\s+(\d+)/i.exec(lines[st]!)![1]) : undefined;
        let en = st + 1;
        while (en < lines.length && !/^#{2,4}\s+/.test(lines[en]!)) en++;
        const block = lines.slice(st + 1, en);
        const startLine = block.find((l) => /^\s*(?:[-*•]\s+)?(?:\*{1,2})?Start frame(?:\*{1,2})?:/i.test(l)) ?? '';
        const endLine = isEndConcept ? (block.find((l) => /^\s*(?:[-*•]\s+)?(?:\*{1,2})?End frame(?:\*{1,2})?:/i.test(l)) ?? '') : '';
        const dlgLine = block.find((l) => /^\s*(?:[-*•]\s+)?(?:\*{1,2})?Dialogue(?:\*{1,2})?:/i.test(l)) ?? '';
        sbExcerpt = `${startLine}\n${endLine}\n${dlgLine}`;
      }
    }

    // 1. Enforce solo close-up framing on talking shot storyboard concepts too!
    if (shotDlg?.text) {
      const framingErr = checkTalkingShotFraming({
        shotKey,
        dialogue: shotDlg,
        speaker: talkingSpeaker,
        allChars: resolved,
        prompt: opts.prompt,
        referencePaths: opts.referencePaths,
        kind: 'storyboard',
        isEndConcept,
      });
      if (framingErr) return { error: framingErr };
    }

    // 2. Storyboard concepts MUST be based on existing character reference image(s) and scene background!
    const sbHaystack = `${opts.prompt}\n${sbExcerpt}`;
    const sbMentioned = talkingSpeaker
      ? resolved.filter((r) => r.char.id === talkingSpeaker.id)
      : chars.length
        ? resolved.filter((r) => textMentionsCharacter(sbHaystack, r.char.name))
        : [];
    const missingSbCharCreate = sbMentioned.filter((r) => !r.ref);
    if (missingSbCharCreate.length) {
      const examples = missingSbCharCreate
        .map((r) => `${r.char.name} -> path: "${prefix}refs/${slug(r.char.name)}-ref.png", frame: "character"`)
        .join('; ');
      return {
        error:
          `Generate character reference image(s) FIRST before making storyboard concept /${normPath}. ` +
          `Missing reference sheet(s) for: ${missingSbCharCreate.map((r) => r.char.name).join(', ')}. ` +
          `Create each character reference (${examples}), review/recreate until happy, then make storyboard concepts passing the scene background and character reference(s) in reference_images.`,
      };
    }

    const sbBg = findSceneBackground(storyImages, reviewKinds, sbSceneNum);
    const sbStartConcept = isEndConcept ? findShotStoryboardConcept(storyImages, reviewKinds, shotKey, 'start') : null;
    const missingSbCharRefs = sbMentioned.filter((r) => r.ref && !givenSet.has(r.ref.toLowerCase()));
    const allKnownCharRefs = new Set(resolved.map((r) => r.ref?.toLowerCase()).filter((x): x is string => Boolean(x)));
    const usedCharSlots = opts.referencePaths.filter((p) => allKnownCharRefs.has(cleanPath(p).toLowerCase())).length;
    const hasBgOrStart = Boolean(
      (sbBg && givenSet.has(sbBg.toLowerCase())) ||
      (sbStartConcept && givenSet.has(sbStartConcept.toLowerCase())),
    );
    const needBg = Boolean(
      sbBg &&
      !givenSet.has(sbBg.toLowerCase()) &&
      !isEndConcept &&
      sbMentioned.length + 1 <= maxRefs &&
      opts.referencePaths.length < maxRefs,
    );
    const needStartConcept = Boolean(
      isEndConcept &&
      sbStartConcept &&
      !givenSet.has(sbStartConcept.toLowerCase()) &&
      sbMentioned.length + 1 <= maxRefs &&
      opts.referencePaths.length < maxRefs,
    );
    const crowdedChars =
      opts.referencePaths.length >= maxRefs &&
      usedCharSlots >= (hasBgOrStart && maxRefs > 1 ? Math.min(sbMentioned.length, maxRefs - 1) : Math.min(sbMentioned.length, maxRefs));

    if ((missingSbCharRefs.length && !crowdedChars) || needBg || needStartConcept) {
      const suggested: string[] = [];
      if (sbStartConcept && sbMentioned.length + 1 <= maxRefs) suggested.push(sbStartConcept);
      if (sbBg && !suggested.includes(sbBg) && sbMentioned.length + suggested.length + 1 <= maxRefs) suggested.push(sbBg);
      for (const r of sbMentioned) {
        if (r.ref && suggested.length < maxRefs && !suggested.includes(r.ref)) suggested.push(r.ref);
      }
      for (const p of opts.referencePaths) {
        const c = cleanPath(p);
        if (suggested.length < maxRefs && !suggested.some((s) => s.toLowerCase() === c.toLowerCase())) suggested.push(c);
      }
      const missingParts: string[] = [];
      if (needStartConcept && sbStartConcept) missingParts.push(`/${sbStartConcept} (start concept)`);
      if (needBg && sbBg) missingParts.push(`/${sbBg} (scene background)`);
      for (const r of missingSbCharRefs) if (r.ref) missingParts.push(`/${r.ref} (${r.char.name})`);
      return {
        error:
          `Storyboard concept /${normPath} must be based on your existing scene background and visible character reference(s) (missing: ${missingParts.join(', ')}). ` +
          `Re-run with reference_images: ${JSON.stringify(suggested)} so the concept storyboard matches your actual characters and setting from the start.`,
      };
    }
    return {};
  }

  if (isShotEnd) {
    const shotKey = opts.shot ?? /shot[-_]?(\w+)/i.exec(normPath)?.[1];
    const shotDlg = shotKey ? findShotDialogue(vfs, { storyDir: opts.storyDir, path: normPath, shot: shotKey }).dialogue : undefined;
    if (shotDlg?.text) {
      const speaker = findTalkingSpeaker(shotDlg, chars);
      const framingErr = checkTalkingShotFraming({
        shotKey,
        dialogue: shotDlg,
        speaker,
        allChars: resolved,
        prompt: opts.prompt,
        referencePaths: opts.referencePaths,
        kind: 'end',
      });
      if (framingErr) return { error: framingErr };
    }
    const endConcept = findShotStoryboardConcept(storyImages, reviewKinds, shotKey, 'end');
    if (endConcept && !givenSet.has(endConcept.toLowerCase()) && opts.referencePaths.length < maxRefs) {
      return { note: ` (Tip: /${endConcept} (end-stage storyboard concept) is available to pass in reference_images alongside the start frame.)` };
    }
    return {};
  }

  // Skip enforcement on single-shot scripts (unless character references already exist!).
  const shotCount = Math.max(parsed?.scenes.length ?? 0, proj?.scenes.length ?? 0);
  const anyExistingRef = resolved.some((r) => r.ref !== null);
  if (shotCount < 2 && !anyExistingRef) return {};

  // Match which characters appear in this shot (from prompt + optional script.md shot block).
  const shotKey = opts.shot ?? /shot[-_]?(\w+)/i.exec(normPath)?.[1];
  const shotDlg = shotKey ? findShotDialogue(vfs, { storyDir: opts.storyDir, path: normPath, shot: shotKey }).dialogue : undefined;
  const talkingSpeaker = shotDlg?.text ? findTalkingSpeaker(shotDlg, chars) : undefined;
  let shotExcerpt = '';
  let sceneNum: number | undefined;
  if (shotKey && scriptMd) {
    const lines = scriptMd.split(/\r?\n/);
    const re = new RegExp(`^#{2,4}\\s+Shot\\s+${escapeRe(shotKey)}\\b`, 'i');
    const st = lines.findIndex((l) => re.test(l));
    if (st >= 0) {
      sceneNum = /scene\s+(\d+)/i.exec(lines[st]!)?.[1] ? Number(/scene\s+(\d+)/i.exec(lines[st]!)![1]) : undefined;
      let en = st + 1;
      while (en < lines.length && !/^#{2,4}\s+/.test(lines[en]!)) en++;
      // Check Start frame + Dialogue lines (avoid matching off-screen characters mentioned only in "Joins" or later motion notes).
      const block = lines.slice(st + 1, en);
      const startLine = block.find((l) => /^\s*(?:[-*•]\s+)?(?:\*{1,2})?Start frame(?:\*{1,2})?:/i.test(l)) ?? '';
      const dlgLine = block.find((l) => /^\s*(?:[-*•]\s+)?(?:\*{1,2})?Dialogue(?:\*{1,2})?:/i.test(l)) ?? '';
      shotExcerpt = `${startLine}\n${dlgLine}`;
    }
  }
  const haystack = `${opts.prompt}\n${shotExcerpt}`;
  // On a talking shot, ONLY the speaking character belongs in frame (never require a non-speaking character's ref!).
  const mentioned = talkingSpeaker
    ? resolved.filter((r) => r.char.id === talkingSpeaker.id)
    : chars.length
      ? resolved.filter((r) => textMentionsCharacter(haystack, r.char.name))
      : [];

  // Rule 0 (Talking shots): Every talking shot MUST be a solo close-up of ONLY the speaker's face (after char-ref check if speaker ref is missing).
  const missingSpeakerCreation = talkingSpeaker ? mentioned.filter((r) => !r.ref) : [];
  if (shotDlg?.text && !missingSpeakerCreation.length) {
    const framingErr = checkTalkingShotFraming({
      shotKey,
      dialogue: shotDlg,
      speaker: talkingSpeaker,
      allChars: resolved,
      prompt: opts.prompt,
      referencePaths: opts.referencePaths,
      kind: 'start',
    });
    if (framingErr) return { error: framingErr };
  }

  // Rule 1: Every mentioned character must have a generated reference image FIRST before shot frames!
  const missingCreation = mentioned.filter((r) => !r.ref);
  if (missingCreation.length) {
    const examples = missingCreation
      .map((r) => `${r.char.name} -> path: "${prefix}refs/${slug(r.char.name)}-ref.png", frame: "character"`)
      .join('; ');
    return {
      error:
        `Generate character reference image(s) FIRST before making shot frame /${normPath}. ` +
        `Missing reference sheet(s) for: ${missingCreation.map((r) => r.char.name).join(', ')}. ` +
        `Make each character alone, full length, facing camera, neutral expression, on a blank white background (${examples}), ending with the script's Style line — then re-run /${normPath} passing them in reference_images for visual consistency.`,
    };
  }

  // Rule 2: Pass every visible character's existing reference image (plus scene background when available & room allows) in `reference_images`.
  const missingRefs = mentioned.filter((r) => r.ref && !givenSet.has(r.ref.toLowerCase()));
  const bg = findSceneBackground(storyImages, reviewKinds, sceneNum);
  const concept = findShotStoryboardConcept(storyImages, reviewKinds, shotKey, 'start');
  const prevLast = findPreviousClipLastFrame(storyImages, shotKey);
  const hasRoomContext = Boolean(
    (bg && givenSet.has(bg.toLowerCase())) ||
    (prevLast && givenSet.has(prevLast.toLowerCase())) ||
    (concept && givenSet.has(concept.toLowerCase())),
  );
  const needBgOnStart = Boolean(
    bg &&
    !hasRoomContext &&
    mentioned.length + 1 <= maxRefs &&
    opts.referencePaths.length < maxRefs,
  );
  if (missingRefs.length || needBgOnStart) {
    // Allow when the caller already filled every slot allowed by `maxReferences` with valid character/bg refs.
    const allKnownCharRefs = new Set(resolved.map((r) => r.ref?.toLowerCase()).filter((x): x is string => Boolean(x)));
    const usedCharRefSlots = opts.referencePaths.filter((p) => allKnownCharRefs.has(cleanPath(p).toLowerCase())).length;
    const hasBg = bg ? givenSet.has(bg.toLowerCase()) : false;
    const neededCharSlots = Math.min(mentioned.length, maxRefs);
    const crowdedOutByMaxRefs = opts.referencePaths.length >= maxRefs && usedCharRefSlots >= (hasBg && maxRefs > 1 ? Math.min(mentioned.length, maxRefs - 1) : neededCharSlots);
    if (!crowdedOutByMaxRefs) {
      const suggested: string[] = [];
      // Put background / storyboard concept first if they leave room for all mentioned characters; otherwise prioritize characters!
      if (bg && mentioned.length + 1 <= maxRefs) suggested.push(bg);
      if (concept && !suggested.includes(concept) && mentioned.length + suggested.length + 1 <= maxRefs) suggested.push(concept);
      for (const r of mentioned) {
        if (r.ref && suggested.length < maxRefs && !suggested.includes(r.ref)) suggested.push(r.ref);
      }
      for (const p of opts.referencePaths) {
        const c = cleanPath(p);
        if (suggested.length < maxRefs && !suggested.some((s) => s.toLowerCase() === c.toLowerCase())) suggested.push(c);
      }
      if (missingRefs.length) {
        return {
          error:
            `Shot frame /${normPath} shows ${missingRefs.map((r) => r.char.name).join(', ')} without passing their character reference image(s) in reference_images ` +
            `(missing: ${missingRefs.map((r) => `/${r.ref}`).join(', ')}). ` +
            `Re-run with reference_images: ${JSON.stringify(suggested)} so character faces, hair, and outfits stay consistent across every shot.`,
        };
      }
      return {
        error:
          `Shot frame /${normPath} omits the scene background /${bg}${concept ? ` and storyboard concept /${concept}` : ''} from reference_images. ` +
          `Re-run with reference_images: ${JSON.stringify(suggested)} so the setting, lighting, and characters stay consistent.`,
      };
    }
  }

  // Rule 3: On a fresh multi-shot video (no clips or final shot frames exist yet), create concept storyboard
  // image(s) FIRST (`frame: "storyboard"`) to map out the motions, camera angles, and stages up front!
  const hasAnyStoryboard = storyImages.some((p) => isStoryboardConceptImage(p, reviewKinds[p]));
  const hasExistingShotFrame = storyImages.some(
    (p) =>
      reviewKinds[p] === 'start' ||
      reviewKinds[p] === 'end' ||
      (!isStoryboardConceptImage(p, reviewKinds[p]) && SHOT_FRAME_FILE_RE.test(p)),
  );
  const hasExistingClip = walked.some((e) => e.type === 'file' && /\.(mp4|webm|mov)$/i.test(e.path));
  if (shotCount >= 2 && !hasAnyStoryboard && !hasExistingShotFrame && !hasExistingClip) {
    const scriptScenes = parsed?.scenes.length ? parsed.scenes : (proj?.scenes ?? []);
    const examples: string[] = [];
    for (const sc of scriptScenes.slice(0, 4)) {
      const sk = sc.shot ?? sc.id.replace(/^shot/i, '');
      if (sc.joins !== 'continuous') {
        examples.push(`"${prefix}storyboard/shot${sk}-concept.png" (shot: "${sk}")`);
      }
      if (sc.endImage) {
        examples.push(`"${prefix}storyboard/shot${sk}-end-concept.png" (shot: "${sk}", end pose)`);
      }
    }
    const listText = examples.length ? examples.join(', ') : `"${prefix}storyboard/shot1-concept.png" (shot: "1"), "${prefix}storyboard/shot2-concept.png" (shot: "2")`;
    return {
      error:
        `Create concept storyboard image(s) FIRST before rendering final shot frame /${normPath}. ` +
        `Map out all shots, camera angles, motions, and stages up front using frame: "storyboard" (e.g. ${listText}; include "-end-concept.png" for shots needing a guided start→end pose/reveal). ` +
        `Storyboard concepts are quick blocking guides (never animated directly); once created, generate each shot's final start frame (and optional end frame) from its storyboard concept + previous clip last frame + background + character refs.`,
    };
  }

  if (!mentioned.length && !hasAnyStoryboard) return {};

  // Soft hint if scene background, previous clip's last frame, or shot storyboard concept exist with free reference slots.
  const extras: string[] = [];
  if (bg && !givenSet.has(bg.toLowerCase())) extras.push(`/${bg} (background)`);
  if (prevLast && !givenSet.has(prevLast.toLowerCase())) extras.push(`/${prevLast} (previous clip last frame)`);
  if (concept && !givenSet.has(concept.toLowerCase())) extras.push(`/${concept} (storyboard concept)`);
  if (extras.length && opts.referencePaths.length < maxRefs) {
    return { note: ` (Tip: ${extras.join(', ')} ${extras.length === 1 ? 'is' : 'are'} available to pass in reference_images for continuity and framing.)` };
  }
  return {};
}

/** Look up scripted dialogue for a shot from `project.json` and/or `script.md`. */
export function findShotDialogue(
  vfs: Vfs,
  opts: { storyDir: string; path: string; shot?: string },
): { shotKey?: string; dialogue?: ProjectDialogue } {
  const normPath = cleanPath(opts.path);
  const shotKey = opts.shot?.trim() || /(?:^|\/)(?:scene[-_]?\d+[-_]?)?shot[-_]?(\w+)/i.exec(normPath)?.[1];
  const proj = readVideoProject(vfs, opts.storyDir);
  if (proj) {
    const idxByPath = findSceneIndex(proj, normPath);
    const idxByShot = idxByPath < 0 && shotKey ? findSceneIndex(proj, shotKey) : idxByPath;
    const sc = idxByShot >= 0 ? proj.scenes[idxByShot] : undefined;
    if (sc?.dialogue?.text?.trim()) {
      return { shotKey: sc.shot ?? shotKey ?? sc.id, dialogue: sc.dialogue };
    }
  }
  const prefix = opts.storyDir ? `${cleanPath(opts.storyDir)}/` : '';
  const scriptPath = `${prefix}script.md`;
  if (shotKey && vfs.exists(`/${scriptPath}`)) {
    const parsed = parseScriptMarkdown(vfs.readText(`/${scriptPath}`), opts.storyDir);
    const matched = parsed.scenes.find(
      (s) => s.shot?.toLowerCase() === shotKey.toLowerCase() || s.id.toLowerCase() === `shot${shotKey.toLowerCase()}`,
    );
    if (matched?.dialogue?.text?.trim()) {
      return { shotKey: matched.shot ?? shotKey, dialogue: matched.dialogue };
    }
  }
  return { shotKey };
}

/**
 * Programmatic guard for `generate_video` in scripted video folders:
 * - Blocks generating a clip WITHOUT `say` or `soundtrack` when the shot has scripted `Dialogue:` in `script.md` / `project.json`
 *   (so the agent never silently produces dialogue-less videos!).
 * - When `say` IS provided without `voice`/`voice_description`, auto-resolves the character's saved project voice when available.
 */
export function checkShotDialogue(
  vfs: Vfs,
  opts: {
    storyDir: string;
    path: string;
    shot?: string;
    prompt?: string;
    say?: string;
    soundtrack?: string;
    voice?: string;
    voiceDescription?: string;
    nativeAudio?: boolean;
    savedVoices?: readonly string[];
  },
): { error?: string; resolvedVoice?: string } {
  const { shotKey, dialogue } = findShotDialogue(vfs, {
    storyDir: opts.storyDir,
    path: opts.path,
    shot: opts.shot,
  });
  const hasSpoken = Boolean(opts.say || opts.soundtrack || dialogue?.text?.trim());
  if (hasSpoken && opts.prompt) {
    const nonCu = NON_CLOSEUP_FRAMING_RE.exec(opts.prompt);
    if (nonCu) {
      const label = shotKey ? `Shot ${shotKey}` : `/${cleanPath(opts.path)}`;
      const who = dialogue?.speaker || dialogue?.voice || 'the speaker';
      return {
        error:
          `${label} is a talking clip, so do NOT use "${nonCu[0]}" framing — every talking scene MUST be a solo close-up of ONLY ${who}'s face facing camera so there is zero confusion about who is speaking.`,
      };
    }
  }
  if (!dialogue?.text?.trim()) return {};

  const savedList = opts.savedVoices ?? [];
  const findSaved = (candidate?: string): string | undefined => {
    if (!candidate) return undefined;
    const low = candidate.trim().toLowerCase();
    return savedList.find((v) => v.toLowerCase() === low);
  };
  const wantedVoice = dialogue.voice?.trim() || dialogue.speaker?.trim();
  const matchedSaved = findSaved(wantedVoice) ?? findSaved(dialogue.speaker);

  // Case 1: Caller omitted BOTH `say` and `soundtrack` on a shot that has scripted dialogue!
  if (!opts.say && !opts.soundtrack) {
    const label = shotKey ? `Shot ${shotKey}` : `/${cleanPath(opts.path)}`;
    const who = dialogue.speaker || wantedVoice || 'the speaker';
    const voiceHint = matchedSaved
      ? `Re-run generate_video with say: ${JSON.stringify(dialogue.text)}, voice: ${JSON.stringify(matchedSaved)}, OMIT \`seconds\` (and omit \`audio: false\`), and describe ${who} speaking first (or pass \`audio_offset\`).`
      : wantedVoice
        ? `Create ${who}'s voice first with create_voice (name: ${JSON.stringify(wantedVoice)}, description: "..."), then re-run generate_video with say: ${JSON.stringify(dialogue.text)}, voice: ${JSON.stringify(wantedVoice)}, and OMIT \`seconds\` (or pass a pre-generated \`soundtrack\` + \`transcript\`).`
        : `Re-run generate_video with say: ${JSON.stringify(dialogue.text)} plus \`voice\` (or \`voice_description\`), and OMIT \`seconds\` (or pass \`soundtrack\` + \`transcript\`).`;
    return {
      error:
        `${label} has scripted dialogue (${who}: ${JSON.stringify(dialogue.text)}), but generate_video was called without \`say\` or \`soundtrack\` — that would render a clip with NO spoken dialogue! ` +
        voiceHint,
    };
  }

  // Case 2: Caller passed `say` without `voice` or `voice_description`, and the speaker already has a saved project voice -> auto-use it!
  if (opts.say && !opts.voice && !opts.voiceDescription && matchedSaved) {
    return { resolvedVoice: matchedSaved };
  }
  return {};
}

/** Auto-record a generated video clip into the nearest `project.json` when one exists. */
export function recordGeneratedClip(
  vfs: Vfs,
  info: {
    clipPath: string;
    shot?: string;
    prompt: string;
    model?: string;
    seed?: number;
    seconds?: number;
    startImage?: string;
    endImage?: string;
    audio?: boolean;
    audioOffset?: number;
    soundtrackMode?: 'frozen' | 'inpaint' | 'guide';
    say?: string;
    voice?: string;
    soundtrack?: string;
  },
): { projectPath: string; sceneId: string; revisions: number; budget: number } | null {
  const projectPath = findNearestProject(vfs, info.clipPath);
  if (!projectPath) return null;
  const project = readVideoProject(vfs, projectPath);
  if (!project) return null;

  const normClip = cleanPath(info.clipPath);
  let idx = findSceneIndex(project, normClip);
  if (idx < 0 && info.shot) idx = findSceneIndex(project, info.shot);

  const now = new Date().toISOString();
  if (idx < 0) {
    const baseName = normClip.split('/').pop()!.replace(/\.[a-z0-9]+$/i, '');
    const id = info.shot ? `shot${info.shot}` : slug(baseName);
    const created: ProjectScene = {
      id,
      shot: info.shot,
      kind: 'video',
      clipPath: normClip,
      startImage: info.startImage ? cleanPath(info.startImage) : undefined,
      endImage: info.endImage ? cleanPath(info.endImage) : undefined,
      prompt: info.prompt,
      model: info.model,
      seed: info.seed,
      seconds: info.seconds,
      audio: info.audio,
      audioOffset: info.audioOffset,
      soundtrackMode: info.soundtrackMode,
      dialogue: info.say ? { voice: info.voice, text: info.say, audioPath: info.soundtrack ? cleanPath(info.soundtrack) : undefined } : info.soundtrack ? { text: '', audioPath: cleanPath(info.soundtrack) } : undefined,
      status: 'generated',
      revisions: 1,
      history: [{ at: now, clipPath: normClip, prompt: info.prompt, seed: info.seed, model: info.model }],
    };
    project.scenes.push(created);
    writeVideoProject(vfs, projectPath, project);
    return { projectPath, sceneId: id, revisions: 1, budget: project.revisionBudget };
  }

  const sc = project.scenes[idx]!;
  sc.clipPath = normClip;
  sc.prompt = info.prompt;
  if (info.model) sc.model = info.model;
  if (info.seed !== undefined) sc.seed = info.seed;
  if (info.seconds !== undefined) sc.seconds = info.seconds;
  if (info.startImage) sc.startImage = cleanPath(info.startImage);
  if (info.endImage) sc.endImage = cleanPath(info.endImage);
  if (info.audio !== undefined) sc.audio = info.audio;
  if (info.audioOffset !== undefined) sc.audioOffset = info.audioOffset;
  if (info.soundtrackMode) sc.soundtrackMode = info.soundtrackMode;
  if (info.say) {
    sc.dialogue = { ...(sc.dialogue ?? { text: info.say }), text: info.say, ...(info.voice ? { voice: info.voice } : {}) };
  } else if (info.soundtrack) {
    sc.dialogue = { ...(sc.dialogue ?? { text: '' }), audioPath: cleanPath(info.soundtrack) };
  }
  sc.status = 'generated';
  sc.revisions = (sc.revisions ?? 0) + 1;
  sc.history = [...(sc.history ?? []), { at: now, clipPath: normClip, prompt: info.prompt, seed: info.seed, model: info.model }].slice(-12);
  writeVideoProject(vfs, projectPath, project);
  return { projectPath, sceneId: sc.id, revisions: sc.revisions, budget: project.revisionBudget };
}

/** Record a review or lip-sync check verdict back into `project.json` when present. */
export function recordSceneCheck(
  vfs: Vfs,
  clipPath: string,
  update: {
    status?: ProjectScene['status'];
    notes?: string;
    lastCheck?: ProjectScene['lastCheck'];
  },
): void {
  const projectPath = findNearestProject(vfs, clipPath);
  if (!projectPath) return;
  const project = readVideoProject(vfs, projectPath);
  if (!project) return;
  const idx = findSceneIndex(project, cleanPath(clipPath));
  if (idx < 0) return;
  const sc = project.scenes[idx]!;
  if (update.status) sc.status = update.status;
  if (update.notes !== undefined) sc.notes = update.notes;
  if (update.lastCheck) sc.lastCheck = { ...(sc.lastCheck ?? {}), ...update.lastCheck };
  if (sc.history?.length && (update.status || update.notes)) {
    const last = sc.history[sc.history.length - 1]!;
    if (update.status) last.verdict = update.status;
    if (update.notes) last.notes = update.notes;
  }
  writeVideoProject(vfs, projectPath, project);
}

/** Reorder scenes using an array of scene IDs/indices (any omitted scenes remain at the end in original order). */
export function reorderScenes(project: VideoProject, order: Array<string | number>): void {
  const picked: ProjectScene[] = [];
  const used = new Set<number>();
  for (const key of order) {
    const idx = findSceneIndex(project, key);
    if (idx < 0) throw new Error(`scene "${String(key)}" not found in project`);
    if (used.has(idx)) continue;
    used.add(idx);
    picked.push(project.scenes[idx]!);
  }
  for (let i = 0; i < project.scenes.length; i++) {
    if (!used.has(i)) picked.push(project.scenes[i]!);
  }
  project.scenes = picked;
}

/** Split one scene entry logically in the JSON timeline at `atSeconds` (no re-encode needed until render!). */
export function splitSceneEntry(project: VideoProject, key: string | number, atSeconds: number): [ProjectScene, ProjectScene] {
  const idx = findSceneIndex(project, key);
  if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
  const orig = project.scenes[idx]!;
  if (orig.kind === 'image') throw new Error(`scene "${orig.id}" is a still image; adjust its seconds instead`);
  const base = orig.seconds ?? 5;
  const curStart = Math.max(0, orig.trimStart ?? 0);
  const curEnd = Math.min(base, orig.trimEnd ?? base);
  const cut = curStart + atSeconds;
  if (!(atSeconds > 0.05 && cut < curEnd - 0.05)) {
    throw new Error(`split point ${atSeconds} s must lie inside scene "${orig.id}" (${round(curEnd - curStart)} s)`);
  }
  const first: ProjectScene = { ...orig, id: `${orig.id}a`, trimStart: curStart || undefined, trimEnd: round(cut, 3), holdEnd: undefined, fadeOut: undefined };
  const second: ProjectScene = { ...orig, id: `${orig.id}b`, trimStart: round(cut, 3), trimEnd: orig.trimEnd, holdStart: undefined, fadeIn: undefined, transition: 'cut', transitionDuration: undefined };
  project.scenes.splice(idx, 1, first, second);
  return [first, second];
}

/** Duplicate a scene immediately after itself (or at `insertAt`) with a unique id. */
export function duplicateSceneEntry(project: VideoProject, key: string | number, newId?: string, insertAt?: number): ProjectScene {
  const idx = findSceneIndex(project, key);
  if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
  const orig = project.scenes[idx]!;
  const used = new Set(project.scenes.map((s) => s.id.toLowerCase()));
  let id = newId?.trim() || `${orig.id}-copy`;
  if (used.has(id.toLowerCase())) {
    let n = 2;
    while (used.has(`${id}-${n}`.toLowerCase())) n++;
    id = `${id}-${n}`;
  }
  const copy: ProjectScene = JSON.parse(JSON.stringify(orig)) as ProjectScene;
  copy.id = id;
  copy.transition = 'cut';
  copy.transitionDuration = undefined;
  const pos = insertAt !== undefined ? Math.max(0, Math.min(project.scenes.length, Math.round(insertAt))) : idx + 1;
  project.scenes.splice(pos, 0, copy);
  return copy;
}

/** Move a single scene to a 0-based `targetIndex`. */
export function moveSceneEntry(project: VideoProject, key: string | number, targetIndex: number): ProjectScene {
  const idx = findSceneIndex(project, key);
  if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
  const [item] = project.scenes.splice(idx, 1);
  const pos = Math.max(0, Math.min(project.scenes.length, Math.round(targetIndex)));
  project.scenes.splice(pos, 0, item!);
  return item!;
}

/** Swap two scenes on the timeline. */
export function swapSceneEntries(project: VideoProject, a: string | number, b: string | number): [ProjectScene, ProjectScene] {
  const ia = findSceneIndex(project, a);
  if (ia < 0) throw new Error(`scene "${String(a)}" not found`);
  const ib = findSceneIndex(project, b);
  if (ib < 0) throw new Error(`scene "${String(b)}" not found`);
  const tmp = project.scenes[ia]!;
  project.scenes[ia] = project.scenes[ib]!;
  project.scenes[ib] = tmp;
  return [project.scenes[ia]!, project.scenes[ib]!];
}

/** Rename a scene's `id` and cascade the update to all `audioTracks[].atClip` and `overlays[].atClip` anchors. */
export function renameSceneEntry(project: VideoProject, key: string | number, newId: string): { oldId: string; newId: string; updatedAnchors: number } {
  const idx = findSceneIndex(project, key);
  if (idx < 0) throw new Error(`scene "${String(key)}" not found`);
  const cleanId = newId.trim();
  if (!cleanId) throw new Error('new_id must be non-empty');
  const oldId = project.scenes[idx]!.id;
  if (oldId === cleanId) return { oldId, newId: cleanId, updatedAnchors: 0 };
  if (project.scenes.some((s, i) => i !== idx && s.id.toLowerCase() === cleanId.toLowerCase())) {
    throw new Error(`scene id "${cleanId}" already exists`);
  }
  project.scenes[idx]!.id = cleanId;
  let updatedAnchors = 0;
  const oldLow = oldId.toLowerCase();
  for (const t of project.audioTracks) {
    if (typeof t.atClip === 'string' && t.atClip.trim().toLowerCase() === oldLow) {
      t.atClip = cleanId;
      updatedAnchors++;
    }
  }
  for (const o of project.overlays) {
    if (typeof o.atClip === 'string' && o.atClip.trim().toLowerCase() === oldLow) {
      o.atClip = cleanId;
      updatedAnchors++;
    }
  }
  return { oldId, newId: cleanId, updatedAnchors };
}

/** Upsert or update an overlay entry in `project.overlays`. */
export function upsertOverlay(project: VideoProject, overlay: ProjectOverlay): ProjectOverlay {
  const clean: ProjectOverlay = {
    ...overlay,
    id: overlay.id.trim() || `ov-${project.overlays.length + 1}`,
    ...(overlay.imagePath ? { imagePath: cleanPath(overlay.imagePath) } : {}),
  };
  const idx = project.overlays.findIndex((o) => o.id.toLowerCase() === clean.id.toLowerCase());
  if (idx >= 0) project.overlays[idx] = { ...project.overlays[idx]!, ...clean };
  else project.overlays.push(clean);
  return clean;
}

/** Generate clip-anchored bottom captions for every enabled scene that has spoken `dialogue.text`. */
export function buildAutoCaptionOverlays(
  project: VideoProject,
  style: Partial<Pick<ProjectOverlay, 'position' | 'size' | 'color' | 'background' | 'strokeColor' | 'strokeWidth' | 'bold' | 'animation'>> = {},
): ProjectOverlay[] {
  const out: ProjectOverlay[] = [];
  for (const sc of project.scenes) {
    if (sc.disabled) continue;
    const text = sc.dialogue?.text?.trim();
    if (!text) continue;
    const dur = sceneRenderedDuration(sc);
    const offset = Math.max(0, sc.audioOffset ?? 0);
    const span = sc.dialogue?.duration && sc.dialogue.duration > 0
      ? Math.min(Math.max(0.25, dur - offset), sc.dialogue.duration)
      : Math.max(0.25, dur - offset);
    out.push({
      id: `caption-${sc.id}`,
      kind: 'text',
      text,
      atClip: sc.id,
      anchor: 'start',
      offset: offset > 0 ? round(offset, 2) : undefined,
      duration: round(span, 2),
      position: style.position ?? 'bottom',
      size: style.size,
      color: style.color ?? '#ffffff',
      background: style.background ?? 'rgba(0,0,0,0.62)',
      strokeColor: style.strokeColor,
      strokeWidth: style.strokeWidth,
      bold: style.bold ?? true,
      animation: style.animation ?? 'none',
      fadeIn: 0.08,
      fadeOut: 0.08,
    });
  }
  return out;
}

/** Format seconds into SRT (`HH:MM:SS,mmm`) or WebVTT (`HH:MM:SS.mmm`) timestamp. */
export function formatSubtitleTimestamp(seconds: number, vtt = false): string {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const h = Math.floor(ms / 3_600_000);
  const m = Math.floor((ms % 3_600_000) / 60_000);
  const s = Math.floor((ms % 60_000) / 1000);
  const rem = ms % 1000;
  const pad2 = (n: number) => String(n).padStart(2, '0');
  const pad3 = (n: number) => String(n).padStart(3, '0');
  return `${pad2(h)}:${pad2(m)}:${pad2(s)}${vtt ? '.' : ','}${pad3(rem)}`;
}

/** Compute estimated `[start, end]` timeline spans for all enabled scenes in a `VideoProject`. */
export function estimateTimelineSpans(project: VideoProject): Array<{ scene: ProjectScene; start: number; end: number; duration: number }> {
  const spans: Array<{ scene: ProjectScene; start: number; end: number; duration: number }> = [];
  let cursor = 0;
  for (const sc of project.scenes) {
    if (sc.disabled) continue;
    const dur = sceneRenderedDuration(sc);
    const prev = spans[spans.length - 1];
    const hasOverlap = Boolean(prev && sc.transition && sc.transition !== 'cut');
    const overlap = hasOverlap
      ? Math.max(0, Math.min(prev!.duration * 0.45, dur * 0.45, sc.transitionDuration ?? 0.35))
      : 0;
    const start = Math.max(0, cursor - overlap);
    const end = start + dur;
    spans.push({ scene: sc, start: round(start, 3), end: round(end, 3), duration: round(dur, 3) });
    cursor = end;
  }
  return spans;
}

/** Export subtitle cues (from text overlays if present, else scene dialogue) as SRT or WebVTT. */
export function exportProjectSubtitles(project: VideoProject, format: 'srt' | 'vtt' = 'srt', fromDialogueOnly = false): { content: string; cues: number } {
  const spans = estimateTimelineSpans(project);
  const total = spans.length ? Math.max(...spans.map((s) => s.end)) : 0;
  const cues: Array<{ start: number; end: number; text: string }> = [];
  const textOverlays = fromDialogueOnly ? [] : project.overlays.filter((o) => o.kind === 'text' && !o.disabled && o.text?.trim());
  if (textOverlays.length) {
    for (const o of textOverlays) {
      let start = o.start ?? 0;
      let end = o.end;
      if (o.atClip !== undefined) {
        const key = String(o.atClip).trim().toLowerCase();
        const found = typeof o.atClip === 'number'
          ? spans[o.atClip]
          : spans.find((sp) => sp.scene.id.toLowerCase() === key || sp.scene.shot?.toLowerCase() === key);
        if (!found) continue;
        const base = o.anchor === 'end' ? found.end : found.start;
        start = Math.max(0, base + (o.offset ?? 0));
        end = o.duration !== undefined ? start + Math.max(0.1, o.duration) : (o.end ?? found.end);
      } else if (end === undefined) {
        end = o.duration !== undefined ? start + Math.max(0.1, o.duration) : total;
      }
      if (end > start) cues.push({ start, end, text: o.text!.trim() });
    }
  } else {
    for (const sp of spans) {
      const text = sp.scene.dialogue?.text?.trim();
      if (!text) continue;
      const start = Math.min(sp.end, sp.start + Math.max(0, sp.scene.audioOffset ?? 0));
      const end = sp.scene.dialogue?.duration && sp.scene.dialogue.duration > 0
        ? Math.min(sp.end, start + sp.scene.dialogue.duration)
        : sp.end;
      if (end > start) cues.push({ start, end, text });
    }
  }
  cues.sort((a, b) => a.start - b.start);
  const isVtt = format === 'vtt';
  const blocks = cues.map((c, i) =>
    `${isVtt ? '' : `${i + 1}\n`}${formatSubtitleTimestamp(c.start, isVtt)} --> ${formatSubtitleTimestamp(c.end, isVtt)}\n${c.text}`,
  );
  const content = isVtt ? `WEBVTT\n\n${blocks.join('\n\n')}${blocks.length ? '\n' : ''}` : `${blocks.join('\n\n')}${blocks.length ? '\n' : ''}`;
  return { content, cues: cues.length };
}

const MAX_UNDO_SNAPSHOTS = 10;

function undoPathFor(projectPath: string): string {
  const norm = cleanPath(projectPath);
  const safe = norm.replace(/[^a-z0-9._-]+/gi, '_').slice(0, 120) || 'project';
  return `.oaiy/project-undo/${safe}.json`;
}

/** Save a rolling undo snapshot before mutating `project.json`. */
export function pushProjectUndo(vfs: Vfs, projectPath: string, label: string, snapshot: VideoProject): void {
  const up = undoPathFor(projectPath);
  let stack: Array<{ label: string; at: string; project: VideoProject }> = [];
  if (vfs.exists(`/${up}`)) {
    try {
      const parsed = JSON.parse(vfs.readText(`/${up}`));
      if (Array.isArray(parsed)) stack = parsed;
    } catch {
      stack = [];
    }
  }
  stack.push({ label, at: new Date().toISOString(), project: JSON.parse(JSON.stringify(snapshot)) as VideoProject });
  if (stack.length > MAX_UNDO_SNAPSHOTS) stack = stack.slice(-MAX_UNDO_SNAPSHOTS);
  vfs.writeFile(`/${up}`, JSON.stringify(stack), { parents: true });
}

/** Restore the most recent undo snapshot for `projectPath`. */
export function popProjectUndo(vfs: Vfs, projectPath: string): { label: string; remaining: number; project: VideoProject } | null {
  const up = undoPathFor(projectPath);
  if (!vfs.exists(`/${up}`)) return null;
  try {
    const stack = JSON.parse(vfs.readText(`/${up}`)) as Array<{ label: string; at: string; project: VideoProject }>;
    if (!Array.isArray(stack) || !stack.length) return null;
    const last = stack.pop()!;
    vfs.writeFile(`/${up}`, JSON.stringify(stack), { parents: true });
    writeVideoProject(vfs, projectPath, last.project);
    return { label: last.label, remaining: stack.length, project: last.project };
  } catch {
    return null;
  }
}

/** List all valid `oaiy-video-project` `project.json` paths present in the workspace VFS. */
export function findProjectFiles(vfs: Vfs): string[] {
  return listProjectJsonFiles(vfs).filter((pp) => readVideoProject(vfs, pp) !== null);
}

function listProjectJsonFiles(vfs: Vfs): string[] {
  try {
    const walked = vfs.walk('/', { includeIgnored: false, limit: 5000 }).entries;
    return walked
      .filter((e) => e.type === 'file' && /(?:^|\/)project\.json$/i.test(cleanPath(e.path)))
      .map((e) => cleanPath(e.path));
  } catch {
    return [];
  }
}

function rewritePath(value: string | undefined, fromKey: string, toKey: string): { next: string | undefined; changed: boolean } {
  if (!value) return { next: value, changed: false };
  const norm = cleanPath(value);
  if (norm === fromKey) return { next: toKey, changed: true };
  if (norm.startsWith(`${fromKey}/`)) return { next: `${toKey}/${norm.slice(fromKey.length + 1)}`, changed: true };
  return { next: value, changed: false };
}

/**
 * Remap all file and folder path references across every `project.json` in the VFS
 * after a file or folder rename/move (`fromKey` -> `toKey`).
 */
export function remapProjectPaths(vfs: Vfs, fromKey: string, toKey: string): { updatedProjects: string[]; updatedRefs: number } {
  const from = cleanPath(fromKey);
  const to = cleanPath(toKey);
  if (!from || !to || from === to) return { updatedProjects: [], updatedRefs: 0 };
  const updatedProjects: string[] = [];
  let updatedRefs = 0;

  for (const pp of listProjectJsonFiles(vfs)) {
    const proj = readVideoProject(vfs, pp);
    if (!proj) continue;
    let hits = 0;
    const apply = (cur: string | undefined): string | undefined => {
      const r = rewritePath(cur, from, to);
      if (r.changed) hits++;
      return r.next;
    };
    proj.outputPath = apply(proj.outputPath) ?? proj.outputPath;
    proj.previewPath = apply(proj.previewPath) ?? proj.previewPath;
    proj.scriptPath = apply(proj.scriptPath);
    for (const c of proj.characters) c.referenceImage = apply(c.referenceImage);
    for (const p of proj.props) p.referenceImage = apply(p.referenceImage);
    for (const s of proj.scenes) {
      s.clipPath = apply(s.clipPath);
      s.storyboardImage = apply(s.storyboardImage);
      s.endStoryboardImage = apply(s.endStoryboardImage);
      s.startImage = apply(s.startImage);
      s.endImage = apply(s.endImage);
      if (s.dialogue) s.dialogue.audioPath = apply(s.dialogue.audioPath);
      if (s.history) {
        for (const h of s.history) h.clipPath = apply(h.clipPath);
      }
    }
    for (const a of proj.audioTracks) a.path = apply(a.path) ?? a.path;
    for (const o of proj.overlays) o.imagePath = apply(o.imagePath);
    if (hits > 0) {
      writeVideoProject(vfs, pp, proj);
      updatedProjects.push(pp);
      updatedRefs += hits;
    }
  }
  return { updatedProjects, updatedRefs };
}

/** Find any `project.json` files still referencing `targetKey` (used to warn on `delete_file`). */
export function findProjectReferences(vfs: Vfs, targetKey: string): Array<{ projectPath: string; items: string[] }> {
  const target = cleanPath(targetKey);
  if (!target) return [];
  const matches = (p: string | undefined): boolean => {
    if (!p) return false;
    const n = cleanPath(p);
    return n === target || n.startsWith(`${target}/`);
  };
  const out: Array<{ projectPath: string; items: string[] }> = [];
  for (const pp of listProjectJsonFiles(vfs)) {
    const proj = readVideoProject(vfs, pp);
    if (!proj) continue;
    const items: string[] = [];
    for (const c of proj.characters) if (matches(c.referenceImage)) items.push(`character:${c.name}`);
    for (const p of proj.props) if (matches(p.referenceImage)) items.push(`prop:${p.name}`);
    for (const s of proj.scenes) {
      if (matches(s.clipPath)) items.push(`scene:${s.id}(clip)`);
      if (matches(s.storyboardImage)) items.push(`scene:${s.id}(storyboard)`);
      if (matches(s.endStoryboardImage)) items.push(`scene:${s.id}(endStoryboard)`);
      if (matches(s.startImage)) items.push(`scene:${s.id}(startImage)`);
      if (matches(s.endImage)) items.push(`scene:${s.id}(endImage)`);
      if (matches(s.dialogue?.audioPath)) items.push(`scene:${s.id}(dialogue)`);
    }
    for (const a of proj.audioTracks) if (matches(a.path)) items.push(`audio:${a.id}`);
    for (const o of proj.overlays) if (matches(o.imagePath)) items.push(`overlay:${o.id}`);
    if (items.length) out.push({ projectPath: pp, items });
  }
  return out;
}

/** Upsert or remove an audio/SFX track in `project.audioTracks`. */
export function upsertAudioTrack(project: VideoProject, track: ProjectAudioTrack): ProjectAudioTrack {
  const clean: ProjectAudioTrack = { ...track, id: track.id.trim() || slug(track.path.split('/').pop() || 'audio'), path: cleanPath(track.path) };
  const idx = project.audioTracks.findIndex((t) => t.id.toLowerCase() === clean.id.toLowerCase());
  if (idx >= 0) project.audioTracks[idx] = { ...project.audioTracks[idx]!, ...clean };
  else project.audioTracks.push(clean);
  return clean;
}

/** Format a compact, exact timeline overview with cumulative start/end times and revision counts. */
export function formatProjectSummary(project: VideoProject, projectPath: string): string {
  const lines: string[] = [
    `Project: ${project.title} (/${projectPath})`,
    `Config: ${project.fps} fps${project.width && project.height ? `, ${project.width}×${project.height}` : ''}${project.background ? `, bg ${project.background}` : ''}, revision budget ${project.revisionBudget}/scene, output /${project.outputPath}`,
  ];
  if (project.style) lines.push(`Style: ${project.style}`);
  if (project.characters.length) {
    lines.push(`Characters: ${project.characters.map((c) => `${c.name}${c.voice ? ` (voice: ${c.voice})` : ''}${c.referenceImage ? ` [/${c.referenceImage}]` : ''}`).join('; ')}`);
  }
  if (project.props.length) {
    lines.push(`Props: ${project.props.map((p) => `${p.name}${p.referenceImage ? ` [/${p.referenceImage}]` : ''}`).join('; ')}`);
  }
  let cursor = 0;
  let prevDur = 0;
  lines.push(`Scenes (${project.scenes.length}):`);
  for (let i = 0; i < project.scenes.length; i++) {
    const s = project.scenes[i]!;
    if (s.disabled) {
      lines.push(`  [${i}] ${s.id} [DISABLED] ${s.clipPath ? `/${s.clipPath}` : '(no clip)'}`);
      continue;
    }
    const dur = sceneRenderedDuration(s);
    const hasOverlap = prevDur > 0 && s.transition && s.transition !== 'cut';
    const overlap = hasOverlap ? Math.min(prevDur * 0.45, dur * 0.45, Math.max(0, s.transitionDuration ?? 0.35)) : 0;
    const start = Math.max(0, cursor - overlap);
    const end = start + dur;
    cursor = end;
    prevDur = dur;
    const flags = [
      s.status,
      `rev ${s.revisions}/${project.revisionBudget}`,
      s.storyboardImage ? `concept:/${s.storyboardImage}` : '',
      s.endStoryboardImage ? `endConcept:/${s.endStoryboardImage}` : '',
      s.endImage ? `end:/${s.endImage}` : '',
      s.seed !== undefined ? `seed ${s.seed}` : '',
      s.trimStart || s.trimEnd ? `trim ${s.trimStart ?? 0}–${s.trimEnd ?? 'end'}s` : '',
      s.speed && s.speed !== 1 ? `${s.speed}×` : '',
      s.reverse ? 'rev-play' : '',
      s.mute ? 'muted' : '',
      s.crop ? 'crop' : '',
      s.zoom ? `zoom ${s.zoom.start ?? 1}→${s.zoom.end ?? 1}` : '',
      s.rotate ? `rot ${s.rotate}°` : '',
      s.flip ? `flip:${s.flip}` : '',
      s.adjust ? 'graded' : '',
      s.holdStart ? `holdStart +${s.holdStart}s` : '',
      s.holdEnd ? `holdEnd +${s.holdEnd}s` : '',
      s.transition && s.transition !== 'cut' ? `${s.transition} ${s.transitionDuration ?? 0.35}s` : '',
      s.lastCheck?.lipsync ? `lipsync:${s.lastCheck.lipsync}(${s.lastCheck.lipsyncScore ?? '?'})` : '',
      s.dialogue?.text ? `"${s.dialogue.text.slice(0, 36)}${s.dialogue.text.length > 36 ? '…' : ''}"` : '',
    ].filter(Boolean).join(', ');
    lines.push(`  [${i}] ${s.id} ${round(start)}–${round(end)}s (${round(dur)}s) ${s.clipPath ? `/${s.clipPath}` : '(no clip)'} — ${flags}`);
  }
  lines.push(`Estimated total duration: ${round(cursor)} s`);
  if (project.audioTracks.length) {
    lines.push(`Audio tracks (${project.audioTracks.length}):`);
    for (const a of project.audioTracks) {
      const where = a.atClip !== undefined
        ? `@${a.atClip}:${a.anchor ?? 'start'}${a.offset ? `${a.offset >= 0 ? '+' : ''}${a.offset}s` : ''}${a.alignPeak ? ' [peak-sync]' : ''}`
        : `at ${a.at ?? 0}s`;
      lines.push(
        `  - ${a.id} (${a.kind})${a.muted ? ' [MUTED]' : ''} /${a.path} ${where}` +
        `${a.volume !== undefined ? ` vol=${a.volume}` : ''}` +
        `${a.speed && a.speed !== 1 ? ` ${a.speed}×` : ''}` +
        `${a.reverse ? ' rev' : ''}` +
        `${a.pan ? ` pan=${a.pan}` : ''}` +
        `${a.loop ? ' loop' : ''}` +
        `${a.duck !== undefined ? ` duck=${a.duck}` : ''}`,
      );
    }
  }
  if (project.overlays.length) {
    lines.push(`Overlays (${project.overlays.length}):`);
    for (const o of project.overlays) {
      const where = o.atClip !== undefined
        ? `@${o.atClip}:${o.anchor ?? 'start'}${o.offset ? `${o.offset >= 0 ? '+' : ''}${o.offset}s` : ''}${o.duration ? ` (${o.duration}s)` : ''}`
        : `${o.start ?? 0}–${o.end ?? (o.duration !== undefined ? round((o.start ?? 0) + o.duration) : 'end')}s`;
      const desc = o.kind === 'text'
        ? `"${(o.text ?? '').slice(0, 42)}${(o.text ?? '').length > 42 ? '…' : ''}" (${o.position ?? 'bottom'})`
        : `/${o.imagePath ?? ''}`;
      lines.push(`  - ${o.id} (${o.kind})${o.disabled ? ' [DISABLED]' : ''} ${desc} ${where}`);
    }
  }
  return lines.join('\n');
}
