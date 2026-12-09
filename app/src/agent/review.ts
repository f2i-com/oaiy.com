/**
 * The review of pictures made for a scripted video. A picture saved in a
 * story's folder (one with a script.md in it or above it) is shown to the model
 * with its reference images and its part of the script, and waits for a
 * verdict (review_frame) before another picture is made; a frame that has not
 * passed is not animated. Verdicts are kept in `.oaiy/reviews.json` by
 * the picture's content, so they hold across chats and sub-agents, and a
 * picture made again waits for a new one.
 */
import type { Vfs } from '../vfs/vfs';

export const REVIEWS_FILE = '/.oaiy/reviews.json';
/** Tries at one picture before the best one is taken. */
export const MAX_REDOS = 3;
/** Tries at one video clip before the best one is taken (clips take longer to render). */
export const MAX_VIDEO_REDOS = 2;
/** Reviews without a verdict before a picture or clip may be taken without one. */
export const MAX_REVIEW_FAILURES = 2;
/** Default number of evenly spaced frames split out when verifying a video clip. */
export const DEFAULT_VIDEO_REVIEW_FRAMES = 6;

export const FRAME_KINDS = ['start', 'end', 'background', 'character', 'prop', 'storyboard'] as const;
export type FrameKind = (typeof FRAME_KINDS)[number];

export interface Review {
  /** The picture or clip's content when it was made. */
  hash: string;
  verdict: 'waiting' | 'pass' | 'redo';
  /** Whether this entry is for a picture (default/omitted) or a video clip. */
  media?: 'image' | 'video';
  /** How many times it was sent back. */
  redos: number;
  /** Reviews that ended without a verdict. */
  failures?: number;
  kind?: FrameKind;
  shot?: string;
  scene?: string;
  /** The reference images a picture was made from. */
  references?: string[];
  /** Video metadata recorded when a clip is generated, used by review_video. */
  prompt?: string;
  startImage?: string;
  endImage?: string;
  say?: string;
  soundtrack?: string;
  model?: string;
  /** Extracted review frame paths & optional contact sheet saved during review_video. */
  sampledFrames?: string[];
  contactSheet?: string;
  /** The reviewer's findings, or what is still off in a picture or clip taken as it is. */
  notes?: string;
  /** The user flagged it: it is made again, never taken as it is. */
  flagged?: boolean;
  /** What the try before it was sent back for (by the reviewer or the user): the review checks it is fixed. */
  fix?: string;
}
export type Reviews = Record<string, Review>;

/** The user says a picture is wrong: it is sent back, whatever its review said, until it is made again. */
export function flagPicture(vfs: Vfs, path: string, reason: string): void {
  const reviews = readReviews(vfs);
  const before = reviews[path];
  reviews[path] = {
    ...(before ?? {}),
    hash: contentHash(vfs.readBytes(`/${path}`)),
    verdict: 'redo',
    redos: before?.redos ?? 0,
    flagged: true,
    notes: reason.trim() ? `flagged by the user: ${reason.trim()}` : 'flagged by the user, without saying why',
  };
  writeReviews(vfs, reviews);
}

/** A person in a picture, as the reviewer counted them. */
export interface PersonCount {
  who: string;
  heads: number;
  arms: number;
  hands: number;
  legs: number;
  /** Whether they match their reference image. */
  matches: 'yes' | 'no' | 'no reference';
}

/** What is impossible in the reviewer's counts: a pass with any of these is refused. */
export function countProblems(people: PersonCount[]): string[] {
  const problems: string[] = [];
  for (const p of people) {
    if (p.heads !== 1) problems.push(`${p.who} has ${p.heads} heads`);
    if (p.arms > 2) problems.push(`${p.who} has ${p.arms} arms`);
    if (p.hands > 2) problems.push(`${p.who} has ${p.hands} hands`);
    if (p.hands > p.arms) problems.push(`${p.who} has more hands (${p.hands}) than arms (${p.arms})`);
    if (p.legs > 2) problems.push(`${p.who} has ${p.legs} legs`);
    if (p.matches === 'no') problems.push(`${p.who} does not match their reference`);
  }
  return problems;
}

/** FNV-1a over the bytes, with the length: enough to tell a picture from the one made again. */
export function contentHash(bytes: Uint8Array): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return `${(h >>> 0).toString(16).padStart(8, '0')}-${bytes.length}`;
}

/** The folder of the scripted video a picture belongs to: the nearest with a script.md or project.json. */
export function storyFolder(vfs: Vfs, path: string): string | null {
  const parts = path.replace(/^\/+/, '').split('/').slice(0, -1);
  for (let n = parts.length; n >= 0; n--) {
    const dir = parts.slice(0, n).join('/');
    if (vfs.exists(dir ? `/${dir}/script.md` : '/script.md') || vfs.exists(dir ? `/${dir}/project.json` : '/project.json')) return dir;
  }
  return null;
}

export function readReviews(vfs: Vfs): Reviews {
  try {
    const parsed = JSON.parse(vfs.readText(REVIEWS_FILE)) as Record<string, Partial<Review>>;
    return Object.fromEntries(
      Object.entries(parsed).filter(([, r]) => typeof r?.hash === 'string' && (r.verdict === 'waiting' || r.verdict === 'pass' || r.verdict === 'redo')),
    ) as Reviews;
  } catch {
    return {};
  }
}

export function writeReviews(vfs: Vfs, reviews: Reviews): void {
  vfs.writeFile(REVIEWS_FILE, `${JSON.stringify(reviews, null, 2)}\n`, { parents: true });
}

/** The review of the picture at `path` as it is now (none when it was made again or changed since). */
export function reviewOf(vfs: Vfs, reviews: Reviews, path: string): Review | undefined {
  const r = reviews[path];
  if (!r || !vfs.exists(`/${path}`)) return undefined;
  return r.hash === contentHash(vfs.readBytes(`/${path}`)) ? r : undefined;
}

/** Structured motion/transition/artifact assessment for a reviewed video clip. */
export interface VideoCheck {
  motion: 'good' | 'frozen' | 'jumpy' | 'wrong';
  transition: 'good' | 'missed_start' | 'missed_end' | 'abrupt' | 'no_target';
  artifacts: string;
}

/** Issues that prevent a video clip from passing review. */
export function videoVerdictProblems(check: VideoCheck, opts: { hasStart: boolean; hasEnd: boolean }): string[] {
  const problems: string[] = [];
  if (check.motion === 'frozen') problems.push('video motion is frozen or nearly static');
  if (check.motion === 'wrong') problems.push('video performs the wrong action for the prompt/shot');
  if (check.motion === 'jumpy') problems.push('video motion is broken or jumpy');
  if (opts.hasStart && check.transition === 'missed_start') problems.push('opening frame does not match start_image');
  if (opts.hasEnd && check.transition === 'missed_end') problems.push('clip fails to animate cleanly to end_image');
  const art = check.artifacts.trim();
  const clean = !art || /^(nothing|none|no|n\/a|clean)\.?$/i.test(art);
  if (!clean) problems.push(`artifacts: ${art}`);
  return problems;
}

/** Pictures still waiting for a verdict. */
export function awaitingReview(vfs: Vfs, reviews: Reviews): string[] {
  return Object.keys(reviews).filter((p) => reviews[p].media !== 'video' && reviews[p].verdict === 'waiting' && reviewOf(vfs, reviews, p));
}

/** What to check across the split frames of a generated video clip. */
export function videoChecklist(opts: { hasStart: boolean; hasEnd: boolean; hasSpeech: boolean; hasScript: boolean }): string {
  const items = [
    '1. Motion & timing: compare the frames in chronological order (#1 first → middle frames → last). The subject must actually animate cleanly from frame to frame (not stay frozen/static, not loop weirdly, not cut abruptly unless asked).',
    opts.hasStart && opts.hasEnd
      ? '2. Start-to-end transition: frame #1 must match the start_image, the intermediate frames must show a physically plausible step-by-step path (no teleporting, sudden snap on the last frame, or morphing through empty air), and the final frame must land cleanly on the end_image.'
      : opts.hasStart
        ? '2. Start-frame continuity: frame #1 must match the start_image, and the character/setting/lighting/clothes must stay consistent as the action develops forward (no drifting into a different person or room).'
        : '2. Visual consistency: the character, outfit, props, lighting and setting must stay consistent across all frames from start to finish.',
    '3. Anatomy, faces & unwanted text across EVERY frame: check each person or animal in EVERY sampled frame — count heads, arms, hands, legs (4 legs for quadrupeds, never 5-6 mid-stride!), and check faces/eyes/mouths for warping, melting, duplicates, severed props, or ANY unwanted burnt-in subtitles, captions, bottom text bars, stray text, or watermarks (unwanted subtitles/captions MUST fail review unless explicitly requested!).',
    opts.hasSpeech
      ? '4. Talking close-up, expression & lip-sync: the clip MUST be a solo close-up of ONLY the single speaker\'s face (no wide two-shots or second faces that confuse who is talking!), with expressive face and natural mouth movement across the spoken beat.'
      : '4. Action & comedy/expression beats: the described action, camera movement, and facial reaction beats actually land in order (not flat/wooden when an expressive reaction or gag was asked for).',
    '5. Audio note: frames show visuals only (you cannot hear the audio track). Check the reported audio stream metadata (present vs silent) matches the clip goal; if a silent shot has an unwanted audio track, mention that `audio: false` (or muting in media_compose) can avoid stray generated noise.',
  ];
  if (opts.hasScript) {
    items.unshift("0. Style & script fit: every sampled frame stays in the script's Style and fits this shot's place in the story.");
  }
  return items.join('\n');
}

/** A part of the script under a heading (## Premise, ### Shot 3 …), up to the next heading as high or higher. */
function section(lines: string[], heading: RegExp): string | null {
  const isHeading = (l: string) => /^#{1,6}\s/.test(l);
  const level = (l: string) => /^#+/.exec(l)![0].length;
  const start = lines.findIndex((l) => isHeading(l) && heading.test(l.replace(/^#+\s*/, '')));
  if (start < 0) return null;
  let end = start + 1;
  while (end < lines.length && !(isHeading(lines[end]) && level(lines[end]) <= level(lines[start]))) end++;
  return lines.slice(start, end).join('\n').trim();
}

function clip(text: string | null, max: number): string | null {
  if (!text) return null;
  return text.length > max ? `${text.slice(0, max).trimEnd()}…` : text;
}

/** The parts of the script a picture is checked against: the premise, and its scene, shot, characters or props. */
export function scriptExcerpt(script: string, kind: FrameKind | undefined, shot?: string, scene?: string): string {
  const lines = script.split(/\r?\n/);
  const parts: Array<string | null> = [clip(section(lines, /^Premise\b/i), 800), clip(section(lines, /^Style\b/i), 600)];
  if (kind === 'character') parts.push(clip(section(lines, /^Characters\b/i), 2000));
  if (kind === 'prop') parts.push(clip(section(lines, /^Props\b/i), 1500));
  const shotText = shot ? section(lines, new RegExp(`^Shot\\s+${shot.replace(/[^\w]/g, '')}\\b`, 'i')) : null;
  const sceneNo = scene ?? (shotText ? /scene\s+(\d+)/i.exec(shotText.split('\n')[0])?.[1] : undefined);
  if (sceneNo) {
    const whole = section(lines, new RegExp(`^Scene\\s+${sceneNo.replace(/[^\w]/g, '')}\\b`, 'i'));
    // The scene's own lines, without its shots.
    parts.push(clip(whole ? whole.split(/\r?\n(?=#{3,}\s)/)[0] : null, 1200));
  }
  parts.push(clip(shotText, 1500));
  if (shot && !shotText) parts.push(`(No "### Shot ${shot}" heading was found in the script: compare with its shot there yourself.)`);
  return parts.filter(Boolean).join('\n\n');
}

/** What to check in a picture of each kind: first of all, the video's art style. */
export function checklist(kind: FrameKind | undefined): string {
  return `It is in the script's Style (the medium, art style, line, shading and palette of its Style line): a cartoon or anime video's pictures are drawn in that style, not photographic, and a realistic one's are photographic, not drawn; a background fits the style of the characters who will stand in it. ${checkKind(kind)}`;
}

function checkKind(kind: FrameKind | undefined): string {
  const unbroken = [
    'and nothing is wrong in it. Inspect it part by part, zoomed in, hunting for mistakes: a picture can look right at a glance and still be wrong.',
    '1. Bodies: for each person, count their heads, arms, hands, legs and feet, and follow each limb to where it joins the body: every one belongs to that person, joins at the right place and bends the right way; none is extra, missing, doubled, floating, or growing from someone or something else. Count the fingers on each visible hand (five), and look at the eyes, teeth and ears.',
    "2. Faces: each is whole and even, and is the character's own face from their reference, not a stranger's or a blend of two people.",
    '3. Consistency: every character\'s hair, clothes (colours, patterns, layers), accessories and build — and any object/fixture character (e.g. a talking fridge, robot, appliance) — match their reference, and every prop matches its reference.',
    '4. Out of place: nothing is duplicated, cut in half, melted into something else, floating, the wrong size for what is around it, or lit from another direction; there is no stray text, sign, logo or watermark; nothing is there that the script does not put there.',
    '5. Continuity & quality: compare with any attached earlier frames and background — the room layout, fixed furniture/appliances, lighting, time of day, character outfits/scale, and story beat must make logical visual sense from the previous shot, with crisp composition and no glaring distortion.',
  ].join('\n');
  switch (kind) {
    case 'character':
      return `It shows only this character (person, animal, or sentient/character object such as a talking fridge or robot), full length/whole object, facing the camera with a neutral expression, on a blank white background; they look as the script describes them (face/design, age, build, hair/colour, clothes/features); when it was made from a picture of a real person (one of its reference images, the user's picture), it is recognisably that person, restyled but not replaced: the same face shape and features, hair, skin tone and build, anything distinctive kept; ${unbroken}`;
    case 'prop':
      return `It shows only the prop, alone on a blank white background, as the script describes it (shape, size, colour, material, markings); a prop is a non-living object: a picture of a body part (a hand, a face), a person or an animal is not a prop, and is sent back; ${unbroken}`;
    case 'background':
      return `It is the scene's place as its Background line says (the setting, its light and time of day, the fixtures that stay in it), with no people in it; a place seen in an earlier scene looks the same as its background there; if any character or key prop is a room fixture (e.g. a talking fridge in a kitchen), the background MUST either match that character/prop's passed reference image or leave its space clearly empty — never invent a different conflicting version of that fixture; ${unbroken}`;
    case 'storyboard':
      return `It is a rough concept storyboard image mapping a shot's planned camera angle, framing, and motion stage (start or end pose) in the script's Style (a blocking guide only, never animated directly); check that the camera framing, characters/objects, and story beat match the script cleanly, and for any shot with Dialogue verify it is framed as a solo close-up of ONLY the speaking character's face.`;
    case 'end':
      return `It is the shot's start frame edited into its target ending state: the same place, people, clothes, props and light, with only what the shot's motion changes different, matching both the End frame line and any attached end-stage storyboard concept (where everyone is now, their poses and expressions, the framing); every character still matches their reference (face, hair, build, clothes); call out any stray clutter/artifacts or stray text/subtitles to remove with edit_image before animating; it fits the story at this point; ${unbroken}`;
    default:
      return `Every character in it matches their reference image (face/design, hair, build, clothes) and every prop its reference; the place matches the scene's background and the previous clip's last frame / earlier shots; if a storyboard concept is attached, the composition matches its planned framing; it shows what the shot's Start frame line says (who is in view and where, their poses, their expressions as the moment calls for, the framing; for ANY shot with Dialogue it MUST be a solo close-up of ONLY the speaker's face facing camera with mouth clearly visible — never a wide shot and never a second person in frame!); specifically flag any unwanted extra objects, duplicate fixtures/props, stray text/subtitles, or clutter that should be removed with edit_image before animating; it makes visual and story sense after the previous shot; ${unbroken}`;
  }
}
