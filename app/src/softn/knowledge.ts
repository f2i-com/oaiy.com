/**
 * The SoftN reference the agent works from, and a harness around it: a map of
 * what there is, reading by topic, the exact reference for components, a
 * search across all of it, and complete example apps to read or copy.
 *
 * Sources (generated, Apache-2.0, see scripts/generate-softn-knowledge.mjs):
 * SoftN Studio's writing guide and agent knowledge, softn.com's published
 * guides, and apps from softn.com's catalogue. The large parts load on first
 * use; main.ts warms them after start so they are cached for offline use.
 */
import { unzipSync, zipSync, strToU8 } from 'fflate';
import type { Vfs } from '../vfs/vfs';
import { COMPONENT_INDEX, DOC_INDEX } from './knowledge/index.generated';
import webStartersGuide from './web-starters.md?raw';
import { SOFTN_FULLSTACK_SQLITE, appFiles, handlersIn, importSoftn, isAppPagePath, isWebApp, type Finding } from './softn';
import type { SoftnExample } from './knowledge/examples.generated';

const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');

/** One of OAIY's own starters, from its files. */
function starter(slug: string, name: string, description: string, tags: string[], files: Array<[string, string]>): SoftnExample {
  const bytes = zipSync(Object.fromEntries(files.map(([path, text]) => [path, strToU8(text.replaceAll('\r\n', '\n'))])), { level: 6 });
  let binary = '';
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return { slug, name, description, tags: [...tags, 'starter'], files: files.map(([path]) => path).sort(), softn: btoa(binary) };
}

let fullstackStarterCache: SoftnExample | null = null;
const fullstackSqliteStarter = (): SoftnExample =>
  (fullstackStarterCache ??= starter('fullstack-sqlite', 'SQLite Tracker', 'Full-stack Container v2 app with an embedded JS backend and persistent XDB SQLite database.', ['Full-Stack SQLite', 'web app'], SOFTN_FULLSTACK_SQLITE));

/** The React + PHP + SQLite starter: starters/react-php, as it is on disk. */
let reactPhpCache: Promise<SoftnExample> | null = null;
function reactPhpStarter(): Promise<SoftnExample> {
  const sources = import.meta.glob('../../starters/react-php/**/*', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
  reactPhpCache ??= Promise.all(Object.entries(sources).map(async ([path, load]) => [path.replace(/^.*\/react-php\//, ''), await load()] as [string, string])).then((files) =>
    starter('react-php', 'Repair Desk', 'React screens (TSX), a PHP API and a persistent XDB SQLite database, in one app.', ['React + PHP', 'web app'], files));
  // (a file that did not arrive is asked for again the next time, and does not take every other example with it for good)
  reactPhpCache.catch(() => (reactPhpCache = null));
  return reactPhpCache;
}

/** The app whose agents ask AI models through OAIY: starters/two-agents, with the client every such app has (platform/protocol). */
let twoAgentsCache: Promise<SoftnExample> | null = null;
function twoAgentsStarter(): Promise<SoftnExample> {
  const sources = import.meta.glob('../../starters/two-agents/*', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
  twoAgentsCache ??= Promise.all([
    import('../../../platform/protocol/clients/javascript/oaiy-agents.js?raw').then((m): [string, string] => ['oaiy-agents.js', m.default]),
    ...Object.entries(sources).map(async ([path, load]): Promise<[string, string]> => [path.replace(/^.*\/two-agents\//, ''), await load()]),
  ]).then((files) => starter('two-agents', 'Rock Paper Scissors', 'Two AI models play each other through OAIY, each local or from a provider, with a spending limit and a replay.', ['AI agents'], files));
  twoAgentsCache.catch(() => (twoAgentsCache = null));
  return twoAgentsCache;
}

/**
 * The three small apps most asked for, whole: starters/kept-list (a form and a list that is kept), starters/calculator
 * (something worked out) and starters/timer (a time that runs). What goes wrong where a small model writes them from
 * nothing (keeping, ticking, deleting, adding up, going on after a pause) is in a file it need not touch; what is particular to an app is in the form and in app.js.
 */
let smallAppsCache: Promise<SoftnExample[]> | null = null;
function smallAppStarters(): Promise<SoftnExample[]> {
  const sources = import.meta.glob('../../starters/{kept-list,calculator,timer}/*', { query: '?raw', import: 'default' }) as Record<string, () => Promise<string>>;
  smallAppsCache ??= Promise.all(Object.entries(sources).map(async ([path, load]) => [path.split('/').slice(-2), await load()] as const)).then((all) => {
    const of = (slug: string) => all.filter(([[folder]]) => folder === slug).map(([[, file], text]): [string, string] => [file!, text]);
    return [
      starter('kept-list', 'Kept list', 'A form and a list that is kept: add, tick off, delete and add up. For to-dos, expenses, a guest list.', ['List', 'small app', 'web app'], of('kept-list')),
      starter('calculator', 'Work it out', 'Fields, a button and the answer. For sharing a bill, or a loan.', ['Calculator', 'small app', 'web app'], of('calculator')),
      starter('timer', 'Tea timer', 'A time that runs, with Start, Pause and Reset. For a countdown, work and break in turns, or a stopwatch with laps.', ['Timer', 'small app', 'web app'], of('timer')),
    ];
  });
  smallAppsCache.catch(() => (smallAppsCache = null));
  return smallAppsCache;
}

/** What of a small app is to be changed to make another of it: the files, as they are read once it is copied. */
/**
 * What the app.js of a small app takes, said once beside the copy. It stood in comments in that file, and Ajax copied
 * those word for word with each edit: of the change itself nothing was left ("old and new are identical").
 */
export const SMALL_APP_TAKES: Record<string, string> = {
  'kept-list': `In app.js: "key" is the name it is kept under, this app's own. "tick" is whether a row has a box. "line" is what a row shows. "summary" is what is worked out of all the rows, a line for each: put there what was asked to be shown, in place of "In all" and "Left to do". For example:
- of those not ticked yet: sum(rows.filter((row) => !row.done), 'amount')
- a sum for each of something: ...totals(rows, 'activity', 'minutes').map(([activity, n]) => \`\${activity}: \${n}\`)
- how many for each: the same without the third argument, totals(rows, 'activity')
Other lines it can have: sort: (a, b) => a.name.localeCompare(b.name); edit: true (an Edit on each row); search: true (a box to search); only: 'activity' (a choice to show one of them); ask: 'Are you sure?' (before a delete); buttons: { 'Remove what is done': (rows) => rows.filter((row) => !row.done) }.
Change one line at a time with edit_file: old_string is that line alone.`,
};

/** Whether the sums of an app made from the kept list are still those it came with. */
export const HAS_EXAMPLE_SUMS = (app: string): boolean => /In all: \$\{sum\(rows, '\w+'\)\}[\s\S]{0,20}Left to do: \$\{rows\.filter/.test(app);

export const SMALL_APP_FILES: Record<string, string[]> = { 'kept-list': ['index.html', 'app.js', 'manifest.json'], calculator: ['index.html', 'app.js', 'manifest.json'], timer: ['index.html', 'app.js', 'manifest.json'] };

const components = () => import('./knowledge/components.generated').then((m) => m.COMPONENT_REFERENCE);
const docs = () => import('./knowledge/docs.generated').then((m) => m.DOC_PAGES);
const examples = async () => {
  const [web, classic, reactPhp, twoAgents, small] = await Promise.all([import('./knowledge/web-starters.generated'), import('./knowledge/examples.generated'), reactPhpStarter(), twoAgentsStarter(), smallAppStarters()]);
  return [...small, ...web.WEB_STARTER_EXAMPLES, reactPhp, fullstackSqliteStarter(), twoAgents, ...classic.SOFTN_EXAMPLES];
};

/** Each component's events as its reference lists them ("Events …", then "- @name" lines), in lower case. */
let eventsOf: Promise<Map<string, Set<string>>> | null = null;
export function componentEvents(): Promise<Map<string, Set<string>>> {
  eventsOf ??= components().then((reference) => {
    const map = new Map<string, Set<string>>();
    for (const [name, text] of Object.entries(reference)) {
      const lines = text.split('\n');
      const at = lines.findIndex((l) => l.startsWith('Events'));
      const events = new Set<string>();
      for (let i = at + 1; at >= 0 && i < lines.length && lines[i].startsWith('- @'); i++) events.add(/^- @([A-Za-z0-9]+)/.exec(lines[i])![1].toLowerCase());
      map.set(name, events);
    }
    return map;
  });
  return eventsOf;
}

/**
 * Handlers a page writes on components that do not take them. The runtime drops
 * such a handler without a word: a `<Text @click={…}>` renders, looks like the
 * button it was meant as, and does nothing when clicked. A component with no
 * events at all is an error; one that has events but not this one a warning.
 */
export async function checkEvents(vfs: Vfs, root = ''): Promise<Finding[]> {
  if (isWebApp(vfs, root)) return [];
  const events = await componentEvents();
  const out: Finding[] = [];
  for (const [path, data] of appFiles(vfs, root)) {
    if (!isAppPagePath(path)) continue;
    for (const h of handlersIn(new TextDecoder().decode(data))) {
      const takes = events.get(h.tag);
      if (!takes || takes.has(h.event.toLowerCase())) continue;
      if (!takes.size) {
        const fix = /^(click|press|tap)$/i.test(h.event) ? ' Use <Button>, or put it inside a <Box @click={…}>.' : '';
        out.push({ level: 'error', file: path, message: `line ${h.line}: <${h.tag}> takes no events, so its @${h.event} never runs.${fix}` });
      } else {
        out.push({ level: 'warning', file: path, message: `line ${h.line}: <${h.tag}> has no @${h.event}, so it never runs; its events: ${[...takes].map((e) => `@${e}`).join(', ')}` });
      }
    }
  }
  return out;
}

/** Load everything once, so the service worker caches it for offline use. */
export function warmKnowledge(): void {
  void Promise.all([components(), docs(), examples()]).catch(() => {});
}

/** The writing guide's sections: "## Heading" blocks. */
function guideSections(guide: string): Array<{ title: string; text: string }> {
  return guide.split(/\n(?=## )/).map((block) => ({ title: block.split('\n')[0].replace(/^#+\s*/, ''), text: block }));
}

/** What the reference holds and how to reach it: softn_docs with no arguments. */
export async function docsMap(guide: string): Promise<string> {
  const groups = new Map<string, string[]>();
  for (const c of COMPONENT_INDEX) {
    if (!c.registered) continue;
    groups.set(c.category, [...(groups.get(c.category) ?? []), c.name]);
  }
  const list = await examples();
  return [
    'For Vanilla JavaScript, React and Vue, and for an app with a backend (PHP, JavaScript, TypeScript, Python, Rust) and SQLite, read softn_docs topic "web-starters" and install the matching softn_examples starter. For classic apps, use the project writing guide and component reference.',
    '',
    '## The writing guide (softn_docs topic "guide", or "guide#<words from a heading>")',
    ...guideSections(guide).filter((s) => s.title && !s.title.startsWith('#')).map((s) => `- ${s.title}`),
    '',
    '## Published guides (softn_docs topic "<slug>" or "<slug>#<section>")',
    ...DOC_INDEX.map((d) => `- ${d.slug}: ${d.title} (sections: ${d.sections.join(', ')})`),
    '',
    '## Components (softn_components names [...] for props, events and an example)',
    ...[...groups].map(([group, names]) => `- ${group}: ${names.join(', ')}`),
    '',
    '## Example apps (softn_examples name "<slug>" to see its files; file to read one; install_to to copy it into the project)',
    ...list.map((e) => `- ${e.slug}: ${e.name}: ${e.description}`),
    '',
    'softn_docs search "<words>" finds a term across the guide, the guides, the components and the example apps.',
  ].join('\n');
}

/** A guide section or a published guide by slug, optionally one section of it. */
export async function readTopic(topic: string, guide: string): Promise<{ ok: boolean; text: string }> {
  const [pagePart, sectionPart = ''] = topic.trim().replace(/^\/+/, '').split('#');
  if (norm(pagePart) === 'webstarters' || norm(pagePart) === 'guide' || norm(pagePart) === 'writingguide') {
    const content = norm(pagePart) === 'webstarters' ? webStartersGuide : guide;
    if (!sectionPart) return { ok: true, text: content };
    const want = sectionPart.toLowerCase();
    const hits = guideSections(content).filter((s) => s.title.toLowerCase().includes(want));
    if (hits.length) return { ok: true, text: hits.map((s) => s.text).join('\n\n') };
    return { ok: false, text: `No heading in ${pagePart} contains "${sectionPart}". Its sections: ${guideSections(content).map((s) => s.title).join('; ')}` };
  }
  const pages = await docs();
  const page = pages.find((p) => p.slug === pagePart) ?? pages.find((p) => norm(p.slug) === norm(pagePart) || norm(p.title) === norm(pagePart));
  if (!page) return { ok: false, text: `There is no guide "${pagePart}". Topics: "guide" (the writing guide) or one of: ${DOC_INDEX.map((d) => d.slug).join(', ')}. Or search.` };
  const sections = sectionPart ? page.sections.filter((s) => s.id === sectionPart || norm(s.title) === norm(sectionPart) || s.title.toLowerCase().includes(sectionPart.toLowerCase())) : page.sections;
  if (!sections.length) return { ok: false, text: `${page.slug} has no section "${sectionPart}". Its sections: ${page.sections.map((s) => s.id).join(', ')}.` };
  const text = `# ${page.title}\n${page.summary}\n\n${sections.map((s) => `## ${s.title} (#${s.id})\n${s.text}`).join('\n\n')}`;
  return { ok: true, text: text.length > 24_000 ? `${text.slice(0, 24_000)}\n… (cut; read one section with ${page.slug}#<section>)` : text };
}

export async function lookupComponents(names: string[]): Promise<{ ok: boolean; text: string }> {
  const reference = await components();
  const byNorm = new Map(Object.keys(reference).map((n) => [norm(n), n]));
  const found: string[] = [];
  const unknown: string[] = [];
  for (const raw of names.slice(0, 12)) {
    const name = byNorm.get(norm(raw.replace(/[<>/]/g, '')));
    if (name) found.push(reference[name]);
    else unknown.push(raw);
  }
  const parts = [...found];
  if (unknown.length) parts.push(`Not components: ${unknown.join(', ')}. The registered components are: ${COMPONENT_INDEX.filter((c) => c.registered).map((c) => c.name).join(', ')}.`);
  if (names.length > 12) parts.push('Only the first 12 names were looked up; ask again for the rest.');
  return { ok: found.length > 0, text: parts.join('\n\n') };
}

// --- search ------------------------------------------------------------------

interface Doc {
  /** How to open it. */
  ref: string;
  title: string;
  text: string;
}

const textDecoder = new TextDecoder();
let exampleFilesCache: Map<string, Record<string, Uint8Array>> | null = null;
async function exampleFiles(slug: string): Promise<Record<string, Uint8Array> | null> {
  exampleFilesCache ??= new Map();
  const cached = exampleFilesCache.get(slug);
  if (cached) return cached;
  const example = (await examples()).find((e) => e.slug === slug);
  if (!example) return null;
  const files = unzipSync(Uint8Array.from(atob(example.softn), (c) => c.charCodeAt(0)));
  exampleFilesCache.set(slug, files);
  return files;
}

const TEXT_FILE = /\.(ui|logic|py|sql|php|phtml|rs|toml|json|md|txt|xdb|wgsl|css|svg|html?|[cm]?js|jsx|ts|tsx|vue)$/i;

async function corpus(guide: string): Promise<Doc[]> {
  const out: Doc[] = [];
  for (const s of guideSections(webStartersGuide)) out.push({ ref: `softn_docs topic "web-starters#${s.title}"`, title: `Web starters: ${s.title}`, text: s.text });
  for (const s of guideSections(guide)) out.push({ ref: `softn_docs topic "guide#${s.title}"`, title: `Writing guide: ${s.title}`, text: s.text });
  for (const p of await docs()) for (const s of p.sections) out.push({ ref: `softn_docs topic "${p.slug}#${s.id}"`, title: `${p.title}: ${s.title}`, text: s.text });
  for (const [name, text] of Object.entries(await components())) out.push({ ref: `softn_components names ["${name}"]`, title: `Component ${name}`, text });
  for (const e of await examples()) {
    const files = await exampleFiles(e.slug);
    for (const [path, data] of Object.entries(files ?? {})) {
      if (!TEXT_FILE.test(path) || path.startsWith('vendor/') || path.startsWith('__softn_generated__/')) continue;
      out.push({ ref: `softn_examples name "${e.slug}" file "${path}"`, title: `Example ${e.slug}: ${path}`, text: textDecoder.decode(data) });
    }
  }
  return out;
}

/** A term matches at the start of a word ("play" in "play()", not in "display"). */
function termPattern(term: string): RegExp {
  return new RegExp(`(?:^|[^a-z0-9_])${term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'g');
}

function count(haystack: string, pattern: RegExp): number {
  pattern.lastIndex = 0;
  let n = 0;
  while (n < 50 && pattern.exec(haystack)) n++;
  return n;
}

/** Where the words are, best first, each with a snippet and how to open it. */
export async function searchKnowledge(query: string, guide: string, limit = 10): Promise<string> {
  const phrase = query.trim().toLowerCase();
  const terms = [...new Set(phrase.split(/[^\w@:#.<>-]+/).map((t) => t.replace(/^[<]+|[>]+$/g, '')).filter((t) => t.length > 1))];
  if (!terms.length) return 'Give some words to search for.';
  const patterns = terms.map(termPattern);
  const scored: Array<{ doc: Doc; score: number; at: number }> = [];
  for (const doc of await corpus(guide)) {
    const text = doc.text.toLowerCase();
    const title = doc.title.toLowerCase();
    let score = 0;
    let matched = 0;
    for (const pattern of patterns) {
      const inText = count(text, pattern);
      const inTitle = count(title, pattern);
      if (inText || inTitle) matched++;
      score += Math.min(inText, 10) + inTitle * 6;
    }
    if (!matched) continue;
    // Every word present counts for more than one word many times.
    score *= matched / terms.length;
    if (terms.length > 1 && text.includes(phrase)) score += 8;
    const first = patterns.map((p) => text.search(new RegExp(p.source))).filter((i) => i >= 0);
    const at = first.length ? Math.min(...first) : 0;
    scored.push({ doc, score, at });
  }
  scored.sort((a, b) => b.score - a.score);
  const hits = scored.slice(0, limit);
  if (!hits.length) return `Nothing matches "${query}". Try other words, or softn_docs with no arguments for the map.`;
  return [
    `${scored.length} places mention ${terms.map((t) => `"${t}"`).join(', ')}; the best ${hits.length}:`,
    ...hits.map(({ doc, at }, i) => {
      const start = Math.max(0, at - 100);
      const snippet = doc.text.slice(start, start + 260).replace(/\s+/g, ' ').trim();
      return `${i + 1}. ${doc.title}\n   ${start > 0 ? '…' : ''}${snippet}…\n   open: ${doc.ref}`;
    }),
  ].join('\n');
}

// --- examples ----------------------------------------------------------------

export async function listExamples(): Promise<string> {
  const list = await examples();
  return [
    'Complete SoftN apps from softn.com\'s catalogue. name "<slug>" lists an app\'s files with its manifest; add file "<path>" to read one; install_to "apps/<your app>" copies the app into that new folder (to run it in the preview, or start from it).',
    ...list.map((e) => `- ${e.slug}: ${e.name}: ${e.description} [${e.tags.join(', ')}] (${e.files.length} files)`),
  ].join('\n');
}

export async function describeExample(slug: string, file?: string): Promise<{ ok: boolean; text: string }> {
  const list = await examples();
  const example = list.find((e) => e.slug === slug) ?? list.find((e) => norm(e.slug) === norm(slug) || norm(e.name) === norm(slug));
  if (!example) return { ok: false, text: `There is no example "${slug}". The examples: ${list.map((e) => e.slug).join(', ')}.` };
  const files = (await exampleFiles(example.slug))!;
  if (file) {
    const key = file.replace(/^\/+/, '');
    const data = files[key];
    if (!data) return { ok: false, text: `${example.slug} has no file "${file}". Its files: ${Object.keys(files).filter((n) => !n.endsWith('/')).join(', ')}.` };
    if (!TEXT_FILE.test(key)) return { ok: true, text: `${example.slug}/${key} is a binary file (${data.byteLength.toLocaleString()} bytes); install the example to use it.` };
    const text = textDecoder.decode(data);
    return { ok: true, text: `${example.slug}/${key} (${text.split('\n').length} lines):\n${text.length > 40_000 ? `${text.slice(0, 40_000)}\n… (cut at 40,000 characters; install the example and read the file in parts)` : text}` };
  }
  const manifest = files['manifest.json'] ? textDecoder.decode(files['manifest.json']) : '(none)';
  return {
    ok: true,
    text: [
      `${example.name} (${example.slug}): ${example.description}`,
      'Files:',
      ...Object.entries(files).filter(([n]) => !n.endsWith('/')).map(([n, d]) => `  ${n} (${d.byteLength.toLocaleString()} bytes)`),
      '',
      `manifest.json:\n${manifest}`,
      '',
      `Read a file with softn_examples name "${example.slug}" file "<path>" (start with the manifest's main page and its logic).`,
    ].join('\n'),
  };
}

/** Folders that hold apps, by their names: an example goes inside one of these, and is any other new folder itself. */
const HOLDS_APPS = /^(?:apps?|projects?|examples?|samples?|demos?|src|softn|workspace)$/i;

/** Copy an example into the project: into the folder named, or in a new one inside it where that is there already or holds apps. Returns the folder. */
export async function installExample(vfs: Vfs, slug: string, parent: string): Promise<{ root: string; files: number; name: string; slug: string }> {
  const list = await examples();
  const example = list.find((e) => e.slug === slug) ?? list.find((e) => norm(e.slug) === norm(slug) || norm(e.name) === norm(slug));
  if (!example) throw new Error(`There is no example "${slug}". The examples: ${list.map((e) => e.slug).join(', ')}.`);
  return { ...importSoftn(vfs, Uint8Array.from(atob(example.softn), (c) => c.charCodeAt(0)), `${example.slug}.softn`, parent, !HOLDS_APPS.test(parent.split('/').pop() ?? '')), slug: example.slug };
}

/** The example apps, for choosing one to start from. */
export async function exampleCatalogue() {
  return (await examples()).map(({ slug, name, description, tags, files }) => ({ slug, name, description, tags, files }));
}

/** An example app's files, by path inside the app. */
export async function exampleBundle(slug: string): Promise<Array<[string, Uint8Array]>> {
  const files = await exampleFiles(slug);
  if (!files) throw new Error(`There is no example "${slug}".`);
  return Object.entries(files).filter(([path]) => !path.endsWith('/') && !path.split('/').includes('..'));
}
