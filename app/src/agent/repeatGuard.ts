/**
 * Escalating repeat-tool loop guard adapted from DeepSeek Harness (`@deepseek-ai/dsh-repeat-tool-reminder`).
 *
 * Tracks consecutive identical tool calls using deep key-sorted canonical JSON argument serialization
 * so reordered JSON properties still match identically. Injects escalating advisory reminders at
 * configurable thresholds (`[3, 5, 8]` by default):
 *   - First threshold (`3`): concise gentle reminder to analyze the previous result and vary approach.
 *   - Later thresholds (`5`, `8`): detailed reminder quoting tool name, consecutive count, and
 *     bounded (500-char) canonical argument preview.
 *
 * A call whose result is another each time is not a loop: "Next" clicked through a wizard shows a new page at every
 * click. So a repeat counts only where the result repeats too (`outcome.result`; without one, every repeat counts), until
 * a run has made nothing but the same few calls for far longer than any wizard has pages ([`FEW_STOP_COUNT`]).
 */
import type { ToolCall } from './protocol';

export interface RepeatGuardConfig {
  /** Consecutive-repeat counts that trigger escalating reminders (default `[3, 5, 8]`). */
  thresholds?: number[];
  /** Consecutive identical call count that hard-stops the run (default `max(8, last threshold)`). */
  hardStopThreshold?: number;
  /** Maximum characters of canonical arguments quoted in the detailed reminder (default 500). */
  argumentsPreviewChars?: number;
  /** Tool names transparent to the chain (neither increment nor reset). */
  exclude?: string[];
}

export const REPEAT_GUARD_DEFAULTS = {
  thresholds: [3, 5, 8] as const,
  argumentsPreviewChars: 500,
};

const GENTLE_REMINDER =
  'You are repeating the exact same tool call with identical arguments. ' +
  'Carefully analyze the previous result before calling again: if the task is ' +
  'not complete, try a different approach or different arguments instead of ' +
  'repeating the call.';

function detailedReminder(toolName: string, count: number, canonicalPreview: string): string {
  return (
    'Repeated tool call detected:\n' +
    `- tool: ${toolName}\n` +
    `- consecutive_calls: ${count}\n` +
    `- arguments: ${canonicalPreview}\n` +
    'The repeated calls are not making progress. Do not call this tool with ' +
    'these exact arguments again. Inspect the latest result and choose a ' +
    'different action, different arguments, or finish the task if enough ' +
    'evidence has been gathered.'
  );
}

/** Deep key-sort of parsed JSON so objects differing only in key order canonicalize identically. */
export function sortJsonValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortJsonValue);
  if (value !== null && typeof value === 'object') {
    const rec = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(rec).sort()) {
      sorted[key] = sortJsonValue(rec[key]);
    }
    return sorted;
  }
  return value;
}

/** Canonical string form of a tool call's arguments. */
export function canonicalizeArgs(args: unknown): string {
  try {
    return JSON.stringify(sortJsonValue(args));
  } catch {
    return String(args);
  }
}

function previewArguments(canonical: string, cap: number): string {
  if (canonical.length <= cap) return canonical;
  return `${canonical.slice(0, cap)}… (+${canonical.length - cap} more chars)`;
}

export interface RepeatReminder {
  tier: 'gentle' | 'detailed';
  kind?: 'consecutive' | 'cycle' | 'error-repeat' | 'read-repeat' | 'few-calls';
  hardStop?: boolean;
  count: number;
  toolName: string;
  message: string;
}

const READ_ONLY_OBSERVE_TOOLS = new Set([
  'read_file',
  'list_files',
  'file_info',
  'search_file',
  'grep',
  'glob',
  'view_image',
  'find_tools',
  'guide',
  'softn_docs',
  'softn_components',
  'softn_check',
  'softn_inspect',
  'page_check',
  'page_inspect',
  'preview_screenshot',
  'preview_viewport',
  'media_info',
  'inspect_video',
  'check_lipsync',
  'web_fetch',
  'web_search',
  'sqlite_list_databases',
  'sqlite_schema',
  'sqlite_query',
]);

/** Pure workspace/docs inspection tools whose output cannot change until a non-read-only tool runs. */
const STATIC_READ_TOOLS = new Set([
  'read_file',
  'list_files',
  'file_info',
  'search_file',
  'grep',
  'glob',
  'softn_docs',
  'softn_components',
]);

const TARGET_ERROR_TOOLS = new Set(['edit_file', 'apply_patch', 'write_file', 'code_run', 'sandbox_shell']);

const STATIC_READ_WARN_COUNT = 6;
const STATIC_READ_STOP_COUNT = 10;
const TARGET_ERROR_WARN_COUNT = 4;
const TARGET_ERROR_STOP_COUNT = 7;

/** Nothing but this many different calls, whatever they gave (a page polled whose words change): told after so many in a row, then stopped. */
const FEW_KEYS = 4;
const FEW_WARN_COUNT = 40;
const FEW_STOP_COUNT = 60;

const RECENT_RING_LIMIT = FEW_STOP_COUNT;

function normalizeErrorSig(text: string): string {
  return text
    .slice(0, 240)
    .replace(/\/\.oaiy\/spill\/[^\s\]]+/g, '/.oaiy/spill/<file>')
    .replace(/\d+/g, '#')
    .replace(/\s+/g, ' ')
    .trim();
}

function normPathLike(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  return raw.trim().replace(/\\/g, '/').replace(/^\/+/, '').replace(/\/+$/, '');
}

function normalizeCallArgsForGuard(call: Pick<ToolCall, 'name' | 'input'>): unknown {
  if (call.name === 'read_file' && call.input && typeof call.input === 'object') {
    const inp = call.input as Record<string, unknown>;
    const normalized: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(inp)) {
      if (k === 'force') continue;
      normalized[k] = v;
    }
    if (typeof inp.path === 'string') normalized.path = normPathLike(inp.path);
    const hasCharMode = typeof inp.char_start === 'number' || typeof inp.char_count === 'number';
    if (hasCharMode) {
      normalized.char_start = typeof inp.char_start === 'number' && Number.isFinite(inp.char_start) ? Math.max(0, Math.floor(inp.char_start)) : 0;
      normalized.char_count = typeof inp.char_count === 'number' && Number.isFinite(inp.char_count) ? Math.min(Math.max(1, Math.floor(inp.char_count)), 40_000) : 40_000;
    } else {
      normalized.offset = typeof inp.offset === 'number' && Number.isFinite(inp.offset) ? Math.max(1, Math.floor(inp.offset)) : 1;
      normalized.limit = typeof inp.limit === 'number' && Number.isFinite(inp.limit) ? Math.min(Math.max(1, Math.floor(inp.limit)), 400) : 400;
    }
    return normalized;
  }
  return call.input;
}

function isReadOnlyCall(call: Pick<ToolCall, 'name' | 'input'>): boolean {
  if (READ_ONLY_OBSERVE_TOOLS.has(call.name)) return true;
  if (call.name === 'softn_examples') {
    const installTo = (call.input as Record<string, unknown> | undefined)?.install_to;
    return typeof installTo !== 'string' || !installTo.trim();
  }
  return false;
}

function targetScopeOf(call: Pick<ToolCall, 'name' | 'input'>): string {
  const inp = call.input as Record<string, unknown> | undefined;
  if (!inp) return '';
  if (typeof inp.path === 'string') return normPathLike(inp.path);
  if (typeof inp.file === 'string') return normPathLike(inp.file);
  if (call.name === 'apply_patch' && typeof inp.patch === 'string') {
    const m = /^\*\*\* (?:Add|Update|Delete) File: (.+)$/m.exec(inp.patch);
    if (m?.[1]) return normPathLike(m[1]);
  }
  return '';
}

/** Whether two calls gave the same (one whose result is not known is taken to have). */
function sameResult(a: string | undefined, b: string | undefined): boolean {
  return a === undefined || b === undefined || a === b;
}

export class RepeatToolGuard {
  private readonly thresholds: number[];
  private readonly thresholdSet: Set<number>;
  private readonly hardStopThreshold: number;
  private readonly previewChars: number;
  private readonly excluded: Set<string>;
  private lastKey = '';
  private count = 0;
  /** What the consecutive calls gave so far: a result among them is a repeat too (a menu opened and closed in turn). */
  private lastResults = new Set<string>();
  private recent: Array<{ key: string; name: string; canonical: string; result?: string }> = [];
  private errorStreaks = new Map<string, number>();
  private targetErrorStreaks = new Map<string, number>();
  private staticReadStreaks = new Map<string, { count: number; result?: string }>();

  constructor(config: RepeatGuardConfig = {}) {
    const raw = config.thresholds ?? [...REPEAT_GUARD_DEFAULTS.thresholds];
    if (raw.length === 0) throw new Error('RepeatToolGuard: thresholds must not be empty');
    for (const v of raw) {
      if (!Number.isInteger(v) || v < 2) {
        throw new Error(`RepeatToolGuard: invalid threshold ${v} (must be integer >= 2)`);
      }
    }
    if (new Set(raw).size !== raw.length) {
      throw new Error('RepeatToolGuard: thresholds must not contain duplicates');
    }
    this.thresholds = [...raw].sort((a, b) => a - b);
    this.thresholdSet = new Set(this.thresholds);
    const defaultStop = Math.max(8, this.thresholds[this.thresholds.length - 1]!);
    const stopAt = config.hardStopThreshold ?? defaultStop;
    if (!Number.isInteger(stopAt) || stopAt < 2) {
      throw new Error(`RepeatToolGuard: invalid hardStopThreshold ${stopAt} (must be integer >= 2)`);
    }
    this.hardStopThreshold = stopAt;
    this.previewChars = config.argumentsPreviewChars ?? REPEAT_GUARD_DEFAULTS.argumentsPreviewChars;
    this.excluded = new Set(config.exclude ?? ['update_plan']);
  }

  /** Reset consecutive chain, cycle ring buffer, and error/read streaks (e.g. when a new user request starts). */
  reset(): void {
    this.lastKey = '';
    this.count = 0;
    this.lastResults.clear();
    this.recent = [];
    this.errorStreaks.clear();
    this.targetErrorStreaks.clear();
    this.staticReadStreaks.clear();
  }

  /** How many calls in a row, up to this one, were at most [`FEW_KEYS`] different ones. */
  private fewCalls(): number {
    const keys = new Set<string>();
    let n = 0;
    for (let i = this.recent.length - 1; i >= 0; i--) {
      keys.add(this.recent[i]!.key);
      if (keys.size > FEW_KEYS) break;
      n++;
    }
    return n;
  }

  /**
   * Observe one executed tool call and return an escalating reminder if a repeat or oscillating cycle threshold was crossed.
   * `outcome.result`: what the call gave, with what differs from time to time in the same result (its numbers) left out.
   */
  observe(call: Pick<ToolCall, 'name' | 'input'>, outcome?: { isError?: boolean; errorText?: string; mutated?: boolean; result?: string }): RepeatReminder | null {
    if (this.excluded.has(call.name)) return null;
    const canonical = canonicalizeArgs(normalizeCallArgsForGuard(call));
    const key = `${call.name}\0${canonical}`;
    const result = outcome?.result;
    if (key !== this.lastKey) this.lastResults.clear();
    const news = result !== undefined && this.lastResults.size > 0 && !this.lastResults.has(result);
    if (key === this.lastKey && !news) {
      this.count++;
    } else {
      this.lastKey = key;
      this.count = 1;
    }
    if (result !== undefined) this.lastResults.add(result);

    this.recent.push({ key, name: call.name, canonical, ...(result !== undefined ? { result } : {}) });
    if (this.recent.length > RECENT_RING_LIMIT) this.recent.shift();

    // Track repeated identical failing calls (across consecutive or intervening read-only calls) BEFORE consecutive threshold checks
    // so error streaks stay accurate and a hard-stopping error repeat isn't masked by a non-stopping consecutive reminder.
    let errorReminder: RepeatReminder | null = null;
    if (outcome?.isError) {
      const errSig = normalizeErrorSig(outcome.errorText ?? '');
      const errKey = `${key}\0${errSig}`;
      const errCount = (this.errorStreaks.get(errKey) ?? 0) + 1;
      this.errorStreaks.set(errKey, errCount);
      if (errCount === 3 || errCount >= 5) {
        errorReminder = {
          tier: 'detailed',
          kind: 'error-repeat',
          hardStop: errCount >= 5,
          count: errCount,
          toolName: call.name,
          message:
            `[OAIY] Repeated failing tool call detected across steps:\n` +
            `- tool: ${call.name}\n` +
            `- failed_repeats: ${errCount}\n` +
            `- arguments: ${previewArguments(canonical, this.previewChars)}\n` +
            `The same call keeps failing with the same error. Stop repeating it and change your approach or arguments based on the error message.`,
        };
      } else if (TARGET_ERROR_TOOLS.has(call.name)) {
        const target = targetScopeOf(call);
        const tKey = `${call.name}\0${target}\0${errSig}`;
        const tCount = (this.targetErrorStreaks.get(tKey) ?? 0) + 1;
        this.targetErrorStreaks.set(tKey, tCount);
        if (tCount === TARGET_ERROR_WARN_COUNT || tCount >= TARGET_ERROR_STOP_COUNT) {
          errorReminder = {
            tier: 'detailed',
            kind: 'error-repeat',
            hardStop: tCount >= TARGET_ERROR_STOP_COUNT,
            count: tCount,
            toolName: call.name,
            message:
              `[OAIY] Repeated failing ${call.name} attempts${target ? ` on /${target}` : ''} detected:\n` +
              `- failed_attempts: ${tCount}\n` +
              `- error: ${errSig}\n` +
              `Multiple attempts keep hitting the same error. Change your strategy instead of tweaking arguments around the same failing call, or explain what is blocking you.`,
          };
        }
      }
    } else if (!outcome?.isError && !isReadOnlyCall(call)) {
      // A non-read-only tool succeeded: clear error streaks, and clear static read streaks only when workspace state may have changed.
      this.errorStreaks.clear();
      this.targetErrorStreaks.clear();
      if (outcome?.mutated !== false) {
        this.staticReadStreaks.clear();
      }
    }

    // Track repeated identical static read-only calls across intervening read-only noise (never mutating workspace).
    // Strictly consecutive identical calls (`readCount === this.count`) are already handled by the consecutive chain above.
    let staticReadReminder: RepeatReminder | null = null;
    if (!outcome?.isError && STATIC_READ_TOOLS.has(call.name)) {
      const before = this.staticReadStreaks.get(key);
      const readCount = before && sameResult(before.result, result) ? before.count + 1 : 1;
      this.staticReadStreaks.set(key, { count: readCount, result });
      if (readCount > this.count && (readCount === STATIC_READ_WARN_COUNT || readCount >= STATIC_READ_STOP_COUNT)) {
        staticReadReminder = {
          tier: 'detailed',
          kind: 'read-repeat',
          hardStop: readCount >= STATIC_READ_STOP_COUNT,
          count: readCount,
          toolName: call.name,
          message:
            `[OAIY] Repeated unchanged workspace inspection detected:\n` +
            `- tool: ${call.name}\n` +
            `- repeats_without_changes: ${readCount}\n` +
            `- arguments: ${previewArguments(canonical, this.previewChars)}\n` +
            `Nothing in the workspace has changed between these calls. Stop re-reading the same file or search and edit the code, run a test, or explain what is blocking you.`,
        };
      }
    }

    if (errorReminder?.hardStop) return errorReminder;

    const few = this.fewCalls();
    if (few === FEW_WARN_COUNT || few >= FEW_STOP_COUNT) {
      return {
        tier: 'detailed',
        kind: 'few-calls',
        hardStop: few >= FEW_STOP_COUNT,
        count: few,
        toolName: call.name,
        message:
          `[OAIY] Your last ${few} tool calls were only the same few calls, again and again. ` +
          `If you are waiting for something, stop and say what for; if you are going through something long, do it in one step (code_run) or say how far you came.`,
      };
    }

    // 1. Exact consecutive identical calls (`A, A, A, ...`). Hard-stop once `hardStopThreshold` is reached so
    //    loops never go silent past the last reminder threshold.
    if (this.thresholdSet.has(this.count) || this.count >= this.hardStopThreshold) {
      const isHardStop = this.count >= this.hardStopThreshold;
      if (this.count === this.thresholds[0] && !isHardStop) {
        return {
          tier: 'gentle',
          kind: 'consecutive',
          count: this.count,
          toolName: call.name,
          message: `[OAIY] ${GENTLE_REMINDER}`,
        };
      }
      return {
        tier: 'detailed',
        kind: 'consecutive',
        ...(isHardStop ? { hardStop: true } : {}),
        count: this.count,
        toolName: call.name,
        message: `[OAIY] ${detailedReminder(call.name, this.count, previewArguments(canonical, this.previewChars))}`,
      };
    }

    // 2. Repeated identical failing call across intervening read-only inspection calls (non-stopping tier).
    if (errorReminder) return errorReminder;

    // 2b. Repeated identical static read-only call with no mutating tools in between.
    if (staticReadReminder?.hardStop) return staticReadReminder;

    // 3. Oscillating Period-2 (`ABABAB`), Period-3 (`ABCABCABC`), and Period-4 (`ABCDABCDABCD`) tool call cycles.
    for (const period of [2, 3, 4] as const) {
      const n = this.recent.length;
      if (n < period * 3) continue;
      const tail = this.recent.slice(n - period);
      // Skip degenerate all-equal tails (already handled by consecutive detector).
      if (new Set(tail.map((e) => e.key)).size < 2) continue;
      let cycles = 1;
      while (n - (cycles + 1) * period >= 0) {
        const start = n - (cycles + 1) * period;
        let match = true;
        for (let i = 0; i < period; i++) {
          if (this.recent[start + i]!.key !== tail[i]!.key || !sameResult(this.recent[start + i]!.result, tail[i]!.result)) {
            match = false;
            break;
          }
        }
        if (!match) break;
        cycles++;
      }
      const hardThreshold = period === 2 ? 5 : 4;
      if (cycles === 3 || cycles >= hardThreshold) {
        const seq = tail.map((e) => e.name).join(' -> ');
        return {
          tier: 'detailed',
          kind: 'cycle',
          hardStop: cycles >= hardThreshold,
          count: cycles,
          toolName: call.name,
          message:
            `[OAIY] Oscillating tool loop detected (${cycles} repeated cycles of: ${seq}):\n` +
            `You are alternating between the exact same tool calls without making progress. ` +
            `Break the cycle: change your arguments, inspect the underlying cause differently, or report what is blocking you.`,
        };
      }
    }

    if (staticReadReminder) return staticReadReminder;

    return null;
  }
}
