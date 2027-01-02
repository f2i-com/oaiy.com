/**
 * Stage-1 deterministic, model-free tool-result pruner adapted from DeepSeek Harness
 * (`@deepseek-ai/dsh-compaction-tool-result-pruner`).
 *
 * Runs BEFORE LLM summarization (`Agent.compact`) whenever prompt usage approaches the
 * compaction threshold:
 *   - Leaves recent turns (inside the protected tail) completely verbatim.
 *   - Replaces the middle of oversized older tool results using Unicode code-point-safe
 *     slicing (`headChars` + marker + `tailChars`), never splitting UTF-16 surrogate pairs
 *     and preserving any spill-path retrieval footer in the tail.
 *   - Strictly preserves assistant tool-call / tool-result pairing (never drops a tool result).
 */
import { useToolArgs } from './useTool';
import type { ToolCall, ToolResult, Turn } from './protocol';
import { codePointLength } from './spill';
import { normalizePath } from '../vfs/vfs';

export const PRUNE_MARKER = '\n\n[... older tool output pruned to save context ...]\n\n';
const PRESERVE_GUIDE_LINE = /^\[(?:OAIY|bot\.computer)\] The (?:app|web|video|media|document) guide (?:is now in your instructions|follows)[^\n]*/gm;
const PRESERVE_SPILL_LINE = /^\[Full [^\n]* saved verbatim to \/\.oaiy\/spill\/[^\n]*\]$/gm;
const READ_DEDUP_STUB = /^\[\/[^\n]* is unchanged since you read it earlier in this conversation\./;
const READ_PAST_EOF_STUB = /^\[\/[^\n]* has \d+ lines?, so there is nothing from line \d+ on\./;
const BLOCKED_NOOP_RESULT = /^(?:Not written:|Not added:|Not made yet\.)/;
const MIN_SUPERSEDED_CHARS = 240;
const DEFAULT_READ_LINES = 400;
const DEFAULT_READ_CHARS = 40_000;
const DEFAULT_LIST_DEPTH = 3;

export interface PruneConfig {
  /** Minimum code-point length before a tool result is pruned (default 8,192). */
  thresholdChars?: number;
  /** Code points retained at the beginning of a pruned result (default 4,096). */
  headChars?: number;
  /** Code points retained at the end of a pruned result (default 1,024 — preserves spill pointers). */
  tailChars?: number;
  /** Number of most-recent turns protected from pruning (default 6). */
  protectRecentTurns?: number;
  /** Collapse older duplicate `read_file` / `list_files` outputs superseded by a later read, overwrite, rename, or delete (default true). */
  dedupeSuperseded?: boolean;
}

export const PRUNE_DEFAULTS: Required<PruneConfig> = {
  thresholdChars: 8_192,
  headChars: 4_096,
  tailChars: 1_024,
  protectRecentTurns: 6,
  dedupeSuperseded: true,
};

function normRelPath(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  try {
    return normalizePath(raw.replace(/\\/g, '/'));
  } catch {
    return '';
  }
}

function isNonSupersedingReadResult(content: string): boolean {
  return (
    content.startsWith('[superseded:') ||
    READ_DEDUP_STUB.test(content) ||
    READ_PAST_EOF_STUB.test(content)
  );
}

function unwrapUseTool(call: ToolCall): ToolCall {
  if (call.name !== 'use_tool') return call;
  const innerName = typeof call.input.name === 'string' ? call.input.name.trim() : '';
  if (!innerName) return call;
  const rawArgs = useToolArgs(call.input);
  let innerInput: Record<string, unknown> = {};
  if (rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)) {
    innerInput = rawArgs as Record<string, unknown>;
  } else if (typeof rawArgs === 'string' && rawArgs.trim()) {
    try {
      const parsed = JSON.parse(rawArgs);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) innerInput = parsed as Record<string, unknown>;
    } catch {
      /* keep empty */
    }
  }
  return { id: call.id, name: innerName, input: innerInput };
}

function readSignature(rawCall: ToolCall): { kind: 'read' | 'list'; path: string; sig: string } | null {
  const call = unwrapUseTool(rawCall);
  if (call.name === 'read_file') {
    const path = normRelPath(call.input.path);
    if (!path) return null;
    const hasCharMode = typeof call.input.char_start === 'number' || typeof call.input.char_count === 'number';
    if (hasCharMode) {
      const charStart = typeof call.input.char_start === 'number' && Number.isFinite(call.input.char_start)
        ? Math.max(0, Math.floor(call.input.char_start))
        : 0;
      const charCount = typeof call.input.char_count === 'number' && Number.isFinite(call.input.char_count)
        ? Math.min(Math.max(1, Math.floor(call.input.char_count)), DEFAULT_READ_CHARS)
        : DEFAULT_READ_CHARS;
      return { kind: 'read', path, sig: `read-char:${path}:${charStart}:${charCount}` };
    }
    const offset = typeof call.input.offset === 'number' && Number.isFinite(call.input.offset)
      ? Math.max(1, Math.floor(call.input.offset))
      : 1;
    const limit = typeof call.input.limit === 'number' && Number.isFinite(call.input.limit)
      ? Math.min(Math.max(1, Math.floor(call.input.limit)), DEFAULT_READ_LINES)
      : DEFAULT_READ_LINES;
    return { kind: 'read', path, sig: `read-line:${path}:${offset}:${limit}` };
  }
  if (call.name === 'list_files') {
    const path = normRelPath(call.input.path ?? '');
    const depth = typeof call.input.depth === 'number' && Number.isFinite(call.input.depth)
      ? Math.max(1, Math.floor(call.input.depth))
      : DEFAULT_LIST_DEPTH;
    const ignored = call.input.include_ignored === true ? '1' : '0';
    return { kind: 'list', path, sig: `list:${path}:${depth}:${ignored}` };
  }
  return null;
}

function preserveLinesOf(text: string): string {
  const preserved = [
    ...[...text.matchAll(PRESERVE_GUIDE_LINE)].map((m) => m[0]),
    ...[...text.matchAll(PRESERVE_SPILL_LINE)].map((m) => m[0]),
  ];
  return preserved.length ? `\n${preserved.join('\n')}` : '';
}

function pathMatches(filePath: string, mutated: string): boolean {
  return filePath === mutated || filePath.startsWith(`${mutated}/`);
}

export interface PruneTurnResult {
  turns: Turn[];
  prunedResults: number;
  charsRemoved: number;
}

/**
 * Deterministically prune one string by Unicode code points, preserving head and tail.
 * Returns `null` if the text is already within `thresholdChars` or pruning would not shrink it.
 */
export function pruneToolText(text: string, config: PruneConfig = {}): string | null {
  const threshold = config.thresholdChars ?? PRUNE_DEFAULTS.thresholdChars;
  const headChars = config.headChars ?? PRUNE_DEFAULTS.headChars;
  const tailChars = config.tailChars ?? PRUNE_DEFAULTS.tailChars;

  const total = codePointLength(text);
  if (total <= threshold) return null;

  const points = Array.from(text);
  const markerLen = codePointLength(PRUNE_MARKER);
  const maxHead = Math.min(headChars, Math.max(0, threshold - markerLen));
  const maxTail = Math.min(tailChars, Math.max(0, threshold - markerLen - maxHead));

  if (maxHead + maxTail >= points.length) return null;

  const head = points.slice(0, maxHead).join('');
  const tail = maxTail > 0 ? points.slice(points.length - maxTail).join('') : '';
  const omitted = points.slice(maxHead, maxTail > 0 ? points.length - maxTail : points.length).join('');
  const preservedMeta = [
    ...[...omitted.matchAll(PRESERVE_GUIDE_LINE)].map((m) => m[0]),
    ...[...omitted.matchAll(PRESERVE_SPILL_LINE)].map((m) => m[0]),
  ];
  const metaSuffix = preservedMeta.length ? `${preservedMeta.join('\n')}\n` : '';
  const next = `${head}${PRUNE_MARKER}${metaSuffix}${tail}`;
  const after = codePointLength(next);
  if (after >= total || (after > threshold && !preservedMeta.length)) return null;
  return next;
}

/**
 * Prune oversized older tool results in `turns[viewStart .. turns.length - protectRecentTurns]`
 * without mutating the input array or breaking any assistant tool-call / tool-result pair.
 */
export function pruneOldToolResults(
  turns: readonly Turn[],
  viewStartIndex: number,
  config: PruneConfig = {},
): PruneTurnResult {
  const protect = config.protectRecentTurns ?? PRUNE_DEFAULTS.protectRecentTurns;
  const dedupe = config.dedupeSuperseded ?? PRUNE_DEFAULTS.dedupeSuperseded;
  const cutoff = Math.max(viewStartIndex, turns.length - protect);

  // Match each tool result to its preceding assistant ToolCall (keyed by turn+slot so reused call IDs never collide)
  // and find later reads/listings/mutations that supersede older tool results.
  const superseded = new Map<string, string>();
  if (dedupe && cutoff > viewStartIndex) {
    const callsById = new Map<string, ToolCall>();
    const resolvedCall = new Map<string, ToolCall>();
    const lastSeenSig = new Map<string, number>();
    const mutatedAt: Array<{ idx: number; path: string; reason: 'overwritten' | 'deleted' | 'renamed' }> = [];
    for (let idx = viewStartIndex; idx < turns.length; idx++) {
      const t = turns[idx]!;
      if (t.role === 'assistant') {
        for (const c of t.calls) callsById.set(c.id, c);
        continue;
      }
      if (t.role !== 'tool') continue;
      for (let ri = 0; ri < t.results.length; ri++) {
        const r = t.results[ri]!;
        if (r.isError) continue;
        const rawCall = callsById.get(r.id);
        if (!rawCall) continue;
        const call = unwrapUseTool(rawCall);
        const slotKey = `${idx}:${ri}`;
        resolvedCall.set(slotKey, call);
        const rs = readSignature(call);
        if (rs) {
          if (rs.kind !== 'read' || !isNonSupersedingReadResult(r.content)) {
            lastSeenSig.set(rs.sig, idx);
          }
        } else if (BLOCKED_NOOP_RESULT.test(r.content)) {
          continue;
        } else if (call.name === 'write_file') {
          const p = normRelPath(call.input.path);
          if (p) mutatedAt.push({ idx, path: p, reason: 'overwritten' });
        } else if (call.name === 'delete_file') {
          const p = normRelPath(call.input.path);
          if (p) mutatedAt.push({ idx, path: p, reason: 'deleted' });
        } else if (call.name === 'rename_file') {
          const from = normRelPath(call.input.from);
          if (from) mutatedAt.push({ idx, path: from, reason: 'renamed' });
          const to = normRelPath(call.input.to);
          if (to) mutatedAt.push({ idx, path: to, reason: 'overwritten' });
        } else if (call.name === 'copy_file' && call.input.overwrite === true) {
          const to = normRelPath(call.input.to);
          if (to) mutatedAt.push({ idx, path: to, reason: 'overwritten' });
        } else if (call.name === 'apply_patch' && typeof call.input.patch === 'string') {
          for (const m of call.input.patch.matchAll(/^\*\*\* (Add File|Delete File|Move to): (.+)$/gm)) {
            const p = normRelPath(m[2]?.trim());
            if (!p) continue;
            mutatedAt.push({ idx, path: p, reason: m[1] === 'Delete File' ? 'deleted' : 'overwritten' });
          }
        }
      }
    }
    for (let idx = viewStartIndex; idx < cutoff; idx++) {
      const t = turns[idx]!;
      if (t.role !== 'tool') continue;
      for (let ri = 0; ri < t.results.length; ri++) {
        const r = t.results[ri]!;
        if (r.isError || r.content.length < MIN_SUPERSEDED_CHARS) continue;
        const slotKey = `${idx}:${ri}`;
        const call = resolvedCall.get(slotKey);
        if (!call) continue;
        const rs = readSignature(call);
        if (!rs) continue;
        const latest = lastSeenSig.get(rs.sig);
        if (latest !== undefined && latest > idx) {
          const label = rs.kind === 'read' ? `read of /${rs.path}` : `listing of /${rs.path}`;
          const verb = rs.kind === 'read' ? 're-read' : 'listed again';
          superseded.set(slotKey, `[superseded: older ${label} (${verb} later in this conversation)]${preserveLinesOf(r.content)}`);
          continue;
        }
        if (rs.kind === 'read') {
          const mut = mutatedAt.find((m) => m.idx > idx && pathMatches(rs.path, m.path));
          if (mut) {
            superseded.set(slotKey, `[superseded: older read of /${rs.path} (${mut.reason} later in this conversation)]${preserveLinesOf(r.content)}`);
          }
        }
      }
    }
  }

  let prunedResults = 0;
  let charsRemoved = 0;
  let changed = false;

  const out = turns.map((turn, idx): Turn => {
    if (idx < viewStartIndex || idx >= cutoff || turn.role !== 'tool') return turn;
    let turnChanged = false;
    const nextResults = turn.results.map((res, ri): ToolResult => {
      const stub = superseded.get(`${idx}:${ri}`);
      if (stub !== undefined && stub.length < res.content.length) {
        turnChanged = true;
        prunedResults++;
        charsRemoved += res.content.length - stub.length;
        return { ...res, content: stub };
      }
      const pruned = pruneToolText(res.content, config);
      if (pruned === null) return res;
      turnChanged = true;
      prunedResults++;
      charsRemoved += res.content.length - pruned.length;
      return { ...res, content: pruned };
    });
    if (!turnChanged) return turn;
    changed = true;
    return { ...turn, results: nextResults };
  });

  return {
    turns: changed ? out : [...turns],
    prunedResults,
    charsRemoved,
  };
}
