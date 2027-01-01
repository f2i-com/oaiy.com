/**
 * Bounded rolling parallel tool-batch scheduler with exclusive mutation barriers,
 * ported from DeepSeek Harness (`packages/core/tools/src/batch.ts`).
 *
 * Read-only / inspection tools may execute concurrently up to `maxParallel` while
 * mutating or interactive tools act as exclusive barriers. Results are ALWAYS
 * finalized and emitted in strict model-call order, and aborts drain in-flight
 * calls cleanly while synthesizing deterministic results for skipped calls.
 */
import type { ToolCall, ToolResult } from './protocol';
import { normalizePath } from '../vfs/vfs';

/** Read-only tools safe to overlap concurrently within the same assistant step. */
export const PARALLEL_SAFE_TOOLS = new Set([
  'list_files',
  'read_file',
  'file_info',
  'search_file',
  'grep',
  'glob',
  'view_image',
  'media_info',
  'inspect_video',
  'check_lipsync',
  'softn_docs',
  'softn_components',
  'softn_examples',
  'sqlite_list_databases',
  'sqlite_schema',
  'sqlite_query',
  'web_fetch',
  'web_search',
  'find_tools',
]);

export const DEFAULT_MAX_PARALLEL_TOOLS = 6;

export function isParallelSafeTool(name: string): boolean {
  return PARALLEL_SAFE_TOOLS.has(name);
}

/** Call-aware parallel-safety check (treats mutating options like `softn_examples.install_to` as exclusive barriers). */
export function isParallelSafeCall(call: Pick<ToolCall, 'name' | 'input'>): boolean {
  if (!PARALLEL_SAFE_TOOLS.has(call.name)) return false;
  if (call.name === 'softn_examples' && typeof call.input?.install_to === 'string') {
    return false;
  }
  if (call.name === 'inspect_video' && call.input?.sheet === true) {
    return false;
  }
  return true;
}

function normImagePath(raw: unknown): string | null {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  let p: string;
  try {
    p = normalizePath(raw.trim().replace(/\\/g, '/'));
  } catch {
    return null;
  }
  if (!p) return null;
  if (!/\.png$/i.test(p)) p = `${p.replace(/\.[a-z0-9]{1,5}$/i, '')}.png`;
  return p.toLowerCase();
}

function imageOutputPaths(call: Pick<ToolCall, 'input'>): string[] | null {
  const base = normImagePath(call.input?.path);
  if (!base) return null;
  const n = typeof call.input?.n === 'number' && Number.isFinite(call.input.n)
    ? Math.min(4, Math.max(1, Math.floor(call.input.n)))
    : 1;
  if (n === 1) return [base];
  const out: string[] = [];
  for (let i = 1; i <= n; i++) out.push(base.replace(/\.png$/i, `-${i}.png`));
  return out;
}

/**
 * Mark contiguous independent `generate_image` calls `parallel: true` so the media server receives
 * the whole batch in its queue at once and keeps the image model warm in VRAM across every image
 * (even on a shared GPU with `pause_llm`, avoiding unload/reload between images).
 *
 * Calls stay sequential when they collide on output paths, when one references another's output
 * via `reference_images`, when `isEligible(spec)` returns false (e.g. Plan Mode, hooks, or a
 * scripted-video story folder with sequential review gates), or right after a call with `release: true`.
 */
export function markParallelImageBatches(
  specs: BatchCallSpec[],
  isEligible: (spec: BatchCallSpec) => boolean,
): void {
  let i = 0;
  while (i < specs.length) {
    if (specs[i]!.call.name !== 'generate_image' || !isEligible(specs[i]!)) {
      i++;
      continue;
    }
    const outputs = new Set<string>();
    const group: number[] = [];
    const rawFirstFk = specs[i]!.call.input?.frame;
    const firstFrameKind = typeof rawFirstFk === 'string' ? rawFirstFk : '';
    const phaseOf = (fk: string): 'ref' | 'storyboard' | 'shot' | '' =>
      fk === 'character' || fk === 'prop' || fk === 'background'
        ? 'ref'
        : fk === 'storyboard'
          ? 'storyboard'
          : fk === 'start' || fk === 'end'
            ? 'shot'
            : '';
    const firstPhase = phaseOf(firstFrameKind);
    let j = i;
    while (j < specs.length) {
      const spec = specs[j]!;
      if (spec.call.name !== 'generate_image' || !isEligible(spec)) break;
      // Never mix distinct storyboard/reference/shot phases in one parallel batch (refs & concepts must finish before shot frames).
      const rawFk = spec.call.input?.frame;
      const fk = typeof rawFk === 'string' ? rawFk : '';
      const phase = phaseOf(fk);
      if (firstPhase && phase && phase !== firstPhase) break;
      if ((firstPhase === 'ref' || firstPhase === 'storyboard') && !phase) break;
      if (!firstPhase && (phase === 'ref' || phase === 'storyboard')) break;
      const paths = imageOutputPaths(spec.call);
      if (!paths) break;
      const rawRefs = Array.isArray(spec.call.input?.reference_images)
        ? (spec.call.input.reference_images as unknown[])
        : [];
      const refs: string[] = [];
      let invalidRef = false;
      for (const entry of rawRefs) {
        if (typeof entry === 'string' && entry.trim()) {
          const norm = normImagePath(entry);
          if (norm === null) {
            invalidRef = true;
            break;
          }
          refs.push(norm);
        }
      }
      if (invalidRef) break;
      const collides = paths.some((p) => outputs.has(p)) || refs.some((r) => outputs.has(r));
      if (collides) break;
      // Also guard against an earlier call referencing this later call's output.
      let backRef = false;
      for (const prevIdx of group) {
        const prevRefs = Array.isArray(specs[prevIdx]!.call.input?.reference_images)
          ? (specs[prevIdx]!.call.input.reference_images as unknown[]).map(normImagePath)
          : [];
        if (paths.some((p) => prevRefs.includes(p))) {
          backRef = true;
          break;
        }
      }
      if (backRef) break;
      for (const p of paths) outputs.add(p);
      group.push(j);
      j++;
      // `release: true` ends the warm batch so subsequent images don't race the unload.
      if (spec.call.input?.release === true) break;
    }
    if (group.length >= 2) {
      const groupId = `image-${i}`;
      for (const idx of group) {
        specs[idx]!.parallel = true;
        specs[idx]!.group = groupId;
      }
    }
    i = Math.max(j, i + 1);
  }
}

export interface BatchCallSpec {
  index: number;
  call: ToolCall;
  parallel: boolean;
  /** Optional pool key so distinct parallel cohorts (e.g. image generation vs read-only inspection) do not overlap. */
  group?: string;
}

export interface ExecuteBatchOptions<TOutcome> {
  /** Maximum concurrent parallel-safe calls in flight (default 6). */
  maxParallel?: number;
  signal?: AbortSignal;
  /** Execute a single call; may run concurrently for consecutive `parallel: true` specs. */
  dispatch: (spec: BatchCallSpec) => Promise<TOutcome>;
  /** Called in strict model order as soon as each call settles. */
  onCommit: (spec: BatchCallSpec, outcome: TOutcome) => Promise<void> | void;
  /** Synthesize an outcome for calls skipped after an abort. */
  onSkipped: (spec: BatchCallSpec) => TOutcome;
}

/**
 * Schedule `specs` into maximal contiguous parallel pools separated by exclusive
 * barriers. Overlapping dispatches settle into model-order commits.
 */
export async function executeToolBatch<TOutcome>(
  specs: readonly BatchCallSpec[],
  options: ExecuteBatchOptions<TOutcome>,
): Promise<{ outcomes: TOutcome[]; aborted: boolean }> {
  const maxParallel = Math.max(1, Math.floor(options.maxParallel ?? DEFAULT_MAX_PARALLEL_TOOLS));
  const outcomes: TOutcome[] = new Array(specs.length);
  let cursor = 0;
  let aborted = options.signal?.aborted === true;

  while (cursor < specs.length) {
    if (aborted) {
      for (let i = cursor; i < specs.length; i++) {
        const spec = specs[i]!;
        const skipped = options.onSkipped(spec);
        outcomes[i] = skipped;
        await options.onCommit(spec, skipped);
      }
      return { outcomes, aborted: true };
    }

    const first = specs[cursor]!;
    if (!first.parallel) {
      const result = await options.dispatch(first);
      outcomes[cursor] = result;
      await options.onCommit(first, result);
      cursor++;
      if (options.signal?.aborted) aborted = true;
      continue;
    }

    // Gather maximal contiguous parallel-safe group sharing the same pool key.
    let end = cursor + 1;
    while (end < specs.length && specs[end]!.parallel && specs[end]!.group === first.group) end++;
    const group = specs.slice(cursor, end);

    const settled: Array<{ hasValue: boolean; value?: TOutcome }> = group.map(() => ({ hasValue: false }));
    const inFlight = new Map<number, Promise<number>>();
    let nextToStart = 0;
    let committed = 0;
    let firstError: unknown = undefined;
    let hasError = false;

    const commitReady = async () => {
      while (committed < group.length && settled[committed]!.hasValue) {
        const spec = group[committed]!;
        const val = settled[committed]!.value as TOutcome;
        outcomes[cursor + committed] = val;
        await options.onCommit(spec, val);
        committed++;
      }
    };

    const fillPool = () => {
      while (!aborted && !hasError && nextToStart < group.length && inFlight.size < maxParallel) {
        if (options.signal?.aborted) {
          aborted = true;
          break;
        }
        const slotIndex = nextToStart++;
        const spec = group[slotIndex]!;
        const p = options
          .dispatch(spec)
          .then(
            (val) => {
              settled[slotIndex] = { hasValue: true, value: val };
              return slotIndex;
            },
            (err) => {
              if (!hasError) {
                hasError = true;
                firstError = err;
              }
              return slotIndex;
            },
          );
        inFlight.set(slotIndex, p);
      }
    };

    fillPool();
    while (inFlight.size > 0) {
      const doneIdx = await Promise.race(inFlight.values());
      inFlight.delete(doneIdx);
      if (hasError) {
        await Promise.allSettled(inFlight.values());
        await commitReady();
        throw firstError;
      }
      await commitReady();
      if (options.signal?.aborted) aborted = true;
      fillPool();
    }
    await commitReady();

    if (aborted && nextToStart < group.length) {
      for (let i = nextToStart; i < group.length; i++) {
        const spec = group[i]!;
        const skipped = options.onSkipped(spec);
        outcomes[cursor + i] = skipped;
        await options.onCommit(spec, skipped);
      }
      cursor = end;
      continue;
    }

    cursor = end;
  }

  return { outcomes, aborted };
}

/** Standard synthetic result for calls skipped when a step is aborted mid-batch. */
export function abortedToolResult(call: ToolCall): ToolResult {
  return {
    id: call.id,
    name: call.name,
    content: 'Error [TOOL_ABORTED_BEFORE_DISPATCH]: Tool call skipped because the turn was cancelled before dispatch.',
    isError: true,
  };
}
