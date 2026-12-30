/**
 * The Zipp-sandbox toggle, and the Worker factory it gates.
 *
 * Untrusted package workflows run in a Web Worker: a separate realm, with the
 * dangerous globals `defineProperty`'d away and the source scanned for escape
 * patterns. Both layers say in their own comments that this is best-effort — a
 * full browser realm has every capability, and the defence is removing them one
 * name at a time.
 *
 * Zipp is a JavaScript engine compiled to WebAssembly whose guest global is a
 * positive allowlist that never held a host object. A script that successfully
 * reconstructs `globalThis` there finds no `fetch`, no `Worker`, no
 * `importScripts` — not hidden, absent. It also enforces instruction and heap
 * budgets, so a runaway loop or allocation stops on its own.
 *
 * It is therefore the DEFAULT engine for every flow. The trade is a ~1.8 MB
 * (compressed) download on the first run, an interpreter rather than a JIT, and
 * a ~16 MiB ceiling on any single value crossing the boundary; the toggle
 * exists so a user who hits one of those can fall back without editing
 * anything.
 *
 * What "off" means differs by trust. A package (hardened) flow falls back to
 * oaiy-core's plain Web Worker — still isolated, just by subtraction. A user's
 * own flow falls back to running in-thread on the browser's engine, which is
 * where it ran before Zipp existed; see `executeScript` in oaiy-core's
 * runtime.ts. Code nodes in a trusted flow lose nothing the flow model gives
 * them either way — network goes through module calls, and the wrapper in
 * `zipp-executor.ts` supplies the pure text/encoding helpers — but a code node
 * that reached for `fetch` or `setTimeout` directly gets a clear error under
 * Zipp instead of silently working.
 *
 * # Read per run, not per engine
 *
 * The JobManager is built once (`useState` lazy init in JobQueueContext) and
 * lives for the page. If this module handed it a factory-or-undefined at that
 * moment, the toggle would only apply after a reload — which is exactly what an
 * earlier version did while its comment claimed otherwise. So the factory is
 * ALWAYS supplied, and it is the factory that consults the flag each time it is
 * asked for a Worker: Zipp when on, oaiy-core's own Blob-URL Worker when off.
 */

import { STORAGE_KEYS } from './storageKeys';
import {
  spawnUntrustedWorker,
  type UntrustedWorkerFactory,
} from 'oaiy-core/src/untrusted-executor';

/** Default when the user has expressed no preference. */
const DEFAULT_ENABLED = true;

/** Whether the browser can host the Zipp engine at all. */
export function zippSandboxSupported(): boolean {
  return (
    typeof Worker !== 'undefined' &&
    typeof WebAssembly !== 'undefined' &&
    typeof WebAssembly.instantiate === 'function'
  );
}

export function zippSandboxEnabled(): boolean {
  if (!zippSandboxSupported()) return false;
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.ZIPP_SANDBOX_ENABLED);
    if (raw === null) return DEFAULT_ENABLED;
    return raw === 'true';
  } catch {
    // Private mode, or storage disabled. Fall back to the default rather than
    // failing the run.
    return DEFAULT_ENABLED;
  }
}

export function setZippSandboxEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEYS.ZIPP_SANDBOX_ENABLED, String(enabled));
  } catch {
    /* storage unavailable; the toggle simply does not persist */
  }
}

/**
 * A Worker running the Zipp engine, speaking oaiy-core's untrusted-workflow
 * protocol. Constructed per run and terminated by `runInWorker` on finish,
 * error or abort — which is what makes a WebAssembly trap survivable: a trapped
 * Engine cannot be disposed, so the whole instance is discarded instead.
 */
function spawnZippWorker(): ReturnType<UntrustedWorkerFactory> {
  const worker = new Worker(
    new URL('../workers/zipp-untrusted-worker.ts', import.meta.url),
    { type: 'module', name: 'oaiy-zipp-sandbox' },
  );
  return {
    worker,
    cleanup: () => worker.terminate(),
  };
}

/**
 * The factory handed to the JobManager. Decides per invocation — i.e. per
 * untrusted run — so a change in Settings applies to the next run without a
 * reload. Falls back to oaiy-core's default Worker when the toggle is off or
 * the browser cannot host WebAssembly, so the untrusted path never silently
 * loses its isolation.
 *
 * A flow set to another time zone than this computer's has a clock of its own,
 * which only the Zipp engine can be given: it runs there with the toggle off as
 * well, rather than at the wrong time.
 */
export const untrustedWorkerFactory: UntrustedWorkerFactory = (needs) => {
  if (needs?.clock && !zippSandboxSupported()) {
    throw new Error('This flow is set to a time zone other than this computer’s, which needs the Zipp engine, and this browser cannot run it. Set the flow back to this computer’s time (its menu, Time zone).');
  }
  return needs?.clock || zippSandboxEnabled() ? spawnZippWorker() : spawnUntrustedWorker();
};
