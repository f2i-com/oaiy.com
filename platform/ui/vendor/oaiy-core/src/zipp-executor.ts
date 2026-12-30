/**
 * Executing untrusted workflow scripts on the Zipp JavaScript engine.
 *
 * `untrusted-executor.ts` moves untrusted package code into a Worker so a
 * recovered `globalThis` reaches only the worker's realm. That realm is still a
 * full browser realm, though, so the defence is *subtractive*: take something
 * that has every capability and `defineProperty` the dangerous names away, walk
 * the prototype chain, then scan the source for escape patterns. The comments
 * on both layers say what that costs — "BEST-EFFORT ONLY — NOT a security
 * boundary".
 *
 * Zipp inverts it. Its guest global is a positive allowlist that never held a
 * host object, so a *successful* realm recovery yields nothing:
 *
 *     Function("return this")()            -> object   (Zipp's own global)
 *     Function("return this")().fetch      -> undefined
 *     Function("return this")().Worker     -> undefined
 *     Function("return this")().process    -> undefined
 *     (function(){}).constructor chain     -> undefined
 *
 * The capability is not hidden, it is absent. That makes
 * `HARDENED_SHADOW_PREAMBLE` and `detectSandboxEscape` belt-and-braces rather
 * than the boundary itself. Zipp also enforces an instruction budget, so a
 * runaway `while (true)` stops on its own instead of pinning a core until the
 * user aborts.
 *
 * # Why this needs no change to the compiled script
 *
 * OAIY's emitted program is already a generator trampoline (see
 * `runtime.ts` — `rewriteAwaitToYield` turns every `await` into `yield`, and
 * `__step` drives it). It reaches the host through exactly one function:
 *
 *     host.call(kind: string, args: unknown[], callback: (res) => void): void
 *
 * Zipp's WASM preamble defines that same function with the same deferred
 * contract: the call is queued, the embedder drains it after the current VM
 * re-entry returns, and the callback fires later via `resolveHostCallback`.
 * So the script text does not change at all — what OAIY has to supply is the
 * pump loop that Zipp deliberately leaves to the embedder, which is
 * `ZippSession` below.
 *
 * # The wrapper, and why it is load-bearing
 *
 * One genuine mismatch remains. OAIY evaluates its script as a `new Function`
 * BODY; Zipp prepends its own preamble and compiles a single Program. Left
 * alone that difference is silently destructive:
 *
 *   * `'use strict'` is no longer in the directive prologue, so it degrades to
 *     a no-op string expression and the whole script runs sloppy;
 *   * `HARDENED_SHADOW_PREAMBLE`'s `var window = undefined` stops shadowing a
 *     binding and starts *overwriting Zipp's own* `window`/`navigator`/
 *     `localStorage` bridges at global scope;
 *   * a module named `host`, `db`, `window`, `navigator` or `localStorage`
 *     makes `getModulesShim`'s `let <Name> = {}` a hard SyntaxError against the
 *     preamble's `var` of the same name;
 *   * `console` is a parameter in the `new Function` path but an intrinsic
 *     under Zipp, and the intrinsic cannot be reassigned — output would silently
 *     divert into Zipp's internal buffer, losing both level and interleaving.
 *
 * Wrapping the script in an immediately-invoked function restores `new
 * Function` semantics exactly and fixes all four at once: the directive regains
 * prologue position, the shadow `var`s become function-scoped again, the module
 * `let`s land in a fresh scope, and `host`/`console` become parameters we
 * supply. `buildZippScript` is that wrapper.
 *
 * One thing is deliberately left OUTSIDE it for trusted flows: the guest shims
 * (`ZIPP_GUEST_SHIMS`). A body compiled at run time — `Function(...)`, an
 * indirect eval, the Desktop's app-logic wrapper — evaluates at the guest's
 * global scope and never sees a `var` inside the IIFE; at program top level the
 * same `var setTimeout` overwrites Zipp's intrinsic, which the executor tests
 * establish against both installed engines. Hardened flows keep the shims
 * inside, so a recovered global there stays empty.
 */

/** The subset of Zipp's `Engine` this module drives. */
export interface ZippEngine {
  initScript(source: string): unknown;
  drainPendingHostCalls(): unknown;
  /**
   * The status-bearing drain: `{ calls, hasMore, stopReason }`. Optional so a
   * build without it still runs — `drainInto` then falls back to the single
   * legacy pass, with the stall that pass cannot avoid (see `drainInto`).
   */
  drainPendingHostCallsStatus?(): unknown;
  resolveHostCallback(callId: number, result: unknown): void;
  renewInstructionBudget(): boolean;
  /** Host-only: size the budget before `initScript`; renewal restores that size. */
  setInstructionBudget?(steps: number): boolean;
  takeOutput(): unknown;
  dispose(): void;
  /** The object behind the guest's `host.callSync`, and the operations granted it (`app.<kind>`): before `initScript`. */
  setAppBridge?(bridge: { call(kind: string, args: string[]): unknown }): void;
  setSyncHostCapabilities?(operations: string[]): void;
  /** What the last error a method threw was: `resource` for one of the engine's own ceilings. */
  lastErrorKind?(): string;
}

/**
 * Which step of the flow is running, as the session knows it (`ZippSession.step`).
 *
 * The engine stops a step that runs past its instruction or memory budget by itself, and then disposes the engine:
 * nothing the step said after it began can be read back, no queued host call, no console line, no global. A Logic
 * Block that ran out of budget failed the run without its card being marked: its own `catch`, which marks it, never
 * runs for a ceiling. So each step says it is starting, synchronously, before its code runs (the compiler's
 * `__oaiyStep(<node id>)`, through this): one granted `host.callSync` operation that only records the id, answered
 * at once, with nothing to give back. A ceiling then fails the run naming that node, as a step's own failure does
 * (`[oaiy-node:<id>] `, oaiy-core's node-errors.ts: kept in step by hand, as this file is imported by Node tests
 * without the bundler), and the runtime marks its card.
 *
 * The capture happens at program top level, before a trusted flow's `var __zippHostCall = undefined` takes the bridge
 * away from everything after it: the closure holds it for this one operation alone, and the flow's program and any
 * body compiled at run time still read `__zippHostCall` as `undefined`.
 */
export const ZIPP_STEP_OPERATION = 'oaiy.step';
const STEP_MARK_PRELUDE = `var __oaiyStepAt = (function (bridge) {
  return function (id) {
    if (typeof bridge !== 'function') return;
    try { bridge("app.${ZIPP_STEP_OPERATION}", String(id)); } catch (e) { /* not granted here: no mark */ }
  };
})(typeof __zippHostCall === 'function' ? __zippHostCall : undefined);
`;
/** A node id as the compiler allows one (`SAFE_NODE_TOKEN`), and no longer than one can be. */
const STEP_ID = /^[A-Za-z0-9_.:-]{1,200}$/;

/**
 * Two of the engine's own limits, mirrored here because `oaiy-core` cannot
 * read the installed `PROFILE.json` from a browser. `zipp-executor.mjs`
 * asserts each against the running engine's profile, so a release that moves
 * one fails a test instead of drifting silently.
 *
 *   * `hostCallDrainAttempts` — how many bounded drain passes one `drainInto`
 *     may take before yielding to the pump. The engine applies the same figure
 *     to its own peeks within a pass.
 *   * `maxInstructionBudgetSteps` — the ceiling `setInstructionBudget` clamps
 *     to. The engine clamps silently (zero and negatives to one step, above
 *     the maximum to the maximum, a non-finite number to the default);
 *     `ZippSession` refuses instead, because a host that asks for a budget it
 *     cannot have should hear about it rather than run on another.
 */
export const ZIPP_HOST_CALL_DRAIN_ATTEMPTS = 64;
export const ZIPP_MAX_INSTRUCTION_BUDGET_STEPS = 2_000_000_000;

export interface ZippSessionOptions {
  /**
   * The instruction budget for the top level and for every re-entry, in
   * steps. Unset leaves the engine's own default (50M, `lifetimeSteps` in
   * PROFILE.json), which is what the browser runs on. Must be an integer in
   * `1..ZIPP_MAX_INSTRUCTION_BUDGET_STEPS`.
   */
  instructionBudgetSteps?: number;
}

/** One `host.call` the guest queued, as Zipp hands it back. */
export interface ZippHostCall {
  id: number;
  kind: string;
  args: string[];
}

export type ZippConsoleLevel = 'log' | 'warn' | 'error' | 'info' | 'debug';

export interface ZippSessionHooks {
  /**
   * Service one module call. Mirrors the `host.call` broker in `runtime.ts`:
   * resolve with the handler's return value, or with `{ __error__: string }`
   * to make the guest's `await` throw.
   */
  onHostCall(kind: string, args: string[]): Promise<unknown>;
  onConsole(level: ZippConsoleLevel, args: string[]): void;
  onFinish(value: unknown): void;
  onError(message: string): void;
}

/**
 * Names Zipp's preamble binds at global scope. `getModulesShim` emits
 * `let <ModuleName> = {}`, and `let` after the preamble's `var` of the same
 * name is a SyntaxError that would take out the whole script — so a collision
 * has to be caught before we hand anything to the engine, not after.
 *
 * The IIFE wrapper already moves the module `let`s into their own scope, which
 * makes this unreachable in the current wiring. It stays as a fail-closed
 * assertion: if the wrapper is ever changed or bypassed, the failure it
 * prevents is a SyntaxError with no obvious cause.
 */
export const ZIPP_PREAMBLE_GLOBALS: readonly string[] = [
  'window',
  'navigator',
  'localStorage',
  'db',
  'host',
  '__zEvents',
  '__zHostQueue',
  '__zHostCbs',
  '__zHostId',
  '__zippHostCall',
];

/** The console levels the wrapper bridges, matching `consoleProxy` in `runtime.ts`. */
const CONSOLE_LEVELS: readonly ZippConsoleLevel[] = ['log', 'warn', 'error', 'info', 'debug'];

/** Reserved `kind` values that never reach the module broker. */
const KIND_FINISH = '__system.finish';
/** One part of a workflow's answer too large for one call; `__system.finish` carries the last. */
const KIND_FINISH_PART = '__system.finish_part';
const KIND_FINISH_ERROR = '__system.finish_error';
const KIND_CONSOLE = '__system.console';

/**
 * Wrap a compiled OAIY workflow so Zipp evaluates it with `new Function`
 * semantics. See the module comment for why each piece is here.
 *
 * `hardened` mirrors `runtime.ts`: the strict directive and the null-prototype
 * `this` are applied exactly when the in-thread path would have applied them,
 * so the two engines agree on behaviour rather than only on output.
 *
 * `preamble` is a requester's prelude (a script profile's, `zipp-script.ts`),
 * emitted at program top level after the shims and before the wrapper, so a
 * body the flow compiles at run time sees its names exactly as it sees the
 * shims. Only a TRUSTED flow may carry one: a hardened flow's whole point is
 * that nothing but the flow's own program reaches the guest, so a preamble
 * there is refused, not silently dropped or applied. Absent, the program is
 * byte-identical to one built without the option.
 *
 * `clock` is the clock the flow has (`flowClock`, flow-clock.ts): OAIY's own
 * text, before everything else, so that whatever is compiled later, at run time
 * too, has the one `Date`. A hardened flow has it as well: it tells the flow the
 * time of day, which its code had in the browser's engine, and nothing else.
 * Absent or '', the engine's own clock (UTC) stays.
 */
export function buildZippScript(fullScript: string, hardened: boolean, opts: { preamble?: string; clock?: string } = {}): string {
  const strict = hardened ? `'use strict';\n` : '';
  const thisArg = hardened ? 'Object.create(null)' : 'undefined';
  // Trusted: the shims are program-level `var`s, so a `Function(...)` body the
  // flow compiles at run time reaches the stubs, not Zipp's own `setTimeout`.
  // Hardened: they stay inside the IIFE, where the shadow preamble that follows
  // overrides them and a recovered global holds neither stub nor intrinsic.
  //
  // `__zippHostCall` goes with them, for the same reason and no other. Zipp's
  // synchronous host bridge is bound by the ENGINE's preamble at global scope
  // (it is in `ZIPP_PREAMBLE_GLOBALS`), so the wrapper's own
  // `var __zippHostCall = undefined` below shadows it for the flow's program
  // and for nothing else: a body compiled at run time runs at global scope and
  // still reached the bridge, along with the `__z*` queue internals beside it.
  // One operation is granted through it, `app.oaiy.step` (a step saying it is
  // starting, `ZIPP_STEP_OPERATION`), and only `STEP_MARK_PRELUDE`'s closure,
  // which captures the bridge before this shadow, makes it; anything else
  // comes back as a guest-catchable "synchronous host capability denied" —
  // which makes the name a misleading affordance now, and a boundary for any
  // operation granted later.
  //
  // Shadowing it at top level was GATED before it shipped, exactly as the
  // shims were: on v0.0.19, on both installs, an ordinary `host.call` round
  // trip, the pump loop and a dynamically compiled body's OWN host call all
  // still complete with the declaration in place, so the engine's bridge does
  // not resolve this name by free-variable lookup at call time. That gate is
  // section 5d of `ui/tests/zipp-executor.mjs` and stays as the permanent
  // record: a release that DID read it back would fail there rather than in a
  // flow.
  const topLevelShims = hardened ? '' : `${ZIPP_GUEST_SHIMS}\nvar __zippHostCall = undefined;\n`;
  const scopedShims = hardened ? `${ZIPP_GUEST_SHIMS}\n` : '';
  if (opts.preamble !== undefined && hardened) {
    throw new Error('A profile preamble cannot be applied to a hardened (untrusted) flow');
  }
  const preamble = opts.preamble ? `${opts.preamble}\n` : '';
  const clock = opts.clock ? `${opts.clock}\n` : '';

  return `${clock}${STEP_MARK_PRELUDE}${topLevelShims}${preamble}var __oaiyConsole = {};
(function () {
  var levels = ${JSON.stringify(CONSOLE_LEVELS)};
  for (var i = 0; i < levels.length; i++) {
    (function (level) {
      __oaiyConsole[level] = function () {
        var parts = [];
        for (var a = 0; a < arguments.length; a++) parts.push(String(arguments[a]));
        // No callback: console is fire-and-forget, so a log line costs a queue
        // entry rather than a full re-entry round trip. Ordering still holds —
        // it is the same FIFO every other host call is drained from.
        host.call(${JSON.stringify(KIND_CONSOLE)}, [level, JSON.stringify(parts)], undefined);
      };
    })(levels[i]);
  }
})();
(function (host, console) {
${strict}// Zipp's synchronous host bridge. Every operation but the step mark (which
// reaches it through its own closure, above) is capability-denied, so this only removes a
// misleading affordance — but an untrusted script has no business seeing it.
// This copy covers the flow's OWN program in both modes; for a trusted flow
// there is a second, top-level one (see topLevelShims) that covers a body
// compiled at run time, which runs at global scope and never sees this.
var __zippHostCall = undefined;
${scopedShims}${fullScript}
}).call(${thisArg}, host, __oaiyConsole);
`;
}

/**
 * Host-realm APIs a code node might reach for, made safe inside the engine.
 *
 * Declared with `var`. For a trusted flow they sit at program top level, where
 * a `var` overwrites Zipp's intrinsic of the same name — so a body the flow
 * compiles at run time (`Function(...)`, indirect eval, the Desktop's app-logic
 * wrapper), which runs at global scope and cannot see the IIFE's bindings,
 * still gets the stubs. For a hardened flow they sit inside the wrapper's
 * function scope, where `HARDENED_SHADOW_PREAMBLE`'s `var x = undefined`
 * overrides them and a recovered global stays empty — hardened flows keep
 * exactly the surface they had.
 *
 * Two groups:
 *
 *   * Pure computation the engine simply lacks — UTF-8 text coding, base64,
 *     a structural clone, a microtask hook, a monotonic clock. Provided.
 *   * Anything needing the event loop or the network. Replaced by a function
 *     that throws a message naming the alternative, and NOT left as Zipp's
 *     own. This is load-bearing for timers: `ZippSession` pumps host calls,
 *     not Zipp's timer queue, so a callback handed to Zipp's own `setTimeout`
 *     never runs — measured on v0.0.18 (both installs) the call returns
 *     `undefined`, the callback never fires and the run completes as if the
 *     timer had been honoured. (An earlier note here said a non-zero delay
 *     panicked the instance with "can't sleep"; that is not what v0.0.18 does
 *     through this session.) A trusted flow gets no shadow preamble, so
 *     without this one stray `setTimeout(fn, 100)` in a code node would
 *     silently drop its work instead of saying so.
 *
 * `structuredClone` is a JSON round-trip: it handles the plain data flows
 * carry and documents what it drops. `crypto` is deliberately a throwing stub
 * rather than a `Math.random` imitation — code that asks for cryptographic
 * randomness must not silently receive something weaker.
 *
 * Exported for `zipp-script.ts`: a leaf script is trusted code compiled at
 * run time, so its program carries the same shims at top level.
 */
export const ZIPP_GUEST_SHIMS = String.raw`// ---- host-realm APIs, made safe inside the engine (see ZIPP_GUEST_SHIMS) ----
var __oaiyUnavailable = function (name, hint) {
  return function () {
    throw new TypeError(name + " is not available inside the Zipp sandbox. " + hint);
  };
};
var __oaiyNoTimers = "Flow code resumes through node calls, not timers; put the work after an await on a node instead.";
var __oaiyNoNet = "Use an HTTP Request node so the host can apply its network policy.";
var setTimeout = __oaiyUnavailable("setTimeout", __oaiyNoTimers);
var setInterval = __oaiyUnavailable("setInterval", __oaiyNoTimers);
var setImmediate = __oaiyUnavailable("setImmediate", __oaiyNoTimers);
var requestAnimationFrame = __oaiyUnavailable("requestAnimationFrame", __oaiyNoTimers);
var requestIdleCallback = __oaiyUnavailable("requestIdleCallback", __oaiyNoTimers);
var clearTimeout = function () {};
var clearInterval = function () {};
var fetch = __oaiyUnavailable("fetch", __oaiyNoNet);
var XMLHttpRequest = __oaiyUnavailable("XMLHttpRequest", __oaiyNoNet);
var WebSocket = __oaiyUnavailable("WebSocket", __oaiyNoNet);
var EventSource = __oaiyUnavailable("EventSource", __oaiyNoNet);
var importScripts = __oaiyUnavailable("importScripts", "Flow code cannot load scripts.");
var Worker = __oaiyUnavailable("Worker", "Flow code cannot start workers.");
var crypto = {
  getRandomValues: __oaiyUnavailable("crypto.getRandomValues", "The sandbox has no entropy source; generate secrets in a node on the host."),
  randomUUID: __oaiyUnavailable("crypto.randomUUID", "The sandbox has no entropy source; generate ids in a node on the host."),
  subtle: undefined
};
var queueMicrotask = function (fn) { Promise.resolve().then(fn); };
var __oaiyT0 = Date.now();
var performance = { now: function () { return Date.now() - __oaiyT0; } };
var structuredClone = function (value) {
  // Plain data only: functions and undefined are dropped, Map/Set/Date become
  // {} / {} / an ISO string, exactly as JSON does. Flows carry JSON-shaped
  // values across nodes, so that is the shape this needs to clone.
  return value === undefined ? undefined : JSON.parse(JSON.stringify(value));
};
var TextEncoder = function TextEncoder() { this.encoding = "utf-8"; };
TextEncoder.prototype.encode = function (input) {
  var s = String(input === undefined ? "" : input);
  var out = [];
  for (var i = 0; i < s.length; i++) {
    var c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
      var d = s.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) { c = 0x10000 + ((c - 0xd800) << 10) + (d - 0xdc00); i++; }
    }
    if (c >= 0xd800 && c <= 0xdfff) c = 0xfffd;
    if (c < 0x80) out.push(c);
    else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 63));
    else if (c < 0x10000) out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    else out.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
  }
  return new Uint8Array(out);
};
var TextDecoder = function TextDecoder(label) {
  var l = String(label || "utf-8").toLowerCase();
  if (l !== "utf-8" && l !== "utf8") throw new RangeError("TextDecoder: only utf-8 is available inside the Zipp sandbox");
  this.encoding = "utf-8";
};
TextDecoder.prototype.decode = function (input) {
  if (input === undefined) return "";
  var b = input instanceof Uint8Array ? input : new Uint8Array(input.buffer ? input.buffer : input);
  var s = "";
  for (var i = 0; i < b.length;) {
    var c = b[i++], cp;
    if (c < 0x80) cp = c;
    else if (c < 0xe0) cp = ((c & 31) << 6) | (b[i++] & 63);
    else if (c < 0xf0) cp = ((c & 15) << 12) | ((b[i++] & 63) << 6) | (b[i++] & 63);
    else cp = ((c & 7) << 18) | ((b[i++] & 63) << 12) | ((b[i++] & 63) << 6) | (b[i++] & 63);
    if (cp > 0xffff) { cp -= 0x10000; s += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 1023)); }
    else s += String.fromCharCode(cp);
  }
  return s;
};
var __oaiyB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
var btoa = function (input) {
  var s = String(input), out = "";
  for (var i = 0; i < s.length; i += 3) {
    var a = s.charCodeAt(i), b = s.charCodeAt(i + 1), c = s.charCodeAt(i + 2);
    if (a > 255 || (b === b && b > 255) || (c === c && c > 255)) throw new Error("btoa: string contains characters outside the Latin1 range");
    var n = (a << 16) | ((b || 0) << 8) | (c || 0);
    out += __oaiyB64[(n >> 18) & 63] + __oaiyB64[(n >> 12) & 63] +
      (i + 1 < s.length ? __oaiyB64[(n >> 6) & 63] : "=") +
      (i + 2 < s.length ? __oaiyB64[n & 63] : "=");
  }
  return out;
};
var atob = function (input) {
  var s = String(input).replace(/[\t\n\f\r ]/g, "");
  if (s.length % 4 === 1 || /[^A-Za-z0-9+\/=]/.test(s.replace(/=+$/, ""))) throw new Error("atob: the string is not correctly encoded");
  s = s.replace(/=+$/, "");
  var out = "", bits = 0, acc = 0;
  for (var i = 0; i < s.length; i++) {
    acc = (acc << 6) | __oaiyB64.indexOf(s[i]);
    bits += 6;
    if (bits >= 8) { bits -= 8; out += String.fromCharCode((acc >> bits) & 255); }
  }
  return out;
};
// ---- end host-realm shims ----`;

/**
 * Reject a script whose module names would collide with Zipp's preamble.
 * Returns the offending name, or `null` when the script is safe to run.
 */
export function detectZippPreambleCollision(moduleNames: readonly string[]): string | null {
  for (const name of moduleNames) {
    if (ZIPP_PREAMBLE_GLOBALS.includes(name)) return name;
  }
  return null;
}

function asHostCalls(raw: unknown): ZippHostCall[] {
  if (!Array.isArray(raw)) return [];
  const out: ZippHostCall[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue;
    const call = entry as { id?: unknown; kind?: unknown; args?: unknown };
    if (typeof call.id !== 'number' || typeof call.kind !== 'string') continue;
    out.push({
      id: call.id,
      kind: call.kind,
      args: Array.isArray(call.args) ? call.args.map(String) : [],
    });
  }
  return out;
}

/**
 * Drives one Zipp `Engine` through one workflow.
 *
 * The loop Zipp leaves to the embedder:
 *
 *   initScript(script)                 // runs the top level; __step() queues call #1
 *   loop {
 *     drainPendingHostCalls()          // [] once the guest is waiting on nothing
 *     for each call:
 *       __system.finish       -> done
 *       __system.finish_error -> failed
 *       __system.console      -> forward, no resolve (the guest never waits)
 *       otherwise             -> await the broker, then
 *                                renewInstructionBudget() + resolveHostCallback()
 *                                which re-enters the guest and may queue more
 *   }
 *
 * Two details that are easy to get wrong and are the difference between this
 * working and deadlocking:
 *
 *   * The completion signal travels on the same queue as ordinary calls, so a
 *     driver that stops draining once it has dispatched everything never learns
 *     the workflow finished. The loop only exits on a terminal kind or a
 *     genuinely empty drain.
 *   * `resolveHostCallback` re-enters the guest synchronously, so calls queued
 *     by that re-entry appear only in a *subsequent* drain. Resolving a batch
 *     without re-draining between entries silently drops work — hence the
 *     explicit FIFO rather than a `for` loop over one drain.
 *
 * The budget is renewed before each re-entry. Zipp's ceiling is a lifetime
 * total, which would put a fuse on the whole workflow; renewing per re-entry
 * converts it into a per-step bound, so no single step can run away while a
 * legitimately long workflow still completes. Renewal is host-only — a method
 * on the Engine binding, unreachable from guest code — so a guest cannot raise
 * its own ceiling.
 */
export class ZippSession {
  private readonly engine: ZippEngine;
  private readonly hooks: ZippSessionHooks;
  private readonly pending: ZippHostCall[] = [];
  /** The parts of the answer so far (KIND_FINISH_PART). */
  private readonly finishParts: string[] = [];
  private readonly instructionBudgetSteps: number | undefined;
  private settled = false;
  private aborted = false;
  /** The step running, as its `__oaiyStep` said (see `ZIPP_STEP_OPERATION`): the node a ceiling stopped. */
  private step: string | null = null;

  constructor(engine: ZippEngine, hooks: ZippSessionHooks, opts: ZippSessionOptions = {}) {
    this.engine = engine;
    this.hooks = hooks;
    const steps = opts.instructionBudgetSteps;
    if (steps !== undefined) {
      if (!Number.isInteger(steps) || steps < 1 || steps > ZIPP_MAX_INSTRUCTION_BUDGET_STEPS) {
        throw new RangeError(
          `instructionBudgetSteps must be an integer from 1 to ${ZIPP_MAX_INSTRUCTION_BUDGET_STEPS}, not ${String(steps)}`,
        );
      }
    }
    this.instructionBudgetSteps = steps;
  }

  /**
   * Compile and run `script` to completion. Resolves when the workflow has
   * settled; the result itself is delivered through `onFinish` / `onError`,
   * matching the callback shape the Worker protocol already uses.
   */
  async run(script: string): Promise<void> {
    // Sized BEFORE initScript so the allowance governs the top level as well
    // as every re-entry: `renewInstructionBudget` restores the size set here
    // rather than the engine's default. A host that asked for a budget must
    // get it — an engine that cannot take one, or refuses (it returns false
    // once budget has been spent), fails the run rather than running on the
    // default.
    if (this.instructionBudgetSteps !== undefined) {
      if (typeof this.engine.setInstructionBudget !== 'function') {
        this.fail('This Zipp engine cannot take an instruction budget (no setInstructionBudget)');
        return;
      }
      if (!this.engine.setInstructionBudget(this.instructionBudgetSteps)) {
        this.fail('Zipp refused the instruction budget: the engine has already spent budget');
        return;
      }
    }

    // Each step says it is starting (see `ZIPP_STEP_OPERATION`): granted before `initScript`, as the engine requires.
    // An engine without the bridge runs as before, its ceilings naming no node.
    if (typeof this.engine.setAppBridge === 'function' && typeof this.engine.setSyncHostCapabilities === 'function') {
      try {
        this.engine.setAppBridge({
          call: (kind: string, args: string[]) => {
            const id = String(args?.[0] ?? '');
            if (kind === ZIPP_STEP_OPERATION && STEP_ID.test(id)) this.step = id;
            return null;
          },
        });
        this.engine.setSyncHostCapabilities([`app.${ZIPP_STEP_OPERATION}`]);
      } catch {
        // (a build that refuses the grant runs without the marks)
      }
    }

    try {
      this.engine.initScript(script);
    } catch (e) {
      // (a step that ran past a ceiling at the top level is that step's failure, not a compile error)
      this.fail(this.isCeiling(e) ? this.ceiling(e) : `Zipp failed to compile the workflow: ${errText(e)}`);
      return;
    }

    try {
      await this.pump();
    } catch (e) {
      // Two things land here. The ordinary one is a resource ceiling —
      // `RangeError: script exceeded its memory budget` or its instruction
      // equivalent — which is sticky and terminal for the run but leaves the
      // Engine usable.
      //
      // The other is a WebAssembly trap (`RuntimeError: unreachable`). That is
      // terminal for the Engine too, and worse: `dispose()` then throws
      // "recursive use of an object detected", so the instance leaks. The
      // module itself survives, and the Worker is discarded after every run
      // regardless, so a trap costs one Worker that was going away anyway.
      //
      // Engine builds before zipp.org `833680d8` could be driven into that
      // trap deliberately, because the heap ceiling was re-checked on an
      // instruction stride and a single instruction can commit megabytes.
      // Every ZIPP release since v0.0.11 carries the fix (the engine is
      // installed from a release by scripts/fetch-zipp-release.mjs), but the
      // handling stays: a trap is always possible in principle, and treating
      // one as anything other than terminal would be a way to keep using a
      // poisoned Engine.
      //
      // A ceiling names the step that ran into it (see `ZIPP_STEP_OPERATION`); the engine is disposed by then.
      this.fail(this.isCeiling(e) ? this.ceiling(e) : errText(e));
    }
  }

  /** Whether `e` is one of the engine's own ceilings (the instruction or memory budget), not the guest's throw. */
  private isCeiling(e: unknown): boolean {
    try {
      if (typeof this.engine.lastErrorKind === 'function' && this.engine.lastErrorKind() === 'resource') return true;
    } catch {
      // (a disposed engine may not say)
    }
    return /exceeded its (?:instruction|memory) budget/.test(errText(e));
  }

  /** A ceiling's message, naming the step it stopped (`[oaiy-node:<id>] `) when one had said it was running. */
  private ceiling(e: unknown): string {
    const message = errText(e);
    return this.step && !/^(?:Error:\s*)*\[oaiy-node:/.test(message) ? `[oaiy-node:${this.step}] ${message}` : message;
  }

  /** Stop servicing calls. The Worker terminates itself right after. */
  abort(): void {
    this.aborted = true;
  }

  private async pump(): Promise<void> {
    this.drainInto();

    while (!this.settled && !this.aborted) {
      const call = this.pending.shift();
      if (!call) {
        // Nothing queued and nothing settled: the guest is not waiting on us
        // and will never wake up on its own — Zipp has no event loop and no
        // firing timers. Treat it as a stalled workflow rather than spinning.
        this.fail(
          'Workflow stalled: the script is not waiting on a host call and never signalled completion',
        );
        return;
      }

      if (call.kind === KIND_FINISH_PART) {
        this.finishParts.push(call.args[0] ?? '');
        continue;
      }
      if (call.kind === KIND_FINISH) {
        this.finish(parseFinishValue(this.finishParts.length ? this.finishParts.join('') + (call.args[0] ?? '') : call.args[0]));
        return;
      }
      if (call.kind === KIND_FINISH_ERROR) {
        this.fail(String(call.args[0] ?? 'Workflow failed'));
        return;
      }
      if (call.kind === KIND_CONSOLE) {
        this.forwardConsole(call.args);
        continue;
      }

      let result: unknown;
      try {
        result = await this.hooks.onHostCall(call.kind, call.args);
      } catch (e) {
        // The broker itself failed. Hand it to the guest as a normal rejected
        // await so user code can catch it, exactly as the in-thread path does.
        result = { __error__: errText(e) };
      }
      if (this.settled || this.aborted) return;

      // The engine ANSWERS the renewal request: `false` for a budget already
      // spent, or a disposed engine. Dropping that answer meant the next step
      // ran on whatever was left and failed `resource` somewhere in the user's
      // code, with nothing to say the ceiling had not been restored. A renewal
      // that did not happen fails the run, here, saying so.
      if (!this.engine.renewInstructionBudget()) {
        this.fail('Zipp would not renew the instruction budget after a host call');
        return;
      }
      this.engine.resolveHostCallback(call.id, result);
      this.drainInto();
    }
  }

  /**
   * Move everything the guest has queued into `pending`.
   *
   * A drain is bounded — per pass the engine delivers at most
   * `hostCallDrainRequests` calls and a ceiling of bytes/work — and reports
   * the cut through `hasMore` on the status-bearing form. That matters here
   * because console lines travel on the same queue and cost no round trip:
   * a burst of large lines between two awaits fills a whole pass with
   * console calls, the pump forwards them all without re-entering the guest,
   * and then finds `pending` empty while the guest's real `host.call` — the
   * one it is waiting on — is still sitting behind the cut. With the single
   * legacy pass that is reported as "Workflow stalled". So: keep draining
   * while the engine says there is more, up to the engine's own attempt
   * ceiling; anything beyond that waits for the next `drainInto`, after the
   * next re-entry (unreachable in practice — the guest queue holds 4096, one
   * pass delivers over 1600 at 20 KiB each).
   *
   * Without `drainPendingHostCallsStatus` there is one pass and no signal,
   * which is exactly the legacy behaviour above.
   */
  private drainInto(): void {
    for (let attempt = 0; attempt < ZIPP_HOST_CALL_DRAIN_ATTEMPTS; attempt++) {
      const status = this.drainOnce();
      for (const call of status.calls) this.pending.push(call);
      if (!status.hasMore) break;
    }
    this.drainEngineOutput();
  }

  private drainOnce(): { calls: ZippHostCall[]; hasMore: boolean } {
    if (typeof this.engine.drainPendingHostCallsStatus !== 'function') {
      return { calls: asHostCalls(this.engine.drainPendingHostCalls()), hasMore: false };
    }
    const raw = this.engine.drainPendingHostCallsStatus();
    const status = raw && typeof raw === 'object' ? (raw as { calls?: unknown; hasMore?: unknown }) : {};
    return { calls: asHostCalls(status.calls), hasMore: status.hasMore === true };
  }

  /**
   * Anything the guest logged through Zipp's intrinsic `console` rather than
   * the injected one. The wrapper's parameter shadows the intrinsic for all
   * user code, so this is normally empty — it exists so output from an
   * unexpected path is surfaced instead of silently dropped. Level is not
   * recoverable here, so it is reported as `log`.
   */
  private drainEngineOutput(): void {
    let lines: unknown;
    try {
      lines = this.engine.takeOutput();
    } catch {
      return;
    }
    if (!Array.isArray(lines) || lines.length === 0) return;
    for (const line of lines) this.hooks.onConsole('log', [String(line)]);
  }

  private forwardConsole(args: string[]): void {
    const level = CONSOLE_LEVELS.includes(args[0] as ZippConsoleLevel)
      ? (args[0] as ZippConsoleLevel)
      : 'log';
    let parts: string[] = [];
    try {
      const parsed = JSON.parse(args[1] ?? '[]');
      if (Array.isArray(parsed)) parts = parsed.map(String);
    } catch {
      parts = [String(args[1] ?? '')];
    }
    this.hooks.onConsole(level, parts);
  }

  private finish(value: unknown): void {
    if (this.settled) return;
    this.settled = true;
    this.drainEngineOutput();
    this.hooks.onFinish(value);
  }

  private fail(message: string): void {
    if (this.settled) return;
    this.settled = true;
    this.drainEngineOutput();
    this.hooks.onError(message);
  }
}

/**
 * `__system.finish` carries `JSON.stringify(item.value)`. An undefined
 * workflow result stringifies to `undefined`, which is not JSON — fall back to
 * the raw value rather than failing a workflow that simply returned nothing.
 */
function parseFinishValue(raw: string | undefined): unknown {
  if (typeof raw !== 'string' || raw === '') return null;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function errText(e: unknown): string {
  if (e instanceof Error) return e.message || String(e);
  return String(e);
}
