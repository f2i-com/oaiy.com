# Zipp's app bridge

OAIY's sandbox gives guest programs synchronous file and network access (Node's `fs.readFileSync`, the shell's `cat`, `curl`) by blocking the Worker on a `SharedArrayBuffer` while the page answers.

## Status

The bridge is in ZIPP since v0.0.22 (`crates/zipp-wasm`, with the boundary check `tests/node/app-bridge.cjs`), and
OAIY installs ZIPP v0.0.58 through `scripts/fetch-zipp.mjs`. Since v0.0.26 each engine ships as one `.wasm` that
carries its bindings in a `zipp.glue` section, installed as `zipp_wasm.js` beside the module.

The sandbox Worker feature-detects `Engine.prototype.setAppBridge`.

- **An engine with the bridge** (v0.0.22 and later) answers `host.callSync(kind, …)` through it, with each of the
  sandbox's operations granted exactly as `app.<kind>`.
- **An engine without it** (v0.0.21 and earlier) has the same calls ride the synchronous `localStorage.getItem`
  bridge with a reserved key prefix. Ordinary `localStorage` keys stay inert. The tunnel stays as the fallback.

Both paths passed `tests/e2e/run.mjs`: the tunnel on v0.0.21, the bridge on v0.0.22 (11 October 2026), on
v0.0.23 (13 October 2026), on v0.0.24 (14 October 2026), on v0.0.25 (16 October 2026), on v0.0.26 (18 October
2026), on v0.0.27 (19 October 2026), on v0.0.29 (23 October 2026), on v0.0.32 (30 October 2026), on v0.0.33
(7 November 2026), on v0.0.56 (28 December 2026), on v0.0.57 (29 December 2026) and on v0.0.58 (30 December
2026).

SoftN's hosted runtime is another matter: it takes the engine's module from the Agent and binds it with the
bindings of the ZIPP release it was built with, so the Agent's engine has to be that release's
(`softnZippBytes` in `src/preview/preview.ts`: the Agent's own when the runtime's manifest names the same module;
where it names another, the preview says which two releases to bring together, `engineMismatch` in
`src/preview/liveFrame.ts`, and opens no frame. Through v0.0.34 the runtime carried a copy of its engine, which was
given instead; from v0.0.35 it carries none, so the two pins move together). SoftN v0.0.18 was built with ZIPP v0.0.21, v0.0.19 with v0.0.22, v0.0.20 with
v0.0.23, v0.0.21 with v0.0.24, v0.0.22 with v0.0.25, v0.0.23 with v0.0.26, v0.0.24 with v0.0.27, v0.0.25 and v0.0.26
with v0.0.29, v0.0.27 to v0.0.31 with v0.0.32, and v0.0.32 to v0.0.38 with v0.0.33. SoftN v0.0.39 through
v0.0.47 use ZIPP v0.0.35, v0.0.48 uses ZIPP v0.0.36, v0.0.49–v0.0.50 use ZIPP v0.0.37, v0.0.52 uses ZIPP v0.0.41, v0.0.53–v0.0.54 use ZIPP v0.0.42, v0.0.55 uses ZIPP v0.0.44, v0.0.56–v0.0.57 use ZIPP v0.0.45, v0.0.58 uses ZIPP v0.0.48, v0.0.61–v0.0.62 use ZIPP v0.0.50, v0.0.63 uses ZIPP v0.0.53, v0.0.64 uses ZIPP v0.0.54, v0.0.65–v0.0.66 use ZIPP v0.0.56, and v0.0.67 uses ZIPP v0.0.57.
[SoftN v0.0.69](https://github.com/f2i-com/softn.com/releases/tag/v0.0.69) and the OAIY Agent share the
`javascript-python-base` module from [ZIPP v0.0.58](https://github.com/f2i-com/zipp.org/releases/tag/v0.0.58).

## The API (zipp-wasm)

- **`Engine.setAppBridge(adapter)`:** `adapter.call(kind: string, args: string[]) => any`, a synchronous, trusted host adapter. The kind arrives without its `app.` prefix. The return value reaches the guest as JSON; a throw reaches it only as an opaque failure, so return errors as data.
- **Grants:** `setSyncHostCapabilities(["app.fs.read", …])`. Each kind must be a lowercase dotted name (`[a-z][a-z0-9._-]*`, no empty segments, within the 64-byte kind limit). The shape is checked before any lookup, and an ungranted kind is refused before the adapter is touched.
- **Arguments:** the adapter decides how many an operation takes. The synchronous envelope still bounds the argument count and total bytes in both directions.
- **Guest side:** `host.callSync(kind, ...args)`. It adds no new global, so a script's own `app` binding is unaffected.
