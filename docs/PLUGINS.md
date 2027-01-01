# Plugins

A plugin can add an inference engine, API routes, a device, connector commands,
events for flows, dashboard pages or tools for the Agent. [Avatar](AVATAR.md) adds
two video generators and a browser player. **Aokie Phone Bridge** brings a mobile
phone's calls and texts to [The AI Receptionist](RECEPTIONIST.md).

This page covers what a plugin is, its manifest (schemaVersion 4 or 5), and the setup wizard
a plugin declares. The host code is in `platform/desktop/src-tauri/src/plugins/`
(manifest, process, host), `modules/` (what plugins contribute) and `setup.rs` (the
wizard's record); the wizard's screens are in `platform/desktop/src/`.

## What a plugin is

A plugin is a folder, `<data>/plugins/<id>/`, holding a `manifest.json` and an
executable. OAIY runs the executable as a supervised process and talks to it in
JSON-RPC 2.0 over stdin and stdout:

- the host calls `plugin.init` (the handshake, 10 s), `plugin.health` (every 10 s),
  `connector.request` (one of its declared commands) and `plugin.shutdown`;
- the plugin sends `event.emit` (one of its declared events), `log.emit`, and requests
  such as `flow.run`.

A plugin that crashes is noticed within a second or so and restarted after 1, 4 and 16
seconds, then shown as crashed. One that OAIY starts itself (as OAIY starts, or after a
crash) and that cannot be launched or misses its handshake is tried again the same way; one
started from the Plugins page is not, as the person is told there and can press Start again.
A plugin that is refused (switched off, not trusted, a bad manifest) is not tried again: the
answer would be the same. A minute of running gives the attempts back.

The standalone studio starts a plugin that ended by itself again after the same waits, with the
same three tries, given back after a minute of running. One that never came up is left until
**Restart** is pressed, and it does not ask `plugin.health`: it sees a plugin that ended, not
one that hangs.

**Its environment** is built from nothing: a fixed set of `OAIY_*` values, the few OS
variables a process needs, the person's own folders (`USERPROFILE`, `APPDATA`,
`LOCALAPPDATA` on Windows, `HOME` elsewhere) and the choice of GPU
(`CUDA_VISIBLE_DEVICES`, `WGPU_BACKEND` and the like), never what else OAIY's own environment
holds. The list is `OS_ENV_ALLOW_LIST` in `plugins/runner.rs`. Of OAIY's own keys, the
gateway's goes only to a plugin that declares `oaiy.gateway.call`, and the voice gateway's token
only to the phone's plugin. `entry.command` must be a path inside the plugin's folder.

**Its own folder is read-only by contract.** What was signed or trusted is every file in it,
so a file the plugin writes there makes it another package, which OAIY does not start. It
keeps its files in `OAIY_PLUGIN_DATA_DIR`. For Python, which would write `__pycache__` beside
the modules it imports, OAIY sets `PYTHONDONTWRITEBYTECODE=1`; a plugin that starts Python
with `-I` or `-E`, which ignore that, passes `-B` as well.

**Installing.** In **Connections → Plugins**, from a folder, `.zip` or `.tar.gz` on this
computer (or from the setup wizard's catalog). A plugin is native code: install only
plugins you trust, and see [Package trust](#package-trust) for what OAIY checks. After an
install from the dashboard, the plugin's own setup wizard runs.

**Nothing it did not declare can happen.** The manifest is the plugin's whole
permission surface: its capabilities, connectors, commands and events. A wildcard such
as `connector.aokie.*` is expanded against the connector's declared commands when the
manifest loads, so what the person accepts is a fixed list, not a pattern that grows
with an update.

**A bad manifest is loud.** A manifest that cannot be read, or asks for something this
OAIY does not support, leaves the plugin disabled with the reason shown, never silently
missing. A bad `ui` entry is dropped with a warning instead: presentation never stops a
plugin from loading.

**What a plugin may ask of OAIY.** `plugin.init` carries `hostCalls`, the requests this
OAIY answers (`flow.run`, `companion.admission`, `oaiy.ring.plan`, `oaiy.ring.opened`,
`oaiy.browser.open`); a plugin uses one it finds there and keeps its own way where it does
not, as an older OAIY announces nothing of it. Each is still held to its capability, and a
refusal comes back as a JSON-RPC error whose `data.code` says why (`capability_denied`,
`invalid_request`, `unavailable`).

- `oaiy.browser.open {url}` → `{ok: true}` opens a web page in the person's browser, for a
  plugin that declares the capability `oaiy.browser.open` by that name (the host wildcard
  `oaiy.*` does not reach it). OAIY opens it from its own process: on Windows a plugin runs
  inside the job that ends with OAIY, so a browser the plugin starts itself is ended with
  OAIY, with every tab in it. The address is held to the rule OAIY's own sign-in pages are:
  https to any host, plain http only to this computer or a `.local` name, no user name in
  it, no quote or control character, at most 4096 bytes. No list of hosts: a plugin
  declares none, and one that signs a person in does it at whichever server they name.

## Package trust

A plugin is native code that runs with your permissions, so its folder is part of what
you trust. OAIY checks it: a release bundle that carries a publisher's signature is
verified, and nothing that fails its own signature is ever started. The check is
`plugins/trust.rs`, a port of the one FormLogic Desktop had, made to read exactly what
Aokie's `crates/package-signer` writes.

**The signature.** A signed bundle has a `package-manifest.json` at its root: an
Ed25519 signature over a list of every file in the bundle, each with its SHA-256 and
size (`package-signer sign --dir <bundle> --name <name> --version <v> --key-id <id>
--key-file <seed>` makes it; `keygen` makes the key). OAIY verifies the signature under a
pinned publisher key, then that every listed file is there with exactly that digest, that
`manifest.json` (which names the command to run) is one of them, and that **no other file
is in the folder**, executable or not: the bundle is immutable, as `package-signer verify`
has it. That is why a plugin's writable folder is `<data>/plugin-data/<id>`, outside the
bundle.

**Who is trusted.** `resources/trusted-publishers.json`, compiled into the app, pins each
publisher key: its id (the envelope's `keyId`), a name, the public key, and the plugin ids
it may sign. Today that is Aokie's release key `fl-aokie-2026a`, for `aokie` alone: the
key that signs Aokie cannot sign a plugin called anything else. A new publisher is a new
entry; rotating a key is a second entry beside the first; removing an entry revokes it.

**What a package is found to be** (`trust.state`, with `publisher` and `reason`, in
`GET /api/plugins`, and as a badge on the Plugins page):

| State | Meaning | Starts? |
|---|---|---|
| `verified` | Signed by a pinned publisher for this plugin; every file as signed. | yes |
| `quarantined` | It carries a signature that does not check out: a file changed, missing or added, a bad signature, a key that is not pinned, a publisher that may not sign this plugin. The reason names what. | never, in any build |
| `unsigned` | No signature, in a release build, and you have not trusted this package. | no, until you trust it |
| `unsigned-dev` | No signature, in a developer build. | yes |
| `trusted-local` | No signature, and you trusted this exact package. | yes |

A package that may not run is listed as disabled with the reason, and has no manifest: the
modules, pages, agent tools, setup steps, service definitions and screens are all built
from the manifest, and none of them may come from a folder that failed its check. A plugin
that is already running when its folder stops verifying is left running, so a live call is
not dropped, and says so on its card. It keeps the manifest it was started from (an edit to
`manifest.json` under it widens nothing it may do), it serves no screens and offers no
service definitions, and it is not started again.

**When it is checked.** When the plugins folder is scanned (the listing is polled every
couple of seconds, so a cheap fingerprint of the folder, with no reading of files, decides
whether the last answer still stands); when a plugin is installed, on the staged copy,
before anything is replaced; and **again from the bytes just before every launch**, whether
by a click, at boot or as a restart after a crash. A scan's answer is only a display: what
starts a process is the check made a moment before it, so a file swapped between the scan
and the launch is caught. (The check and the process creation are still two steps; the
folder is in your own data directory, so this guards against a tampered download, a
swapped file or a stale copy, not against malware already running as you.)

**What is built from what was checked.** A scan builds a plugin from `manifest.json`, so it
hands the check the bytes it read: an answer only stands for a folder whose manifest is
exactly those bytes, and a manifest rewritten to the same length with its modified time put
back, which the fingerprint cannot see, is caught there. The launch goes further. Its
permit carries the folder that was checked and the manifest parsed from the very bytes that
were hashed, and `PluginProcess::spawn` takes both from it: nothing is started that the
verified manifest does not name. That entry is a path inside the folder. A `:` in it, which
on Windows is a drive or an alternate data stream of a file (a stream is in no listing and
no digest), is refused when the manifest loads, whoever signed it. A file with a stream is
not refused for having one: Windows marks downloaded files with a `Zone.Identifier` stream.
The screens a plugin serves to the dashboard are read from a signed package only when their
bytes are what the signature lists. The fingerprint still cannot see any other file
rewritten to the same size with its time put back, so between scans the listing can be
stale for one; the launch check reads every file, and is what decides whether a process
starts.

**State kept inside a package.** Older versions of a plugin kept their own state in
`<plugin>/data`. A scan moves it out of a signed bundle, to `<data>/plugin-data/<id>`, only
when that is what makes the bundle verify: the signature holds, it lists nothing under
`data/` (a `data` folder a publisher signed is theirs, not the plugin's state), and every
other file is as signed. A package that fails for any other reason is left as found, and a
link named `data` is never moved. A launch moves it only for a package nothing verified;
trusting a package moves it first, so the trust survives the launch.

**Trusting an unsigned plugin.** In a release build a plugin with no signature does not
start. If you built it yourself or know where it came from, **Trust this plugin** on its
card (`POST /api/plugins/:id/trust`, which takes only the plugin's id) records a digest of
every file in its folder. That exact package starts; a change to any file, a new file or a
missing one is a different package and asks again. Uninstalling the plugin forgets it.
The decisions are in `<data>/plugins/trusted-plugins.json`. A package that carries a
signature cannot be trusted this way: its signature decides.

**Developer builds.** A debug build (`tauri dev`) starts unsigned plugins as it always
has, and shows them as `unsigned-dev`. A release build does too when
`OAIY_PLUGIN_DEV_MODE` is `1` or `true`. That variable has another job as well, choosing
whether a plugin simulates its hardware, and there `0` in a debug build means the real
dongle; it does not turn a debug build into one that refuses your local plugin, and a value
that means nothing never waives the check in a release build.

A developer build does not waive **quarantine**, though: a package that carries a
signature is claiming to be a release, and one that has drifted from it is exactly what
must not start silently. To work on a plugin, install it without `package-manifest.json`.
Copying a new build over a signed release, without deleting that file, leaves a
folder that no longer matches its signature; the plugin card lists the files that differ
and says to delete `package-manifest.json` so the plugin counts as unsigned.

**What it does not do.** It does not sandbox a plugin, and a verified plugin is trusted
code, not safe code. It checks that files are the ones a pinned publisher signed, not
that they are the newest: an older signed release verifies too. **Installing from the
network is still refused.** A plugin installs only from a folder, `.zip` or `.tar.gz` on
this computer, never a URL, and nothing here changes that: a signed package has to be on
the machine first, and signing does not make a download safe to fetch and run.

## The manifest

```json
{
  "schemaVersion": 4,
  "id": "aokie",
  "name": "Aokie Phone Bridge",
  "version": "0.1.0",
  "publisher": "Aokie",
  "pluginApiVersion": 1,
  "minDesktopVersion": "0.1.0",
  "entry": { "kind": "process", "command": "aokie-plugin.exe", "args": ["--stdio"] },
  "capabilities": ["flow.run", "connector.aokie.phone.status", "connector.aokie.sms.send"],
  "connectors": [{ "id": "aokie", "name": "Aokie Phone Bridge", "commands": ["phone.status", "sms.send", "settings.get", "settings.set"] }],
  "events": ["aokie.call.incoming", "aokie.sms.received"],
  "commands": { "journalled": ["sms.send"] },
  "serviceDefinitions": [{ "definitionFile": "definitions/phone.json" }],
  "ui": { "nav": [], "screens": [], "overview": [], "statusCards": [] },
  "modules": { "provides": ["phone", "calendar"] },
  "agentTools": [],
  "setup": { "version": 1, "title": "Set up the AI Receptionist", "steps": [] }
}
```

(Shortened from Aokie's own manifest.)

| Field | What |
|---|---|
| `schemaVersion` | 1 to 5. Version 4 adds `modules`, `agentTools` and `setup`. Version 5 adds `api` and `inference`. |
| `id`, `name`, `version`, `publisher`, `description` | Who it is. |
| `pluginApiVersion` | The process protocol version (1). |
| `minDesktopVersion` | Refused only when it is newer than this OAIY; a value that cannot be read is a warning. |
| `entry` | `{kind: "process", command, args}`: what to run. |
| `capabilities` | What it may do, wildcards expanded at load (at most 512). |
| `connectors` | Its command namespaces, each with its commands. A connector called after a plugin is that plugin's (the screens' `PluginHost.command` sends to the plugin's own id), and so is one a publisher is pinned for, installed or not: another plugin declaring it is refused, with the reason, as is each of two plugins declaring a name neither has. |
| `events` | The events it may emit, named under its own id (`aokie.call.incoming`; a `-` in the id is `_` in an event's name, so `acme-tools` emits `acme_tools.…`); others are dropped. A screen hears only its own plugin's events, and may subscribe only to the ones declared here. |
| `commands.journalled` | Commands with effects in the world (a dial, a text), which the host journals. |
| `serviceDefinitions` | Actions a flow can use as a service (the phone's `call.dial`, `sms.send`, …). |
| `ui` | Dashboard pages (`nav`, `sections`, `screens`: HTML the host shows with a `PluginHost` API), Overview cards (`overview`) and the polls they read (`statusCards`). A screen's `entry` and `files` are plain paths inside the plugin's folder, by the rule a signature's are (`/`-separated, relative, no `:`, `\`, `..` or trailing dot): a screen that lists anything else is left out with a warning. |
| `data` | What it keeps outside its own folder (`externalInventory`), for the person to see. |

### `modules`

`{"provides": ["phone", "calendar"]}` (or just the list). A module is a part of OAIY that
is there only while a plugin provides it:

- **phone:** calls and texts answered by the Agent, the Front desk in the Agent app,
  the Contacts page and outreach. A phone claim is honoured only when one of the
  plugin's connectors has the commands OAIY uses (`phone.status`, `sms.send`,
  `settings.get`, `settings.set`, `call.dial`). `{"provides": [...], "connector":
  "aokie"}` names that connector.
- **calendar:** the Calendar page, Hours & Services, and the calendar tools.

A module stays on while its plugin is installed and switched on, whether or not the
process is running at the moment, so a restart does not make pages flicker away. A
module that goes off keeps its data. When two plugins provide one module, the lowest
plugin id wins, with a warning. `GET /api/modules` (and `/api/modules/events`, sent on
every change) gives the modules and everything the plugins contribute, and `warnings`: what
could not be used and why, each `{message, pluginId?}`. `pluginId` is the plugin it is about,
which the Plugins page shows it with; one about several plugins has none.

### `agentTools`

Tools for the Agent, made from the plugin's own service-definition actions:

```json
"agentTools": [
  { "action": "aokie.phone/call.dial", "name": "phone_call", "audience": ["runner"],
    "confirm": "Call {number} and say: {openingLine}" }
]
```

- `action` is `<service definition id>/<action id>`, one of the plugin's own.
- `name` matches `^[a-z][a-z0-9_]{2,47}$` and is unique within the plugin.
- `audience` is where the tool is offered: `project`, `runner` (the Front desk's
  runner), `session:sms`, `session:call`, `session:task`. The default is `["project"]`.
- An action whose side effects are not `none` needs a `confirm` template: what the
  person is asked before it runs.

## The setup wizard

`setup` declares the steps that set the plugin up. The dashboard runs them as a wizard
after the plugin is installed from the dashboard, and the Agent can follow them with
[`plugin_setup_status`](AGENT_CONTROL.md#the-tools).

```json
"setup": {
  "version": 1,
  "title": "Set up the AI Receptionist",
  "steps": [
    { "id": "consent", "kind": "screen", "title": "Consent", "screen": "receptionist-home", "view": "consent",
      "done": { "command": "consent.get", "all": [{ "path": "mode", "equals": "enforce" }, { "path": "blocked", "equals": null }] } },
    { "id": "speech", "kind": "requirements", "title": "Hearing and speaking",
      "requires": [{ "kind": "service", "id": "oaiy-voice", "why": "Hears callers and speaks the replies." },
                   { "kind": "engineModel", "group": "llm", "why": "The agent that answers calls and texts." }] },
    { "id": "pair", "kind": "screen", "title": "Pair your phone", "screen": "receptionist-home", "view": "phone",
      "done": { "command": "phone.status", "path": "connected", "equals": true } },
    { "id": "behaviour", "kind": "settings", "title": "How calls are handled", "optional": true,
      "fields": [{ "key": "autoAnswer", "label": "Pick up calls by itself", "type": "bool" }] },
    { "id": "business", "kind": "host", "action": "calendar.business", "title": "Your business" },
    { "id": "answer", "kind": "host", "action": "phone.answerWithOaiy", "title": "Answer calls and texts with OAIY" }
  ]
}
```

(Shortened from Aokie's setup, which also has a step for its Bluetooth dongle's driver,
shown only when the phone is not reached natively.)

Every step has an `id` (`^[a-z][a-z0-9-]{0,39}$`, unique), a `kind` and a `title`, and
may have a `description`, `optional: true`, and `when` (a check: the step shows only
while it passes).

| Kind | What the step is |
|---|---|
| `permissions` | Accepting what the plugin may do (its capabilities, listed). The host always shows it first, declared or not, and only the person can accept it. |
| `requirements` | What must be on this computer, each with a `why`: `{kind: "service", id}` (a service installed) or `{kind: "engineModel", group}` (a model chosen in Engines for that group). A plugin cannot name a model: whatever the person chose meets it, and with none the wizard offers the engine catalog's recommended one. |
| `settings` | A small form: `fields` of type `bool`, `choice` (with `options`), `text` or `number`, read with `settings.get` and written with `settings.set` unless `read` and `write` name other commands. |
| `screen` | One of the plugin's own screens (`screen`), shown in setup mode with `view`, and an optional `done` check. |
| `host` | One of OAIY's own steps: `calendar.business` (the business's name, hours and services) or `phone.answerWithOaiy` (answer calls and texts with the Agent). An action this OAIY does not know is left out with a warning ("needs a newer OAIY"), so a newer plugin still loads. |

**Checks** (`done` and `when`) ask one of the plugin's commands and test its answer:
`{command, path, <test>}`, or `{command, all: [{path, <test>}, …]}`. The test is exactly
one of `equals` (any JSON value; a missing path equals `null`), `present`, `in` or
`notIn`. The command must be declared by one of the plugin's connectors and must not be
journalled; it is sent with no payload, and one that fails or takes more than 5 seconds
means "not yet". The manifest is refused for duplicate step ids, a screen that does not
exist, or a check or settings command that is undeclared or journalled.

**Checked, not only ticked.** In the wizard, whether a step is done is worked out from
its check each time it is shown. A plugin counts as set up when the setup `version` it
declares has been finished on this desktop or, when it has not, when all its steps'
`done` checks pass: a plugin that was set up before it had a wizard is not asked again.
A release that raises `setup.version` asks again, unless its checks all pass. Only what
cannot be checked is recorded, in `<data>/setup.json`: per plugin, the setup version
last finished, the steps recorded done or skipped, and the capabilities accepted.

### A plugin screen in setup mode

A `screen` step shows the plugin's screen in the wizard, a fresh document per step, in
setup mode: the host marks the document (`data-oaiy-setup="<view>"` on `<html>`, and
`window.__oaiySetup = {mode: "setup", step, view}`) so the screen can hide its own
chrome, and gives it `PluginHost.setup`:

| Call | What it does |
|---|---|
| `context()` | Resolves to `{mode: "setup", step, view}`. |
| `progress(fraction, text)` | Shows progress under the step (`fraction` 0 to 1, or `null`). |
| `done(detail?)` | Asks the wizard to run the step's `done` check now; a step with no check is recorded done. |
| `fail(message)` | Shows the message on the step. |
| `finish()` | The plugin's own setup is finished. |

The wizard tolerates the plugin restarting during a step (Aokie restarts itself after
installing a driver): a check that fails meanwhile only means "not yet".

### The routes

| Route | What |
|---|---|
| `GET /api/setup` | The record: the first run, and each plugin's finished version, steps and accepted capabilities |
| `GET /api/setup/catalog` | The plugins OAIY knows how to install |
| `GET /api/setup/plugins/:id` | Its declared setup, its capabilities, its record |
| `POST /api/setup/plugins/:id/steps/:step` | `{status: done \| skipped \| todo}` |
| `POST /api/setup/plugins/:id/finish` | Records its setup version as finished (refused until its capabilities are accepted) |
| `POST /api/setup/plugins/:id/check/:step[?check=when]` | Runs a step's check: `{passed, detail}` |

---

## API & Inference Extensions (`schemaVersion: 5`)

`schemaVersion: 5` extends plugins with two additive sections — **`api`** and **`inference`** — so new AI engines (custom LLMs, avatar models, rerankers, media pipelines) and new HTTP/streaming APIs can slot straight into both **OAIY Desktop** and standalone **`oaiy-studio`** without modifying OAIY core.

Both sections require `schemaVersion: 5`. Desktop registers running plugins with the Studio instance that it launches. When Desktop attaches to an independently running Studio, install API and inference plugins in that Studio.

Manage Desktop plugins through **Connections → Plugins**. The embedded Studio uses Desktop's verified registrations and skips local folder scans.

Standalone Studio accepts plugin installation, removal, restart and rescans only from the same computer. Its local loader starts enabled programs and extracts ZIP files from `plugins.dir` on startup and rescan. Only put trusted bundles there. Standalone Studio checks manifests and archive paths but does not verify publisher signatures. Set `plugins.enabled` to `false` to disable automatic loading.

Use `inference.kinds` for model discovery and the matching `oaiy.inference.<kind>` capability for each declared kind. Plugins may define a new kind such as `avatar`. The gateway routes LLM requests through the standard chat and completion endpoints. For other kinds, declare the generation API under `api.routes` and advertise its operations. A model listing alone does not add an HTTP handler.

### Loopback HTTP Transport

Stdio JSON-RPC 2.0 handles lifecycle (`plugin.init`, `plugin.health`, `connector.request`, `plugin.shutdown`), while high-bandwidth and streaming traffic (SSE tokens, MJPEG, fMP4, WebM, PCM audio, 64 MiB uploads) flows over a **private loopback HTTP/1.1 server**:

1. The host generates a fresh per-launch secret `OAIY_PLUGIN_HTTP_TOKEN` and passes it in the plugin's scrubbed environment (alongside `OAIY_PLUGIN_ID`, `OAIY_PLUGIN_DATA_DIR`, `OAIY_ENGINES_DIR`, `OAIY_MODELS_DIR`, `OAIY_CONFIG_ROOT`, `OAIY_PLUGIN_BROKER_URL`, `OAIY_PLUGIN_BROKER_TOKEN`, and — **only** when `oaiy.gateway.call` is declared — `OAIY_GATEWAY_URL` and `OAIY_GATEWAY_KEY`).
2. During `plugin.init`, the plugin binds `127.0.0.1:0`, enforces `Authorization: Bearer <OAIY_PLUGIN_HTTP_TOKEN>` on every HTTP request, and returns its address in the JSON-RPC result:
   ```json
   {
     "protocolVersion": 1,
     "httpEndpoint": { "addr": "127.0.0.1:54321" },
     "models": [{ "id": "my-custom-llm", "type": "llm", "loaded": true }]
   }
   ```
3. The host strictly verifies that `httpEndpoint.addr` is a loopback `IP:port` with a non-zero port (preventing SSRF to LAN/metadata/external addresses).

### Capabilities

| Capability | What it permits |
|---|---|
| `oaiy.api.route` | Mount custom HTTP / streaming route prefixes declared in `api.routes` |
| `oaiy.inference.<kind>` | Register models and handle inference for `<kind>` (`llm`, `image`, `video`, `avatar`, `speech`, `music`, `sound`, `model3d`, `embeddings`) |
| `oaiy.gateway.call` | Receive `OAIY_GATEWAY_URL` / `OAIY_GATEWAY_KEY` to call back into OAIY's default LLM, TTS, or Image endpoints |
| `oaiy.gpu.lease` | Coordinate VRAM leases with OAIY's GPU broker (`/api/plugins/gpu/acquire` and `/release`) |

### `api` Section (Custom HTTP / Streaming Routes)

```json
"api": {
  "transport": "loopback_http",
  "routes": [
    {
      "prefix": "/ext/my-plugin",
      "methods": ["GET", "POST"],
      "streaming": true,
      "auth": "gateway",
      "queryKeyAuth": false,
      "description": "Custom endpoints exposed through OAIY's gateway",
      "operations": [
        { "method": "GET", "path": "/ext/my-plugin/ping", "description": "Health check" }
      ]
    }
  ]
}
```

- **Prefix rules**: must start with `/v1/` or `/ext/<plugin-id>`, contain no `..`, `?`, `#`, whitespace, or control chars, and cannot shadow reserved core routes (`/health`, `/v1/discovery`, `/.well-known`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/files`, `/api`).
- **Zero-buffering streaming**: responses with `text/event-stream`, `multipart/x-mixed-replace`, `video/*`, `audio/pcm`, or `Transfer-Encoding: chunked` stream chunk-by-chunk straight to callers. Any other answer is passed on as it is read too, a file of any size with its `Content-Length`, and with the `Content-Range`, `Accept-Ranges`, `ETag` and `Last-Modified` the plugin gives it, so a `<video>` can seek (its `Range` and `If-Range` reach the plugin). List `HEAD` in `methods` to be asked for a head alone.
- **Discovery & auth**: mounted routes inherit OAIY's gateway Bearer API key + CORS gates (with optional `queryKeyAuth: true` for browser `<video>` / `<img>` / `EventSource` `?key=` auth) and appear automatically in `GET /v1/discovery`. Use a separate `auth: "open"` route for public static files. A nested route owns its subtree, including its method restrictions.

### `inference` Section (Custom LLMs, Media & GPU Leases)

```json
"inference": {
  "kinds": ["llm"],
  "modelCatalog": "catalog.json",
  "gpu": {
    "needsLease": true,
    "defaultVramGb": 8.0,
    "canUnload": true,
    "devicePolicy": "auto"
  },
  "endpoints": {
    "health": "/health",
    "models": "/v1/models",
    "chat": "/v1/chat/completions",
    "completions": "/v1/completions",
    "unload": "/internal/unload"
  }
}
```

- **LLM routing**: models advertised by an `inference.kinds: ["llm"]` plugin appear in `GET /v1/models` and `GET /v1/discovery`. Calls to `POST /v1/chat/completions` or `POST /v1/completions` naming that model (or `"plugin:<id>/<model>"`) stream directly to the plugin without launching `oaiy-llm-server`. When names collide, the built-in model keeps the short name and the plugin model uses its qualified name. The Studio Playground lists plugin LLMs under their provider.
- **Model catalog**: an optional `modelCatalog` (plain relative path confined to the plugin bundle) merges its `models[]` download cards directly into OAIY Studio's Get Models catalog (`GET /api/downloads`).
- **GPU lease broker & unload**: when `gpu.canUnload` is `true`, Studio invokes `POST <endpoints.unload>` before it loads a language model onto the shared GPU and before a media job starts there, unless `gpu.devicePolicy` is `coexist` (both fit) or the plugin is at a request that is not a `GET` or `HEAD`. `POST /api/plugins/:id/unload` (the page's **Unload GPU**) asks at any time. A plugin that cannot let go yet answers `{"ok": false, "error": "why"}`, and keeps its lease.
- **`pause_llm`**: a lease acquired with `device_policy` `pause_llm`, or a chat with the model of a plugin whose `gpu.devicePolicy` is `pause_llm` (and `needsLease` true), stops OAIY's language model. It comes back with the model it held (unless `media.resume_llm` is off) once no such lease is held and the plugin is at no request. Where the plugin took no lease, that is `media.keep_minutes` after its last request. So release the lease as soon as the GPU is free.

### Reference Plugins in This Repo

- **`examples/plugins/template-llm/`** — minimal Python template demonstrating custom LLM inference (buffered + streaming SSE), custom `/ext/template-llm/*` routes, `catalog.json`, and `/internal/unload`.
- **[Avatar](AVATAR.md)** in `plugins/avatar/` adds LongCat Avatar and Vidu-S3 generation, CPU-only playback of phoneme frames, TTS.computer v1.6.0, gateway LLM callbacks and GPU leases.

### Studio Control API Endpoints

| Route | What |
|---|---|
| `GET /api/plugins` | List Desktop-verified and standalone Studio plugins, routes, models, and GPU leases |
| `POST /api/plugins/install` | Install a ZIP from an upload or local path |
| `DELETE /api/plugins/:id` | Remove a standalone plugin bundle |
| `POST /api/plugins/rescan` | Rescan `plugins.dir` (default `plugins/`) and start/stop standalone plugins |
| `POST /api/plugins/:id/restart` | Restart a standalone Studio plugin |
| `POST /api/plugins/:id/unload` | Ask a `canUnload` inference plugin to release GPU VRAM (`/internal/unload`) |
| `GET /api/logs?source=plugins` | Stream plugin supervisor and child logs |
