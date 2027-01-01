# Building OAIY from source

What to install, how to build and run each part, the tests, and where things are. To only
use OAIY, [download it](https://github.com/f2i-com/oaiy.com/releases/latest) instead.

## Prerequisites

- **Rust** (stable) and **Node.js 24** with npm.
- **Windows:** the Visual Studio 2022 C++ build tools and WebView2, as
  [Tauri](https://tauri.app/start/prerequisites/) needs.
- **For the engines' GPU:** a graphics card of any make with a current driver (Direct3D
  12, Vulkan or Metal). The engines run on it through WebGPU, and on the CPU without
  one; nothing of a GPU's is needed to build them.
- **For ChatGPT:** the Codex CLI, signed in from OAIY.
- **For the phone:** the Aokie plugin, and Bluetooth to reach the phone (see
  [Aokie's contract](ecosystem/AOKIE_CONTRACT.md)).
- Chrome or Edge, for the end-to-end tests.

`npm ci` in `app/` fetches and checks the Zipp engine (`public/zipp/`); the flow editor
and the CLI install theirs from a checksummed ZIPP release before they build or test.

## The engines

```sh
# The host:
cargo build --release -p oaiy-studio -p oaiy-studio-tray

# The engines too: oaiy-media, oaiy-llm-server and the host
pwsh tools/qwen-image/build.ps1

target/release/oaiy-studio          # its control pages open in a browser window
```

A portable engines folder, its configuration and getting models are in
[STUDIO.md](STUDIO.md).

## OAIY Desktop

The desktop shows the Agent and the flow editor from their builds, and ships the CLI
that runs flows:

```sh
cd app && npm ci && npm run build:desktop && cd ..             # the Agent: app/dist (and the SoftN runtime its app preview needs)
cd platform/ui && npm ci && npm run build && cd ../..          # the flow editor: platform/ui/dist
cd platform/cli && npm ci && npm run build && cd ../..         # the flow runner

cd platform/desktop
npm ci
npm run sync-cli       # stages the CLI into src-tauri/resources/cli
npm run tauri:dev      # the dashboard on Vite (17973) and a debug build of the desktop
npm run tauri:build    # the installers, under src-tauri/target/release/bundle/
```

`tauri:build` first stages the Agent's and the flow editor's builds into
`src-tauri/resources/app` and `resources/flows` (`npm run stage-pages`), and the portable
language-model engine, the media engine and OAIY's voice into `resources/engines`
(`npm run stage-engines`; build them first with `cargo build --release -p oaiy-llm-server
--no-default-features --features webgpu --bin oaiy-llm-server-webgpu`, `cargo build
--release -p oaiy-media` and `cargo build --release -p oaiy-voice`), so the installers carry them, and it stops if any is
missing or incomplete. `tauri:dev` needs none of
that: it serves them from their build folders. [RELEASING.md](RELEASING.md) says
what a release contains and how to make one.

The desktop listens on the same ports as an installed OAIY, so run one at a time. A
debug build uses an `oaiy-studio` that is already running; a release build starts the
engines itself, finding their programs beside it, in `OAIY_ENGINES_DIR`, or in the
repository's `target/release`. `OAIY_APP_DIST` and `OAIY_FLOWS_DIST` point the desktop
at other builds of the Agent and the flow editor.

## The headless server

```sh
cd platform/desktop/src-tauri
cargo build --release --no-default-features --features web,engines --bin oaiy-server
export OAIY_SERVER_TOKEN="$(openssl rand -base64 32)"
./target/release/oaiy-server
curl http://127.0.0.1:17972/api/health
```

Without the `gui` feature there is no Tauri, WebView or GTK. The `web` feature is the web login
(the owner's password, the sign-in page, `oaiy-server auth init`): the release builds the server with it, and a
server put on a network needs it. The `engines` feature starts the AI engines beside the server, from
`OAIY_ENGINES_DIR`, `resources/engines` or the repository's `target/release`. `npm run build:server` in
`platform/desktop` builds the dashboard it serves. [SERVER.md](SERVER.md) is the guide for the person who runs one. It is
configured by environment variables, among them:

| Variable | Default | What |
|---|---|---|
| `OAIY_DATA_DIR` | `~/.oaiy-server` | its data folder |
| `OAIY_SERVER_PORT` | `17972` | the port |
| `OAIY_SERVER_BIND` | loopback | `lan` listens on every interface, bearer tokens only, and needs an owner login first (`oaiy-server auth init`); or an address |
| `OAIY_PUBLIC_URL`, `OAIY_TRUSTED_PROXIES` | none | `https://<host>` of the dashboard when a reverse proxy is in front, and the proxy's address or network (required with a bind beyond loopback) |
| `OAIY_SERVER_TOKEN` | none | a bearer token for its protected routes: 32 to 256 characters, no common pattern (a guard against the obvious, not a strength meter: `openssl rand -base64 32`); one that has one stops the server (exit 78) |
| `OAIY_ENGINES` | on | `off` runs no AI engines |
| `OAIY_ENGINES_UI` | none | an `oaiy-studio` started apart from the server, to relay (`http://127.0.0.1:7860`); the server then starts none |
| `OAIY_VOICE_GATEWAY` | on | `off` (or `0`, `false`) leaves 17872 alone, for a server run beside a desktop; a port from 1024 up serves the gateway there; anything else (`on`, `1`) is on, at 17872 |
| `OAIY_PLUGIN_SOURCES` | none | a folder of plugin folders the setup catalog offers |
| `OAIY_MODELS_DIR`, `OAIY_HF_TOKEN` | | where downloads go, and a Hugging Face token |

See [platform/desktop/README.md](../platform/desktop/README.md#headless-server-oaiy-server).

## Working on one part

```sh
cd platform/desktop && npm run dev   # the dashboard alone: Vite on 17973, API at 127.0.0.1:17972
cd app && npm run dev                # the Agent in a browser: http://localhost:5317
cd platform/ui && npm run dev        # the flow editor: http://localhost:5173/app.html
```

## Tests

| Where | Command | What |
|---|---|---|
| root | `cargo test` | the engines' default crates; `--workspace` adds the Candle crates (media and speech). The tests that need a GPU or a model on disk are ignored |
| `app/` | `npm test`, `npm run test:e2e` | unit tests; the app in headless Chrome with a scripted model |
| `platform/desktop/` | `npm test` | the dashboard (Vitest) |
| `platform/desktop/src-tauri/` | `cargo test --no-default-features`, `cargo test --features gui` | the desktop's Rust, headless and with the GUI |
| `platform/ui/` | `npm test` | the flow editor: types, node contracts, the ZIPP engines |
| `platform/cli/` | `npm run build && npm test` | the CLI and its ZIPP guards |
| `web/` | `npm test`, `npm run test:e2e`, `npm run test:mutations` | the OAIY web app's providers origin: typecheck and unit tests (the CI gate runs these); real-browser tests and the mutation checks (by hand) |

`platform/TESTING.md` has the details. The CI and release workflows are in
`.github/workflows`; automatic CI is paused, so `ci.yml` is started by hand, and a
release is made by tagging a version: see [RELEASING.md](RELEASING.md).

## How the parts run together

Calls and texts come in as events on the desktop's event stream; the Agent's page
follows it and answers each in that person's conversation. The engines run in the
desktop's own process (`oaiy_studio::launch`); a debug build attaches to an
`oaiy-studio` you run yourself, so rebuilding the desktop does not unload the model.

| Port | What |
|---|---|
| `17972` | OAIY Desktop: the HTTP API, pairing, plugins, runs, the control MCP server |
| `17872` | The voice gateway: the AI gateway for plugins, and a call's audio |
| `8080` | The engines' OpenAI-style gateway |
| `7860` | The engines' control pages and API |
| `8783` | OAIY Voice |

Where another program holds `8080` or `7860` (or Windows keeps it reserved, or holds it a
minute after an OAIY that ended suddenly), the engines take the next free port of the 20
after it, else any free one, and say so in Engines → Logs. The window, the Engines page,
the Agent and the flows ask OAIY Desktop where they are (`GET /api/engines`'s `gatewayUrl`),
so nothing needs changing; an address typed by hand elsewhere (a CLI's `--backend`, another
program's settings) does.

## Repository layout

| Folder | What |
|---|---|
| [`crates/`](../crates/) | The engines, in Rust: `oaiy-engine` (the core), `oaiy-llm-server` (the language models: the GGUF ones and DeepSeek-V4.1) and `oaiy-llm-cli`, `oaiy-media`, `oaiy-tts`, `oaiy-voice`, `oaiy-image`, `oaiy-studio` and `oaiy-studio-tray`, and the GGUF stack (`gguf`, `ggml-quants`, `ggml-rs`, `ggml-rs-wgpu`, `tokenizer`) |
| [`app/`](../app/) | The Agent app (TypeScript, Vite) |
| [`platform/desktop/`](../platform/desktop/) | OAIY Desktop: the dashboard (React), the Tauri 2 and axum host, and `oaiy-server` |
| [`platform/ui/`](../platform/ui/) | The flow editor and its bundled nodes |
| [`platform/cli/`](../platform/cli/) | `oaiy`, the headless flow runner |
| [`platform/protocol/`](../platform/protocol/) | The OAIY Bridge Protocol, its schemas and a TypeScript client |
| [`platform/api/`](../platform/api/) | An optional PHP API for shared flows and remote runs |
| [`config/`](../config/) | Example configurations for the engines |
| [`tools/`](../tools/) | Build scripts, and reference tools for checking the engines |
| [`docs/`](README.md) | The documentation |

The repository joins three projects with their histories: the engines (formerly nrob)
at the root, the agent in `app/`, and the previous OAIY in `platform/`.
`git log -- <path>` follows a file back into its project.
