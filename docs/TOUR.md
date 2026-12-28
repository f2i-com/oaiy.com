# What OAIY does, part by part

The longer version of [the README](../README.md): what each part of OAIY is and what it
can do. To build or change it, see [Building OAIY from source](DEVELOPING.md).

## OAIY Desktop

A Tauri 2 app for Windows, Linux and Macs with Apple silicon (the Windows installers are the better tested), with its HTTP API (axum) on `127.0.0.1:17972`. Its sidebar:

- **Overview:** the phone, the language model, the next appointment, requests to
  confirm, plugins and services.
- **Work:**
  - **Agent:** the Agent app (below).
  - **Flows:** the flow editor, and the history of every flow run.
  - **AI Receptionist:** Phone, Calendar, Contacts, Messages, Hours & Services and
    Transfers, while a plugin provides the phone and the calendar.
- **Setup:**
  - **Engines:** the engines' own control pages, and model files.
  - **Services:** local services to install, start and stop (OAIY Voice, a Playwright
    browser, your own Python), with a bundled Python and reusable venvs.
  - **Connections:** apps and accounts allowed to use this computer, AI providers
    (ChatGPT through the Codex CLI, or a provider's API key), and plugins.
- **Settings**, with **Agent**: what the Agent may change, the model it thinks with, and
  every change it made.

The Agent, the flow editor and the engines' pages are webviews of their own, laid over
the dashboard's content area, so the Agent's page can be cross-origin isolated for its
code sandbox. The desktop starts the engines in its own process, supervises the plugins
and services, and keeps the link to a FormLogic account.

## The Agent

The [Agent app](../app/README.md) (`app/`) is a coding and
working agent:

- **Projects** with a file tree, an editor, a live preview (web pages, SoftN apps, 3D
  models) and a terminal, a bash-like shell on the [Zipp](https://github.com/f2i-com/zipp.org)
  VM with `git`, `node` and `python`. Code the agent runs can reach the project and
  nothing else, except what the network gate lets through.
- **A chat with a plan:** the agent sets a checklist, works through it step by step,
  reviews each step, and shows every tool it used. A conversations picker switches
  between a project's conversation and the phone's.
- **Its model** can come from OAIY's engines, ChatGPT or an AI provider in Settings → Agent.
  [Run Neutrino-2 locally](NEUTRINO-2.md) to use Fermion's original `.weights` files in
  the Agent and Flows. The web app also supports OpenAI-compatible servers and Anthropic's API.
  The web app installs from the browser as an app (Install app, in its menu), works offline
  and says when a new version is ready ([how](../app/README.md#installing-and-updating-the-web-app)).
- **Media:** pictures, video, speech, music, sound effects and 3D models from OAIY's
  engines, straight into the project, and background removal and upscaling.
- **The Front desk:** the phone's own project. Its **runner** is your conversation that
  directs the phone's agents; each person who calls or texts has **one conversation**
  with their calls and texts together; each call and text is answered by a sub-agent
  that reads the Front desk's brief and reference files. **Outreach** calls or texts a
  list of people with an objective and collects the results. The receptionist speaks
  for the business, as **Aokie** unless you name it otherwise.
- **The control MCP server:** the Agent checks and changes OAIY itself (models,
  services, plugins, flows, the calendar's settings, contacts) with tools of its own, behind
  a switch and an audit log. Calls, texts and flow tasks never get them. See
  [AGENT_CONTROL.md](AGENT_CONTROL.md).

## The AI Receptionist

The **Aokie Phone Bridge** plugin connects the business's mobile phone to the PC over
Bluetooth. OAIY hears and speaks with **OAIY Voice** (Parakeet speech-to-text and
Qwen3-TTS, in Rust on the GPU), and the Agent decides what to say. It listens the whole
call, takes turns like a person, keeps talking while a lookup runs, and records a
booking as a request for you to confirm. The Calendar, Hours & Services, Contacts and
Messages live on this computer and work offline; with a FormLogic account linked, the calendar
syncs with it. When you turn it on under Transfers, a caller who asks for you makes your Companion ring, and a
caller who cannot be put through can leave a message. See [RECEPTIONIST.md](RECEPTIONIST.md) and
[CALLS.md](CALLS.md).

## Flows

The flow editor (`platform/ui`) has **Workflows** (the canvas), **Data**, **Queue**,
**Packages** and **Settings**. The engine's models are typed nodes: image, video,
speech, music, sound effects, 3D models, background removal and upscaling, beside the
language model, speech-to-text and **Ask the Agent**. Python services added in OAIY's
Services are nodes too. A flow can be made a tool for the Agent, or run before or
instead of one of its own tools. Flows run on the ZIPP VM, in the editor and headless
through the `oaiy` CLI, which the desktop uses to run them.

## The engines

`oaiy-studio` (in `crates/`) supervises `oaiy-llm-server` (language models: GGUF and
safetensors read in place, experts streamed from the NVMe through a RAM cache to the
GPU) and `oaiy-media` (Qwen Image, SDXL, LTX video, Qwen3-TTS and Breeze TTS 2, MiniMax
Music 3, MOSS-SoundEffect, Pixal3D, BiRefNet, Real-ESRGAN, on Candle). It serves an
OpenAI-style gateway (`8080`) and its control pages (`7860`), downloads ready-to-run
models from its catalog, and runs them on a GPU of any make through WebGPU, else on
the CPU. See
[ENGINES.md](ENGINES.md) and [STUDIO.md](STUDIO.md).

## Plugins, setup and connections

- **Plugins** are supervised processes that speak JSON-RPC over stdio. Manifest
  schemaVersion 4 adds **modules** (a plugin provides the phone or the calendar),
  **agent tools**, and a **setup wizard** of its own. See [PLUGINS.md](PLUGINS.md).
- **Setup** asks for the essentials (your AI and what the Agent may change), then
  **Continue with the Agent**, or step by step yourself. See [SETUP.md](SETUP.md).
- **FormLogic:** a browser pairs with the desktop on the same computer; a linked account
  syncs the calendar offline-first, relays AI requests and flow runs to this computer
  from anywhere (end to end encrypted), and runs FormLogic's automations. See
  [platform/README.md](../platform/README.md#connect-formlogic-and-aokie) and
  [REMOTE_FORMLOGIC.md](../platform/docs/REMOTE_FORMLOGIC.md).
- **`oaiy-server`:** the desktop's API and services without a window, for a server.
