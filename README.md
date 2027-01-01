<div align="center">

<img src="platform/ui/public/icon-192.png" width="92" alt="">

# OAIY

**Orchestrate AI Yourself**

One app for your computer: an agent that builds things, a receptionist for your phone,<br>
flows for the chores, and the AI models behind them.

<a href="https://github.com/f2i-com/oaiy.com/releases/latest"><img src="docs/images/readme/download.svg" height="46" alt="Download OAIY"></a>&nbsp;
<a href="https://oaiy.com/workspace.html"><img src="docs/images/readme/browser.svg" height="46" alt="Open OAIY in your browser"></a>

Windows · Mac with Apple silicon · Linux · any modern browser

[The Agent](#ask-for-it-and-watch-it-being-made) ·
[Phone](#have-your-phone-answered) ·
[Flows](#turn-a-chore-into-a-flow) ·
[Models](#choose-where-the-ai-runs) ·
[Install](#get-oaiy) ·
[Docs](docs/README.md)

<p><picture>
<source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: light)" srcset="docs/images/readme/hero-light.webp">
<source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/hero-dark.webp">
<source media="(prefers-color-scheme: light)" srcset="docs/images/readme/demo-light.webp">
<img src="docs/images/readme/demo-dark.webp" alt="The Agent is asked for an interactive solar system. It plans four steps, writes the files, checks the page, and the finished solar system runs beside the chat." width="100%">
</picture></p>

<sub>One request, and the page the Agent made for it. The demo is scripted and sped up: <a href="#about-the-pictures">about the pictures</a>.</sub>

</div>

## Ask for it, and watch it being made

Tell the Agent what you want. It plans the steps, works through them, and checks the
result, with the files, a terminal and a live preview beside the chat.

- **Build** web pages, games, small apps and documents, or work on a project you already have.
- **Run code safely.** JavaScript and Python run in a sandbox that can reach your project
  and nothing else, except the sites you allow.
- **Make media.** Pictures, video, speech, music, sound effects and 3D models go straight
  into the project.
- **Stay in charge.** See every tool it used and every file it changed, and undo a change
  you don't like.

[More about the Agent](app/README.md)

## Have your phone answered

Connect your business mobile over Bluetooth and the Agent answers its calls and texts. It
knows your services, prices and hours, offers a free time, and takes the booking.

<p><picture>
<source media="(prefers-color-scheme: light)" srcset="docs/images/readme/call-light.webp">
<img src="docs/images/readme/call-dark.webp" alt="A live phone call: the caller asks for Thursday morning, the receptionist offers nine o’clock and requests the booking" width="100%">
</picture></p>

**Nothing is booked behind your back.** Each booking arrives as a request for you to
confirm, and OAIY can text the customer when you do.

<p><picture>
<source media="(prefers-color-scheme: light)" srcset="docs/images/readme/calendar-light.webp">
<img src="docs/images/readme/calendar-dark.webp" alt="The calendar for a week, with three booking requests waiting above it, each with Confirm and Decline" width="100%">
</picture></p>

It also remembers the people who get in touch, takes messages, and can call or text a list
of people for you. Turn on transfers and it tries to put callers through to you. This part
needs the Aokie Phone Bridge plugin. [Set up the receptionist](docs/RECEPTIONIST.md)

## Turn a chore into a flow

Join steps on a canvas and run them whenever you like. This one takes a photo and a few
notes, cuts out the background and writes the shop listing.

<p><picture>
<source media="(prefers-color-scheme: light)" srcset="docs/images/readme/flows-light.webp">
<img src="docs/images/readme/flows-dark.webp" alt="A flow in the editor: a photo of a vase goes to Remove Background and to a language model, which give a cut-out picture and a shop listing" width="100%">
</picture></p>

Use models, web requests, files, your own code and Python services as steps. Start a flow
yourself, from the command line, or when something happens, such as a call ending. The
Agent can use a flow as a tool, and a flow can hand a task to the Agent. [More about flows](platform/README.md)

## Choose where the AI runs

**On your computer.** Pick a model from the catalogue and OAIY downloads it, sets it up and
tells you whether it fits. It runs on a graphics card of any make, or on the processor
without one.

<p><picture>
<source media="(prefers-color-scheme: light)" srcset="docs/images/readme/engines-light.webp">
<img src="docs/images/readme/engines-dark.webp" alt="The model catalogue: chat, image, speech and sound models, each with its download size, the memory it needs and whether it fits this computer" width="100%">
</picture></p>

**Or with a provider.** Use your ChatGPT account, or an API key from another AI provider. In
the browser you can also connect Ollama, LM Studio or any other OpenAI-compatible server.

Other programs on your computer can use OAIY's models too, through an OpenAI-style API.
[More about the engines](docs/STUDIO.md)

**In your own apps.** An app can have several AI agents, each with a different model: one on your computer, another from a
provider. You choose the models and a spending limit when the app asks, and the app never sees a key.
[How apps use OAIY's models](docs/ORCHESTRATION.md) · [How the Agent looks things up](docs/WEB.md)

> [!NOTE]
> Projects, contacts, messages and the calendar are kept on your computer. When you choose an online
> provider, what you ask it is sent to that provider. A linked FormLogic account syncs the
> calendar.

## Get OAIY

| | Download | Good to know |
|---|---|---|
| **Windows** | [Installer (`setup.exe`) or `.msi`](https://github.com/f2i-com/oaiy.com/releases/latest) | Not code-signed yet. If Windows says it protected your PC, choose **More info**, then **Run anyway**. |
| **Mac** | [Disk image (`.dmg`)](https://github.com/f2i-com/oaiy.com/releases/latest) | Apple silicon only. Signed and notarised. |
| **Linux** | [AppImage, `.deb` or `.rpm`](https://github.com/f2i-com/oaiy.com/releases/latest) | 64-bit Intel or AMD. Newer and less tested than Windows. |
| **Browser** | [oaiy.com](https://oaiy.com/workspace.html) | The Agent and Flows, with nothing to install. Bring your own AI provider or local server. |
| **Server** | [`oaiy-server`](https://github.com/f2i-com/oaiy.com/releases/latest) | OAIY without a window, with its AI engines, for Linux (x86-64 and ARM64) and Windows. [How to run it](docs/SERVER.md) |

1. **Open OAIY** and choose your AI: a model on this computer, or your ChatGPT account.
2. **Decide what the Agent may change.** It can set up the rest of OAIY for you, and every
   change it makes is listed.
3. **Ask for something.** "Build me a page for my café" is a fine start.

The recommended chat model is a 5.7 GB download and needs a graphics card with 8 GB of
memory. [Setting up OAIY](docs/SETUP.md) goes through each step.

## How it fits together

```mermaid
flowchart TB
  subgraph desktop["OAIY Desktop · Tauri 2"]
    direction LR
    ui["Dashboard, Agent,<br/>flow editor"] --> api["HTTP API · 127.0.0.1:17972<br/>control MCP at /api/mcp"]
    host["Plugin host"]
    voice["Voice gateway<br/>127.0.0.1:17872"]
  end
  subgraph engines["Engines · oaiy-studio: gateway :8080, control :7860"]
    direction LR
    llm["oaiy-llm-server<br/>language models"]
    media["oaiy-media<br/>pictures, video, speech,<br/>music, sound, 3D"]
  end
  subgraph phone["The phone"]
    direction LR
    aokie["Aokie Phone Bridge<br/>(plugin)"] <-->|Bluetooth| mobile["Business phone"]
  end
  api --> engines
  api --> cli["oaiy CLI<br/>flows on the ZIPP VM"]
  api <-->|"account link, relay"| fl["FormLogic"]
  api --> chatgpt["ChatGPT<br/>through Codex"]
  host <-->|"JSON-RPC over stdio"| aokie
  aokie <-->|"call audio"| voice
  voice --> ovoice["OAIY Voice<br/>Parakeet + Qwen3-TTS"]
```

The pages and the engines are part of the same app, and everything listens on your own
computer only unless you change it. [Each part in detail](docs/TOUR.md)

## Learn more

| To… | Read |
|---|---|
| Set OAIY up | [Setup](docs/SETUP.md) · [Backups](docs/BACKUP.md) · [Updates](docs/UPDATES.md) · [On a Mac](docs/MAC.md) |
| Run the phone | [The AI Receptionist](docs/RECEPTIONIST.md) · [How calls work](docs/CALLS.md) |
| Run models | [Engines and models](docs/STUDIO.md) · [Several computers together](docs/NETWORK.md) · [Neutrino-2](docs/NEUTRINO-2.md) |
| Extend OAIY | [Plugins](docs/PLUGINS.md) · [The Agent's control of OAIY](docs/AGENT_CONTROL.md) · [The `oaiy` command](platform/cli/README.md) |
| See everything | [All documentation](docs/README.md) |

## Build it yourself

The desktop app is Tauri 2, the engines are Rust and the pages are TypeScript.
[Building OAIY from source](docs/DEVELOPING.md) has what to install, the commands for each
part, the tests and a map of the repository.

To try one part in a browser, with Node.js 24:

```sh
cd app && npm ci && npm run dev            # the Agent, at http://localhost:5317
cd platform/ui && npm ci && npm run dev    # the flow editor, at http://localhost:5173/app.html
```

## Status

OAIY is in active development, with [new releases](https://github.com/f2i-com/oaiy.com/releases/latest) often. Still to come: transcribing
callers while they speak, and an OpenAI-style realtime voice API.
[The plan](docs/OAIY_PLAN.md) has the current state.

## About the pictures

They show OAIY's real pages with made-up content. The business and its customers are
invented, their phone numbers are ones Australia's ACMA keeps for fiction, and the AI's
replies, the phone and the engines are scripted stand-ins, so the times shown are not
measurements. [`tools/readme-shots`](tools/readme-shots) makes them.

## Licence

The engines are Apache-2.0 (`LICENSE-APACHE`, `NOTICE`), and the GGUF stack is
MIT OR Apache-2.0 (`LICENSE-MIT`). `app/` and `platform/` are Apache-2.0 (their own
`LICENSE` and `NOTICE`).
