# OAIY on a server

`oaiy-server` is OAIY without a window: flows, plugins, paired computers, the AI engines and an MCP server, on a Linux
machine with no screen. It comes for x86-64 and for 64-bit ARM. A graphics card is used where there is one; without one,
models run on the processor.

## Install

Download `oaiy-server-<version>-linux-x86_64.tar.gz` or `-linux-arm64.tar.gz` from the
[latest release](https://github.com/f2i-com/oaiy.com/releases/latest), then:

```sh
mkdir oaiy && tar -C oaiy -xzf oaiy-server-*.tar.gz && cd oaiy
sudo ./install.sh
```

It installs to `/opt/oaiy/<version>`, runs as a service under a user of its own (`oaiy`), starts with the computer, and
prints the owner's password once. Needs systemd and glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36).

- **Update:** unpack the new version and run its `install.sh`. Settings, models and flows stay.
- **Remove:** `sudo ./install.sh --uninstall`. Your data stays in `/var/lib/oaiy`.

## Open it from your own computer

Nothing is open to the network after an install. Reach it through SSH:

```sh
ssh -L 27972:127.0.0.1:17972 -L 17860:127.0.0.1:7860 -L 18080:127.0.0.1:8080 you@your-server
```

Each port is 10000 higher on your computer than on the server, so that OAIY Desktop can run there too. The dashboard finds
the Engines page by the same difference.

| Page | Address |
|---|---|
| Dashboard | <http://dash.oaiy.localhost:27972> |
| Engines: download and choose models | open it from the dashboard, which brings its key |
| The models' API, as OpenAI's | `http://127.0.0.1:18080/v1` (port 8080 on the server itself), with the key the dashboard shows under Engines |

If your browser cannot find `dash.oaiy.localhost`, add `127.0.0.1 dash.oaiy.localhost` to your computer's hosts file.

The Agent and the flow editor are not in the server's dashboard. Use them on [oaiy.com](https://oaiy.com/workspace.html) or
in OAIY Desktop, which can pair with the server.

To serve the dashboard on a name of your own, put a proxy with HTTPS in front of it:
[platform/desktop/README.md](../platform/desktop/README.md#the-web-login-oaiy-server-built-with---features-web).

## Choose a model

```sh
sudo oaiyctl models                 # what is here, and what can be downloaded
sudo oaiyctl models get qwen3-4b    # download one
sudo oaiyctl models use qwen3-4b    # when there are several, the one to use
```

Or open Engines in the dashboard and go to **Get models**. Without a graphics card, pick a small one: a model of 1 to 4 billion
parameters in a 4-bit GGUF file answers at a readable speed on an ordinary server processor. The engine tries several
numbers of threads during a reply and keeps the fastest.

A model file you already have goes in `/var/lib/oaiy/models`, readable by the user `oaiy`. Then add it in Engines.

With a graphics card, leave room for the conversation as well as the model. On an NVIDIA A2 (16 GB, 40 W), `qwen3.5-9b`
writes 23 tokens a second and reads a 2,900-token prompt in 8 seconds. A picture model is downloaded the same way:
`sdxl-base` made a 1024 × 1024 picture there in 86 seconds.

## Speaking and hearing

```sh
sudo oaiyctl speech on      # set it up (about 54 MB), start it, and start it with the server from now on
sudo oaiyctl speech         # how it stands
sudo oaiyctl speech off
```

This is the [lightweight speech](../platform/desktop/docs/lightweight-voice.md): English, 13 voices, on the processor, so the
graphics card stays free for the models. `speech on webgpu` tries the card, and `speech on standard` takes the full-size
models (about 4.3 GB). Flows use whichever is on. A program on the server can ask it too:

```sh
curl http://127.0.0.1:8783/v1/audio/speech -H 'content-type: application/json' \
  -d '{"input": "The digger arrives on Tuesday at nine.", "voice": "Serena"}' -o hello.wav
```

It asks for no key, so every user of the server can have it speak.

## Connect an AI client (MCP)

```sh
sudo oaiyctl auth token create --preset mcp
```

Give the client the address `http://127.0.0.1:27972/api/mcp` (port 17972 on the server itself) and the token as its bearer
token. It can then read and change
OAIY's settings, flows, contacts and calendar. **A change is made at once, without asking you.**

For a client that may only look:

```sh
sudo oaiyctl auth token create --preset readonly --scope control.read
```

It still reads your contacts and the logs.

`sudo oaiyctl auth token list` shows the tokens, and `sudo oaiyctl auth token revoke <id>` ends one at once.

**Settings → Agent** in the dashboard has a switch that stops every change, and a list of the changes made.
[What the tools do](AGENT_CONTROL.md).

## Settings

They are in `/etc/oaiy/oaiy.env`. After a change: `sudo systemctl restart oaiy-server`.

| Setting | What it does |
|---|---|
| `OAIY_ENGINES=off` | no AI engines on this server |
| `OAIY_MODELS_DIR` | where model files are kept |
| `OAIY_HF_TOKEN` | a Hugging Face token, for models that need one |
| `OAIY_SERVER_BIND` | `lan` to listen on the network (tokens only, no dashboard) |

[All of them](../platform/desktop/README.md#headless-server-oaiy-server).

## Who can reach it

Only this computer can. Another user of it needs a key for the engines, as your own browser does over SSH; programs that run as
the user `oaiy` need none. On Windows, anyone signed in to the computer can open the engines' pages without one.

## When something is wrong

```sh
sudo oaiyctl check                 # what in the settings is not right
journalctl -u oaiy-server -e       # what the server said
sudo oaiyctl auth reset-password --generate
```
