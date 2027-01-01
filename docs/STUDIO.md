# OAIY

`oaiy-studio` is a portable host for running language, image and video models on
one machine with finite memory. It supervises the two engines, `oaiy-llm-server`
(language models) and `oaiy-media` (images and video), as subprocesses. It
serves a control UI and exposes one API whose routes you configure: paths,
methods, and the dialect each speaks.

It is std-only like the core (`#![forbid(unsafe_code)]`, no external crates), so
it builds and runs its UI on any machine. The engines run on a GPU of any make
through WebGPU, else on the CPU; see [Current limits](#current-limits).

## A portable install

Put these in one folder:

```
oaiy-studio.exe        the host, as a console program (cargo build --release -p oaiy-studio)
oaiy-studio-tray.exe   the same host as a notification-area app (Windows)
oaiy-llm-server.exe        language models (tools/qwen-image/build.ps1 builds both)
oaiy-media.exe     images and video
oaiy-studio.json       created with defaults on first start
```

Programs named without a folder (`"server": "oaiy-llm-server"`) are found beside
`oaiy-studio`, then beside the configuration, then on `PATH`. Relative paths in
the configuration resolve against the configuration's folder. Generated media
goes to `outputs/` there, and prompt states to `cache/`. Copy the folder to
another machine and it runs there.

```sh
oaiy-studio                      # opens the UI in a browser window without tabs
oaiy-studio --open browser       # a normal browser tab
oaiy-studio --headless           # console only; the UI still serves on its port
oaiy-studio --config D:/ai/studio.json --ui-port 7000 --port 9000 --start-llm
```

The console accepts `status`, `start`, `stop`, `open`, `jobs` and `quit`.

### On a server with no screen

`oaiy-studio --headless` opens no window and serves the same pages: the whole UI, in a
browser on another computer. It is the way to run the engines on a machine in a cupboard.
Two settings in `oaiy-studio.json` open it to the network, and the second is not optional:

```json
{ "ui":      { "host": "0.0.0.0", "port": 7860, "open": "none" },
  "gateway": { "host": "0.0.0.0", "port": 8080, "api_key": "a long random key" } }
```

Then `http://<the server>:7860/` is the UI (it asks for the key once, or takes it as
`?key=`), and `http://<the server>:8080/v1` the API, with the key as its bearer token. A
call from another machine without the key is refused on both ports; saving a host that is
not loopback is refused until there is a key ([The control port](#the-control-port)).
Started with no terminal (a service's `/dev/null` for input) it stays up, and when it is
stopped the model's server goes with it. A unit for systemd:

```ini
[Unit]
Description=OAIY engines
After=network-online.target

[Service]
User=oaiy
WorkingDirectory=/srv/oaiy
ExecStart=/opt/oaiy/oaiy-studio --headless --config /srv/oaiy/oaiy-studio.json
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

The key crosses the network as it is: this is plain HTTP. On a network you do not own
end to end, leave both hosts on `127.0.0.1` and reach them through an SSH tunnel
(`ssh -L 7860:127.0.0.1:7860 -L 8080:127.0.0.1:8080 <the server>`), or put a proxy that
speaks HTTPS in front.

It is built by hand, like the other engines ([what a release does not
contain](RELEASING.md#what-is-not-in-a-release)): `cargo build --release -p oaiy-studio -p
oaiy-media`, and the language-model server as the installer's build does it (`cargo build
--release -p oaiy-llm-server --no-default-features --features webgpu --bin
oaiy-llm-server-webgpu`), the three programs in one folder. Checked on a clean Ubuntu
24.04 with no screen and no graphics card: the three build on Ubuntu 22.04, the host
starts, and from another machine the page comes, the API answers the key and refuses
without it. No model was run there. To have all of OAIY on a server, with these engines
in it, install `oaiy-server` instead: [SERVER.md](SERVER.md).

### The UI

- **Layout:** the UI fills any window. Wide screens get more room; under
  1180 px the sections move to a bar along the bottom, each with its name (in
  OAIY's window it is always there); under 700 px the bar holds four of them and
  **More**, which unfolds the rest. At phone widths forms stack, each route takes
  two lines, and the file picker and the viewer take the whole screen.
- **Theme:** light and dark, following the system until you pick one (or add
  `?theme=light` to the address).
- **Pages:**
  - Overview shows what is running now. With no models yet, it points to Get models.
  - Get models downloads ready-to-run models (see [Getting models](#getting-models)).
  - Models lists each model on one line: its name, type and tags, then **Make
    default**, **Enabled** and **Remove**. Its files and settings fold under it,
    the folded line naming the file or folder it is mostly made of. A path box
    shows the end of its path (the file's own name) where the whole does not
    fit, and the whole path when the pointer rests on it.
  - Logs shows what the studio and its engines print (the language model, the
    media worker, and the eGPU's server where there is one), newest at the bottom.
  - The Gallery keeps everything generated this session, with each item's
    prompt, seed, steps and where its weights lived. Items can be reused,
    downloaded or removed.
  - The Playground has Chat, Image, Speech, Music, Sound, 3D and Video tabs sized to the window. Chat
    renders Markdown, can stop a reply mid-stream, and takes a system prompt.
    Speech speaks text in a saved voice, an OpenAI voice name, or a voice
    described in words, and **Save this voice…** keeps a described voice
    (see [Speech](SPEECH.md)). Music composes a song from lyrics and a
    description, or an instrumental (see [Music](MUSIC.md)). Sound makes a
    sound effect from a description (see [Sound effects](SOUND.md)). 3D makes
    a textured GLB from a dropped picture of an object. It shows the object as it
    was cut out (its background removed by BiRefNet, and a small picture enlarged
    by Real-ESRGAN, when the model has them). See [3D models](MODEL3D.md).
    Video comes with sound when the model has its audio VAE. Its
    **Soundtrack** choice can turn the sound off. It can also make the clip
    follow speech in a saved or described voice, or an audio file. Start and
    end frames drop in beside it. Image and Video put the controls beside a
    stage showing the latest result,
    with a filmstrip of this session's results under it. The controls include
    shape presets, a drop zone for reference images or a start frame, and where
    the weights live. Ctrl+Enter generates. Link straight to a tab with
    `#play:image` or `#play:video`.
- **Shortcut:** Ctrl+S saves settings.

### In the notification area (Windows)

`oaiy-studio-tray.exe` is the same studio without a console window. It starts
in the background, opens the UI window, and puts an icon by the clock. Closing
the UI window leaves everything serving. Click the icon to bring it back: if
the window is already open (even minimised), it comes to the front rather than
opening a second one.
Right-click for:

- **Open OAIY**, or **Open in the browser**;
- the language model's state, and **Start** / **Stop** it;
- **Open the output folder**;
- **Start with Windows**, which registers it to start at sign-in, silently, in
  the tray;
- **Quit**, which stops the language model and any media job, then exits.

The tooltip shows the model's state and media progress, and a notification
pops up when an image or video finishes (or fails). It takes the same options as
`oaiy-studio`; `--open none` starts it with no window. Starting a second copy
just brings up the running one's UI. Windows 11 puts new icons under the **^**
overflow at first; drag the icon onto the taskbar to keep it visible.

## Getting models

**Get models** in the sidebar downloads ready-to-run models from Hugging Face
(and two small ones from GitHub releases) and adds them to the model list when
they finish, so a new install needs no hunting for files.

The catalog lists mainstream releases only, with their licences:

| Group | Models |
|---|---|
| Chat | On any GPU (GGUF): Qwen3.5 9B, 4B and 27B, Qwen3.8 27B at 4, 8 and 3 bits (the Agent can use its tools with these), Qwen3 8B and 4B, Gemma 4 E2B, Gemma 3 4B, MiniCPM-V 4.7 1B and 35B-A3B (read pictures; the 35B a 24 GB GPU: docs/MINICPMV.md), MiniCPM-o 5.5 (hears and speaks itself, also on phone calls; a 32 GB GPU: docs/MINICPMO.md), LFM2.5 24B-A2B (a 16 GB GPU; the Agent can use its tools: docs/LFM2.md), Llama 3.2 3B (chat only). Also on any GPU, each from its own checkpoint: Qwen3.8 27B as 3.21-bit OrcaSAQ, Qwen3.8-Flash-Next (two GPUs, or one with experts on the CPU) and DeepSeek V4.1 Flash (192 GB of RAM; slow), all with tool use. |
| Images | Qwen Image 2.1 with Viggle's turbo adapter; Stable Diffusion XL 1.0 with its CLIP tokenizer |
| Video | LTX 2.5 (its BF16 transformer, Gemma 4 text encoder, and video and audio VAEs) |
| Speech | Qwen3-TTS 1.7B (VoiceDesign and Base); Breeze TTS 2 |
| Music | MiniMax Music 3 (the parts OAIY uses: 28.5 of its 57 GB) |
| Sound effects | MOSS-SoundEffect v2.0 |
| 3D models | Pixal3D (the single-picture checkpoints) with DINOv3 ViT-L/16 and NAF, bringing BiRefNet and Real-ESRGAN |
| Picture tools | BiRefNet (background removal), Real-ESRGAN x4plus (upscaling) |

Each card shows the download's size, the GPU memory the model wants, and its
licence. **Recommended** picks one of each kind to start with.

- **Where they go:** **Save models in** (default: the studio's `models`
  folder). Each model gets a folder of its own there, and the page shows the
  drive's free space. A download that would not fit is refused before it starts.
  Inside OAIY Desktop there is one place to choose the folder, the **Models
  folder** of Settings → Storage: this page names it, with a link there, and
  has no field for it (a save of another folder is refused with `409`). The
  desktop writes its folder into `downloads.dir` each time it starts the
  engines. A folder downloads went to before stays known
  (`download-dirs.json`): what is in it still reads as downloaded, keeps
  working, and is added again from where it is. An install whose engines were
  saving to a folder chosen on this page, with Settings on its default and
  nothing in the default folder, has that folder made its Models folder the
  first time the new version starts.
- **Pause and resume:** **Pause** stops a download and keeps the partial file
  (`NAME.part`). **Resume** carries on from there, also after the studio
  restarts (a model partly downloaded into another folder is found there too:
  the folders downloads went to are kept in `download-dirs.json`). **Cancel**
  (and **Discard** on a model partly downloaded, or failed) deletes what the
  download fetched: its partial files and the files it put in place (written
  down beside the folder as it goes, `.oaiy-<id>.fetched.json`, so a Discard
  after a restart knows them too), but never a file another model uses (two
  models downloading into one folder), a file the settings' models name, a file
  that was there before, or the file a link points to; nor while the model is
  being added to the models. A folder written as `~/Models` is the home
  folder's, for Download and What it needs alike. One download
  runs at a time, and the others wait their turn. A connection that stops
  sending for a minute is given up and tried again (curl's `--speed-limit`).
- **Everything a model needs, none of it twice:** a download gets every part
  the model needs (its weights, text encoder, VAE, tokenizer). A file this
  computer has already (another model's text encoder or VAE, a copy on another
  drive) is used where it is, not downloaded again: the studio looks through
  where downloads go, the folder of every model and part in its settings, and
  `downloads.library` (more folders; `~` is the home folder), for a file as
  large whose SHA-256 is the one Hugging Face publishes for it, and links it
  into the new model's folder (the same file on one drive; a link to it on
  another; where neither can be made, Windows across drives, a copy, counted
  in the free space and made in pieces that Pause and Cancel stop). A model's
  folder is looked through, never a whole drive or the home folder it sits in,
  within a limit (100,000 entries or 5 seconds; a program's `node_modules` or
  `target` skipped). Every file downloaded is checked against that SHA-256
  too, and deleted if it does not match; a file in place that is known to be
  another (its SHA-256 read before, and not the one wanted) is fetched again.
  A file's SHA-256, once read, is kept beside the settings
  (`model-hashes.json`, written beside itself and then put in its place).
- **From the network:** in OAIY's desktop, a file a paired computer has (OAIY
  Network) is fetched from it over the LAN before Hugging Face is asked, and
  checked the same way (docs/NETWORK.md, Model files over the LAN); one that is
  not the file is fetched from Hugging Face in the same download instead. The
  engines find a file for such a computer by its SHA-256
  (`POST /api/library/find {files: [{sha256, size}], check}`).
- **What it needs:** **What it needs** on a card (and `POST /api/downloads/plan
  {id, dir}`, `dir` the folder in the box, saved or not) says, before a
  download, which of its files are in place, on this computer elsewhere (and
  where, and whether copied), on a paired computer, or to download, with the
  gigabytes of each, the models it needs first, the drive's free space against
  what it takes, and the memory it needs to run; its list of files stays open
  (or closed) as the person leaves it, and **Check again** and **Hide** are
  beside it. Download then says what it does ("Download 10.6 GB", "Get it",
  "Add it (all here)"). The desktop's Setup and the Agent's
  `model_download_plan` show the same.
- **Gated models:** FLUX 3 Image Klein, LTX 2.5 and DINOv3 (for Pixal3D) ask
  you to accept their licence on huggingface.co first. Accept it while signed
  in, create an access token (read) at huggingface.co/settings/tokens, and save
  it in OAIY's Settings (the desktop sends it with each download it starts) or
  on this page (an empty box removes the saved token, asked first). The page's
  token stays in the configuration file (`downloads.hf_token`), and is never
  answered by the control port; the `HF_TOKEN` environment variable works too.
  curl is given it on its standard input (`--config -`), never on its command
  line, which any program on the computer can read.
- **When it finishes:** the files are added as the Models page's **Add**
  would, parts attaching to their model: a part missing from the files added
  is taken from the files that came with it first, then from another model of
  the same kind. A model whose file is named for nothing (`model.safetensors`)
  is named as the catalog names it. **Add again** re-adds a downloaded
  model that was removed from the list.
- **How it downloads:** with the system's `curl`, which Windows 10 and later,
  macOS and Linux include (`downloads.curl` names another). Each finished part
  leaves `.oaiy-<id>.json` in its folder.

## Adding models

On the **Models** page, choose **Browse** (a file picker over this machine's
drives) or paste a path, then choose **Check**. The studio reads the file's own
headers, never its weights, and decides what it is:

| Picked | Recognised by | Becomes |
|---|---|---|
| `.gguf` LLM | `general.architecture` (llama, qwen3, qwen35, gemma…) | a language model on the chat routes |
| `mmproj*.gguf` | `general.type: mmproj` / arch `clip` | the vision projector of a language model |
| Qwen Image `.gguf` | arch `qwen_image*` or `img_in` tensors | an image model (Q4 weights stream as Q4) |
| Qwen Image `.safetensors` | `img_in.*` + `transformer_blocks.*` | an image model |
| Diffusers folder | `model_index.json` `QwenImage*Pipeline` | an image model, or the *base* of one when it has no transformer weights |
| SDXL `.safetensors` | `modelspec.architecture` or `conditioner.embedders.*` | an SDXL image model |
| LTX 2.3 / 2.5 | `__metadata__.model_version` and its `config` | a video model (2.3 files carry their own VAE) |
| LTX 2.5 ComfyUI folder | `diffusion_models/`, `text_encoders/`, `vae/` | a complete video model (with sound when its `vae/` holds the audio VAE) |
| Qwen3-TTS folder | `config.json` `model_type: qwen3_tts` (VoiceDesign or Base) | half of a speech model; the other half completes it |
| Breeze TTS 2 folder | `config.json` `model_type: breeze` | a speech model (research and non-commercial use only) |
| MOSS-SoundEffect folder | `model_index.json` `MossSoundEffectPipeline` | a sound effects model |
| Pixal3D folder | `pipeline.json` `Trellis2ImageTo3DPipeline`, with `ckpts/` | a 3D model ([3D models](MODEL3D.md)); its DINOv3 and NAF parts are found beside it |
| DINOv3 ViT-L/16 folder | `config.json` `model_type: dinov3_vit` | the image encoder of a 3D model |
| `naf_release.pth` | its name | the feature upsampler of a 3D model (read as tensors only) |
| BiRefNet folder | `config.json` `architectures: ["BiRefNet"]` | the picture tools' background removal, and a 3D model's |
| `RealESRGAN_x4plus.pth` | its name | the picture tools' upscaler, and a 3D model's (read as tensors only) |
| MiniMax-Music3 folder | `config.json` `model_type: minimax_music3` | a music model |
| smaller music language model | GGUF `general.architecture: music3-lm` | the music model's `language_model` |
| LTX audio VAE | `audio_vae.*` with `vocoder.bwe_generator.*` | the optional audio VAE of every video model that lacks one (LTX 2.3 checkpoints are their own) |
| LoRA `.safetensors` | `lora_A`/`lora_B` keys | the turbo adapter of a Qwen Image model |
| LoRA `.gguf` | GGUF `general.type: adapter` | the LoRA adapter of the language model in the same folder |
| Text encoders | vocabulary size (Qwen3-VL ~152k, Gemma 262k) or `gemma_config` | the encoder of an image or video model |
| `tokenizer.json` | CLIP or Gemma special tokens | the tokenizer of an SDXL or LTX 2.3 model |
| EXL3 / DeepSeek folders | `config.json` | a language model |

Pickled `.bin`, `.pt` and `.ckpt` files are refused, because loading them can run code
(NAF's `naf_release.pth` and Real-ESRGAN's `RealESRGAN_x4plus.pth` are the exceptions:
OAIY reads only their tensors).

A model that still needs a part is added **disabled** and marked with what it
needs. The studio fills parts itself where it can:

- from another configured model of the same kind (a second LTX 2.3 model borrows
  the first one's Gemma encoder and tokenizer; a Qwen GGUF borrows a configured
  base folder and turbo adapter);
- from files near the picked one (a `clip-tokenizer/tokenizer.json` beside an SDXL
  checkpoint, a diffusers folder in a parent directory);
- later, when a part or complete model arrives that it lacks (adding
  `D:/Qwen-Image-2.1` after a Qwen GGUF completes the GGUF entry).

Adding a model also enables the gateway route that serves it, if that route had
been removed or turned off.

### Finding a model

The search box over **Your model list** shows only the models every word typed is
in: a model's name, its kind (language, image, video, speech, music, sound effect,
3D) and type (MOSS-Image, Qwen Image, LTX 2.3...), its tags (Default, Loaded), the
files and folders it is made of and its settings, `egpu` for one that runs on the
eGPU and `off` for one switched off. Lists with no match fold away. **Enter** goes to
the first match and puts the cursor in its first field; **Esc** clears the search.

### Saving and moving your model list

Models → **Export models** saves `oaiy-models.json`: every language, image, video,
speech, music, sound effect and 3D model with its parts, LoRAs and settings, the
defaults, and the memory settings. Paths are written absolute, so the file works
from any install folder. In OAIY's window the file goes to the Downloads folder (a
browser saves it as it saves any download). **Import models** reads one back and
asks whether to merge (same-named models are updated, others kept) or replace the
whole list, or cancel. Replacing clears only the kinds of model the file has: a
file exported before speech, music, sound effect and 3D models travelled leaves
those as they are. Entries whose files (or LoRAs) are not on this machine come in
switched off and are listed, ready to repoint with Browse. An `ffmpeg` path is
taken only if that file exists here. Relative paths are read
beside the studio. A route you turned off stays off; import only adds a route
when the table has none for what the new models serve. The same operations
are available to scripts as `GET /api/models/export` and
`POST /api/models/import?mode=merge|replace` on the control port.

## Memory: SSD, RAM and GPU

The **Memory** page sets, for image jobs and video jobs separately, where
weights may live:

| Mode | Where blocks go |
|---|---|
| `gpu` | every block on the GPU for the whole job (fails if it does not fit) |
| `auto` | the GPU up to the VRAM cap, then RAM up to the RAM cap, then SSD |
| `ram` | host copies up to the RAM cap, uploaded block by block; the rest from SSD |
| `ssd` | only the block in use is off the disk |

The strip on that page shows where a model of a given size lands for the chosen
mode and caps. On a Mac, whose GPU has no memory of its own (it shares the unified
memory with the CPU), the pages say so: the GPU memory cap for the VRAM cap, Memory
for RAM, and the Overview's Hardware shows one Unified memory row (the GPU's part, the
rest in use, what is free) in place of a RAM row; an eGPU's memory is its VRAM. The
worker applies the setting per block:

- **Qwen Image**: the 32 transformer blocks and the 36 Qwen3-VL text-encoder
  layers each settle on the GPU, in RAM or on the SSD
  (`oaiy-media/src/residency.rs`). GGUF blocks travel as their quantized
  bytes and are rebuilt on the GPU, never dequantized on the way. ConvRot/int8
  safetensors are decoded once when they settle in RAM, and again on every pass
  when streamed from the SSD.
- **SDXL**: the UNet's skip connections make block streaming awkward, so SDXL
  stages by component. The CLIP encoders, then the UNet, then the VAE each hold
  VRAM only while they run, with host copies kept up to the RAM cap.
- **LTX video**: the existing per-block residency
  ([LTX_VIDEO.md](LTX_VIDEO.md)).

Residency never changes the result (`tools/qwen-image/residency_parity.py`
checks it). With the same seed, `gpu`, `ram`, `ssd`
and a mixed `auto` produce byte-identical PNGs for Qwen Image (Q4 GGUF, 512²,
4 turbo steps) and for SDXL (a 2-image batch). Each job's result reports where
its blocks lived and how many bytes were streamed, and the Models page shows it
per model.

A request may ask for a different mode, or for less RAM or VRAM than the caps.
It may never ask for more.

### Sharing GPUs with the language model

`media.device` is the GPU that image, video, speech, music and sound effect jobs use.
`llm.devices` are the language models' GPUs, and a model's own `devices`
override them for that model. For example, the 27B can run on GPU 0 while
Flash-Next spans GPUs 0 and 1. On the **Memory** page, **Sharing GPUs** sets
these, and **Layout** offers two common choices on a machine with two or more
GPUs:

- the language model on GPU 0 and media on GPU 1;
- the language model on every GPU, with media on the last one pausing it.

A model's own GPUs are set on its card under **Models**.

`media.llm_policy` decides what happens when they meet:

- `auto` (default): media takes turns only with a model on the media GPU.
  - When a job starts while such a model is loaded, the studio waits for that
    model's running chat requests to finish, stops `oaiy-llm-server`, runs the job,
    and restarts the LLM with the model it held once the queue is empty
    (`media.resume_llm`).
  - It waits 10 minutes at most for chats, and for a live call (the model that
    hears and speaks) until the call ends. The job's `stage` says which, and it
    can be cancelled meanwhile. Other chats go on during the call.
  - **Start** pressed during the job takes effect after it. **Stop** leaves the
    LLM stopped after the job too; the next request loads it.
  - Chat requests for such a model that arrive meanwhile wait, up to 15
    minutes, and are then answered. A caller that would rather go elsewhere
    sends `X-OAIY-Wait: <seconds>`: after that time (at once for `0`) it gets a
    `503` with the code `busy`. It can only shorten the wait.
  - A model on other GPUs keeps answering while media runs.
- `pause_llm`: every job stops the LLM, whichever model it holds.
- `coexist`: never; both must fit.

`llm.idle_stop_minutes` stops an idle LLM so its RAM and VRAM return to the
machine. The next request loads it again.

A change of settings the LLM must restart for (a model added, its context, its
GPUs, incognito) waits for the replies and the live call in progress, and the
LLM then loads the model it held, or the default model where that was changed or
the one it held is gone. `GET /api/state` says so meanwhile
(`llm.restart_waits`), as the Engines page does; **Restart** there does it at
once.

## The API gateway

The **Endpoints** page edits `gateway.routes`. Each route has a `path`, a
`method`, a `target` and a `spec` (dialect):

| target | spec `openai` | spec `oaiy` |
|---|---|---|
| `chat` | `POST` → oaiy-llm-server `/v1/chat/completions`, streamed through as it arrives | — |
| `completions` | `POST` → `/v1/completions` | — |
| `models` | the LLM's list plus image, video, speech, music, sound effects and 3D models (`type`: llm, image, video, speech, music, sound, model3d) | — |
| `images` | OpenAI Images (below) | oaiy-llm-server's job API: `202 {id, status_url}`, `GET …/status`, `POST …/cancel` |
| `edits` | OpenAI image edits (below) | — |
| `videos` | OpenAI Videos (below) | the same job API for video |
| `speech` | OpenAI audio.speech: the audio itself ([Speech](SPEECH.md)) | the same |
| `voices` | saved voices: list, design and save, sample, delete ([Speech](SPEECH.md)) | the same |
| `music` | song jobs: create, poll, download, cancel ([Music](MUSIC.md)); a music model on `speech` sings too | the same |
| `sound` | sound effect jobs on `/v1/audio/sound_effects`: create, poll, download, cancel ([Sound effects](SOUND.md)) | the same |
| `model3d` | 3D model jobs on `/v1/3d/models`: create from a picture, poll, download the GLB and the cut-out picture, cancel ([3D models](MODEL3D.md)) | the same |
| `background` | `/v1/images/background_removal`: a picture's background removed, answered at once as OpenAI Images does ([Picture tools](PICTURE_TOOLS.md)) | the same |
| `upscale` | `/v1/images/upscale`: a picture two or four times larger ([Picture tools](PICTURE_TOOLS.md)) | the same |
| `files` | generated media under the output folder; `POST` to the route itself keeps a picture there (`inputs/`, beside edits' uploads) and answers `{url, bytes, width, height}`, for a caller to name it by its address afterwards (the picture as the body, `image/png`, `image/jpeg` or `image/webp`, or JSON `{"data": "data:image/…;base64,…"}`; up to 32 MiB; refused in incognito) | — |
| `health` | `{status, llm, media_busy}`, never behind the key | — |

Routes can be renamed, duplicated at other paths (the same service in both
dialects at once), turned off, or restored to the defaults. Saving refuses a
table that routes the same method and path twice. `gateway.api_key` requires
`Authorization: Bearer KEY` on everything but `health`. File links also accept
`?key=`, for `<img>` tags.

### OpenAI Images

`POST /v1/images/generations` with JSON:

| field | meaning |
|---|---|
| `prompt` | required |
| `model` | a configured image model; OpenAI names (`dall-e-3`, `gpt-image-1`) mean the default |
| `n` | 1–16 |
| `size` | `WxH` or `auto`; rounded to the model's grid (32 for Qwen, 64 for SDXL) |
| `response_format` | `b64_json` (default) or `url` (served from the `files` route; `gateway.public_url` sets the host) |
| extensions | `seed`, `steps`, `cfg`, `negative_prompt` (SDXL), `turbo`, `weights`, `memory`, `ram_gb`, `vram_gb` |

The reply is `{created, data: [{b64_json | url, revised_prompt}], output_format: "png", size, model}`.
Generation requests may also carry `images` (below) to edit; the OAIY dialect accepts them too.

### OpenAI image edits

`POST /v1/images/edits`, as either:

- `multipart/form-data`, which the OpenAI SDKs send: one to three `image` (or
  `image[]`) files plus the text fields above (`prompt`, `model`, `n`, `size`,
  `response_format`, `seed`…);
- JSON with `images: [{image_url: "data:image/png;base64,…"}]` (or `image`, one or
  several; plain `data:` strings work too).

Qwen Image conditions on up to three references and edits from the instruction in
the prompt. `size: auto` (the default for edits) keeps the first image's aspect
ratio at about a megapixel (a 1920×1080 photo becomes 1376×768). Files are
recognised by their bytes (PNG, JPEG, WebP), not by their declared type. A `mask`
is refused rather than ignored, and SDXL models refuse edits: this worker's SDXL is
text-to-image only. Local paths are accepted only from the UI.

### OpenAI Videos

| request | reply |
|---|---|
| `POST /v1/videos` `{prompt, model?, seconds?, size?, input_reference?, end_image?, input_audio?, speech?}` | a video object, `status: queued` |
| `GET /v1/videos/{id}` | the video object: `status` (`queued`, `in_progress`, `completed`, `failed`), `progress` 0–100 |
| `GET /v1/videos` | `{object: "list", data, first_id, last_id, has_more}` |
| `GET /v1/videos/{id}/content[?variant=thumbnail]` | the MP4, or its first-frame PNG |
| `DELETE /v1/videos/{id}` | `{id, object: "video.deleted", deleted}`; files stay on disk |

`seconds` becomes frames at `media.video.fps`, rounded to LTX's `8k+1` and capped
at 121. OpenAI sizes (`1280x720`, `720x1280`, `1792x1024`) scale down to fit LTX's
1024 limit and keep their aspect ratio (`1280x720` → `1024x576`).
`input_reference: {image_url: "data:image/png;base64,…"}` sets the starting
frame, and `end_image` (the same shape) the last. Either can be used alone.

The clip can also follow a soundtrack, and it keeps that soundtrack. See
[following a soundtrack](LTX_VIDEO.md#following-a-soundtrack).

- **`input_audio`** takes any of:
  - `{data: base64, format: "wav"}` (the OpenAI audio-input shape);
  - `{url: "data:…"}`;
  - a `data:` URL string.
- **`speech`** speaks text first, in the same job. It takes
  `{text (or input), voice?, instructions?, language?, seed?, model?}`, the
  same fields as `/v1/audio/speech`. A saved voice keeps a character's voice
  from clip to clip.

Without `seconds` or `frames`, such a clip is as long as its soundtrack, up to
121 frames. With `input_audio`, send `transcript` (the words) when the audio is
speech or singing: the words go into the prompt, which is what moves the lips.
Speech's own text is added automatically. `a2v_guidance` (1-10, default 3)
sets the audio-to-video guidance.

Local paths are accepted from the UI only, and `file_id` is not supported.
Extensions: `frames`, `fps`, `seed`, `memory`, `ram_gb`, `vram_gb`.

## Companion apps: discovery

One request tells an app what this studio offers:

```sh
curl http://127.0.0.1:8080/v1/discovery          # a route, movable like any other
curl http://127.0.0.1:8080/.well-known/oaiy.json # fixed, for probing any host:port
```

The reply includes:

- `base_url` and `openai_base_url`;
- `auth` (whether a key is required, and how to send it);
- `endpoints`: every enabled route, with its full URL, method, dialect, the
  operations below it (such as `GET /v1/videos/{id}/content`) and the models it
  serves;
- `models`: language models (`default`, `loaded`, `vision`), image models
  (`architecture`, `edits`, `max_references`, `size_step`) and video models
  (`family`, `fps`, `max_seconds`, `max_side`);
- `defaults`, the language model's `state` and `runs_on`, and how to ask for
  incognito.

With a key configured, a caller without it sees only that a key is needed.

## Incognito

The **Incognito** switch (bottom of the sidebar), or `privacy.incognito: true`,
keeps nothing about any request. A single request can ask for the same with the
header `X-OAIY-Incognito: 1` or a body field `"incognito": true`.

- **Language model:** no prompt state is written to disk, and oaiy-llm-server logs
  nothing about the request. When the request ends, the engine drops its live
  state and checkpoints, so the next request cannot reuse (or reveal) it. The
  cost: every prompt is read from the start. The whole-server mode is
  `oaiy-llm-server --incognito`.
- **Incognito sessions:** a caller that makes many requests in one private
  conversation (an agent's steps) can name it with the header
  `X-OAIY-Session: <id>` (or a body field `"oaiy_session"`). The engine then keeps
  that session's prompt state in memory, never on disk, so its next request
  reads only what is new. Any request from outside the session wipes it first,
  and so does ending the session: `POST /v1/chat/completions` with the body
  `{"oaiy_forget_session": "<id>"}` (a model that is not running is not started
  for this). OAIY Agent names its incognito project as the session, and ends
  it when the project is cleared or incognito is turned off.
- **Images and video:** the job writes into a private folder under
  `outputs/.incognito/`, with no video prompt cache and uploads kept inside it. It
  never appears in the job list, gallery or logs. The UI still shows that
  something is running (progress only, with Cancel). Images returned as
  `b64_json` are deleted as soon as they are sent. Files handed out as URLs are
  deleted after 10 minutes (images) or 30 minutes (videos), and are served with
  `Cache-Control: no-store` so the browser keeps no copy. A job still running
  when the gateway gives up waiting is cancelled too. A studio restart clears
  whatever is left.
- **Expert traces and usage:** an incognito request adds nothing to
  `--expert-trace` or the expert-usage profile. The tool-call observer forgets
  its reviews afterwards.

### Which model holds which GPU

The studio decides when models load and go, for chats, pictures and the flows
that use both ([IMAGE_FLOW.md](IMAGE_FLOW.md)). `GET /api/resources` on the
control port shows it all at once:

- `devices`: each GPU and its memory in use (the eGPU's from its server; a
  Mac's GPU from Metal);
- `models`: the language models (the eGPU's and this computer's), the picture
  worker kept between pictures and the job running, each with its device and
  state, its leases (chats being answered, a job running), whether it is
  pinned, its size on disk and the memory its process holds, and how long it
  has been idle and may stay;
- `queue`: the job running and how many wait, out of `max_queued` (32);
- `events`: the last 50 loads and unloads: `load`, `loaded`, `unload`,
  `lend` (the card's language model let go for a media job), `give_back`,
  `evict`, `retry` and `release`, each with its model, device and why.

The rules, one GPU at a time:

- A media job takes its GPU. On a Mac's eGPU the card is lent to it: its
  language model is let go, and brought back after. On this computer's GPU a
  language model sharing it is stopped first. A chat being answered always
  finishes first.
- **Keep it loaded** (`llm.pinned`, on the language model's settings) keeps
  the language model where it is. Media then run on this computer's GPU, or
  beside it, and the model is not stopped when idle. `POST /api/resources/release`
  with `{"what": "language"}` is refused while it is pinned.
- One picture worker is kept between pictures with its models, for
  `media.keep_minutes` (2 unless set). It keeps MOSS-Image's and FLUX 3 Image
  Klein's side by side (a picture made with one and edited with the other loads
  nothing the second time; in Q4 both fit on a 24 GB card), Qwen Image's alone.
  On a Mac's eGPU every picture model and its text encoder runs on the card,
  the encoders read from their files as they encode rather than kept there
  (`OAIY_TEXT_ENCODER_GPU=card`, `OAIY_TEXT_ENCODER_KEEP=0`): MOSS-Image's 9B in
  2.4 s, FLUX 3 Klein's 4B in 1 s, a prompt seen in the last 16 not at all. With
  both encoders kept, MOSS-Image's 8-step Q8_0 and Klein filled the card (an
  allocation of 512 MB failed); without them the card's peak is 16.5 GB with
  both models warm. The Mac's GPU is left to its language model (the flows'
  reviewer, pinned there to stay warm). A picture the card was to make is never
  made on the Mac instead: out of memory, it is tried on the card once more with
  everything idle let go, and otherwise it fails with the card's reason
  (`media.fallback_here: true` lets this computer make it), nor where the card holds a pinned language model (the job
  fails, saying so; speech for a call is made on the Mac as ever). Before, a card out of
  memory sent FLUX 3 Klein to the Mac's GPU, where it failed after 47 s.
  `OAIY_TEXT_ENCODER_GPU=own` puts every encoder on the Mac, `auto` those that keep no layers; `OAIY_TEXT_ENCODER_KEEP=1` keeps them on the card. A chat that wants its GPU, a job that
  asks for its models to go after it (`"release": true`, the image node's
  **Free the picture model after this step**), or another worker that needs
  the GPU ends it at once. `POST /api/resources/release` with
  `{"what": "pictures"}` ends it by hand (`"language"` stops the idle language
  model, `"all"` both).
- **Pinned picture models** (`media.pinned`, a list of picture models' names;
  `POST /api/resources/pins` and `POST /api/resources/unpin` with `{model, kind}`,
  which OAIY Network's primary sends a paired worker, [NETWORK.md](NETWORK.md#pinning))
  are kept in the picture worker whatever the keep time, a release, or a chat
  wanting the card (which is told so at once): a job that would let one go is
  refused, saying which pin holds the GPU, and the card stays lent to the
  pinned worker (its language model is not brought back beside it). They are
  loaded when the Studio starts, and again whenever their worker ends (a crash
  while it waited included), by a small picture made when nothing else is
  queued; one that cannot load is shown failed with why, kept, and tried again
  every five minutes. Only what the worker keeps together can
  be pinned together (MOSS-Image's and Klein's; one model of a family).
  `GET /api/resources` lists `pins` with each one's state (`warming`, `ready`,
  `failed`, `waiting`). `kind: "llm"` pins the language model chosen in
  Engines (`llm.pinned`).
- Between the card's language model and a picture worker, either way, the next
  waits until the card's launcher says the last one's memory is let go (up to
  30 s): a model loaded into a card still holding the last one's buffers ran out
  of memory, and a picture started beside them thrashed.
- This computer's engine is not offered the models set to the eGPU: a request
  naming one would load it here beside the card's copy. Only where the card does
  not answer is its model (or `llm.egpu.fallback_model`) loaded here. The
  discovery document names that other model as the first one's `stands_in`.
- A job that runs out of GPU memory is tried once more with everything idle
  let go (a `retry` event). A job cancelled with `POST /api/jobs/{id}/cancel`
  is not retried.
- One media job runs at a time, and up to 32 wait in order. Past that the
  gateway answers `503` with "the media queue is full", and the caller tries
  again later.

Each job reports its timings (`timings` in `/api/jobs` and `/api/state`): the
wait in the queue, each stage (`encoding_text`, `loading_transformer`,
`sampling`, `decoding` and so on) with its seconds and the device's memory in
use when it began, the total, the device, and the peak memory seen. An OpenAI
images reply gives each picture an `oaiy` block (none in incognito): `file` (its
URL on the gateway), `job`, `model`, its seed, steps, size and sampling times,
and those `timings`. The same seed, prompt, size and model make the same
picture again.

## Plugins

The **Plugins** page installs, restarts and removes plugins in a studio that runs
on its own; inside OAIY Desktop they are in **Connections → Plugins**.
[PLUGINS.md](PLUGINS.md) is how to write one. What the studio does with them:

- **One that ends by itself is started again** after 1, 4 and 16 seconds, then
  left stopped until **Restart** is pressed. One that ran for a minute first has
  its three tries again. The page says how it ended, with the last lines it
  wrote; so does a plugin that did not start. (The gateway's clients are told
  only that it is not running.)
- **Stopping one ends what it started too**: a plugin started through a script
  does not leave its Python running. An update that cannot be installed starts
  the version that was there again.
- **Its answers are passed on as it gives them**: a part of a file
  (`206`, `Content-Range`), a length, a file of any size, `HEAD`.
- **Its graphics memory** (`gpu.canUnload`) is asked for only when a model here is
  about to load or a media job starts, not at every message. It is not asked while
  the plugin is at a request that is not a `GET`, or when its `devicePolicy` is
  `coexist`; its **Unload GPU** button always asks.

## The control port

The UI port (`ui.port`, 7860) serves the page, a JSON API under `/api/`, the
playground under `/api/play/{chat,images,videos}`, and `/files/`. It can change
which programs the studio runs, so:

- it answers only requests addressed to it by name (`Host` must be this
  listener), so DNS rebinding cannot reach it;
- anything carrying an `Origin` must come from its own origin, so another web
  page in the same browser cannot drive it;
- if `ui.host` is not loopback and `gateway.api_key` is set, every API call from
  another machine needs that key. The page takes it once as `?key=`, or asks for
  it. Connections from this machine itself (loopback) need no key.

`GET /api/config` answers the settings with their version (`config_version`)
and with their secrets (`downloads.hf_token`, `gateway.api_key`) said to be set
(`"(saved)"`), never said; a save that sends a secret back as it was read keeps
it. A save (`PUT /api/config`) of settings read before another save (a download
that added a model, another window, the desktop) is refused with `409`, so it
cannot put back what that save changed: the page reads them again, puts the
person's unsaved changes back on top, and asks them to save again. Those changes
are put back one by one, never a whole list again: a list of models, routes,
GPUs or pins item by item by its name, so a model added meanwhile is kept, one
removed meanwhile does not come back, and a value the server changed inside a
model (the desktop putting it on the eGPU) stands. The version starts from the
time the studio started (in ms) and moves with each save that changes
something. A save without a version is taken as it is (an older client). A
model's `egpu_ctx` under 512 from an older studio is read as the default
(`null`) rather than refused, and refused only when saved so. The API's own changes (a
model added, imported or removed, a pin, a download's model added, the
download folder or token) are made on the settings as they are, under the same
lock as a save.

`POST /api/open-file {url}` opens one of the outputs (`/files/…`) in this computer's own viewer: the gallery's
**Open** in OAIY's window, which opens no windows of its own. It answers a client on this computer alone.

Keep `ui.host` on `127.0.0.1` unless you mean to control the machine remotely.
Saving a non-loopback `ui.host` is refused until `gateway.api_key` is set.

The gateway is reachable by web pages too, so without an API key it refuses
browser requests (those carrying `Origin`) from origins not listed in
`gateway.cors_origins` (`*` allows any). Apps and SDKs outside a browser are
unaffected. The list starts with OAIY Agent's origins: the web app
(`https://oaiy.com`), OAIY Agent served on this machine
(`http://localhost:5317`, `http://127.0.0.1:5317`) and its desktop app
(`http://oaiyagent.localhost` on Windows, `oaiyagent://localhost` on macOS and Linux).
A configuration written before that gains them once (`origins_version`);
remove any you do not want and they stay removed. oaiy-llm-server is always started with `--local-images off`, so nothing
reaching the gateway can have the vision model read files from this machine.

An origin there that is one of this computer's own names (a name under `localhost`, such as
`http://oaiyagent.localhost` or OAIY Desktop's Agent window `http://oaiy.localhost`, or a
loopback address and port, such as `http://localhost:5317`) is a name and no proof of who holds
it: whatever program listens on this computer's port 80 (or on that port) serves pages under it
to any browser here. In the engines OAIY Desktop starts (`launch_hosted`, `HostPages`) such a page
is answered only with the key the desktop gives its Agent window and the pages paired with it
(`Authorization: Bearer`), or where it is a page the desktop serves itself or the person named in
`OAIY_DEV_ORIGINS`; set an API key for any other. A studio run on its own answers by the list.
A chat or completion asked for whole (no `stream`) whose caller hangs up before the answer is
withdrawn from the model: the gateway closes the model's connection, as it does at a stream's
next chunk.

`oaiy-llm-server` runs on a private loopback port with a random key (32 bytes of the
system's randomness, passed in its environment as `OAIY_LLM_API_KEY`, not on its command
line where `ps` would show it) and is started with `--watch-stdin`. The studio holds that pipe, so if the studio dies,
however it ends, the server exits and returns its GPU memory.

## Configuration reference

See [`config/studio.example.json`](../config/studio.example.json). The
sections are:

- `ui`: `host`, `port`, `open` (`app` | `browser` | `none`).
- `gateway`: `host`, `port`, `api_key`, `public_url`, `cors_origins`, `routes`.
- `privacy`: `incognito`.
- `downloads`: `dir` (where Get models saves; default `models`), `hf_token`, `curl`, `library` (more folders to look for model files in, so none is downloaded twice; `~` the home folder).
- `media.picture`: `background` (BiRefNet's folder) and `upscaler` (Real-ESRGAN's `.pth`), shown under Models, Picture tools.
- `llm`: `server`, `server_webgpu`, `backend`, `webgpu_gb`, `models` (`[{name, path, vision_projector?, lora?, lora_strength?, devices?, enabled}]`;
  a model's `devices` are its own GPUs, for one too big for the LLM's, such as
  Qwen3.8-Flash-Next: see [FLASHNEXT.md](FLASHNEXT.md)),
  `default_model`, `devices`, `ctx`, `ram_gb` (expert cache, 0 = 80% of free),
  `cpu_threads`, `vram_headroom_gb`, `thinking`, `max_tokens`, `temperature`,
  `top_p`, `prompt_cache`, `prompt_cache_gb`, `park_gb` (host RAM, in GB, where
  Qwen3.8-Flash-Next sets aside the conversation another displaces, so that it does not
  read its prompt again when it comes back: `null`, the default, leaves it to the server's own
  default of 8 and passes no flag, so a server from before the option still starts; a number
  is passed as `--park-gb`, 0 = off; see [FLASHNEXT.md](FLASHNEXT.md#two-conversations-on-one-model)),
  `vision`, `autostart` (the Overview's "Start when OAIY opens": the default model loads as
  the studio starts, on the eGPU where it is set to run there, once OAIY Desktop's eGPU plugin
  has said what runs the card, or after 30 s with the settings' Python),
  `idle_stop_minutes`, `extra_args`. On a Mac only: `egpu` (`enabled`, `python`, `tinygrad`,
  `device`, `ctx`, `fallback_model`, `env`, `extra_args`) and a model's `egpu: true`, for a
  card in a Thunderbolt enclosure through tinygrad's server: see
  [MAC.md](MAC.md#a-card-in-a-thunderbolt-enclosure-through-tinygrad). The section is read
  nowhere else.
- `media`: `worker`, `output_dir`, `device`, `llm_policy`, `resume_llm`,
  `keep_jobs`, `keep_minutes` (how long a picture's models stay loaded for the next, on the eGPU or this computer's
  GPU: 2 by default, 0 lets them go after each; a chat that needs the GPU takes it back at once), `pinned` (picture
  models kept loaded whatever comes, above), and:
  - `image`: `enabled`, `default_model`, `memory`, `ram_gb`, `vram_gb` (null =
    free VRAM), and `models`. Each model has `architecture` (`qwen-image`: `base`,
    `transformer` or `safetensors_transformer`, `adapter`, `loras` (`[{path, strength}]`), `text_encoder`; `sdxl`:
    `checkpoint`, `tokenizer`, `steps`, `cfg`, `negative_prompt`, `clip_skip`),
    optional `memory`/`ram_gb`/`vram_gb`, `width`, `height`, `enabled`.
  - `video`: the same residency keys, `ffmpeg`, `fps`, and `models`, each with
    `family` (`ltx-2.3` | `ltx-2.5`), `transformer`, `vae`,
    `text_encoder` and `tokenizer` (not for 2.5).

## What the language model runs on

`llm.backend` picks it: `auto` (default: a GPU through WebGPU when there is one,
else the CPU), `webgpu` or `cpu`. There is one server, `llm.server`
(`oaiy-llm-server`); `llm.server_webgpu` (`oaiy-llm-server-webgpu`) is the same
program under the name it had while a CUDA build stood beside it, and is started
when `llm.server` is not there (an install that staged only that name). A
configuration that says `cuda` (one the CUDA build wrote) is read as `auto`, and
saved so. `llm.webgpu_gb` caps the weights WebGPU holds; the rest run on the CPU.
The Overview shows what the model runs on. See [WEBGPU.md](WEBGPU.md).

## Current limits

- Not on WebGPU yet: FLUX.2 Klein (it runs with `backend: "cpu"` only), LTX's
  sound and two-stage refinement, the observer, LoRA adapters and the vision tower
  for Qwen3.8-Flash-Next and OrcaSAQ, GLM-5.3-Flash's expert tier in VRAM, images for
  DeepSeek-V4.1, and the realtime speech server `oaiy-voice` (the CPU). The CUDA
  code that ran them stands on the branch `backup/cuda-support-2026-10-08`.
- `media.llm_policy: auto` reasons about GPU indices as `nvidia-smi` counts them.
- One media job runs at a time; jobs queue. Only one language model is resident
  (oaiy-llm-server swaps on request).
- The job list lives in memory: a restart forgets jobs, not their files.
- Multipart is accepted on the edits route only; a video's `input_reference`
  goes as a `data:` URL in JSON. Edits take no mask.
- RAM-tier uploads use pageable host memory; pinned staging and prefetching the
  next block during compute are the obvious speedups not yet taken.

## Verified on this machine (2026-09-26)

On two RTX 5090s and 192 GB RAM, with the studio isolated on GPU 1 and its own ports:

- Qwen Image Q4 GGUF through `POST /v1/images/generations`: 512², RAM tier (all
  32 blocks and 36 encoder layers in RAM), 44 s including cold loads.
- Chat through the gateway: the first request started `oaiy-llm-server`
  (Qwen3.8 27B Q4 GGUF, loaded in 24 s) and streamed the reply.
- `POST /v1/videos` (LTX 2.3, 1 s at 512×320) while that LLM held GPU 1: the
  studio stopped the LLM, rendered the clip in 108 s, and restarted the LLM. A chat
  request sent mid-render waited 123 s and was then answered. `…/content` and
  `?variant=thumbnail` served the MP4 and PNG.
- A custom route `/my/sdxl` in the OAIY dialect ran SDXL staged from the SSD.
- Killing the studio process left no `oaiy-llm-server` behind.
- `POST /v1/images/edits` as multipart (`curl -F image=@lighthouse.png -F prompt=…`)
  turned the sunset lighthouse into a snowy night with the beam lit, keeping the
  composition. A config written before the edits route existed gained it on load.
