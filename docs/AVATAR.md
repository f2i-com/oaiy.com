# Avatar plugin

[Avatar](../plugins/avatar/README.md) adds the `avatar` inference kind, six model download cards and the `/v1/avatars` API to OAIY. Its Rust worker generates motion with LongCat Avatar or Vidu-S3. Both produce the same reusable frame format. Playing an existing pack needs neither the worker nor a GPU.

## From portrait to talking website

1. Install the Windows ZIP from `dist/` in **Studio → Plugins → Install plugin (.zip)** and select **Open UI**. The default address is [Avatar Studio](http://127.0.0.1:8080/v1/avatars/ui/). If the gateway requires a key, enter it in Avatar Studio.
2. For a new pack, install a generator in **Get models → Avatars**. Choose **LongCat Avatar**, **Vidu-S3** or **Automatic**, then select a model and a portrait. Create the pack. Generation uses the host GPU. **Free GPU VRAM** releases the worker after baking. The pack goes on being made when you close or reload the page, which shows it again when you come back, and **Cancel** beside the bar stops it.
3. Select **Use** on a saved pack, or choose **Load File** for a local `.avpack`. Type a line and click **Speak**. The browser reads the pack and synthesizes speech locally. **Save to OAIY** explicitly imports a local file into the connected library.
4. In **Embed**, select **Phoneme frames (.avpack)** and **Neural + SFX**, then download the ZIP. Extract it and serve the directory over HTTP or HTTPS. For a local check run `python -m http.server 8000` from the extracted folder and open `http://localhost:8000/`. The ZIP includes its own player, voice, license and demo page. It has no dependency on the Studio gateway.

Loading a local pack or using an exported website does not need installed generator weights. **AI Chat** still needs a language model. Optional Qwen3-TTS, microphone and audio uploads use a server session. A SoftN host without WebAssembly can use the plugin's Rust CPU voice with a saved pack.

## Generation and playback

The host validates the plugin manifest and proxies its declared routes to `oaiy-avatar-plugin` over authenticated loopback HTTP. The plugin owns model detection, packs, the session loop, TTS and the GPU lease. It runs `oaiy-avatar-worker` for baking, live video and offline clips. The worker shares OAIY's tensor and WebGPU code. FFmpeg handles MP4/WebM muxing and audio conversions outside the built-in WAV path.

| Generator | Model family | Native rate | Controls |
|---|---|---|---|
| `longcat` | `longcat-avatar-1.6` | 25 fps | Denoising steps and `low_vram`. Uses Whisper, UMT5 and a Wan 2.1 VAE. |
| `vidu` | `vidu-s3` | 24 fps | Up to three additional references and an optional 2× refiner. Uses T5Gemma, DAC, Wav2Vec2 and LightVAE. |
| `auto` | Configured default or available model | From model | A named `model` pins the choice. An explicit family mismatch returns a request error. |

### How the frame pack works

The default bake synthesizes a calibration sentence with [TTS.computer v1.6.0](https://github.com/f2i-com/tts/releases/tag/v1.6.0). Each pose in a new `OAIYAVP4` file has an idle anchor and five frame slots for each of eleven speaking mouth shapes, called visemes. Reused frames share entries in an encoded image pool. The player reads the frame rate, poses and number of variants from the pack.

In Avatar v2.1.0, LongCat Avatar and Vidu-S3 use the same frame selection process. Generated lip movement can lead or lag the calibration audio. The worker runs MediaPipe face landmarks on the host CPU to measure lip opening, width and rounding in the rendered frames. It also checks how much of the teeth and dark mouth interior are visible. Phoneme timing helps break close matches. For P, B and M the worker looks for closed lips. For other sounds it chooses a representative frame and looks for smooth transitions into and out of that shape.

If the face is hard to track or the mouth barely moves, the worker uses audio and image cues for that pose. The worker's `bake_pack` result reports `frame_matching` as `landmarks` for all poses measured, `mixed` for some, or `audiovisual` for none. A worker built without [the landmark model](../plugins/avatar/README.md#building-the-worker-on-other-platforms) always uses the audiovisual method.

Existing packs retain their original frames. To benefit from the new matching, create a new pack from the source portrait and re-export any static site. Client playback stays on the CPU. The pack contains the selected images and playback data. The landmark model and face mesh stay on the generation host.

For measured poses the worker aligns the base of the nose, keeps the eyes and hair stable and blends the moving jaw into the neck below the chin. In **Embed**, **Use pack background** preserves an opaque portrait's original background or an alpha pack's transparency. Choosing a different backdrop for an opaque portrait invokes a client-side cutout, which can leave a faint outline around fine hair. For a transparent website, bake a pack with transparency enabled.

| Frame group | Examples |
|---|---|
| Rest | Silence and pauses |
| PP, FF, TH | P/B/M, F/V, TH/DH/L |
| DD, SS, CH | T/D/N/K/G/NG, S/Z, SH/CH/JH/ZH |
| IY, EH, AA, OH, OO | Spread, neutral, wide-open and rounded vowels |

The browser uses TTS.computer's WebAssembly synthesizer and `neural.ttsn` (4.74 MiB) for male and female speech. Each video interval selects the overlapping phoneme, including short consonants and diphthong transitions. The optional `.avm` micro-model uses continuous articulatory weights.

### Speech motion in v2.2

Studio and static websites hold sustained sounds, soften short unstressed vowels and preserve lip contact for P/B/M and F/V. The Web Audio clock supplies the current position on every refresh. Movement starts during the preceding sound and settles into the next one without extending the speech or changing the voice speed. The player only switches head poses during a sufficiently long pause.

On stable portraits the Canvas 2D player estimates local motion in both directions between selected frames. It reuses that motion to interpolate the mouth and jaw. When it detects an aligned blink in the idle loop, it also replays the eyelid frames occasionally during speech. Hosts without pixel access and packs without suitable source frames keep the timed image sequence. Both paths run locally on the CPU.

Use an existing AVP4 pack with the updated player. Re-export previously downloaded websites to include the new JavaScript modules.

## Quantized Checkpoints & VRAM Budgets

OAIY loads quantized Vidu-S3 checkpoints directly and repacks them to native WebGPU formats on load (`W4A16` groupwise INT4 -> `Q4_0`, `W8A8` groupwise INT8 -> `Q8_0`, plus Comfy ConvRot INT8 and BF16 fallback). For **LongCat-Video-Avatar**, OAIY supports native **`Q4_K_M` GGUF** (`~8.56 GB` DiT) with a dedicated **8 GB GPU Mode (`low_vram: true`)** that keeps 17/48 blocks GPU-resident (`3,250 MB` weight budget) and streams the remaining 31 blocks from pinned Host RAM — measured via 75 ms `nvidia-smi` polling at **`5.66 GB`** (`320×192`, `2.78–3.33 s/chunk`), **`6.04 GB`** (`384×224`, `3.85–3.88 s/chunk`), and **`7.41 GB`** (`448×256`, `4.40–4.93 s/chunk`), with **0 NaNs across 16/16 continuous chunks (192 frames)**.

The six **Get models → Avatars** cards come from `plugins/avatar/catalog.json`.

| Catalog ID | Family / Quant | Optional 2x Refiner | Download Size | Estimated VRAM | Notes |
|---|---|---|---|---|---|
| `vidu-s3-avatar-mini-int4` *(Recommended)* | Vidu-S3 INT4 (`Q4_0`) + T5Gemma INT4 | Off | ~24.8 GB | ~16.7 GB (`384×224`) / ~21.2 GB (`480×288`) | Ungated `locraftapp/vidu-s3-avatar-mini-int4`; T5Gemma-9B (~6 GB) and Wan2.2 portrait encoder (~0.8 GB) offload immediately after encoding. |
| `vidu-s3-avatar-mini-int4-hd` | Vidu-S3 INT4 (`Q4_0`) + T5Gemma INT4 | On (INT8, 2x) | ~41.6 GB | ~23.4 GB | Adds `vidu_s3_avatar_refiner_int8.safetensors` for 2x sharper output. |
| `vidu-s3-avatar-mini-int8` | Official `GensPI/Vidu-S3` W8A8 INT8 (`Q8_0`) | Off | ~33.9 GB | ~22.0 GB | Official `GensPI/Vidu-S3` backbone + LightVAE + DAC paired with ungated T5Gemma/Wan2.2/Wav2Vec2. |
| `longcat-video-avatar-q4_k_m` *(MIT · 8 GB+ GPU)* | `LongCat-Avatar-15_comfy-Q4_K_M.gguf` + Dual-LoRA 4–8 steps | — | ~18.7 GB | **5.7–7.4 GB** (`low_vram: true`) / ~13.2–15.4 GB (full) | Runs on **8 GB GPUs (RTX 3070)** with `low_vram: true` (`5.66 GB` @ `320×192`, `6.04 GB` @ `384×224`, `7.41 GB` @ `448×256`) and bakes 34-position `OAIYAVP3` packs in **6.16 GB peak VRAM** (`0 MB` after unload). |
| `longcat-video-avatar-1.6-int8` *(MIT)* | `meituan-longcat/LongCat-Video-Avatar-1.6` INT8 (`Q8_0`) + Dual-LoRA 8-step | — | ~47.2 GB | ~20–24 GB | Per-channel INT8 48-layer DiT + `loraA` (DMD) + `loraB` (OPSD) + Whisper-Large-v3 + Wan 2.1 VAE + UMT5-XXL; 25 fps native `832×480` & Zero-GPU Pack baking. |
| `longcat-video-avatar-1.6-bf16` *(MIT)* | `meituan-longcat/LongCat-Video-Avatar-1.6` BF16 + Dual-LoRA 8-step | — | ~60.5 GB | ~32+ GB | Full-precision BF16 weights (`avatar_single/base_model`) + Dual-LoRA. |

### Detecting Existing Weights

The plugin scans its configured model directories for the following layouts.
- A `locraftapp/vidu-s3-avatar-mini-int4` folder (detected automatically via `avatar-mini-int4.json` or its `diffusion_models/`, `text_encoders/`, `vae/`, `audio_encoders/` subfolders),
- An official `GensPI/Vidu-S3` folder (`diffusion_models/vidu_s3_avatar_mini_int8.safetensors` or root checkpoints),
- A `LongCat-Video-Avatar-Q4_K_M` GGUF bundle (`LongCat-Avatar-15_comfy-Q4_K_M.gguf` alongside `loraA`, `loraB`, `whisper-large-v3`, `vae`, `text_encoder`, `tokenizer`), or
- A `meituan-longcat/LongCat-Video-Avatar-1.6` folder (containing `avatar_single/base_model_int8` or `avatar_single/base_model`, `loraA`, `loraB`, `whisper-large-v3`, plus bundled or sibling `../LongCat-Video/{vae,text_encoder,tokenizer}`).


## Configuration

Studio uses `plugin-data/avatar/config.json` for plugin-local overrides. The following configuration points to an extra directory of model bundles and selects a device.

```json
{
  "models_dir": "D:/ai/models",
  "default_model": "longcat-video-avatar-q4_k_m",
  "device": 1,
  "packs_dir": "packs",
  "worker_idle_unload_secs": 300
}
```

The worker gives its GPU memory back when it has done nothing for `worker_idle_unload_secs` seconds (300 unless set). `0` keeps it loaded until something else asks for the GPU.

Use the model ID from `GET /v1/avatars/models`. Paths in this file are relative to its directory. The plugin also reads legacy `media.avatar` settings. When upgrading, disable the old `vidu-s3-avatar` plugin to avoid duplicate routes. The new ID is `avatar`. The plugin reuses the old sibling data directory's config or packs if the corresponding new paths are absent. Explicit pack paths take precedence.

## HTTP API

All paths below are relative to `/v1/avatars`. Send the gateway key as a bearer token if configured. The UI assets are public. Keep private keys out of public iframe URLs and use the static export for a public site.

```json
{
  "generator": "longcat",
  "portrait": "data:image/jpeg;base64,...",
  "name": "Presenter",
  "size": "448x256",
  "steps": 6,
  "low_vram": true,
  "use_tts_calibration": true,
  "unload_gpu_after_bake": true
}
```

Send this body to `POST /packs?async=1` and poll `GET /packs/jobs/{id}` until its `status` is `completed`, `failed` or `cancelled`. To use Vidu-S3 change `generator` to `vidu`, remove the LongCat settings, and optionally supply `references` or `use_refiner` when supported.

Pictures and sound (`portrait`, `references`, `audio`) travel in the request, as a `data:` URL or as base64. A path to a file on the computer is refused.

| Method and path | Purpose |
|---|---|
| `GET /models` | Current model IDs, generator, default, frame rate and missing files. |
| `GET /packs`, `POST /packs` | List packs or bake one. Omit `async` to wait for the result. |
| `GET /packs/jobs`, `GET /packs/jobs/{id}` | The latest pack jobs, or one: its `status`, `stage` and `elapsed_secs`. |
| `DELETE /packs/jobs/{id}` | Cancel a queued or running job. Nothing of it is saved. A job that has ended answers `409`. |
| `POST /packs/import` | Save an uploaded pack from `data_b64` and an optional `name`. |
| `GET /packs/{id}/bundle` | Download the frame pack. Add `?download=1` to save it as a file. |
| `GET /packs/{id}/embed-bundle` | Download the static website. Defaults to `format=avpack&voice_mode=neural`. |
| `GET /packs/{id}/micro-model` | Fetch the optional compact `.avm` file. |
| `GET /packs/{id}/thumbnail`, `GET /packs/{id}/visemes` | Portrait and generated pose overview when available. |
| `DELETE /packs/{id}` | Remove a pack from the library. |
| `GET /sessions`, `POST /sessions` | List or start sessions. Send a portrait and generator with `render_mode` set to `smart_idle`, `live` or `avatar_pack`. A saved `pack_id` needs no generator. |
| `GET /sessions/{id}`, `DELETE /sessions/{id}` | Inspect or end a session. |
| `GET /sessions/{id}/stream` | Choose `format=sse`, `mp4`, `webm` or `mjpeg`. SSE with `client_pack=1` sends speech audio and frame indices for an already downloaded pack. |
| `POST /sessions/{id}/speak` | Send `{"text":"Hello [laugh]","voice_gender":"female"}` for TTS.computer, `tts_engine: "qwen3_tts"` for gateway speech, or supply audio. |
| `POST /sessions/{id}/chat` | Send messages to an OAIY LLM and queue sentence-level speech. |
| `POST /sessions/{id}/interrupt` | Stop queued speech and return to idle. |
| `POST /sessions/{id}/mode`, `/prompt`, `/references` | Switch a live session between Smart Idle and Live, update direction or provide Vidu references. |
| `POST /generations` | Queue an MP4 clip using a portrait, generator and `audio` or `text`. Supplied audio takes precedence. With text only, the duration follows the synthesized speech unless `seconds` is specified. Answers `409` while a live session has the GPU. |
| `GET /generations/{id}`, `GET /generations/{id}/content` | Poll the job and fetch its MP4. |
| `POST /unload` | Release the idle GPU worker. Answers `409` and says why while a live session, a pack or a clip needs it. |

## Verification

Run from the OAIY root. The browser smoke test requires Python Playwright with Chromium. It installs the ZIP in a temporary Studio with a gateway key, checks the catalog and both generator requests, imports a synthetic frame pack and verifies local and server speech. It then stops Studio and tests both a local file and the static export with GPU acceleration disabled. Rendering a new portrait requires a separate test with the model weights. `browser_packs.py` checks making, cancelling and deleting packs in the page against a stand-in gateway, and needs only Playwright.

```powershell
cargo build -p oaiy-studio
cargo test -p oaiy-studio
cargo test --manifest-path plugins/avatar/src/Cargo.toml --workspace --locked
node --test examples/avatar-studio/tests/*.test.mjs
python examples/avatar-studio/tests/browser_packs.py
.\scripts\build-avatar-plugin.ps1
python examples/avatar-studio/tests/browser_smoke.py
```
