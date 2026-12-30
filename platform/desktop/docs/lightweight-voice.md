# Low VRAM voice: lightweight speech on WebGPU or CPU

OAIY can transcribe English with [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) or the small Conformer from [stt.computer](https://github.com/f2i-com/stt), and speak replies in one of 13 voices from [tts.computer](https://tts.computer/). Both run locally, and calls through Aokie use them like the full-size models. Choose the mode in **Services → OAIY Voice**.

| Local speech engine | When to choose it |
|---|---|
| Standard | The default. Use your saved reference clips and the full-size models (about 4.3 GB). The voice needs a graphics card with a few GB of free memory. |
| Lightweight WebGPU (Low VRAM) | Use the compact models (about 54 MB) and try hardware acceleration. Recognition and synthesis fall back to CPU independently. |
| Lightweight CPU (Low VRAM) | Use the same compact models and no graphics memory, so the card stays free for the chat model. This mode never probes the GPU. |

## Set up

1. Finish any active call and stop OAIY Voice. If a paired computer handles voice, select **Use this computer’s** under **On other computers** to test the local engines.
2. Select **Lightweight WebGPU** or **Lightweight CPU**, then **Install**. Both use Node 22 or newer. If needed, install Node from **Overview** or update your system Node and restart OAIY.
3. Choose **Start**. In WebGPU mode the service card shows **Speech to text** and **Text to speech** separately after the next health check. Each reports **WebGPU** or **CPU fallback**.
4. With the phone module enabled, open **Hours & Services → How the phone sounds** and press a voice’s speaker button to hear it say the greeting. To test recognition, use an English recording in Agent’s transcription tool or a Flow’s speech-to-text node.

The two modes share about 54 MB of speech files, 36 MB of it TinyASR’s. WebGPU adds a platform-specific download of about 20–40 MB for Node on Windows or Linux (x64 and ARM64) or macOS (universal). A runtime with a built-in WebGPU implementation can skip this download. These are download sizes. GPU memory use depends on the device and recording length.

## Choose who hears callers

**Speech recognition**, on the card in **Services → OAIY Voice**, has two choices. A change takes effect at once: OAIY Voice starts again with it. It cannot be made during a call.

| | TinyASR (the default) | STT.computer |
|---|---|---|
| Writes (from two test clips) | `Yes, please, can I book for 1 PM on next week on the Wednesday, which is on the 6th of January?` … `my number is 0491570156.` | `yes we can i book for one p m on um next um week on the wednesday which is on the sixth of january` … `my number is oh four nine one five seven oh one five six` |
| Words wrong, 67 recordings of real speech in a phone’s sound, a little noise / a lot | 7.6% / 13.0% | 7.3% / 13.0% |
| One-word answers right, 130 synthetic ones | 120 | 114 (“yes” is often written “yeah”) |
| Runs on | CPU | CPU or WebGPU |

They are about as accurate as each other. TinyASR’s text is easier for the Agent, and for you in the transcript. On its own it hears some very short words as nothing, so STT.computer is asked then, and only a word people answer with (“yeah”, “stop”, “wait” and ten others) is taken from it. TinyASR rightly hears nothing in a hum or a breath, where STT.computer writes “mm”.

This is only for lightweight speech. Standard hears with its own model, and [MiniCPM-o](../../../docs/MINICPMO.md) hears callers and writes down what they say itself.

## Update the speech engines without a new OAIY

**Versions**, below that, lists TinyASR, STT.computer and TTS.computer. **Check for updates** asks their own repositories, and only when you press it. **Update** downloads one, and OAIY Voice starts again with it.

- **What is taken** is a WebAssembly module and the model files it reads, from the [STT](https://github.com/f2i-com/stt/releases) and [TTS](https://github.com/f2i-com/tts/releases) releases, and TinyASR’s [models](https://huggingface.co/TelegramMessenger/TinyASR) and [library](https://github.com/dkaraush/tinyasr). Never a script or a program. A module runs with no access to files, the network or the rest of OAIY.
- **It is checked** against the size and digest its repository publishes, then tried: the new voice has to say two lines that the recogniser understands, or the new recogniser has to understand the voice. One that fails, or hangs, is thrown away and what you had stays in use.
- **Go back to …** returns to the version OAIY came with, which stays on the computer. It is also used by itself if an update’s files are damaged later.
- **During a call** nothing is changed. If a call begins while an update downloads, the update is used from the next start of OAIY Voice.
- **On WebGPU** an update of STT or TTS is used only if its release has the same GPU code as OAIY’s own. Otherwise the GPU keeps to the version OAIY came with, and the CPU uses the update.
- A later OAIY that comes with a newer version than your update uses its own.

The digests show that a file is the one its repository offers. They do not protect you if that repository itself is taken over, which is why updating is your choice and a module is kept in its sandbox.

## Choose and adjust the voice

With a lightweight engine selected, the voices are on its card in **Services → OAIY Voice** and in **Hours & Services → How the phone sounds**. They are the voices of [tts.computer](https://tts.computer/): Serena, Ivy, Pippa, Mara, June, Nell and Alice, and Ryan, Cedar, Kit, Theo, Basil and Rowan. Serena speaks until you choose another.

- Press the speaker button to hear a voice without choosing it. In **Hours & Services** it says the phone’s greeting.
- Choose a voice to use it from the next call. A call keeps the voice it began with. Plugins you let speak use it from their next line.
- **Adjust** changes the chosen voice’s pitch, speed, expression, size, fullness, brightness and pauses. Changes are saved as you make them. **Hear each change** speaks each one. **Reset** brings the voice back as it comes.
- **Save a copy…** keeps the voice as it is now under a name of your own (up to 24). Deleting one that calls use goes back to the voice it was made from.

The engine has more settings (warmth, breathiness and others), but they do not change its neural voices, so OAIY does not offer them.

A paired computer that runs a lightweight engine speaks in the voice chosen on this one. With an older OAIY there it speaks as Serena until it is updated.

## Laughs, sighs and ways to speak

A lightweight voice can laugh, sigh, hum, whisper, sound excited, pause and sing, with the voice effects of [tts.computer](https://tts.computer/). **Laughs, sighs and ways to speak**, under the voice’s sliders, plays each one in the chosen voice.

| Written in the text | What is heard |
|---|---|
| `[laugh]`, `[sigh]`, `[hmm]` and 50 others | That sound, once |
| `[whisper] It is a surprise.` and 24 other ways to speak | The words after it, spoken that way, until another way to speak, `[reset]` or the end of what is said |
| `[pause=300ms]` | A silence, up to 2 seconds |
| `[sing bpm=100] C4:1=Hap- C4:1=py [/sing]` | A song: note, beats and syllable |

- **On calls,** the Agent is told of them when the engine speaking can make them. It uses one where a person would, or when the caller asks, and is told not to whisper a time, price, name or number: in our tests a speech recogniser misheard 11 to 22 of 66 whispered words, against 1 to 5 spoken any other way.
- **In a greeting** or a line you write yourself, put the tag in the text.
- **Limits.** A sound is cut at 6 seconds, and a song, or all the effects of one line together, at 30. A tag that is not known is left out, never read aloud. A song ends at `[/sing]` or at the first word that is not a note.
- **Standard** cannot make them, and a paired computer only once its OAIY is updated. The tags are then taken out of what it is given.

The names are in `voice-effects.json` beside the engines, which the speech service, the desktop (`src/voice/effects.rs`) and the dashboard read. Lines without a tag take the same path as before; a line with one is spoken by the engine’s own script player, on the CPU.

## What happens when WebGPU is unavailable?

A missing runtime, incompatible adapter or shader failure switches the affected engine to CPU. OAIY keeps each unfinished phrase or recording until it has the complete result. If a worker fails, the service can retry that input on CPU without repeating audio already sent. It does not download larger models. **Logs** shows which engine switched and why. Restart OAIY Voice to retry the GPU, or stop the service and use **Reinstall** to retry a failed runtime download.

Switching engines keeps your installed models and reference clips. The lightweight voice you chose and the clip Standard uses are kept apart. Choose **Standard** for voice cloning. Uninstalling either lightweight option removes the shared speech files and optional runtime for both. It leaves Standard and your clips intact.

## Conversation on a call

A call runs the same way with every engine (see [Taking turns](../../../docs/CALLS.md#taking-turns)): the caller is heard while the AI talks, a "yeah, sure" is talked on over, "stop" or "wait" stops it, and what was said over it is kept and answered. The lightweight service is built for that:

- **Short words.** "Yeah", "okay", "wait" and other words said alone are the slowest for STT.computer to recognise. In CPU mode it is told to expect them, which took 612 short test clips from 928 ms to 263 ms at the 90th percentile. A doubtful one is heard again without that list. (The recogniser's WebGPU path takes no such list.) They are written as people write them ("o okay" is "okay"), so OAIY and the phone plugin know them.
- **Work nobody waits for is dropped.** When the caller speaks on, or cuts a reply off, the recordings and phrases still queued for it are let go, so a slow computer keeps up. The desktop asks once more if the engine is too busy, and has the agent ask the caller to repeat themselves if their words could not be heard.
- **The first sentence is spoken first.** A long reply starts with its first sentence while the rest is made.

These figures are from one desktop processor with synthetic voices. A slower one takes longer; where words are not in after 600 ms of speech over the AI, the time they have spoken decides, as before.

## Calls, plugins and local access

The same `oaiy-voice` service handles Aokie calls and Agent transcription. A paired voice computer takes precedence when selected. The service listens on `127.0.0.1` at the configured port (default 8783), rejects browser origins and keeps audio in memory. It stops when its desktop parent closes the stdin pipe. Plugin voice sessions still require a running, ready service and explicit consent.

For local diagnostics, `GET /health` reports `devices.stt` and `devices.tts`. The desktop reads `x-oaiy-voice-stt`, `x-oaiy-voice-tts` and `x-oaiy-voice-hears` (`tinyasr` or `stt`) on `GET /v1/models`. The legacy `x-oaiy-voice-backend: cpu` header tells paired computers to skip reference clips for either lightweight mode.

`POST /v1/audio/speech` takes `voice` (one of the names in `GET /v1/audio/voices`; any other speaks as Serena) and `voice_settings`, the engine’s own values in place of that voice’s: `pitchHz`, `tractLengthCm`, `speed`, `expressiveness`, `pauses`, `brightness` and `neuralWeight`. Nothing carries over to the next request. (`pitchHz` is where the engine is set, not what is heard: its neural male voices speak about 1.4 times higher.) What you choose is in `voices/lightweight.json` in OAIY’s data folder, which a backup with voices includes, and is read and changed through `/api/voice/lightweight`. Who hears is in the same file, and is read and changed through `/api/voice/engines`, with the engines’ versions (`POST …/check`, `POST` and `DELETE …/:kind/update`). Changing them is the owner’s alone.

## Files and attribution

The installer verifies the size and SHA-256 digest of each model and native binary before saving it in `<models>/oaiy-voice-cpu`. Startup checks them again offline. An update is kept beside them, in a folder of its own named in `updates.json`, with the digests it was checked against. The optional runtime comes from [Dawn for Node 0.6.2](https://www.npmjs.com/package/webgpu/v/0.6.2) via jsDelivr with its license and platform notices. The service loads the verified native binding directly. It does not run npm or download JavaScript.

| Project | Release files | Credits |
|---|---|---|
| [STT 1.4.0](https://github.com/f2i-com/stt/releases/tag/v1.4.0) | `stt-small-webgpu.wasm` (stored as `stt-small.wasm`) | [Apache 2.0](https://github.com/f2i-com/stt/blob/v1.4.0/LICENSE), [STT model credits](https://github.com/f2i-com/stt/blob/v1.4.0/models/README.md) |
| [TTS 1.9.1](https://github.com/f2i-com/tts/releases/tag/v1.9.1) | `tts.wasm`, `neural-speech.ttsn` | [Apache 2.0](https://github.com/f2i-com/tts/blob/v1.9.1/LICENSE), [CMU pronunciation data](https://github.com/f2i-com/tts/blob/v1.9.1/src/lexicon_common.LICENSE) |
| TinyASR of 23 December 2026 | [`tinyasr-relaxed.wasm`](https://github.com/dkaraush/tinyasr/tree/39021c5372df3d311c9968583c60331e03ab097b/web), [`en-ru-uk.tzf.gz`, `silero_vad.onnx.gz`](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models) | [Apache 2.0](https://github.com/dkaraush/tinyasr/blob/39021c5372df3d311c9968583c60331e03ab097b/LICENSE); [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) |

TinyASR has no numbered releases, so its version is the day its models or library last changed. Its models were trained mainly on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0). Of its English packs OAIY uses the one that also has Russian and Ukrainian, which made fewer mistakes than the one with Spanish, Italian and Portuguese; it is told to expect English.

STT is under the Apache License 2.0 since version 1.3.0. Its speech model and data keep their own licences and credits. NVIDIA’s [small English Conformer](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) was quantized and converted by STT under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). STT also includes a filtered and hashed index of [david47k’s English word lists](https://github.com/david47k/top-english-wordlists) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), context scores from [LibriSpeech](https://www.openslr.org/11/), and speaker models trained with Speech Commands and LibriSpeech. See the upstream credits before redistributing binaries.

## Updating the WebGPU engines

OAIY ships the two JavaScript hosts and WGSL kernels as `voice-stt.mjs` and `voice-tts.mjs` in `src-tauri/resources/scripts`. Each is the corresponding release’s `webgpu.mjs`. When updating, verify the release asset digests, review and copy both hosts, and update the release URLs, file sizes and SHA-256 pins in `voice-assets.mjs` and the two digests of `webgpu.mjs` in `voice-updates.mjs` (they say which releases fit OAIY’s own GPU code). `voice-webgpu.mjs` runs the TTS renderer itself, to set the voice between lines, so check it against the new host. The two lightweight modes use the same WASM builds.

An installation made by an earlier OAIY keeps running its verified files offline (`previous` in `voice-assets.mjs`): STT 1.2.0 and 1.3.0 and TTS 1.8.0 on either device, and the older modules of OAIY 0.1.35 on the CPU. **Versions** offers what this OAIY ships in their place, and TinyASR where it is missing. A failed GPU request falls back to the CPU path without changing the saved preference.

The voices are in `voice-presets.json` beside them, taken from the TTS release’s `demo/app.js` and `speech-demo/voices.js`. The speech service and the desktop (`src/voice/lightweight.rs`) read the same file. The first is the default.

## Test the actual speech engines

The Node tests download verified files into the scratch directories below if missing. On a computer without a hardware GPU, omit `OAIY_WEBGPU_TEST_MODELS`. The CPU suite also tests a missing optional runtime and a worker crash during queued speech. Setting the WebGPU directory requires both engines to stay on the GPU. The Rust tests install the service in a temporary desktop registry, prepare a greeting, stream speech, then transcribe it again.

```powershell
$env:OAIY_CPU_TEST_MODELS = Join-Path (Get-Location) 'src-tauri/target/voice-test-models'
$env:OAIY_WEBGPU_TEST_MODELS = Join-Path (Get-Location) 'src-tauri/target/voice-test-webgpu'
# Optional human speech example from the STT checkout
$env:OAIY_CPU_TEST_HENRY = 'C:\path\to\stt.computer\tests\data\henry.wav'
node --test scripts/voice-cpu.test.mjs scripts/voice-updates.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --no-default-features --lib registry::voice_backend
```

Leave `OAIY_CPU_TEST_HENRY` unset without the STT checkout. The optional human test uses LibriSpeech test-clean recording 61-70968-0048, © Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted to mono WAV in the STT project.
