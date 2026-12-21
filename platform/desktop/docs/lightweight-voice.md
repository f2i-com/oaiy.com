# Lightweight speech on WebGPU or CPU

OAIY can transcribe English with the small Conformer from [stt.computer](https://github.com/f2i-com/stt) and speak replies with Serena from [tts.computer](https://tts.computer/). Both run locally. Choose the mode in **Services → OAIY Voice**.

| Local speech engine | When to choose it |
|---|---|
| Standard | The default. Use your saved reference clips and the full-size models. |
| Lightweight WebGPU | Use the compact models and try hardware acceleration. Recognition and synthesis fall back to CPU independently. |
| Lightweight CPU | Use the same compact models and keep the GPU free for other work. This mode never probes the GPU. |

## Set up

1. Finish any active call and stop OAIY Voice. If a paired computer handles voice, select **Use this computer’s** under **On other computers** to test the local engines.
2. Select **Lightweight WebGPU** or **Lightweight CPU**, then **Install**. Both use Node 22 or newer. If needed, install Node from **Overview** or update your system Node and restart OAIY.
3. Choose **Start**. In WebGPU mode the service card shows **Speech to text** and **Text to speech** separately after the next health check. Each reports **WebGPU** or **CPU fallback**.
4. With the phone module enabled, try **Hours & Services → How the phone sounds → Hear the greeting**. To test recognition, use an English recording in Agent’s transcription tool or a Flow’s speech-to-text node.

The two modes share about 17 MB of speech files. WebGPU adds a platform-specific download of about 20–40 MB for Node on Windows or Linux (x64 and ARM64) or macOS (universal). A runtime with a built-in WebGPU implementation can skip this download. These are download sizes. GPU memory use depends on the device and recording length.

## What happens when WebGPU is unavailable?

A missing runtime, incompatible adapter or shader failure switches the affected engine to CPU. OAIY keeps each unfinished phrase or recording until it has the complete result. If a worker fails, the service can retry that input on CPU without repeating audio already sent. It does not download larger models. **Logs** shows which engine switched and why. Restart OAIY Voice to retry the GPU, or stop the service and use **Reinstall** to retry a failed runtime download.

Switching engines keeps your installed models and reference clips. The lightweight engines always use Serena. Choose **Standard** for voice cloning. Uninstalling either lightweight option removes the shared speech files and optional runtime for both. It leaves Standard and your clips intact.

## Calls, plugins and local access

The same `oaiy-voice` service handles Aokie calls and Agent transcription. A paired voice computer takes precedence when selected. The service listens on `127.0.0.1` at the configured port (default 8783), rejects browser origins and keeps audio in memory. It stops when its desktop parent closes the stdin pipe. Plugin voice sessions still require a running, ready service and explicit consent.

For local diagnostics, `GET /health` reports `devices.stt` and `devices.tts`. The desktop reads `x-oaiy-voice-stt` and `x-oaiy-voice-tts` on `GET /v1/models`. The legacy `x-oaiy-voice-backend: cpu` header tells paired computers to skip reference clips for either lightweight mode.

## Files and attribution

The installer verifies the size and SHA-256 digest of each model and native binary before saving it in `<models>/oaiy-voice-cpu`. Startup checks them again offline. The optional runtime comes from [Dawn for Node 0.6.2](https://www.npmjs.com/package/webgpu/v/0.6.2) via jsDelivr with its license and platform notices. The service loads the verified native binding directly. It does not run npm or download JavaScript.

| Project | Release files | Credits |
|---|---|---|
| [STT 1.2.0](https://github.com/f2i-com/stt/releases/tag/v1.2.0) | `stt-small-webgpu.wasm` (stored as `stt-small.wasm`) | [STT model credits](https://github.com/f2i-com/stt/blob/v1.2.0/models/README.md) |
| [TTS 1.8.0](https://github.com/f2i-com/tts/releases/tag/v1.8.0) | `tts.wasm`, `neural-speech.ttsn` | [Apache 2.0](https://github.com/f2i-com/tts/blob/v1.8.0/LICENSE), [CMU pronunciation data](https://github.com/f2i-com/tts/blob/v1.8.0/src/lexicon_common.LICENSE) |

The STT project publishes a release for embedding. Its repository has no project-wide license file at this revision. The model credits describe the data separately. NVIDIA’s [small English Conformer](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) was quantized and converted by STT under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). STT also includes a filtered and hashed index of [david47k’s English word lists](https://github.com/david47k/top-english-wordlists) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), context scores from [LibriSpeech](https://www.openslr.org/11/), and speaker models trained with Speech Commands and LibriSpeech. See the upstream credits before redistributing binaries.

## Updating the WebGPU engines

OAIY ships the two JavaScript hosts and WGSL kernels as `voice-stt.mjs` and `voice-tts.mjs` in `src-tauri/resources/scripts`. Each is the corresponding release’s `webgpu.mjs`. When updating, verify the release asset digests, review and copy both hosts, and update the release URLs, file sizes and SHA-256 pins in `voice-assets.mjs`. The two lightweight modes use the same WASM builds.

An existing 0.1.35 CPU installation can still run its verified modules offline. Selecting WebGPU and choosing **Install** updates those modules and adds the runtime. A failed GPU request falls back to the CPU path without changing the saved preference.

## Test the actual speech engines

The Node tests download verified files into the scratch directories below if missing. On a computer without a hardware GPU, omit `OAIY_WEBGPU_TEST_MODELS`. The CPU suite also tests a missing optional runtime and a worker crash during queued speech. Setting the WebGPU directory requires both engines to stay on the GPU. The Rust tests install the service in a temporary desktop registry, prepare a greeting, stream speech, then transcribe it again.

```powershell
$env:OAIY_CPU_TEST_MODELS = Join-Path (Get-Location) 'src-tauri/target/voice-test-models'
$env:OAIY_WEBGPU_TEST_MODELS = Join-Path (Get-Location) 'src-tauri/target/voice-test-webgpu'
# Optional human speech example from the STT checkout
$env:OAIY_CPU_TEST_HENRY = 'C:\path\to\stt.computer\tests\data\henry.wav'
node --test scripts/voice-cpu.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --no-default-features --lib registry::voice_backend
```

Leave `OAIY_CPU_TEST_HENRY` unset without the STT checkout. The optional human test uses LibriSpeech test-clean recording 61-70968-0048, © Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted to mono WAV in the STT project.
