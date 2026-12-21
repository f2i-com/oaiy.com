# Lightweight CPU voice

Choose **Services → OAIY Voice → Lightweight CPU** to keep GPU memory available for the AI models that handle your conversations. This option uses the small English Conformer from [stt.computer](https://stt.computer/) and the Serena neural voice from [tts.computer](https://tts.computer/). Both run locally on the CPU using WebAssembly. These versions have no WebGPU backend.

## Set up

1. Finish any active call. In **Services**, stop **OAIY Voice** if it’s running.
2. Under **Local speech engine**, select **Lightweight CPU**. If you previously assigned OAIY Voice to a paired computer, choose **Use this computer’s** under **On other computers** for local calls and transcription.
3. Choose **Install**. OAIY uses its bundled, managed or system Node runtime. Install Node from **Overview** if missing. If an older system Node is detected, update it to version 22 or later and restart OAIY. The speech files total 17,329,666 bytes. Node is a separate download when missing.
4. Choose **Start** and open **Logs** to check for “Lightweight CPU voice ready”. With the phone module enabled, choose **Hours & Services → How the phone sounds → Hear the greeting**. You can also try an English recording in the Agent’s transcription tool or a Flow’s speech-to-text node.

The service is the same `oaiy-voice` that handles Aokie calls. The existing start-on-demand behavior applies to calls and transcription. Plugin voice sessions still require a running, ready service and explicit consent. The Agent’s separate media generation providers and voice design tools keep their own settings.

## Switch back or repair

Stop the service before changing engines. Selecting **Standard** restores your existing voice clips and GPU model installation. The CPU preset always speaks as Serena. There’s no voice cloning in CPU mode. If your CPU installation fails or the files are damaged, open **Logs**, then use **More → Uninstall** with **Lightweight CPU** selected and install it again. Uninstalling CPU voice removes its own directory only. OAIY never downloads the larger models as a fallback.

The CPU service listens on `127.0.0.1` at the configured voice port (default 8783). It accepts native requests with no browser Origin, keeps audio in memory, and ends when its desktop parent closes the stdin pipe. Audio for calls goes through the usual desktop gateway. A paired computer that has already been selected for voice still takes precedence for calls and Agent transcription. Update both computers so the primary can detect a CPU worker before sending any reference clips.

## Files and attribution

The install script verifies the byte count and SHA-256 digest of each upstream release asset before saving it in `<models>/oaiy-voice-cpu`. Startup checks the same digests offline. OAIY includes the adapter and downloads the following files only when you install the CPU option.

| Project | Release files | Credits |
|---|---|---|
| [STT 1.1.0](https://github.com/f2i-com/stt/releases/tag/v1.1.0) | `stt-small.wasm` | [STT model credits](https://github.com/f2i-com/stt/blob/v1.1.0/models/README.md) |
| [TTS 1.7.0](https://github.com/f2i-com/tts/releases/tag/v1.7.0) | `tts.wasm`, `neural-speech.ttsn` | [Apache 2.0](https://github.com/f2i-com/tts/blob/v1.7.0/LICENSE), [CMU pronunciation data](https://github.com/f2i-com/tts/blob/v1.7.0/src/lexicon_common.LICENSE) |

The STT project publishes a release for embedding. Its repository has no project-wide license file at this revision. The model credits describe the data separately. NVIDIA’s [small English Conformer](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) was quantized and converted by STT under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). STT also includes a filtered and hashed index of [david47k’s English word lists](https://github.com/david47k/top-english-wordlists) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), context scores from [LibriSpeech](https://www.openslr.org/11/), and speaker models trained with Speech Commands and LibriSpeech. See the upstream credits before redistributing binaries.

## Test the actual speech engines

From `platform/desktop` in PowerShell, use a scratch model directory. The first command that runs the Node test downloads the pinned releases when they are absent. The Rust test copies those assets into an isolated service registry, installs the engine, prepares a greeting, streams speech and transcribes it again.

```powershell
$env:OAIY_CPU_TEST_MODELS = Join-Path (Get-Location) 'src-tauri/target/voice-test-models'
# Optional human speech example from the STT checkout
$env:OAIY_CPU_TEST_HENRY = 'C:\path\to\stt.computer\tests\data\henry.wav'
node --test scripts/voice-cpu.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --no-default-features --lib registry::voice_backend
```

Leave `OAIY_CPU_TEST_HENRY` unset without the STT checkout. The optional human test uses LibriSpeech test-clean recording 61-70968-0048, © Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted to mono WAV in the STT project.
