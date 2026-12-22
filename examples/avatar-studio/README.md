# Avatar Studio

Avatar Studio runs in a browser or the SoftN v2 web container. [Install the Avatar plugin](../../plugins/avatar/README.md), then open [Avatar Studio](http://127.0.0.1:8080/v1/avatars/ui/) on the OAIY gateway. Enter a gateway key if required.

## Browser playback

Choose **Load File** to open an `OAIYAVP4` pack on the client or **Use** for a saved pack. The browser decodes JPEG or WebP frames into a local pool. The default neural voice uses [TTS.computer v1.6.0](https://github.com/f2i-com/tts/releases/tag/v1.6.0) in WebAssembly. The browser selects frames using phoneme timing and the audio clock. An open file stays local unless you choose **Save to OAIY**.

To run the example with a local file and no inference server, serve this directory with `python -m http.server 4830 --directory examples/avatar-studio` and open `http://127.0.0.1:4830/`. The gateway will show as offline. Select a file, enter a line, and press **Speak**. To use the gateway from there too, add `http://127.0.0.1:4830` to `gateway.cors_origins` in OAIY's settings file while you develop.

The v2.2 player samples mouth movement on the audio clock, holds steady sounds and replays blinks when it can match the eyes in the idle frames. Keep `speech-motion.js` and `speech-blink.js` beside `pack-player.js` when copying the player. The website export includes them automatically.

## Generation

Upload a portrait or create one with an OAIY image model. Select **LongCat Avatar** or **Vidu-S3** and a matching installed model. Bake the frame pack on the GPU host. The **Embed** tab exports a static site with all playback assets, including the voice. AI Chat uses an OAIY language model. Live generation, server TTS and uploaded audio require a connected gateway.

## SoftN

Use the **.softn** download or run `node examples/avatar-studio/serve-softn.mjs` with `SOFTN_RUNTIME_DIR` pointing at the built SoftN container runtime. It prints the origin to add to `gateway.cors_origins`. Sandboxes without WebAssembly need a saved pack session for the plugin's Rust CPU voice.

See [Avatar](../../docs/AVATAR.md) for the API, configuration and tests.
