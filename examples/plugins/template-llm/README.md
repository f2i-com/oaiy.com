# Template LLM & API Plugin (`schemaVersion: 5`)

This minimal reference plugin shows how to extend OAIY with **custom LLM inference code** and **custom HTTP/SSE API routes** without modifying OAIY core.

## What It Demonstrates

1. **Custom LLM inference (`inference.kinds: ["llm"]`)**:
   - Registers `template-echo-llm` into `GET /v1/models` and `GET /v1/discovery`.
   - Serves both buffered and streaming (`"stream": true` SSE) requests to `POST /v1/chat/completions` and `POST /v1/completions` whenever `"model": "template-echo-llm"` (or `"plugin:template-llm/template-echo-llm"`) is requested.
   - Implements `POST /internal/unload` so OAIY can ask for the GPU's memory back. This one uses none, and says so (`gpu.devicePolicy` is `coexist`: only the page's **Unload GPU** button asks). For a plugin that does hold a model there, set it to `auto`, and OAIY also asks before a model of its own loads.
2. **Custom API routes (`api.routes`)**:
   - Mounts `/ext/template-llm` (`GET /ext/template-llm/ping` and streaming SSE `GET /ext/template-llm/stream`) behind OAIY's gateway auth and CORS rules.
3. **Downloadable model catalog (`inference.modelCatalog`)**:
   - Merges `catalog.json` entries into OAIY Studio's Get Models catalog (`GET /api/downloads`).

## Making It Yours

- **Write nothing into the plugin's own folder.** Its files are what OAIY checks and what the person trusted: one new or changed file and it is a different package. Keep what the plugin makes in the folder named by the environment variable `OAIY_PLUGIN_DATA_DIR`.
- **Write logs to stderr.** The last lines are what the person is shown when the plugin does not start, or ends by itself. Stdout is for OAIY's messages alone.

## Trying It Locally

Copy this folder into `<studio-root>/plugins/template-llm/` (or on Linux/macOS change `entry.command` in `manifest.json` from `run.cmd` to `run.sh`), then call:

```bash
curl -X POST http://127.0.0.1:7860/api/plugins/rescan
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/ext/template-llm/ping
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"template-echo-llm","stream":true,"messages":[{"role":"user","content":"Hello from a plugin!"}]}'
```
