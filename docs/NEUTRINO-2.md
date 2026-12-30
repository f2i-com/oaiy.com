# Run Neutrino-2 in OAIY

Powered by Neutrino, Fermion Research

## Download and run in Engines

1. In **Engines → Get models**, search for **Neutrino-2**. Review the
   [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
   and choose **Download**. OAIY selects the files for your computer, checks
   their SHA-256 digests and adds one entry to your language models.
2. Choose **Open Neutrino-2**, pick one GPU on NVIDIA systems and leave
   context at **0** for 32,768 tokens. **Use and start** makes it the default
   language model. The context setting is shared with other language models.
   Finish any current reply before switching.
3. The first start may download several more GB for PyTorch and Fermion.
   Check the language model log for progress. Once ready, choose **Try chat**.
   Ask “What is 14 times 9?” to check the reply.
4. In the desktop app, select **Settings → Agent → On this computer**.
   This matters if you previously selected a separate AI provider. A chat step
   in Flows can also use the engine's default model. Stop the language model in
   Engines to release GPU memory.

OAIY starts a private local Fermion process for the original
[Neutrino-2 weights](https://huggingface.co/FermionResearch/Neutrino-2).
It handles text chat, streaming, reasoning and tool calls. Use OAIY's usual
gateway and model ID `neutrino-2` for API clients. The private port changes
on each start. No separate provider, API key or terminal is needed for the
desktop workflow.

## Requirements and performance

- On Windows or Linux x64, use a recent NVIDIA driver and a Turing or newer
  GPU with at least 8 GB of VRAM. Close other GPU apps or reduce context if
  memory is tight. On Apple silicon, Fermion recommends macOS 26 or newer.
  The pinned runtime also includes a Metal 3.2 engine for macOS 15.
- For setup, install Python from OAIY's Services or provide `uv` or Python
  3.10–3.14 with `venv`. OAIY installs `fermion-research==0.3.30` and
  PyTorch 2.11.0 in a separate environment. To supply a prepared environment,
  set `OAIY_FERMION_PYTHON` to its absolute Python executable path before
  launching OAIY. Keep the interpreter outside the weights folder.
- The download is about 4.93 GB on NVIDIA or 4.97 GB on Apple silicon.
  It includes a small [draft head](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
  for speculative decoding. The main model checks proposed tokens. The speed
  gain depends on how often they match. To compare on your GPU, stop the
  model, turn off **Use the draft model when available** and choose **Use and
  start** again. Engines uses one conversation at a time.
- Fermion runs these files with CUDA or Metal. OAIY's WebGPU backend for GGUF
  models cannot load this format. See the [runtime requirements](https://www.fermionresearch.com/docs/quickstart/).

### Already have the weights?

Engines checks local Fermion and Hugging Face caches for matching files
before downloading. You can also add the original `neutrino-2-server.weights`
(NVIDIA) or `neutrino-2-mac.weights` (Apple silicon) as a local model.
In **Engines → Models → Add a model**, paste the file's path or its folder's,
choose **Check**, then **Add model**. Its card then has **Use and start**.
Leave the matching draft file beside it to enable speculative decoding.
If you import the main file alone, it runs without the draft. Keep the
original file names. A draft file by itself cannot serve chat.

## Optional separate server

If you already manage Fermion outside OAIY, use **AI providers** instead of
starting a second copy in Engines.

1. Follow [Fermion's setup guide](https://www.fermionresearch.com/docs/quickstart/)
   for your platform. On Windows with an NVIDIA GPU, install CUDA-enabled PyTorch
   in a separate Python environment before installing `fermion-research`.
2. Run `fermion doctor` in that environment to check the GPU and runtime.
3. Start the server in the same terminal. This example runs one conversation at
   a time with a 32K context and low reasoning effort.

```sh
fermion serve neutrino-2 --host 127.0.0.1 --port 18112 --ctx 32k --kv auto --parallel 1 --effort low
```

Fermion downloads the model on the first run. Wait for the ready message and
keep the terminal open. The server listens on this computer only. For access
control, set [Fermion's API key](https://www.fermionresearch.com/docs/serve/)
and enter the same key in OAIY. Keep it out of projects and shared flows.

### Connect to the separate server

OAIY's own engine runs Neutrino-2, so it is no longer among the providers to
choose from. Connect Fermion's server only if you want that one instead.

1. Open **Settings → Agent → An AI provider**. Select **Another
   OpenAI-compatible server**.
2. Use `http://127.0.0.1:18112/v1` and the key you configured, if any.
   Click **Connect** and select `neutrino-2`. Save the model choice.
3. Start a new conversation. Ask for a short answer, then ask the Agent to
   list the files in a sample project to check tool calls.

For Flows, choose the saved provider in a chat step. To keep your current Agent
model, add Neutrino-2 under **Connections → AI providers** instead.

If OAIY cannot find the model, check that the server is still running and that
its port matches the saved address. Stop the server with Ctrl+C after the
current reply to free GPU memory. Start it again before using this provider.

The runtime and weights are installed separately from OAIY. Review the
[Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
before business use or redistribution.
