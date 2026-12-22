# Avatar

Avatar v2.2.0 is a schema v5 OAIY plugin. It adds LongCat Avatar and Vidu-S3 generation, a model catalog, and Avatar Studio at `/v1/avatars/ui/`. The plugin ID and connector ID are both `avatar`. The generator models retain their own IDs.

## Build and install

From the OAIY repository root on Windows, run the following command.

```powershell
.\scripts\build-avatar-plugin.ps1
```

The script fetches and verifies the MediaPipe face landmark model if needed, builds the plugin and WebGPU worker, stages the UI and TTS.computer assets in `plugins/avatar/`, and writes `dist/avatar-v2.2.0-windows-x86_64.zip`. Select **Plugins → Install plugin (.zip)** in Studio. For a folder install, pass `-InstallTo "C:\path\to\studio\plugins\avatar"`. Disable any old `vidu-s3-avatar` installation before enabling Avatar. Existing plugin data can stay in place.

## Create and play an avatar

1. In **Get models → Avatars**, install a LongCat Avatar or Vidu-S3 model.
2. In **Plugins → Avatar → Open UI**, choose a portrait, generator and model. Create the pack once on the GPU host. You can close the page meanwhile, or press **Cancel** to stop.
3. Select **Use** and type a line. The browser plays saved frames in sync with TTS.computer v1.6.0 on the CPU.
4. To use the avatar without Studio, select **Embed → Phoneme frames (.avpack)** and download the static website bundle. Serve the extracted files over HTTP or HTTPS.

### Upgrading from an earlier release

Existing AVP4 packs work with the gentler speech timing in v2.2.0. Open the pack in the updated Studio or export the static website again to include the new player. The voice speed stays at your chosen setting. On compatible portraits the browser interpolates mouth movement and reuses blinks found in idle footage.

Packs made before v2.1 can also benefit from generating a new pack from the portrait. Both generators now measure lip shapes on the host and use audiovisual matching for poses they cannot measure reliably.

See the [API and configuration guide](../../docs/AVATAR.md) and [Avatar Studio example](../../examples/avatar-studio/README.md).

## Building the worker on other platforms

The Windows ZIP already includes the model in the worker. For a manual Cargo build, run the following from the repository root with Python 3. It checks the SHA-256 digests of Google's Face Landmarker float16 v1 archive and the extracted model before writing `plugins/avatar/src/oaiy-avatar-worker/src/landmarks/face_landmarks_detector.tflite`.

```sh
python3 - <<'PY'
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
with urlopen(url, timeout=60) as response:
    task = response.read()
if sha256(task).hexdigest() != "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff":
    raise SystemExit("Unexpected Face Landmarker archive digest")
dest = Path("plugins/avatar/src/oaiy-avatar-worker/src/landmarks/face_landmarks_detector.tflite")
with ZipFile(BytesIO(task)) as archive:
    model = archive.read(dest.name)
if sha256(model).hexdigest() != "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5":
    raise SystemExit("Unexpected landmark model digest")
dest.write_bytes(model)
PY
```

After the checks pass, build the worker.

```sh
cargo build --manifest-path plugins/avatar/src/Cargo.toml --locked --release -p oaiy-avatar-worker --features webgpu
```

Cargo embeds the [model](src/oaiy-avatar-worker/src/landmarks/THIRD_PARTY.md) at compile time. If the file is missing, Cargo warns and builds a worker with audiovisual matching only. After adding the file, rebuild the worker. Playback needs no model download or Python installation.
