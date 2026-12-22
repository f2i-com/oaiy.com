"""Windows integration check. Requires built Studio, the Avatar ZIP and Python Playwright with Chromium."""
import argparse
import base64
import io
import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, Request
import zipfile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "plugins/avatar"
VERSION = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))["version"]
ZIP = ROOT / f"dist/avatar-v{VERSION}-windows-x86_64.zip"
TEST_KEY = "avatar-test-gateway"


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(url, body=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    mime = "application/zip" if body and body.startswith(b"PK") else "application/json"
    headers = {"Content-Type": mime}
    if "/v1/" in url:
        headers["Authorization"] = "Bearer " + TEST_KEY
    req = Request(url, body, headers=headers)
    try:
        with urlopen(req, timeout=40) as resp:
            return json.load(resp) if resp.headers.get_content_type() == "application/json" else resp.read()
    except HTTPError as err:
        raise AssertionError((url, err.code, err.read()[:500])) from err


def frame_pack(page):
    # Distinct pixel values let us check that the player draws the selected frames.
    colors = page.evaluate("""() => {
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 160;
      const ctx = canvas.getContext('2d');
      return Array.from({length: 12}, (_, v) => {
        ctx.fillStyle = 'rgb(' + (v * 20) + ',80,140)';
        ctx.fillRect(0, 0, 160, 160);
        return canvas.toDataURL('image/webp').split(',')[1];
      });
    }""")
    frames = [base64.b64decode(c) for c in colors]
    header = [160, 160, 24, 1, 1, 12, 1, 12, 5, len(frames)]
    indices = [0, 0] + [0] * 12 + [v for v in range(1, 12) for _ in range(5)]
    data = b"OAIYAVP4" + b"".join(struct.pack("<I", x) for x in header + indices)
    return data + b"".join(struct.pack("<I", len(f)) + f for f in frames), frames[0]


def check_speech(page):
    page.wait_for_function("document.getElementById('session-pill').textContent === 'Local Pack'")
    page.fill("#quick-speak-input", "Mama, father, see the moon.")
    page.click("#quick-speak-btn")
    page.wait_for_selector("#speaking-badge")
    page.wait_for_function("""() => document.getElementById("avatar-canvas").getContext("2d")
        .getImageData(10,10,1,1).data[0] > 100""")
    page.wait_for_selector("#speaking-badge", state="hidden")


def run(browser, gateway):
    page = browser.new_page()
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: requests.append(req.url))
    page.set_default_timeout(8000)
    base = gateway + "/v1/avatars"
    data, photo = frame_pack(page)
    models = request(base + "/models")["data"]
    assert {m["generator"] for m in models} == {"longcat", "vidu"}, models
    assert {m["id"] for m in request(gateway + "/v1/discovery")["models"]["avatar"]} == {"cat", "vid"}
    with zipfile.ZipFile(io.BytesIO(request(base + "/ui/avatar-studio.softn"))) as softn:
        for name in ("tts/tts.wasm", "tts/overlays/neural.ttsn", "tts/tts.js", "tts/LICENSE"):
            assert softn.read(name) == (ROOT / "examples/avatar-studio" / name).read_bytes()
    page.goto(base + "/ui/")
    page.fill("#oaiy-key", TEST_KEY)
    page.click("#connect-btn")
    page.wait_for_function("document.getElementById('conn-pill').textContent === 'Connected'")
    assert not errors, errors
    page.set_input_files("#portrait-file", {"name": "input.webp", "mimeType": "image/webp", "buffer": photo})
    for generator, model in [("longcat", "cat"), ("vidu", "vid")]:
        page.select_option("#avatar-generator", generator)
        assert page.input_value("#avatar-model") == model
        assert page.locator("#longcat-opts").evaluate("el => el.hidden") == (generator != "longcat")
        # Only inspect the generation payload. No model weights or GPU required.
        page.route("**/packs?async=1", lambda route: route.fulfill(status=400, json={"message": "fixture"}))
        with page.expect_request("**/packs?async=1") as event:
            page.click("#bake-pack-btn")
        payload = event.value.post_data_json
        assert payload["generator"] == generator and payload["model"] == model
        assert ("low_vram" in payload) == (generator == "longcat")
        assert ("use_refiner" in payload) == (generator == "vidu")
        page.unroute("**/packs?async=1")
    page.set_input_files("#local-pack-file", {"name": "fixture.avpack", "mimeType": "application/octet-stream", "buffer": data})
    page.wait_for_selector("#import-local-pack")
    assert not any(url.endswith("/packs/import") for url in requests)
    page.click("#import-local-pack")
    page.wait_for_selector("[data-pack-launch]")
    page.click("[data-pack-launch]")
    check_speech(page)
    assert not any("/sessions" in u for u in requests), requests
    page.click('[data-tab="embed"]')
    page.select_option("#embed-kind", "iframe")
    page.click("#embed-preview-toggle")
    preview = page.locator("#embed-preview-frame").element_handle().content_frame()
    preview.wait_for_function("document.querySelector('oaiy-avatar')?.getStats?.().ready")
    assert TEST_KEY not in preview.url
    assert TEST_KEY not in page.input_value("#embed-snippet")
    assert not errors, errors
    pack = request(base + "/packs")["data"][0]
    # The optional server-side voice should also work without a Qwen model.
    session = request(base + "/sessions", {"pack_id": pack["id"], "render_mode": "avatar_pack"})
    spoken = request(base + "/sessions/" + session["id"] + "/speak", {"text": "Hello!"})
    assert spoken["voice_mode"] == "tts_computer" and spoken["chunks_queued"] > 0, spoken
    with zipfile.ZipFile(io.BytesIO(request(base + "/packs/" + pack["id"] + "/embed-bundle"))) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
    assert files["avatar.avpack"] == data
    assert b'background="original"' in files["index.html"]
    assert not any(name.endswith((".tflite", ".task")) for name in files)
    assert len(files["tts/overlays/neural.ttsn"]) == 4969816
    print("Studio discovery, SoftN assets, generator controls, local playback, server speech and static export passed.")
    page.close()
    return files


def static_page(browser, files, offline_studio=False):
    page = browser.new_page()
    page.set_default_timeout(8000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def serve(route):
        if offline_studio and route.request.url.endswith("/v1/discovery"):
            route.abort()
            return
        name = route.request.url.removeprefix("http://localhost/")
        if name not in files:
            errors.append(name)
            route.abort()
            return
        mime = {"html": "text/html", "js": "text/javascript", "wasm": "application/wasm",
                "css": "text/css", "svg": "image/svg+xml"}
        route.fulfill(content_type=mime.get(name.split(".")[-1], "application/octet-stream"), body=files[name])
    page.route("**/*", serve)
    page.goto("http://localhost/index.html")
    return page, errors


def play_static(browser, files):
    page, errors = static_page(browser, files)
    page.wait_for_function("document.querySelector('oaiy-avatar').getStats().ready")
    page.evaluate("""() => {
      const el = document.querySelector('oaiy-avatar');
      window.visemes = [];
      el.addEventListener('oaiy-viseme', e => visemes.push(e.detail.viseme));
    }""")
    page.fill("#line", "Mama, father, see the moon.")
    page.click("#say-btn")
    page.wait_for_function("visemes.length > 5 && !document.querySelector('oaiy-avatar').getStats().speaking")
    assert len(set(page.evaluate("visemes"))) >= 5
    assert not errors, errors
    page.close()
    print("Static website speech and frames passed with Studio stopped and GPU disabled.")

    with zipfile.ZipFile(ZIP) as plugin:
        ui = {name.removeprefix("avatar/ui/"): plugin.read(name)
              for name in plugin.namelist() if name.startswith("avatar/ui/")}
    page, errors = static_page(browser, ui, offline_studio=True)
    page.wait_for_function("document.getElementById('conn-pill').textContent === 'Offline'")
    page.set_input_files("#local-pack-file", {"name": "download.avpack",
                         "mimeType": "application/octet-stream", "buffer": files["avatar.avpack"]})
    check_speech(page)
    assert not errors, errors
    page.close()
    print("A local pack also spoke in offline Avatar Studio without an import or server.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Use the release build of Studio")
    profile = "release" if parser.parse_args().release else "debug"
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        ui, gw = port(), port()
        admin = f"http://127.0.0.1:{ui}"
        gateway = f"http://127.0.0.1:{gw}"
        config = Path(tmp) / "studio.json"
        config.write_text(json.dumps({"ui": {"port": ui}, "gateway": {"port": gw, "api_key": TEST_KEY},
                                      "plugins": {"enabled": True, "dir": "plugins"}}))
        data = Path(tmp) / "plugin-data/avatar"
        data.mkdir(parents=True)
        (data / "config.json").write_text(json.dumps({"models": {
            "cat": {"generator": "longcat"}, "vid": {"generator": "vidu"}}}))
        browser = pw.chromium.launch(args=["--disable-gpu", "--disable-webgl"])
        proc = subprocess.Popen([ROOT / "target" / profile / "oaiy-studio.exe", "--headless", "--config", config],
                                stdin=subprocess.PIPE, cwd=tmp)
        try:
            for _ in range(100):
                try:
                    request(admin + "/api/plugins")
                    break
                except URLError:
                    time.sleep(0.1)
            assert request(admin + "/api/plugins/install", ZIP.read_bytes())["installed"]["id"] == "avatar"
            downloads = request(admin + "/api/downloads")
            catalog = json.loads((BUNDLE / "catalog.json").read_text(encoding="utf-8"))
            assert {m["id"] for m in downloads["models"] if m.get("plugin") == "avatar"} == {
                m["id"] for m in catalog["models"]}
            assert any(g["id"] == "avatar" for g in downloads["groups"])
            files = run(browser, gateway)
        finally:
            proc.communicate(b"quit\n", timeout=15)
        play_static(browser, files)
        browser.close()


if __name__ == "__main__":
    main()
