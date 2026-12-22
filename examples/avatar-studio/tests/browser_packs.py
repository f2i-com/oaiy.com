"""Making, cancelling and deleting packs in the page, against a stand-in gateway. Requires Python Playwright with
Chromium; no Studio, model or GPU."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import traceback

from playwright.sync_api import sync_playwright

PAGE = Path(__file__).resolve().parents[1]
MODEL = {"id": "cat", "generator": "longcat", "family": "longcat-avatar-1.6"}
# The smallest PNG: the page crops it to a portrait.
PHOTO = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360606060000000050001a5f64540"
    "0000000049454e44ae426082")


def pack(id, name):
    return {"id": id, "name": name, "width": 160, "height": 160, "format_version": 4, "pose_count": 1, "codec": "webp",
            "pool_frame_count": 12, "size_mb": 1.5, "idle_loops": 1, "viseme_count": 12, "bake_ms": 60000}


class Gateway(ThreadingHTTPServer):
    """What the page asks of the gateway and the plugin, held in memory."""
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.packs = [pack("ava", "Ava <1>")]
        self.job = None
        self.calls = []
        self.polls_to_fail = 0

    def start_job(self, status="running", **more):
        self.job = {"object": "avatar.pack.job", "id": "job-1", "name": "Bea", "status": status, "created_at": 1,
                    "stage": "Baking frames", "progress": 35, "elapsed_secs": 65, "pack": None, "error": None, **more}

    def finish_job(self):
        self.packs.append(pack("bea", "Bea"))
        self.job.update(status="completed", stage="Avatar Pack ready!", progress=100, pack=self.packs[-1])


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PAGE), **kwargs)

    def log_message(self, *args):
        pass

    def say(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def missing(self, what):
        self.say({"error": {"message": what}}, 404)

    def do_GET(self):
        gw, path = self.server, self.path.split("?")[0]
        if path.startswith("/v1/avatars/ui/"):
            self.path = path.removeprefix("/v1/avatars/ui")
            return super().do_GET()
        if path == "/v1/discovery":
            return self.say({"version": "test", "models": {"avatar": [MODEL]}})
        if path == "/v1/avatars/models":
            return self.say({"data": [MODEL]})
        if path == "/v1/avatars/packs":
            return self.say({"data": gw.packs})
        if path.startswith("/v1/avatars/packs/jobs"):
            gw.calls.append("GET " + path)
            if path.endswith("/jobs"):
                return self.say({"data": [gw.job] if gw.job else []})
            if gw.polls_to_fail:
                gw.polls_to_fail -= 1
                return self.say({"error": {"message": "the plugin is restarting"}}, 502)
            return self.say(gw.job) if gw.job else self.missing("no avatar pack job")
        self.missing("nothing here")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.calls.append("POST " + self.path)
        if self.path.startswith("/v1/avatars/packs"):
            self.server.start_job(stage="Waiting for the GPU", progress=5, elapsed_secs=0)
            return self.say(self.server.job)
        self.missing("nothing here")

    def do_DELETE(self):
        gw = self.server
        gw.calls.append("DELETE " + self.path)
        if self.path.startswith("/v1/avatars/packs/jobs/"):
            gw.job.update(status="cancelled", stage="Cancelled")
            return self.say(gw.job)
        gw.packs = [p for p in gw.packs if not self.path.endswith("/" + p["id"])]
        self.say({"ok": True})


def opened(page, gateway):
    # (served as the plugin serves it, the page connects to where it came from by itself)
    here = f"http://127.0.0.1:{gateway.server_port}/"
    page.route(lambda url: url.startswith("http") and not url.startswith(here), lambda route: route.abort())
    page.goto(here + "v1/avatars/ui/index.html")
    page.wait_for_function("document.getElementById('conn-pill').textContent === 'Connected'")
    # (the page opens the first pack by itself, whose frames this gateway does not have)
    page.wait_for_function("document.getElementById('setup-note').textContent.includes('Launch failed')")


def a_pack_is_deleted_by_two_presses(page, gateway):
    opened(page, gateway)
    button = page.locator('[data-pack-delete="ava"]')
    assert button.get_attribute("aria-label") == "Delete Ava <1>"
    button.dblclick()
    page.wait_for_timeout(300)
    assert not [c for c in gateway.calls if c.startswith("DELETE")], gateway.calls
    assert button.inner_text() == "Delete?"
    page.wait_for_timeout(4200)
    assert button.inner_text() == "×", "left alone, it is a small x again"
    button.click()
    page.wait_for_timeout(700)
    button.click()
    page.wait_for_selector('[data-pack-delete="ava"]', state="detached")
    assert [c for c in gateway.calls if c.startswith("DELETE")] == ["DELETE /v1/avatars/packs/ava"]


def a_held_enter_asks_and_does_not_delete(page, gateway):
    opened(page, gateway)
    button = page.locator('[data-pack-delete="ava"]')
    button.focus()
    for _ in range(4):
        page.keyboard.down("Enter")
        page.wait_for_timeout(40)
    page.keyboard.up("Enter")
    page.wait_for_timeout(300)
    assert not [c for c in gateway.calls if c.startswith("DELETE")], gateway.calls
    assert button.inner_text() == "Delete?"
    page.keyboard.press("Enter")
    page.wait_for_selector('[data-pack-delete="ava"]', state="detached")


def a_held_tab_goes_past_the_delete_button(page, gateway):
    opened(page, gateway)
    page.locator('[data-pack-download="ava"]').focus()
    for _ in range(3):
        page.keyboard.down("Tab")
        page.wait_for_timeout(40)
    page.keyboard.up("Tab")
    assert not page.evaluate("document.activeElement.matches('[data-pack-download], [data-pack-delete]')")


def a_pack_is_made_through_a_failed_check(page, gateway):
    opened(page, gateway)
    page.set_input_files("#portrait-file", {"name": "bea.png", "mimeType": "image/png", "buffer": PHOTO})
    page.wait_for_selector("#bake-pack-btn:not([disabled])")
    page.click("#bake-pack-btn")
    page.wait_for_function("document.getElementById('bake-stage-text').textContent.includes('Waiting for the GPU')")
    gateway.polls_to_fail = 2
    page.wait_for_function("document.getElementById('bake-stage-text').textContent.includes('Reconnecting')")
    gateway.finish_job()
    page.wait_for_selector('[data-pack-launch="bea"]')
    assert page.inner_text("#bake-stage-text") == "Avatar Pack & Micro-Model ready!"


def a_job_is_picked_up_after_a_reload_and_cancelled(page, gateway):
    gateway.start_job()
    opened(page, gateway)
    page.wait_for_selector("#bake-progress-wrap:not([hidden])")
    assert "Baking frames" in page.inner_text("#bake-stage-text")
    assert page.inner_text("#bake-elapsed-text") == "1 min 05 s"
    assert page.is_disabled("#bake-pack-btn")
    page.click("#bake-cancel-btn")
    page.wait_for_function("document.getElementById('setup-note').textContent.includes('cancelled')")
    assert "DELETE /v1/avatars/packs/jobs/job-1" in gateway.calls
    page.wait_for_selector("#bake-progress-wrap", state="hidden")


def main():
    failed = 0
    with sync_playwright() as play:
        browser = play.chromium.launch(args=["--disable-gpu"])
        for check in (a_pack_is_deleted_by_two_presses, a_held_enter_asks_and_does_not_delete, a_held_tab_goes_past_the_delete_button, a_pack_is_made_through_a_failed_check, a_job_is_picked_up_after_a_reload_and_cancelled):
            gateway = Gateway()
            threading.Thread(target=gateway.serve_forever, daemon=True).start()
            page = browser.new_page()
            page.set_default_timeout(8000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            try:
                check(page, gateway)
                assert not errors, errors
                print("ok    ", check.__name__)
            except Exception:  # each check says how it went
                failed += 1
                print("FAILED", check.__name__, errors, page.inner_text("#setup-note"))
                traceback.print_exc(limit=-3)
            page.close()
            gateway.shutdown()
        browser.close()
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
