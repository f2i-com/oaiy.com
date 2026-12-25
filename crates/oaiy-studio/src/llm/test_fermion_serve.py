"""Offline launcher and HTTP boundary checks. Run with python -B test_fermion_serve.py."""
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import fermion_serve as launcher


class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _check_auth(self):
        if self.headers.get("Authorization") == "Bearer test":
            return True
        self.send_error(401)
        return False

    def _json(self, status, body):
        self.send_response(status)
        self._cors()
        self.end_headers()
        self.wfile.write(str(body).encode())

    def do_GET(self):
        self._json(200, {"model_path": "/private"})

    def do_POST(self):
        self._json(200, "response")


class LauncherTests(unittest.TestCase):
    def test_only_the_cache_can_attest_a_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            model = cache / "model" / "neutrino-2-server.weights"
            model.parent.mkdir()
            model.write_bytes(b"expected")
            sha = hashlib.sha256(b"expected").hexdigest()
            launcher.verify(model, sha, cache)
            launcher.verify(model, sha, cache)
            model.write_bytes(b"unexpected")
            (model.parent / (sha + ".verified")).write_bytes((cache / (sha + ".verified")).read_bytes())
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                launcher.verify(model, sha, cache)

    @patch.dict("os.environ", OAIY_FERMION_UV="uv")
    def test_cold_installer_is_pinned_and_credential_free(self):
        for uv in (False, True):
            with self.subTest(uv=uv), tempfile.TemporaryDirectory() as tmp:
                with patch.object(launcher, "run_install") as run, patch.object(sys, "orig_argv", ["python", "-c", "helper"]), \
                        patch("os.execve", side_effect=SystemExit), patch("subprocess.call", return_value=0):
                    with self.assertRaises(SystemExit):
                        launcher.install(Path(tmp), "0.3.30", uv, "private-test-secret")
                calls = [list(map(str, c.args)) for c in run.call_args_list]
                self.assertIn("fermion-research==0.3.30", calls[-1])
                self.assertIn("torch==2.11.0" + ("" if launcher.MAC else "+cu128"), calls[-2])
                self.assertNotIn("private-test-secret", repr(calls))
                self.assertTrue(all("--only-binary" in cmd for cmd in calls[-2:]))

    def test_private_transport_and_cache_reset(self):
        class Model:
            max_seq = 32768
            resets = 0
            def reset_cache(self, clear_sys_snap):
                self.resets += int(clear_sys_snap)

        for private in (False, True):
            model = Model()
            server = launcher.private_server(ThreadingHTTPServer, model, 0, private, launcher.time.monotonic())
            with server(("127.0.0.1", 0), StubHandler) as http:
                task = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
                task.start()
                def call(method, route, headers=None):
                    client = HTTPConnection(*http.server_address, timeout=3)
                    try:
                        client.request(method, route, headers=headers or {})
                        result = client.getresponse()
                        self.assertIsNone(result.getheader("Access-Control-Allow-Origin"))
                        return result.status, result.read()
                    finally:
                        client.close()

                try:
                    self.assertEqual(call("GET", "/health"), (200, b"{'status': 'ok'}"))
                    self.assertEqual(call("GET", "/")[0], 404)
                    self.assertEqual(call("POST", "/api/reset")[0], 404)
                    chat = "/v1/chat/completions"
                    self.assertEqual(call("POST", chat)[0], 401)
                    auth = {"Authorization": "Bearer test"}
                    self.assertEqual(call("GET", "/v1/models")[0], 401)
                    self.assertEqual(call("GET", "/v1/models", auth)[0], 200)
                    self.assertEqual(call("POST", chat, auth), (200, b"response"))
                    self.assertEqual(call("POST", chat, {**auth, "X-OAIY-Incognito": "1"})[0], 200)
                    self.assertEqual(model.resets, 2 if private else 1)
                finally:
                    http.shutdown()
                    task.join()

    def test_studio_eof_ends_the_actual_python_process(self):
        code = Path(launcher.__file__).read_text().split('if __name__ == "__main__":')[0]
        # Check startup with the lifeline already running. A blocking stdin
        # read on Windows can prevent native modules or Python from starting.
        code += """
threading.Thread(target=lifeline,daemon=True).start()
time.sleep(0.1)
subprocess.run([sys.executable, "-I", "-c", "pass"], check=True, timeout=4)
print("ready", flush=True)
time.sleep(30)
"""
        child = subprocess.Popen([sys.executable, "-I", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.assertEqual(child.stdout.readline().strip(), b"ready")
            child.stdin.close()
            self.assertEqual(child.wait(timeout=8), 0)
        finally:
            child.stdin.close()
            child.stdout.close()
            if child.poll() is None:
                child.kill()
                child.wait()


if __name__ == "__main__":
    unittest.main()
