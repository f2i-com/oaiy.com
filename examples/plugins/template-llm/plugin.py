#!/usr/bin/env python3
"""
Minimal OAIY schemaVersion 5 LLM Inference & API Extension Plugin.

Speaks:
  1. JSON-RPC 2.0 over stdin/stdout (`plugin.init`, `plugin.health`, `plugin.shutdown`)
  2. Private loopback HTTP/1.1 server gated by `OAIY_PLUGIN_HTTP_TOKEN`:
       - GET  /health
       - GET  /v1/models
       - POST /v1/chat/completions  (supports both buffered JSON and `stream: true` SSE)
       - POST /v1/completions       (the same two)
       - POST /internal/unload      (GPU lease / VRAM release hook)
       - GET  /ext/template-llm/ping
       - GET  /ext/template-llm/stream (example live SSE extension)

Drop your own PyTorch, llama.cpp, vLLM, MLX, or custom Rust/Python inference code
into `generate_tokens()` below and copy this folder into `<studio>/plugins/template-llm/`.
"""

import http.server
import json
import os
import socketserver
import sys
import threading
import time

HTTP_TOKEN = os.environ.get("OAIY_PLUGIN_HTTP_TOKEN", "")
PLUGIN_ID = os.environ.get("OAIY_PLUGIN_ID", "template-llm")
MODEL_ID = "template-echo-llm"

STATE = {
    "loaded": True,
    "unload_count": 0,
    "requests": 0,
}


def generate_tokens(prompt: str):
    """Replace this function with your real LLM inference engine."""
    reply = f"[template-llm] You said: {prompt.strip()}"
    for word in reply.split(" "):
        yield word + " "
        time.sleep(0.02)


def text_of(content) -> str:
    """The text of a message, sent as a string or in parts (`[{"type": "text", "text": ...}]`)."""
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content if isinstance(content, str) else ""


class ReusableThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PluginHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        sys.stderr.write(f"[{PLUGIN_ID}] {format % args}\n")
        sys.stderr.flush()

    def _authorized(self) -> bool:
        if not HTTP_TOKEN:
            return True
        return self.headers.get("Authorization") == f"Bearer {HTTP_TOKEN}"

    def _send_json(self, status: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        """The request's JSON object, or None where it is not one (the caller has been told)."""
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._send_json(400, {"error": {"message": "the request body is not a JSON object", "type": "invalid_request_error"}})
            return None
        return body

    def _send_events(self, frames):
        """Server-sent events, each sent as it is made. No length is known, so the connection closes after them."""
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for frame in frames:
                self.wfile.write(f"data: {frame if isinstance(frame, str) else json.dumps(frame)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except ConnectionError:
            self.log_message("the caller went away: the rest is not made")

    def do_GET(self):
        if not self._authorized():
            return self._send_json(401, {"error": "unauthorized"})
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._send_json(200, {"status": "ok", "loaded": STATE["loaded"]})
        if path == "/v1/models":
            return self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "type": "llm",
                    "owned_by": f"plugin:{PLUGIN_ID}",
                    "loaded": STATE["loaded"],
                }],
            })
        if path == "/ext/template-llm/ping":
            return self._send_json(200, {
                "ok": True,
                "plugin": PLUGIN_ID,
                "model": MODEL_ID,
                "requests": STATE["requests"],
                "unload_count": STATE["unload_count"],
            })
        if path == "/ext/template-llm/stream":
            def ticks():
                for i in range(1, 4):
                    yield {"tick": i, "plugin": PLUGIN_ID}
                    time.sleep(0.05)

            return self._send_events(ticks())
        self._send_json(404, {"error": f"unknown path {path}"})

    def do_POST(self):
        if not self._authorized():
            return self._send_json(401, {"error": "unauthorized"})
        path = self.path.split("?", 1)[0]
        if path == "/internal/unload":
            STATE["loaded"] = False
            STATE["unload_count"] += 1
            return self._send_json(200, {"ok": True, "unloaded": True, "unload_count": STATE["unload_count"]})

        if path == "/v1/chat/completions":
            body = self._read_json()
            if body is None:
                return
            STATE["loaded"] = True
            STATE["requests"] += 1
            messages = body.get("messages") or []
            user_text = ""
            for m in reversed(messages):
                if isinstance(m, dict) and m.get("role") == "user":
                    user_text = text_of(m.get("content"))
                    break
            stream = bool(body.get("stream", False))
            req_id = f"chatcmpl-plg-{int(time.time() * 1000)}"
            created = int(time.time())

            if stream:
                def frames():
                    head = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID}
                    for tok in generate_tokens(user_text):
                        yield {**head, "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]}
                    yield {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    yield "[DONE]"

                return self._send_events(frames())

            full_text = "".join(generate_tokens(user_text)).strip()
            return self._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop",
                }],
            })

        if path == "/v1/completions":
            body = self._read_json()
            if body is None:
                return
            STATE["loaded"] = True
            STATE["requests"] += 1
            prompt = str(body.get("prompt", ""))
            head = {
                "id": f"cmpl-plg-{int(time.time() * 1000)}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": MODEL_ID,
            }
            if body.get("stream", False):
                def frames():
                    for tok in generate_tokens(prompt):
                        yield {**head, "choices": [{"index": 0, "text": tok, "finish_reason": None}]}
                    yield {**head, "choices": [{"index": 0, "text": "", "finish_reason": "stop"}]}
                    yield "[DONE]"

                return self._send_events(frames())

            full_text = "".join(generate_tokens(prompt)).strip()
            return self._send_json(200, {**head, "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}]})

        self._send_json(404, {"error": f"unknown path {path}"})


def main():
    server = ReusableThreadingServer(("127.0.0.1", 0), PluginHandler)
    port = server.server_address[1]
    addr = f"127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        msg_id = msg.get("id")
        if method == "plugin.init":
            reply = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": 1,
                    "httpEndpoint": {"addr": addr},
                    "models": [{
                        "id": MODEL_ID,
                        "type": "llm",
                        "owned_by": f"plugin:{PLUGIN_ID}",
                        "loaded": True,
                    }],
                },
            }
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
        elif method == "plugin.health":
            reply = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"status": "ok"},
            }
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
        elif method == "plugin.shutdown":
            server.shutdown()
            return
        elif method and msg_id is not None:
            # A request this plugin does not know: said so, or OAIY waits for an answer until it gives up.
            reply = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"unknown method {method}"},
            }
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()

    server.shutdown()


if __name__ == "__main__":
    main()
