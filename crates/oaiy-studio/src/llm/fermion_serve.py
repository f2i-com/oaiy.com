"""OAIY Studio's embedded, stdlib-only launcher for Fermion Neutrino-2.

Executed with isolated Python (-I), outside the model folder. On the first
load only, install the runtime in a private venv. Model downloads belong to
Studio. Serving itself works offline, including on a machine without pip.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace


# Pin both the input format and the optional speculative head. This also
# protects local imports that have not been through Studio's downloader.
NVIDIA = ("neutrino-2-server.weights", "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be",
          "neutrino-2-draft-server.weights", "944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718")
APPLE = ("neutrino-2-mac.weights", "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
         "neutrino-2-draft-mac-v4.weights", "3e9c7f4fd60bd39d76e811ddfdb32371c8b693ee0a0947aad8f2c3b00f40ac69")
MAC = sys.platform == "darwin" and platform.machine() == "arm64"
INSTALLER = None


def lifeline():
    # Windows venv redirectors can outlive Studio's Child handle. The real
    # model process watches the very same pipe, including during GPU loading.
    try:
        if os.name == "nt":
            # Blocking on read here can deadlock Windows DLL initialization
            # (including NumPy) while it inspects the standard handles.
            import _winapi
            import msvcrt
            handle = msvcrt.get_osfhandle(0)
            while True:
                _winapi.PeekNamedPipe(handle, 0)
                time.sleep(0.05)
        else:
            while os.read(0, 1):
                pass
    except OSError:
        pass  # broken pipe on Windows
    if INSTALLER is not None:
        try:
            INSTALLER.terminate()
        except OSError:
            pass
    os._exit(0)


def verify(path, sha, cache):
    # Memoize a successful digest only in the user's own cache. Never accept
    # a sidecar supplied with the model. File replacement or edits invalidate it.
    def identity():
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    before = identity()
    stamp = hashlib.sha256(repr((sha, str(path.resolve()), before)).encode()).hexdigest()
    receipt = cache / (sha + ".verified")
    if before[1] and receipt.is_file() and receipt.read_bytes() == stamp.encode():
        return
    print(f"Neutrino-2: verifying {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(4 << 20):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise SystemExit(f"Neutrino-2: SHA-256 mismatch for {path.name}. Download a fresh copy in Engines.")
    if identity() != before:
        raise SystemExit(f"Neutrino-2: {path.name} changed while being verified. Try again.")
    receipt.write_bytes(stamp.encode())


def run_install(*cmd):
    global INSTALLER
    # Keep pip and any installer out of Studio's stdin lifeline and away
    # from the random key, which was popped from the environment at startup.
    INSTALLER = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    status = INSTALLER.wait()
    INSTALLER = None
    if status:
        raise SystemExit("Neutrino-2 runtime setup failed. Check the installation log, disk space and internet connection, then retry.")


def install(home, version, use_uv, key):
    root = home / ("runtime-" + version)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
    root.mkdir(exist_ok=True, mode=0o700)
    # A lock released even on process death. A cancelled install can resume.
    lock = (home / ".install.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another OAIY is installing the Neutrino-2 runtime. Wait for it and try again.")
    print(f"Neutrino-2: setting up Fermion {version} in its own environment. The first download can take several minutes.")
    if use_uv:
        uv = os.environ["OAIY_FERMION_UV"]
        if not python.is_file():
            run_install(uv, "venv", "--no-config", "--allow-existing", "--python", sys.executable, root)
        pip = [uv, "pip", "install", "--no-config", "--python", python]
    else:
        run_install(sys.executable, "-I", "-m", "venv", root)
        pip = [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input", "install"]
    os.environ["PIP_CONFIG_FILE"] = os.devnull
    pip += ["--only-binary", ":all:"]
    pypi = "https://pypi.org/simple"
    torch = "torch==2.11.0" + ("" if MAC else "+cu128")
    run_install(*pip, "--index-url", pypi if MAC else "https://download.pytorch.org/whl/cu128", torch)
    run_install(*pip, "--index-url", pypi, torch, "fermion-research==" + version)
    (root / ".ready").write_text(version)
    lock.close()
    # Relaunch this exact embedded script with the new interpreter.
    argv = [str(python), "-I", "-u", "-X", "utf8", "-c", sys.orig_argv[sys.orig_argv.index("-c") + 1], "serve", *sys.argv[2:]]
    env = dict(os.environ, OAIY_LLM_API_KEY=key)
    if os.name != "nt":
        os.execve(python, argv, env)
    # Windows cannot exec in place. Give the child its own lifeline,
    # closed automatically if this process ends.
    raise SystemExit(subprocess.call(argv, stdin=subprocess.PIPE, env=env))


def private_server(base, runtime, port, private, started):
    """Restrict the pinned SDK's HTTP server to Studio's local transport.
    The SDK still handles the model, tool calls, sampling, SSE and errors.
    """
    slot = threading.Lock()

    class PrivateServer(base):
        def __init__(self, address, handler):
            if address != ("127.0.0.1", port):
                raise SystemExit("Refusing a non-local Fermion endpoint.")

            class Handler(handler):
                def _cors(self):
                    pass

                def do_HEAD(self):
                    self.send_error(404)

                do_OPTIONS = do_HEAD

                def do_GET(self):
                    if self.path not in ("/health", "/v1/models"):
                        return self.send_error(404)
                    if self.path != "/health" and not self._check_auth():
                        return
                    return super().do_GET()

                def _json(self, code, obj):
                    # Fermion normally includes local paths in the public health reply.
                    if self.path == "/health":
                        obj = {"status": "ok" if code == 200 else "unhealthy"}
                    super()._json(code, obj)

                def do_POST(self):
                    if self.path not in ("/v1/chat/completions", "/v1/completions"):
                        return self.send_error(404)
                    if not self._check_auth():
                        self.close_connection = True
                        return
                    forget = private or self.headers.get("X-OAIY-Incognito") == "1"
                    # One conversation at a time. A following request cannot
                    # observe a private prefix while the previous one clears it.
                    with slot:
                        try:
                            super().do_POST()
                        finally:
                            if forget:
                                runtime.reset_cache(clear_sys_snap=True)

            super().__init__(address, Handler)

        def server_bind(self):
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.allow_reuse_address = False
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

        def server_activate(self):
            super().server_activate()
            # Studio waits for this exact line before sending credentials. It
            # must only appear once our own server has bound and is listening.
            print("Neutrino-2 runs on " + ("Apple Metal" if MAC else "NVIDIA CUDA"))
            print(f"Neutrino-2 loaded in {time.monotonic()-started:.1f}s ({runtime.max_seq} token context)")
            print(f"serving neutrino-2 at http://127.0.0.1:{port}/v1")

    return PrivateServer


def serve(model, draft, port, context, private, key, started):
    os.environ.update(
        FERMION_HOME=str(Path.cwd() / "engine"), FERMION_MODEL_DIR=str(model.parent),
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
        COLLIDER_NO_PREFIX_CACHE="1", FERMION_NO_PREFIX_AUTOWARM="1", FERMION_NO_REQUEST_LOG="1",
    )
    from fermion._neutrino2 import server
    original = server.serve_forever

    def serve_local(runtime, **kwargs):
        server.ThreadingHTTPServer = private_server(server.ThreadingHTTPServer, runtime, port, private, started)
        kwargs["write_pid_files"] = False
        return original(runtime, **kwargs)

    server.serve_forever = serve_local
    print("Neutrino-2: loading weights" + (" with speculative decoding" if draft else ""))
    server.serve_cli(SimpleNamespace(model=str(model), host="127.0.0.1", port=port, api_key=key,
                                     ctx=str(context), kv="auto", effort="low", parallel=1,
                                     no_spec=draft is None, spec=str(draft) if draft else None))


def main():
    started = time.monotonic()
    key = os.environ.pop("OAIY_LLM_API_KEY", "")
    if not key:
        raise SystemExit("Neutrino-2 requires the Studio access key.")
    threading.Thread(target=lifeline, daemon=True).start()
    _, mode, version, path, port, ctx, private = sys.argv
    home = Path.cwd()
    if not (3, 10) <= sys.version_info[:2] <= (3, 14):
        raise SystemExit("Neutrino-2 requires Python 3.10 to 3.14. Install the Python runtime in OAIY's Services.")
    if not MAC and (sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("amd64", "x86_64")):
        raise SystemExit("Neutrino-2 needs Apple silicon or NVIDIA on Windows or Linux x64.")
    model = Path(path)
    name, sha, draft_name, draft_sha = APPLE if MAC else NVIDIA
    if model.name != name:
        raise SystemExit(f"Neutrino-2 on this computer needs {name}.")
    if mode != "serve":
        install(home, version, mode == "uv", key)
    try:
        ready = importlib.metadata.version("fermion-research") == version
    except importlib.metadata.PackageNotFoundError:
        ready = False
    if not ready:
        raise SystemExit(f"Neutrino-2 needs fermion-research=={version}. Set OAIY_FERMION_PYTHON to a prepared Python interpreter.")
    verify(model, sha, home)
    draft = model.with_name(draft_name)
    if os.environ.get("OAIY_FERMION_DRAFT") != "off" and draft.is_file():
        verify(draft, draft_sha, home)
    else:
        draft = None
    serve(model, draft, int(port), int(ctx), private == "1", key, started)


if __name__ == "__main__":
    main()
