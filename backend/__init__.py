"""EleSpotter backend (API for the frontend). Run: run_server() / run_full_stack() / uvicorn backend.api:app."""

import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

from backend.api import app

__all__ = ["app", "run_server", "run_full_stack"]

DEFAULT_PORT = 8000
HEALTH_TIMEOUT_S = 30.0


def _port(port: int | None) -> int:
    return port or int(os.getenv("PORT", DEFAULT_PORT))


def run_server(
    host: str = "127.0.0.1",
    port: int | None = None,
    reload: bool = True,
) -> None:
    """API server (blocking)."""
    import uvicorn

    uvicorn.run(
        "backend.api:app",
        host=host,
        port=_port(port),
        reload=reload,
    )


def _wait_for_health(url: str, server: threading.Thread, timeout_s: float = HEALTH_TIMEOUT_S) -> None:
    """Poll GET /health until it answers 200; fail early if the server thread has already died."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not server.is_alive():  # e.g. the port is taken: uvicorn logs the error and its thread ends
            raise RuntimeError("Backend server stopped during startup, see the log above.")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass  # not listening yet
        time.sleep(0.2)
    raise RuntimeError(f"Backend did not answer {url} within {timeout_s:.0f} s.")


def run_full_stack(
    backend_host: str = "127.0.0.1",
    backend_port: int | None = None,
    frontend_device: str | None = None,
) -> None:
    """Backend (uvicorn, thread) + Flutter frontend: python -c "from backend import run_full_stack; run_full_stack()"."""
    port = _port(backend_port)

    def _run_backend() -> None:
        # no reload in a thread
        run_server(host=backend_host, port=port, reload=False)

    t = threading.Thread(target=_run_backend, daemon=True)
    t.start()

    # 0.0.0.0 means "all interfaces"; it is not an address to connect to
    health_host = "127.0.0.1" if backend_host in ("0.0.0.0", "") else backend_host
    _wait_for_health(f"http://{health_host}:{port}/health", t)

    project_root = os.path.dirname(os.path.dirname(__file__))
    frontend_dir = os.path.join(project_root, "frontend")

    # On Windows flutter is flutter.bat, which subprocess does not find by bare name;
    # shutil.which searches PATH with PATHEXT like a shell does.
    flutter = shutil.which("flutter")
    if flutter is None:
        raise RuntimeError("flutter not found on PATH.")
    cmd = [flutter, "run"]
    if frontend_device:
        cmd.extend(["-d", frontend_device])

    # blocks until the frontend exits
    subprocess.run(cmd, cwd=frontend_dir, check=False)
