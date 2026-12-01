"""EleSpotter backend (API for the frontend). Run: run_server() / run_full_stack() / uvicorn backend.api:app."""

import os
import threading
import time
import subprocess

from backend.api import app

__all__ = ["app", "run_server", "run_full_stack"]


def run_server(
    host: str = "127.0.0.1",
    port: int | None = None,
    reload: bool = True,
) -> None:
    """API server (blocking)."""
    import uvicorn

    port = port or int(os.getenv("PORT", 8000))
    uvicorn.run(
        "backend.api:app",
        host=host,
        port=port,
        reload=reload,
    )


def run_full_stack(
    backend_host: str = "127.0.0.1",
    backend_port: int | None = None,
    frontend_device: str | None = None,
) -> None:
    """Backend (uvicorn, thread) + Flutter frontend: python -c "from backend import run_full_stack; run_full_stack()"."""

    def _run_backend() -> None:
        # no reload in a thread
        run_server(host=backend_host, port=backend_port, reload=False)

    t = threading.Thread(target=_run_backend, daemon=True)
    t.start()

    time.sleep(1.0)  # let the server start (no /health polling)

    project_root = os.path.dirname(os.path.dirname(__file__))
    frontend_dir = os.path.join(project_root, "frontend")

    cmd = ["flutter", "run"]
    if frontend_device:
        cmd.extend(["-d", frontend_device])

    # blocks until the frontend exits
    subprocess.run(cmd, cwd=frontend_dir, check=False)
