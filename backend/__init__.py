"""
EleSpotter backend package.
Odpala API i zarządza żądaniami z frontendu.
Serwer uruchamia run_server() / run_full_stack() albo bezpośrednio uvicorn backend.api:app.
"""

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
    """
    Uruchom serwer API (blokujące).
    """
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
    """
    Uruchom jednocześnie:
    - backend (FastAPI/uvicorn)
    - frontend (Flutter) w katalogu `frontend/`

    Użycie:
        python -c "from backend import run_full_stack; run_full_stack()"
    """

    # 1) Start backend w tle
    def _run_backend() -> None:
        # bez reload – w wątku
        run_server(host=backend_host, port=backend_port, reload=False)

    t = threading.Thread(target=_run_backend, daemon=True)
    t.start()

    # chwila na podniesienie serwera (prosto, bez pingowania /health)
    time.sleep(1.0)

    # 2) Start frontendu (Flutter)
    project_root = os.path.dirname(os.path.dirname(__file__))
    frontend_dir = os.path.join(project_root, "frontend")

    cmd = ["flutter", "run"]
    if frontend_device:
        cmd.extend(["-d", frontend_device])

    # Ten call jest blokujący – kończy się razem z frontendem
    subprocess.run(cmd, cwd=frontend_dir, check=False)
