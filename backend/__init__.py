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

# NIEUZYWANE: stan dla ensure_server_running (zakomentowane nizej)
# _server_thread: threading.Thread | None = None


def run_server(
    host: str = "127.0.0.1",
    port: int | None = None,
    reload: bool = True,
) -> None:
    """
    Uruchom serwer API (blokujące).
    Używane przy: python -m backend
    """
    import uvicorn

    port = port or int(os.getenv("PORT", 8000))
    uvicorn.run(
        "backend.api:app",
        host=host,
        port=port,
        reload=reload,
    )


# NIEUZYWANE: wywolywane tylko z _auto_start_if_requested (tez nieuzywanej)
# def ensure_server_running(
#     host: str = "0.0.0.0",
#     port: int | None = None,
# ) -> None:
#     """
#     Uruchom serwer API w tle, jeśli jeszcze nie działa.
#     Wywołaj gdy potrzebna jest jakakolwiek funkcja backendu (np. żądania z frontendu).
#     """
#     global _server_thread
#     if _server_thread is not None and _server_thread.is_alive():
#         return
#     port = port or int(os.getenv("PORT", 8000))
#
#     def _run() -> None:
#         import uvicorn
#         uvicorn.run(
#             "backend.api:app",
#             host=host,
#             port=port,
#             reload=False,
#         )
#
#     _server_thread = threading.Thread(target=_run, daemon=True)
#     _server_thread.start()
#     time.sleep(1)  # chwila na podniesienie serwera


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
        python -m backend  # tylko backend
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


# NIEUZYWANE: zdefiniowane, ale nigdy nie wywolywane - autostart nigdy nie dzialal
# def _auto_start_if_requested() -> None:
#     if os.getenv("BACKEND_AUTO_START", "1").lower() in ("1", "true", "yes"):
#         ensure_server_running()