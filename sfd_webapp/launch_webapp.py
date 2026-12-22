"""Independent 1-click launcher for the SFD Orbit Planner Web Edition."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
os.chdir(BASE_DIR)


def _is_sfd_healthy(port: int, timeout: float = 0.6) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8", "ignore"))
            return data.get("status") == "ok"
    except Exception:
        return False


def _pick_free_port(start: int = 8000, end: int = 8020) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def _open_when_ready(port: int, open_browser: bool) -> None:
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if _is_sfd_healthy(port, timeout=0.5):
            if open_browser:
                webbrowser.open(url)
            return
        time.sleep(0.15)


def main() -> int:
    open_browser = "--no-browser" not in sys.argv

    # Reuse already-running SFD instance if present on default port
    if _is_sfd_healthy(8000, timeout=0.5):
        url = "http://127.0.0.1:8000"
        print(f"SFD Orbit Planner Web Edition is already running at {url}")
        if open_browser:
            webbrowser.open(url)
        return 0

    port = _pick_free_port(8000, 8020)
    url = f"http://127.0.0.1:{port}"

    print("=" * 64)
    print("  SFD Orbit Planner — Web Edition")
    print(f"  Running at: {url}")
    print("  Close this window to stop the app.")
    print("=" * 64)

    import uvicorn

    watcher = threading.Thread(
        target=_open_when_ready,
        args=(port, open_browser),
        daemon=True,
    )
    watcher.start()

    config = uvicorn.Config(
        "server:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
