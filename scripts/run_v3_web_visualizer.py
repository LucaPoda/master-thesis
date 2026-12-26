#!/usr/bin/env python3
"""Launch the Semantic States v3 Interactive Real-Time Web Control Panel (ROS-ready)."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="Semantic States v3 Interactive Web Visualizer")
    parser.add_argument("--host", default="127.0.0.1", help="Host di bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Porta HTTP/WS (default: 8080)")
    parser.add_argument("--open", action="store_true", help="Apri automaticamente nel browser")
    args = parser.parse_args()

    import uvicorn

    from v3.web import create_app

    app = create_app()
    url = f"http://{args.host}:{args.port}"
    ws_url = f"ws://{args.host}:{args.port}/ws"
    print("=" * 68)
    print(" Semantic States v3.1 — Interactive Control Panel (ROS-Ready)")
    print(f" Dashboard URL : {url}")
    print(f" WebSocket Stream: {ws_url}")
    print("=" * 68)

    if args.open:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
