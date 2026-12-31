#!/usr/bin/env python3
"""Launch the Semantic States v4 FastAPI Web UI."""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import uvicorn

from semantic_states.core.config import load_config
from semantic_states.web.server import create_app


def main() -> None:
    cfg = load_config()
    uvicorn.run(create_app(), host=cfg.web.host, port=cfg.web.port, log_level="info")


if __name__ == "__main__":
    main()
