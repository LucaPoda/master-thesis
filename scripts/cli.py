#!/usr/bin/env python3
"""Thin CLI launcher for Semantic States v4."""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from semantic_states.cli.app import main

if __name__ == "__main__":
    raise SystemExit(main())
