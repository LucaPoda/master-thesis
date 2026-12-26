#!/usr/bin/env python3
"""Launcher script for the unified Semantic States v3 headless CLI."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from v3.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
