#!/usr/bin/env python3
"""Regenerate grouped PNG figures and docs/04_thesis_report/v3_baseline/report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from v3.reporting import build_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build grouped Markdown report for Semantic States v3")
    parser.add_argument("--group", type=str, default="all")
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--report-dir", type=str, default=None)
    args = parser.parse_args()
    out = build_report(
        group=args.group,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        report_dir=Path(args.report_dir) if args.report_dir else None,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
