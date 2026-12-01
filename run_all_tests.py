"""
SPSFT v1.0.0 — Packaged Verification & Live Benchmark Runner (`spsft-run-all`)
=============================================================================
Provides the `spsft-run-all` CLI entry point declared in `pyproject.toml`:
  - `spsft-run-all --help`    : Display CLI options and active corpus summary.
  - `spsft-run-all`           : Run the full automated unit, live-solver, AST,
                                LaTeX (74 manuscripts), and Lean 4 (60 theorems +
                                8 lemmas = 68 declarations) verification suite.
  - `spsft-run-all --live`    : Force `SPSFT_RUN_ALL_LIVE=1` live recomputation
                                across all benchmark gates without cached JSONs.
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spsft-run-all",
        description=(
            "Run the SPSFT v1.0.0 automated verification suite "
            "(99 active benchmark modules, 74 LaTeX manuscripts, 68 Lean 4 declarations)."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Force live numerical execution (SPSFT_RUN_ALL_LIVE=1) instead of cached archives for long multi-grid suites.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=True,
        help="Run unittest discovery with verbose per-test output (default: True).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Run unittest discovery with concise output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.live:
        os.environ["SPSFT_RUN_ALL_LIVE"] = "1"

    tests_dir = REPO_ROOT / "tests"
    if not tests_dir.exists():
        print(f"ERROR: tests directory not found at {tests_dir}", file=sys.stderr)
        return 2

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    verbosity = 1 if args.quiet else 2
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
