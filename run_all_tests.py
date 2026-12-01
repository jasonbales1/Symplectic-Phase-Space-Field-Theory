"""
SPSFT v1.0.0 — Repository CLI Shim (`python -B run_all_tests.py`)
=================================================================
Delegates directly to `spsft.selftest:main`, which serves as the packaged
`spsft-run-all` console entry point in both editable and non-editable installs.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spsft.selftest import build_arg_parser, main

__all__ = ["build_arg_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
