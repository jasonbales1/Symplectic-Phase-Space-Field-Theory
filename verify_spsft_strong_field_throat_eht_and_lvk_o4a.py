"""Standalone verifier for SPSFT Strong-Field Throat, EHT Freeze-Out & LVK O4a Benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a import main

if __name__ == "__main__":
    main()
