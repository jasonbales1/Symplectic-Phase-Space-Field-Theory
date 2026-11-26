"""Standalone verifier for SPSFT Covariant 3+1D Dust-to-QUMOND & Inhomogeneous Stability Benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.spsft_covariant_3p1d_dust_to_qumond_stability import main

if __name__ == "__main__":
    main()
