"""Standalone verifier for SPSFT Nonlinear Cauchy Symmetric-Hyperbolicity & Throat-Coalescence Benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.spsft_nonlinear_cauchy_symmetric_hyperbolicity import main

if __name__ == "__main__":
    main()
