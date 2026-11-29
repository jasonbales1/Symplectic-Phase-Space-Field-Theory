"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.quantum_lab`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.quantum_lab import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.quantum_lab", run_name="__main__")
