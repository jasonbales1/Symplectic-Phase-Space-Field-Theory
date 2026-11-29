"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.wave_overlap_2d`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.wave_overlap_2d import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.wave_overlap_2d", run_name="__main__")
