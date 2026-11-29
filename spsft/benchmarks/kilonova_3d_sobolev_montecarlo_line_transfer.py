"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.kilonova_3d_sobolev_montecarlo_line_transfer`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.kilonova_3d_sobolev_montecarlo_line_transfer import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.kilonova_3d_sobolev_montecarlo_line_transfer", run_name="__main__")
