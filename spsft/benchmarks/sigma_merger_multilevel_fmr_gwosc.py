"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.sigma_merger_multilevel_fmr_gwosc`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.sigma_merger_multilevel_fmr_gwosc import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.sigma_merger_multilevel_fmr_gwosc", run_name="__main__")
