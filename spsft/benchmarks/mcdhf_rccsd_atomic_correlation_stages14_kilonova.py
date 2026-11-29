"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.mcdhf_rccsd_atomic_correlation_stages14_kilonova`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.mcdhf_rccsd_atomic_correlation_stages14_kilonova import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.mcdhf_rccsd_atomic_correlation_stages14_kilonova", run_name="__main__")
