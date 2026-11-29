"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.bns_finite_temp_hyperon_hybrid_gw151226`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.bns_finite_temp_hyperon_hybrid_gw151226 import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.bns_finite_temp_hyperon_hybrid_gw151226", run_name="__main__")
