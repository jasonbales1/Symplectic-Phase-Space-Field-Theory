"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cross_scale_spsft_unification`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cross_scale_cufd_unification import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cross_scale_cufd_unification", run_name="__main__")
