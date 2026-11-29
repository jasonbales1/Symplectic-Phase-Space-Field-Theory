"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_nonlinear_throat_bvp_and_lvk_hierarchy`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_nonlinear_throat_bvp_and_lvk_hierarchy import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_nonlinear_throat_bvp_and_lvk_hierarchy", run_name="__main__")
