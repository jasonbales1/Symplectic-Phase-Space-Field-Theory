"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.coupled_pion_loop_bse_3body_faddeev_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.coupled_pion_loop_bse_3body_faddeev_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.coupled_pion_loop_bse_3body_faddeev_closure", run_name="__main__")
