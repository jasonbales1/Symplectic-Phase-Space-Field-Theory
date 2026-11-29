"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.live_3d_nbody_bar_buckling_gaia_triple_forward`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.live_3d_nbody_bar_buckling_gaia_triple_forward import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.live_3d_nbody_bar_buckling_gaia_triple_forward", run_name="__main__")
