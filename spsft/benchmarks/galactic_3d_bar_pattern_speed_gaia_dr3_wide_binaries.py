"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries", run_name="__main__")
