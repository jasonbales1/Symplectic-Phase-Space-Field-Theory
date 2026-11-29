"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_nonlocal_overshoot_tachocline_surface_bison`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_nonlocal_overshoot_tachocline_surface_bison import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_nonlocal_overshoot_tachocline_surface_bison", run_name="__main__")
