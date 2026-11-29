"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_2d_plume_superadiabatic_dynamic_screening_cno`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_2d_plume_superadiabatic_dynamic_screening_cno import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_2d_plume_superadiabatic_dynamic_screening_cno", run_name="__main__")
