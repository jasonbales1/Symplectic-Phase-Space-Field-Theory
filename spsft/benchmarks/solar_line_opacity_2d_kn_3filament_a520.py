"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_line_opacity_2d_kn_3filament_a520`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_line_opacity_2d_kn_3filament_a520 import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_line_opacity_2d_kn_3filament_a520", run_name="__main__")
