"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_lsj_fano_opacity_mb22_helioseismology`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_lsj_fano_opacity_mb22_helioseismology import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_lsj_fano_opacity_mb22_helioseismology", run_name="__main__")
