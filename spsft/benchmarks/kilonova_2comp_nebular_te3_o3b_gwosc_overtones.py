"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.kilonova_2comp_nebular_te3_o3b_gwosc_overtones`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.kilonova_2comp_nebular_te3_o3b_gwosc_overtones import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.kilonova_2comp_nebular_te3_o3b_gwosc_overtones", run_name="__main__")
