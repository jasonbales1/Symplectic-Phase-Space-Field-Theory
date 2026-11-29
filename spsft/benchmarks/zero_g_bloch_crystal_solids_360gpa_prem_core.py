"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.zero_g_bloch_crystal_solids_360gpa_prem_core`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.zero_g_bloch_crystal_solids_360gpa_prem_core import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.zero_g_bloch_crystal_solids_360gpa_prem_core", run_name="__main__")
