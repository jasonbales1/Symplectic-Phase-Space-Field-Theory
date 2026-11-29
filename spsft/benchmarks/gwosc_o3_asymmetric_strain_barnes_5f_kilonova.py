"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.gwosc_o3_asymmetric_strain_barnes_5f_kilonova`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.gwosc_o3_asymmetric_strain_barnes_5f_kilonova import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.gwosc_o3_asymmetric_strain_barnes_5f_kilonova", run_name="__main__")
