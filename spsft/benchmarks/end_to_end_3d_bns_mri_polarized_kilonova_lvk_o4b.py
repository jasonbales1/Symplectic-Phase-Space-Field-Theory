"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.end_to_end_3d_bns_mri_polarized_kilonova_lvk_o4b`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.end_to_end_3d_bns_mri_polarized_kilonova_lvk_o4b import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.end_to_end_3d_bns_mri_polarized_kilonova_lvk_o4b", run_name="__main__")
