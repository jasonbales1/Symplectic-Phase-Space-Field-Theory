"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step22_axial_2b_gt_dwba_crex_prex2`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step22_axial_2b_gt_dwba_crex_prex2 import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step22_axial_2b_gt_dwba_crex_prex2", run_name="__main__")
