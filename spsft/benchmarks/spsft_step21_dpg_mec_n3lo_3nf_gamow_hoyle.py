"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle", run_name="__main__")
