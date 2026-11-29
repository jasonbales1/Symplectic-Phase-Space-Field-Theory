"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step20_quark_cd_ce_rgm_fy4b_bbn`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step20_quark_cd_ce_rgm_fy4b_bbn import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step20_quark_cd_ce_rgm_fy4b_bbn", run_name="__main__")
