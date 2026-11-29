"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step18_srg_3nf_aqcm_bbn`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step18_srg_3nf_aqcm_bbn import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step18_srg_3nf_aqcm_bbn", run_name="__main__")
