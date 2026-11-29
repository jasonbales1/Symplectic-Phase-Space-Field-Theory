"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.chiral_su3_ynn_3bf_hypernuclei_bns_fmr`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.chiral_su3_ynn_3bf_hypernuclei_bns_fmr import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.chiral_su3_ynn_3bf_hypernuclei_bns_fmr", run_name="__main__")
