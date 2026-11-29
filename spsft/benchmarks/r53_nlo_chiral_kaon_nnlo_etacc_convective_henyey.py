"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey", run_name="__main__")
