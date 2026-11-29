"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cmb_fokker_planck_lyalpha_raman_tightcoupling_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cmb_fokker_planck_lyalpha_raman_tightcoupling_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cmb_fokker_planck_lyalpha_raman_tightcoupling_audit", run_name="__main__")
