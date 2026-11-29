"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step24_actinide_superheavy_deformed_dirac_hfb_fission`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step24_actinide_superheavy_deformed_dirac_hfb_fission import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step24_actinide_superheavy_deformed_dirac_hfb_fission", run_name="__main__")
