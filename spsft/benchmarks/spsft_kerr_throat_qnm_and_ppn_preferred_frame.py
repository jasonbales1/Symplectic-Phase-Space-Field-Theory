"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_kerr_throat_qnm_and_ppn_preferred_frame`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_kerr_throat_qnm_and_ppn_preferred_frame import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_kerr_throat_qnm_and_ppn_preferred_frame", run_name="__main__")
