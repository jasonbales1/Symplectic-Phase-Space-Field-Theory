"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step13_cm_cottingham_aqcm_hfb`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step13_cm_cottingham_aqcm_hfb import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step13_cm_cottingham_aqcm_hfb", run_name="__main__")
