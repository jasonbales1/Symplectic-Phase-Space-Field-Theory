"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.nonlinear_cmb_lensing_patchy_ksz_sky_injection_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.nonlinear_cmb_lensing_patchy_ksz_sky_injection_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.nonlinear_cmb_lensing_patchy_ksz_sky_injection_audit", run_name="__main__")
