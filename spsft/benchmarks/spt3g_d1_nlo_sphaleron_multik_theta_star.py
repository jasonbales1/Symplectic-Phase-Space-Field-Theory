"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spt3g_d1_nlo_sphaleron_multik_theta_star`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spt3g_d1_nlo_sphaleron_multik_theta_star import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spt3g_d1_nlo_sphaleron_multik_theta_star", run_name="__main__")
