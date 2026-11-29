"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cmb_pr4_act_dr6_wavefront_holonomy`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cmb_pr4_act_dr6_wavefront_holonomy import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cmb_pr4_act_dr6_wavefront_holonomy", run_name="__main__")
