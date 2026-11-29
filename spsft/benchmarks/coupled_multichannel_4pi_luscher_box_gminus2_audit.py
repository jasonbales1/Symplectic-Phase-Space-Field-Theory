"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.coupled_multichannel_4pi_luscher_box_gminus2_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.coupled_multichannel_4pi_luscher_box_gminus2_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.coupled_multichannel_4pi_luscher_box_gminus2_audit", run_name="__main__")
