"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.nonperturbative_qcd_dse_wilson`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.nonperturbative_qcd_dse_wilson import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.nonperturbative_qcd_dse_wilson", run_name="__main__")
