"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.brl_64comp_faddeev_qcd`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.brl_64comp_faddeev_qcd import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.brl_64comp_faddeev_qcd", run_name="__main__")
