"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cosmic_web_128_weno5_reionization`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cosmic_web_128_weno5_reionization import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cosmic_web_128_weno5_reionization", run_name="__main__")
