"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.higher_dimensional_expansions`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.higher_dimensional_expansions import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.higher_dimensional_expansions", run_name="__main__")
