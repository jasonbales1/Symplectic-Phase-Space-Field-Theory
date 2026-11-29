"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cosmology`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cosmology import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cosmology", run_name="__main__")
