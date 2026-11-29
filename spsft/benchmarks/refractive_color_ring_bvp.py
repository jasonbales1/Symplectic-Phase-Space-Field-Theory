"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.refractive_color_ring_bvp`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.refractive_color_ring_bvp import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.refractive_color_ring_bvp", run_name="__main__")
