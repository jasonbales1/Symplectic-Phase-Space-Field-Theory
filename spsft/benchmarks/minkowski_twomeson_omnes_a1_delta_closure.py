"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.minkowski_twomeson_omnes_a1_delta_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.minkowski_twomeson_omnes_a1_delta_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.minkowski_twomeson_omnes_a1_delta_closure", run_name="__main__")
