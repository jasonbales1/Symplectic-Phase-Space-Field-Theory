"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_system`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_system import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_system", run_name="__main__")
