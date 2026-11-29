"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.galaxy_rotation`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.galaxy_rotation import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.galaxy_rotation", run_name="__main__")
