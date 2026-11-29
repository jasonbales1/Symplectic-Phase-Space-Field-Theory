"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.fem_3d_nonspherical`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.fem_3d_nonspherical import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.fem_3d_nonspherical", run_name="__main__")
