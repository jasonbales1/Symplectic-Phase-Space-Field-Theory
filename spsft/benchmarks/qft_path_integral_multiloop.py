"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.qft_path_integral_multiloop`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.qft_path_integral_multiloop import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.qft_path_integral_multiloop", run_name="__main__")
