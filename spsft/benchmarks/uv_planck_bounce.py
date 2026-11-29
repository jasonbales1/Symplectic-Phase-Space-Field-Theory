"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.uv_planck_bounce`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.uv_planck_bounce import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.uv_planck_bounce", run_name="__main__")
