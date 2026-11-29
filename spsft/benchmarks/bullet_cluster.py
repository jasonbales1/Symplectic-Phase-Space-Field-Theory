"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.bullet_cluster`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.bullet_cluster import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.bullet_cluster", run_name="__main__")
