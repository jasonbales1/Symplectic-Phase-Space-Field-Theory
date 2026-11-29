"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.subatomic_hierarchy`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.subatomic_hierarchy import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.subatomic_hierarchy", run_name="__main__")
