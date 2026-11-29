"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.ab_initio_rprocess_kilonova_network`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.ab_initio_rprocess_kilonova_network import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.ab_initio_rprocess_kilonova_network", run_name="__main__")
