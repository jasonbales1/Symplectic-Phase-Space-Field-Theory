"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.multigroup_sobolev_kilonova_transfer`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.multigroup_sobolev_kilonova_transfer import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.multigroup_sobolev_kilonova_transfer", run_name="__main__")
