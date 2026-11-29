"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_bullet_cluster_256cubed_covariant_pm_hydro`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_bullet_cluster_256cubed_covariant_pm_hydro import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_bullet_cluster_256cubed_covariant_pm_hydro", run_name="__main__")
