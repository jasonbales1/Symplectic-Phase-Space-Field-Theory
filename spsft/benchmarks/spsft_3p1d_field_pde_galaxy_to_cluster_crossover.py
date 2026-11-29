"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_3p1d_field_pde_galaxy_to_cluster_crossover`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_3p1d_field_pde_galaxy_to_cluster_crossover import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_3p1d_field_pde_galaxy_to_cluster_crossover", run_name="__main__")
