"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde", run_name="__main__")
