"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step23_hfb_spin_orbit_gammaz_dwba_pves`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step23_hfb_spin_orbit_gammaz_dwba_pves import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step23_hfb_spin_orbit_gammaz_dwba_pves", run_name="__main__")
