"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.solar_nongray_surface_nonadiabatic_cno_neutrinos`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.solar_nongray_surface_nonadiabatic_cno_neutrinos import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.solar_nongray_surface_nonadiabatic_cno_neutrinos", run_name="__main__")
