"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529 import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529", run_name="__main__")
