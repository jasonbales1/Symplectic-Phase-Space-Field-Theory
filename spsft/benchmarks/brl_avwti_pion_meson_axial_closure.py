"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.brl_avwti_pion_meson_axial_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.brl_avwti_pion_meson_axial_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.brl_avwti_pion_meson_axial_closure", run_name="__main__")
