"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.hypernuclear_rpa_core_polarization_rearrangement`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.hypernuclear_rpa_core_polarization_rearrangement import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.hypernuclear_rpa_core_polarization_rearrangement", run_name="__main__")
