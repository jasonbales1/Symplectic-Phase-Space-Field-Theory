"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.zero_dm_cosmological_zoom_disk_galaxy_formation_jwst`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.zero_dm_cosmological_zoom_disk_galaxy_formation_jwst import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.zero_dm_cosmological_zoom_disk_galaxy_formation_jwst", run_name="__main__")
