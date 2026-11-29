"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.zero_dm_full_volume_hydro_gsmf_euclid_shear_lyalpha`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.zero_dm_full_volume_hydro_gsmf_euclid_shear_lyalpha import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.zero_dm_full_volume_hydro_gsmf_euclid_shear_lyalpha", run_name="__main__")
