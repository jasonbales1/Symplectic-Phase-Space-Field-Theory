"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_binary_pulsar_quadrupole_derivation`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation", run_name="__main__")
