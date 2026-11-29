"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.strong_field_2pn_gw`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.strong_field_2pn_gw import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.strong_field_2pn_gw", run_name="__main__")
