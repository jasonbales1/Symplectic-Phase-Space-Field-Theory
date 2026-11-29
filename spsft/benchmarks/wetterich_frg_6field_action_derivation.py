"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.wetterich_frg_6field_action_derivation`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.wetterich_frg_6field_action_derivation import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.wetterich_frg_6field_action_derivation", run_name="__main__")
