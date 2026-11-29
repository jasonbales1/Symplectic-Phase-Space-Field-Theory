"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.referee_tier2_multisector_suite`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.referee_tier2_multisector_suite import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.referee_tier2_multisector_suite", run_name="__main__")
