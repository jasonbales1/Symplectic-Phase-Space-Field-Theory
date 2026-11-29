"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure", run_name="__main__")
