"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.faddeev_2b_exchange_pin_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.faddeev_2b_exchange_pin_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.faddeev_2b_exchange_pin_closure", run_name="__main__")
