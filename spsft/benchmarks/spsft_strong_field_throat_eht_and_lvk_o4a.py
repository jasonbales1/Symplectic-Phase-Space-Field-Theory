"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a", run_name="__main__")
