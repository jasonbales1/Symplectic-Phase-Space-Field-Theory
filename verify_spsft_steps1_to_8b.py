"""SPSFT v1.0.0 verification runner (`verify_spsft_steps1_to_8b.py`)."""
from __future__ import annotations

import runpy
from verify_cufd_steps1_to_8b import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("verify_cufd_steps1_to_8b", run_name="__main__")
