"""SPSFT v1.0.0 verification runner (`verify_spsft_steps1_to_19.py`)."""
from __future__ import annotations

import runpy
from verify_cufd_steps1_to_19 import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("verify_cufd_steps1_to_19", run_name="__main__")
