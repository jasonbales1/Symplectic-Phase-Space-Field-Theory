"""SPSFT v1.0.0 first-principles derivation & causal DAG module (`spsft.first_principles`)."""
from __future__ import annotations

import runpy
from cufd.first_principles import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.first_principles", run_name="__main__")
