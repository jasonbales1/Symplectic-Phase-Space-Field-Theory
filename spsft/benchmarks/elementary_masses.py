"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.elementary_masses`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.elementary_masses import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.elementary_masses", run_name="__main__")
