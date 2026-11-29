"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks._r52_kilonova_64grp_cocoon`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks._r52_kilonova_64grp_cocoon import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks._r52_kilonova_64grp_cocoon", run_name="__main__")
