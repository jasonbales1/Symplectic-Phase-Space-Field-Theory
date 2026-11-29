"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step16_bare_obep_faddeev_yakubovsky_bbn`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step16_bare_obep_faddeev_yakubovsky_bbn import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step16_bare_obep_faddeev_yakubovsky_bbn", run_name="__main__")
