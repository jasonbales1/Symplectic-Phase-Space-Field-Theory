"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks._r51_cqrpa_pvc_trk`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks._r51_cqrpa_pvc_trk import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks._r51_cqrpa_pvc_trk", run_name="__main__")
