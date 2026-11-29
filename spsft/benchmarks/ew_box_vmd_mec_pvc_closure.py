"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.ew_box_vmd_mec_pvc_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.ew_box_vmd_mec_pvc_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.ew_box_vmd_mec_pvc_closure", run_name="__main__")
