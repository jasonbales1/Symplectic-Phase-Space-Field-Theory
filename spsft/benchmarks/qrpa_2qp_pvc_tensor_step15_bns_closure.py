"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.qrpa_2qp_pvc_tensor_step15_bns_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.qrpa_2qp_pvc_tensor_step15_bns_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.qrpa_2qp_pvc_tensor_step15_bns_closure", run_name="__main__")
