"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_spinning_throat_2d_pde_and_gw250114_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_spinning_throat_2d_pde_and_gw250114_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_spinning_throat_2d_pde_and_gw250114_audit", run_name="__main__")
