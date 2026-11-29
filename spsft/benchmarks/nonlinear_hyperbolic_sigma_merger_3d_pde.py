"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.nonlinear_hyperbolic_sigma_merger_3d_pde`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.nonlinear_hyperbolic_sigma_merger_3d_pde import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.nonlinear_hyperbolic_sigma_merger_3d_pde", run_name="__main__")
