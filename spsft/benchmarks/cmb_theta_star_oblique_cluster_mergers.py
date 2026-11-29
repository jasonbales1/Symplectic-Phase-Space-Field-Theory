"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cmb_theta_star_oblique_cluster_mergers`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cmb_theta_star_oblique_cluster_mergers import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cmb_theta_star_oblique_cluster_mergers", run_name="__main__")
