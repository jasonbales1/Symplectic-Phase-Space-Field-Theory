"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cqrpa_rearrangement_64grp_fluorescence_kn`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cqrpa_rearrangement_64grp_fluorescence_kn import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cqrpa_rearrangement_64grp_fluorescence_kn", run_name="__main__")
