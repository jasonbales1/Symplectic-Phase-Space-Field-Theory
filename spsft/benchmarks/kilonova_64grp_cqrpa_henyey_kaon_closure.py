"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure", run_name="__main__")
