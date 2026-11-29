"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step14_cm_deuteron_rpa_dbhf_eos`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step14_cm_deuteron_rpa_dbhf_eos import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step14_cm_deuteron_rpa_dbhf_eos", run_name="__main__")
