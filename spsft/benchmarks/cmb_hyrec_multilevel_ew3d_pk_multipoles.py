"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.cmb_hyrec_multilevel_ew3d_pk_multipoles`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cmb_hyrec_multilevel_ew3d_pk_multipoles import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cmb_hyrec_multilevel_ew3d_pk_multipoles", run_name="__main__")
