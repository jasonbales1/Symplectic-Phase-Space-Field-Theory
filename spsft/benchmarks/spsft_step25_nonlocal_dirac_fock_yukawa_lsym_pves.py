"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_step25_nonlocal_dirac_fock_yukawa_lsym_pves`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.cufd_step25_nonlocal_dirac_fock_yukawa_lsym_pves import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.cufd_step25_nonlocal_dirac_fock_yukawa_lsym_pves", run_name="__main__")
