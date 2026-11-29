"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.spsft_qcd_holonomy_attractor_and_cmb_firewall_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.spsft_qcd_holonomy_attractor_and_cmb_firewall_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.spsft_qcd_holonomy_attractor_and_cmb_firewall_audit", run_name="__main__")
