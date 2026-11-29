"""SPSFT v1.0.0 benchmark module (`spsft.benchmarks.coupled_upstream_consistency_and_blind_predictions_audit`)."""
from __future__ import annotations

import runpy
from cufd.benchmarks.coupled_upstream_consistency_and_blind_predictions_audit import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_module("cufd.benchmarks.coupled_upstream_consistency_and_blind_predictions_audit", run_name="__main__")
