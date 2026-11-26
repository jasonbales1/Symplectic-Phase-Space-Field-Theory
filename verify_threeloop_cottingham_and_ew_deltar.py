"""Standalone Verification Runner for SPSFT Order-alpha Cottingham Band & 3-Loop EW Delta r."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.threeloop_qed_qcd_cottingham_ew_deltar_closure import (
    run_threeloop_cottingham_and_ew_deltar_benchmark,
)


def main() -> int:
    res = run_threeloop_cottingham_and_ew_deltar_benchmark(use_cache=False, write_archive=True)
    s1 = res["sector1_order_alpha_cottingham_hadronic_band"]
    s2 = res["sector2_threeloop_electroweak_deltar"]["fine_summary"]
    print(
        f"[SPSFT Cottingham & EW Delta r] Delta M_np = {s1['dm_np_abinitio_mev']:.3f} +- {s1['sigma_had_mev']:.3f}_had MeV "
        f"({s1['pdg_pull_in_sigma_had']:+.2f} sigma_had), "
        f"M_W = {s2['mw_3loop_gev']:.4f} +- {s2['sigma_mw_total_th_mev']*1e-3:.4f}_th GeV "
        f"({res['sector2_threeloop_electroweak_deltar']['mw_cms2024_tot_pull_sigma']:+.2f} sigma CMS)"
    )
    assert res["gate_passed"], f"Failed checks: {res['gate_checks']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
