"""
Standalone Verifier for CUFD v4.9.0 — Suite [102] / Referee Gate 79:
Finite-Temperature Wetterich FRG Horizon-Entry Winding Stability, DESI DR2 (2025)
Correlated BAO, and Joint Acoustic Triangle AIC/BIC Closure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cmb_frg_horizon_winding_desi_dr2_acoustic_triangle import (
    run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 79 Wetterich FRG & DESI DR2 BAO (Suite [102])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid FRG & DESI DR2 recomputation")
    args = parser.parse_args()

    res = run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate79_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_finite_t_wetterich_frg"]["fine_summary"]
    s2 = res["sector2_desi_dr2_bao"]["fine_summary"]
    s3 = res["sector3_acoustic_triangle_aic_bic"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    jb = s3["joint_spt3g_desi_dr2_pantheon"]

    print("=" * 96)
    print("  [PASS] Suite [102] / Referee Gate 79 (Wetterich FRG & DESI DR2 BAO) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Finite-T Wetterich:    |d(100*theta_s)| = {abs(s1['net_frg_shift_on_100_theta_s']):.2e} | "
        f"100*theta_s = {s1['100_theta_s_gate79_finite_t_frg']:.6f} ({s1['spt3g_d1_pull_sigma']:+.2f}s vs SPT-3G D1)"
    )
    print(
        f"  DESI DR2 (2025) BAO:   chi2/N = {s2['chi2_per_dof_cufd_k0']:.3f} ({s2['chi2_desi_dr2_cufd_k0']:.2f}/13) | "
        f"d_chi2 vs Fixed Planck18 = {s2['delta_chi2_cufd_minus_planck2018_fixed']:+.2f}"
    )
    print(
        f"  Acoustic Triangle:     r_d*H_0 = {s3['rd_H0_cufd_km_s']:.1f} km/s ({s3['rd_H0_pull_sigma']:+.2f}s) | "
        f"dBIC(vs LCDM, w0wa) = ({jb['delta_BIC_cufd_minus_lcdm']:.1f}, {jb['delta_BIC_cufd_minus_w0wa']:.1f})"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
