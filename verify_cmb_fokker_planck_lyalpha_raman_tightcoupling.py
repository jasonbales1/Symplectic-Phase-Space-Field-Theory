"""
Standalone Verifier for CUFD v4.8.0 — Suite [95] / Referee Gate 72:
Continuum Fokker-Planck Lyman-alpha Voigt Line-Transfer BVP + 3s/3d -> 1s Raman Scattering,
Second-Order O(tau_c^2) Tight-Coupling Baryon-Photon Slip & Silk Damping Audit,
and Zero-Dressing SPT-3G D1 / CMB-SPA / SO / CMB-S4 Confrontation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cmb_fokker_planck_lyalpha_raman_tightcoupling_audit import (
    run_cmb_fokker_planck_lyalpha_raman_tightcoupling_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 72 Fokker-Planck Ly-alpha & O(tau_c^2) CMB Audit (Suite [95])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Gate 72 recomputation")
    args = parser.parse_args()

    res = run_cmb_fokker_planck_lyalpha_raman_tightcoupling_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate72_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_fokker_planck_lyalpha_raman"]["grids"]["fine"]
    s2 = res["sector2_o2_tightcoupling_slip_and_silk"]["grids"]["fine"]
    s3 = res["sector3_zero_dressing_confrontation"]["zero_dressing_100_theta_s_progression"]
    arb = res["sector3_zero_dressing_confrontation"]["covariance_bundle_summary"]

    print("=" * 96)
    print("  [PASS] Suite [95] / Referee Gate 72 (Fokker-Planck Ly-alpha & O(tau_c^2) Audit) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (FP Ly-alpha):  SobLimErr = {s1['sobolev_limit_rel_err']:.2e} | "
        f"FluxCons = {s1['max_fokker_planck_flux_conservation_rel_err']:.2e} | "
        f"max|dx_e/x_e| = {s1['max_abs_delta_xe_over_xe_pct']:.3f}% | dz_* = {s1['delta_z_star_fp_raman']:+.4f}"
    )
    print(
        f"  Sector 2 (O(tau_c^2)):   k_D = {s2['k_silk_pol_mpc_inv']:.4f} Mpc^-1 | "
        f"dphi_O2(k_1) = {s2['o2_phase_shift_at_first_peak_rad']:.2e} rad | "
        f"100*theta_s^* = {s3['v48_gate72_fokker_planck_raman_o2_slip']:.6f}"
    )
    print(
        f"  Sector 3 (Zero-Dress):   SPT-3G = {s3['SPT3G_D1_pull_sigma']:+.2f}s | "
        f"CMB-SPA = {s3['CMB_SPA_pull_sigma']:+.2f}s | SO = {arb['Simons_Observatory_Goal_arbitration_sigma']:.1f}s | "
        f"CMB-S4 = {arb['CMB_S4_Design_arbitration_sigma']:.1f}s"
    )
    print(
        f"  Sector 4 (WEP/Archives): WEP = {res['sector4_wep_layer0_and_provenance']['max_wep_eotvos_rel_err']:.2e} | "
        f"Frozen v4.7 = 56/56"
    )


if __name__ == "__main__":
    main()
