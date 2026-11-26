r"""
Standalone Referee Verification CLI for CUFD v5.0.0 — Suite [107] / Gate 84:
Coupled Upstream-Consistency Audit & Reconciled Pre-Registered Blind Predictions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.coupled_upstream_consistency_and_blind_predictions_audit import (
    run_coupled_upstream_and_blind_predictions_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 84 (Coupled Upstream & Blind Predictions)")
    parser.add_argument("--recompute", action="store_true", help="Recompute continuum archive from scratch")
    args = parser.parse_args()

    res = run_coupled_upstream_and_blind_predictions_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    s1 = res["sector1_upstream_waterfall_and_sigma_th"]
    wf = s1["waterfall_stages"]
    tb = s1["theoretical_truncation_budget"]
    s2 = res["sector2_global_coupled_observables"]
    s3 = res["sector3_blind_predictions_ledger"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 84: COUPLED UPSTREAM CONSISTENCY & BLIND PREDICTIONS AUDIT")
    print("=" * 88)
    print(f"  v4.9 Frozen Baseline : H0 = {wf['stage0_v49_frozen_legacy']['H0_km_s_Mpc']:.4f} km/s/Mpc | 100*theta_s^* = {wf['stage0_v49_frozen_legacy']['100_theta_s_class_vis']:.6f}")
    print(f"  v5.0 Coupled Closure : H0 = {wf['stage3_v50_coupled_gate46_triplet_3loop']['H0_km_s_Mpc']:.4f} km/s/Mpc | 100*theta_s^* = {wf['stage3_v50_coupled_gate46_triplet_3loop']['100_theta_s_class_vis']:.6f} +/- {tb['sigma_th_total_100_theta_s']:.6f} (sigma_th)")
    print(f"  Pulls (Raw / +th)    : SPT-3G D1 = {wf['stage3_v50_coupled_gate46_triplet_3loop']['spt3g_d1_raw_pull_sigma']:+.2f}s / {tb['v50_spt3g_pull_with_sigma_th']:+.2f}s | CMB-SPA = {wf['stage3_v50_coupled_gate46_triplet_3loop']['cmb_spa_raw_pull_sigma']:+.2f}s / {tb['v50_cmb_spa_pull_with_sigma_th']:+.2f}s")
    print(f"  DESI DR2 Exact CAMB  : chi^2 = {s2['desi_dr2_13pt_exact_camb']['v49_chi2_13pt']:.2f} -> {s2['desi_dr2_13pt_exact_camb']['v50_chi2_13pt']:.2f} (Planck18 = 31.45)")
    print(f"  Blind SO / CMB-S4    : r_0.05 = {s3['SO_and_CMBS4_primordial_tensors']['r_005_continuum_kg_ms_ode_v50']:.6f} ({s3['SO_and_CMBS4_primordial_tensors']['CMBS4_Design_detection_sigma']:.2f}s) | sum m_nu = {s3['SO_DESI_CMBS4_and_Project8_neutrinos']['sum_mnu_v50_coupled_meV']:.2f} meV")
    print(f"  Blind LEGEND / nEXO  : m_betabeta = {s3['LEGEND1000_and_nEXO_0vbb']['m_betabeta_cufd_meV']:.3f} meV | M0nu(76Ge, 136Xe) = ({s3['LEGEND1000_and_nEXO_0vbb']['M0nu_76Ge_step26_ucom']:.2f}, {s3['LEGEND1000_and_nEXO_0vbb']['M0nu_136Xe_step26_ucom']:.2f})")
    print(f"  Blind MOLLER / P2    : A_PV(MOLLER) = {s3['JLab_MOLLER_and_Mainz_MESA_P2']['A_PV_MOLLER_11GeV_y0p5_ppb']:.2f} ppb | Q_W^e = {s3['JLab_MOLLER_and_Mainz_MESA_P2']['Q_W_electron_cufd']:.5f} ({s3['JLab_MOLLER_and_Mainz_MESA_P2']['SLAC_E158_pull_sigma']:+.2f}s vs E158)")
    for k_c, v_c in res["gate_checks"].items():
        print(f"  [CHECK] {k_c}: {v_c}")
    print(f"  GATE 84 PASSED: {res['gate_passed']} (72/72 frozen v4.3-v4.9 archives = {res['data_provenance_sha256']['frozen_v49_all_72_ok']})")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
