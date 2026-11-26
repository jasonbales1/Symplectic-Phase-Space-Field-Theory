"""
Standalone Reproducibility Verifier for CUFD v4.7.0 Suite [88] / Referee Gate 65:
Momentum-Resolved 3-Flavor PMNS Neutrino Decoupling Boltzmann + 2-Loop QED Plasma,
Pre-Recombination Sound-Speed Audit of 100*theta_s^* (Zero Dressing), and
Simons Observatory / CMB-S4 Calibration-Arbitration Forecast.

Usage:
    python -B verify_cmb_3flavor_nu_boltzmann_qed_theta_audit.py
    python -B verify_cmb_3flavor_nu_boltzmann_qed_theta_audit.py --recompute
"""

from __future__ import annotations

import argparse
import sys

from cufd.benchmarks.cmb_3flavor_nu_boltzmann_qed_plasma_theta_audit import (
    ARCHIVE_PATH,
    run_cmb_3flavor_nu_boltzmann_qed_theta_audit_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD Suite [88] / Referee Gate 65")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 3-grid continuum archive live")
    args = parser.parse_args()

    res = run_cmb_3flavor_nu_boltzmann_qed_theta_audit_benchmark(recompute=args.recompute)
    raw = ARCHIVE_PATH.read_bytes()
    if b"\r\n" in raw:
        print("FAIL: CRLF detected in cmb_3flavor_nu_boltzmann_qed_theta_audit_continuum_results.json", file=sys.stderr)
        return 1
    if not res.get("gate_passed", False):
        print(f"FAIL: Gate 65 checks failed: {res.get('gate_checks')}", file=sys.stderr)
        return 1

    s1 = res["sector1_3flavor_boltzmann_2loop_qed_bbn"]
    fb = s1["grids"]["fine"]
    bbn = s1["bbn_10state_radau_closure"]
    s2 = res["sector2_plasma_sound_speed_and_theta_audit"]
    th_sbs = s2["side_by_side_theta_s_zero_dressing"]
    s3 = res["sector3_joint627_and_so_cmbs4_arbitration"]
    so_g = s3["pre_registered_so_and_cmbs4_arbitration_forecasts"]["Simons_Observatory_Goal"]
    s4_f = s3["pre_registered_so_and_cmbs4_arbitration_forecasts"]["CMB_S4_Design"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [88] / Referee Gate 65 (3-Flavor Nu Boltzmann + 2-Loop QED + CMB Audit) Verified")
    print("=" * 96)
    print(
        f"  Sector 1 (3f-ATAO + QED):   N_eff = {fb['n_eff_total']:.6f} {[round(v, 5) for v in fb['n_eff_flavors']]} "
        f"(dN_osc = +{s1['ablations_ny32']['delta_n_eff_from_pmns_oscillations']:.6f}) | "
        f"Y_p = {bbn['yp_v47']:.5f} ({bbn['yp_aver2021_pull_sigma']:+.2f}s), 10^5 D/H = {bbn['dh_1e5_v47']:.3f} ({bbn['dh_cooke2018_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Sector 2 (Zero-Dressing):   dr_s/r_s(Debye) = {s2['sound_speed_grids']['fine']['delta_rs_over_rs_debye_coulomb']:.2e} | "
        f"100*theta_s^*: {th_sbs['100_theta_s_v46_frozen']:.6f} (v4.6) -> {th_sbs['100_theta_s_v47_full_with_debye']:.6f} (v4.7) "
        f"[SPT-3G {th_sbs['spt3g_d1_pull_v47_sigma']:+.2f}s, CMB-SPA {th_sbs['cmb_spa_pull_v47_sigma']:+.2f}s]"
    )
    print(
        f"  Sector 3 (Joint & SO/S4):   SPT-3G chi2/bin = {s3['spt3g_d1_196pt_v47']['chi2_per_bin']:.3f} | "
        f"355-bin chi2/bin = {s3['compilations_v47']['strictly_disjoint_355pt']['chi2_per_bin']:.3f} | "
        f"SO Goal arb = {so_g['arbitration_sigma_if_SPA_1p04182_confirmed']:.1f}s, CMB-S4 arb = {s4_f['arbitration_sigma_if_SPA_1p04182_confirmed']:.1f}s"
    )
    print(
        f"  Sector 4 (WEP & Archives):  CovE = {fb['covariant_energy_conservation_rel_err']:.2e} | "
        f"WEP = {s4['max_wep_rel_err']:.2e} | Layer-0 = {s4['max_layer0_inversion_err']:.2e} | "
        f"Frozen v4.6 = {s4['frozen_v46_archive_check']['verified_count']}/51"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
