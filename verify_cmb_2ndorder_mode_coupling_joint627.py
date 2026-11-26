"""
Standalone Verifier for CUFD v4.6.0 — Suite [82] / Referee Gate 59:
2nd-Order Pre-Recombination Acoustic-Gravitational Mode-Coupling, Zero-G Optical-Metric
Cosmic-Web Void/Filament Ray-Bundle Audit & 627-Bin Fisher Eigenmode Closure (F202-F205).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cmb_2ndorder_mode_coupling_optical_geodesic_joint627 import (
    run_cmb_2ndorder_mode_coupling_joint627_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Suite [82] / Referee Gate 59")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid + 627-bin recomputation")
    args = parser.parse_args()

    res = run_cmb_2ndorder_mode_coupling_joint627_benchmark(recompute=args.recompute)
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate59_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1_f = res["sector1_2ndorder_boltzmann_mode_coupling"]["grids"]["fine"]
    s2_f = res["sector2_inhomogeneous_optical_geodesics"]["grids"]["fine"]
    opt_id = res["sector2_inhomogeneous_optical_geodesics"]["optical_metric_identities"]
    ac = res["sector3_joint627_and_fisher_eigenmodes"]["acoustic_zero_dressing_audit"]
    ic627 = res["sector3_joint627_and_fisher_eigenmodes"]["information_criteria"]["joint_627pt"]
    ic619 = res["sector3_joint627_and_fisher_eigenmodes"]["information_criteria"]["nonredundant_619pt"]
    fish = res["sector3_joint627_and_fisher_eigenmodes"]["fisher_6eigenmode_decomposition"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 88)
    print("  [PASS] Suite [82] / Referee Gate 59 Verified (k = 0, G_bare = 0, Zero Dressing)")
    print("=" * 88)
    print(
        f"  Sector 1 (2nd-Order Mode-Coupling): zeta_err = {s1_f['superhorizon_zeta_conservation_err']:.2e} | "
        f"Delta^(2) r_s/r_s = {s1_f['delta2_rs_over_rs_mode_coupling']:+.3e} | "
        f"Delta^(2) omega_hol/omega_hol = {s1_f['delta2_whol_over_whol_mode_coupling']:+.3e}"
    )
    print(
        f"  Sector 2 (Optical Geodesic 64^3):   limb 2x bend = {opt_id['alpha_optical_limb_arcsec']:.4f}\" | "
        f"<kappa> = {s2_f['weinberg_mean_kappa_abs']:.2e} | "
        f"Delta D_M/D_M (void+IR) = {s2_f['delta_dm_over_dm_void_ir_residual']:+.3e}"
    )
    print(
        f"  Acoustic Scale (Zero Dressing):     100*theta_s^* v4.5 = {ac['v45_hyrec_100_theta_s_class']:.5f} -> "
        f"v4.6 = {ac['v46_2nd_opt_100_theta_s_class']:.5f} "
        f"(SPT: {ac['pulls_sigma_v46_2nd_plus_optical']['standalone_spt3g_d1_class']:+.2f}s, "
        f"PR4: {ac['pulls_sigma_v46_2nd_plus_optical']['planck_pr4_lens_cosmomc']:+.2f}s, "
        f"SPA: {ac['pulls_sigma_v46_2nd_plus_optical']['combined_cmb_spa_class']:+.2f}s)"
    )
    print(
        f"  Sector 3 (627-Bin & 619-Bin):       chi^2_627 = {ic627['chi2_cufd_k0']:.2f} ({ic627['chi2_per_bin_cufd']:.3f}/bin, "
        f"Delta BIC = {ic627['delta_bic_cufd_minus_lcdm']:+.2f}) | "
        f"chi^2_619 = {ic619['chi2_cufd_k0']:.2f} (Delta BIC = {ic619['delta_bic_cufd_minus_lcdm']:+.2f})"
    )
    print(
        f"  Fisher 6-Eigenmode Audit:           theta mode = {fish['theta_eigenmode_delta_chi2']:.2f} "
        f"({100.0 * fish['theta_fraction_of_6d_delta_chi2']:.1f}%), "
        f"other 5 orthogonal modes = {fish['five_orthogonal_modes_sum_delta_chi2']:.2f} / 5 dof"
    )
    print(
        f"  Sector 4 (WEP & 46 Archives):       WEP = {s4['max_wep_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_abs_err']:.2e} | "
        f"Frozen v4.5 = {s4['frozen_v45_archives_count']}/46"
    )


if __name__ == "__main__":
    main()
