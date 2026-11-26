"""
Standalone Verification Script for Suite [76] / Referee Gate 53:
Exact (n, l)-Resolved Gordon-Burgess EMLA+RT Radiative Recombination, 3D ESU2/KM
Sphaleron Crossover & Full-Shape 1-Loop SPT + TNS P_0(k), P_2(k), P_4(k) Multipoles (CUFD v4.5.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cmb_hyrec_multilevel_ew3d_pk_multipoles import (
    run_cmb_hyrec_multilevel_ew3d_pk_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    res = run_cmb_hyrec_multilevel_ew3d_pk_benchmark(recompute=args.recompute)
    assert res["all_gate53_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0

    s1 = res["sector1_hyrec_multilevel_recombination"]
    s2 = res["sector2_3d_esu2_sphaleron_and_cmb"]
    s3 = res["sector3_1loop_spt_tns_pk_multipoles"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    g45 = s1["grid_n45_fine"]
    bobs = s2["baryon_and_cmb_observables"]

    assert s1["fudge_factor_recfast_used"] == 1.0
    assert s1["zero_gaussian_reabsorption_fudge"] is True
    assert s1["trk_sum_rule_verification"]["trk_sum_rule_max_abs_err"] < 1.0e-6
    assert g45["milne_detailed_balance_rel_err"] < 1.0e-11
    assert s1["dz_star_35_to_45"] < 0.15
    assert abs(g45["xe_z1090_rel_diff_vs_camb_hyrec"]) < 3.0e-3
    assert (
        s1["peebles_n2_baseline"]["z_dec_vis_peak"]
        < g45["z_dec_vis_peak"]
        < s1["l_mixed_gn_n2_ablation"]["z_dec_vis_peak"]
    )
    assert (
        s1["l_mixed_gn_n2_ablation"]["xe_at_z1090"]
        < g45["xe_at_z1090"]
        < s1["peebles_n2_baseline"]["xe_at_z1090"]
    )
    assert 1.85 < s2["klinkhamer_manton_bvp"]["grid_320"]["b_km_dimensionless"] < 2.10
    assert s2["esu2_3d_dimensional_reduction"]["is_smooth_crossover"] is True
    assert bobs["delta_bic_v45_vs_spt_lcdm"] < -18.0
    assert s3["pk_multipoles_z051_grid256_fine"]["kaiser_tree_ratio_abs_err"] < 1.0e-13
    assert s3["p0_med_to_fine_max_rel_err"] < 5.0e-3
    assert s4["frozen_v44_archives_all_present"] is True
    assert s4["frozen_v44_archives_count"] == 41

    print("=" * 86)
    print("  [PASS] Suite [76] / Referee Gate 53 Verified (CUFD v4.5.0, G_bare=0, k=0)")
    print(
        f"  • Gordon-Burgess (n,l) EMLA+RT (n_max=45, {g45['n_nl_states']} states, F_fudge=1.0): "
        f"TRK={s1['trk_sum_rule_verification']['trk_sum_rule_max_abs_err']:.2e}, "
        f"Milne={g45['milne_detailed_balance_rel_err']:.2e}, "
        f"z_*={g45['z_star_tau1']:.3f} (CAMB HyRec {bobs['camb_hyrec_derived']['z_star_camb']:.3f}, "
        f"x_e diff={100.0*g45['xe_z1090_rel_diff_vs_camb_hyrec']:+.2f}%)"
    )
    print(
        f"  • 3D ESU2 + KM Sphaleron + CAMB HyRec: B_KM={s2['klinkhamer_manton_bvp']['grid_320']['b_km_dimensionless']:.4f}, "
        f"T_c^3D={s2['esu2_3d_dimensional_reduction']['tc_3d_crossover_gev']:.2f} GeV, "
        f"100*theta_*={bobs['camb_hyrec_derived']['theta_star_camb_100']:.5f}, "
        f"100*theta_s^*={bobs['camb_hyrec_derived']['theta_s_vis_class_100']:.5f} "
        f"(SPT {bobs['acoustic_pulls_sigma']['standalone_spt3g_d1_class_hyrec']:+.2f}s, "
        f"CMB-SPA {bobs['acoustic_pulls_sigma']['combined_cmb_spa_class_hyrec']:+.2f}s), "
        f"SPT chi^2={bobs['spt3g_d1_lite_196pt']['chi2_cal_with_tcal_prior']:.2f}/196 "
        f"(Delta BIC={bobs['delta_bic_v45_vs_spt_lcdm']:+.2f})"
    )
    print(
        f"  • 1-Loop SPT+TNS P_l(k): Kaiser={s3['pk_multipoles_z051_grid256_fine']['kaiser_tree_ratio_abs_err']:.2e}, "
        f"eBOSS-12 chi^2={s3['eboss_dr16_joint_12pt_chi2']:.2f} (Delta BIC={s3['delta_bic_eboss12_vs_lcdm']:+.2f}), "
        f"DESI-13 Delta BIC={s3['delta_bic_desi13_vs_lcdm']:+.2f}"
    )
    print(
        f"  • WEP={s4['max_wep_rel_err']:.2e}, Layer-0={s4['max_layer0_inversion_err']:.2e}, "
        f"Frozen Archives={s4['frozen_v44_archives_count']}/41"
    )
    print("=" * 86)


if __name__ == "__main__":
    main()
