"""
Standalone AST + SHA-256 Data Provenance + 3-Grid SDIRK4 Convergence Verifier
for Suite [48] / Referee Gate 25:
Official Planck PR4 (HiLLiPoP v4.2 / LoLLiPoP / NPIPE) + ACT DR6 (DR6-ACT-lite &
Lensing v1.2) High-ell Covariance Confrontation & Pre-Recombination Finite-k*eta
Spherical Wavefront-Curvature Perturbation ODE (`v3.4.0`).

Usage:
    python -B verify_cmb_pr4_act_dr6_holonomy.py
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    mod_py = ROOT / "cufd" / "benchmarks" / "cmb_pr4_act_dr6_wavefront_holonomy.py"
    assert mod_py.exists(), f"Missing {mod_py}"

    # 1. Strict AST Zero-G, Zero-Fit, Zero-Knob & Zero-Target-Pinning Audit
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "delta_shift_up_quark",
        "delta_shift_u",
        "delta_u",
    }
    forbidden_imports = ("curve_fit", "least_squares", "polyfit", "sklearn")
    pure_ode_functions = {
        "_solve_sector1_wavefront_holonomy_ode",
        "_xe_smooth",
        "_run_11state_sdirk4",
        "_matrix_batch",
    }
    forbidden_ode_literals = [
        (1.04109, 1.0e-5, "Planck PR3 empirical 100*theta_*"),
        (1.04089, 1.0e-5, "Planck PR4 empirical 100*theta_MC"),
        (0.1200, 1.0e-5, "Planck PR3 empirical omega_c"),
        (0.11877, 1.0e-5, "Planck PR4 empirical omega_c"),
    ]

    src = mod_py.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mod_py))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_imports), (
                    f"Forbidden fitting import '{alias.name}' in {mod_py}:{node.lineno}"
                )
        elif isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_identifiers, (
                f"Forbidden identifier '{node.id}' in {mod_py}:{node.lineno}"
            )
        elif isinstance(node, ast.FunctionDef):
            arg_names = {a.arg for a in (node.args.args + node.args.kwonlyargs)}
            assert len(arg_names.intersection({"c_b", "c_d", "c_u"})) < 2, (
                f"Forbidden float-knob signature in {mod_py}:{node.lineno}:{node.name}"
            )
            if node.name in pure_ode_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                        val = float(sub.value)
                        ln = getattr(sub, "lineno", 0)
                        if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                            raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py}:{ln}")
                        for ref_v, tol, desc in forbidden_ode_literals:
                            if abs(abs(val) - ref_v) < tol:
                                raise AssertionError(
                                    f"Forbidden {desc} literal {val} inside pure ODE solver {node.name}:{ln}"
                                )

    # 2. Verify Continuum Archive & Derivation Document
    arch_path = ROOT / "cmb_pr4_act_dr6_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 100000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_cmb_pr4_act_dr6_wavefront_holonomy_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 12000, f"Missing or incomplete {doc_path.name}"

    # 3. Execute Live Runtime SHA-256 Check + Archive Verification + Live Sector 1 ODE Cross-Check
    from cufd.benchmarks.cmb_pr4_act_dr6_wavefront_holonomy import (
        _solve_sector1_wavefront_holonomy_ode,
        verify_cached_pr4_act_dr6_sha256,
        verify_cmb_pr4_act_dr6_wavefront_holonomy,
    )

    sha_live = verify_cached_pr4_act_dr6_sha256()
    assert sha_live["all_sha256_verified"] is True and sha_live["n_files_verified"] == 26
    assert sha_live["inner_dr6_sacc_fits_verified"] is True

    res = verify_cmb_pr4_act_dr6_wavefront_holonomy(use_cached_archive=True)
    guar = res["principles_and_exactness_guarantees"]
    assert len(guar) == 6 and all(v is True for v in guar.values())
    assert res["all_gate25_passed"] is True

    # Cross-Step Traceability against CUFD Step 5 Zero-Anchor Nucleon Mass M_N^(0)
    s5 = json.loads((ROOT / "step5_continuum_results.json").read_text(encoding="utf-8"))["continuum_fine_grid_results"]
    mn0_s5 = float(s5["m_nucleon_chiral_seed_mev"])
    from cufd.theory import M_NUCLEON_ANCHOR_MEV
    h0_mn = float(res["models"]["cufd_mn_0param"]["H0_kms_mpc"])
    h0_za = float(res["models"]["cufd_zero_anchor_0param"]["H0_kms_mpc"])
    assert abs((h0_za / h0_mn) - (mn0_s5 / float(M_NUCLEON_ANCHOR_MEV))) < 1.0e-12

    # Live Sector 1 3-Grid SDIRK4 Determinism Check (~1.8s)
    s1_live = _solve_sector1_wavefront_holonomy_ode()
    s1_arch = res["sector1_pre_recombination_wavefront_holonomy_ode"]
    assert s1_live["grid_steps"] == [600, 1200, 2400]
    assert abs(s1_live["sdirk4_richardson_order_p"] - s1_arch["sdirk4_richardson_order_p"]) < 1.0e-12
    assert s1_live["sdirk4_richardson_order_p"] >= 3.80
    assert s1_live["max_rayleigh_parseval_err"] < 1.0e-13
    assert s1_live["bg_w_s1_running_upper_bound"] < 1.0e-35
    assert s1_live["bianchi_hamiltonian_rel_err_fine"] < 1.0e-4
    assert s1_live["max_fd4_holonomy_continuity_rel_err"] < 1.0e-6
    assert s1_live["max_delta_hol_vs_dust_rel_diff"] < 5.0e-5
    assert s1_live["highk_phi_well_collapse_pct_no_holonomy"] > 90.0

    # Verify Sector 2, 3, 4 Quantitative Bounds
    s2 = res["sector2_planck_pr4_npipe_confrontation"]
    s3 = res["sector3_act_dr6_and_global_joint_confrontation"]
    s4 = res["sector4_layer0_inversions_and_cmbs4_bounds"]
    assert s2["lollipop_unit_test"]["abs_diff"] < 0.05
    assert s3["max_act_lensing_unit_test_abs_err"] < 0.01
    assert abs(s2["pr3_to_pr4_parameter_migration"]["omch2"]["pull_za_vs_pr4_sigma"]) < 0.25
    assert abs(s2["pr3_to_pr4_parameter_migration"]["Alens"]["pull_vs_pr4_sigma"]) < 1.00
    assert s2["non_theta_5param_mahalanobis_chi2"]["chi2_5d_cufd_zero_anchor"] < 11.0705
    assert s3["act_dr6_cmbonly_135pt_delta_bic_za_vs_act_lcdm"] < 0.0
    assert s3["act_planck_lensing_19pt_delta_chi2_za_vs_pr4_lcdm"] < 0.0
    assert s3["global_2038pt_delta_bic_za_vs_pr4_lcdm"] < -15.0
    assert s4["max_layer0_inv_err"] < 1.0e-12
    assert abs(s4["w_s1_holonomy_inverted"] - 2.0 * math.pi) < 1.0e-13

    print("=" * 78)
    print("PASS: Suite [48] / Referee Gate 25 Standalone Verification Succeeded")
    print(f"  - AST Zero-G / Zero-Knob / Zero-Fit / Zero-Pinning Scan: CLEAN ({mod_py.name})")
    print(f"  - Runtime SHA-256 Provenance: {sha_live['n_files_verified']}/26 files + inner DR6 SACC FITS verified")
    print(
        f"  - Sector 1 Zero-G 11-State SDIRK4 (600->1200->2400): p = {s1_live['sdirk4_richardson_order_p']:.4f}, "
        f"FD4 Continuity = {s1_live['max_fd4_holonomy_continuity_rel_err']:.2e}, "
        f"Dust Diff (l<=9000) = {s1_live['max_delta_hol_vs_dust_rel_diff']*1e6:.2f} ppm"
    )
    print(
        f"  - Sector 2 Planck PR4 (NPIPE): omega_c pull = {s2['pr3_to_pr4_parameter_migration']['omch2']['pull_za_vs_pr4_sigma']:+.3f} sigma (ZA), "
        f"5D Non-theta_* chi2 = {s2['non_theta_5param_mahalanobis_chi2']['chi2_5d_cufd_zero_anchor']:.2f}/5, "
        f"HiLLiPoP TT_bin = {res['models']['cufd_zero_anchor_0param']['hillipop_pr4_ttbin_1646pt']['chi2_fg_profiled_data']:.2f}/1646"
    )
    print(
        f"  - Sector 3 ACT DR6 + Global 2038-pt: ACT DR6 = {res['models']['cufd_zero_anchor_0param']['act_dr6_cmbonly_135pt']['chi2_cal_with_prior']:.2f}/135 "
        f"(dBIC = {s3['act_dr6_cmbonly_135pt_delta_bic_za_vs_act_lcdm']:+.2f}), "
        f"ACT+Planck Lens = {res['models']['cufd_zero_anchor_0param']['act_planck_dr6_lensing_19pt']['chi2']:.2f}/19, "
        f"Global 2038 dBIC = {s3['global_2038pt_delta_bic_za_vs_pr4_lcdm']:+.2f}"
    )
    print(f"  - Sector 4 Layer-0 Operator Inversions: max err = {s4['max_layer0_inv_err']:.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
