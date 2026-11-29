"""
Standalone AST + SHA-256 Data Provenance + 3-Grid Continuum Convergence Verifier
for Suite [51] / Referee Gate 28:
Covariant 8D Phase-Space Spectral-Action Uniqueness & UV-to-IR Coarse-Graining
Proof (`v3.7.0`).

Usage:
    python -B verify_8d_phase_space_uniqueness.py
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

    mod_py = ROOT / "cufd" / "benchmarks" / "covariant_8d_phase_space_uniqueness.py"
    assert mod_py.exists(), f"Missing {mod_py}"

    # 1. Strict AST Zero-G, Zero-Fit, Zero-Knob & Zero-Leakage Scan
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
    pure_forward_functions = {
        "_construct_cl43_regular_representation",
        "_extract_heat_kernel_c_uv",
        "_evaluate_8d_williamson_symplectic_uniqueness",
        "_evaluate_hamiltonian_ghost_and_chentsov_uniqueness",
        "_evaluate_moyal_debye_quadrature_3grid",
        "_evaluate_general_p_free_energy",
        "_solve_general_p_spherical_pde",
    }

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
            if node.name in pure_forward_functions:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, (int, float))
                        and not isinstance(sub.value, bool)
                    ):
                        val = float(sub.value)
                        ln = getattr(sub, "lineno", 0)
                        if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                            raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py}:{ln}")
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert ".csv" not in sub.value.lower(), (
                            f"Forbidden empirical CSV file reference '{sub.value}' inside pure forward solver {node.name}"
                        )

    # 2. Verify Continuum Archive & Mathematical Derivation Document
    arch_path = ROOT / "phase_space_8d_uniqueness_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 8000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_8d_phase_space_spectral_uniqueness_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 18000, f"Missing or incomplete {doc_path.name}"

    from cufd.benchmarks.covariant_8d_phase_space_uniqueness import (
        run_covariant_8d_phase_space_uniqueness_benchmark,
        verify_uniqueness_data_provenance,
    )

    prov = verify_uniqueness_data_provenance()
    assert prov["all_sha256_verified"] is True and prov["n_files_verified"] == 3

    res = run_covariant_8d_phase_space_uniqueness_benchmark(force_recompute=False)
    assert res["all_gate28_passed"] is True

    s1 = res["sector1_8d_clifford_spectral_and_symplectic_uniqueness"]
    s2 = res["sector2_ostrogadsky_chentsov_and_moyal_be_uniqueness"]
    s3 = res["sector3_6field_bihelmholtz_and_p4_uniqueness"]
    s4 = res["sector4_phase_plane_convexity_anchor_invariance_and_inversions"]

    # Sector 1 assertions:
    assert s1["cl43_regular_representation"]["dim_cl43_regular"] == 128
    assert s1["cl43_regular_representation"]["max_clifford_anticomm_err"] < 1.0e-14
    assert s1["direct_sum_orthogonality_fro_err"] == 0.0
    assert s1["c_uv_fine_abs_err"] < 1.0e-9
    assert s1["g_bare_uv_extracted"] == 0.0
    ws = s1["williamson_symplectic_uniqueness"]
    assert ws["mass_shell_7d_signature"] == [4, 3]
    assert ws["max_williamson_symplectic_eig_err"] < 5.0e-12
    assert ws["max_unimodular_tilde_sigma_det_err"] < 5.0e-12
    assert ws["horizonless_all_psi"] is True

    # Sector 2 assertions:
    hc = s2["hamiltonian_and_chentsov_uniqueness"]
    assert hc["sl3_maurer_cartan_max_trace_err"] < 1.0e-14
    assert hc["constrained_5dof_min_hamiltonian_eig"] > 0.0
    assert hc["unconstrained_10comp_min_kinetic_eig"] < 0.0
    assert hc["chentsov_petz_fr_violations"] == 0
    md = s2["moyal_debye_3grid_convergence"]
    assert md["fine_max_qhat_debye_rel_err"] < 1.0e-9
    assert [r["passes_both"] for r in s2["quantum_statistics_confrontation"]] == [True, False, False, False]

    # Sector 3 assertions:
    a3 = s3["a1795_3grid_convergence"]
    assert 1.75 < a3["richardson_order_p"] < 2.35
    assert a3["max_p4_consistency_rel_err"] < 1.0e-13
    assert s3["nonlocal_vs_6field_gateaux"]["rel_err"] < 1.0e-5
    assert [r["passed"] for r in s3["field_count_knockout_table"]] == [False, False, False, True]
    p_map = {r["p_exponent"]: r for r in s3["spacetime_exponent_p_scan"]}
    assert p_map[4]["passes_galaxy_and_cluster_separation"] is True
    assert p_map[1]["passes_galaxy_and_cluster_separation"] is False
    assert p_map[2]["passes_galaxy_and_cluster_separation"] is False

    # Sector 4 assertions:
    pp = s4["phase_plane_convexity_audit"]
    assert pp["n_points_evaluated"] == 16384
    assert pp["n_elliptic_or_superluminal_violations"] == 0
    assert 0.4999 <= pp["min_cs_par_sq_over_c2"] <= 0.501
    assert 0.999 <= pp["max_cs_par_sq_over_c2"] <= 1.0001
    assert s4["zero_anchor_scale_invariance"]["max_dimensionless_operator_drift"] < 1.0e-13
    assert s4["max_layer0_inv_err"] < 1.0e-9

    inv = s4["layer0_bijective_inversions"]
    print("==============================================================================")
    print("PASS: Suite [51] / Referee Gate 28 Standalone Verification Succeeded")
    print("  - AST Zero-G / Zero-Knob / Zero-Fit / Zero-Leakage Scan: CLEAN (covariant_8d_phase_space_uniqueness.py)")
    print("  - Runtime SHA-256 Provenance: 3/3 official SPARC + X-COP tables verified")
    print(
        f"  - Sector 1 Cl(4,3)(+)End(C^3) & Williamson Sp(8,R) (256->512->1024): "
        f"C_UV = {s1['c_uv_fine_extracted']:.10f} (err={s1['c_uv_fine_abs_err']:.2e}), "
        f"Williamson Err = {ws['max_williamson_symplectic_eig_err']:.2e}"
    )
    print(
        f"  - Sector 2 Ostrogradsky/Chentsov & Moyal-Debye BE (96->192->384): "
        f"Debye Err = {md['fine_max_qhat_debye_rel_err']:.2e}, "
        f"BE SPARC chi2_nu = {s2['quantum_statistics_confrontation'][0]['sparc_2697pt_chi2_red']:.3f} "
        f"(FD = {s2['quantum_statistics_confrontation'][1]['sparc_2697pt_chi2_red']:.2f}, "
        f"Simple Saturn = {s2['quantum_statistics_confrontation'][3]['saturn_9p58au_frac_anomaly']:.2e})"
    )
    print(
        f"  - Sector 3 6-Field Bi-Helmholtz & p=4 Scan (200->400->800): "
        f"Rich p = {a3['richardson_order_p']:.3f}, Gateaux = {s3['nonlocal_vs_6field_gateaux']['rel_err']:.2e}, "
        f"p=4 SPARC leak = {p_map[4]['sparc_max_holonomy_leak_dex']:.2e} dex & X-COP chi2_nu(SD) = {p_map[4]['xcop_12cluster_chi2_red_sd']:.3f}"
    )
    print(
        f"  - Sector 4 16,384-Pt Phase Plane & 6 Inversions: "
        f"Violations = {pp['n_elliptic_or_superluminal_violations']}, "
        f"c_s,||^2/c^2 in [{pp['min_cs_par_sq_over_c2']:.4f}, {pp['max_cs_par_sq_over_c2']:.4f}], "
        f"ZA Drift = {s4['zero_anchor_scale_invariance']['max_dimensionless_operator_drift']:.2e}, "
        f"Max Inv Err = {s4['max_layer0_inv_err']:.2e} "
        f"(D_phase={inv['d_phase_inv']:.1f}, D_st={inv['d_st_inv']:.6f}, W_S1={inv['w_s1_inv']:.6f})"
    )
    print("==============================================================================")


if __name__ == "__main__":
    main()
