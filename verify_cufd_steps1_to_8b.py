"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor / Checkpoint-Isolation audit suite for
CUFD Steps 1–8B (Compton Uncertainty Field Dynamics: Subatomic, Few-Body, Stellar Bottlenecks A=5,8,
AQCM jj Spin-Orbit Cluster Breaking in 12C, Doubly-Magic 16O Shell Closure & 4p-4h Coexistence,
12C + alpha -> 16O Stellar Helium-Burning Check, and Exterior B=16 + Tetrahedral Zero-G Equivalence).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    bvp_path = ROOT / "cufd" / "benchmarks" / "refractive_color_ring_bvp.py"
    active_chain_files = [
        ROOT / "cufd" / "theory.py",
        ROOT / "cufd" / "benchmarks" / "nonperturbative_qcd_dse_wilson.py",
        bvp_path,
    ]

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit across active Step 1–8B causal chain
    forbidden_g_names = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "ali_bodmer",
        "volkov_v1",
        "volkov_v2",
        "skyrme_t0",
        "skyrme_t3",
        "tohsaki_f1",
    }
    forbidden_step7_anchors = [
        (8.4818, 1.0e-3, "empirical 3H binding"),
        (7.7180, 1.0e-3, "empirical 3He binding"),
        (28.2957, 1.0e-3, "empirical 4He binding"),
        (1.7591, 5.0e-4, "empirical 3H charge radius"),
        (1.9661, 5.0e-4, "empirical 3He charge radius"),
        (1.6755, 5.0e-4, "empirical 4He charge radius"),
        (2.97896, 1.0e-3, "empirical 3H magnetic moment"),
        (2.12762, 1.0e-3, "empirical |3He magnetic moment|"),
    ]
    forbidden_step8a_anchors = [
        (0.798, 5.0e-4, "empirical 5He 3/2- resonance"),
        (0.648, 5.0e-4, "empirical 5He 3/2- width"),
        (0.89, 5.0e-4, "empirical 5He/5Li mirror shift"),
        (1.69, 1.0e-3, "empirical 5Li 3/2- resonance"),
        (1.96, 1.0e-3, "empirical 5Li resonance"),
        (0.09184, 5.0e-5, "empirical 8Be 0_1+ resonance"),
        (5.57, 1.0e-3, "empirical 8Be 0_1+ eV width"),
        (56.4995, 1.0e-3, "empirical 8Be total binding"),
        (92.1617, 1.0e-3, "empirical 12C total binding"),
        (7.2747, 5.0e-4, "empirical 12C 3-alpha binding"),
        (4.4389, 5.0e-4, "empirical 12C 2_1+ excitation"),
        (7.6542, 5.0e-4, "empirical 12C Hoyle excitation"),
        (0.3796, 5.0e-4, "empirical Hoyle energy above 3-alpha"),
        (2.4702, 5.0e-4, "empirical 12C charge radius"),
        (5.48, 1.0e-3, "empirical Hoyle M(E0) matrix element"),
    ]
    forbidden_step8b_anchors = [
        (127.6193, 1.0e-3, "empirical 16O total binding"),
        (7.1619, 5.0e-4, "empirical 16O alpha separation S_alpha"),
        (14.4366, 5.0e-4, "empirical 16O 4-alpha binding"),
        (2.6991, 5.0e-4, "empirical 16O charge radius"),
        (6.0494, 5.0e-4, "empirical 16O 0_2+ excitation"),
        (6.1299, 5.0e-4, "empirical 16O 3_1- excitation"),
        (6.9171, 5.0e-4, "empirical 16O 2_1+ excitation"),
        (7.1169, 5.0e-4, "empirical 16O 1_1- excitation"),
        (3.55, 5.0e-4, "empirical 16O M(E0) matrix element"),
        (165.0, 1.0e-2, "empirical 12C(alpha,gamma)16O S(300 keV) factor"),
    ]

    for py_file in active_chain_files:
        py_src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(py_src, filename=str(py_file))
        is_bvp = py_file.name == "refractive_color_ring_bvp.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id.lower() not in forbidden_g_names, (
                    f"Forbidden Newtonian-G or phenomenological identifier '{node.id}' in {py_file}:{node.lineno}"
                )
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                lineno = getattr(node, "lineno", 0)
                if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                    raise AssertionError(f"Forbidden Newtonian G constant {val} in {py_file}:{lineno}")
                if is_bvp and lineno >= 8999:
                    for ref_v, tol, desc in forbidden_step7_anchors:
                        if abs(abs(val) - ref_v) < tol:
                            raise AssertionError(f"Forbidden {desc} literal {val} at line {lineno}")
                if is_bvp and lineno >= 11523:
                    for ref_v, tol, desc in forbidden_step8a_anchors:
                        if abs(abs(val) - ref_v) < tol:
                            raise AssertionError(f"Forbidden {desc} literal {val} at line {lineno}")
                if is_bvp and lineno >= 13990:
                    for ref_v, tol, desc in forbidden_step8b_anchors:
                        if abs(abs(val) - ref_v) < tol:
                            raise AssertionError(f"Forbidden {desc} literal {val} at line {lineno}")

    # 2. Verify continuum JSON archives (Steps 3, 4, 5, 6, 7, 8A, 8B) and derivation documents
    for step_tag in ("3", "4", "5", "6", "7", "8a", "8b"):
        jp = ROOT / f"step{step_tag}_continuum_results.json"
        assert jp.exists() and jp.stat().st_size > 10000, f"Missing or incomplete {jp.name}"
        json.loads(jp.read_text(encoding="utf-8"))

    for doc_name in (
        "spsft_step1_to_step4_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step5_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step6_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step7_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step8a_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step8b_zero_g_uncertainty_derivation.md",
    ):
        dp = ROOT / doc_name
        assert dp.exists() and dp.stat().st_size > 20000, f"Missing or incomplete {doc_name}"

    data7 = json.loads((ROOT / "step7_continuum_results.json").read_text(encoding="utf-8"))
    data8a = json.loads((ROOT / "step8a_continuum_results.json").read_text(encoding="utf-8"))
    data8b = json.loads((ROOT / "step8b_continuum_results.json").read_text(encoding="utf-8"))

    guar7 = data7["principles_and_exactness_guarantees"]
    assert len(guar7) == 10 and all(v is True for v in guar7.values())
    guar8a = data8a["principles_and_exactness_guarantees"]
    assert len(guar8a) == 12 and all(v is True for v in guar8a.values())
    guar8b = data8b["principles_and_exactness_guarantees"]
    assert len(guar8b) == 13 and all(v is True for v in guar8b.values())

    fine7 = data7["continuum_fine_grid_results"]
    fine8a = data8a["continuum_fine_grid_results"]
    fine8b = data8b["continuum_fine_grid_results"]

    # 3. Exact cross-step traceability check across Step 7, Step 8A, and Step 8B fine-grid foundations
    shared_foundation_keys = (
        "kappa_unc_qcd_qed_j_inv_m",
        "alpha_em_inv_3loop",
        "m_proton_phys_mev",
        "m_neutron_phys_mev",
        "sigma_pi_n_feynman_hellmann_mev",
        "c1_chiral_gev_inv",
        "c3_delta_gev_inv",
        "c4_delta_gev_inv",
        "deuteron_2h_binding_energy_mev",
    )
    for key in shared_foundation_keys:
        v7 = float(fine7[key])
        v8a = float(fine8a[key])
        v8b = float(fine8b[key])
        assert abs(v8a - v7) / max(abs(v7), 1.0e-99) < 1.0e-15, f"Drift on {key}: step7={v7}, step8a={v8a}"
        assert abs(v8b - v7) / max(abs(v7), 1.0e-99) < 1.0e-15, f"Drift on {key}: step7={v7}, step8b={v8b}"

    shared_alpha_keys = (
        "alpha_4he_cluster_b_star_fm",
        "alpha_4he_cluster_binding_energy_mev",
        "alpha_4he_cluster_mass_phys_mev",
        "alpha_4he_cluster_matter_radius_rm_fm",
        "alpha_4he_cluster_charge_radius_rc_fm",
    )
    for key in shared_alpha_keys:
        va = float(fine8a[key])
        vb = float(fine8b[key])
        assert abs(vb - va) / max(abs(va), 1.0e-99) < 1.0e-12, f"Alpha cluster drift on {key}: 8A={va}, 8B={vb}"

    # 4. Step 8B physics, Dirac 16x16 SLS/ALS, AQCM 12C, T_d selection zeros, 16O, 12C+alpha, & Zero-G WEP checks
    diag8b = fine8b["detailed_step8b_diagnostics"]
    ucom_params = diag8b["microscopic_ucom_bbg_obhf_dbhf_so_als_3n_parameters"]
    assert ucom_params["c_d_phenomenological_contact"] == 0.0
    assert ucom_params["c_e_phenomenological_contact"] == 0.0

    assert fine8b["dirac_16dim_sls_als_max_err"] < 1.0e-7
    assert fine8b["aqcm_12c_p32_subshell_ls_err"] < 5.0e-4
    assert fine8b["tetrahedral_16o_closed_shell_nho_err"] < 1.0e-3

    mg8b = data8b["multigrid_and_regulator_convergence_audit"]
    assert len(mg8b) == 3
    assert [g["grid_n_r"] for g in mg8b] == [450, 550, 750]
    for g in [fine8b, *mg8b]:
        assert g["dirac_16dim_sls_als_max_err"] < 1.0e-7
        assert g["aqcm_12c_p32_subshell_ls_err"] < 5.0e-4
        assert g["tetrahedral_16o_closed_shell_nho_err"] < 1.0e-3

        assert g["c12_aqcm_01plus_bound"] is True
        assert g["c12_aqcm_21plus_bound"] is True
        assert g["c12_aqcm_02plus_resonant_above_3alpha"] is True
        assert g["c12_aqcm_spin_orbit_binding_gain_mev"] > 0.20
        assert g["c12_aqcm_spin_orbit_21plus_splitting_gain_mev"] > 0.05

        assert g["o16_td_forbidden_2plus_max_norm_eig"] < 1.0e-13
        assert g["o16_td_forbidden_1minus_max_norm_eig"] < 1.0e-13
        assert g["o16_td_forbidden_3plus_max_norm_eig"] < 1.0e-13

        assert g["o16_01plus_bound"] is True
        assert 115.0 < g["o16_01plus_binding_energy_mev"] < 138.0
        assert g["o16_01plus_4alpha_binding_mev"] > 25.0
        assert g["o16_01plus_alpha_separation_s_alpha_mev"] > 15.0
        assert 2.50 < g["o16_01plus_charge_radius_rc_fm"] < 2.80

        assert 0.0 < g["o16_31minus_octupole_excitation_energy_mev"] < g["o16_11minus_dipole_excitation_energy_mev"]
        assert 0.0 < g["o16_02plus_coexistence_excitation_energy_mev"] < g["o16_21plus_coexistence_excitation_energy_mev"]
        assert g["o16_02plus_coexistence_matter_radius_rm_fm"] > g["o16_01plus_matter_radius_rm_fm"]
        assert g["o16_02plus_to_gs_monopole_me0_efm2"] > 3.0

        assert g["alpha_12c_asymptotic_11p2fm_overlap_match_err"] < 1.0e-2
        assert abs(g["alpha_12c_delta_phys_0plus_gamow_0p3mev_deg"]) < 1.0
        assert abs(g["alpha_12c_delta_phys_1minus_gamow_0p3mev_deg"]) < 1.0
        assert g["alpha_12c_no_gamow_window_resonance_below_0p55mev"] is True

        assert g["b16_16o_total_mass_defect_equivalence_rel_err"] < 1.0e-11
        assert g["b16_quadruple_alpha_mass_defect_equivalence_rel_err"] < 1.0e-11
        assert g["b16_alpha_capture_12c_alpha_equivalence_rel_err"] < 1.0e-11
        assert g["b16_02plus_4p4h_excitation_equivalence_rel_err"] < 1.0e-11
        assert abs(g["o16_td_intrinsic_q2_unc_over_mass_fm2"]) < 1.0e-13
        assert g["o16_4p4h_prolate_q2_unc_over_mass_fm2"] > 1.0

    tiers16 = diag8b["sector2_doubly_magic_16o_shell_and_4p4h_coexistence"]["tier_convergence_ledger"]
    assert len(tiers16) == 3
    assert tiers16[0]["n_configs"] == 6 and tiers16[1]["n_configs"] == 14 and tiers16[2]["n_configs"] == 22
    assert tiers16[0]["b_01plus_mev"] < tiers16[1]["b_01plus_mev"] <= tiers16[2]["b_01plus_mev"] + 1.0e-9

    # 5. Runtime algebraic Dirac 16x16, AQCM shell, bi-octahedral SO(3) cubature, 320-dim A=5, 64-dim 3N, & Step 1 checks
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from cufd.benchmarks.refractive_color_ring_bvp import (
        _build_step8b_bi_octahedral_so3_cubature,
        _verify_step6_2site_6quark_instanton_and_spin_operators,
        _verify_step7_3body_fock_and_dirac_identities,
        _verify_step8a_a5_320dim_fock_identity,
        _verify_step8b_dirac_16dim_sls_als_and_shell_identities,
        evaluate_step1_2d_refractive_ring_and_traceability,
    )

    alg8b_rt = _verify_step8b_dirac_16dim_sls_als_and_shell_identities({"al": 0.196})
    rot_so3, w_so3 = _build_step8b_bi_octahedral_so3_cubature(8, 9)
    err_a5_320 = _verify_step8a_a5_320dim_fock_identity()
    alg7 = _verify_step7_3body_fock_and_dirac_identities()
    alg6 = _verify_step6_2site_6quark_instanton_and_spin_operators(3.0)
    s1 = evaluate_step1_2d_refractive_ring_and_traceability()

    assert alg8b_rt["dirac_16dim_sls_als_max_err"] < 1.0e-7
    assert alg8b_rt["aqcm_12c_p32_subshell_ls_err"] < 5.0e-4
    assert alg8b_rt["tetrahedral_16o_closed_shell_nho_err"] < 1.0e-3
    assert rot_so3.shape == (1440, 3, 3) and abs(float(w_so3.sum()) - 1.0) < 1.0e-14
    assert err_a5_320 < 1.0e-13
    assert alg7["fujita_miyazawa_64dim_fock_equivalence_err"] < 1.0e-14
    assert abs(alg6["c_inst_isoscalar_i0"] - 2.0 / 3.0) < 1.0e-14
    assert abs(alg6["c_inst_isovector_i1"] - 4.0 / 9.0) < 1.0e-14
    assert isinstance(s1, dict) and len(s1) > 0

    # 6. Verify untouched isolation of frozen prior checkpoints & byte-identical Steps 1–8A lines 1..13989
    scratch_parent = ROOT.parent
    frozen_line_counts = {
        "CUFD_subatomic_5": 13993,
        "CUFD_subatomic_4": 11525,
        "CUFD_subatomic_3": 8997,
        "CUFD_subatomic_2": 7360,
        "CUFD_subatomic": 3732,
    }
    bvp_lines_active = bvp_path.read_text(encoding="utf-8").splitlines()
    assert len(bvp_lines_active) >= 16388, f"Expected >= 16388 lines in active solver, got {len(bvp_lines_active)}"
    if (scratch_parent / "CUFD_subatomic_4").exists() and not (ROOT / "run_all_tests.py").exists():
        for folder_name, expected_lines in frozen_line_counts.items():
            frozen_bvp = scratch_parent / folder_name / "cufd" / "benchmarks" / "refractive_color_ring_bvp.py"
            if frozen_bvp.exists() and frozen_bvp.resolve() != bvp_path.resolve():
                flines = frozen_bvp.read_text(encoding="utf-8").splitlines()
                assert len(flines) == expected_lines, (
                    f"Frozen checkpoint {folder_name} modified: expected {expected_lines} lines, got {len(flines)}"
                )
                if folder_name == "CUFD_subatomic_5":
                    assert bvp_lines_active[:13989] == flines[:13989], (
                        "Lines 1..13989 of active Step 8B solver differ from frozen Step 8A checkpoint!"
                    )
                if folder_name == "CUFD_subatomic_4":
                    assert bvp_lines_active[:11522] == flines[:11522], (
                        "Lines 1..11522 of active Step 8B solver differ from frozen Step 7 checkpoint!"
                    )

    print(f"[OK] Verified CUFD Steps 1–8B foundation, Zero-G WEP closure, and frozen checkpoint isolation in {ROOT}")


if __name__ == "__main__":
    main()
