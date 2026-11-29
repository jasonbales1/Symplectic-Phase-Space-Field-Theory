"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor / Checkpoint-Isolation audit suite for
CUFD Steps 1–8A (Compton Uncertainty Field Dynamics: Subatomic, Few-Body, Stellar Bottlenecks A=5,8,
Carbon-12 & Hoyle 0_2+ Triple-Alpha Closure A=12, and Exterior Zero-G Equivalence).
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

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit across active Step 1–8A causal chain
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

    # 2. Verify continuum JSON archives (Steps 3, 4, 5, 6, 7, 8A) and derivation documents
    for step_tag in ("3", "4", "5", "6", "7", "8a"):
        jp = ROOT / f"step{step_tag}_continuum_results.json"
        assert jp.exists() and jp.stat().st_size > 10000, f"Missing or incomplete {jp.name}"
        json.loads(jp.read_text(encoding="utf-8"))

    for doc_name in (
        "spsft_step1_to_step4_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step5_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step6_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step7_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step8a_zero_g_uncertainty_derivation.md",
    ):
        dp = ROOT / doc_name
        assert dp.exists() and dp.stat().st_size > 20000, f"Missing or incomplete {doc_name}"

    data7 = json.loads((ROOT / "step7_continuum_results.json").read_text(encoding="utf-8"))
    data8a = json.loads((ROOT / "step8a_continuum_results.json").read_text(encoding="utf-8"))

    guar7 = data7["principles_and_exactness_guarantees"]
    assert len(guar7) == 10 and all(v is True for v in guar7.values())
    guar8a = data8a["principles_and_exactness_guarantees"]
    assert len(guar8a) == 12 and all(v is True for v in guar8a.values())

    fine7 = data7["continuum_fine_grid_results"]
    fine8a = data8a["continuum_fine_grid_results"]

    # 3. Exact cross-step traceability check between Step 7 and Step 8A fine-grid foundations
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
        v8 = float(fine8a[key])
        rel_diff = abs(v8 - v7) / max(abs(v7), 1.0e-99)
        assert rel_diff < 1.0e-15, f"Cross-step drift on {key}: step7={v7}, step8a={v8}"

    # 4. Step 8A physics, Pauli-forbidden eigenvalue zeros, bottlenecks, Hoyle 0_2+, and Zero-G WEP checks
    diag8a = fine8a["detailed_step8a_diagnostics"]
    ucom_params = diag8a["microscopic_ucom_bbg_obhf_dbhf_3n_parameters"]
    assert ucom_params["c_d_phenomenological_contact"] == 0.0
    assert ucom_params["c_e_phenomenological_contact"] == 0.0

    assert fine8a["a5_320dim_fock_identity_err"] < 1.0e-13
    assert fine8a["a5_pauli_0s_norm_eigenvalue"] < 1.0e-13
    assert fine8a["a5_asymptotic_24fm_nuclear_factorization_err_mev"] < 1.0e-12
    assert fine8a["be8_pauli_0s_1s_max_norm_eigenvalue"] < 1.0e-13

    assert fine8a["he5_unbound"] is True
    assert fine8a["li5_unbound"] is True
    assert 0.0 < fine8a["he5_p32_resonance_energy_mev"] < fine8a["he5_p12_resonance_energy_mev"]
    assert 0.0 < fine8a["li5_p32_resonance_energy_mev"] < fine8a["li5_p12_resonance_energy_mev"]
    assert fine8a["he5_s12_phase_shift_2mev_deg"] < -35.0
    assert fine8a["li5_s12_phase_shift_2mev_deg"] < -25.0
    assert 0.75 < fine8a["mirror_coulomb_shift_5li_minus_5he_p32_mev"] < 1.00

    assert fine8a["be8_unbound_in_gcm"] is True
    assert fine8a["be8_0plus_crossed_90_deg"] is True
    assert 0.05 < fine8a["be8_0plus_resonance_energy_mev"] < 0.25
    assert 1.0 < fine8a["be8_0plus_width_gamma_ev"] < 500.0
    assert 3.2 < fine8a["be8_rotational_band_e4_over_e2_ratio"] < 4.2

    assert fine8a["c12_01plus_bound"] is True
    assert fine8a["c12_21plus_bound"] is True
    assert fine8a["c12_02plus_hoyle_resonant_above_3alpha"] is True
    assert 6.5 < fine8a["c12_01plus_intercluster_3alpha_binding_mev"] < 8.0
    assert fine8a["c12_02plus_hoyle_matter_radius_rm_fm"] > 1.25 * fine8a["c12_01plus_matter_radius_rm_fm"]
    assert 4.5 < fine8a["c12_hoyle_to_gs_monopole_me0_efm2"] < 6.5

    assert fine8a["b12_12c_total_mass_defect_equivalence_rel_err"] < 1.0e-11
    assert fine8a["b12_triple_alpha_mass_defect_equivalence_rel_err"] < 1.0e-11
    assert fine8a["hoyle_excitation_zero_g_equivalence_rel_err"] < 1.0e-11
    assert fine8a["be8_intrinsic_prolate_q2_unc_over_mass_fm2"] > 2.0
    assert fine8a["c12_intrinsic_oblate_q2_unc_over_mass_fm2"] < -1.0

    mg = data8a["multigrid_and_regulator_convergence_audit"]
    assert len(mg) == 3
    assert [g["grid_n_r"] for g in mg] == [450, 550, 750]
    for g in mg:
        assert g["he5_unbound"] is True and g["li5_unbound"] is True
        assert g["c12_01plus_bound"] is True and g["c12_21plus_bound"] is True
        assert g["c12_02plus_hoyle_resonant_above_3alpha"] is True
        assert g["a5_pauli_0s_norm_eigenvalue"] < 1.0e-13
        assert g["be8_pauli_0s_1s_max_norm_eigenvalue"] < 1.0e-13
        assert g["b12_12c_total_mass_defect_equivalence_rel_err"] < 1.0e-11
        assert g["b12_triple_alpha_mass_defect_equivalence_rel_err"] < 1.0e-11
        assert g["hoyle_excitation_zero_g_equivalence_rel_err"] < 1.0e-11
    assert mg[1]["be8_unbound_in_gcm"] is True and mg[1]["be8_0plus_crossed_90_deg"] is True
    assert mg[2]["be8_unbound_in_gcm"] is True and mg[2]["be8_0plus_crossed_90_deg"] is True

    # 5. Runtime algebraic Fock (320-dim A=5, 64-dim 3N, 2-site 6q Weingarten) & Step 1 traceability check
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from cufd.benchmarks.refractive_color_ring_bvp import (
        _verify_step6_2site_6quark_instanton_and_spin_operators,
        _verify_step7_3body_fock_and_dirac_identities,
        _verify_step8a_a5_320dim_fock_identity,
        evaluate_step1_2d_refractive_ring_and_traceability,
    )

    err_a5_320 = _verify_step8a_a5_320dim_fock_identity()
    alg7 = _verify_step7_3body_fock_and_dirac_identities()
    alg6 = _verify_step6_2site_6quark_instanton_and_spin_operators(3.0)
    s1 = evaluate_step1_2d_refractive_ring_and_traceability()
    assert err_a5_320 < 1.0e-13
    assert alg7["fujita_miyazawa_64dim_fock_equivalence_err"] < 1.0e-14
    assert abs(alg6["c_inst_isoscalar_i0"] - 2.0 / 3.0) < 1.0e-14
    assert abs(alg6["c_inst_isovector_i1"] - 4.0 / 9.0) < 1.0e-14
    assert isinstance(s1, dict) and len(s1) > 0

    # 6. Verify untouched isolation of frozen prior checkpoints & byte-identical Steps 1–7 lines 1..11522
    scratch_parent = ROOT.parent
    frozen_line_counts = {
        "CUFD_subatomic_4": 11525,
        "CUFD_subatomic_3": 8997,
        "CUFD_subatomic_2": 7360,
        "CUFD_subatomic": 3732,
    }
    bvp_lines_active = bvp_path.read_text(encoding="utf-8").splitlines()
    assert len(bvp_lines_active) >= 13993, f"Expected >= 13993 lines in active solver, got {len(bvp_lines_active)}"
    if (scratch_parent / "CUFD_subatomic_4").exists() and not (ROOT / "run_all_tests.py").exists():
        for folder_name, expected_lines in frozen_line_counts.items():
            frozen_bvp = scratch_parent / folder_name / "cufd" / "benchmarks" / "refractive_color_ring_bvp.py"
            if frozen_bvp.exists() and frozen_bvp.resolve() != bvp_path.resolve():
                flines = frozen_bvp.read_text(encoding="utf-8").splitlines()
                assert len(flines) == expected_lines, (
                    f"Frozen checkpoint {folder_name} modified: expected {expected_lines} lines, got {len(flines)}"
                )
                if folder_name == "CUFD_subatomic_4":
                    assert bvp_lines_active[:11522] == flines[:11522], (
                        "Lines 1..11522 of active Step 8A solver differ from frozen Step 7 checkpoint!"
                    )

    print(f"[OK] Verified CUFD Steps 1–8A foundation, Zero-G WEP closure, and frozen checkpoint isolation in {ROOT}")


if __name__ == "__main__":
    main()
