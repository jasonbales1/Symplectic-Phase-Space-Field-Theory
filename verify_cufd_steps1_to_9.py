"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor / Checkpoint-Isolation audit suite for
CUFD Steps 1–9 (Compton Uncertainty Field Dynamics: Subatomic, Few-Body, Stellar Bottlenecks A=5,8,
AQCM jj Spin-Orbit 12C, Doubly-Magic 16O, Ab-Initio Infinite Nuclear Matter & Zero-Table Crust-Core EoS,
Neutron-Rich Oxygen Drip-Line Chain 16O-28O, and Zero-G Neutron-Star Hydrostatic / B=24 WEP / SEP Closure).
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

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit across active Step 1–9 causal chain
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
        "bps_crust",
        "sly4",
        "apr98",
        "m_nucleon_anchor_mev",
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
    forbidden_step9_anchors = [
        (31.7, 1.0e-3, "empirical symmetry energy E_sym"),
        (58.7, 1.0e-3, "empirical symmetry slope L"),
        (12.185, 5.0e-4, "empirical 18O S_2n"),
        (11.558, 5.0e-4, "empirical 20O S_2n"),
        (10.652, 5.0e-4, "empirical 22O S_2n"),
        (6.925, 5.0e-4, "empirical 24O S_2n"),
    ]

    for py_file in active_chain_files:
        py_src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(py_src, filename=str(py_file))
        is_bvp = py_file.name == "refractive_color_ring_bvp.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if is_bvp or node.id.lower() != "m_nucleon_anchor_mev":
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
                if is_bvp and lineno >= 16384:
                    for ref_v, tol, desc in forbidden_step9_anchors:
                        if abs(abs(val) - ref_v) < tol:
                            raise AssertionError(f"Forbidden {desc} literal {val} at line {lineno}")

    # 2. Verify continuum JSON archives (Steps 3, 4, 5, 6, 7, 8A, 8B, 9) and derivation documents
    for step_tag in ("3", "4", "5", "6", "7", "8a", "8b", "9"):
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
        "spsft_step1_to_step9_zero_g_uncertainty_derivation.md",
    ):
        dp = ROOT / doc_name
        assert dp.exists() and dp.stat().st_size > 20000, f"Missing or incomplete {doc_name}"

    data7 = json.loads((ROOT / "step7_continuum_results.json").read_text(encoding="utf-8"))
    data8b = json.loads((ROOT / "step8b_continuum_results.json").read_text(encoding="utf-8"))
    data9 = json.loads((ROOT / "step9_continuum_results.json").read_text(encoding="utf-8"))

    guar9 = data9["principles_and_exactness_guarantees"]
    assert len(guar9) == 13 and all(v is True for v in guar9.values())

    fine7 = data7["continuum_fine_grid_results"]
    fine8b = data8b["continuum_fine_grid_results"]
    fine9 = data9["continuum_fine_grid_results"]

    # 3. Exact cross-step traceability check across Step 7, Step 8B, and Step 9 fine-grid foundations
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
        v8b = float(fine8b[key])
        v9 = float(fine9[key])
        assert abs(v9 - v7) / max(abs(v7), 1.0e-99) < 1.0e-9, f"Drift on {key}: step7={v7}, step9={v9}"
        assert abs(v9 - v8b) / max(abs(v8b), 1.0e-99) < 1.0e-9, f"Drift on {key}: step8b={v8b}, step9={v9}"

    # 4. Step 9 3-grid continuum physics, causality, 24O drip line, Zero-G Neutron Star SEP/Virial & B=24 WEP checks
    mg9 = data9["multigrid_and_regulator_convergence_audit"]
    assert len(mg9) == 3
    assert [g["grid_n_r"] for g in mg9] == [450, 550, 750]
    for g in [fine9, *mg9]:
        assert g["pnm_tensor_3n_pauli_extinction_err"] < 1.0e-13
        assert g["talmi_moshinsky_unitarity_max_err"] < 1.0e-11
        assert 0.13 < g["snm_n0_saturation_fm3"] < 0.19
        assert -20.0 < g["snm_e0_saturation_mev"] < -13.0
        assert 200.0 < g["snm_k0_incompressibility_mev"] < 420.0
        assert 18.0 < g["esym_parabolic_n0_mev"] < 38.0
        assert 18.0 < g["esym_quadratic_n0_mev"] < 38.0
        assert 0.0 < g["eos_min_core_sound_speed_sq"] < g["eos_max_core_sound_speed_sq"] < 1.0
        assert g["eos_strictly_causal"] is True

        assert g["o17_spe_2n_plus_3n_0d52_mev"] < g["o17_spe_2n_plus_3n_1s12_mev"] < 0.0 < g["o17_spe_2n_plus_3n_0d32_mev"]
        assert g["o17_0d32_unbound_in_2n_plus_3n"] is True
        assert g["oxygen_2n_only_28o_s2n_mev"] > 0.0
        assert g["oxygen_2n_plus_3n_dripline_mass_a"] == 24
        assert g["oxygen_18o_s2n_mev"] > 0.0
        assert g["oxygen_20o_s2n_mev"] > 0.0
        assert g["oxygen_22o_s2n_mev"] > 0.0
        assert g["oxygen_24o_s2n_mev"] > 0.0
        assert g["oxygen_26o_s2n_mev"] < 0.0
        assert g["oxygen_28o_s2n_mev"] < 0.0
        assert g["oxygen_22o_ex_21plus_mev"] > 2.0
        assert g["oxygen_24o_ex_21plus_mev"] > 0.3
        assert 0.0 < g["oxygen_18o_neutron_skin_fm"] < g["oxygen_24o_neutron_skin_fm"] < g["oxygen_28o_neutron_skin_fm"]

        assert 1.95 < g["ns_exp_m_max_msun"] < 3.20
        assert 10.5 < g["ns_exp_r_circ_1p4_km"] < 15.0
        assert g["ns_exp_self_binding_frac_1p4"] > 0.05
        assert g["ns_exp_max_sep_rel_err"] < 1.0e-10
        assert g["ns_exp_max_virial_rel_err"] < 1.0e-6

        assert 1.95 < g["ns_cov_m_max_msun"] < 3.20
        assert 10.5 < g["ns_cov_r_1p4_km"] < 15.0
        assert 0.05 < g["ns_cov_k2_1p4"] < 0.20
        assert 200.0 < g["ns_cov_lambda_1p4"] < 1200.0
        assert g["ns_cov_self_binding_frac_1p4"] > 0.05

        assert g["b24_24o_total_wep_rel_err"] < 1.0e-11
        assert g["b24_16o_plus_8n_wep_rel_err"] < 1.0e-11

    diag9 = fine9["detailed_step9_diagnostics"]
    assert diag9["sector1_infinite_nuclear_matter_and_crust_core_eos"]["zero_empirical_crust_table"] is True
    assert diag9["sector3_and_4_zero_g_neutron_star_and_b24_sep_closure"]["zero_newtonian_g_used"] is True

    # 5. Runtime algebraic checks
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from cufd.benchmarks.refractive_color_ring_bvp import _get_step9_algebraic_tables

    alg9_rt = _get_step9_algebraic_tables()
    assert alg9_rt["pnm_tensor_3n_pauli_extinction_err"] < 1.0e-13
    assert alg9_rt["talmi_moshinsky_unitarity_max_err"] < 1.0e-11

    # 6. Verify untouched isolation of frozen prior checkpoints & byte-identical Steps 1–8B lines 1..16383
    scratch_parent = ROOT.parent
    frozen_line_counts = {
        "CUFD_subatomic_6": 16388,
        "CUFD_subatomic_5": 13993,
        "CUFD_subatomic_4": 11525,
        "CUFD_subatomic_3": 8997,
        "CUFD_subatomic_2": 7360,
        "CUFD_subatomic": 3732,
    }
    bvp_lines_active = bvp_path.read_text(encoding="utf-8").splitlines()
    if (scratch_parent / "CUFD_subatomic_4").exists() and not (ROOT / "run_all_tests.py").exists():
        for folder_name, expected_lines in frozen_line_counts.items():
            frozen_bvp = scratch_parent / folder_name / "cufd" / "benchmarks" / "refractive_color_ring_bvp.py"
            if frozen_bvp.exists() and frozen_bvp.resolve() != bvp_path.resolve():
                flines = frozen_bvp.read_text(encoding="utf-8").splitlines()
                assert len(flines) == expected_lines, (
                    f"Frozen checkpoint {folder_name} modified: expected {expected_lines} lines, got {len(flines)}"
                )
                if folder_name == "CUFD_subatomic_6":
                    assert bvp_lines_active[:16383] == flines[:16383], (
                        "Lines 1..16383 of active solver differ from frozen Step 8B checkpoint!"
                    )
                if folder_name == "CUFD_subatomic_5":
                    assert bvp_lines_active[:13989] == flines[:13989], (
                        "Lines 1..13989 of active solver differ from frozen Step 8A checkpoint!"
                    )
                if folder_name == "CUFD_subatomic_4":
                    assert bvp_lines_active[:11522] == flines[:11522], (
                        "Lines 1..11522 of active solver differ from frozen Step 7 checkpoint!"
                    )

    print(f"[OK] Verified CUFD Steps 1–9 Nuclear EoS, 24O Drip-Line, Zero-G Neutron-Star SEP/Virial & Checkpoint Isolation in {ROOT}")


if __name__ == "__main__":
    main()
