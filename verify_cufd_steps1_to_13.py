"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor audit suite for CUFD Steps 1–13:
Validates Steps 1–12 via `verify_cufd_steps1_to_12.main()` plus CUFD Step 13's Goldflam–Wilets
coherent domain-wall CM recoil, 4D once-subtracted Cottingham proton–neutron mass splitting and
free-neutron beta-decay completion, chiral 3N Fujita–Miyazawa spin-orbit AQCM Carbon-12, zero-parameter
spherical HFB + QRPA-SOE open-shell isotopic chains (Ca A=40–52, 56Ni/56Fe, Sn A=100–132), and
exterior zero-G Weak Equivalence Principle (WEP) closure across nucleons and open-shell nuclei.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import verify_cufd_steps1_to_12

    verify_cufd_steps1_to_12.main()

    s13_py = ROOT / "cufd" / "benchmarks" / "cufd_step13_cm_cottingham_aqcm_hfb.py"
    assert s13_py.exists(), f"Missing {s13_py}"

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit on Step 13 solver
    forbidden_names = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "skyrme_t0",
        "skyrme_t3",
        "gogny_d1s",
        "sly4",
        "dd_me2",
        "fsu_gold",
        "m_nucleon_anchor_mev",
    }
    forbidden_step13_literals = [
        (938.272, 1.0e-2, "empirical PDG proton mass"),
        (939.565, 1.0e-2, "empirical PDG neutron mass"),
        (1.29333, 5.0e-4, "empirical PDG neutron-proton mass difference"),
        (878.4, 5.0e-2, "empirical PDG neutron beta-decay lifetime"),
        (92.162, 1.0e-2, "empirical AME2020 12C binding"),
        (361.896, 1.0e-2, "empirical AME2020 42Ca binding"),
        (380.960, 1.0e-2, "empirical AME2020 44Ca binding"),
        (483.996, 1.0e-2, "empirical AME2020 56Ni binding"),
        (492.259, 1.0e-2, "empirical AME2020 56Fe binding"),
        (825.300, 1.0e-2, "empirical AME2020 100Sn binding"),
        (953.529, 1.0e-2, "empirical AME2020 112Sn binding"),
        (1020.546, 1.0e-2, "empirical AME2020 120Sn binding"),
        (1.321, 5.0e-4, "empirical 120Sn 3-point pairing gap"),
    ]
    src13 = s13_py.read_text(encoding="utf-8")
    tree13 = ast.parse(src13, filename=str(s13_py))
    for node in ast.walk(tree13):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_names, (
                f"Forbidden identifier '{node.id}' in {s13_py}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            lineno = getattr(node, "lineno", 0)
            if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {s13_py}:{lineno}")
            for ref_v, tol, desc in forbidden_step13_literals:
                if abs(abs(val) - ref_v) < tol:
                    raise AssertionError(f"Forbidden {desc} literal {val} in {s13_py}:{lineno}")

    # 2. Verify Step 13 continuum JSON archive and derivation document
    jp13 = ROOT / "step13_continuum_results.json"
    assert jp13.exists() and jp13.stat().st_size > 12000, f"Missing or incomplete {jp13.name}"
    doc13 = ROOT / "spsft_step1_to_step13_zero_g_uncertainty_derivation.md"
    assert doc13.exists() and doc13.stat().st_size > 18000, f"Missing or incomplete {doc13.name}"

    data5 = json.loads((ROOT / "step5_continuum_results.json").read_text(encoding="utf-8"))
    data12 = json.loads((ROOT / "step12_continuum_results.json").read_text(encoding="utf-8"))
    data13 = json.loads(jp13.read_text(encoding="utf-8"))
    guar13 = data13["principles_and_exactness_guarantees"]
    assert len(guar13) == 12 and all(v is True for v in guar13.values())

    fine5 = data5["continuum_fine_grid_results"]
    fine12 = data12["continuum_fine_grid_results"]
    fine13 = data13["continuum_fine_grid_results"]
    mg13 = data13["multigrid_and_regulator_convergence_audit"]
    assert len(mg13) == 3
    assert [g["grid_n_r"] for g in mg13] == [450, 550, 750]

    # 3. Exact cross-step traceability between Step 5, Step 12, and Step 13
    for key in ("kappa_unc_qcd_qed_j_inv_m", "alpha_em_inv_3loop"):
        v12 = float(fine12[key])
        v13 = float(fine13[key])
        assert abs(v13 - v12) / max(abs(v12), 1.0e-99) < 1.0e-9, f"Drift on {key}: step12={v12}, step13={v13}"

    assert abs(float(fine13["m_proton_step5_unprojected_mev"]) - float(fine5["baryon_octet_phys_mev"]["p"])) < 1.0e-6
    assert abs(float(fine13["dm_np_step5_static_em_mev"]) - float(fine5["phys_mn_minus_mp_mev"])) < 1.0e-6
    assert abs(float(fine13["ca40_hfb_qrpa_binding_mev"]) - float(fine12["ca40_binding_soe_rpa_mev"])) < 1.0e-5
    assert abs(float(fine13["ca48_hfb_qrpa_binding_mev"]) - float(fine12["ca48_binding_soe_rpa_mev"])) < 1.0e-5
    assert abs(float(fine13["sn132_hfb_qrpa_binding_mev"]) - float(fine12["sn132_binding_soe_rpa_mev"])) < 1.0e-5

    # 4. Step 13 3-grid continuum physics & mathematical identities
    ame_open_ref = {
        "ca40": 342.052,
        "ca42": 361.896,
        "ca44": 380.960,
        "ca46": 398.775,
        "ca48": 415.991,
        "ca52": 438.328,
        "ni56": 483.996,
        "fe56": 492.259,
        "sn100": 825.300,
        "sn112": 953.529,
        "sn120": 1020.546,
        "sn124": 1049.963,
        "sn132": 1102.840,
    }
    for idx_g, g in enumerate([fine13, *mg13]):
        # Algebraic & Parseval identities:
        assert g["dirac_4x4_compton_t1_t2_max_err"] < 1.0e-13
        assert g["cottingham_static_coulomb_limit_rel_err"] < 1.0e-10
        assert g["wigner_3j_pairing_closure_max_err"] < 1.0e-14
        assert g["single_shell_seniority_bcs_rel_err"] < 1.0e-11
        assert g["max_wall_parseval_rel_err"] < 1.0e-3
        assert g["lam0_brink_recovery_rel_err"] < 1.0e-7
        assert g["step12_doubly_magic_nested_max_diff_mev"] < 1.0e-5
        assert g["max_hfb_particle_number_err"] < 1.0e-9

        # Sector 1: Nucleon CM recoil + 4D Cottingham + Free-Neutron beta-decay
        assert abs(float(g["m_proton_step13_mev"]) - 938.2721) / 938.2721 < 0.005
        assert abs(float(g["m_neutron_step13_mev"]) - 939.5654) / 939.5654 < 0.005
        assert abs(float(g["dm_np_step13_mev"]) - 1.29333) / 1.29333 < 0.025
        assert 830.0 < float(g["tau_n_step13_sec"]) < 940.0
        assert float(g["dbeta_m1_p_minus_n_1e4_fm3"]) < 0.0
        assert float(g["dm_sub_cottingham_p_minus_n_mev"]) > 0.0

        # Sector 2: Coupled 3alpha + AQCM + Chiral 3N-FM Spin-Orbit + SOE-RPA 12C
        assert float(g["c12_aqcm_01plus_binding_mev"]) > float(g["c12_pure_3alpha_binding_mev"])
        assert float(g["c12_aqcm_spin_orbit_gain_mev"]) > 2.5
        assert 82.0 < float(g["c12_aqcm_01plus_binding_mev"]) < 95.0
        assert 3.5 < float(g["c12_21plus_ex_aqcm_mev"]) < 5.2
        assert 0.0 < float(g["c12_hoyle_erel_3alpha_mev"]) < 5.5
        assert float(g["c12_hoyle_me0_efm2"]) > 2.5

        # Sector 3: Spherical HFB + QRPA-SOE open-shell isotopic chains
        assert float(g["ca44_delta_n_mev"]) > 1.0
        assert float(g["ca48_delta_n_mev"]) == 0.0
        assert float(g["ca52_delta_n_mev"]) == 0.0
        assert float(g["fe56_delta_p_mev"]) > 0.6 and float(g["fe56_delta_n_mev"]) > 0.5
        assert float(g["fe56_minus_ni56_binding_gain_mev"]) > 5.0
        assert float(g["ni56_to_fe56_double_ec_q_mev"]) > 2.5
        assert float(g["sn100_delta_n_mev"]) == 0.0
        assert float(g["sn132_delta_n_mev"]) == 0.0
        assert 0.9 < float(g["sn120_delta_n_mev"]) < 1.7

        rel_tol = 0.06 if idx_g in (0, 3) else 0.10
        rel_errs = []
        for tag, b_ame in ame_open_ref.items():
            b_pred = float(g[f"{tag}_hfb_qrpa_binding_mev"])
            re_i = abs(b_pred - b_ame) / b_ame
            rel_errs.append(re_i)
            assert re_i < rel_tol, (
                f"{tag} HFB+QRPA binding {b_pred:.2f} outside {rel_tol*100:.0f}% of AME2020 {b_ame:.2f}"
            )
        if idx_g in (0, 3):
            assert sum(rel_errs) / len(rel_errs) < 0.025

        # Sector 4: Exterior zero-G WEP closure
        assert float(g["b12_aqcm_3alpha_wep_rel_err"]) < 1.0e-12
        assert float(g["b56_56fe_wep_rel_err"]) < 1.0e-11
        assert float(g["b120_120sn_wep_rel_err"]) < 1.0e-11
        assert float(g["max_step13_wep_rel_err"]) < 1.0e-9

    # 5. Live runtime check of Step 13 Dirac Compton, Wigner 3j pairing & Seniority BCS identities
    from cufd.benchmarks.cufd_step13_cm_cottingham_aqcm_hfb import (
        _verify_step13_cottingham_aqcm_and_hfb_algebra,
    )

    alg13_rt = _verify_step13_cottingham_aqcm_and_hfb_algebra()
    assert alg13_rt["dirac_4x4_compton_t1_t2_max_err"] < 1.0e-13
    assert alg13_rt["cottingham_static_coulomb_limit_rel_err"] < 1.0e-10
    assert alg13_rt["wigner_3j_pairing_closure_max_err"] < 1.0e-14
    assert alg13_rt["single_shell_seniority_bcs_rel_err"] < 1.0e-11

    print(
        f"[OK] Verified CUFD Steps 1–13 Continuum Tower, Goldflam–Wilets Wall Recoil, "
        f"4D Subtracted Cottingham ΔM_np & τ_n, Chiral 3N-SO AQCM 12C, Open-Shell HFB+QRPA "
        f"(Ca, 56Fe/56Ni, Sn) & Zero-G WEP Closure in {ROOT}"
    )


if __name__ == "__main__":
    main()
