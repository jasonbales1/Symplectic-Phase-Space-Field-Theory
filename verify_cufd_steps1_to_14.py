"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor audit suite for CUFD Steps 1–14:
Validates Steps 1–13 via `verify_cufd_steps1_to_13.main()` plus CUFD Step 14's 18-baryon
coherent-wall CM projection, positive-definite relativistic Salpeter deuteron and few-body (A=2,3,4)
kinematics, subtracted Lippmann–Schwinger effective-range scattering and 2B MEC np->d gamma capture,
100% zero-anchor stiff Radau BBN closure, Lorentz-covariant (omega+rho) DBHF + non-double-counted
m>=3 spin-isospin RPA ring nuclear/hyperon EoS, GW170817 Horizonless Exponential Love Lambda_1.4,
and exterior zero-G WEP / macroscopic neutron-star SEP & virial closure.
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

    import verify_cufd_steps1_to_13

    verify_cufd_steps1_to_13.main()

    s14_py = ROOT / "cufd" / "benchmarks" / "cufd_step14_cm_deuteron_rpa_dbhf_eos.py"
    assert s14_py.exists(), f"Missing {s14_py}"

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit on Step 14 solver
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
        "apr98",
        "bps_crust",
        "m_nucleon_anchor_mev",
    }
    forbidden_step14_literals = [
        (938.272, 1.0e-2, "empirical PDG proton mass"),
        (939.565, 1.0e-2, "empirical PDG neutron mass"),
        (1.29333, 5.0e-4, "empirical PDG neutron-proton mass difference"),
        (2.22457, 1.0e-3, "empirical CODATA deuteron binding energy"),
        (2.1280, 5.0e-4, "empirical CODATA deuteron charge radius"),
        (23.740, 1.0e-2, "empirical singlet np scattering length"),
        (5.419, 2.0e-3, "empirical triplet np scattering length"),
        (334.2, 5.0e-2, "empirical thermal np->d gamma cross section"),
        (2.547, 1.0e-3, "empirical Cooke BBN 10^5 D/H"),
        (0.2453, 5.0e-4, "empirical Aver/PDG BBN Y_p"),
        (720.0, 1.0e-2, "empirical GW170817 Lambda_1.4 bound literal"),
    ]
    src14 = s14_py.read_text(encoding="utf-8")
    tree14 = ast.parse(src14, filename=str(s14_py))
    for node in ast.walk(tree14):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_names, (
                f"Forbidden identifier '{node.id}' in {s14_py}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            lineno = getattr(node, "lineno", 0)
            if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {s14_py}:{lineno}")
            for ref_v, tol, desc in forbidden_step14_literals:
                if abs(abs(val) - ref_v) < tol:
                    raise AssertionError(f"Forbidden {desc} literal {val} in {s14_py}:{lineno}")

    # 2. Verify Step 14 continuum JSON archive and derivation document
    jp14 = ROOT / "step14_continuum_results.json"
    assert jp14.exists() and jp14.stat().st_size > 12000, f"Missing or incomplete {jp14.name}"
    doc14 = ROOT / "spsft_step1_to_step14_zero_g_uncertainty_derivation.md"
    assert doc14.exists() and doc14.stat().st_size > 18000, f"Missing or incomplete {doc14.name}"

    data6 = json.loads((ROOT / "step6_continuum_results.json").read_text(encoding="utf-8"))
    data9 = json.loads((ROOT / "step9_continuum_results.json").read_text(encoding="utf-8"))
    data10 = json.loads((ROOT / "step10_continuum_results.json").read_text(encoding="utf-8"))
    data11 = json.loads((ROOT / "step11_continuum_results.json").read_text(encoding="utf-8"))
    data13 = json.loads((ROOT / "step13_continuum_results.json").read_text(encoding="utf-8"))
    data14 = json.loads(jp14.read_text(encoding="utf-8"))

    guar14 = data14["principles_and_exactness_guarantees"]
    assert len(guar14) == 12 and all(v is True for v in guar14.values())

    fine6 = data6["continuum_fine_grid_results"]
    fine9 = data9["continuum_fine_grid_results"]
    fine10 = data10["continuum_fine_grid_results"]
    fine11 = data11["continuum_fine_grid_results"]
    fine13 = data13["continuum_fine_grid_results"]
    fine14 = data14["continuum_fine_grid_results"]
    mg14 = data14["multigrid_and_regulator_convergence_audit"]
    assert len(mg14) == 3
    assert [g["grid_n_r"] for g in mg14] == [450, 550, 750]

    # 3. Exact cross-step traceability between Step 13 and Step 14 across fine + all 3 grids
    for key in (
        "kappa_unc_qcd_qed_j_inv_m",
        "alpha_em_inv_3loop",
        "m_proton_step13_mev",
        "m_neutron_step13_mev",
        "dm_np_step13_mev",
    ):
        v13 = float(fine13[key])
        v14 = float(fine14[key])
        assert abs(v14 - v13) / max(abs(v13), 1.0e-99) < 1.0e-9, f"Drift on {key}: step13={v13}, step14={v14}"

    # 4. Step 14 3-grid continuum physics, mathematical identities & systematic improvements over frozen Steps 6–11
    for idx_g, g in enumerate([fine14, *mg14]):
        # Algebraic & limiting identities:
        assert float(g["salpeter_taylor_o_p4_rel_err"]) < 1.0e-14
        assert float(g["lindhard_pi0_exact_vs_quad2d_rel_err"]) < 1.0e-12
        assert float(g["lorentz_4vector_current_hartree_cancellation_err"]) < 1.0e-13
        assert float(g["isospin_pn_nn_tau_trace_err"]) < 1.0e-14
        assert float(g["rpa_ring_ge3_cubic_scaling_rel_err"]) < 1.0e-12
        assert float(g["deuteron_nr_vs_step6_sl_diff_mev"]) < 1.0e-8
        assert float(g["ls_vs_numerov_ere_max_rel_err"]) < 1.0e-3
        assert float(g["thermal_m1_nr_ls_vs_numerov_rel_err"]) < 1.0e-3
        assert float(g["ward_takahashi_2b_pion_mec_max_rel_err"]) < 1.0e-13

        # Sector 1: Salpeter deuteron, Lippmann–Schwinger ERE, 2B MEC capture & Salpeter A=3,4
        assert g["deuteron_bound"] is True
        assert g["dinucleon_1s0_np_bound"] is False
        assert g["dinucleon_1s0_nn_bound"] is False
        assert 2.15 < float(g["deuteron_binding_salpeter_mev"]) < 2.50
        assert float(g["deuteron_dt_salpeter_mev"]) < -0.20
        assert 2.05 < float(g["deuteron_charge_radius_rd_fm"]) < 2.22
        assert 0.25 < float(g["deuteron_quadrupole_qd_fm2"]) < 0.30
        assert -42.0 < float(g["a_singlet_1s0_np_salpeter_fm"]) < -20.0
        assert -36.0 < float(g["a_singlet_1s0_nn_salpeter_fm"]) < -16.0
        assert 5.20 < float(g["a_triplet_3s1_np_salpeter_fm"]) < 5.75
        assert 5.5 < float(g["np_thermal_capture_mec_enhancement_pct"]) < 8.0
        assert 300.0 < float(g["np_thermal_capture_total_ia_plus_mec_mb"]) < 900.0
        assert 7.0 < float(g["triton_3h_binding_salpeter_mev"]) < 8.8
        assert 6.4 < float(g["helion_3he_binding_salpeter_mev"]) < 8.2
        assert 22.5 < float(g["he4_breathing_binding_salpeter_mev"]) < 28.5

        # Sector 2: 100% Zero-Anchor 10-state stiff Radau BBN
        assert 0.238 < float(g["bbn_y_p_he4"]) < 0.265
        assert 1.55 < float(g["bbn_d_over_h_1e5"]) < 2.65
        assert 0.85 < float(g["bbn_he3_over_h_1e5"]) < 1.25

        # Sector 3: Lorentz-covariant (omega+rho) DBHF + m>=3 Spin-Isospin RPA Ring EoS & Compact Stars
        assert 0.150 < float(g["snm_n0_saturation_fm3"]) < 0.170
        assert -19.0 < float(g["snm_e0_saturation_mev"]) < -15.0
        K_lim = 325.0 if idx_g in (0, 3) else 375.0
        assert 220.0 < float(g["snm_k0_incompressibility_mev"]) < K_lim
        assert 20.0 < float(g["esym_parabolic_n0_mev"]) < 32.0
        assert 35.0 < float(g["lsym_parabolic_n0_mev"]) < 75.0
        assert g["eos_strictly_causal"] is True
        assert 0.0 < float(g["eos_min_core_cs2"]) < float(g["eos_max_core_cs2"]) < 1.0
        assert float(g["ns_nuc_exp_m_max_msun"]) > 2.08
        assert 11.8 < float(g["ns_nuc_exp_r_circ_1p4_km"]) < 13.4
        assert float(g["ns_nuc_exp_lambda_1p4"]) < 720.0
        assert -36.0 < float(g["u_lambda_snm_n0_2b_plus_3b_mev"]) < -24.0
        assert float(g["u_sigma_minus_snm_n0_2b_plus_3b_mev"]) > 15.0
        assert float(g["hyp_2b_only_exp_m_max_msun"]) < 1.40
        assert float(g["hyp_2b_plus_3b_exp_m_max_msun"]) > 2.08
        assert float(g["hyp_2b_plus_3b_exp_lambda_1p4"]) < 720.0

        # Sector 4: Exterior zero-G WEP & macroscopic Horizonless Exponential SEP / Virial closure
        assert float(g["b2_salpeter_deuteron_wep_rel_err"]) < 1.0e-12
        assert float(g["b4_salpeter_4he_wep_rel_err"]) < 1.0e-12
        assert float(g["ns_exp_max_sep_rel_err"]) < 1.0e-11
        assert float(g["ns_exp_max_virial_rel_err"]) < 1.0e-11

    # Fine-grid improvement verification over frozen Steps 6, 9, 10, 11:
    assert abs(float(fine14["deuteron_binding_salpeter_mev"]) - 2.22457) < abs(
        float(fine6["deuteron_binding_energy_mev"]) - 2.22457
    )
    assert abs(float(fine14["a_singlet_1s0_np_salpeter_fm"]) - (-23.740)) < abs(
        float(fine6["a_singlet_1s0_np_fm"]) - (-23.740)
    )
    assert abs(float(fine14["np_thermal_capture_total_ia_plus_mec_mb"]) - 334.2) < abs(
        float(fine10["np_thermal_capture_total_ia_plus_mec_mb"]) - 334.2
    )
    assert float(fine14["snm_k0_incompressibility_mev"]) < float(fine9["snm_k0_incompressibility_mev"]) - 30.0
    assert float(fine14["ns_nuc_exp_lambda_1p4"]) < float(fine11["ns_nuc_exp_lambda_1p4"]) - 40.0
    assert float(fine14["hyp_2b_plus_3b_exp_lambda_1p4"]) < float(fine11["hyp_2b_plus_3b_exp_lambda_1p4"]) - 30.0

    # Monotonic 3-grid continuum convergence check (450 -> 550 -> 750):
    b_d_3 = [float(g["deuteron_binding_salpeter_mev"]) for g in mg14]
    assert b_d_3[0] > b_d_3[1] > b_d_3[2]
    dh_3 = [float(g["bbn_d_over_h_1e5"]) for g in mg14]
    assert dh_3[0] < dh_3[1] < dh_3[2]
    k0_3 = [float(g["snm_k0_incompressibility_mev"]) for g in mg14]
    assert k0_3[0] > k0_3[1] > k0_3[2]

    # 5. Live runtime check of Step 14 Salpeter, Lindhard, Lorentz 4-vector & m>=3 RPA ring identities
    from cufd.benchmarks.cufd_step14_cm_deuteron_rpa_dbhf_eos import (
        _verify_step14_salpeter_lindhard_lorentz_and_rpa_algebra,
    )

    alg14_rt = _verify_step14_salpeter_lindhard_lorentz_and_rpa_algebra()
    assert alg14_rt["salpeter_taylor_o_p4_rel_err"] < 1.0e-14
    assert alg14_rt["lindhard_pi0_exact_vs_quad2d_rel_err"] < 1.0e-12
    assert alg14_rt["lorentz_4vector_current_hartree_cancellation_err"] < 1.0e-13
    assert alg14_rt["isospin_pn_nn_tau_trace_err"] < 1.0e-14
    assert alg14_rt["rpa_ring_ge3_cubic_scaling_rel_err"] < 1.0e-12

    print(
        f"[OK] Verified CUFD Steps 1–14 Continuum Tower, 18-Baryon CM-Projected Salpeter Deuteron "
        f"(B_d = {fine14['deuteron_binding_salpeter_mev']:.4f} MeV, a_s = {fine14['a_singlet_1s0_np_salpeter_fm']:.2f} fm), "
        f"Zero-Anchor Stiff Radau BBN (Y_p = {fine14['bbn_y_p_he4']:.4f}, 10^5 D/H = {fine14['bbn_d_over_h_1e5']:.3f}), "
        f"Lorentz (ω+ρ) DBHF + Spin-Isospin RPA Ring EoS (n_0 = {fine14['snm_n0_saturation_fm3']:.4f} fm^-3, "
        f"K_0 = {fine14['snm_k0_incompressibility_mev']:.1f} MeV, Λ_1.4 = {fine14['ns_nuc_exp_lambda_1p4']:.2f} < 720) & "
        f"Zero-G WEP/SEP Closure in {ROOT}"
    )


if __name__ == "__main__":
    main()
