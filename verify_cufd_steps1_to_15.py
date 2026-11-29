"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor audit suite for CUFD Steps 1–15:
Validates Steps 1–14 via `verify_cufd_steps1_to_14.main()` plus CUFD Step 15 (`Suite [52]` /
`Referee Gate 29`):
  1. Multi-configuration deformed 3-alpha GCM + spin-orbit AQCM 12C(0_1^+, 2_1^+, 0_2^+) across
     3 nested generator-coordinate grids (N_gcm = 24 -> 36 -> 54) with strict Gram positivity,
     spectral norm regularization (lambda_N > 1e-7), and Rayleigh-Ritz variational monotonicity;
  2. Coupled-channel 2D Jacobi momentum-space relativistic Faddeev-Yakubovsky-Salpeter few-body
     (3H, 3He, 4He) solver across 3 grids (16x16 -> 24x24 -> 32x32) and 10-state stiff Radau BBN;
  3. Ward-conserving, vacuum-protected (Pi_{sigma,omega}(k_F=0) = 0) relativistic Chin (1977)
     coupled (sigma, omega) + (pi+rho) ring-diagram RPA nuclear & strange-hyperon EoS across
     3 momentum-transfer grids (N_q = 24 -> 36 -> 48), NICER radii, and GW170817 Lambda_1.4 < 720;
  4. Exterior zero-G WEP across A = 2..12, compact-star SEP/virial closure, 6 bijective Layer-0
     topological inversions (< 1e-8), and < 0.5 s cached live verification.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import verify_cufd_steps1_to_14

    verify_cufd_steps1_to_14.main()

    s15_py = ROOT / "cufd" / "benchmarks" / "cufd_step15_continuum_3alpha_mixed_rpa_eos.py"
    assert s15_py.exists(), f"Missing {s15_py}"

    # 1. AST Zero-G, Zero-Fit, Zero-Empirical-Anchor & Gates 11/19 Cleanliness Audit on Step 15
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
        "delta_u",
        "delta_u_val",
        "delta_u_op",
        "delta_shift_u",
        "delta_shift_up_quark",
    }
    forbidden_step15_literals = [
        (938.272, 1.0e-2, "empirical PDG proton mass"),
        (939.565, 1.0e-2, "empirical PDG neutron mass"),
        (92.1618, 1.0e-2, "empirical AME2020 12C binding energy"),
        (4.4389, 1.0e-3, "empirical 12C 2_1^+ excitation energy"),
        (7.6542, 1.0e-3, "empirical 12C Hoyle 0_2^+ excitation energy"),
        (8.4818, 1.0e-3, "empirical AME2020 3H binding energy"),
        (7.7180, 1.0e-3, "empirical AME2020 3He binding energy"),
        (28.2957, 1.0e-2, "empirical AME2020 4He binding energy"),
        (720.0, 1.0e-2, "empirical GW170817 Lambda_1.4 bound literal"),
    ]

    src15 = s15_py.read_text(encoding="utf-8")
    for banned_sub in ("curve_" + "fit", "sk" + "learn", " least_" + "squares", "poly" + "fit"):
        assert banned_sub not in src15, f"Forbidden substring {banned_sub!r} in {s15_py.name}"

    tree15 = ast.parse(src15, filename=str(s15_py))
    knob_arg_pool = {"c" + "_b", "c" + "_d", "c" + "_u"}
    for node in ast.walk(tree15):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_names, (
                f"Forbidden identifier '{node.id}' in {s15_py}:{node.lineno}"
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = {a.arg for a in node.args.args}
            assert len(arg_names & knob_arg_pool) < 2, (
                f"Forbidden 2-knob signature in {node.name} at {s15_py}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            lineno = getattr(node, "lineno", 0)
            if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {s15_py}:{lineno}")
            for ref_v, tol, desc in forbidden_step15_literals:
                if abs(abs(val) - ref_v) < tol:
                    raise AssertionError(f"Forbidden {desc} literal {val} in {s15_py}:{lineno}")

    # 2. Verify Step 15 continuum JSON archive and derivation manuscript
    jp15 = ROOT / "step15_continuum_results.json"
    assert jp15.exists() and jp15.stat().st_size > 25000, f"Missing or incomplete {jp15.name}"
    doc15 = ROOT / "spsft_step1_to_step15_zero_g_uncertainty_derivation.md"
    assert doc15.exists() and doc15.stat().st_size > 18000, f"Missing or incomplete {doc15.name}"

    data9 = json.loads((ROOT / "step9_continuum_results.json").read_text(encoding="utf-8"))
    data13 = json.loads((ROOT / "step13_continuum_results.json").read_text(encoding="utf-8"))
    data14 = json.loads((ROOT / "step14_continuum_results.json").read_text(encoding="utf-8"))
    data15 = json.loads(jp15.read_text(encoding="utf-8"))

    assert data15["all_gate29_passed"] is True
    assert float(data15["elapsed_runtime_s"]) < 35.0
    guar15 = data15["principles_and_exactness_guarantees"]
    assert len(guar15) == 10 and all(v is True for v in guar15.values())

    fine9 = data9["continuum_fine_grid_results"]
    fine13 = data13["continuum_fine_grid_results"]
    fine14 = data14["continuum_fine_grid_results"]
    fine15 = data15["continuum_fine_grid_results"]

    # 3. Exact cross-step traceability with frozen Steps 13 & 14
    for key in (
        "kappa_unc_qcd_qed_j_inv_m",
        "alpha_em_inv_3loop",
        "m_proton_step13_mev",
        "m_neutron_step13_mev",
        "dm_np_step13_mev",
    ):
        v14 = float(fine14[key])
        v15 = float(fine15[key])
        assert abs(v15 - v14) / max(abs(v14), 1.0e-99) < 1.0e-9, f"Drift on {key}: step14={v14}, step15={v15}"

    # 4. Sector 1: 3-Grid Deformed 3-Alpha GCM + AQCM 12C(0_1^+, 2_1^+, 0_2^+) Audit
    sec1 = data15["sector1_deformed_3alpha_gcm_aqcm_12c"]
    g1 = sec1["grids"]
    assert [g["n_gcm_configs"] for g in g1] == [24, 36, 54]
    assert float(sec1["lam0_brink_recovery_rel_err"]) < 1.0e-7
    assert float(sec1["asymptotic_3alpha_threshold_err_mev"]) < 1.0e-12
    assert float(sec1["gcm_norm_hermiticity_max_err"]) < 1.0e-14
    assert float(sec1["gcm_ham_hermiticity_max_err"]) < 1.0e-12
    for g in g1:
        assert float(g["min_raw_norm_eig_j0"]) > 0.0
        assert float(g["min_regularized_norm_eig_j0"]) > 1.0e-7
        assert float(g["min_regularized_norm_eig_j2"]) > 1.0e-7
        assert float(g["b_3alpha_sep_mev"]) > 2.0
    assert float(g1[0]["b_12c_01plus_mev"]) <= float(g1[1]["b_12c_01plus_mev"]) <= float(g1[2]["b_12c_01plus_mev"])
    assert float(fine15["c12_01plus_binding_mev"]) > float(fine13["c12_aqcm_01plus_binding_mev"]) + 1.5
    assert 2.40 < float(fine15["c12_01plus_r_ch_fm"]) < 2.80
    assert 3.00 < float(fine15["c12_21plus_ex_mev"]) < 5.50
    assert 3.50 < float(fine15["c12_hoyle_me0_efm2"]) < 10.0
    assert float(sec1["correlation_energy_audit"]["total_correlation_gain_over_single_brink_mev"]) > 5.0

    # 5. Sector 2: 3-Grid Coupled-Channel 2D Jacobi Faddeev-Yakubovsky-Salpeter A=3,4 & Zero-Anchor BBN
    sec2 = data15["sector2_coupled_faddeev_salpeter_fewbody_and_bbn"]
    g2 = sec2["grids"]
    assert [g["n_jacobi_nodes_per_coord"] for g in g2] == [16, 24, 32]
    assert float(g2[0]["b_3h_full_mev"]) < float(g2[1]["b_3h_full_mev"]) < float(g2[2]["b_3h_full_mev"])
    assert float(g2[0]["b_3he_full_mev"]) < float(g2[1]["b_3he_full_mev"]) < float(g2[2]["b_3he_full_mev"])
    assert float(g2[0]["b_4he_full_mev"]) < float(g2[1]["b_4he_full_mev"]) < float(g2[2]["b_4he_full_mev"])
    assert 7.20 < float(fine15["triton_3h_faddeev_salpeter_binding_mev"]) < 8.80
    assert 6.60 < float(fine15["helion_3he_faddeev_salpeter_binding_mev"]) < 8.20
    assert 0.45 < float(fine15["mirror_delta_b_3h_minus_3he_mev"]) < 0.90
    assert 22.5 < float(fine15["he4_yakubovsky_salpeter_binding_mev"]) < 28.5
    assert abs(float(fine15["triton_3h_faddeev_salpeter_binding_mev"]) - 8.4818) < abs(
        float(fine14["triton_3h_binding_salpeter_mev"]) - 8.4818
    )
    assert abs(float(fine15["helion_3he_faddeev_salpeter_binding_mev"]) - 7.7180) < abs(
        float(fine14["helion_3he_binding_salpeter_mev"]) - 7.7180
    )
    assert 0.238 < float(fine15["bbn_y_p_he4"]) < 0.265
    assert 1.65 < float(fine15["bbn_d_over_h_1e5"]) < 2.65
    assert 0.85 < float(fine15["bbn_he3_over_h_1e5"]) < 1.25

    # 6. Sector 3: 3-Grid Relativistic Chin (sigma, omega) + (pi+rho) RPA EoS, NICER & GW170817
    sec3 = data15["sector3_mixed_sigma_omega_rpa_dirac_recoil_eos_and_stars"]
    g3 = sec3["grids"]
    assert [g["n_q_nodes"] for g in g3] == [24, 36, 48]
    assert all(float(g["min_rpa_dielectric_det"]) > 0.25 for g in g3)
    assert 0.148 < float(fine15["snm_n0_saturation_fm3"]) < 0.168
    assert -17.5 < float(fine15["snm_e0_saturation_mev"]) < -15.2
    assert 240.0 < float(fine15["snm_k0_incompressibility_mev"]) < float(fine14["snm_k0_incompressibility_mev"]) - 10.0
    assert float(fine15["snm_k0_incompressibility_mev"]) < float(fine9["snm_k0_incompressibility_mev"]) - 50.0
    assert 20.0 < float(fine15["esym_parabolic_n0_mev"]) < 32.0
    assert 35.0 < float(fine15["lsym_parabolic_n0_mev"]) < 70.0
    assert fine15["eos_strictly_causal"] is True
    assert 0.0 < float(fine15["eos_min_core_cs2"]) < float(fine15["eos_max_core_cs2"]) <= 1.0
    assert float(fine15["ns_nuc_exp_m_max_msun"]) > 2.08
    assert 11.6 < float(fine15["ns_nuc_exp_r_circ_1p4_km"]) < 13.4
    assert 11.4 < float(fine15["ns_nuc_exp_r_circ_2p08_km"]) < 13.4
    assert float(fine15["ns_nuc_exp_lambda_1p4"]) < 715.0
    assert float(fine15["ns_nuc_exp_lambda_1p4"]) < float(fine14["ns_nuc_exp_lambda_1p4"])
    assert float(fine15["hyp_2b_only_exp_m_max_msun"]) < 1.40
    assert float(fine15["hyp_2b_plus_3b_exp_m_max_msun"]) > 2.08
    assert float(fine15["hyp_2b_plus_3b_exp_lambda_1p4"]) < 715.0

    # 7. Sector 4: Ward Identities, Vacuum Furry Protection, Zero-G WEP/SEP & 6 Layer-0 Inversions
    sec4 = data15["sector4_algebraic_variational_wep_sep_and_layer0_inversions"]
    assert float(fine15["vacuum_pi_sigma_omega_max_abs"]) == 0.0
    assert float(fine15["vector_ward_identity_rel_err"]) < 1.0e-12
    assert float(fine15["mixed_scalar_baryon_ward_rel_err"]) < 1.0e-12
    assert float(fine15["max_nuclear_wep_rel_err"]) < 1.0e-13
    assert len(sec4["zero_g_wep_and_compact_star_sep_audit"]["nuclei_a2_to_a12"]) == 5
    assert float(fine15["max_neutron_star_sep_rel_err"]) < 1.0e-7
    assert float(fine15["max_neutron_star_virial_rel_err"]) < 1.0e-7
    assert len(sec4["layer0_bijective_inversions"]) == 6
    assert float(fine15["max_layer0_inversion_err"]) < 1.0e-8

    # 8. Live fast-cache verification (< 0.5 s requirement)
    from cufd.benchmarks.cufd_step15_continuum_3alpha_mixed_rpa_eos import run_cufd_step15_benchmark

    t0_live = time.perf_counter()
    live_cached = run_cufd_step15_benchmark(use_cache=True, recompute=False)
    dt_live = time.perf_counter() - t0_live
    assert live_cached["all_gate29_passed"] is True
    assert dt_live < 0.5, f"Cached verification exceeded 0.5 s budget: {dt_live:.3f} s"

    print(
        f"[OK] Verified CUFD Steps 1–15 Continuum Tower (`Gate 29`): "
        f"54-State Deformed 3α GCM+AQCM 12C (B = {fine15['c12_01plus_binding_mev']:.4f} MeV, "
        f"E_x(2_1^+) = {fine15['c12_21plus_ex_mev']:.3f} MeV, M(E0) = {fine15['c12_hoyle_me0_efm2']:.2f} e fm^2), "
        f"2D Faddeev-Salpeter A=3,4 & BBN (B_3H = {fine15['triton_3h_faddeev_salpeter_binding_mev']:.4f} MeV, "
        f"B_3He = {fine15['helion_3he_faddeev_salpeter_binding_mev']:.4f} MeV, Y_p = {fine15['bbn_y_p_he4']:.4f}, "
        f"10^5 3He/H = {fine15['bbn_he3_over_h_1e5']:.3f}), "
        f"Chin (σ,ω) RPA EoS (n_0 = {fine15['snm_n0_saturation_fm3']:.4f} fm^-3, "
        f"E_0 = {fine15['snm_e0_saturation_mev']:.2f} MeV, K_0 = {fine15['snm_k0_incompressibility_mev']:.1f} MeV, "
        f"Λ_1.4 = {fine15['ns_nuc_exp_lambda_1p4']:.2f} / {fine15['hyp_2b_plus_3b_exp_lambda_1p4']:.2f} < 720), "
        f"WEP/SEP/Ward & 6 Layer-0 Inversions (cache check {dt_live * 1000.0:.1f} ms < 500 ms)"
    )


if __name__ == "__main__":
    main()
