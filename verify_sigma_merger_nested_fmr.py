"""
Standalone AST + Mathematical + 3-Hierarchy Nested-FMR Verifier for CUFD Suite [53] / Gate 30:
2-Level Nested-Box Berger-Oliger Fixed Mesh Refinement (FMR) for the Full 3+1D Nonlinear
Hyperbolic 10-Component Sigma_{mu nu} Merger PDE (`GW150914` & `GW170817`).

Usage:
    python -B verify_sigma_merger_nested_fmr.py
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

    mod_py = ROOT / "cufd" / "benchmarks" / "sigma_merger_nested_fmr_3d_pde.py"
    assert mod_py.exists(), f"Missing {mod_py}"

    # 1. Strict AST Zero-G, Zero-Fit, Zero-Phenomenological-EOS & Zero-Knob Audit
    forbidden_identifiers = {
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
        "delta_shift_up_quark",
        "delta_shift_u",
        "delta_u",
        "delta_u_val",
        "delta_u_op",
    }
    forbidden_substrings = (
        "curve" + "_fit",
        "least" + "_squares",
        "poly" + "fit",
        "sk" + "learn",
    )
    pure_solver_functions = {
        "sym6_expm_unimodular",
        "restrict_octant_3d",
        "prolongate_octant_3d",
        "ko6_dissipation_from_halo3",
        "solve_sector1_fmr_wavepacket_hierarchy",
        "solve_gw150914_nested_fmr_level_pair",
        "reconstruct_step14_and_step10_eos_suite",
        "solve_cold_star_with_love_1d",
        "_hlle_axis_with_interface_fluxes",
        "solve_gw170817_nested_fmr_branch",
    }
    forbidden_empirical_solver_literals = [
        (251.0, 1.0e-3, "LVK empirical GW150914 f_220 ringdown frequency"),
        (440.0, 1.0e-3, "LVK empirical GW150914 luminosity distance"),
    ]

    src = mod_py.read_text(encoding="utf-8")
    for sub_tok in forbidden_substrings:
        assert sub_tok not in src, f"Forbidden fitting substring '{sub_tok}' found in {mod_py}"

    tree = ast.parse(src, filename=str(mod_py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_identifiers, (
                f"Forbidden identifier '{node.id}' in {mod_py}:{node.lineno}"
            )
        elif isinstance(node, ast.FunctionDef):
            arg_names = {a.arg for a in (node.args.args + node.args.kwonlyargs)}
            assert len(arg_names.intersection({"c_b", "c_d", "c_u"})) < 2, (
                f"Forbidden float-knob signature in {mod_py}:{node.lineno}:{node.name}"
            )
            if node.name in pure_solver_functions:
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
                        for ref_v, tol, desc in forbidden_empirical_solver_literals:
                            if abs(abs(val) - ref_v) < tol:
                                raise AssertionError(
                                    f"Forbidden {desc} literal {val} inside solver {node.name}:{ln}"
                                )

    # 2. Verify 3-Hierarchy Continuum Archive & CUFD Derivation Manuscript
    arch_path = ROOT / "sigma_merger_nested_fmr_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 15000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_nested_fmr_3d_sigma_merger_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 12000, f"Missing or incomplete {doc_path.name}"

    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    guar = arch["principles_and_exactness_guarantees"]
    assert len(guar) == 8 and all(v is True for v in guar.values())

    # 3. Cross-Step Traceability against CUFD Step 14 Zero-Anchor Continuum Archive
    s14 = json.loads((ROOT / "step14_continuum_results.json").read_text(encoding="utf-8"))[
        "continuum_fine_grid_results"
    ]
    kap_s14 = float(s14["kappa_unc_qcd_qed_j_inv_m"])
    n0_s14 = float(
        s14["detailed_step14_diagnostics"]["sector3_lorentz_dbhf_rpa_eos_and_hyperon_stars"][
            "nuclear_matter_eos"
        ]["n0_saturation_fm3"]
    )
    pre_bns = arch["sector3_gw170817_nested_fmr_bns_and_eos"]["premerger_cold_stars_and_tidal_eos"]
    assert abs(float(pre_bns["step14_kappa_unc_j_inv_m"]) - kap_s14) / kap_s14 < 1.0e-12
    assert abs(float(pre_bns["step14_n0_fm3"]) - n0_s14) / n0_s14 < 1.0e-12
    assert float(pre_bns["step14_max_cs2"]) < 1.0
    assert float(pre_bns["step10_max_cs2"]) < 1.0

    # Verify 3-hierarchy grids across Sectors 1, 2, 3:
    s1_runs = arch["sector1_fmr_operators_and_wavepacket"]["hierarchy_wavepacket_runs"]
    assert [int(r["n_grid"]) for r in s1_runs] == [24, 32, 40]
    assert [int(r["effective_inner_grid"]) for r in s1_runs] == [48, 64, 80]

    s2_runs = arch["sector2_gw150914_nested_fmr_and_gwosc"]["multigrid_hierarchies"]
    assert [int(r["n_grid"]) for r in s2_runs] == [24, 32, 40]
    assert [int(r["effective_inner_grid"]) for r in s2_runs] == [48, 64, 80]

    s3_br = arch["sector3_gw170817_nested_fmr_bns_and_eos"]["multigrid_branches"]
    for br in ("step14_nucleonic", "step14_hyp_2b3b", "step10_mn_anchored", "step14_hyp_2b"):
        assert [int(r["n_grid"]) for r in s3_br[br]] == [20, 24, 28]
        assert [int(r["effective_inner_grid"]) for r in s3_br[br]] == [40, 48, 56]

    # 4. Execute Cached Live Fast-Verify Entry Point (< 0.5 s)
    from cufd.benchmarks.sigma_merger_nested_fmr_3d_pde import run_sigma_merger_nested_fmr_benchmark

    t0 = time.perf_counter()
    res = run_sigma_merger_nested_fmr_benchmark(use_cache=True, recompute=False)
    dt_fast = time.perf_counter() - t0
    assert dt_fast < 0.50, f"Cached fast verification exceeded 0.5 s budget: {dt_fast:.3f} s"

    s1 = res["sector1_fmr_operators_and_wavepacket"]
    s2 = res["sector2_gw150914_nested_fmr_and_gwosc"]
    s3 = res["sector3_gw170817_nested_fmr_bns_and_eos"]
    s4 = res["sector4_gundlach_tt_memory_virial_and_inversions"]

    assert s1["sector1_passed"], f"Sector 1 failed: {s1}"
    assert s1["rp_consistency_linf_err"] < 1.0e-13
    assert s1["discrete_volume_conservation_rel_err"] < 1.0e-13
    assert abs(float(s1["ct_over_c_fine_40x2"]) - 1.0) < 5.0e-3
    assert float(s1["spurious_interface_reflection_pct_fine"]) < 1.0

    assert s2["sector2_passed"], f"Sector 2 failed: {s2}"
    assert s2["monotonic_f220_convergence"] is True
    gw_c = s2["gwosc_confrontation"]
    assert gw_c["gwosc_sha256_verified"] is True

    assert s3["sector3_passed"], f"Sector 3 failed: {s3}"
    assert float(s3["max_baryon_mass_rel_err_all12_runs"]) < 1.0e-11
    assert float(s3["delta_f2_hyperon_2b3b_vs_nucleonic_fine_hz"]) > 0.0

    assert s4["sector4_passed"], f"Sector 4 failed: {s4}"
    assert float(s4["tt_spin2_power_share_pct"]) > 99.0
    inv = s4["layer0_bijective_inversions"]
    assert len(inv["inverted_values"]) >= 6 and float(inv["max_inversion_abs_err"]) < 1.0e-8
    assert res["all_gate30_passed"] is True, "Gate 30 master check failed"

    s14_vs_s10 = s3["step14_vs_step10_eos_confrontation_fine"]
    print(
        f"[PASS] CUFD Suite [53] / Gate 30 Verified in {dt_fast * 1.0e3:.1f} ms "
        "(Zero G, Zero Horizons, Zero Numerology, 2-Level Nested 3+1D FMR):\n"
        f"  • Sector 1 (2:1 FMR Operators & l=2,m=2 Spin-2 Wavepacket): "
        f"||R*P-I||_inf={s1['rp_consistency_linf_err']:.2e}, VolErr={s1['discrete_volume_conservation_rel_err']:.2e}, "
        f"c_T/c={s1['ct_over_c_fine_40x2']:.6f}, Refl={s1['spurious_interface_reflection_pct_fine']:.4f}%, "
        f"FMR/FD2 Gain={s1['fmr_fd4_vs_single_fd2_improvement_fine']:.2f}x\n"
        f"  • Sector 2 (GW150914 24^3x2 -> 32^3x2 -> 40^3x2 + GWOSC H1+L1): "
        f"f_220^(FMR)={[round(x, 2) for x in s2['f220_fmr_by_hierarchy_hz']]} Hz "
        f"(Carter WKB {s2['f220_carter_wkb_hz']:.2f} Hz, {s2['dispersion_bias_reduction_factor']:.1f}x less bias vs Gate 24, "
        f"{gw_c['f220_fmr_pull_vs_lvk_sigma']:.3f} sigma vs LVK 251+-8 Hz), "
        f"SNR_net={gw_c['snr_network_fmr_hybrid']:.3f}, Lag=+{gw_c['arrival_lag_l1_to_h1_ms']:.2f} ms, "
        f"chi2_nu={gw_c['chi2_dof_mf_joint']:.3f}, min(alpha)={s2_runs[-1]['min_lapse_alpha']:.4f}\n"
        f"  • Sector 3 (GW170817 20^3x2 -> 24^3x2 -> 28^3x2 BNS + Refluxing): "
        f"dx_fine={s3_br['step14_hyp_2b3b'][-1]['dx_fine_km']:.3f} km, "
        f"max |dM_b/M_b|={s3['max_baryon_mass_rel_err_all12_runs']:.2e}, "
        f"f_2(Step14 nuc)={s14_vs_s10['f2_step14_nucleonic_hz']:.1f} Hz -> "
        f"f_2(Step14 hyp 2B+3B)={s3['f2_step14_hyp_2b3b_by_hierarchy_hz'][-1]:.1f} Hz "
        f"(Delta f_2=+{s3['delta_f2_hyperon_2b3b_vs_nucleonic_fine_hz']:.1f} Hz), "
        f"f_2(Step10)={s14_vs_s10['f2_step10_mn_anchored_hz']:.1f} Hz, "
        f"M_ej(Step14 nuc)={s14_vs_s10['m_ejecta_dyn_step14_nucleonic_msun']:.4f} M_sun\n"
        f"  • Sector 4 (Interface Gundlach, Spin-2 TT, Virial SEP & 7 Layer-0 Inversions): "
        f"Gundlach={s4['interface_gundlach_damped_l2_ratio']:.4f} ({s4['interface_gundlach_suppression_factor']:.1f}x supr), "
        f"TT Share={s4['tt_spin2_power_share_pct']:.2f}%, Memory={s4['isaacson_christodoulou_memory']:+.4e}, "
        f"Virial SEP Res={s4['virial_eq178_sep_rel_residual_3d']:.3e}, Max Inv Err={inv['max_inversion_abs_err']:.2e}"
    )


if __name__ == "__main__":
    main()
