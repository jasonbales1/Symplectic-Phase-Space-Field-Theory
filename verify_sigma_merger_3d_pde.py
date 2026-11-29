"""
Standalone AST + Mathematical + 3-Grid Continuum Convergence Verifier for Suite [47] / Gate 24:
Full 3+1D Nonlinear Hyperbolic Merger PDE for the 10-Component Sigma_{mu nu} Tensor
(`GW150914` Horizonless Binary Coalescence & `GW170817` Post-Merger Hyperonic kHz Remnant).

Usage:
    python -B verify_sigma_merger_3d_pde.py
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

    mod_py = ROOT / "cufd" / "benchmarks" / "nonlinear_hyperbolic_sigma_merger_3d_pde.py"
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
    }
    forbidden_imports = ("curve_fit", "least_squares", "polyfit", "sklearn")
    pure_solver_functions = {
        "sym6_expm_cayley_hamilton",
        "verify_sector1_algebraic_variational_and_wavepacket_3d",
        "_integrate_gw150914_a1_adm_trajectory",
        "solve_gw150914_3d_sigma_merger",
        "reconstruct_step11_eos_branches",
        "solve_cold_tov_star_1d",
        "_hlle_prim_div_axis",
        "solve_gw170817_bns_3d_branch",
    }
    forbidden_empirical_solver_literals = [
        (251.0, 1.0e-3, "LVK empirical GW150914 f_220 ringdown frequency"),
        (440.0, 1.0e-3, "LVK empirical GW150914 luminosity distance"),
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
            if node.name in pure_solver_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                        val = float(sub.value)
                        ln = getattr(sub, "lineno", 0)
                        if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                            raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py}:{ln}")
                        for ref_v, tol, desc in forbidden_empirical_solver_literals:
                            if abs(abs(val) - ref_v) < tol:
                                raise AssertionError(f"Forbidden {desc} literal {val} inside solver {node.name}:{ln}")

    # 2. Verify 3-Grid Continuum Archive & Derivation Document
    arch_path = ROOT / "sigma_merger_3d_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 15000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_3d_nonlinear_sigma_merger_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 12000, f"Missing or incomplete {doc_path.name}"

    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    guar = arch["principles_and_exactness_guarantees"]
    assert len(guar) == 8 and all(v is True for v in guar.values())

    # 3. Cross-Step Traceability against CUFD Step 9 & Step 11 Continuum Archives
    s9 = json.loads((ROOT / "step9_continuum_results.json").read_text(encoding="utf-8"))["continuum_fine_grid_results"]
    s11 = json.loads((ROOT / "step11_continuum_results.json").read_text(encoding="utf-8"))["continuum_fine_grid_results"]
    pre = arch["premerger_gw170817_cold_stars"]

    kap_s11 = float(s11["kappa_unc_qcd_qed_j_inv_m"])
    n0_s9 = float(
        s9["detailed_step9_diagnostics"]["sector1_infinite_nuclear_matter_and_crust_core_eos"]["n0_saturation_fm3"]
    )
    assert abs(float(pre["kappa_unc_cufd_j_inv_m"]) - kap_s11) / kap_s11 < 1.0e-12
    assert abs(float(pre["n0_sat_fm3"]) - n0_s9) / n0_s9 < 1.0e-12
    assert 0.35 <= float(pre["n_onset_lambda_hyp_2b3b_fm3"]) <= 0.43
    assert float(pre["max_cs2_hyp_2b3b"]) < 1.0

    # Verify 3-grid hierarchies:
    mg_bbh = arch["sector2_gw150914_multigrid"]
    assert [int(r["n_grid"]) for r in mg_bbh] == [24, 32, 40]
    mg_bns = arch["sector3_gw170817_multigrid"]
    for br in ("nucleonic", "hyp_2b3b", "hyp_2b"):
        assert [int(r["n_grid"]) for r in mg_bns[br]] == [22, 24, 26]

    # 4. Execute Live Gate 24 Verification (Sector 1 + GWOSC GW150914 + 3-Grid Convergence + Sector 4)
    from cufd.benchmarks.nonlinear_hyperbolic_sigma_merger_3d_pde import verify_3d_nonlinear_sigma_merger_pde

    res = verify_3d_nonlinear_sigma_merger_pde(include_plot_arrays=False)
    s1 = res["sector1_algebraic_variational_and_wavepacket"]
    s2 = res["sector2_gw150914_3d_merger_and_gwosc"]
    s3 = res["sector3_gw170817_3d_bns_and_hyperon_khz"]
    s4 = res["sector4_polarization_memory_and_virial_sep"]

    assert s1["sector1_passed"], f"Sector 1 failed: {s1}"
    assert s2["sector2_passed"], f"Sector 2 failed: {s2}"
    assert s3["sector3_passed"], f"Sector 3 failed: {s3}"
    assert s4["sector4_passed"], f"Sector 4 failed: {s4}"
    assert res["all_gate24_passed"], "Gate 24 master check failed"

    gw_c = s2["gwosc_confrontation"]
    print(
        "[PASS] Suite [47] / Gate 24 Verified (Zero G, Zero Horizons, Zero Numerology, 3-Grid 3+1D Convergence):\n"
        f"  • Sector 1 (SL(3,R) & 3+1D Wavepacket): det_err={s1['max_sl3r_unimodular_det_err']:.2e}, "
        f"Gateaux={s1['discrete_3d_gateaux_rel_err']:.2e}, c_T/c={s1['ct_over_c_fine_36cubed']:.5f}, "
        f"Gundlach={s1['gundlach_constraint_damping_ratio']:.3f}, Max Inv Err={s1['max_layer0_inv_err']:.2e}\n"
        f"  • Sector 2 (GW150914 24³→32³→40³ + GWOSC H1+L1): f_220^(3D)={s2['f220_3d_by_grid_hz'][-1]:.2f} Hz "
        f"({gw_c['f220_3d_pull_sigma']:.2f}σ vs LVK 251±8 Hz), ρ_net={gw_c['snr_network_3d_hybrid']:.2f}, "
        f"Lag=+{gw_c['arrival_lag_l1_to_h1_ms']:.2f} ms, χ²_ν={gw_c['chi2_dof_mf_joint']:.3f}, "
        f"min(α)={s2['fine_40cubed']['min_lapse_alpha']:.4f}\n"
        f"  • Sector 3 (GW170817 22³→24³→26³ BNS): f_2(nuc)={s3['f2_nucleonic_by_grid_hz'][-1]:.1f} Hz → "
        f"f_2(hyp 2B+3B)={s3['f2_hyp_2b3b_by_grid_hz'][-1]:.1f} Hz (Δf_2=+{s3['delta_f2_hyperon_shift_fine_hz']:.1f} Hz, "
        f"x_Λ,max={s3['fine_26cubed_hyp_2b3b']['max_x_lambda_core']:.3f}, 2B-only peak={s3['fine_26cubed_hyp_2b_only']['peak_nb_over_n0']:.2f} n_0, "
        f"max ΔM_b/M_b={s3['max_baryon_mass_rel_err_all9_runs']:.2e})\n"
        f"  • Sector 4 (Spin-2 TT & Eq. 178 Virial SEP): TT Share={s4['tt_spin2_power_share_pct']:.2f}%, "
        f"Memory={s4['isaacson_christodoulou_memory']:+.4e}, Virial SEP Res={s4['virial_eq178_sep_rel_residual']:.2e}"
    )


if __name__ == "__main__":
    main()
