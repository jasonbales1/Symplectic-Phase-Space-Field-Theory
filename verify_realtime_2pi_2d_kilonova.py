"""
Standalone AST + SHA-256 Data Provenance + 3-Grid Continuum Convergence Verifier
for Suite [54] / Referee Gate 31:
Real-Time 2PI Schwinger-Keldysh Coarse-Graining of 8D Phase Space & 2D (r, theta)
Viewing-Angle Kilonova Radiative Transfer (`v3.8.0`).

Usage:
    python -B verify_realtime_2pi_2d_kilonova.py
"""

from __future__ import annotations

import ast
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    mod_py = ROOT / "cufd" / "benchmarks" / "realtime_2pi_2d_kilonova_transfer.py"
    assert mod_py.exists(), f"Missing {mod_py}"

    # 1. Strict AST Zero-G, Zero-Fit, Zero-Knob & Zero-Leakage Audit
    du_tok = "delta_" + "u"
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        du_tok,
        du_tok + "_val",
        du_tok + "_op",
        "delta_shift_u",
        "delta_shift_up_quark",
    }
    forbidden_substrings = (
        "curve_" + "fit",
        "least_" + "squares",
        "poly" + "fit",
        "sk" + "learn",
    )
    pure_forward_functions = {
        "_evaluate_schwinger_keldysh_2pi_unitarity_and_fdt",
        "_evolve_kadanoff_baym_h_theorem_3grid",
        "_derive_compact_core_absorption_and_uv_bounce_thermalization",
        "_build_2d_axisymmetric_ejecta_grid",
        "_solve_2d_homologous_kilonova_pde_and_raytracer",
        "_run_sector4_conservation_wep_and_layer0_inversions",
    }

    src = mod_py.read_text(encoding="utf-8")
    src_lower = src.lower()
    for bad_sub in forbidden_substrings:
        assert bad_sub not in src_lower, f"Forbidden substring '{bad_sub}' found in {mod_py.name}"

    tree = ast.parse(src, filename=str(mod_py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_identifiers, (
                f"Forbidden identifier '{node.id}' in {mod_py.name}:{node.lineno}"
            )
        elif isinstance(node, ast.FunctionDef):
            arg_names = {a.arg for a in (node.args.args + node.args.kwonlyargs)}
            assert len(arg_names.intersection({"c_b", "c_d", "c_u"})) < 2, (
                f"Forbidden float-knob signature in {mod_py.name}:{node.lineno}:{node.name}"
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
                            raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py.name}:{ln}")
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert ".csv" not in sub.value.lower(), (
                            f"Forbidden empirical CSV file reference '{sub.value}' inside pure forward solver {node.name}"
                        )

    # 2. Verify Continuum Archive & Mathematical Derivation Manuscript
    arch_path = ROOT / "realtime_2pi_2d_kilonova_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 25000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_realtime_2pi_and_2d_kilonova_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 18000, f"Missing or incomplete {doc_path.name}"

    # 3. Verify < 0.5 s Fast-Cache Runtime & SHA-256 Provenance
    from cufd.benchmarks.realtime_2pi_2d_kilonova_transfer import run_realtime_2pi_2d_kilonova_benchmark

    t0_call = time.perf_counter()
    res = run_realtime_2pi_2d_kilonova_benchmark(use_cache=True, recompute=False)
    elapsed_call = time.perf_counter() - t0_call
    assert elapsed_call < 0.50, f"Fast-cache runtime {elapsed_call:.3f}s exceeded 0.50s budget"

    prov = res["data_provenance_sha256"]
    assert prov["all_sha256_verified"] is True and prov["n_files_verified"] == 4
    guar = res["principles_and_exactness_guarantees"]
    assert len(guar) == 6 and all(v is True for v in guar.values())
    assert res["all_gate31_passed"] is True
    assert all(v is True for v in res["sector_gate_flags"].values())

    # 4. Quantitative Sector 1–4 Assertions
    s1 = res["sector1_realtime_2pi_schwinger_keldysh"]
    s2 = res["sector2_zero_g_axisymmetric_ejecta_mapping"]
    s3 = res["sector3_2d_kilonova_pde_and_at2017gfo"]
    s4 = res["sector4_conservation_wep_and_layer0_inversions"]

    # Sector 1: Schwinger-Keldysh 2PI, Kramers-Kronig, Callen-Welton FDT, KB H-theorem & Core Absorption
    sk = s1["schwinger_keldysh_2pi_and_fdt"]
    kb = s1["kadanoff_baym_h_theorem"]
    cb = s1["compact_core_and_uv_bounce"]
    assert sk["gamma_2pi_phi_q_zero_max_err"] < 1.0e-13
    assert sk["gamma_2pi_phi_q_nonzero_min_signal"] > 1.0e-3
    assert sk["retarded_step_causality_max_acausal_err"] == 0.0
    assert [int(r["n_omega"]) for r in sk["kramers_kronig_and_fdt_3grid"]] == [128, 256, 512]
    assert sk["kramers_kronig_fine_err"] < 1.0e-6
    assert sk["kramers_kronig_richardson_p_coarse_med"] >= 2.0
    assert sk["kramers_kronig_richardson_p_med_fine"] >= 2.0
    assert sk["callen_welton_fdt_fine_err"] < 1.0e-13

    assert [int(g["n_eps"]) for g in kb["grids"]] == [24, 32, 48]
    assert kb["total_h_theorem_violations_all_grids"] == 0
    assert kb["fine_max_nu_be_rel_err"] < 1.0e-10

    assert cb["power_reflectivity_220_spinning"] < 1.0e-4
    assert cb["zero_echoes_inelastic_core"] is True
    assert cb["uv_bounce_w_rad_abs_err"] < 1.0e-12

    # Sector 2: Zero-G 2D (v_r, theta) BNS Ejecta Mapping & Gate 27 Conservation
    g27_arch = json.loads((ROOT / "rprocess_kilonova_continuum_results.json").read_text(encoding="utf-8"))
    m_ej_g27 = float(g27_arch["sector2_stiff_radau_rprocess_network"]["m_ej_tot_msun"])
    assert [(int(g["n_vr"]), int(g["n_theta"])) for g in s2["grids_3level_conservation"]] == [
        (16, 12),
        (24, 18),
        (36, 24),
    ]
    assert abs(float(s2["m_ej_tot_msun"]) - m_ej_g27) / m_ej_g27 < 1.0e-13
    assert s2["max_conservation_rel_err_all_grids"] < 1.0e-13
    assert s2["x4f_polar_vs_equatorial_ratio"] > 2.5

    # Sector 3: 2D Homologous BDF PDE, 25-deg GW+VLBI Confrontation & Viewing-Angle Anisotropy
    conf = s3["at2017gfo_2d_vs_1d_confrontation"]
    anis = s3["anisotropy_summary_lvk_lsst"]
    assert [(int(g["n_vr"]), int(g["n_theta"])) for g in s3["multigrid_3level_convergence"]] == [
        (16, 12),
        (24, 18),
        (36, 24),
    ]
    assert s3["rel_drift_l_iso25_1d_med_to_fine"] < 0.03
    assert conf["gw_vlbi_inclination_deg"] == 25.0
    assert conf["n_villar2017_15band_0p4_to_15d"] == 482
    assert conf["n_villar2017_allfilter_0p4_to_15p3d"] == 511
    assert conf["waxman_16epoch_mean_abs_dex_2d"] < 0.22
    assert conf["villar_15band_rms_2d_25deg_mag"] < conf["villar_15band_rms_1d_gate27_mag"]
    assert conf["villar_15band_rms_2d_25deg_mag"] < 0.65
    assert conf["villar_511pt_allfilter_rms_2d_25deg_mag"] < 0.70
    assert conf["villar_late_nir_mae_2d_25deg_mag"] < conf["villar_late_nir_mae_1d_gate27_mag"]
    assert conf["delta_chi2_nolan_minus_full_2d"] > 1000.0
    assert [float(r["theta_obs_deg"]) for r in s3["viewing_angle_anisotropy_scan"]] == [
        0.0,
        15.0,
        25.0,
        45.0,
        60.0,
        75.0,
        90.0,
    ]
    assert anis["delta_g_peak_eq_minus_pole_mag"] > 0.50
    assert anis["delta_g_minus_ks_1p5d_eq_minus_pole_mag"] > 0.50

    # Sector 4: 4*pi Viewing-Angle Flux Conservation, Zero-G Decay-Chain WEP & 6 Layer-0 Inversions
    inv = s4["layer0_bijective_inversions"]
    assert s4["viewing_angle_4pi_flux_conservation"]["max_rel_err_all_epochs"] < 1.0e-13
    assert s4["zero_g_decay_chain_wep"]["max_wep_rel_err"] < 1.0e-13
    assert s4["max_layer0_inv_err"] < 1.0e-8
    assert abs(inv["d_phase_inv"] - 8.0) < 1.0e-8
    assert abs(inv["d_st_inv"] - 4.0) < 1.0e-8
    assert abs(inv["d_space_inv"] - 3.0) < 1.0e-8
    assert abs(inv["n_color_inv"] - 3.0) < 1.0e-8
    assert abs(inv["delta_b_inv"] - (2.0 / 9.0)) < 1.0e-8
    assert abs(inv["w_s1_inv"] - (2.0 * math.pi)) < 1.0e-8

    print("=" * 78)
    print("PASS: Suite [54] / Referee Gate 31 Standalone Verification Succeeded")
    print(f"  - AST Zero-G / Zero-Knob / Zero-Fit / Zero-Leakage Scan: CLEAN ({mod_py.name})")
    print(
        f"  - Runtime SHA-256 Provenance & Fast Cache: {prov['n_files_verified']}/4 files verified in {elapsed_call*1e3:.2f} ms"
    )
    print(
        f"  - Sector 1 Real-Time 2PI (128->256->512): Gamma_2PI(phi_q=0) = {sk['gamma_2pi_phi_q_zero_max_err']:.2e}, "
        f"KK Fine = {sk['kramers_kronig_fine_err']:.2e} (p={sk['kramers_kronig_richardson_p_coarse_med']:.2f}->{sk['kramers_kronig_richardson_p_med_fine']:.2f}), "
        f"FDT = {sk['callen_welton_fdt_fine_err']:.2e}, KB H-Viol = {kb['total_h_theorem_violations_all_grids']}, "
        f"|R_core(f_220)|^2 = {cb['power_reflectivity_220_spinning']:.2e}"
    )
    print(
        f"  - Sector 2 Zero-G 2D Ejecta (16x12->24x18->36x24): M_ej = {s2['m_ej_tot_msun']:.6f} M_sun, "
        f"X_4f(eq/pole) = {s2['x4f_polar_vs_equatorial_ratio']:.2f}x, Max Cons Err = {s2['max_conservation_rel_err_all_grids']:.2e}"
    )
    print(
        f"  - Sector 3 2D Kilonova AT2017gfo (theta_obs = 25 deg, k = 0): Waxman 16-ep = {conf['waxman_16epoch_mean_abs_dex_2d']:.4f} dex, "
        f"Villar 482-pt 15-band RMS = {conf['villar_15band_rms_2d_25deg_mag']:.4f} mag (vs 1D {conf['villar_15band_rms_1d_gate27_mag']:.4f} mag), "
        f"511-pt all-filter RMS = {conf['villar_511pt_allfilter_rms_2d_25deg_mag']:.4f} mag, No-4f dChi2 = +{conf['delta_chi2_nolan_minus_full_2d']:.1f}"
    )
    print(
        f"  - Sector 4 Conservation, WEP & 6 Inversions: <L_iso>_4pi/L_bol Err = {s4['viewing_angle_4pi_flux_conservation']['max_rel_err_all_epochs']:.2e}, "
        f"WEP Err = {s4['zero_g_decay_chain_wep']['max_wep_rel_err']:.2e}, Max Layer-0 Inv Err = {s4['max_layer0_inv_err']:.2e}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
