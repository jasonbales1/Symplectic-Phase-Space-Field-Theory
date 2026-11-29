"""
Standalone AST + SHA-256 Data Provenance + 3-Grid Continuum Convergence Verifier
for Suite [50] / Referee Gate 27:
Ab-Initio Zero-Anchor r-Process Nucleosynthesis Network (N = 50, 82, 126 Waiting
Points, Microscopic pn-QRPA + First-Forbidden Beta Decay) & Multi-Band AT2017gfo
Kilonova Radiative Transfer Confrontation (`v3.6.0`).

Usage:
    python -B verify_ab_initio_rprocess_kilonova.py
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

    mod_py = ROOT / "cufd" / "benchmarks" / "ab_initio_rprocess_kilonova_network.py"
    assert mod_py.exists(), f"Missing {mod_py}"

    # 1. Strict AST Zero-G, Zero-Fit, Zero-Phenomenological-EDF, Zero-Knob & Zero-Target-Pinning Audit
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "skyrme_t0",
        "gogny_d1s",
        "frdm2012",
        "hfb24",
        "delta_shift_up_quark",
        "delta_shift_u",
        "delta_u",
    }
    forbidden_imports = ("curve_fit", "least_squares", "polyfit", "sklearn")
    pure_forward_functions = {
        "_load_cufd_grid_inputs",
        "_ms_bunched_fermi_shell",
        "_build_cufd_nuclear_chart_at_grid",
        "_fermi_phase_integrals",
        "solve_single_waiting_point_pn_qrpa",
        "_solve_pn_qrpa_waiting_points_at_grid",
        "_solve_stiff_radau_rprocess_network_at_grid",
        "_solve_homologous_kilonova_rt_from_network",
        "_verify_sector4_sum_rules_wep_and_inversions",
    }
    forbidden_forward_literals = [
        (0.1222, 1.0e-5, "NUBASE2020 empirical 78Ni half-life"),
        (0.1268, 1.0e-5, "NUBASE2020 empirical 130Cd half-life"),
        (40.7, 1.0e-4, "Cantiello et al. 2018 empirical SBF distance to NGC 4993"),
        (129.62, 1.0e-3, "Prantzos et al. 2020 empirical Solar N=82 centroid"),
        (194.20, 1.0e-3, "Prantzos et al. 2020 empirical Solar N=126 centroid"),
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
            if node.name in pure_forward_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                        val = float(sub.value)
                        ln = getattr(sub, "lineno", 0)
                        if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                            raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py}:{ln}")
                        for ref_v, tol, desc in forbidden_forward_literals:
                            if abs(abs(val) - ref_v) < tol:
                                raise AssertionError(
                                    f"Forbidden {desc} literal {val} inside pure forward solver {node.name}:{ln}"
                                )
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert ".csv" not in sub.value.lower(), (
                            f"Forbidden empirical CSV file reference '{sub.value}' inside pure forward solver {node.name}"
                        )

    # 2. Verify Continuum Archive & Mathematical Derivation Document
    arch_path = ROOT / "rprocess_kilonova_continuum_results.json"
    assert arch_path.exists() and arch_path.stat().st_size > 25000, f"Missing or incomplete {arch_path.name}"
    doc_path = ROOT / "spsft_ab_initio_rprocess_kilonova_derivation.md"
    assert doc_path.exists() and doc_path.stat().st_size > 18000, f"Missing or incomplete {doc_path.name}"

    # 3. Cross-Step Traceability against Zero-Anchor CUFD Steps 5, 13, 14 & Gate 24
    s13 = json.loads((ROOT / "step13_continuum_results.json").read_text(encoding="utf-8"))["continuum_fine_grid_results"]
    s14 = json.loads((ROOT / "step14_continuum_results.json").read_text(encoding="utf-8"))["continuum_fine_grid_results"]
    s3d = json.loads((ROOT / "sigma_merger_3d_continuum_results.json").read_text(encoding="utf-8"))

    from cufd.benchmarks.ab_initio_rprocess_kilonova_network import (
        verify_ab_initio_rprocess_kilonova,
        verify_cached_rprocess_at2017gfo_sha256,
    )

    sha_live = verify_cached_rprocess_at2017gfo_sha256()
    assert sha_live["all_sha256_verified"] is True and sha_live["n_files_verified"] == 4

    res = verify_ab_initio_rprocess_kilonova(use_cached_archive=True)
    guar = res["principles_and_exactness_guarantees"]
    assert len(guar) == 6 and all(v is True for v in guar.values())
    assert res["all_gate27_passed"] is True

    # Verify 3-Grid Continuum Hierarchy:
    mg = res["multigrid_3grid_summary"]
    assert len(mg) == 3
    assert [int(r["step_grid_n_r"]) for r in mg] == [450, 550, 750]
    assert [int(r["n_rad_qrpa"]) for r in mg] == [180, 260, 360]
    assert [int(r["n_shells_rt"]) for r in mg] == [24, 36, 48]

    s1 = res["sector1_nuclear_chart_and_pn_qrpa"]
    s2 = res["sector2_stiff_radau_rprocess_network"]
    s3 = res["sector3_homologous_kilonova_at2017gfo"]
    s4 = res["sector4_sum_rules_wep_and_layer0_inversions"]
    live = res["live_runtime_verification"]

    # Traceability to Step 14 symmetry energy and Gate 24 baryonic binding reserve:
    assert abs(float(s1["a_asym_mev"]) - float(s14["esym_parabolic_n0_mev"])) < 1.0e-12
    dm_bind_ref = (
        float(s3d["premerger_gw170817_cold_stars"]["star1_1p46_msun"]["m_bar_msun"])
        + float(s3d["premerger_gw170817_cold_stars"]["star2_1p27_msun"]["m_bar_msun"])
        - (1.46 + 1.27)
    )
    assert abs(float(s2["dm_bind_gw170817_msun"]) - dm_bind_ref) < 1.0e-12
    assert abs(float(s2["m_ej_tot_msun"]) - (2.0 / 9.0) * dm_bind_ref) < 1.0e-12

    # Live runtime determinism & sum-rule assertions:
    assert live["sha256_verified"] is True
    assert live["cd130_live_ikeda_rel_err"] < 1.0e-12
    assert live["cd130_live_vs_archive_rel_diff"] < 1.0e-12
    assert live["rt_48shell_live_vs_archive_rel_diff"] < 1.0e-12

    # Quantitative physical & observational confrontation assertions:
    ame_c = s1["ame2020_nubase2020_confrontation"]
    sol_c = s2["prantzos2020_solar_confrontation"]
    kn_c = s3["at2017gfo_confrontation"]

    assert ame_c["mean_binding_rel_err_pct"] < 2.0
    assert ame_c["mean_abs_log10_t12_dex"] < 0.50
    assert sol_c["max_abs_peak_centroid_shift_a"] < 2.0
    assert 5.0e-6 <= float(s2["m_sr_synthesized_1p5d_msun"]) <= 1.0e-4
    assert kn_c["waxman_16epoch_mean_abs_dex"] < 0.25
    assert kn_c["villar_multiband_rms_full_mag"] < 0.80
    assert kn_c["delta_chi2_nolan_minus_full"] > 150.0
    assert s4["max_ikeda_sum_rule_rel_err"] < 1.0e-12
    assert s4["max_saha_detailed_balance_rel_err"] < 1.0e-12
    assert s4["max_radau_baryon_conservation_err"] < 1.0e-8
    assert s4["wep_cd130_decay_chain_rel_err"] < 1.0e-12
    assert s4["max_layer0_inv_err"] < 1.0e-12
    assert abs(s4["d_space_inv_ikeda"] - 3.0) < 1.0e-12
    assert abs(s4["delta_b_inv_ejecta"] - (2.0 / 9.0)) < 1.0e-12

    print("=" * 78)
    print("PASS: Suite [50] / Referee Gate 27 Standalone Verification Succeeded")
    print(f"  - AST Zero-G / Zero-Knob / Zero-Fit / Zero-Leakage Scan: CLEAN ({mod_py.name})")
    print(f"  - Runtime SHA-256 Provenance: {sha_live['n_files_verified']}/4 official collaboration files verified")
    print(
        f"  - Sector 1 Zero-Anchor Chart & pn-QRPA (180->260->360): Mean AME2020 B Err = {ame_c['mean_binding_rel_err_pct']:.3f}%, "
        f"Mean |Delta log10 T1/2| = {ame_c['mean_abs_log10_t12_dex']:.3f} dex, Ikeda Err = {s4['max_ikeda_sum_rule_rel_err']:.2e}"
    )
    print(
        f"  - Sector 2 Stiff Radau Network ({s2['n_nuclides']} nuclides): Peaks A = ({s2['peak_1_n50_centroid_a']:.2f}, "
        f"{s2['peak_2_n82_centroid_a']:.2f}, {s2['peak_re_nilsson_centroid_a']:.2f}, {s2['peak_3_n126_centroid_a']:.2f}), "
        f"M_Sr(1.5d) = {s2['m_sr_synthesized_1p5d_msun']:.3e} M_sun, Baryon Err = {s4['max_radau_baryon_conservation_err']:.2e}"
    )
    print(
        f"  - Sector 3 AT2017gfo Kilonova (24->36->48 shells): Waxman |Delta log10 L| = {kn_c['waxman_16epoch_mean_abs_dex']:.4f} dex, "
        f"Villar {kn_c['n_villar2017_evaluated_0p4_to_15d']}-pt RMS = {kn_c['villar_multiband_rms_full_mag']:.3f} mag "
        f"(No-Lanthanide Knockout = {kn_c['villar_multiband_rms_nolan_mag']:.3f} mag, dChi2 = +{kn_c['delta_chi2_nolan_minus_full']:.1f})"
    )
    print(
        f"  - Sector 4 Sum Rules, WEP & Layer-0 Inversions: Saha = {s4['max_saha_detailed_balance_rel_err']:.2e}, "
        f"130Cd->130Te WEP = {s4['wep_cd130_decay_chain_rel_err']:.2e}, Max Inv Err = {s4['max_layer0_inv_err']:.2e}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
