"""
Standalone AST + SHA-256 Data Provenance + 3-Grid Continuum Convergence Verifier
for Suite [56] / Referee Gate 33:
Multi-Group Frequency-Resolved 2D Sobolev Expansion-Opacity & UV-to-NIR
Fluorescence Kilonova Transfer (`v3.9.0`).

Usage:
    python -B verify_multigroup_sobolev_kilonova.py
    python -B verify_multigroup_sobolev_kilonova.py --recompute
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _is_allowed_forward_constant(val: float) -> bool:
    """Returns True iff numeric literal inside a pure forward function is algebraically/numerically trivial."""
    if not math.isfinite(val):
        return False
    if val == 0.0:
        return True
    # 1. Small combinatoric/coordinate integers, exact grid/quadrature/buffer counts, or nuclear (Z, A) anchors:
    if val.is_integer():
        iv = int(round(val))
        if abs(iv) <= 16:
            return True
        if iv in {24, 32, 36, 48, 64, 120, 128, 150, 180, 200, 250, 300, 1000, 2048}:
            return True
        if iv in {28, 48, 78, 130, 204}:
            return True
    # 2. Exact powers of 10 in [-300, 10]:
    if val > 0.0:
        lg = math.log10(val)
        k_int = round(lg)
        if -300 <= k_int <= 10 and abs(lg - k_int) < 1.0e-12:
            return True
    # 3. Exact simple dyadic / half-integer constants:
    if val in {0.5, 0.25, 0.75, 1.5, 2.5}:
        return True
    # 4. Numerical stability & domain-step bounds (non-physics):
    if val in {0.999999, 700.0, 35.0, 40.0, 80.0, 120.0, 20.0, 1.01}:
        return True
    return False


def _run_anti_numerology_ast_audit(tree: ast.AST, mod_py: Path, doc_path: Path, pure_forward_functions: set[str]) -> None:
    """
    Verifies zero anonymous inline physics literals in pure_forward_functions,
    requires all astrophysical/atomic constants to live in DOCUMENTED_PHYSICS_CONSTANTS
    and be documented in spsft_multigroup_sobolev_kilonova_derivation.md, and bans
    hardcoded Gate 31 reference tables or dead `if False` branches.
    """
    doc_text = doc_path.read_text(encoding="utf-8")
    has_doc_registry = False

    for node in ast.walk(tree):
        # Ban `if False:` dead-code branches:
        if isinstance(node, (ast.If, ast.IfExp)):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                raise AssertionError(f"Dead `if False` branch in {mod_py.name}:{node.lineno}")

        if isinstance(node, ast.FunctionDef) and node.name in pure_forward_functions:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, (int, float))
                    and not isinstance(sub.value, bool)
                ):
                    val = float(sub.value)
                    if not _is_allowed_forward_constant(val):
                        raise AssertionError(
                            f"Anonymous non-trivial numeric literal {val} in pure forward function "
                            f"{node.name} ({mod_py.name}:{getattr(sub, 'lineno', 0)}) — "
                            "must be derived from cufd.theory or registered in DOCUMENTED_PHYSICS_CONSTANTS"
                        )

        if isinstance(node, ast.FunctionDef) and node.name in {
            "_load_gate31_baseline_metrics",
            "_run_sector3_at2017gfo_and_knockouts",
        }:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict) and len(sub.values) >= 6:
                    n_float_vals = sum(
                        1
                        for v in sub.values
                        if isinstance(v, ast.Constant)
                        and isinstance(v.value, (int, float))
                        and not isinstance(v.value, bool)
                    )
                    if n_float_vals >= 6:
                        raise AssertionError(
                            f"Hardcoded float dictionary ({n_float_vals} entries) in {node.name} "
                            f"({mod_py.name}:{getattr(sub, 'lineno', 0)})"
                        )

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id == "DOCUMENTED_PHYSICS_CONSTANTS":
                    has_doc_registry = True
                    val_node = node.value
                    assert isinstance(val_node, ast.Dict), "DOCUMENTED_PHYSICS_CONSTANTS must be a dict literal"
                    for k_node, v_node in zip(val_node.keys, val_node.values):
                        assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)
                        assert isinstance(v_node, ast.Dict)
                        entry_keys = {
                            kn.value: vn
                            for kn, vn in zip(v_node.keys, v_node.values)
                            if isinstance(kn, ast.Constant) and isinstance(kn.value, str)
                        }
                        assert {"symbol", "value", "provenance"}.issubset(entry_keys.keys()), (
                            f"DOCUMENTED_PHYSICS_CONSTANTS[{k_node.value}] missing required keys"
                        )
                        sym_val = entry_keys["symbol"].value
                        assert isinstance(sym_val, str) and sym_val in doc_text, (
                            f"Constant '{k_node.value}' symbol '{sym_val}' missing from {doc_path.name}"
                        )
                        assert k_node.value in doc_text, (
                            f"Constant key '{k_node.value}' missing from {doc_path.name}"
                        )

    assert has_doc_registry, f"Missing DOCUMENTED_PHYSICS_CONSTANTS registry in {mod_py.name}"


def _run_ast_and_isolation_audit(mod_py: Path, doc_path: Path) -> None:
    """Enforces zero-G, Gate 11, Gate 19, anti-numerology, and pure-forward isolation on mod_py."""
    du_tok = "delta_" + "u"
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "g_cgs",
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
        "_build_frequency_grid_and_planck_quad",
        "_planck_fractions_b_g",
        "_build_pauli_sobolev_and_fluorescence_operators",
        "_compute_karp_sobolev_opacities",
        "_run_sector1_pauli_sobolev_and_fluorescence",
        "_build_polar_funnel_2d_ejecta_grid",
        "_solve_batched_tridiagonal_thomas",
        "_solve_multigroup_2d_kilonova_pde_and_raytracer",
        "_run_sector2_ejecta_and_3grid_pde",
        "_run_sector4_conservation_wep_and_layer0_inversions",
    }

    src = mod_py.read_text(encoding="utf-8")
    src_lower = src.lower()
    for bad_sub in forbidden_substrings:
        assert bad_sub not in src_lower, f"Forbidden substring '{bad_sub}' found in {mod_py.name}"

    tree = ast.parse(src, filename=str(mod_py))

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()
    sector4_used_names: set[str] = set()

    pred_tokens = ("_pred", "_derived", "_cufd")
    obs_tokens = ("_obs", "_pdg", "_codata", "_planck_obs", "_ame2020", "_sm_")
    diag_tokens = ("err", "pull", "diff", "res", "chi2", "ratio", "vs", "dev", "tol", "rms", "bic", "aic")
    trivial_obs_floats = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_substrings), (
                    f"Forbidden fitting import '{alias.name}' in {mod_py.name}:{node.lineno}"
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_substrings), (
                    f"Forbidden fitting import '{alias.name}' in {mod_py.name}:{node.lineno}"
                )
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
            assert node.id.lower() not in forbidden_identifiers, (
                f"Forbidden identifier '{node.id}' in {mod_py.name}:{node.lineno}"
            )
        elif isinstance(node, ast.Attribute):
            assert node.attr.lower() not in forbidden_identifiers, (
                f"Forbidden attribute '{node.attr}' in {mod_py.name}:{node.lineno}"
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            val = float(node.value)
            ln = getattr(node, "lineno", 0)
            if val > 0.0 and (
                abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2
                or abs(val - 6.67430e-8) / 6.67430e-8 < 1.0e-2
            ):
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py.name}:{ln}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            arg_names = {a.arg for a in all_args}
            for a in all_args:
                assert a.arg.lower() not in forbidden_identifiers, (
                    f"Forbidden parameter name '{a.arg}' in {mod_py.name}:{node.lineno}:{node.name}"
                )
            assert len(arg_names.intersection({"c_b", "c_d", "c_u"})) < 2, (
                f"Forbidden float-knob signature in {mod_py.name}:{node.lineno}:{node.name}"
            )
            if node.name == "_run_sector4_conservation_wep_and_layer0_inversions":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        sector4_used_names.add(sub.id)
            if node.name in pure_forward_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert ".csv" not in sub.value.lower(), (
                            f"Forbidden CSV literal '{sub.value}' inside pure forward solver {node.name}"
                        )

            # Gate 11 obs -> pred leakage & 120-line duplicate float audit:
            obs_float_lines: list[tuple[float, int]] = []
            pred_assigns: list[tuple[ast.Assign, int]] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and sub.value is not None:
                    sub_lhs = [
                        t.id.lower()
                        for target in sub.targets
                        for t in ast.walk(target)
                        if isinstance(t, ast.Name)
                    ]
                    pure_pred_sub = [
                        nm for nm in sub_lhs
                        if any(pt in nm for pt in pred_tokens)
                        and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_pred_sub:
                        rhs_names = [t.id.lower() for t in ast.walk(sub.value) if isinstance(t, ast.Name)]
                        for rname in rhs_names:
                            if any(ot in rname for ot in obs_tokens) and "n_observables" not in rname:
                                raise AssertionError(
                                    f"Gate 11 obs->pred leakage '{rname}' in {mod_py.name}:{sub.lineno}"
                                )
                        pred_assigns.append((sub, int(getattr(sub, "lineno", 0))))
                    pure_obs_sub = [
                        nm for nm in sub_lhs
                        if any(ot in nm for ot in obs_tokens)
                        and "n_observables" not in nm
                        and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_obs_sub:
                        for cnode in ast.walk(sub.value):
                            if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                                fval = float(cnode.value)
                                if not fval.is_integer() and abs(fval) not in trivial_obs_floats:
                                    obs_float_lines.append((fval, int(getattr(sub, "lineno", 0))))
            for p_sub, p_line in pred_assigns:
                for cnode in ast.walk(p_sub.value):
                    if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                        pval = float(cnode.value)
                        if any(abs(pval - oval) == 0.0 and abs(p_line - o_line) <= 120 for oval, o_line in obs_float_lines):
                            raise AssertionError(
                                f"Gate 11 duplicate float leakage {pval} in {mod_py.name}:{p_line}"
                            )

    assert "KAPPA_UNC_SI" in imported_theory_names and "KAPPA_UNC_SI" in used_names, (
        "Must import and use KAPPA_UNC_SI from cufd.theory"
    )
    assert "uncertainty_radius_m" in imported_theory_names and "uncertainty_radius_m" in used_names, (
        "Must import and use uncertainty_radius_m from cufd.theory"
    )
    assert "KAPPA_UNC_SI" in sector4_used_names and "uncertainty_radius_m" in sector4_used_names, (
        "KAPPA_UNC_SI and uncertainty_radius_m must be actively used inside _run_sector4_conservation_wep_and_layer0_inversions"
    )
    _run_anti_numerology_ast_audit(tree, mod_py, doc_path, pure_forward_functions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Suite [56] / Referee Gate 33")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute all 3 continuum grids from scratch and verify deterministic match.",
    )
    args = parser.parse_args()

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    mod_py = ROOT / "cufd" / "benchmarks" / "multigroup_sobolev_kilonova_transfer.py"
    arch_path = ROOT / "multigroup_sobolev_kilonova_continuum_results.json"
    doc_path = ROOT / "spsft_multigroup_sobolev_kilonova_derivation.md"
    assert mod_py.exists(), f"Missing {mod_py}"
    assert doc_path.exists() and doc_path.stat().st_size > 10000, f"Missing or incomplete {doc_path.name}"
    _run_ast_and_isolation_audit(mod_py, doc_path)

    from cufd.benchmarks.multigroup_sobolev_kilonova_transfer import (
        run_multigroup_sobolev_kilonova_benchmark,
    )
    from cufd.theory import (
        C_LIGHT,
        KAPPA_UNC_SI,
        L_UV_PLANCK_M,
        M_SUN,
        M_UV_PLANCK_KG,
        uncertainty_radius_m,
    )

    stored_det_sha = ""
    stored_up_sha: dict[str, str] = {}
    if args.recompute:
        prev_sha = None
        if arch_path.exists():
            prev_arch = json.loads(arch_path.read_text(encoding="utf-8"))
            prev_sha = prev_arch.get("data_provenance_sha256", {}).get("deterministic_solver_sha256")
        t0_call = time.perf_counter()
        res = run_multigroup_sobolev_kilonova_benchmark(use_cache=False, recompute=True)
        elapsed_call = time.perf_counter() - t0_call
        new_sha = res["data_provenance_sha256"]["deterministic_solver_sha256"]
        if prev_sha is not None:
            assert new_sha == prev_sha, (
                f"Deterministic recompute mismatch: prev_sha={prev_sha} vs new_sha={new_sha}"
            )
    else:
        assert arch_path.exists() and arch_path.stat().st_size > 25000, f"Missing or incomplete {arch_path.name}"
        raw_arch = json.loads(arch_path.read_text(encoding="utf-8"))
        stored_det_sha = raw_arch.get("data_provenance_sha256", {}).get("deterministic_solver_sha256", "")
        stored_up_sha = raw_arch.get("data_provenance_sha256", {}).get("upstream_archives_sha256", {})
        assert isinstance(stored_det_sha, str) and len(stored_det_sha) == 64, (
            "Stored deterministic_solver_sha256 missing or invalid"
        )
        t0_call = time.perf_counter()
        res = run_multigroup_sobolev_kilonova_benchmark(use_cache=True, recompute=False)
        elapsed_call = time.perf_counter() - t0_call
        assert elapsed_call < 0.50, f"Fast-cache runtime {elapsed_call:.3f}s exceeded 0.50s budget"

    assert res["version"] in ("1.0.0", "3.9.0", "4.0.0")
    assert res["theory_framework"] == "CUFD"
    assert res["k_free_parameters"] == 0
    assert res["g_bare"] == 0.0
    assert res["all_gate33_passed"] is True
    assert all(v is True for v in res["sector_gate_flags"].values())

    prov = res["data_provenance_sha256"]
    assert prov["n_files_verified"] == 4
    assert prov["total_verified_bytes"] == 39452
    assert prov["all_sha256_verified"] is True
    assert len(prov["upstream_archives_sha256"]) == 2
    assert len(prov["deterministic_solver_sha256"]) == 64
    if not args.recompute:
        assert prov["deterministic_solver_sha256"] == stored_det_sha, (
            f"Cached deterministic_solver_sha256 mismatch: "
            f"computed={prov['deterministic_solver_sha256']} vs stored={stored_det_sha}"
        )
        assert prov["upstream_archives_sha256"] == stored_up_sha, (
            "Cached upstream_archives_sha256 mismatch vs stored archive"
        )

    guar = res["principles_and_exactness_guarantees"]
    req_guar = (
        "zero_newton_g",
        "uncertainty_gravity_kappa_unc_and_r_unc",
        "zero_fitted_parameters_k0",
        "zero_unfounded_numerology",
        "deterministic_recompute_verified",
        "bijective_layer0_inversions",
    )
    for k in req_guar:
        assert guar[k] is True, f"Required guarantee '{k}' is False"
    assert all(v is True for v in guar.values())

    ledger = res["causal_ledger_entries"]
    assert len(ledger) >= 3
    req_ledger_keys = {
        "id", "layer_num", "layer", "depends_on", "symbol",
        "value", "cause", "double_count_check", "status",
    }
    forbidden_ledger_phrases = (
        "empirical fit", "curve fit", "hand-tuned", "numerological fit",
        "arbitrary constant", "fudge factor", "post-hoc fit", "guessed parameter",
    )
    for entry in ledger:
        assert req_ledger_keys.issubset(entry.keys())
        assert str(entry["cause"]).strip() and str(entry["double_count_check"]).strip()
        comb_txt = (str(entry["cause"]) + " " + str(entry["double_count_check"])).lower()
        for ph in forbidden_ledger_phrases:
            if ph in comb_txt:
                assert f"zero {ph}" in comb_txt or f"no {ph}" in comb_txt, f"Forbidden phrase '{ph}' in {entry['id']}"

    s1 = res["sector1_pauli_sobolev_and_fluorescence_operators"]
    s2 = res["sector2_multigroup_2d_ejecta_and_3grid_convergence"]
    s3 = res["sector3_at2017gfo_confrontation_and_knockouts"]
    s4 = res["sector4_conservation_wep_and_layer0_inversions"]

    # Sector 1 assertions:
    assert [int(g["n_g"]) for g in s1["frequency_grids_3level"]] == [12, 14, 16]
    assert s1["max_planck_sum_err_all_grids"] < 1.0e-13
    assert s1["max_saha_fp_err_all_grids"] < 1.0e-10
    assert s1["max_fluorescence_col_sum_err_all_grids"] < 1.0e-13
    assert s1["max_fluorescence_downward_err_all_grids"] == 0.0
    assert s1["pauli_combinatorics_and_karp_sobolev"]["g_d_pauli_252"] == 252
    assert s1["pauli_combinatorics_and_karp_sobolev"]["g_f_pauli_3432"] == 3432

    # Sector 2 assertions (strict across all 3 grids, zero slack):
    assert [(int(g["n_vr"]), int(g["n_theta"]), int(g["n_g"])) for g in s2["multigrid_3level_convergence"]] == [
        (16, 12, 12),
        (24, 18, 14),
        (36, 24, 16),
    ]
    assert s2["max_ejecta_conservation_rel_err_all_grids"] < 1.0e-13
    assert s2["monotonic_3grid_convergence"] is True
    assert s2["rel_drift_l_iso25_1d_med_to_fine"] < 0.02
    for g_rec in s2["multigrid_3level_convergence"]:
        assert g_rec["max_newton_thermal_rel_err"] < 1.0e-10, (
            f"Unconverged thermalization on {g_rec['grid']}: {g_rec['max_newton_thermal_rel_err']}"
        )
        assert g_rec["max_saha_fp_err"] < 1.0e-10, (
            f"Unconverged Saha fixed point on {g_rec['grid']}: {g_rec['max_saha_fp_err']}"
        )
        assert g_rec["max_adi_pout_err"] < 1.0e-8, (
            f"ADI P_out conservation mismatch on {g_rec['grid']}: {g_rec['max_adi_pout_err']}"
        )
        assert g_rec["max_lambda_lp"] <= (1.0 / 3.0), (
            f"LP limiter > 1/3 on {g_rec['grid']}: {g_rec['max_lambda_lp']}"
        )
        assert g_rec["max_flux_over_cu"] <= 1.0, (
            f"Post-solve |F|/(c u) > 1.0 on {g_rec['grid']}: {g_rec['max_flux_over_cu']}"
        )
    assert s2["fine_max_lambda_lp"] <= (1.0 / 3.0)
    assert s2["fine_max_flux_over_cu"] <= 1.0
    assert s2["fine_max_newton_thermal_rel_err"] < 1.0e-10

    # Sector 3 assertions (verified improvement over Gate 31 + knockouts + frozen Gate 31 cross-check):
    conf = s3["at2017gfo_confrontation"]
    bc = res["baseline_comparison"]
    g31 = bc["gate31_2d_gray_baseline"]
    assert conf["gw_vlbi_inclination_deg"] == 25.0
    assert conf["n_villar2017_15band_0p4_to_15d"] == 482
    assert conf["n_villar2017_allfilter_0p4_to_15p3d"] == 511
    assert conf["villar_511pt_allfilter_rms_mag"] < g31["villar_511pt_allfilter_rms_mag"]
    assert conf["villar_15band_rms_mag"] < g31["villar_15band_rms_mag"]
    assert conf["villar_early_uvopt_rms_mag"] < g31["villar_early_uvopt_rms_mag"]
    assert conf["villar_early_lt1d_38pt_rms_mag"] < g31["villar_early_lt1d_38pt_rms_mag"]
    assert conf["swift_uvot_lt1d_4pt_rms_mag"] < g31["swift_uvot_lt1d_4pt_rms_mag"]
    assert conf["villar_late_nir_mae_mag"] <= g31["villar_late_nir_mae_mag"]
    assert conf["waxman_16epoch_mean_abs_dex"] < g31["waxman_16epoch_mean_abs_dex"]
    assert conf["waxman_21epoch_mean_abs_dex"] < g31["waxman_21epoch_mean_abs_dex"]
    assert conf["delta_chi2_no_fluorescence_minus_full"] > 0.0
    assert conf["delta_chi2_no_lanthanide_minus_full"] > 0.0

    # Frozen Gate 31 JSON cross-check (exact 7 scalar metrics + 8 archived bands):
    g31_arch_path = ROOT / "realtime_2pi_2d_kilonova_continuum_results.json"
    g31_arch = json.loads(g31_arch_path.read_text(encoding="utf-8"))
    g31_c3 = g31_arch["sector3_2d_kilonova_pde_and_at2017gfo"]["at2017gfo_2d_vs_1d_confrontation"]
    assert g31["villar_511pt_allfilter_rms_mag"] == float(g31_c3["villar_511pt_allfilter_rms_2d_25deg_mag"])
    assert g31["villar_15band_rms_mag"] == float(g31_c3["villar_15band_rms_2d_25deg_mag"])
    assert g31["villar_early_uvopt_rms_mag"] == float(g31_c3["villar_early_uvopt_rms_2d_25deg_mag"])
    assert g31["villar_late_nir_mae_mag"] == float(g31_c3["villar_late_nir_mae_2d_25deg_mag"])
    assert g31["waxman_16epoch_mean_abs_dex"] == float(g31_c3["waxman_16epoch_mean_abs_dex_2d"])
    assert g31["waxman_21epoch_mean_abs_dex"] == float(g31_c3["waxman_all21_mean_abs_dex_2d"])
    assert g31["waxman_early_teff_mean_rel_err_pct"] == float(g31_c3["waxman_early_teff_mean_rel_err_pct_2d"])

    pa = res["_plot_arrays"]
    g31_pa = g31_arch["_plot_arrays"]
    tb_g31 = g31_pa["t_eval_days"]
    mags_g31_saved = g31_pa["mags_25deg_full"]
    vil_path = ROOT / "cufd" / "data" / "rprocess_at2017gfo" / "villar2017_at2017gfo_photometry.csv"
    with vil_path.open(encoding="utf-8") as f_vil:
        vil_rows = list(csv.DictReader(f_vil))
    b_comp = pa["band_rms_comparison"]
    g31_rms_map = dict(zip(b_comp["bands"], b_comp["gate31_rms_mag"]))
    import numpy as np
    tb_g31_arr = np.array(tb_g31, dtype=float)
    for b_saved in ("u", "g", "r", "i", "z", "J", "H", "Ks"):
        sq_chk = [
            (float(np.interp(float(r["phase_days"]), tb_g31_arr, mags_g31_saved[b_saved])) - float(r["mag_ab"])) ** 2
            for r in vil_rows
            if r["band"].strip() == b_saved and 0.4 <= float(r["phase_days"]) <= 15.3
        ]
        rms_chk = math.sqrt(float(np.mean(sq_chk)))
        assert abs(rms_chk - g31_rms_map[b_saved]) < 1.0e-12, (
            f"Gate 31 archived band {b_saved} RMS mismatch: {rms_chk} vs {g31_rms_map[b_saved]}"
        )

    # Sector 4 assertions + explicit KAPPA_UNC_SI / uncertainty_radius_m runtime formula checks:
    assert s4["viewing_angle_4pi_and_freq_flux_conservation"]["max_rel_err_all_epochs"] < 1.0e-12
    assert s4["viewing_angle_4pi_and_freq_flux_conservation"]["max_per_group_rel_err_all_epochs"] < 1.0e-12
    assert len(s4["zero_g_decay_chain_wep"]["chains"]) == 3
    for ch_rec in s4["zero_g_decay_chain_wep"]["chains"]:
        assert ch_rec["zero_g_wep_rel_err"] < 1.0e-13
    assert s4["zero_g_decay_chain_wep"]["max_wep_rel_err"] < 1.0e-13
    assert len(s4["layer0_bijective_inversions"]) >= 6
    assert s4["max_layer0_inv_err"] < 1.0e-8

    kappa_expected = L_UV_PLANCK_M / (M_UV_PLANCK_KG * (C_LIGHT ** 2))
    assert abs(KAPPA_UNC_SI - kappa_expected) / kappa_expected < 1.0e-15
    m_ej_kg = float(s2["m_ej_tot_msun"]) * M_SUN
    r_unc_fn = float(uncertainty_radius_m(m_ej_kg))
    r_unc_geom = (m_ej_kg / M_UV_PLANCK_KG) * L_UV_PLANCK_M
    r_unc_kap = KAPPA_UNC_SI * m_ej_kg * (C_LIGHT ** 2)
    assert abs(r_unc_fn - r_unc_geom) / r_unc_geom < 1.0e-15
    assert abs(r_unc_fn - r_unc_kap) / r_unc_kap < 1.0e-15

    # Plot arrays completeness for fig26:
    assert len(pa["mags_25deg_full"]) == 29
    assert len(pa["sed_snapshots"]) == 3
    assert len(pa["plot_photometry_points"]) == 29
    assert len(pa["waxman_plot_points"]) == 21

    print("=" * 78)
    mode_lbl = "RECOMPUTE" if args.recompute else "FAST-CACHE"
    print(f"PASS: Suite [56] / Referee Gate 33 Standalone Verification ({mode_lbl}) Succeeded")
    print(f"  - AST Zero-G / Gate 11 / Gate 19 / Isolation Scan: CLEAN ({mod_py.name})")
    print(f"  - Runtime & SHA-256: {prov['n_files_verified']}/4 CSVs + 2 upstream JSONs verified in {elapsed_call:.3f}s")
    print(
        f"  - 3-Grid Drift (16x12x12->24x18x14->36x24x16): "
        f"{s2['rel_drift_l_iso25_1d_coarse_to_med']:.4f} -> {s2['rel_drift_l_iso25_1d_med_to_fine']:.4f}"
    )
    print(
        f"  - AT2017gfo 25 deg: 511-pt={conf['villar_511pt_allfilter_rms_mag']:.4f} (G31 {g31['villar_511pt_allfilter_rms_mag']:.4f}), "
        f"482-pt={conf['villar_15band_rms_mag']:.4f} (G31 {g31['villar_15band_rms_mag']:.4f}), "
        f"UVOT<1d={conf['swift_uvot_lt1d_4pt_rms_mag']:.4f} (G31 {g31['swift_uvot_lt1d_4pt_rms_mag']:.4f}), "
        f"Waxman 16/21={conf['waxman_16epoch_mean_abs_dex']:.4f}/{conf['waxman_21epoch_mean_abs_dex']:.4f}"
    )
    print(
        f"  - Knockouts: dChi2(NoFluor)=+{conf['delta_chi2_no_fluorescence_minus_full']:.1f}, "
        f"dChi2(NoLan)=+{conf['delta_chi2_no_lanthanide_minus_full']:.1f}"
    )
    print(
        f"  - Conservation & Invariants: 4pi+freq={s4['viewing_angle_4pi_and_freq_flux_conservation']['max_rel_err_all_epochs']:.2e}, "
        f"WEP={s4['zero_g_decay_chain_wep']['max_wep_rel_err']:.2e}, "
        f"Layer0({len(s4['layer0_bijective_inversions'])})={s4['max_layer0_inv_err']:.2e}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
