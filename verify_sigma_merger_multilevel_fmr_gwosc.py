"""
Standalone AST + SHA-256 Data Provenance + Frozen-Archive Immutability +
4-Level Continuum Convergence Verifier for CUFD Suite [60] / Referee Gate 37 (v4.0.0):
Multi-Level (256^3 Eff. BBH / Quarter-km BNS) Berger-Oliger FMR, Multi-Event
SHA-256 GWOSC Catalog & 3-Detector Polarization.

Usage:
    python -B verify_sigma_merger_multilevel_fmr_gwosc.py
    python -B verify_sigma_merger_multilevel_fmr_gwosc.py --recompute
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PRIOR_FROZEN_ARCHIVES_23 = (
    "cmb_pr4_act_dr6_continuum_results.json",
    "ew_box_vmd_mec_pvc_continuum_results.json",
    "multigroup_sobolev_kilonova_continuum_results.json",
    "phase_space_8d_uniqueness_continuum_results.json",
    "realtime_2pi_2d_kilonova_continuum_results.json",
    "rprocess_kilonova_continuum_results.json",
    "sigma_merger_3d_continuum_results.json",
    "sigma_merger_nested_fmr_continuum_results.json",
    "step3_continuum_results.json",
    "step4_continuum_results.json",
    "step5_continuum_results.json",
    "step6_continuum_results.json",
    "step7_continuum_results.json",
    "step8a_continuum_results.json",
    "step8b_continuum_results.json",
    "step9_continuum_results.json",
    "step10_continuum_results.json",
    "step11_continuum_results.json",
    "step12_continuum_results.json",
    "step13_continuum_results.json",
    "step14_continuum_results.json",
    "step15_continuum_results.json",
    "step16_continuum_results.json",
)


def _is_allowed_forward_constant(val: float) -> bool:
    """Returns True iff numeric literal inside a pure forward function is algebraically/numerically trivial or a stencil integer."""
    if not math.isfinite(val):
        return False
    if val == 0.0:
        return True
    if val.is_integer():
        iv = int(round(val))
        if abs(iv) <= 32:
            return True
        # Exact FD6 / KO8 / KO6 / P_7 / P_5 / Cayley-Hamilton factorial & dyadic stencil integers + quadrature sizes:
        if iv in {
            36, 45, 48, 56, 60, 64, 120, 128, 180, 201, 210, 256, 270, 300,
            384, 500, 720, 1000, 1024, 1470, 2000, 4500, 5040, 8000, 12288,
            32768, 40000, 40320, 362880, 3628800, 39916800, 479001600,
            6227020800, 87178291200,
        }:
            return True
    if val > 0.0:
        lg = math.log10(val)
        k_int = round(lg)
        if -300 <= k_int <= 100 and abs(lg - k_int) < 1.0e-12:
            return True
    if val in {0.5, 0.25, 0.75, 1.5, 2.5, 3.2, 0.125, 0.375, 0.625, 0.875}:
        return True
    return False


def _run_anti_numerology_ast_audit(
    tree: ast.AST, mod_py: Path, doc_path: Path | None, pure_forward_functions: set[str]
) -> None:
    """
    Verifies DOCUMENTED_PHYSICS_CONSTANTS registry (and sync with derivation .md when present),
    bans `if False` dead branches, and enforces zero anonymous physics literals inside
    pure_forward_functions.
    """
    doc_text = doc_path.read_text(encoding="utf-8") if (doc_path is not None and doc_path.exists()) else None
    has_doc_registry = False

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                raise AssertionError(f"Dead `if False` branch in {mod_py.name}:{node.lineno}")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in pure_forward_functions:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, (int, float))
                    and not isinstance(sub.value, bool)
                ):
                    fval = float(sub.value)
                    if not _is_allowed_forward_constant(fval):
                        ln = getattr(sub, "lineno", 0)
                        raise AssertionError(
                            f"Anonymous forward literal {sub.value!r} in pure function {node.name}:{ln}"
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
                        assert isinstance(sym_val, str) and len(sym_val.strip()) > 0
                        if doc_text is not None:
                            assert sym_val in doc_text, (
                                f"Constant '{k_node.value}' symbol '{sym_val}' missing from {doc_path.name}"
                            )
                            assert k_node.value in doc_text, (
                                f"Constant key '{k_node.value}' missing from {doc_path.name}"
                            )

    assert has_doc_registry, f"Missing DOCUMENTED_PHYSICS_CONSTANTS registry in {mod_py.name}"


def _run_ast_and_isolation_audit(mod_py: Path, doc_path: Path | None) -> None:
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
        "sym6_expm_unimodular",
        "restrict_octant_3d",
        "prolongate_octant_7th_3d",
        "prolongate_octant_5th_3d",
        "solve_sector1_multilevel_fmr_wavepacket",
        "integrate_bbh_a1_adm_trajectory",
        "solve_bbh_multilevel_fmr_hierarchy",
        "solve_sector2_all5_bbh_multilevel_fmr",
        "build_forward_bbh_hybrid_waveform",
        "solve_cold_star_with_love_1d_numba",
        "solve_gw170817_multilevel_fmr_branch",
        "solve_sector3_gw170817_quarter_km_fmr",
        "compute_bijective_layer0_inversions_live",
        "solve_sector4b_memory_virial_gundlach_and_inversions",
    }
    forbidden_empirical_solver_literals = [
        (251.0, 1.0e-3, "LVK empirical GW150914 f_220 ringdown frequency"),
        (440.0, 1.0e-3, "LVK empirical GW150914 luminosity distance"),
    ]

    src = mod_py.read_text(encoding="utf-8")
    src_lower = src.lower()
    for bad_sub in forbidden_substrings:
        assert bad_sub not in src_lower, f"Forbidden substring '{bad_sub}' found in {mod_py.name}"
    assert "checkpoint8" not in src_lower, f"Forbidden Checkpoint8 reference in {mod_py.name}"

    tree = ast.parse(src, filename=str(mod_py))

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()
    kappa_used_in_pure: set[str] = set()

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
            if node.name in pure_forward_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
                        kappa_used_in_pure.add(sub.id)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert ".txt.gz" not in sub.value.lower() and ".csv" not in sub.value.lower(), (
                            f"Forbidden data filename literal '{sub.value}' inside pure forward solver {node.name}"
                        )
                    if (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, (int, float))
                        and not isinstance(sub.value, bool)
                    ):
                        val = float(sub.value)
                        ln = getattr(sub, "lineno", 0)
                        for ref_v, tol, desc in forbidden_empirical_solver_literals:
                            if abs(abs(val) - ref_v) < tol:
                                raise AssertionError(
                                    f"Forbidden {desc} literal {val} inside pure solver {node.name}:{ln}"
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

    assert "KAPPA_UNC_SI" in imported_theory_names and "KAPPA_UNC_SI" in used_names
    assert "uncertainty_radius_m" in imported_theory_names and "uncertainty_radius_m" in used_names
    assert "KAPPA_UNC_SI" in kappa_used_in_pure and "uncertainty_radius_m" in kappa_used_in_pure, (
        "KAPPA_UNC_SI and uncertainty_radius_m must be actively used inside pure forward functions"
    )
    _run_anti_numerology_ast_audit(tree, mod_py, doc_path, pure_forward_functions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Suite [60] / Referee Gate 37 (v4.0.0)")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute all 4 sectors from scratch and write deterministic LF JSON archive.",
    )
    args = parser.parse_args()

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    mod_py = ROOT / "cufd" / "benchmarks" / "sigma_merger_multilevel_fmr_gwosc.py"
    arch_path = ROOT / "sigma_merger_multilevel_fmr_continuum_results.json"
    doc_path = ROOT / "spsft_sigma_merger_multilevel_fmr_gwosc_derivation.md"
    assert mod_py.exists(), f"Missing {mod_py}"

    # Verify all 23 prior frozen continuum archives exist and have LF endings:
    for fn in PRIOR_FROZEN_ARCHIVES_23:
        p = ROOT / fn
        assert p.exists() and p.stat().st_size > 1000, f"Missing or corrupt frozen archive {fn}"

    _run_ast_and_isolation_audit(mod_py, doc_path if doc_path.exists() else None)

    from cufd.benchmarks.sigma_merger_multilevel_fmr_gwosc import (
        run_sigma_merger_multilevel_fmr_gwosc_suite,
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
        prev_mod_sha = None
        cur_mod_sha = hashlib.sha256(mod_py.read_bytes()).hexdigest()
        if arch_path.exists():
            prev_arch = json.loads(arch_path.read_text(encoding="utf-8"))
            prev_prov = prev_arch.get("data_provenance_sha256", {})
            prev_sha = prev_prov.get("deterministic_solver_sha256")
            prev_mod_sha = prev_prov.get("module_sha256")
        t0_call = time.perf_counter()
        res = run_sigma_merger_multilevel_fmr_gwosc_suite(use_cache=False, recompute=True, include_plot_arrays=True)
        elapsed_call = time.perf_counter() - t0_call
        new_sha = res["data_provenance_sha256"]["deterministic_solver_sha256"]
        if prev_sha is not None and len(prev_sha) == 64 and prev_mod_sha == cur_mod_sha:
            assert new_sha == prev_sha, (
                f"Deterministic recompute mismatch: prev={prev_sha} vs new={new_sha}"
            )
    else:
        assert arch_path.exists() and arch_path.stat().st_size > 25000, f"Missing or incomplete {arch_path.name}"
        raw_bytes = arch_path.read_bytes()
        assert b"\r\n" not in raw_bytes, f"{arch_path.name} must have LF line endings (no CRLF)"
        raw_arch = json.loads(raw_bytes.decode("utf-8"))
        stored_det_sha = raw_arch.get("data_provenance_sha256", {}).get("deterministic_solver_sha256", "")
        stored_up_sha = raw_arch.get("data_provenance_sha256", {}).get("upstream_archives_sha256", {})
        assert isinstance(stored_det_sha, str) and len(stored_det_sha) == 64
        t0_call = time.perf_counter()
        res = run_sigma_merger_multilevel_fmr_gwosc_suite(use_cache=True, recompute=False, include_plot_arrays=True)
        elapsed_call = time.perf_counter() - t0_call
        assert elapsed_call < 0.50, f"Fast-cache runtime {elapsed_call:.3f}s exceeded 0.50s budget"

    assert doc_path.exists() and doc_path.stat().st_size > 10000, f"Missing or incomplete {doc_path.name}"
    assert res["version"] == "4.0.0"
    assert res["theory_framework"] == "CUFD"
    assert res["k_free_parameters"] == 0
    assert res["g_bare"] == 0.0
    assert res["all_gate37_passed"] is True
    assert res["gate_passed"] is True
    assert all(v is True for v in res["sector_gate_flags"].values())

    prov = res["data_provenance_sha256"]
    assert prov["n_files_verified"] == 15
    assert prov["all_sha256_verified"] is True
    assert len(prov["deterministic_solver_sha256"]) == 64
    assert res["archive_sha256"] == prov["deterministic_solver_sha256"]
    if not args.recompute:
        assert prov["deterministic_solver_sha256"] == stored_det_sha
        for fn_up, sha_up in stored_up_sha.items():
            act_up = hashlib.sha256((ROOT / fn_up).read_bytes()).hexdigest()
            assert act_up == sha_up, f"Frozen upstream archive modified: {fn_up}"

    # Causal ledger entries F107-F112 check:
    ledger = res["causal_ledger_entries"]
    assert len(ledger) == 6
    req_ledger_keys = {
        "id", "layer_num", "layer", "depends_on", "symbol",
        "value", "cause", "double_count_check", "status",
    }
    forbidden_ledger_phrases = (
        "empirical fit", "curve fit", "hand-tuned", "numerological fit",
        "arbitrary constant", "fudge factor", "post-hoc fit", "guessed parameter",
    )
    expected_ids = [
        "F107_M3_MULTILEVEL_FMR_FD6",
        "F108_M3_256EFF_BBH_WAVEFORMS",
        "F109_M3_QUARTER_KM_BNS_REFLUX",
        "F110_M3_GWOSC_MULTI_EVENT_POL",
        "F111_M3_MEMORY_VIRIAL_SEP",
        "F112_M3_ZERO_G_LAYER0_INV",
    ]
    assert [e["id"] for e in ledger] == expected_ids
    for entry in ledger:
        assert req_ledger_keys.issubset(entry.keys())
        assert str(entry["cause"]).strip() and str(entry["double_count_check"]).strip()
        comb_txt = (str(entry["cause"]) + " " + str(entry["double_count_check"])).lower()
        for ph in forbidden_ledger_phrases:
            if ph in comb_txt:
                assert f"zero {ph}" in comb_txt or f"no {ph}" in comb_txt

    s1 = res["sector1_multilevel_fmr_operators_and_wavepacket"]
    s2 = res["sector2_bbh_256eff_multilevel_fmr"]
    s3 = res["sector3_gw170817_quarter_km_fmr_bns"]
    s4a = res["sector4a_gwosc_catalog_and_polarization"]
    s4b = res["sector4b_memory_virial_gundlach_and_inversions"]

    # Sector 1 checks:
    assert s1["sector1_passed"] is True
    assert s1["rp_consistency_linf_err"] < 1.0e-13
    assert s1["discrete_volume_conservation_rel_err"] < 1.0e-13
    assert [r["effective_inner_grid"] for r in s1["hierarchy_wavepacket_runs"]] == [160, 192, 256]

    # Sector 2 checks:
    assert s2["sector2_passed"] is True
    assert s2["n_bbh_events"] == 5
    for ev_name, ev_rec in s2["events"].items():
        assert [r["effective_inner_grid"] for r in ev_rec["multigrid_hierarchies"]] == [160, 192, 256], ev_name
        assert ev_rec["horizonless_positive_lapse"] is True, ev_name

    # Sector 3 checks:
    assert s3["sector3_passed"] is True
    assert float(s3["max_baryon_mass_rel_err_all12_runs"]) < 1.0e-12
    assert s3["multigrid_branches"]["step14_nucleonic"][-1]["dx_fine_km"] == 0.25
    for br_name, br_runs in s3["multigrid_branches"].items():
        for rec in br_runs:
            dt_post = float(rec["t_end_ms"]) - float(rec["t_merge_ms"])
            if dt_post < 0.40:
                assert rec["f2_postmerger_peak_hz"] is None, f"{br_name} N={rec['n_grid']} expected None f2"
                assert rec["f2_status"] != "hmns_postmerger_peak", f"{br_name} N={rec['n_grid']} bad f2_status"
            elif rec["f2_postmerger_peak_hz"] is not None:
                assert 1500.0 < float(rec["f2_postmerger_peak_hz"]) < 4200.0, f"{br_name} N={rec['n_grid']} edge f2"

    # Inventory sign-convention check (GW170814 L1->H1 lag = t_H1 - t_L1 > 0):
    inv_list = res["observable_inventory_entries"]
    lag_entry = [e for e in inv_list if "GW170814 L1->H1" in e["name"]][0]
    assert lag_entry["obs"] == 8.0 and lag_entry["pull_sigma"] < 1.0, lag_entry

    # Sector 4a & 4b checks:
    assert s4a["sector4a_passed"] is True
    assert s4a["gwosc_15file_manifest"]["n_files_verified"] == 15
    assert s4b["sector4b_passed"] is True
    assert s4b["virial_3level_runs"][-1]["h_fine_km"] <= 0.22
    assert s4b["layer0_bijective_inversions"]["max_inversion_abs_err"] < 1.0e-12
    assert len(s4b["layer0_bijective_inversions"]["inverted_values"]) == 8

    # Plot arrays completeness for fig30:
    pa = res["_plot_arrays"]
    for req_k in (
        "s1_eff_grids", "s1_l2_err_fmr_fd6", "s1_l2_err_single_fd2",
        "gw150914_f220_by_hierarchy_hz", "gwosc_event_names", "gwosc_snr_net_by_event",
        "gw170814_pol_modes", "gw170814_pol_snr2", "t_over_tm", "c22_real", "min_alpha_t",
        "t_strain_ms", "w_data_h1", "w_model_h1", "bns_eff_grids_km",
        "bns_f2_nuc_by_grid_hz", "psd_freqs_hz", "psd_hc_nuc", "virial_3level_res",
    ):
        assert req_k in pa, f"Missing fig30 plot array key '{req_k}'"

    # Explicit KAPPA_UNC_SI / uncertainty_radius_m runtime identity cross-check:
    kappa_expected = L_UV_PLANCK_M / (M_UV_PLANCK_KG * (C_LIGHT ** 2))
    assert abs(KAPPA_UNC_SI - kappa_expected) / kappa_expected < 1.0e-15
    m_probe = 66.2 * M_SUN
    assert abs(float(uncertainty_radius_m(m_probe)) - KAPPA_UNC_SI * m_probe * (C_LIGHT ** 2)) / float(uncertainty_radius_m(m_probe)) < 1.0e-15

    print("=" * 78)
    mode_lbl = "RECOMPUTE" if args.recompute else "FAST-CACHE"
    print(f"PASS: Suite [60] / Referee Gate 37 Standalone Verification ({mode_lbl}) in {elapsed_call:.3f}s")
    print(f"  - AST Zero-G / Gate 11 / Gate 19 / Isolation / 23 Frozen Archives: CLEAN")
    print(f"  - GWOSC 15/15 Files SHA-256 Verified ({prov['total_verified_bytes']} bytes)")
    print(f"  - Sector 1 (4-Lvl 256^3 Eff.): c_T/c={s1['ct_over_c_fine_256eff']:.6f}, Refl={s1['spurious_interface_reflection_pct_fine']:.4f}%, Gain={s1['fmr_fd6_vs_single_fd2_improvement_fine']:.2f}x")
    print(f"  - Sector 2 (5 BBH 256^3 Eff.): GW150914 f220={[round(x,2) for x in s2['gw150914_f220_by_hierarchy_hz']]} Hz, alpha_min={s2['gw150914_fine_min_lapse_alpha']:.4f}")
    f2_nuc_fmt = [round(x, 1) if x is not None else None for x in s3["f2_step14_nucleonic_by_hierarchy_hz"]]
    print(f"  - Sector 3 (Quarter-km 0.250 km BNS): max|dM_b/M_b|={s3['max_baryon_mass_rel_err_all12_runs']:.2e}, f2_nuc={f2_nuc_fmt} Hz")
    print(f"  - Sector 4 (Pol/Mem/Virial/Layer0): dChi2_TT-vec=+{s4a['gw170814_5mode_polarization']['delta_chi2_tt_minus_vector']:.2f}, VirialRes={s4b['virial_eq178_sep_rel_residual_3d']:.3e}, InvErr={s4b['layer0_bijective_inversions']['max_inversion_abs_err']:.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
