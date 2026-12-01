#!/usr/bin/env python3
"""
Standalone Referee Gate 38 Verifier (Suite [61], v4.0.0)
=======================================================
Verifies `cufd/benchmarks/cosmic_web_128_weno5_reionization.py`, its cached
deterministic LF JSON archive `cosmic_web_128_weno5_reionization_continuum_results.json`,
and its mathematical derivation document `spsft_cosmic_web_128_weno5_reionization_derivation.md`.

Usage:
    python -B verify_cosmic_web_128_weno5_reionization.py
    python -B verify_cosmic_web_128_weno5_reionization.py --recompute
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
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cosmic_web_128_weno5_reionization.py"
DOC_PATH = REPO_ROOT / "spsft_cosmic_web_128_weno5_reionization_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "cosmic_web_128_weno5_reionization_continuum_results.json"

FROZEN_ARCHIVE_SHA256: dict[str, str] = {
    "cmb_pr4_act_dr6_continuum_results.json": "6f49a5bc66473c2a3e52a93d0090a3efc63971ae80f99a12f49155ffc4decabb",
    "ew_box_vmd_mec_pvc_continuum_results.json": "dcfdc0f5a3d02b239bc10513abfbdb6642f727240c8d64c738afac81aa1c6295",
    "multigroup_sobolev_kilonova_continuum_results.json": "0b475fc78a6e1c1c5ea3d2ad60c066943d09158c005992ef0005cff001dd5bac",
    "phase_space_8d_uniqueness_continuum_results.json": "a2cd370014142f2e0ee20bc3adecbdc0a1552b39b8b9dcb6fc0131c380ae84be",
    "realtime_2pi_2d_kilonova_continuum_results.json": "ca927bda4058285b5b5c794556b4c90a53db690f0d91795f01d4ea7718303285",
    "rprocess_kilonova_continuum_results.json": "d76490ae8f534e880316d57f645b47122a3fedcf95d974e92dc9c3e535055bbf",
    "step3_continuum_results.json": "47c14f1975d20b3587a9e44b088ba5c8b8e6fa5e4355f49f3b835b19d8d778fd",
    "step4_continuum_results.json": "80b24146c36912f0f36c5e5af0b9e028442177ddfbec59b5d8e3bb60fc1dec77",
    "step5_continuum_results.json": "dcb2eb23a8c911d9e578f553a462d3a3e7d70e0a258998143512047d0a4f9e7e",
    "step6_continuum_results.json": "1185b65f076c5164b8854f046e4f9e2ede68090abd09031ae0406fc1ce476a2e",
    "step7_continuum_results.json": "328289236c94bde69b1dbc92de2f35998118cdc0fa23371b2590450d2a24f0a5",
    "step8a_continuum_results.json": "156a48f79d661cb2a3f395a2773abc97b31b6768970af6d99a4c0942542675b4",
    "step8b_continuum_results.json": "698cba7c173c12fd3342581bb9c14ab315ed944a3f41b746d465edbceb480566",
    "step9_continuum_results.json": "9c3b5dbaea7af2b83fe15bcd51123d029f4a6f956cb3a88d8033be35f194f3c4",
    "step10_continuum_results.json": "05d8a112b1718081b226007d29caeb3fc83b4c77537ff222d09b365056569c90",
    "step11_continuum_results.json": "b953d405ee596ea94dcdb2966c7f457cc9fe3a1a4346d000e18d98c10a363b8a",
    "step12_continuum_results.json": "719d2ec17a9652722b652022aff9317788e9c2d298c7f32bc31d3289cc533685",
    "step13_continuum_results.json": "e57d8ea65aff2f8b42762448747618a1c64c4f7b879788288708333df04a98e5",
    "step14_continuum_results.json": "10ba66329ade3f6727478e482f2d013888a445d07d808ea7eb941c6d0fa7a677",
    "step15_continuum_results.json": "5f79e47fc3890b58b1f3ec9df2dde3094d4193dbff22e719e7077b5f6aac1aba",
    "step16_continuum_results.json": "b5d77c236728454bd6944d98e5778dd93ea227f085d90906536a9d83553a026b",
}

REQUIRED_CAUSAL_KEYS: tuple[str, ...] = (
    "id",
    "layer_num",
    "layer",
    "depends_on",
    "symbol",
    "value",
    "cause",
    "double_count_check",
    "status",
)


def _run_ast_and_doc_audit(require_doc: bool = True) -> None:
    """Enforces Zero-G, k=0, Gate 11, Gate 19, no-tanh, no-v_boost_geom, and doc-sync."""
    if not SOLVER_PATH.is_file():
        raise AssertionError(f"Missing solver module: {SOLVER_PATH}")
    if require_doc and not DOC_PATH.is_file():
        raise AssertionError(f"Missing derivation doc: {DOC_PATH}")

    src = SOLVER_PATH.read_text(encoding="utf-8")
    src_lower = src.lower()
    doc_txt = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.is_file() else None
    tree = ast.parse(src, filename=str(SOLVER_PATH))

    forbidden_substrings = (
        "curve_" + "fit",
        "least_" + "squares",
        "poly" + "fit",
        "sk" + "learn",
        "checkpoint8",
        "6.67430e-11",
        "6.67430e-8",
        "m_nucleon_" + "anchor",
    )
    for bad in forbidden_substrings:
        if bad in src_lower:
            raise AssertionError(f"Forbidden token {bad!r} in {SOLVER_PATH.name}")

    du_tok = "delta_" + "u"
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "g_cgs",
        "v_boost_geom",
        "tanh",
        du_tok,
        du_tok + "_val",
        du_tok + "_op",
        "delta_shift_u",
        "delta_shift_up_quark",
    }
    cb_cd_cu = {"c_b", "c_d", "c_u"}
    pure_forward_functions = {
        "_kappa_unc_eff",
        "_r_unc_eff_m",
        "_solve_isolated_3d_6field_pde",
        "_solve_sector1_pde_holonomy_and_xcop",
        "_compute_forward_turnaround_infall_kms",
        "_evolve_3d_weno5_two_body_cluster",
        "_evolve_3d_weno5_abell520_3filament",
        "_solve_sector2_weno5_4cluster_mergers",
        "_solve_sector3_cosmic_web_and_live_3d_reionization",
        "_solve_sector4_wep_and_layer0_inversions",
    }

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()
    kappa_used_in_pure: set[str] = set()
    has_doc_registry = False

    pred_tokens = ("_pred", "_derived", "_cufd")
    obs_tokens = ("_obs", "_pdg", "_codata", "_planck_obs", "_ame2020", "_sm_")
    diag_tokens = ("err", "pull", "diff", "res", "chi2", "ratio", "vs", "dev", "tol", "rms", "bic", "aic")
    trivial_obs_floats = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0}

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                raise AssertionError(f"Dead `if False` branch in {SOLVER_PATH.name}:{node.lineno}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id == "DOCUMENTED_PHYSICS_CONSTANTS":
                    has_doc_registry = True
                    val_node = node.value
                    assert isinstance(val_node, ast.Dict), "DOCUMENTED_PHYSICS_CONSTANTS must be a dict literal"
                    for k_node, v_node in zip(val_node.keys, val_node.values):
                        assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)
                        assert isinstance(v_node, ast.Dict)
                        ek = {
                            kn.value: vn
                            for kn, vn in zip(v_node.keys, v_node.values)
                            if isinstance(kn, ast.Constant) and isinstance(kn.value, str)
                        }
                        assert {"symbol", "value", "provenance"}.issubset(ek.keys())
                        sym_val = ek["symbol"].value
                        assert isinstance(sym_val, str) and len(sym_val.strip()) > 0
                        if doc_txt is not None:
                            assert k_node.value in doc_txt, f"Key {k_node.value!r} missing from {DOC_PATH.name}"
                            assert sym_val in doc_txt, f"Symbol {sym_val!r} missing from {DOC_PATH.name}"
        elif isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in ("curve_fit", "least_squares", "polyfit", "sklearn")):
                    raise AssertionError(f"Gate 11 forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if any(tok in alias.name or tok in node.module for tok in ("curve_fit", "least_squares", "polyfit", "sklearn")):
                    raise AssertionError(f"Gate 11 forbidden import: {node.module}.{alias.name}")
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
            if node.id.lower() in forbidden_identifiers:
                raise AssertionError(f"Forbidden identifier {node.id!r} in {SOLVER_PATH.name}:{node.lineno}")
        elif isinstance(node, ast.Attribute):
            if node.attr.lower() in forbidden_identifiers:
                raise AssertionError(f"Forbidden attribute {node.attr!r} in {SOLVER_PATH.name}:{node.lineno}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            arg_names = {a.arg for a in all_args}
            if len(arg_names & cb_cd_cu) >= 2:
                raise AssertionError(f"Gate 19 multi-arg violation in {node.name}: {arg_names & cb_cd_cu}")

            if node.name in pure_forward_functions:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
                        kappa_used_in_pure.add(sub.id)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        if ".csv" in sub.value.lower() or ".fits" in sub.value.lower():
                            raise AssertionError(f"Forbidden data filename {sub.value!r} in {node.name}")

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
                        if any(pt in nm for pt in pred_tokens) and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_pred_sub:
                        rhs_names = [t.id.lower() for t in ast.walk(sub.value) if isinstance(t, ast.Name)]
                        for rname in rhs_names:
                            if any(ot in rname for ot in obs_tokens) and "n_observables" not in rname:
                                raise AssertionError(f"Gate 11 obs->pred leakage '{rname}' in {node.name}:{sub.lineno}")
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
                            raise AssertionError(f"Gate 11 duplicate float leakage {pval} in {node.name}:{p_line}")

    assert has_doc_registry, "Missing DOCUMENTED_PHYSICS_CONSTANTS registry"
    for req_sym in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
        assert req_sym in imported_theory_names and req_sym in used_names, f"Missing cufd.theory import/use of {req_sym}"
        assert req_sym in kappa_used_in_pure, f"{req_sym} not used inside pure forward functions"


def _verify_frozen_archives() -> None:
    for fname, expected_sha in FROZEN_ARCHIVE_SHA256.items():
        fpath = REPO_ROOT / fname
        if not fpath.is_file():
            raise AssertionError(f"Frozen archive missing: {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_sha:
            raise AssertionError(f"Frozen archive modified ({fname}): expected {expected_sha}, got {actual}")


def _verify_payload_contract(res: dict[str, Any], recompute_mode: bool) -> None:
    from cufd.benchmarks.cosmic_web_128_weno5_reionization import _canonical_payload_sha256

    assert res.get("suite") == "cosmic_web_128_weno5_reionization"
    assert res.get("suite_number") == 61 and res.get("gate_number") == 38
    assert str(res.get("version")) in ("1.0.0", "3.9.0", "4.0.0")
    assert res.get("k_free_parameters") == 0 and res.get("g_bare") == 0.0
    assert res.get("gate_passed") is True and res.get("all_gate38_passed") is True
    assert all(bool(v) for v in res.get("sector_gate_flags", {}).values())

    det_sha_expected = _canonical_payload_sha256(res)
    prov = res.get("data_provenance_sha256", {})
    assert prov.get("deterministic_physics_payload_sha256") == det_sha_expected, "Deterministic SHA-256 mismatch"
    assert prov.get("all_sha256_verified") is True
    assert ARCHIVE_PATH.is_file(), f"Missing output archive: {ARCHIVE_PATH}"
    raw_bytes = ARCHIVE_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, f"{ARCHIVE_PATH.name} must have LF line endings (no CRLF)"
    disk_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert res.get("archive_sha256") == disk_sha, "Archive SHA-256 mismatch"

    # Sector 1:
    s1 = res["sector1_pde_holonomy_and_xcop"]
    assert s1["fe_numba_nu_max_rel_err"] < 1.0e-13
    assert s1["gateaux_action_rel_err"] < 1.0e-7
    assert s1["curl_periodic_max_rel"] < 1.0e-13
    assert s1["max_greens_parity_err"] < 1.0e-13
    assert s1["monotone_spherical_convergence"] is True
    assert s1["spherical_3d_vs_1d_err_pct"]["128"] < 0.5
    hol = s1["s1_filament_holonomy"]
    assert 1.0 <= hol["w_eff_3d_min"] <= hol["w_eff_3d_max"] <= (2.0 * math.pi + 1.0e-9)

    # Sector 2:
    s2 = res["sector2_weno5_hllc_4clusters"]
    assert s2["sod_1d_unit_check"]["rho_post_shock_rel_err"] < 0.01
    assert s2["sod_1d_unit_check"]["rho_post_contact_rel_err"] < 0.01
    assert s2["max_mass_conservation_rel_err_all12_runs"] < 1.0e-12
    for ck in ("bullet", "el_gordo", "macs_j0025", "abell_520"):
        for gl in ("coarse", "medium", "fine"):
            assert gl in s2["clusters"][ck], f"Missing {ck}/{gl}"
    assert s2["clusters"]["bullet"]["fine"]["newton_mass_deficit_factor"] > 5.0

    # Sector 3:
    s3 = res["sector3_cosmic_web_and_live_reionization"]
    for gl in ("coarse", "medium", "fine"):
        assert gl in s3["web_and_reionization_by_grid"]
    w_f = s3["web_and_reionization_by_grid"]["fine"]
    assert w_f["curl_free_max_rel"] < 1.0e-13
    assert w_f["tidal_trace_identity_err"] < 1.0e-11
    assert 0.999999 <= w_f["w_eff_min"] <= w_f["w_eff_max"] <= (2.0 * math.pi + 1.0e-9)

    # Sector 4:
    s4 = res["sector4_wep_and_layer0_inversions"]
    assert s4["zero_g_wep"]["max_wep_rel_err"] < 1.0e-13
    assert len(s4["layer0_inversions"]) >= 6 and s4["max_layer0_inv_err"] < 1.0e-11

    # Causal ledger entries F113-F118:
    ledger = res.get("causal_ledger_entries", [])
    assert len(ledger) == 6, f"Expected 6 causal entries F113-F118, got {len(ledger)}"
    forbidden_phrases = (
        "empirical fit", "curve fit", "hand-tuned", "numerological fit",
        "arbitrary constant", "fudge factor", "post-hoc fit", "guessed parameter",
    )
    for idx, entry in enumerate(ledger, start=113):
        assert str(entry.get("id", "")).startswith(f"F{idx}_"), f"Bad causal id: {entry.get('id')}"
        assert int(entry.get("layer_num", 0)) >= 6
        for rk in REQUIRED_CAUSAL_KEYS:
            assert rk in entry
        comb = (str(entry["cause"]) + " " + str(entry["double_count_check"])).lower()
        for ph in forbidden_phrases:
            if ph in comb:
                assert f"zero {ph}" in comb or f"no {ph}" in comb

    obs_entries = res.get("observable_inventory_entries", [])
    assert obs_entries and all("name" in e and "pred" in e and "obs" in e for e in obs_entries)

    pa = res.get("_plot_arrays", {})
    for req_k in (
        "grid_levels", "spherical_err_pct_by_grid", "xcop_1mb_by_grid",
        "tau_reio_by_grid", "filament_holonomy", "cluster_maps_fine",
        "reionization_curves", "obs_rows", "wep_rel_errs", "inv_rel_errs",
    ):
        assert req_k in pa, f"Missing fig31 plot array key {req_k!r}"

    # Live runtime KAPPA_UNC_SI / uncertainty_radius_m identity check:
    from cufd.theory import C_LIGHT, KAPPA_UNC_SI, L_UV_PLANCK_M, M_SUN, M_UV_PLANCK_KG, uncertainty_radius_m
    kappa_exp = L_UV_PLANCK_M / (M_UV_PLANCK_KG * (C_LIGHT ** 2))
    assert abs(KAPPA_UNC_SI - kappa_exp) / kappa_exp < 1.0e-15
    m_probe = 1.055e14 * M_SUN
    r_probe = float(uncertainty_radius_m(m_probe))
    assert abs(r_probe - KAPPA_UNC_SI * m_probe * (C_LIGHT ** 2)) / r_probe < 1.0e-15


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Suite [61] / Referee Gate 38 (v4.0.0)")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 64^3 -> 96^3 -> 128^3 solver and write JSON archive")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    _run_ast_and_doc_audit(require_doc=not args.recompute)
    _verify_frozen_archives()

    from cufd.benchmarks.cosmic_web_128_weno5_reionization import run_cosmic_web_128_weno5_reionization_suite

    prev_det_sha = None
    if args.recompute and ARCHIVE_PATH.is_file():
        prev_arch = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
        prev_det_sha = prev_arch.get("data_provenance_sha256", {}).get("deterministic_physics_payload_sha256")

    res = run_cosmic_web_128_weno5_reionization_suite(
        use_cache=not args.recompute,
        recompute=args.recompute,
        include_plot_arrays=True,
    )
    if args.recompute and prev_det_sha:
        new_det_sha = res["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
        assert new_det_sha == prev_det_sha, f"Deterministic recompute mismatch: {prev_det_sha} != {new_det_sha}"

    _verify_payload_contract(res, recompute_mode=args.recompute)
    elapsed = time.perf_counter() - t_start
    if not args.recompute:
        live_dt = float(res.get("live_cache_verification_elapsed_s", elapsed))
        assert live_dt < 0.5, f"Cached live verification too slow: {live_dt:.4f}s >= 0.5s"

    s1 = res["sector1_pde_holonomy_and_xcop"]
    s2 = res["sector2_weno5_hllc_4clusters"]
    s3 = res["sector3_cosmic_web_and_live_reionization"]
    s4 = res["sector4_wep_and_layer0_inversions"]
    w_f = s3["web_and_reionization_by_grid"]["fine"]
    print(
        f"[Gate 38 / Suite 61 PASS] mode={'recompute' if args.recompute else 'cached'} "
        f"elapsed={elapsed:.3f}s det_sha={res['data_provenance_sha256']['deterministic_physics_payload_sha256'][:16]}... "
        f"| sph_128={s1['spherical_3d_vs_1d_err_pct']['128']:.4f}%, 1-b={s1['one_minus_b_3d_triax_fine_128']:.4f} "
        f"| max_dM/M={s2['max_mass_conservation_rel_err_all12_runs']:.2e}, "
        f"Bullet_M={s2['clusters']['bullet']['fine']['m_lens_main_ap_e14']:.2f}e14, "
        f"A520_P3={s2['clusters']['abell_520']['fine']['m_lens_peak3_150kpc_e13']:.2f}e13 "
        f"| tau_reio={w_f['tau_reio']:.5f} (z50={w_f['z_reio_50pct']:.2f}) "
        f"| WEP={s4['zero_g_wep']['max_wep_rel_err']:.2e}, L0_inv={s4['max_layer0_inv_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
