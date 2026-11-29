#!/usr/bin/env python3
"""
Standalone Referee Gate 48 Verifier (Suite [71] / CUFD v4.4.0)
==============================================================
Verifies `cufd/benchmarks/spt3g_d1_nlo_sphaleron_multik_theta_star.py`,
its cached LF JSON archive `spt3g_d1_nlo_sphaleron_theta_star_continuum_results.json`,
and its derivation document `spsft_spt3g_d1_nlo_sphaleron_theta_star_derivation.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "spt3g_d1_nlo_sphaleron_multik_theta_star.py"
DOC_PATH = REPO_ROOT / "spsft_spt3g_d1_nlo_sphaleron_theta_star_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "spt3g_d1_nlo_sphaleron_theta_star_continuum_results.json"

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


def _audit_ast_safety(path: Path, src: str, tree: ast.Module, is_solver: bool) -> None:
    forbidden_fit_tokens = ("curve_" + "fit", "sk" + "learn", "least_" + "squares", "poly" + "fit")
    forbidden_grav_tokens = ("G_NEW" + "TON", "6.67430" + "e-11", "M_NUCLEON_" + "ANCHOR_MEV")
    forbidden_legacy_pkg = "cu" + "fg"
    forbidden_g19_names = {
        "DELTA_SHIFT_UP_QUARK",
        "delta_shift_" + "u",
        "delta_" + "u",
        "delta_" + "u_val",
        "delta_" + "u_op",
    }
    cb_cd_cu = {"c_" + "b", "c_" + "d", "c_" + "u"}

    if forbidden_legacy_pkg in src.lower():
        raise AssertionError(f"Forbidden legacy package token found in {path.name}")

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in forbidden_fit_tokens):
                    raise AssertionError(f"Gate 11 violation in {path.name}: {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if any(tok in alias.name or tok in node.module for tok in forbidden_fit_tokens):
                    raise AssertionError(f"Gate 11 violation in {path.name}: {node.module}.{alias.name}")
        if isinstance(node, ast.Name):
            used_names.add(node.id)
            if node.id in forbidden_g19_names:
                raise AssertionError(f"Gate 19 violation in {path.name}: {node.id}")
            if node.id in forbidden_grav_tokens:
                raise AssertionError(f"Zero-G / anchor violation in {path.name}: {node.id}")
        if isinstance(node, ast.FunctionDef):
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            if len(args & cb_cd_cu) >= 2:
                raise AssertionError(f"Gate 19 multi-arg violation in {path.name}:{node.name}")

    for tok in forbidden_grav_tokens:
        if tok in src:
            raise AssertionError(f"Forbidden token {tok!r} in {path.name}")

    if b"\r\n" in path.read_bytes():
        raise AssertionError(f"{path.name} must be pure LF (-text)")

    if is_solver:
        for req_sym in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
            if req_sym not in imported_theory_names or req_sym not in used_names:
                raise AssertionError(f"Missing active cufd.theory usage of {req_sym}")

        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name != "_evaluate_post_solve_confrontation":
                fn_src = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                for sub in ast.walk(ast.parse(fn_src)):
                    if isinstance(sub, ast.Assign):
                        tgt_ids = [t.id for t in sub.targets if isinstance(t, ast.Name)]
                        val_src = ast.unparse(sub.value)
                        for tid in tgt_ids:
                            if any(p in tid for p in ("_pred", "_derived", "_cufd")) and any(
                                o in val_src for o in ("_obs", "_pdg")
                            ):
                                raise AssertionError(f"Gate 11 leakage in {node.name}: {tid} = {val_src}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 48 Verifier")
    parser.add_argument("--recompute", action="store_true", help="Run full 3-grid continuum forward solver")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not SOLVER_PATH.is_file():
        raise AssertionError(f"Missing solver module: {SOLVER_PATH}")

    solver_src = SOLVER_PATH.read_text(encoding="utf-8")
    _audit_ast_safety(SOLVER_PATH, solver_src, ast.parse(solver_src, filename=str(SOLVER_PATH)), is_solver=True)

    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    _audit_ast_safety(self_path, self_src, ast.parse(self_src, filename=str(self_path)), is_solver=False)

    import cufd.benchmarks.spt3g_d1_nlo_sphaleron_multik_theta_star as g48

    if args.recompute:
        res = g48.run_spt3g_d1_nlo_sphaleron_multik_theta_star_suite(
            use_cache=False, recompute=True, include_plot_arrays=True
        )
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g48.run_spt3g_d1_nlo_sphaleron_multik_theta_star_suite(
            use_cache=True, recompute=False, include_plot_arrays=False
        )

    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )

    sec4 = res["sector4_wep_layer0_and_provenance"]
    if sec4.get("frozen_v43_archives_count") != 36 or not sec4.get("frozen_v43_archives_all_present"):
        raise AssertionError("36 frozen v4.3.0 archives check failed!")
    for fname, exp_dig in sec4["frozen_v43_archive_sha256"].items():
        got_dig = hashlib.sha256((REPO_ROOT / fname).read_bytes()).hexdigest()
        if got_dig != exp_dig:
            raise AssertionError(f"Frozen archive {fname} modified on disk!")

    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F158_G48_SPT3G_D1_TNE_LITE_CONFRONTATION",
        "F159_G48_NLO_SPHALERON_HTL_QCD_SUSCEPTIBILITY",
        "F160_G48_3D_MULTIK_WAVEPACKET_INTERSECTION_AUDIT",
        "F161_G48_CMB_WEP_LAYER0_AND_36_ARCHIVES",
    ]
    if [c["id"] for c in causal] != expected_ids:
        raise AssertionError(f"Unexpected causal factor IDs: {[c.get('id') for c in causal]}")
    for c_entry in causal:
        for req_k in REQUIRED_CAUSAL_KEYS:
            if req_k not in c_entry:
                raise AssertionError(f"Missing key {req_k!r} in causal entry {c_entry['id']}")

    if not args.recompute:
        if not DOC_PATH.is_file():
            raise AssertionError(f"Missing derivation document: {DOC_PATH}")
        if b"\r\n" in DOC_PATH.read_bytes():
            raise AssertionError(f"{DOC_PATH.name} must be pure LF (-text)")
        doc_txt = DOC_PATH.read_text(encoding="utf-8")
        if "[RECOMPUTE_PENDING]" in doc_txt or len(doc_txt) < 15000:
            raise AssertionError(f"{DOC_PATH.name} incomplete or < 15,000 chars ({len(doc_txt)})")
        if ("cu" + "fg") in doc_txt.lower():
            raise AssertionError(f"Legacy package token found in {DOC_PATH.name}")
        for reg_k, meta in g48.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 48 failed: {res.get('gate_checks')}")

    s1 = res["sector1_spt3g_d1_bundle_and_unit_test"]
    s2 = res["sector2_nlo_sphaleron_htl_qcd_susceptibility"]
    s3 = res["sector3_multik_3d_wavepacket_overlap"]
    cf = res["post_solve_confrontation"]
    za43 = cf["models"]["cufd_zero_anchor_v43_frozen"]["spt3g_d1_lite_196pt"]
    za44 = cf["models"]["cufd_zero_anchor_v44_nlo"]["spt3g_d1_lite_196pt"]
    del_s = cf["deltas_spt_lite_196pt"]
    dt = time.perf_counter() - t0
    print("=" * 82)
    print(f"REFEREE GATE 48 VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 36/36 ARCHIVES INTACT")
    print(
        f"  * Sector 1 (SPT-3G D1 196-pt): Unit-Test Err = {s1['candl_unit_test_abs_err']:.2e}, "
        f"chi^2(v4.3) = {za43['chi2_cal_with_tcal_prior']:.2f} (chi^2/N = {za43['chi2_per_bin_cal']:.3f}), "
        f"chi^2(v4.4 NLO) = {za44['chi2_cal_with_tcal_prior']:.2f}, "
        f"dBIC vs SPT/PR4/ACT = ({del_s['v43_vs_spt3g_d1_lcdm']['delta_bic']:+.2f}, "
        f"{del_s['v43_vs_planck_pr4_lcdm']['delta_bic']:+.2f}, {del_s['v43_vs_act_dr6_lcdm']['delta_bic']:+.2f})"
    )
    print(
        f"  * Sector 2 (NLO Sphaleron+HTL): T_c^EW = {s2['tc_ew_crossover_gev']:.2f} GeV, "
        f"HTL Ring Cancel = {s2['htl_ring_cancellation_fraction']*100:.2f}%, "
        f"dOmega_b/Omega_b = {s2['delta_omega_b_rel_pct']:+.4f}%, |dT_CMB| = {s2['tcmb_invariance_abs_err_k']:.1e} K"
    )
    print(
        f"  * Sector 3 (3D Multi-k Audit):  g_rms(z_*)/a_0(z_*) = {s3['g_rms_spectral_over_a0_z1090']:.2e} "
        f"(vs g_rms/a_0(0) = {s3['grids_z1090'][-1]['g_rms_over_a0_today']:.2f}), "
        f"3-Grid |dw_hol| = {s3['med_to_fine_hol_shift_abs_diff']:.2e}"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & L0):   Max WEP Err = {sec4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {sec4['max_layer0_inversion_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
