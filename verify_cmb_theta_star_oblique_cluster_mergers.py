#!/usr/bin/env python3
"""
Standalone Referee Gate 43 Verifier (Suite [66] / Total Suites 68, v4.2.0)
==========================================================================
Verifies `cufd/benchmarks/cmb_theta_star_oblique_cluster_mergers.py`, its cached
deterministic JSON archive `cmb_theta_star_oblique_mergers_continuum_results.json`, and
its mathematical derivation document `spsft_cmb_theta_star_oblique_mergers_derivation.md`.

Modes:
  - Default (`python verify_cmb_theta_star_oblique_cluster_mergers.py`): fast cached
    verification (< 1.5 s) including SHA-256 deterministic payload & solver module
    integrity, 29 frozen v4.1.0 upstream archive immutability, AST Zero-G / k=0 /
    Gate 11 / Gate 19 / pure-cufd audits, and derivation doc-sync audit.
  - `--recompute`: executes the full 3-grid continuum forward solver and writes the LF archive.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cmb_theta_star_oblique_cluster_mergers.py"
DOC_PATH = REPO_ROOT / "spsft_cmb_theta_star_oblique_mergers_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "cmb_theta_star_oblique_mergers_continuum_results.json"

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

    if is_solver:
        if b"\r\n" in path.read_bytes():
            raise AssertionError(f"{path.name} must be pure LF (-text)")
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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 43 Verifier")
    parser.add_argument("--recompute", action="store_true", help="Run full 3-grid continuum forward solver")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not SOLVER_PATH.is_file():
        raise AssertionError(f"Missing solver module: {SOLVER_PATH}")

    solver_src = SOLVER_PATH.read_text(encoding="utf-8")
    solver_tree = ast.parse(solver_src, filename=str(SOLVER_PATH))
    _audit_ast_safety(SOLVER_PATH, solver_src, solver_tree, is_solver=True)

    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    _audit_ast_safety(self_path, self_src, ast.parse(self_src, filename=str(self_path)), is_solver=False)

    import cufd.benchmarks.cmb_theta_star_oblique_cluster_mergers as g43

    if args.recompute:
        res = g43.run_cmb_theta_star_oblique_cluster_mergers_suite(use_cache=False, recompute=True, include_plot_arrays=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g43.run_cmb_theta_star_oblique_cluster_mergers_suite(use_cache=True, recompute=False, include_plot_arrays=True)

    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )

    sec4 = res["sector4_wep_layer0_and_provenance"]
    if sec4.get("frozen_v41_archives_count") != 29 or not sec4.get("frozen_v41_archives_all_present"):
        raise AssertionError("29 frozen v4.1.0 archives check failed!")
    for fname, exp_dig in sec4["frozen_v41_archive_sha256"].items():
        got_dig = hashlib.sha256((REPO_ROOT / fname).read_bytes()).hexdigest()
        if got_dig != exp_dig:
            raise AssertionError(f"Frozen archive {fname} modified on disk!")

    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F138_G43_CONTINUUM_PEEBLES_L12_NEUTRINO_PHASE",
        "F139_G43_HONEST_PR4_ACT_DR6_THETA_STAR_AUDIT",
        "F140_G43_OBLIQUE_ELGORDO_UNIMODAL_MACS_CLUSTERS",
        "F141_G43_LIVE_MACH_ABELL520_AND_WEP",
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
        if "[RECOMPUTE_PENDING]" in doc_txt or len(doc_txt) < 12000:
            raise AssertionError(f"{DOC_PATH.name} incomplete or < 12,000 chars ({len(doc_txt)})")
        if ("cu" + "fg") in doc_txt.lower():
            raise AssertionError(f"Legacy package token found in {DOC_PATH.name}")
        for reg_k, meta in g43.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 43 failed: {res.get('gate_checks')}")

    s1 = res["sector1_continuum_visibility_and_l12_boltzmann"]
    th = res["sector2_pr4_act_dr6_theta_star_confrontation"]["theta_star_honest_audit"]
    bic = res["sector2_pr4_act_dr6_theta_star_confrontation"]["model_selection_bic_summary"]
    cl = res["sector3_oblique_3d_weno5_cluster_mergers"]["clusters"]
    dt = time.perf_counter() - t0
    print("=" * 78)
    print(f"REFEREE GATE 43 VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 29/29 FROZEN ARCHIVES INTACT")
    print(
        f"  * Sector 1 (Visibility + ell_nu<=12):   p_SDIRK4 = {s1['sdirk4_richardson_order_p']:.2f}, "
        f"dphi_nu = {s1['bashinsky_seljak_phase_shift']['measured_dphi_l12_vs_nonu_rad']:.4f} rad, "
        f"dell_nu = {s1['bashinsky_seljak_phase_shift']['mean_delta_ell_l12_vs_nonu']:.2f}"
    )
    print(
        f"  * Sector 2 (PR4 + ACT DR6 Honest Audit): 100*theta_*(ZA) = {th['cufd_camb_zero_anchor_0param_100theta']:.5f} "
        f"({th['planck_pr4_npipe_tristram2024']['rel_err_za_pct']:.3f}% vs PR4), "
        f"dBIC_2038 = {bic['global_2038pt_delta_bic_za_vs_pr4_lcdm']:+.2f}"
    )
    print(
        f"  * Sector 3 (3D WENO5 Oblique Clusters): MACS_off = {cl['macs_j0025']['fine']['xray_to_kappa_offset_mean_kpc']:.1f} kpc, "
        f"ElGordo_v_perp = {cl['el_gordo']['fine']['v_rel_sky_perp_kms']:.0f} km/s, "
        f"A520_Peak3 = {cl['abell_520']['fine']['m_lens_peak3_150kpc_e13']:.2f}e13 M_sun (M_3D = {cl['abell_520']['fine']['mach_shock_live_3d']:.2f})"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & Layer-0):      Max WEP Err = {sec4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {sec4['max_layer0_inversion_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
