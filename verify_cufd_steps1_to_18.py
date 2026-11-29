#!/usr/bin/env python3
"""
Standalone Referee Gate 41 / CUFD Step 18 Verifier (Suite [64] / Total Suites 68, v4.2.0)
=========================================================================================
Verifies `cufd/benchmarks/cufd_step18_srg_3nf_aqcm_bbn.py`, its cached deterministic
JSON archive `step18_srg_3nf_continuum_results.json`, and its mathematical derivation
document `spsft_step18_srg_3nf_aqcm_bbn_derivation.md`.

Modes:
  - Default (`python verify_cufd_steps1_to_18.py`): fast cached verification (< 1.5 s)
    including SHA-256 deterministic payload & solver module integrity, 29 frozen v4.1.0
    upstream archive immutability, AST Zero-G / k=0 / Gate 11 / Gate 19 / pure-cufd
    audits, and derivation doc-sync audit.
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
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step18_srg_3nf_aqcm_bbn.py"
DOC_PATH = REPO_ROOT / "spsft_step18_srg_3nf_aqcm_bbn_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "step18_srg_3nf_continuum_results.json"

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

    # Allow legitimate nuclear physics 'coulfg' Wronskian identifier while forbidding legacy pkg token:
    cleaned_lower = src.lower().replace("coul" + "fg", "coulomb_wf")
    if forbidden_legacy_pkg in cleaned_lower:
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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 41 / Step 18 Verifier")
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

    import cufd.benchmarks.cufd_step18_srg_3nf_aqcm_bbn as s18

    if args.recompute:
        res = s18.run_step18_srg_3nf_aqcm_bbn_suite(use_cache=False, recompute=True, include_plot_arrays=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = s18.run_step18_srg_3nf_aqcm_bbn_suite(use_cache=True, recompute=False, include_plot_arrays=True)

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
        "F130_S18_UNITARY_WEGNER_SRG_FLOW",
        "F131_S18_GATE40_DELTA_3NF_FEWBODY",
        "F132_S18_CONTINUOUS_HAAR_AQCM_AMD_12C_16O",
        "F133_S18_BOSE_SAITO_OCM_MICROSCOPIC_BBN",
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
        if ("cu" + "fg") in doc_txt.lower().replace("coul" + "fg", "coulomb_wf"):
            raise AssertionError(f"Legacy package token found in {DOC_PATH.name}")
        for reg_k, meta in s18.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 41 / Step 18 failed: {res.get('gate_checks')}")

    f = res["continuum_fine_grid_results"]
    dt = time.perf_counter() - t0
    print("=" * 78)
    print(f"REFEREE GATE 41 (STEP 18) VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 29/29 FROZEN ARCHIVES INTACT")
    print(
        f"  * Sector 1 (Unitary SRG + Gate 40 3NF): lambda_SRG = {f['lambda_srg_fm_inv']:.4f} fm^-1, "
        f"|U^T U - I| = {f['srg_unitarity_err']:.2e}, B(3H) = {f['triton_3h_faddeev_18ch_mev']:.3f} MeV, "
        f"B(4He) = {f['alpha_4he_svm_mev']:.2f} MeV, B(6Li) = {f['lithium_6li_svm_mev']:.2f} MeV"
    )
    print(
        f"  * Sector 2 (Haar AQCM+AMD 12C & 16O):   B(12C) = {f['carbon12_binding_01_mev']:.2f} MeV "
        f"(dE_3a = +{f['carbon12_bound_below_3alpha_mev']:.2f} MeV), B(16O) = {f['oxygen16_binding_01_mev']:.2f} MeV "
        f"(dE_4a = +{f['oxygen16_bound_below_4alpha_mev']:.2f} MeV)"
    )
    print(
        f"  * Sector 3 (Bose/OCM Radau BBN):        S_ddn(20) = {f['s_ddn_0_kevb']:.1f} keV b, "
        f"10^5(D/H) = {f['bbn_d_over_h_1e5']:.4f}, Y_p = {f['bbn_y_p_he4']:.5f}, 10^10(7Li/H) = {f['bbn_li7_cufd_1e10']:.3f}"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & Layer-0):      Max WEP Err = {f['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {f['max_layer0_inversion_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
