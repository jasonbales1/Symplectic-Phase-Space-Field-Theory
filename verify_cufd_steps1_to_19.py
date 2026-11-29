#!/usr/bin/env python3
"""
Standalone Referee Gate 45 / CUFD Step 19 Verifier (Suite [68] / Total Suites 72, v4.3.0)
=========================================================================================
Verifies `cufd/benchmarks/cufd_step19_srg_4nf_tensor_svm_faddeev_bbn.py`, its cached
deterministic LF JSON archive `step19_srg_4nf_faddeev_bbn_continuum_results.json`, and
its derivation document `spsft_step19_srg_4nf_tensor_svm_faddeev_bbn_derivation.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step19_srg_4nf_tensor_svm_faddeev_bbn.py"
DOC_PATH = REPO_ROOT / "spsft_step19_srg_4nf_tensor_svm_faddeev_bbn_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "step19_srg_4nf_faddeev_bbn_continuum_results.json"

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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 45 / Step 19 Verifier")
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

    import cufd.benchmarks.cufd_step19_srg_4nf_tensor_svm_faddeev_bbn as s19

    if args.recompute:
        res = s19.run_step19_srg_4nf_tensor_svm_faddeev_bbn_suite(use_cache=False, recompute=True, include_plot_arrays=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = s19.run_step19_srg_4nf_tensor_svm_faddeev_bbn_suite(use_cache=True, recompute=False, include_plot_arrays=True)

    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )

    sec4 = res["sector4_wep_layer0_and_provenance"]
    if sec4.get("frozen_v42_archives_count") != 32 or not sec4.get("frozen_v42_archives_all_present"):
        raise AssertionError("32 frozen v4.2.0 archives check failed!")
    for fname, exp_dig in sec4["frozen_v42_archive_sha256"].items():
        got_dig = hashlib.sha256((REPO_ROOT / fname).read_bytes()).hexdigest()
        if got_dig != exp_dig:
            raise AssertionError(f"Frozen archive {fname} modified on disk!")

    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F146_S19_WEGNER_SRG_INDUCED_4NF",
        "F147_S19_AQCM_AMD_12C_16O_4NF_CLOSURE",
        "F148_S19_DICLUSTER_TENSOR_LS_SVM_A6_TO_8",
        "F149_S19_FADDEEV_DPG_ANC_AND_RADAU_BBN",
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
        if "[RECOMPUTE_PENDING]" in doc_txt or len(doc_txt) < 14000:
            raise AssertionError(f"{DOC_PATH.name} incomplete or < 14,000 chars ({len(doc_txt)})")
        if ("cu" + "fg") in doc_txt.lower().replace("coul" + "fg", "coulomb_wf"):
            raise AssertionError(f"Legacy package token found in {DOC_PATH.name}")
        for reg_k, meta in s19.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 45 / Step 19 failed: {res.get('gate_checks')}")

    f = res["continuum_fine_grid_results"]
    dt = time.perf_counter() - t0
    print("=" * 78)
    print(f"REFEREE GATE 45 (STEP 19) VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 32/32 FROZEN ARCHIVES INTACT")
    print(
        f"  * Sector 1 (Wegner SRG 4NF + Dicluster SVM): B(4He) = {f['alpha_4he_svm_mev']:.2f} MeV, "
        f"B(6Li) = {f['lithium_6li_svm_mev']:.2f} MeV, B(7Li) = {f['lithium_7li_svm_mev']:.2f} MeV, "
        f"B(8Be) = {f['beryllium_8be_svm_mev']:.2f} MeV"
    )
    print(
        f"  * Sector 2 (Haar AQCM+AMD 12C & 16O + 4NF):  B(12C) = {f['carbon12_binding_01_mev']:.2f} MeV "
        f"(r_ch = {f['carbon12_r_ch_01_fm']:.3f} fm), B(16O) = {f['oxygen16_binding_01_mev']:.2f} MeV "
        f"(r_ch = {f['oxygen16_r_ch_01_fm']:.3f} fm)"
    )
    print(
        f"  * Sector 3 (Faddeev ANC + 2P Pauli BBN):     S_dpg(20) = {f['s_dpg_0_evb']:.4f} eV b, "
        f"S_ddn(20) = {f['s_ddn_0_kevb']:.1f} keV b, 10^5(D/H) = {f['bbn_d_over_h_1e5']:.4f}, Y_p = {f['bbn_y_p_he4']:.5f}"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & Layer-0):           Max WEP Err = {f['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {f['max_layer0_inversion_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
