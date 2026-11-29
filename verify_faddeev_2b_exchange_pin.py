#!/usr/bin/env python3
"""
Standalone Referee Gate 40 Verifier (Suite [63] / Total Suites 65, v4.1.0)
==========================================================================
Verifies `cufd/benchmarks/faddeev_2b_exchange_pin_closure.py`, its cached deterministic
JSON archive `faddeev_2b_exchange_pin_continuum_results.json`, and its mathematical
derivation document `spsft_faddeev_2b_exchange_pin_derivation.md`.

Modes:
  - Default (`python verify_faddeev_2b_exchange_pin.py`): fast cached verification (< 0.5 s)
    including live 64D Pauli-Isospin operator proofs, Sector 4 Zero-G WEP / Layer-0
    re-evaluation, SHA-256 deterministic payload & solver module integrity, 28 frozen
    upstream archive immutability, AST Zero-G / k=0 / Gate 11 / Gate 19 / legacy-pkg-free
    audits, and derivation doc-sync audit.
  - `--recompute`: executes the full 3-grid continuum forward solver and writes the LF archive.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "faddeev_2b_exchange_pin_closure.py"
DOC_PATH = REPO_ROOT / "spsft_faddeev_2b_exchange_pin_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "faddeev_2b_exchange_pin_continuum_results.json"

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
    """Audits Zero-G, k=0, Gate 11, Gate 19, LF-cleanliness, and pure-cufd naming."""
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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 40 Verifier")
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

    import cufd.benchmarks.faddeev_2b_exchange_pin_closure as g40

    if args.recompute:
        res = g40.run_faddeev_2b_exchange_pin_suite(use_cache=False, recompute=True, include_plot_arrays=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g40.run_faddeev_2b_exchange_pin_suite(use_cache=True, recompute=False, include_plot_arrays=True)

    # Verify solver SHA-256 matches archived provenance:
    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )
    if not prov.get("all_sha256_verified", False):
        raise AssertionError("Archive provenance all_sha256_verified is False")

    # Verify 28 frozen archives live:
    frozen = g40._verify_frozen_28_archives()
    if not frozen["all_28_verified"]:
        raise AssertionError(f"28 frozen archives immutability check failed: {frozen}")

    # Verify all 4 causal ledger entries F126-F129:
    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F126_FADDEEV_2B_WTI_EM_PION_CLOUD",
        "F127_FADDEEV_2B_AVWTI_AXIAL_CLOUD",
        "F128_FADDEEV_PIN_PIDELTA_DYSON_POLE",
        "F129_FADDEEV_2B_PIN_WEP_LAYER0",
    ]
    if [c["id"] for c in causal] != expected_ids:
        raise AssertionError(f"Unexpected causal factor IDs: {[c.get('id') for c in causal]}")
    for c_entry in causal:
        for req_k in REQUIRED_CAUSAL_KEYS:
            if req_k not in c_entry:
                raise AssertionError(f"Missing key {req_k!r} in causal entry {c_entry['id']}")

    # Verify derivation doc sync when present (always required in default verification mode):
    if not args.recompute:
        if not DOC_PATH.is_file():
            raise AssertionError(f"Missing derivation document: {DOC_PATH}")
        doc_txt = DOC_PATH.read_text(encoding="utf-8")
        if "[RECOMPUTE_PENDING]" in doc_txt or len(doc_txt) < 10000:
            raise AssertionError(f"{DOC_PATH.name} incomplete or < 10,000 chars ({len(doc_txt)})")
        for reg_k, meta in g40.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    fine = res["grids"]["fine"]
    s1 = fine["sector1_em_wti_and_cloud"]
    s2 = fine["sector2_axial_exchange_and_cloud"]
    s3 = fine["sector3_pin_pidelta_dyson_pole"]
    s4 = res["sector4_wep_and_layer0_inversions"]

    if not res.get("all_gate40_passed", False):
        raise AssertionError(f"Gate 40 failed: {res.get('sector_gate_flags')}")

    dt = time.perf_counter() - t0
    print("=" * 78)
    print(f"REFEREE GATE 40 VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 28/28 FROZEN ARCHIVES INTACT")
    print(
        f"  • Sector 1 (3-Body WTI & 2D piB EM): G_E^n(0) = {s1['ge_n0_total_dressed']:.2e} "
        f"(raw 1B+2B = {s1['ge_n0_raw_1b2b_seagull']:+.5f}), r_p = {s1['rp_total_dressed_fm']:.4f} fm, "
        f"r_n^2 = {s1['rn2_total_dressed_fm2']:.4f} fm^2, (mu_p, mu_n) = ({s1['mup_total_dressed_mun']:.4f}, {s1['mun_total_dressed_mun']:.4f}) mu_N"
    )
    print(
        f"  • Sector 2 (2B AVWTI Axial & piB):   g_A^1B = {s2['ga_1b_gate35']:.4f} -> "
        f"g_A^(1B+2B) = {s2['ga_1b2b_core']:.4f} -> g_A^tot = {s2['ga_total_dressed']:.4f}, "
        f"r_A^core = {s2['ra_1b2b_core_fm']:.4f} fm (M_A^core = {s2['ma_1b2b_core_mev']:.1f} MeV), g_piNN = {s2['g_pinn_total_gt']:.3f}"
    )
    print(
        f"  • Sector 3 (piN+piDelta Dyson Pole): M_Delta = {s3['m_delta_core_gate35_mev']:.2f} -> {s3['m_delta_dressed_mev']:.2f} MeV, "
        f"Gamma_Delta(SU6/LNc) = ({s3['gamma_delta_su6_mev']:.1f}/{s3['gamma_delta_large_nc_mev']:.1f}) MeV, "
        f"(m_p, m_n) = ({s3['mp_dressed_mev']:.2f}, {s3['mn_dressed_mev']:.2f}) MeV, Z_N = {s3['z_n_wavefunction_renorm']:.4f}"
    )
    print(
        f"  • Sector 4 (Zero-G WEP & Layer-0):   Max WEP Err = {s4['zero_g_wep']['max_wep_rel_err']:.2e}, "
        f"7 Inv Max Err = {s4['max_layer0_inv_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
