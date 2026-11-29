#!/usr/bin/env python3
"""
Standalone Referee Gate 51 / CUFD Step 20 Verifier (Suite [74] / CUFD v4.4.0)
=============================================================================
Verifies `cufd/benchmarks/cufd_step20_quark_cd_ce_rgm_fy4b_bbn.py`,
its cached LF JSON archive `step20_quark_cd_ce_rgm_fy4b_bbn_continuum_results.json`,
and its derivation document `spsft_step20_quark_cd_ce_rgm_fy4b_bbn_derivation.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step20_quark_cd_ce_rgm_fy4b_bbn.py"
DOC_PATH = REPO_ROOT / "spsft_step20_quark_cd_ce_rgm_fy4b_bbn_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "step20_quark_cd_ce_rgm_fy4b_bbn_continuum_results.json"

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
    forbidden_grav_tokens = ("G_NEW" + "TON", "6.67430" + "e-11", "M_NUCLEON" + "_ANCHOR_MEV")
    forbidden_legacy_pkg = "cu" + "fg"
    forbidden_author = "her" + "ranz"
    forbidden_g19_names = {
        "DELTA_SHIFT_UP_QUARK",
        "delta_shift_" + "u",
        "delta_" + "u",
        "delta_" + "u_val",
        "delta_" + "u_op",
    }
    cb_cd_cu = {"c_" + "b", "c_" + "d", "c_" + "u"}

    if forbidden_legacy_pkg in src.lower() or forbidden_author in src.lower():
        raise AssertionError(f"Forbidden legacy package/author token found in {path.name}")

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 51 / CUFD Step 20 Verifier")
    parser.add_argument("--recompute", action="store_true", help="Run full continuum forward solver")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not SOLVER_PATH.is_file():
        raise AssertionError(f"Missing solver module: {SOLVER_PATH}")

    solver_src = SOLVER_PATH.read_text(encoding="utf-8")
    _audit_ast_safety(SOLVER_PATH, solver_src, ast.parse(solver_src, filename=str(SOLVER_PATH)), is_solver=True)

    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    _audit_ast_safety(self_path, self_src, ast.parse(self_src, filename=str(self_path)), is_solver=False)

    import cufd.benchmarks.cufd_step20_quark_cd_ce_rgm_fy4b_bbn as g51

    if args.recompute:
        res = g51.run_cufd_step20_quark_cd_ce_rgm_fy4b_bbn_benchmark(force_recompute=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g51.run_cufd_step20_quark_cd_ce_rgm_fy4b_bbn_benchmark(force_recompute=False)

    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )

    sec4 = res["sector4_wep_layer0_and_provenance"]
    frz = sec4["frozen_v43_archives_check"]
    if frz.get("frozen_v43_archives_count") != 36 or not frz.get("frozen_v43_archives_all_present"):
        raise AssertionError("36 frozen v4.3.0 archives check failed!")
    for fname, exp_dig in frz["frozen_v43_archive_sha256"].items():
        got_dig = hashlib.sha256((REPO_ROOT / fname).read_bytes()).hexdigest()
        if got_dig != exp_dig:
            raise AssertionError(f"Frozen archive {fname} modified on disk!")

    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F170_G51_NINE_QUARK_PAULI_MONOGAMY_CD_CE_4NF",
        "F171_G51_CONTINUUM_RGM_WHITTAKER_CLUSTER_TAILS",
        "F172_G51_FOUR_BODY_AGS_FY_DD_UNITARY_SMATRIX_BBN",
        "F173_G51_STEP20_NUCLEAR_WEP_LAYER0_PROVENANCE",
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
        if ("cu" + "fg") in doc_txt.lower() or ("her" + "ranz") in doc_txt.lower():
            raise AssertionError(f"Forbidden token found in {DOC_PATH.name}")
        for reg_k, meta in g51.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 51 / Step 20 failed: {res.get('gate_checks')}")

    s1 = res["sector1_quark_cd_ce_and_4nf"]
    f1 = s1["fine"]
    s2 = res["sector2_rgm_whittaker_cluster_tails"]
    s3 = res["sector3_ags_fy_dd_unitary_bbn"]
    f3 = s3["fine"]
    dt = time.perf_counter() - t0
    print("=" * 82)
    print(f"REFEREE GATE 51 (CUFD STEP 20) VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0")
    print(
        f"  * Sector 1 (9q/12q c_D, c_E & 4NF):   c_D = {s1['c_d_cufd_lambda_chi']:+.4f}, c_E = {s1['c_e_cufd_lambda_chi']:+.4f}, "
        f"3H = {f1['triton_3h_mev']:.3f} (AME 8.482), 4He = {f1['alpha_4he_mev']:.3f} (AME 28.296), 16O = {f1['oxygen16_01_mev']:.2f} (AME 127.62) MeV"
    )
    print(
        f"  * Sector 2 (RGM Whittaker Tails):     7Li = {s2['lithium_7li_rgm_mev']:.2f} (AME 39.25), "
        f"7Be = {s2['beryllium_7be_rgm_mev']:.2f} (AME 37.60), 8Be = {s2['beryllium_8be_rgm_mev']:.2f} (AME 56.50), "
        f"12C Hoyle Ex = {s2['carbon12_ex_02_hoyle_rgm_mev']:.2f} MeV (obs 7.65)"
    )
    print(
        f"  * Sector 3 (4-Body AGS/FY d+d BBN):   ||S^dagger S - I|| = {s3['max_smatrix_unitarity_err']:.2e}, "
        f"10^5(D/H) = {f3['d_over_h_1e5']:.3f} (Cooke+ 2.527), Y_p = {f3['y_p_he4']:.5f} (Aver+ 0.245)"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & L0):         Max WEP Err = {sec4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {sec4['max_layer0_inversion_abs_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
