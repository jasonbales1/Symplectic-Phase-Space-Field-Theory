#!/usr/bin/env python3
"""
Standalone Referee Gate 44 Verifier (Suite [67] / CUFD v4.3.0)
==============================================================
Verifies `cufd/benchmarks/r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey.py`,
its cached LF JSON archive `r53_nlo_kaon_nnlo_etacc_henyey_continuum_results.json`,
and its derivation document `spsft_r53_nlo_chiral_kaon_nnlo_etacc_henyey_derivation.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey.py"
DOC_PATH = REPO_ROOT / "spsft_r53_nlo_chiral_kaon_nnlo_etacc_henyey_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "r53_nlo_kaon_nnlo_etacc_henyey_continuum_results.json"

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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 44 Verifier")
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

    import cufd.benchmarks.r53_nlo_chiral_kaon_nnlo_etacc_convective_henyey as g44

    if args.recompute:
        res = g44.run_r53_nlo_chiral_kaon_nnlo_etacc_henyey_suite(use_cache=False, recompute=True, include_plot_arrays=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g44.run_r53_nlo_chiral_kaon_nnlo_etacc_henyey_suite(use_cache=True, recompute=False, include_plot_arrays=True)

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
        "F142_G44_NLO_CHIRAL_VMD_KAONIC_HYDROGEN",
        "F143_G44_NNLO_ETACC_DUALQCD_KAON_CPV",
        "F144_G44_CONVECTIVE_HENYEY_SOLAR_CLOSURE",
        "F145_G44_SOLAR_KAON_WEP_AND_INVERSIONS",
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
        if ("cu" + "fg") in doc_txt.lower():
            raise AssertionError(f"Legacy package token found in {DOC_PATH.name}")
        for reg_k, meta in g44.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 44 failed: {res.get('gate_checks')}")

    kp = res["sector1_nlo_chiral_vmd_kaonic_hydrogen"]["grids"]["fine"]
    kpc = res["post_solve_confrontation"]["siddharta_kaonic_hydrogen"]
    rg = res["sector2_nnlo_etacc_dualqcd_kaon_rg"]
    rgf = rg["grids"]["fine"]
    rgc = res["post_solve_confrontation"]["kaon_cpv_and_rare_decays"]
    sol = res["sector3_convective_henyey_solar_model"]["grids"]["fine"]
    solc = res["post_solve_confrontation"]["iau_and_helioseismic_sun"]
    dt = time.perf_counter() - t0
    print("=" * 78)
    print(f"REFEREE GATE 44 VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 32/32 FROZEN ARCHIVES INTACT")
    print(
        f"  * Sector 1 (NLO Chiral+VMD K^-p):       dE_1S = {kp['delta_e_1s_ev']:.2f} eV ({kpc['delta_e_1s_pull_sigma']:+.2f}s), "
        f"Gamma_1S = {kp['gamma_1s_ev']:.2f} eV ({kpc['gamma_1s_pull_sigma']:+.2f}s vs Gate 39 {kpc['gate39_gamma_1s_pull_sigma']:+.2f}s)"
    )
    print(
        f"  * Sector 2 (NNLO Brod-Gorbahn + DQCD):  eta_cc = {rgf['eta_cc']:.4f} (mu_c var {rg['mu_c_eta_cc_variation_pct']:.2f}% vs 73.38%), "
        f"eta_ut = {rgf['eta_ut']:.4f} ({rg['mu_c_eta_ut_variation_pct']:.2f}%), |eps_K| = {rgf['epsilon_k_e3']:.4f}e-3 ({rgc['epsilon_k_pull_sigma']:+.2f}s)"
    )
    print(
        f"  * Sector 3 (HM88 + 24-Node Solar BVP):  R/R_sun = {solc['r_over_rsun_pred']:.4f} ({solc['r_rel_err_pct']:.2f}% err), "
        f"L/L_sun = {solc['l_over_lsun_pred']:.4f} ({solc['l_rel_err_pct']:.2f}% err), r_CZ/R = {sol['r_cz_over_rstar']:.4f}, Y_s = {sol['y_surf']:.4f}"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & Layer-0):      Max WEP Err = {sec4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {sec4['max_layer0_inversion_err']:.2e}, Archive SHA-256 = {res['archive_sha256'][:16]}..."
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
