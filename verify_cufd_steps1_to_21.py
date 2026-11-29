#!/usr/bin/env python3
"""
Standalone Referee Gate 55 / CUFD Step 21 Verifier (Suite [78] / CUFD v4.5.0)
=============================================================================
Verifies `cufd/benchmarks/cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle.py`,
its cached LF JSON archive `step21_dpg_mec_n3lo_3nf_gamow_hoyle_continuum_results.json`,
and its derivation document `spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.md`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle.py"
DOC_PATH = REPO_ROOT / "spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "step21_dpg_mec_n3lo_3nf_gamow_hoyle_continuum_results.json"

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
    parser = argparse.ArgumentParser(description="Standalone Referee Gate 55 / CUFD Step 21 Verifier")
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

    import cufd.benchmarks.cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle as g55

    if args.recompute:
        res = g55.run_cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle_benchmark(force_recompute=True)
    else:
        if not ARCHIVE_PATH.is_file():
            raise AssertionError(f"Missing cached archive: {ARCHIVE_PATH}")
        if b"\r\n" in ARCHIVE_PATH.read_bytes():
            raise AssertionError(f"{ARCHIVE_PATH.name} must be pure LF (-text)")
        res = g55.run_cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle_benchmark(force_recompute=False)

    actual_solver_sha = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    prov = res.get("data_provenance_sha256", {})
    if prov.get("solver_module_sha256") != actual_solver_sha:
        raise AssertionError(
            f"Solver SHA-256 mismatch: archive has {prov.get('solver_module_sha256')} vs disk {actual_solver_sha}"
        )

    sec4 = res["sector4_wep_layer0_and_provenance"]
    frz = sec4["frozen_v44_archives_check"]
    if frz.get("frozen_v44_archives_count") != 41 or not frz.get("frozen_v44_archives_all_present"):
        raise AssertionError("41 frozen v4.4.0 archives check failed!")

    causal = res.get("causal_ledger_entries", [])
    expected_ids = [
        "F186_G55_STEP21_N3LO_2PIRING_3NF_12C_16O",
        "F187_G55_COMPLEX_SCALED_3ALPHA_GAMOW_HOYLE_ME0",
        "F188_G55_COULOMB_DPG_SU4_MEC_LUNA_RADAU_BBN",
        "F189_G55_STEP21_NUCLEAR_WEP_LAYER0_PROVENANCE",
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
        if ("cu" + "fg") in doc_txt.lower() or ("her" + "ranz") in doc_txt.lower():
            raise AssertionError(f"Forbidden token found in {DOC_PATH.name}")
        for reg_k, meta in g55.DOCUMENTED_PHYSICS_CONSTANTS.items():
            if reg_k not in doc_txt or str(meta["symbol"]) not in doc_txt:
                raise AssertionError(f"Doc-sync missing constant {reg_k} / {meta['symbol']} in {DOC_PATH.name}")

    if not res.get("gate_passed", False):
        raise AssertionError(f"Gate 55 / Step 21 failed: {res.get('gate_checks')}")

    s1 = res["sector1_n3lo_ring_3nf"]
    f1 = s1["fine"]
    s2 = res["sector2_complex_scaled_3alpha_gamow_hoyle"]
    s3 = res["sector3_dpg_coulomb_mec_luna_bbn"]
    f3 = s3["fine"]
    dt = time.perf_counter() - t0
    print("=" * 84)
    print(f"REFEREE GATE 55 (CUFD STEP 21) VERIFICATION PASSED ({dt:.3f} s) - ZERO G, k = 0")
    print(
        f"  * Sector 1 (N3LO 2pi-Ring 3NF):      3H={f1['triton_3h_mev']:.3f}, 3He={f1['helion_3he_mev']:.3f}, "
        f"4He={f1['alpha_4he_mev']:.3f}, 12C={f1['carbon12_01_mev']:.2f} (92.16), 16O={f1['oxygen16_01_mev']:.2f} (127.62) MeV"
    )
    print(
        f"  * Sector 2 (Complex-Scaled Hoyle):   eps_3a=+{s2['eps_3alpha_hoyle_gamow_mev']:.4f} MeV (cusp={s2['theta_cs_cusp_spread_mev']:.4f}), "
        f"Ex(0_2^+)={s2['carbon12_ex_02_hoyle_gamow_mev']:.3f} (7.654), M(E0)={s2['me0_hoyle_to_gs_efm2']:.3f} e fm^2 (5.47)"
    )
    print(
        f"  * Sector 3 (SU(4) MEC dpg + LUNA):   S_dpg(2 keV)={f3['s_dpg_2kev_evb']:.4f} eV b, "
        f"LUNA 30-300 keV RMS={s3['luna_mossa2020_confrontation']['bbn_gamow_window_30_300kev_rms_pct']:.2f}%, "
        f"10^5(D/H)={f3['d_over_h_1e5']:.4f} (Cooke+ 2.527)"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & L0):        Max WEP Err={sec4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err={sec4['max_layer0_inversion_abs_err']:.2e}, 41/41 Frozen Archives OK"
    )
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
