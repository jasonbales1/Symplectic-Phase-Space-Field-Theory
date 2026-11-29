#!/usr/bin/env python3
"""
Standalone Referee Gate 35 Verifier (Suite [58], v4.0.0)
=======================================================
Verifies `cufd/benchmarks/brl_64comp_faddeev_qcd.py`, its cached deterministic JSON
archive `brl_64comp_faddeev_qcd_continuum_results.json`, and its mathematical derivation
document `spsft_brl_64comp_faddeev_qcd_derivation.md`.

Modes:
  - Default (`python verify_brl_64comp_faddeev_qcd.py`): fast cached verification (< 0.5 s)
    including live Sector 4 WEP/Layer-0 re-evaluation, SHA-256 integrity, 23 frozen archive
    immutability, AST Zero-G / k=0 / Gate 11 / Gate 19 audits, and doc-sync audit.
  - `--recompute`: runs the full 3-grid continuum forward solver and updates the JSON archive.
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
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "brl_64comp_faddeev_qcd.py"
DOC_PATH = REPO_ROOT / "spsft_brl_64comp_faddeev_qcd_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "brl_64comp_faddeev_qcd_continuum_results.json"

FROZEN_ARCHIVE_SHA256: dict[str, str] = {
    "cmb_pr4_act_dr6_continuum_results.json": "e089b8342c421f81a891050a99d6a5acf199aa41ddeaaa34012b57c09450b549",
    "ew_box_vmd_mec_pvc_continuum_results.json": "c817cbfc0b8c775044784bb626ffc26cf2420a0ecdaa62b56c245babe5cbd906",
    "multigroup_sobolev_kilonova_continuum_results.json": "8fc0a3fd86bae3d7c5b7b2ba98c2db949d76fdf472dcb89c22cb4f2662ab1811",
    "phase_space_8d_uniqueness_continuum_results.json": "7a8b47033e5c4e14f3e9c4a40e2afa0b13f60dab2048f7f9b714a69d5e9b184f",
    "realtime_2pi_2d_kilonova_continuum_results.json": "9b8355f34216dc5cd14ed77566f874da3e0267069911dfc84fd5326456ebb93a",
    "rprocess_kilonova_continuum_results.json": "a92301e080a889e266c56a7a124736d2b3718862a49c925644dcac57d0b1e29f",
    "sigma_merger_3d_continuum_results.json": "7b4bedd758b116a76ab2ee030e20024e620ee07d54c13e7c3642ff91993d169d",
    "sigma_merger_nested_fmr_continuum_results.json": "8cfd1d68e5465459f69da927a85bd0fa8ad860e1964fbf5e60840faef23230dd",
    "step3_continuum_results.json": "197eb1d8227839e3a8a91477dfd4862047d20e898843977e702dd2b126535cf5",
    "step4_continuum_results.json": "9f6cbe20fab4c979b34ac702fc06539d8a1644d6df66d05e89f7ebd92a278d14",
    "step5_continuum_results.json": "1a1abe4b4d11db8a39125b8eb651ed7badc3dfc538e3fcfb0cfbb4e61d5f8287",
    "step6_continuum_results.json": "410c1b65223f087627108e64bf77802951c734af7e8cf0df352831257f1461f7",
    "step7_continuum_results.json": "8b388cf7390059c2be6a40c0955154e082a0dc449cf461a350b7952c5257c720",
    "step8a_continuum_results.json": "eefdc910fd1a4467a7066364d2168acfaf595869f8bd4cebc8764a4f671b3272",
    "step8b_continuum_results.json": "9f0c3e506c79b08e3a1836dbcfa438baf8b55f4512ce4493e9153c9ae2bbb38f",
    "step9_continuum_results.json": "c3263152fdf89430e37379890949d9f179c9dddb452afa19c76828570f0445bf",
    "step10_continuum_results.json": "35af83118e22128381c5c35679b4c9fe8fa8b1da3fd728abda21776e5aa717a6",
    "step11_continuum_results.json": "3aff9ac83800b67e1107b1c175270e3b532217e364d4c3be36838b47bf55b760",
    "step12_continuum_results.json": "20508caedf887bd0e6cdd0a2d20c7ca742ee0bf9b60463c5bc51a16cccd0385a",
    "step13_continuum_results.json": "6dac52e3013546b9ad5b55f475b72c377863f96d2a9e367061c03eb09f566579",
    "step14_continuum_results.json": "91c6632a10430bdaaf0d5b58a5474f88c333727f2ce613e56ad48d1d614dfa4c",
    "step15_continuum_results.json": "d198f367195bed5037897aa2c052900965e3c0c70e7ca3890ca8cb85e5092304",
    "step16_continuum_results.json": "16f8c6cf56c3cdd0cdb571733f552601f261a0cd7218e56715847daea6109ae2",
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


def _audit_basic_ast_safety(path: Path, src: str, tree: ast.Module, is_solver: bool) -> None:
    """Shared AST safety audit for Zero-G, k=0, Gate 11, Gate 19, and anchor isolation."""
    forbidden_fit_tokens = ("curve_" + "fit", "sk" + "learn", "least_" + "squares", "poly" + "fit")
    forbidden_grav_tokens = ("G_NEW" + "TON", "6.67430" + "e-11", "M_NUCLEON_" + "ANCHOR_MEV")
    forbidden_g19_names = {
        "DELTA_SHIFT_UP_QUARK",
        "delta_shift_" + "u",
        "delta_" + "u",
        "delta_" + "u_val",
        "delta_" + "u_op",
    }
    cb_cd_cu = {"c_" + "b", "c_" + "d", "c_" + "u"}

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in forbidden_fit_tokens):
                    raise AssertionError(f"Gate 11 violation in {path.name}: forbidden import {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if any(tok in alias.name or tok in node.module for tok in forbidden_fit_tokens):
                    raise AssertionError(f"Gate 11 violation in {path.name}: forbidden import {node.module}.{alias.name}")
        if isinstance(node, ast.Name):
            used_names.add(node.id)
            if node.id in forbidden_g19_names:
                raise AssertionError(f"Gate 19 forbidden token used in {path.name}: {node.id}")
            if node.id in forbidden_grav_tokens:
                raise AssertionError(f"Forbidden Zero-G / anchor token used in {path.name}: {node.id}")
        if isinstance(node, ast.FunctionDef):
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            if len(args & cb_cd_cu) >= 2:
                raise AssertionError(f"Gate 19 multi-arg violation in {path.name}:{node.name}: {args & cb_cd_cu}")

    for tok in forbidden_grav_tokens:
        if tok in src:
            raise AssertionError(f"Forbidden token {tok!r} present in {path.name}")

    if is_solver:
        for req_sym in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
            if req_sym not in imported_theory_names or req_sym not in used_names:
                raise AssertionError(f"Missing active cufd.theory usage of {req_sym}")

        # Gate 11 anti-leakage check outside _evaluate_post_solve_confrontation:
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


def _run_ast_and_doc_audit(
    require_populated_doc: bool = True,
) -> tuple[tuple[tuple[int, int, int, int], ...], tuple[tuple[int, int, int, int, int, int], ...], tuple[str, ...]]:
    """Audits Zero-G, k=0, Gate 11, Gate 19, Iteration 4 physics/regression AST gates, and doc-sync."""
    if not SOLVER_PATH.is_file():
        raise AssertionError(f"Missing solver module: {SOLVER_PATH}")
    if not DOC_PATH.is_file():
        raise AssertionError(f"Missing derivation doc: {DOC_PATH}")

    src = SOLVER_PATH.read_text(encoding="utf-8")
    doc_txt = DOC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SOLVER_PATH))
    _audit_basic_ast_safety(SOLVER_PATH, src, tree, is_solver=True)

    self_path = Path(__file__).resolve()
    self_src = self_path.read_text(encoding="utf-8")
    _audit_basic_ast_safety(self_path, self_src, ast.parse(self_src, filename=str(self_path)), is_solver=False)

    def _safe_ast_eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _safe_ast_eval(node.operand)
            return +v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return _safe_ast_eval(node.left) / _safe_ast_eval(node.right)
        if isinstance(node, ast.Tuple):
            return tuple(_safe_ast_eval(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [_safe_ast_eval(e) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {_safe_ast_eval(k): _safe_ast_eval(v) for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)

    def _extract_top_const(target_name: str) -> Any:
        for node in tree.body:
            val_node = None
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == target_name:
                        val_node = node.value
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id == target_name:
                    val_node = node.value
            if val_node is not None:
                return _safe_ast_eval(val_node)
        raise AssertionError(f"Missing top-level constant {target_name!r} in {SOLVER_PATH.name}")

    documented_constants = _extract_top_const("DOCUMENTED_PHYSICS_CONSTANTS")
    dse_bse_multigrid = tuple(tuple(int(x) for x in g) for g in _extract_top_const("DSE_BSE_MULTIGRID"))
    faddeev_5d_multigrid = tuple(tuple(int(x) for x in g) for g in _extract_top_const("FADDEEV_5D_MULTIGRID"))

    fn_by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    sha_fn = fn_by_name.get("_canonical_payload_sha256")
    if sha_fn is None:
        raise AssertionError("Missing _canonical_payload_sha256 in solver AST")
    excluded_sha_keys: tuple[str, ...] | None = None
    for sub in ast.walk(sha_fn):
        if isinstance(sub, ast.Compare) and any(isinstance(op, ast.NotIn) for op in sub.ops):
            if len(sub.comparators) == 1 and isinstance(sub.comparators[0], (ast.Tuple, ast.List)):
                excluded_sha_keys = tuple(str(x) for x in _safe_ast_eval(sub.comparators[0]))
                break
    if not excluded_sha_keys:
        raise AssertionError("Could not extract excluded SHA-256 keys from _canonical_payload_sha256")

    if len(documented_constants) == 0:
        raise AssertionError("DOCUMENTED_PHYSICS_CONSTANTS must not be empty")
    if require_populated_doc and "[RECOMPUTE_PENDING]" in doc_txt:
        raise AssertionError(f"{DOC_PATH.name} still contains [RECOMPUTE_PENDING]")
    for reg_key, meta in documented_constants.items():
        if reg_key not in doc_txt:
            raise AssertionError(f"Doc-sync failure: registry key {reg_key!r} missing from {DOC_PATH.name}")
        sym = str(meta.get("symbol", ""))
        if not sym or sym not in doc_txt:
            raise AssertionError(f"Doc-sync failure: symbol {sym!r} missing from {DOC_PATH.name}")
        val_str = str(meta.get("value", ""))
        if not val_str or val_str not in doc_txt:
            raise AssertionError(f"Doc-sync failure: value {val_str!r} for {reg_key} missing from {DOC_PATH.name}")

    # Pure-AST structural regression gates (Iteration 3 + Iteration 4):
    eval_fn = fn_by_name.get("_eval_dse_complex")
    s2_fn = fn_by_name.get("_solve_sector2_meson_bse_and_avwti")
    s3_fn = fn_by_name.get("_solve_sector3_64comp_5d_faddeev")
    suite_fn = fn_by_name.get("run_brl_64comp_faddeev_qcd_suite")
    w0_fn = fn_by_name.get("_precompute_faddeev_w0_ux")
    odd_proj_fn = fn_by_name.get("_proj_g3_odd_d0")
    if any(f is None for f in (eval_fn, s2_fn, s3_fn, suite_fn, w0_fn, odd_proj_fn)):
        raise AssertionError("Missing required solver functions in AST audit")
    if "_precompute_faddeev_w0_gluon" in fn_by_name:
        raise AssertionError("AST gate D: deprecated scalar-only _precompute_faddeev_w0_gluon must not exist")

    # 1. No Galster empirical substitution in Cottingham QED & verify computed ge_n_pts feeds ge_n_q2:
    s3_assigns = [n for n in ast.walk(s3_fn) if isinstance(n, ast.Assign)]
    ge_n_q2_assigns = [a for a in s3_assigns if any(isinstance(t, ast.Name) and t.id == "ge_n_q2" for t in a.targets)]
    if not ge_n_q2_assigns:
        raise AssertionError("AST gate: missing ge_n_q2 assignment in Sector 3")
    for a in ge_n_q2_assigns:
        rhs_names = {sub.id for sub in ast.walk(a.value) if isinstance(sub, ast.Name)}
        if "tau_n" in rhs_names:
            raise AssertionError("AST gate: forbidden Galster tau_n parameterization in ge_n_q2")
        if "slope_n0" not in rhs_names or "ge_n0" not in rhs_names:
            raise AssertionError("AST gate: ge_n_q2 must use computed ge_n0 and slope_n0")
    slope_n0_assigns = [a for a in s3_assigns if any(isinstance(t, ast.Name) and t.id == "slope_n0" for t in a.targets)]
    if not slope_n0_assigns or not any(
        "ge_n_pts" in {sub.id for sub in ast.walk(a.value) if isinstance(sub, ast.Name)} for a in slope_n0_assigns
    ):
        raise AssertionError("AST gate: slope_n0 must be computed directly from ge_n_pts")

    # 2. True Euclidean axial current 1j * (gam5_d @ gam[2]) feeding k3_ax (never tensor gam[0] @ gam[1]):
    sig_z3_assigns = [a for a in s3_assigns if any(isinstance(t, ast.Name) and t.id == "sig_z3" for t in a.targets)]
    if not sig_z3_assigns:
        raise AssertionError("AST gate: missing sig_z3 assignment in Sector 3")
    for a in sig_z3_assigns:
        rhs_src = ast.unparse(a.value)
        if "gam5_d" not in rhs_src or "gam[2]" not in rhs_src or "gam[0]" in rhs_src or "gam[1]" in rhs_src:
            raise AssertionError(f"AST gate: sig_z3 must be 1j * (gam5_d @ gam[2]), got {rhs_src}")
    k3_ax_assigns = [a for a in s3_assigns if any(isinstance(t, ast.Name) and t.id == "k3_ax" for t in a.targets)]
    if not k3_ax_assigns or not any(
        "sig_z3" in {sub.id for sub in ast.walk(a.value) if isinstance(sub, ast.Name)} for a in k3_ax_assigns
    ):
        raise AssertionError("AST gate: k3_ax must use sig_z3")

    # 3. Gate C (Iteration 4): Non-tautological Delta(1232) <J^2> / ||J_+ Psi_Delta||^2 (ban op_j2_hw / op_jz*(op_jz+I)):
    s3_names = {sub.id for sub in ast.walk(s3_fn) if isinstance(sub, ast.Name)}
    if "op_j2_hw" in s3_names:
        raise AssertionError("AST gate C: forbidden tautological op_j2_hw in Sector 3")
    j2_assigns = [
        a
        for a in s3_assigns
        if any(isinstance(sub, ast.Name) and sub.id == "delta_expect_j2" for t in a.targets for sub in ast.walk(t))
    ]
    if not j2_assigns:
        raise AssertionError("AST gate C: missing delta_expect_j2 assignment")
    jplus_fns = [n for n in ast.walk(s3_fn) if isinstance(n, ast.FunctionDef) and n.name == "_eval_delta_jplus_j2"]
    if not jplus_fns:
        raise AssertionError("AST gate C: missing _eval_delta_jplus_j2 in Sector 3")
    jplus_names = {sub.id for sub in ast.walk(jplus_fns[0]) if isinstance(sub, ast.Name)}
    for req_j_sym in ("s_plus_32", "z3_g", "w_z3", "lz_del", "op_jz"):
        if req_j_sym not in jplus_names:
            raise AssertionError(f"AST gate C: _eval_delta_jplus_j2 missing {req_j_sym!r}")
    for a in j2_assigns:
        if isinstance(a.value, ast.Constant):
            raise AssertionError(f"AST gate C: delta_expect_j2 must not be hardcoded literal: {ast.unparse(a.value)}")
        rhs_names = {sub.id for sub in ast.walk(a.value) if isinstance(sub, ast.Name)}
        if "_eval_delta_jplus_j2" not in rhs_names:
            raise AssertionError(f"AST gate C: delta_expect_j2 must be computed via _eval_delta_jplus_j2, got {ast.unparse(a.value)}")

    # 4. Gate A (Iteration 4): Symmetric tau_5 (0.5*(V_left+V_right)) + C-parity projection in Sector 2:
    s2_assigns = [n for n in ast.walk(s2_fn) if isinstance(n, ast.Assign)]
    sig_r_assigns = [a for a in s2_assigns if any(isinstance(t, ast.Name) and t.id == "sig_r_m" for t in a.targets)]
    sig_l_assigns = [a for a in s2_assigns if any(isinstance(t, ast.Name) and t.id == "sig_l_m" for t in a.targets)]
    tr_rho_assigns = [a for a in s2_assigns if any(isinstance(t, ast.Name) and t.id == "tr_rho" for t in a.targets)]
    if not sig_r_assigns or not sig_l_assigns or not tr_rho_assigns:
        raise AssertionError("AST gate A: missing symmetric sig_r_m / sig_l_m / tr_rho in Sector 2")
    if not any("r_inv" in ast.unparse(a.value) and "sig_w" in ast.unparse(a.value) for a in sig_r_assigns):
        raise AssertionError("AST gate A: sig_r_m must contract r_inv @ sig_w")
    if not any("r_mat" in ast.unparse(a.value) and "sig_w" in ast.unparse(a.value) for a in sig_l_assigns):
        raise AssertionError("AST gate A: sig_l_m must contract sig_w @ r_mat")
    if not any(
        {"tr_rho_r", "tr_rho_l"}.issubset({sub.id for sub in ast.walk(a.value) if isinstance(sub, ast.Name)})
        for a in tr_rho_assigns
    ):
        raise AssertionError("AST gate A: tr_rho must combine both tr_rho_r and tr_rho_l")
    s2_names = {sub.id for sub in ast.walk(s2_fn) if isinstance(sub, ast.Name)}
    for req_c_sym in ("mc_v", "mc_a", "vav_c_conj_max_res", "eigs"):
        if req_c_sym not in s2_names:
            raise AssertionError(f"AST gate A: Sector 2 missing C-parity/Arnoldi symbol {req_c_sym!r}")

    # 5. Gate B (Iteration 4): Continuous _eval_dse_complex (no abs(sf.imag) < tol jump) + 4D Goldstone check:
    for cmp_node in ast.walk(eval_fn):
        if isinstance(cmp_node, ast.Compare):
            cmp_src = ast.unparse(cmp_node)
            if ".imag" in cmp_src and any(isinstance(op, (ast.Lt, ast.LtE)) for op in cmp_node.ops):
                raise AssertionError(f"AST gate B: discontinuous .imag threshold in _eval_dse_complex: {cmp_src}")
    eval_src = ast.unparse(eval_fn)
    if "SPECTRAL_ANCHOR_IM_WIDTH_GEV2" not in eval_src or "exp" not in eval_src:
        raise AssertionError("AST gate B: _eval_dse_complex must use smooth SPECTRAL_ANCHOR_IM_WIDTH_GEV2 Gaussian anchor")
    g4d_assigns = [
        a
        for a in s2_assigns
        if any(isinstance(sub, ast.Name) and sub.id == "k_pi_0_4d" for t in a.targets for sub in ast.walk(t))
    ]
    if not g4d_assigns or not any("_build_ps_operator" in ast.unparse(a.value) for a in g4d_assigns):
        raise AssertionError("AST gate B: goldstone_4d_err must evaluate _build_ps_operator(0.0, ...)")
    if "goldstone_4d_err" not in s2_names or "goldstone_chiral_lim_err" not in s2_names:
        raise AssertionError("AST gate B: missing goldstone_4d_err or goldstone_chiral_lim_err in Sector 2")

    # 6. Gate D (Iteration 4): Exact U_x(phi') spinor rotation & phi'-odd gluon channels in Sector 3:
    s3_fn_defs = {n.name for n in ast.walk(s3_fn) if isinstance(n, ast.FunctionDef)}
    if "_apply_k3_single" in s3_fn_defs:
        raise AssertionError("AST gate D: deprecated _apply_k3_single must not exist in Sector 3")
    for req_ux_fn in ("_apply_k3_ux64", "_apply_k3_ux128"):
        if req_ux_fn not in s3_fn_defs:
            raise AssertionError(f"AST gate D: missing exact U_x(phi') kernel {req_ux_fn!r}")
    for req_ux_sym in ("_precompute_faddeev_w0_ux", "_proj_g3_odd_d0", "lx64", "lx128", "sig123_x", "p64_0", "p128_0"):
        if req_ux_sym not in s3_names:
            raise AssertionError(f"AST gate D: Sector 3 missing U_x(phi') symbol {req_ux_sym!r}")

    # 7. Principled _drift (no log(4/3) or / 3.0 hardcodes; uses DSE_BSE_MULTIGRID & FADDEEV_5D_MULTIGRID):
    suite_names = {sub.id for sub in ast.walk(suite_fn) if isinstance(sub, ast.Name)}
    if "DSE_BSE_MULTIGRID" not in suite_names or "FADDEEV_5D_MULTIGRID" not in suite_names:
        raise AssertionError("AST gate: suite must derive refinement ratios from DSE_BSE_MULTIGRID and FADDEEV_5D_MULTIGRID")
    drift_fns = [n for n in ast.walk(suite_fn) if isinstance(n, ast.FunctionDef) and n.name == "_drift"]
    if not drift_fns:
        raise AssertionError("AST gate: missing _drift in run_brl_64comp_faddeev_qcd_suite")
    drift_src = ast.unparse(drift_fns[0])
    if "4.0 / 3.0" in drift_src or "4 / 3" in drift_src:
        raise AssertionError("AST gate: hardcoded 4/3 step ratio found in _drift")
    for a in ast.walk(drift_fns[0]):
        if isinstance(a, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rich" for t in a.targets):
            if isinstance(a.value, ast.Call) and any(
                isinstance(sub, ast.BinOp)
                and isinstance(sub.op, ast.Div)
                and isinstance(sub.right, ast.Constant)
                and sub.right.value == 3.0
                for sub in ast.walk(a.value)
            ):
                raise AssertionError("AST gate: hardcoded / 3.0 Richardson divisor in _drift")

    return dse_bse_multigrid, faddeev_5d_multigrid, excluded_sha_keys


def _canonical_payload_sha256_pure(payload: dict[str, Any], excluded_keys: tuple[str, ...]) -> str:
    """Pure-Python deterministic SHA-256 matching _canonical_payload_sha256 without importing numpy/scipy."""
    excl = set(excluded_keys)
    clean = {k: v for k, v in payload.items() if k not in excl}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _bisect_roache_celik_p(r_cm: float, r_mf: float, ratio_r: float) -> float:
    """60-step pure-Python bisection solving ((r_mf^p)*(r_cm^p - 1)/(r_mf^p - 1)) - ratio_r = 0 on [1e-3, 12.0]."""
    def _f(p: float) -> float:
        return ((r_mf ** p) * ((r_cm ** p) - 1.0) / ((r_mf ** p) - 1.0)) - ratio_r

    lo, hi = 1.0e-3, 12.0
    flo, fhi = _f(lo), _f(hi)
    if flo * fhi > 0.0:
        raise ValueError("Roache-Celik root not bracketed on [1e-3, 12.0]")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fmid = _f(mid)
        if fmid == 0.0:
            return mid
        if flo * fmid <= 0.0:
            hi = mid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def _verify_frozen_archives() -> None:
    for fname, expected_sha in FROZEN_ARCHIVE_SHA256.items():
        fpath = REPO_ROOT / fname
        if not fpath.is_file():
            raise AssertionError(f"Frozen archive missing: {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_sha:
            raise AssertionError(f"Frozen archive modified ({fname}): expected {expected_sha}, got {actual}")


def _verify_payload_contract(
    res: dict[str, Any],
    dse_bse_multigrid: tuple[tuple[int, int, int, int], ...],
    faddeev_5d_multigrid: tuple[tuple[int, int, int, int, int, int], ...],
    excluded_sha_keys: tuple[str, ...],
) -> None:
    if res.get("suite") != "brl_64comp_faddeev_qcd" or res.get("suite_number") != 58 or res.get("gate_number") != 35:
        raise AssertionError("Unexpected suite/gate metadata")
    if res.get("k_free_parameters") != 0 or res.get("g_bare") != 0.0:
        raise AssertionError("Zero-G / k=0 invariant failed")
    if not res.get("gate_passed", False) or not res.get("all_gate35_passed", False):
        raise AssertionError(f"Gate 35 did not pass: {res.get('sector_gate_flags')}")

    # Deterministic payload, solver_module_sha256, frozen archive digests, and LF disk SHA-256 verification:
    det_sha_expected = _canonical_payload_sha256_pure(res, excluded_sha_keys)
    prov = res.get("data_provenance_sha256", {})
    if prov.get("deterministic_physics_payload_sha256") != det_sha_expected:
        raise AssertionError("Deterministic physics payload SHA-256 mismatch")
    solver_sha_expected = hashlib.sha256(SOLVER_PATH.read_bytes()).hexdigest()
    if prov.get("solver_module_sha256") != solver_sha_expected:
        raise AssertionError("solver_module_sha256 mismatch against disk solver module")
    if prov.get("frozen_upstream_archives_sha256") != FROZEN_ARCHIVE_SHA256:
        raise AssertionError("frozen_upstream_archives_sha256 mismatch")
    if not ARCHIVE_PATH.is_file():
        raise AssertionError(f"Missing output archive: {ARCHIVE_PATH}")
    raw_disk = ARCHIVE_PATH.read_bytes()
    if b"\r\n" in raw_disk:
        raise AssertionError(f"Archive {ARCHIVE_PATH.name} contains CRLF line endings")
    disk_sha = hashlib.sha256(raw_disk).hexdigest()
    if res.get("archive_sha256") != disk_sha:
        raise AssertionError("Archive SHA-256 mismatch against disk JSON")

    # Sector 1 checks:
    s1 = res["sector1_brl_quark_dse"]
    for g in ("coarse", "medium", "fine"):
        if g not in s1:
            raise AssertionError(f"Sector 1 missing grid {g}")
        if s1[g]["max_m_knockout_mev"] >= 1.0e-10 or s1[g]["max_dse_res"] >= 1.0e-10:
            raise AssertionError(f"Sector 1 {g} DSE knockout/residual gate failed: {s1[g]['max_dse_res']}")
    if "branch_b_cadperp_fine" not in s1:
        raise AssertionError("Sector 1 missing PT-BFM Branch B")
    s1_b = s1["branch_b_cadperp_fine"]
    if s1_b.get("max_m_knockout_mev", 1.0) >= 1.0e-10 or s1_b.get("max_dse_res", 1.0) >= 1.0e-10:
        raise AssertionError(f"Sector 1 Branch B knockout/residual gate failed: {s1_b.get('max_dse_res')}")

    # Sector 2 checks:
    s2 = res["sector2_brl_meson_bse"]
    for g in ("coarse", "medium", "fine"):
        if s2[g]["goldstone_err"] >= 1.0e-10 or s2[g]["goldstone_vec_err"] >= 1.0e-10:
            raise AssertionError(f"Sector 2 {g} 1D Goldstone theorem check failed: {s2[g]['goldstone_err']}")
        if s2[g].get("goldstone_4d_err", 1.0) >= 2.0e-5:
            raise AssertionError(f"Sector 2 {g} 4D Goldstone check failed: {s2[g].get('goldstone_4d_err')}")
        if s2[g].get("goldstone_chiral_lim_err", 1.0) >= 1.0e-9:
            raise AssertionError(f"Sector 2 {g} Im(s)->0 chiral continuity check failed: {s2[g].get('goldstone_chiral_lim_err')}")
        if s2[g].get("vav_c_conj_max_res", 1.0) >= 1.0e-10:
            raise AssertionError(f"Sector 2 {g} V/AV C-conjugation residual failed: {s2[g].get('vav_c_conj_max_res')}")
        if s2[g].get("vav_dloop_im_re_ratio", 1.0) >= 1.0e-10:
            raise AssertionError(f"Sector 2 {g} V/AV dloop phase alignment failed: {s2[g].get('vav_dloop_im_re_ratio')}")
    s2_f = s2["fine"]
    if s2_f["avwti_operator_rel_err"] >= 0.05 or s2_f["avwti_finite_p2_rel_err"] >= 0.15:
        raise AssertionError("Sector 2 finite-P^2 AVWTI check failed")
    if s2_f.get("avwti_4d_dse_shift_rel_err", 1.0) >= 1.0e-2:
        raise AssertionError(f"Sector 2 exact 4D DSE-shift AVWTI check failed: {s2_f.get('avwti_4d_dse_shift_rel_err')}")
    if not (s2_f["ma1_mev"] > s2_f["mrho_mev"] > s2_f["mk_mev"] > s2_f["mpi_mev"] > 0.0):
        raise AssertionError("Sector 2 meson mass ordering failed")

    # Sector 3 checks (64-comp 5D Faddeev across 3 continuum grids):
    s3 = res["sector3_64comp_5d_faddeev"]
    for g in ("coarse", "medium", "fine"):
        if g not in s3:
            raise AssertionError(f"Sector 3 missing grid {g}")
        if "ge_n0" not in s3[g] or abs(s3[g]["ge_n0"]) >= 0.03:
            raise AssertionError(f"Sector 3 {g} neutron charge WTI-truncation gate failed: ge_n0={s3[g].get('ge_n0')}")
        if not (0.0 <= s3[g].get("delta_jplus_norm_sq", -1.0) < 0.6):
            raise AssertionError(f"Sector 3 {g} Delta(1232) ||J_+||^2 out of range: {s3[g].get('delta_jplus_norm_sq')}")
        if not (3.3 <= s3[g].get("delta_expect_j2", 0.0) <= 4.1):
            raise AssertionError(f"Sector 3 {g} Delta(1232) <J^2> out of range: {s3[g].get('delta_expect_j2')}")
        if s3[g].get("delta_j2_diag_j52", 0.0) < 8.5 or s3[g].get("delta_j2_diag_noise", 0.0) <= 10.0:
            raise AssertionError(f"Sector 3 {g} non-tautology J^2 diagnostic failed")
    if abs(s3["coarse"]["ge_n0"]) >= 5.0e-3:
        raise AssertionError(f"Sector 3 coarse neutron charge gate failed: ge_n0={s3['coarse']['ge_n0']}")
    s3_f = s3["fine"]
    if abs(s3_f["ge_n0"]) >= 0.03 or abs(s3_f.get("ge_p0", 1.0) - 1.0) >= 1.0e-12:
        raise AssertionError(f"Sector 3 Fine charge neutrality/normalization failed: ge_n0={s3_f['ge_n0']}")
    if s3_f["ge_n_q2_pts"][-1] <= s3_f["ge_n0"] or s3_f.get("rn2_core_fm2", 0.0) >= 0.0:
        raise AssertionError(f"Sector 3 neutron charge-radius positivity/negativity check failed: rn2={s3_f.get('rn2_core_fm2')}")
    if (
        abs(
            2.0 * (s3_f["ge_n_q2_pts"][0] - s3_f["ge_n0"])
            - (s3_f["ge_n_q2_pts"][1] - s3_f["ge_n0"])
        )
        >= 5.0e-3
        or s3_f["dm_np_qed_mev"] >= 0.0
    ):
        raise AssertionError("Sector 3 low-Q^2 G_E^n linearity or Cottingham QED check failed")
    if s3_f["delta_expect_j2"] <= s3_f["delta_expect_s2"] or abs(s3_f.get("delta_expect_jz", 0.0) - 1.5) >= 1.0e-10:
        raise AssertionError("Sector 3 Delta(1232) dynamic <J^2>/<J_z> check failed")
    if s3_f["s3_perm_closure_err"] >= 0.05 or abs(s3_f["lam_at_mn"] - 1.0) >= 1.0e-2:
        raise AssertionError("Sector 3 S_3 closure or nucleon eigenvalue pole check failed")
    if not (s3_f["m_delta_mev"] > s3_f["mn_mev"] > s3_f["mp_mev"] > 0.0):
        raise AssertionError("Sector 3 baryon ordering failed")
    if s3_f.get("s3_t0_m123_cube_err", 1.0) >= 1.0e-13 or s3_f.get("s3_t0_m132_m123_err", 1.0) >= 1.0e-13:
        raise AssertionError("Sector 3 t=0 exact 128x128 S_3 spinor-flavor unitarity/closure check failed")
    if s3_f.get("delta_expect_s2", 0.0) < 2.8:
        raise AssertionError("Sector 3 Delta(1232) spin-3/2 expectation check failed")

    # Strict 16-observable Roache-Celik continuum_convergence audit:
    cc = res.get("continuum_convergence")
    expected_cc_keys = (
        "dse_mud_0_mev",
        "dse_condensate_mev",
        "bse_mpi_mev",
        "bse_fpi_mev",
        "bse_mk_mev",
        "bse_fk_mev",
        "bse_mrho_mev",
        "bse_ma1_mev",
        "fad_mp_mev",
        "fad_mn_mev",
        "fad_mdelta_mev",
        "fad_ga",
        "fad_rp_fm",
        "fad_mup_mun",
        "fad_mun_mun",
        "s3_perm_closure_err",
    )
    if not cc or any(k not in cc for k in expected_cc_keys):
        raise AssertionError("Missing required continuum_convergence entries")
    if not (
        cc["s3_perm_closure_err"]["coarse"] < 0.06
        and cc["s3_perm_closure_err"]["fine"] < 0.05
        and cc["s3_perm_closure_err"]["fine"] <= cc["s3_perm_closure_err"]["medium"] <= cc["s3_perm_closure_err"]["coarse"]
    ):
        raise AssertionError("S_3 solved-eigenvector closure must be < 0.06 on Coarse/Medium, < 0.05 on Fine, and converge Coarse -> Medium -> Fine")

    r_cm_dse = math.sqrt((dse_bse_multigrid[1][0] * dse_bse_multigrid[1][1]) / (dse_bse_multigrid[0][0] * dse_bse_multigrid[0][1]))
    r_mf_dse = math.sqrt((dse_bse_multigrid[2][0] * dse_bse_multigrid[2][1]) / (dse_bse_multigrid[1][0] * dse_bse_multigrid[1][1]))
    r_cm_bse = ((dse_bse_multigrid[1][0] * dse_bse_multigrid[1][1] * dse_bse_multigrid[1][2] * dse_bse_multigrid[1][3]) / (dse_bse_multigrid[0][0] * dse_bse_multigrid[0][1] * dse_bse_multigrid[0][2] * dse_bse_multigrid[0][3])) ** 0.25
    r_mf_bse = ((dse_bse_multigrid[2][0] * dse_bse_multigrid[2][1] * dse_bse_multigrid[2][2] * dse_bse_multigrid[2][3]) / (dse_bse_multigrid[1][0] * dse_bse_multigrid[1][1] * dse_bse_multigrid[1][2] * dse_bse_multigrid[1][3])) ** 0.25
    r_cm_fad = float(faddeev_5d_multigrid[1][0]) / float(faddeev_5d_multigrid[0][0])
    r_mf_fad = float(faddeev_5d_multigrid[2][2]) / float(faddeev_5d_multigrid[1][2])

    for k in expected_cc_keys:
        row = cc[k]
        for fk in ("coarse", "medium", "fine", "drift_cm", "drift_mf", "conv_ratio_r", "richardson_uncertainty", "r_cm", "r_mf"):
            if not math.isfinite(float(row[fk])):
                raise AssertionError(f"Non-finite continuum_convergence field {k}.{fk}")
        if row["eff_order_p"] is not None and not math.isfinite(float(row["eff_order_p"])):
            raise AssertionError(f"Non-finite continuum_convergence field {k}.eff_order_p")
        if row["richardson_extrap"] is not None and not math.isfinite(float(row["richardson_extrap"])):
            raise AssertionError(f"Non-finite continuum_convergence field {k}.richardson_extrap")

        vc, vm, vf = float(row["coarse"]), float(row["medium"]), float(row["fine"])
        exp_dcm = abs(vm - vc) / max(abs(vm), 1.0e-12)
        exp_dmf = abs(vf - vm) / max(abs(vf), 1.0e-12)
        exp_rr = abs(vm - vc) / abs(vf - vm) if abs(vf - vm) > 1.0e-15 else 0.0
        if abs(row["drift_cm"] - exp_dcm) > 1.0e-12 or abs(row["drift_mf"] - exp_dmf) > 1.0e-12 or abs(row["conv_ratio_r"] - exp_rr) > 1.0e-12:
            raise AssertionError(f"continuum_convergence arithmetic mismatch on {k}")

        if k.startswith("dse_"):
            exp_rcm, exp_rmf = r_cm_dse, r_mf_dse
        elif k.startswith("bse_"):
            exp_rcm, exp_rmf = r_cm_bse, r_mf_bse
        else:
            exp_rcm, exp_rmf = r_cm_fad, r_mf_fad
            if row["convergence_regime"] != "orthogonal_axis_refinement" or row["richardson_valid"] is not False or row["eff_order_p"] is not None or row["richardson_extrap"] is not None:
                raise AssertionError(f"Faddeev entry {k} must report orthogonal_axis_refinement with None Richardson")
        if abs(row["r_cm"] - exp_rcm) > 1.0e-12 or abs(row["r_mf"] - exp_rmf) > 1.0e-12:
            raise AssertionError(f"Sector step ratios mismatch on {k}")

        if row["richardson_valid"] is True:
            p_chk = _bisect_roache_celik_p(exp_rcm, exp_rmf, exp_rr)
            rich_chk = vf + (vf - vm) / ((exp_rmf ** p_chk) - 1.0)
            if abs(float(row["eff_order_p"]) - p_chk) > 1.0e-9 or abs(float(row["richardson_extrap"]) - rich_chk) > 1.0e-9:
                raise AssertionError(f"Roache-Celik Richardson mismatch on {k}")

    # Pure-Python Sector 4 Zero-G Hadron WEP & 6 Layer-0 algebraic inversion checks:
    s4 = res["sector4_wep_and_layer0_inversions"]
    wep = s4["zero_g_wep"]
    if wep["max_wep_rel_err"] >= 1.0e-13:
        raise AssertionError("Sector 4 Zero-G hadron WEP failed")
    kappa_si = float(res["kappa_unc_si"])
    if abs(float(wep["kappa_unc_si"]) - kappa_si) > 0.0:
        raise AssertionError("Sector 4 kappa_unc_si mismatch")
    mev_joule = 1.602176634e-13
    expected_masses_mev = {
        "pi": float(s2_f["mpi_mev"]),
        "K": float(s2_f["mk_mev"]),
        "rho": float(s2_f["mrho_mev"]),
        "a_1": float(s2_f["ma1_mev"]),
        "p": float(s3_f["mp_mev"]),
        "n": float(s3_f["mn_mev"]),
        "Delta": float(s3_f["m_delta_mev"]),
    }
    hadron_rows = {r["hadron"]: r for r in wep["hadron_rows"]}
    if set(hadron_rows.keys()) != set(expected_masses_mev.keys()):
        raise AssertionError("Sector 4 WEP hadron set mismatch")
    for h_name, m_mev in expected_masses_mev.items():
        row_w = hadron_rows[h_name]
        r_exp = kappa_si * m_mev * mev_joule
        if abs(float(row_w["r_unc_m"]) - r_exp) / max(r_exp, 1.0e-100) >= 1.0e-14:
            raise AssertionError(f"Sector 4 pure-Python WEP radius mismatch on {h_name}")
    r_p_exp = kappa_si * expected_masses_mev["p"] * mev_joule
    r_n_exp = kappa_si * expected_masses_mev["n"] * mev_joule
    if abs((r_n_exp - r_p_exp) - kappa_si * (expected_masses_mev["n"] - expected_masses_mev["p"]) * mev_joule) / r_n_exp >= 1.0e-13:
        raise AssertionError("Sector 4 n-p splitting WEP mismatch")

    if len(s4["layer0_inversions"]) < 6 or s4["max_layer0_inv_err"] >= 1.0e-11:
        raise AssertionError("Sector 4 bijective Layer-0 inversions failed")
    part_a = res["part_a_uv_rge_and_pt_bfm_kernel"]
    uv_in = res["uv_qcd_inputs"]
    s1_b_f = s1["branch_b_cadperp_fine"]
    inv_map = {r["id"]: r for r in s4["layer0_inversions"]}
    r_col_chk = abs(float(s3_f["c_bar3"])) / float(part_a["c_f"])
    l0_checks = {
        "nc_from_faddeev_color": 1.0 + 1.0 / r_col_chk,
        "nc_from_beta0_nf3": (3.0 * float(part_a["beta0_nf3"]) + 6.0) / 11.0,
        "dst_from_64comp_clifford": 64.0 / 16.0,
        "dspace_from_gamma_m_uv": (float(part_a["gamma_m_uv"]) * float(part_a["beta0_nf3"])) / float(part_a["c_f"]),
        "deltab_from_alphas_mz": 6.0 * math.pi * (1.0 - (8.0 * math.pi * float(uv_in["alpha_s_mz"])) / 3.0),
        "dperp_from_brl_branch_b": (float(part_a["c_a"]) * float(part_a["sigma_fb_gev2"])) / float(s1_b_f["d_ir_gev2"]),
    }
    for inv_id, rec_val in l0_checks.items():
        if inv_id not in inv_map:
            raise AssertionError(f"Missing Layer-0 inversion {inv_id!r}")
        if abs(float(inv_map[inv_id]["recovered"]) - rec_val) > 1.0e-13:
            raise AssertionError(f"Layer-0 algebraic check mismatch on {inv_id!r}")

    # Causal ledger entries F94-F99, DAG layer ordering, & observable inventory:
    ledger = res.get("causal_ledger_entries", [])
    if len(ledger) != 6:
        raise AssertionError(f"Expected 6 causal ledger entries (F94-F99), got {len(ledger)}")
    layer_map: dict[str, int] = {}
    cg_path = REPO_ROOT / "output" / "causal_dependency_graph.json"
    if cg_path.is_file():
        cg = json.loads(cg_path.read_text(encoding="utf-8"))
        for fn in cg.get("nodes", cg.get("factors", [])):
            layer_map[str(fn["id"])] = int(fn["layer_num"])
    for entry in ledger:
        layer_map[str(entry["id"])] = int(entry["layer_num"])
    forbidden_phrases = (
        "empirical fit",
        "curve fit",
        "hand-tuned",
        "numerological fit",
        "arbitrary constant",
        "fudge factor",
        "post-hoc fit",
        "guessed parameter",
    )
    for idx, entry in enumerate(ledger, start=94):
        if not str(entry.get("id", "")).startswith(f"F{idx}_"):
            raise AssertionError(f"Unexpected causal entry id: {entry.get('id')}")
        for rk in REQUIRED_CAUSAL_KEYS:
            if rk not in entry:
                raise AssertionError(f"Missing causal ledger key {rk!r} in {entry.get('id')}")
        combined_lower = (str(entry["cause"]) + " " + str(entry["double_count_check"])).lower()
        for phrase in forbidden_phrases:
            if phrase in combined_lower and f"zero {phrase}" not in combined_lower and f"no {phrase}" not in combined_lower:
                raise AssertionError(f"Forbidden phrase {phrase!r} in {entry['id']}")
        cur_layer = int(entry["layer_num"])
        for dep in entry["depends_on"]:
            if layer_map and dep in layer_map and layer_map[dep] > cur_layer:
                raise AssertionError(f"DAG layer violation: {dep} (L{layer_map[dep]}) -> {entry['id']} (L{cur_layer})")

    f98 = ledger[4]
    if "monotonic drift reduction" in (str(f98["cause"]) + " " + str(f98["double_count_check"])).lower():
        raise AssertionError("F98 still contains false 'monotonic drift reduction' claim")
    n_drift_reduced = sum(1 for k in expected_cc_keys if cc[k]["drift_mf"] < cc[k]["drift_cm"])
    n_rich_valid = sum(1 for k in expected_cc_keys if cc[k]["richardson_valid"])
    if f"drift_reduced={n_drift_reduced}/{len(expected_cc_keys)}" not in str(f98["value"]) or f"richardson_valid={n_rich_valid}/{len(expected_cc_keys)}" not in str(f98["value"]):
        raise AssertionError(f"F98 value does not match continuum_convergence counts: {f98['value']}")

    obs_entries = res.get("observable_inventory_entries", [])
    if len(obs_entries) != 14 or not all("name" in e and "err_pct" in e and "pred" in e and "obs" in e for e in obs_entries):
        raise AssertionError("Invalid observable_inventory_entries")
    if "observable_inventory_entries" in res.get("post_solve_confrontation", {}):
        raise AssertionError("Duplicate observable_inventory_entries inside post_solve_confrontation")
    if "_plot_arrays" not in res:
        raise AssertionError("Missing _plot_arrays for fig28")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Suite [58] / Referee Gate 35 (v4.0.0)")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 3-grid solver and write JSON archive")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    dse_bse_multigrid, faddeev_5d_multigrid, excluded_sha_keys = _run_ast_and_doc_audit(
        require_populated_doc=(not args.recompute)
    )
    _verify_frozen_archives()

    if args.recompute:
        from cufd.benchmarks.brl_64comp_faddeev_qcd import run_brl_64comp_faddeev_qcd_suite

        res = run_brl_64comp_faddeev_qcd_suite(
            use_cache=False,
            recompute=True,
            include_plot_arrays=True,
        )
        _verify_payload_contract(res, dse_bse_multigrid, faddeev_5d_multigrid, excluded_sha_keys)
        res_cached = run_brl_64comp_faddeev_qcd_suite(
            use_cache=True,
            recompute=False,
            include_plot_arrays=True,
        )
        if (
            res["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
            != res_cached["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
        ):
            raise AssertionError("Deterministic SHA-256 mismatch between recompute and cached reload")
    else:
        if not ARCHIVE_PATH.is_file():
            raise FileNotFoundError(f"Cached Track 1 archive missing: {ARCHIVE_PATH}")
        raw_bytes = ARCHIVE_PATH.read_bytes()
        if b"\r\n" in raw_bytes:
            raise AssertionError(f"Archive {ARCHIVE_PATH.name} contains CRLF line endings")
        disk_sha = hashlib.sha256(raw_bytes).hexdigest()
        res = json.loads(raw_bytes.decode("utf-8"))
        res["archive_sha256"] = disk_sha
        _verify_payload_contract(res, dse_bse_multigrid, faddeev_5d_multigrid, excluded_sha_keys)

    elapsed = time.perf_counter() - t_start
    if not args.recompute and elapsed >= 0.5:
        raise AssertionError(f"Cold-CLI cached verification too slow: {elapsed:.4f} s >= 0.5 s")

    s1_f = res["sector1_brl_quark_dse"]["fine"]
    s2_f = res["sector2_brl_meson_bse"]["fine"]
    s3_f = res["sector3_64comp_5d_faddeev"]["fine"]
    s4 = res["sector4_wep_and_layer0_inversions"]
    print(
        f"[Gate 35 / Suite 58 PASS] mode={'recompute' if args.recompute else 'cached'} "
        f"elapsed={elapsed:.3f}s det_sha={res['data_provenance_sha256']['deterministic_physics_payload_sha256'][:16]}... "
        f"| M_ud(0)={s1_f['mud_ir_mev']:.2f} MeV, m_pi={s2_f['mpi_mev']:.2f} MeV, "
        f"m_K={s2_f['mk_mev']:.2f} MeV, m_rho={s2_f['mrho_mev']:.2f} MeV, m_a1={s2_f['ma1_mev']:.2f} MeV, "
        f"m_p={s3_f['mp_mev']:.2f} MeV, m_n={s3_f['mn_mev']:.2f} MeV, M_Delta={s3_f['m_delta_mev']:.2f} MeV, "
        f"g_A={s3_f['ga_core']:.4f}, r_p={s3_f['rp_core_fm']:.4f} fm, "
        f"mu_p={s3_f['mup_core_mun']:.4f}, mu_n={s3_f['mun_core_mun']:.4f} "
        f"| WEP={s4['zero_g_wep']['max_wep_rel_err']:.2e}, L0_inv={s4['max_layer0_inv_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
