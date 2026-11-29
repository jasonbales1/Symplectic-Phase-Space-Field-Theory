"""
Standalone verification gate for CUFD Step 17 (Suite [59] / Referee Gate 36, v4.0.0).

Default mode loads cached step17_continuum_results.json in < 0.5 s total CLI wall-clock and verifies:
  1. All 23 prior frozen *continuum_results.json archives are bit-for-bit untouched.
  2. Strict AST, Zero-G, k=0, Gate 11 (import aliases + obs->pred leakage), Gate 19,
     and Zero-UCOM-in-few-body compliance on both Step 17 solver module and this verifier.
  3. Complete doc-sync between DOCUMENTED_PHYSICS_CONSTANTS in cufd_step17 and
     Appendix A of spsft_step17_chiral_svm_aqcm_amd_bbn_derivation.md (zero [RECOMPUTE_PENDING]).
  4. All Gate 36 physics checks, 3-grid convergence, F100-F106 DAG layer order & Rule 5,
     observable_inventory_entries, all 36 fig29 _plot_arrays, LF endings, and SHA-256 digests.

With --recompute:
  Cascades verify_cufd_steps1_to_16.main(), runs Gate 19 diagrammatic selection
  rules, recomputes Step 17 end-to-end from scratch (writing deterministic LF JSON),
  reloads cached archive, and verifies identical deterministic_physics_payload_sha256.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
STEP17_MOD_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step17_chiral_svm_aqcm_amd_bbn.py"
CACHE_PATH = REPO_ROOT / "step17_continuum_results.json"
DERIVATION_DOC_PATH = REPO_ROOT / "spsft_step17_chiral_svm_aqcm_amd_bbn_derivation.md"
CAUSAL_GRAPH_PATH = REPO_ROOT / "output" / "causal_dependency_graph.json"

FROZEN_ARCHIVES_SHA256: dict[str, str] = {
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

EXPECTED_FIG29_KEYS: dict[str, int | None] = {
    "fig29_grid_labels": 3,
    "fig29_svm_nuclei_labels": 8,
    "fig29_svm_binding_3tier": 8,
    "fig29_svm_ame2020_mev": 8,
    "fig29_faddeev_3h_mev": 3,
    "fig29_faddeev_3he_mev": 3,
    "fig29_12c_01_binding_mev": 3,
    "fig29_16o_01_binding_mev": 3,
    "fig29_12c_stage_labels": 3,
    "fig29_12c_stage_mev": 3,
    "fig29_16o_stage_labels": 3,
    "fig29_16o_stage_mev": 3,
    "fig29_12c_ex_21_mev": 3,
    "fig29_12c_ex_02_mev": 3,
    "fig29_16o_ex_02_mev": 3,
    "fig29_16o_ex_31_mev": 3,
    "fig29_asymp_3alpha_err_mev": None,
    "fig29_asymp_4alpha_err_mev": None,
    "fig29_bbn_ecm_mev": 44,
    "fig29_sfactor_dp_g_3he_kev_b": 44,
    "fig29_sfactor_dd_n_3he_kev_b": 44,
    "fig29_sfactor_dd_p_3h_kev_b": 44,
    "fig29_sfactor_3he_ag_7be_kev_b": 44,
    "fig29_t9_grid": 48,
    "fig29_sigv_dpg_cm3s": 48,
    "fig29_sigv_ddn_cm3s": 48,
    "fig29_sigv_ddp_cm3s": 48,
    "fig29_sigv_3heag_cm3s": 48,
    "fig29_bbn_d_over_h_1e5": 3,
    "fig29_bbn_y_p_he4": 3,
    "fig29_bbn_he3_over_h_1e5": 3,
    "fig29_bbn_li7_cufd_1e10": 3,
    "fig29_bbn_ladder_labels": 4,
    "fig29_bbn_ladder_d_over_h_1e5": 4,
    "fig29_wep_nuclei_labels": 10,
    "fig29_wep_rel_errs": 10,
}


def _eval_simple_ast_const(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Dict):
        return {_eval_simple_ast_const(k): _eval_simple_ast_const(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Tuple):
        return tuple(_eval_simple_ast_const(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_simple_ast_const(e) for e in node.elts]
    if isinstance(node, ast.UnaryOp):
        v = _eval_simple_ast_const(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
    if isinstance(node, ast.BinOp):
        lv = _eval_simple_ast_const(node.left)
        rv = _eval_simple_ast_const(node.right)
        if isinstance(node.op, ast.Div):
            return lv / rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
    raise ValueError(f"Unsupported AST constant expression: {ast.dump(node)}")


def _load_step17_module_metadata() -> tuple[tuple[str, ...], dict[str, dict[str, Any]], str, ast.Module]:
    src = STEP17_MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(STEP17_MOD_PATH))
    frozen_files = None
    doc_constants = None
    for node in tree.body:
        target_name = None
        val_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        if target_name == "FROZEN_UPSTREAM_ARCHIVE_FILES" and val_node is not None:
            frozen_files = tuple(_eval_simple_ast_const(val_node))
        elif target_name == "DOCUMENTED_PHYSICS_CONSTANTS" and val_node is not None:
            doc_constants = dict(_eval_simple_ast_const(val_node))
    assert frozen_files is not None, "Could not parse FROZEN_UPSTREAM_ARCHIVE_FILES from Step 17 module"
    assert doc_constants is not None, "Could not parse DOCUMENTED_PHYSICS_CONSTANTS from Step 17 module"
    return frozen_files, doc_constants, src, tree


def _check_frozen_archives(frozen_tuple: tuple[str, ...]) -> None:
    assert tuple(FROZEN_ARCHIVES_SHA256.keys()) == frozen_tuple, (
        "Mismatch between verifier frozen archive tuple and Step 17 module tuple"
    )
    for fname, expected_sha in FROZEN_ARCHIVES_SHA256.items():
        fpath = REPO_ROOT / fname
        assert fpath.exists(), f"Missing frozen archive: {fname}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Frozen archive {fname} modified: {actual_sha} != {expected_sha}"


def _audit_ast_source(
    path: Path,
    is_solver: bool,
    src: str | None = None,
    tree: ast.Module | None = None,
) -> None:
    if src is None:
        src = path.read_text(encoding="utf-8")
    if tree is None:
        tree = ast.parse(src, filename=str(path))
    src_lines = src.splitlines()

    forbidden_names = {
        "DELTA_SHIFT_UP_QUARK",
        "delta_shift_" + "u",
        "delta_" + "u",
        "delta_" + "u_val",
        "delta_" + "u_op",
        "curve_" + "fit",
        "sk" + "learn",
        "least_" + "squares",
        "poly" + "fit",
        "G_NEW" + "TON",
        "g_new" + "ton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "g_cgs",
    }
    forbidden_import_tokens = ("curve_" + "fit", "sk" + "learn", "least_" + "squares", "poly" + "fit")
    ucom_tokens = ("_solve_step8a_c2_ucom_3s1_3d1_pair", "ucom_" + "np", "ucom_" + "nn", "ucom_" + "pp")
    ucom_audited_prefixes = (
        "_build_kbw97",
        "_solve_a3_18ch",
        "_compile_active_svm",
        "_numba_svm",
        "_solve_svm",
        "_solve_step17_sector1",
        "_nb_coulfg",
        "_nb_whittaker",
        "_nb_numerov",
        "_solve_step17_sector3",
    )

    pred_tokens = ("_pred", "_derived", "_cufd")
    obs_tokens = ("_obs", "_pdg", "_codata", "_planck_obs", "_ame2020", "_sm_")
    diag_tokens = ("err", "pull", "diff", "res", "chi2", "ratio", "vs", "dev", "tol", "rms", "bic", "aic")
    trivial_obs_floats = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0}
    empirical_lits = ("2.22457", "8.4818", "7.7180", "28.2957", "92.1618", "4.4389", "7.6542", "938.272", "939.565")
    present_ucom = tuple(tok for tok in ucom_tokens if tok in src) if is_solver else ()
    present_lits = tuple(lit for lit in empirical_lits if lit in src) if is_solver else ()
    bad_attr = {"curve_" + "fit", "least_" + "squares", "poly" + "fit"}
    shift_args = {"c_" + "b", "c_" + "d", "c_" + "u"}

    def _collect_target_names(targets: list[ast.expr]) -> list[str]:
        names: list[str] = []
        for target in targets:
            if isinstance(target, ast.Name):
                names.append(target.id.lower())
            else:
                for t in ast.walk(target):
                    if isinstance(t, ast.Name):
                        names.append(t.id.lower())
        return names

    def _walk_scope(body: list[ast.stmt], fn_name: str, check_gate11: bool) -> None:
        obs_float_lines: list[tuple[float, int]] = []
        pred_assigns: list[tuple[ast.stmt, int]] = []
        stack: list[ast.AST] = list(body)
        while stack:
            sub = stack.pop()
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                mod_name = getattr(sub, "module", "") or ""
                for tok in forbidden_import_tokens:
                    assert tok not in mod_name, f"Forbidden import module {mod_name!r} in {path.name}"
                for alias in sub.names:
                    for tok in forbidden_import_tokens:
                        assert tok not in alias.name, f"Forbidden import alias {alias.name!r} in {path.name}"
                continue
            if isinstance(sub, ast.Name):
                assert sub.id not in forbidden_names, f"Forbidden AST Name {sub.id!r} in {path.name}"
                continue
            if isinstance(sub, ast.Attribute):
                assert sub.attr not in bad_attr, f"Forbidden AST Attribute {sub.attr!r} in {path.name}"
                stack.append(sub.value)
                continue
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_fn(sub)
                continue
            if check_gate11 and isinstance(sub, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and sub.value is not None:
                lhs_targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                lhs_names = _collect_target_names(lhs_targets)
                pure_pred = [
                    nm for nm in lhs_names
                    if any(pt in nm for pt in pred_tokens) and not any(dg in nm for dg in diag_tokens)
                ]
                if pure_pred:
                    rhs_names = [t.id.lower() for t in ast.walk(sub.value) if isinstance(t, ast.Name)]
                    assert not any(
                        any(ot in rn for ot in obs_tokens) and "n_observables" not in rn for rn in rhs_names
                    ), f"Gate 11 obs->pred leakage in {fn_name}: {pure_pred}"
                    pred_assigns.append((sub, int(getattr(sub, "lineno", 0))))
                pure_obs = [
                    nm for nm in lhs_names
                    if any(ot in nm for ot in obs_tokens)
                    and "n_observables" not in nm
                    and not any(dg in nm for dg in diag_tokens)
                ]
                if pure_obs:
                    for cnode in ast.walk(sub.value):
                        if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                            fv = float(cnode.value)
                            if not fv.is_integer() and abs(fv) not in trivial_obs_floats:
                                obs_float_lines.append((fv, int(getattr(sub, "lineno", 0))))
            stack.extend(ast.iter_child_nodes(sub))
        if check_gate11 and pred_assigns and obs_float_lines:
            for p_sub, p_line in pred_assigns:
                for cnode in ast.walk(p_sub.value):
                    if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                        pv = float(cnode.value)
                        assert not any(
                            abs(pv - ov) == 0.0 and abs(p_line - ol) <= 120 for ov, ol in obs_float_lines
                        ), f"Gate 11 float obs->pred copy-paste in {fn_name} line {p_line}"

    def _check_fn(node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        arg_names = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
        assert len(arg_names & shift_args) < 2, f"Multi-shift args in {node.name}"
        need_ucom = is_solver and present_ucom and node.name.startswith(ucom_audited_prefixes)
        need_lits = is_solver and present_lits and node.name != "_evaluate_post_solve_confrontation"
        if need_ucom or need_lits:
            fn_src = "\n".join(src_lines[max(0, int(node.lineno) - 1) : int(node.end_lineno or node.lineno)])
            if need_ucom:
                for tok in present_ucom:
                    assert tok not in fn_src, f"Forbidden UCOM token {tok!r} in {node.name}"
            if need_lits:
                for lit in present_lits:
                    assert lit not in fn_src, f"Empirical literal {lit!r} in forward function {node.name}"
        stack_hdr: list[ast.AST] = list(node.decorator_list) + list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        while stack_hdr:
            h = stack_hdr.pop()
            if isinstance(h, ast.Name):
                assert h.id not in forbidden_names, f"Forbidden AST Name {h.id!r} in {path.name}"
            elif isinstance(h, ast.Attribute):
                assert h.attr not in bad_attr, f"Forbidden AST Attribute {h.attr!r} in {path.name}"
            stack_hdr.extend(ast.iter_child_nodes(h))
        _walk_scope(node.body, node.name, check_gate11=(is_solver and node.name != "_evaluate_post_solve_confrontation"))

    _walk_scope(tree.body, "<module>", check_gate11=False)

    if is_solver:
        for bad_tok in ("Checkpoint" + "8", ".cs" + "v", "6.67430" + "e-11", "6.6743" + "e-11", "6.6743" + "e-8"):
            assert bad_tok not in src, f"Forbidden token {bad_tok!r} in {path.name}"
        assert "KAPPA_UNC_SI" in src and "uncertainty_radius_m" in src, "Missing active Uncertainty Gravity imports"


def _check_doc_sync(doc_constants: dict[str, dict[str, Any]], require_populated: bool) -> None:
    assert DERIVATION_DOC_PATH.exists(), f"Missing derivation doc: {DERIVATION_DOC_PATH}"
    doc_txt = DERIVATION_DOC_PATH.read_text(encoding="utf-8")
    assert "Appendix A" in doc_txt and "DOCUMENTED_PHYSICS_CONSTANTS" in doc_txt, (
        "Derivation document must contain Appendix A registry table of DOCUMENTED_PHYSICS_CONSTANTS"
    )
    if require_populated:
        assert "[RECOMPUTE_PENDING]" not in doc_txt, (
            "Derivation document still contains [RECOMPUTE_PENDING] placeholder(s)"
        )
    for key, meta in doc_constants.items():
        assert set(meta.keys()) == {"symbol", "value", "provenance"}, f"Invalid constant entry schema for {key}"
        assert key in doc_txt, f"DOCUMENTED_PHYSICS_CONSTANTS key {key!r} missing from derivation doc"
        assert str(meta["symbol"]) in doc_txt, f"Symbol {meta['symbol']!r} for {key} missing from derivation doc"
        assert str(meta["value"]) in doc_txt, f"Value {meta['value']!r} for {key} missing from derivation doc"


def _validate_step17_payload(out: dict[str, Any], raw_bytes: bytes) -> None:
    assert b"\r\n" not in raw_bytes, "step17_continuum_results.json must use LF-only line endings"
    assert out["gate_passed"] is True, f"Step 17 gate_passed is False: {out.get('gate_checks')}"
    assert out["all_gate36_passed"] is True, f"Step 17 all_gate36_passed is False: {out.get('gate_checks')}"
    assert out["k_free_parameters"] == 0, "k_free_parameters must be 0"
    assert float(out["g_bare"]) == 0.0, "g_bare must be 0.0"
    assert int(out["gate_number"]) == 36
    assert int(out["suite_number"]) == 59
    assert str(out["version"]) == "4.0.0"
    assert str(out["theory_framework"]) == "CUFD"

    for k, flag in out["principles_and_exactness_guarantees"].items():
        assert flag is True, f"Principle flag {k} is False"
    for k, flag in out["sector_gate_flags"].items():
        assert flag is True, f"Sector gate flag {k} is False"
    for k, flag in out["gate_checks"].items():
        assert flag is True, f"Gate check {k} is False"

    # Fine-grid physics & zero-knob assertions
    fine = out["continuum_fine_grid_results"]
    assert float(fine["c_d_contact"]) == 0.0 and float(fine["c_e_contact"]) == 0.0, "c_D, c_E must be 0.0"
    assert float(fine["max_wep_rel_err"]) < 1.0e-13, f"WEP err too large: {fine['max_wep_rel_err']}"
    assert float(fine["max_layer0_inversion_err"]) < 1.0e-8, f"L0 err too large: {fine['max_layer0_inversion_err']}"
    assert float(fine["max_anchor_continuity_err"]) < 1.0e-9, f"Anchor err too large: {fine['max_anchor_continuity_err']}"

    s1 = out["sector1_chiral_svm_faddeev"]
    assert s1["uses_ucom_in_fewbody"] is False, "uses_ucom_in_fewbody must be False"
    assert [g["grid_level"] for g in s1["faddeev_18ch_grids"]] == ["coarse", "medium", "fine"]
    for nuc_k, nuc_d in s1["svm_nuclei"].items():
        assert [t["grid_level"] for t in nuc_d["tiers"]] == ["coarse", "medium", "fine"], f"Bad 3-tier in SVM {nuc_k}"
        assert nuc_d["variational_monotonicity_ok"] is True, f"Non-monotonic SVM {nuc_k}"

    s2 = out["sector2_aqcm_amd_256_12c_16o"]
    for nuc_k in ("12C", "16O"):
        assert list(s2[nuc_k]["grids"].keys()) == ["coarse", "medium", "fine"], f"Bad 3-tier in Sector 2 {nuc_k}"

    s3 = out["sector3_microscopic_bbn"]
    assert [g["grid_level"] for g in s3["grids"]] == ["coarse", "medium", "fine"]

    # Baseline comparison must not carry _obs / _pred keys
    for k in out["baseline_comparison"]:
        assert not (k.endswith("_obs") or k.endswith("_pred")), f"Invalid suffix key in baseline_comparison: {k}"

    # Causal ledger F100-F106 check (schema + DAG layer order + Rule 5 anti-numerology)
    entries = out["causal_ledger_entries"]
    assert len(entries) == 7, f"Expected 7 F100-F106 ledger entries, got {len(entries)}"
    expected_ids = [
        "F100_S17_KBW97_CHIRAL_2PI_OPE",
        "F101_S17_SVM_A2_TO_A4_FADDEEV",
        "F102_S17_SVM_A6_TO_A8_PSHELL",
        "F103_S17_AQCM_AMD_256_12C_16O",
        "F104_S17_MICROSCOPIC_BBN_RATES",
        "F105_S17_RADAU_BBN_STEPS5_TO_17",
        "F106_S17_ZERO_G_WEP_LAYER0",
    ]
    assert [e["id"] for e in entries] == expected_ids
    req_keys = {"id", "layer_num", "layer", "depends_on", "symbol", "value", "cause", "double_count_check", "status", "source_module", "gate"}
    layer_map: dict[str, int] = {}
    if CAUSAL_GRAPH_PATH.exists():
        cg = json.loads(CAUSAL_GRAPH_PATH.read_text(encoding="utf-8"))
        for fn in cg.get("nodes", cg.get("factors", [])):
            layer_map[str(fn["id"])] = int(fn["layer_num"])
    for e in entries:
        layer_map[str(e["id"])] = int(e["layer_num"])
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
    for e in entries:
        assert req_keys.issubset(e.keys()), f"Missing keys in {e['id']}"
        cause_txt = str(e["cause"]).strip()
        dc_txt = str(e["double_count_check"]).strip()
        assert cause_txt and dc_txt, f"Empty provenance in {e['id']}"
        comb = (cause_txt + " " + dc_txt).lower()
        for phr in forbidden_phrases:
            if phr in comb:
                assert (f"zero {phr}" in comb) or (f"no {phr}" in comb), f"Rule 5 forbidden phrase {phr!r} in {e['id']}"
        cur_layer = int(e["layer_num"])
        for dep in e["depends_on"]:
            assert dep in layer_map, f"Unknown DAG dependency {dep!r} in {e['id']}"
            assert layer_map[dep] <= cur_layer, f"DAG layer violation: {dep} (L{layer_map[dep]}) -> {e['id']} (L{cur_layer})"

    # Observable inventory check
    obs_inv = out["observable_inventory_entries"]
    assert len(obs_inv) >= 20, "Expected full observable_inventory_entries list"
    for item in obs_inv:
        assert {"name", "pred", "obs", "unit", "source", "rel_err_pct"}.issubset(item.keys())

    # All 36 fig29 _plot_arrays keys & lengths
    pa = out["_plot_arrays"]
    assert set(EXPECTED_FIG29_KEYS.keys()).issubset(pa.keys()), (
        f"Missing fig29 _plot_arrays keys: {sorted(set(EXPECTED_FIG29_KEYS.keys()) - set(pa.keys()))}"
    )
    assert pa["fig29_grid_labels"] == ["coarse", "medium", "fine"]
    for pk, exp_len in EXPECTED_FIG29_KEYS.items():
        if exp_len is not None:
            assert len(pa[pk]) == exp_len, f"Unexpected length for {pk}: {len(pa[pk])} != {exp_len}"

    # Provenance, solver_module_sha256, archive_sha256, and deterministic_physics_payload_sha256
    prov = out["data_provenance_sha256"]
    assert prov["all_sha256_verified"] is True
    assert int(prov["n_frozen_archives_verified"]) == 23
    assert prov["frozen_upstream_archives_sha256"] == FROZEN_ARCHIVES_SHA256
    expected_solver_sha = hashlib.sha256(STEP17_MOD_PATH.read_bytes()).hexdigest()
    assert prov.get("solver_module_sha256") == expected_solver_sha, (
        f"Step 17 solver_module_sha256 mismatch: {prov.get('solver_module_sha256')} != {expected_solver_sha}"
    )
    disk_sha = hashlib.sha256(raw_bytes).hexdigest()
    if "archive_sha256" in out:
        assert out["archive_sha256"] == disk_sha
    def _strip_volatile_keys(obj: Any, volatile_keys: set[str] | frozenset[str]) -> Any:
        if isinstance(obj, dict):
            return {k: _strip_volatile_keys(v, volatile_keys) for k, v in obj.items() if k not in volatile_keys}
        if isinstance(obj, (list, tuple)):
            return [_strip_volatile_keys(v, volatile_keys) for v in obj]
        return obj

    volatile = {"elapsed_runtime_s", "runtime_seconds", "sector_runtimes_s", "data_provenance_sha256", "archive_sha256"}
    clean = _strip_volatile_keys(out, volatile)
    expected_det_sha = hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert prov.get("deterministic_physics_payload_sha256") == expected_det_sha, (
        f"deterministic_physics_payload_sha256 mismatch: {prov.get('deterministic_physics_payload_sha256')} != {expected_det_sha}"
    )


def main(recompute: bool = False) -> None:
    t0 = time.perf_counter()
    frozen_tuple, doc_constants, solver_src, solver_tree = _load_step17_module_metadata()
    _check_frozen_archives(frozen_tuple)
    _audit_ast_source(STEP17_MOD_PATH, is_solver=True, src=solver_src, tree=solver_tree)
    _audit_ast_source(Path(__file__).resolve(), is_solver=False)
    _check_doc_sync(doc_constants, require_populated=(not recompute))

    if recompute:
        from cufd.benchmarks.cufd_step17_chiral_svm_aqcm_amd_bbn import run_cufd_step17_suite
        from cufd.benchmarks.diagrammatic_selection_rules import verify_diagrammatic_selection_rules_and_consolidation
        from verify_cufd_steps1_to_16 import main as verify_steps1_to_16_main

        saved_argv = list(sys.argv)
        try:
            sys.argv = [saved_argv[0]]
            verify_steps1_to_16_main()
        finally:
            sys.argv = saved_argv
        diag = verify_diagrammatic_selection_rules_and_consolidation()
        assert diag.get("all_gate19_passed", diag.get("passed", True)), f"Gate 19 diagrammatic check failed: {diag}"
        out = run_cufd_step17_suite(use_cache=False, recompute=True, include_plot_arrays=True)
        raw_bytes = CACHE_PATH.read_bytes()
        _validate_step17_payload(out, raw_bytes)
        out_cached = run_cufd_step17_suite(use_cache=True, recompute=False, include_plot_arrays=True)
        _validate_step17_payload(out_cached, raw_bytes)
        assert (
            out["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
            == out_cached["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
        ), "Deterministic SHA-256 mismatch between recompute and cached load"
        archive_sha = out["archive_sha256"]
    else:
        if not CACHE_PATH.exists():
            raise FileNotFoundError(f"Cached Step 17 archive missing: {CACHE_PATH} (run with --recompute first)")
        raw_bytes = CACHE_PATH.read_bytes()
        out = json.loads(raw_bytes.decode("utf-8"))
        archive_sha = hashlib.sha256(raw_bytes).hexdigest()
        _validate_step17_payload(out, raw_bytes)

    dt = time.perf_counter() - t0
    if not recompute:
        assert dt < 0.5, f"Cached verification exceeded 0.5 s total CLI budget: {dt:.3f} s"

    print(
        f"[verify_cufd_steps1_to_17] PASSED (Gate 36 / Suite [59], recompute={recompute}, "
        f"{dt * 1000.0:.1f} ms, archive_sha256={archive_sha[:12]}...)"
    )


if __name__ == "__main__":
    main(recompute=("--recompute" in sys.argv[1:]))
