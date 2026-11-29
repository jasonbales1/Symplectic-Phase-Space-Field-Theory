#!/usr/bin/env python3
"""
Standalone Referee Gate 39 Verifier (Suite [62], v4.0.0)
=======================================================
Verifies `cufd/benchmarks/kilonova_64grp_cqrpa_henyey_kaon_closure.py`, its
frozen submodules (`_r51_cqrpa_pvc_trk.py`, `_r52_kilonova_64grp_cocoon.py`,
`_r53_henyey_kaon_closure.py`), its deterministic LF JSON archive
`kilonova_64grp_cqrpa_henyey_kaon_continuum_results.json`, and its mathematical
derivation document `spsft_kilonova_64grp_cqrpa_henyey_kaon_derivation.md`.

Usage:
    python -B verify_kilonova_64grp_cqrpa_henyey_kaon.py
    python -B verify_kilonova_64grp_cqrpa_henyey_kaon.py --recompute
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
SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "kilonova_64grp_cqrpa_henyey_kaon_closure.py"
SUBMODULE_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "cufd" / "benchmarks" / "_r51_cqrpa_pvc_trk.py",
    REPO_ROOT / "cufd" / "benchmarks" / "_r52_kilonova_64grp_cocoon.py",
    REPO_ROOT / "cufd" / "benchmarks" / "_r53_henyey_kaon_closure.py",
)
DOC_PATH = REPO_ROOT / "spsft_kilonova_64grp_cqrpa_henyey_kaon_derivation.md"
ARCHIVE_PATH = REPO_ROOT / "kilonova_64grp_cqrpa_henyey_kaon_continuum_results.json"
CAUSAL_GRAPH_PATH = REPO_ROOT / "output" / "causal_dependency_graph.json"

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


def _audit_single_module(
    mod_path: Path,
    doc_txt: str | None,
    seen_const_keys: set[str],
    is_orchestrator: bool,
) -> int:
    """Enforces Zero-G, k=0, Gate 11, Gate 19, constant uniqueness, and doc-sync on one module."""
    if not mod_path.is_file():
        raise AssertionError(f"Missing Track 5 module: {mod_path}")

    src = mod_path.read_text(encoding="utf-8")
    src_lower = src.lower()
    tree = ast.parse(src, filename=str(mod_path))

    forbidden_substrings = (
        "curve_" + "fit",
        "least_" + "squares",
        "poly" + "fit",
        "sk" + "learn",
        "checkpoint8",
        "6.67430e-11",
        "6.67430e-8",
        "m_nucleon_" + "anchor",
    )
    for bad in forbidden_substrings:
        if bad in src_lower:
            raise AssertionError(f"Forbidden token {bad!r} in {mod_path.name}")

    du_tok = "delta_" + "u"
    forbidden_identifiers = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "g_cgs",
        du_tok,
        du_tok + "_val",
        du_tok + "_op",
        "delta_shift_u",
        "delta_shift_up_quark",
    }
    cb_cd_cu = {"c_b", "c_d", "c_u"}

    if is_orchestrator:
        # Orchestrator top-level must ONLY import stdlib + cufd.theory (for < 0.5 s cached load):
        allowed_top_modules = {
            "__future__", "hashlib", "json", "math", "time", "pathlib", "typing", "cufd.theory"
        }
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name not in allowed_top_modules:
                        raise AssertionError(
                            f"Forbidden top-level import {alias.name!r} in {mod_path.name}"
                        )
            elif isinstance(stmt, ast.ImportFrom):
                mod_name = stmt.module or ""
                if mod_name not in allowed_top_modules:
                    raise AssertionError(
                        f"Forbidden top-level from-import {mod_name!r} in {mod_path.name}"
                    )

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()
    kappa_used_in_pure: set[str] = set()
    const_count = 0
    has_doc_registry = False

    pred_tokens = ("_pred", "_derived", "_cufd")
    obs_tokens = ("_obs", "_pdg", "_codata", "_planck_obs", "_ame2020", "_sm_")
    diag_tokens = ("err", "pull", "diff", "res", "chi2", "ratio", "vs", "dev", "tol", "rms", "bic", "aic")
    trivial_obs_floats = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0}

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                raise AssertionError(f"Dead `if False` branch in {mod_path.name}:{node.lineno}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id == "DOCUMENTED_PHYSICS_CONSTANTS":
                    has_doc_registry = True
                    val_node = node.value
                    assert isinstance(val_node, ast.Dict), (
                        f"DOCUMENTED_PHYSICS_CONSTANTS in {mod_path.name} must be a dict literal"
                    )
                    for k_node, v_node in zip(val_node.keys, val_node.values):
                        assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)
                        assert isinstance(v_node, ast.Dict)
                        ek = {
                            kn.value: vn
                            for kn, vn in zip(v_node.keys, v_node.values)
                            if isinstance(kn, ast.Constant) and isinstance(kn.value, str)
                        }
                        assert {"symbol", "value", "provenance"}.issubset(ek.keys())
                        assert isinstance(ek["symbol"], ast.Constant) and isinstance(ek["symbol"].value, str)
                        sym_val = ek["symbol"].value
                        assert len(sym_val.strip()) > 0
                        assert k_node.value not in seen_const_keys, (
                            f"Duplicate DOCUMENTED_PHYSICS_CONSTANTS key {k_node.value!r} in {mod_path.name}"
                        )
                        seen_const_keys.add(k_node.value)
                        const_count += 1
                        if doc_txt is not None:
                            assert k_node.value in doc_txt, (
                                f"Key {k_node.value!r} from {mod_path.name} missing from {DOC_PATH.name}"
                            )
                            assert sym_val in doc_txt, (
                                f"Symbol {sym_val!r} from {mod_path.name} missing from {DOC_PATH.name}"
                            )
        elif isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in ("curve_fit", "least_squares", "polyfit", "sklearn")):
                    raise AssertionError(f"Gate 11 forbidden import in {mod_path.name}: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if any(tok in alias.name or tok in node.module for tok in ("curve_fit", "least_squares", "polyfit", "sklearn")):
                    raise AssertionError(f"Gate 11 forbidden import in {mod_path.name}: {node.module}.{alias.name}")
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
            if node.id.lower() in forbidden_identifiers:
                raise AssertionError(f"Forbidden identifier {node.id!r} in {mod_path.name}:{node.lineno}")
        elif isinstance(node, ast.Attribute):
            if node.attr.lower() in forbidden_identifiers:
                raise AssertionError(f"Forbidden attribute {node.attr!r} in {mod_path.name}:{node.lineno}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            arg_names = {a.arg for a in all_args}
            if len(arg_names & cb_cd_cu) >= 2:
                raise AssertionError(
                    f"Gate 19 multi-arg violation in {mod_path.name}::{node.name}: {arg_names & cb_cd_cu}"
                )

            if is_orchestrator and node.name == "_solve_track5_wep_and_layer0_inversions":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
                        kappa_used_in_pure.add(sub.id)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        if ".csv" in sub.value.lower() or ".fits" in sub.value.lower():
                            raise AssertionError(f"Forbidden data filename {sub.value!r} in {node.name}")

            # Gate 11 obs -> pred leakage & 120-line duplicate float audit:
            obs_float_lines: list[tuple[float, int]] = []
            pred_assigns: list[tuple[ast.Assign, int]] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and sub.value is not None:
                    sub_lhs = [
                        t.id.lower()
                        for target in sub.targets
                        for t in ast.walk(target)
                        if isinstance(t, ast.Name)
                    ]
                    pure_pred_sub = [
                        nm for nm in sub_lhs
                        if any(pt in nm for pt in pred_tokens) and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_pred_sub:
                        rhs_names = [t.id.lower() for t in ast.walk(sub.value) if isinstance(t, ast.Name)]
                        for rname in rhs_names:
                            if any(ot in rname for ot in obs_tokens) and "n_observables" not in rname:
                                raise AssertionError(
                                    f"Gate 11 obs->pred leakage '{rname}' in {mod_path.name}::{node.name}:{sub.lineno}"
                                )
                        pred_assigns.append((sub, int(getattr(sub, "lineno", 0))))
                    pure_obs_sub = [
                        nm for nm in sub_lhs
                        if any(ot in nm for ot in obs_tokens)
                        and "n_observables" not in nm
                        and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_obs_sub:
                        for cnode in ast.walk(sub.value):
                            if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                                fval = float(cnode.value)
                                if not fval.is_integer() and abs(fval) not in trivial_obs_floats:
                                    obs_float_lines.append((fval, int(getattr(sub, "lineno", 0))))
            for p_sub, p_line in pred_assigns:
                for cnode in ast.walk(p_sub.value):
                    if isinstance(cnode, ast.Constant) and isinstance(cnode.value, float):
                        pval = float(cnode.value)
                        if any(abs(pval - oval) == 0.0 and abs(p_line - o_line) <= 120 for oval, o_line in obs_float_lines):
                            raise AssertionError(
                                f"Gate 11 duplicate float leakage {pval} in {mod_path.name}::{node.name}:{p_line}"
                            )

    assert has_doc_registry, f"Missing DOCUMENTED_PHYSICS_CONSTANTS in {mod_path.name}"
    for req_sym in ("KAPPA_UNC_SI", "uncertainty_radius_m"):
        assert req_sym in imported_theory_names and req_sym in used_names, (
            f"Missing cufd.theory import/use of {req_sym} in {mod_path.name}"
        )
        if is_orchestrator:
            assert req_sym in kappa_used_in_pure, f"{req_sym} not used inside pure closure function"
    return const_count


def _run_ast_and_doc_audit(require_doc: bool = True) -> int:
    if require_doc:
        if not DOC_PATH.is_file():
            raise AssertionError(f"Missing derivation doc: {DOC_PATH}")
        doc_size = DOC_PATH.stat().st_size
        if doc_size <= 10000:
            raise AssertionError(f"Derivation doc too small ({doc_size} <= 10000 bytes): {DOC_PATH}")
        doc_txt: str | None = DOC_PATH.read_text(encoding="utf-8")
    else:
        doc_txt = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.is_file() else None

    seen_keys: set[str] = set()
    total_consts = _audit_single_module(SOLVER_PATH, doc_txt, seen_keys, is_orchestrator=True)
    for sub_path in SUBMODULE_PATHS:
        total_consts += _audit_single_module(sub_path, doc_txt, seen_keys, is_orchestrator=False)
    assert total_consts >= 168, f"Expected >= 168 Track 5 constants, got {total_consts}"
    return total_consts


def _verify_frozen_archives() -> None:
    for fname, expected_sha in FROZEN_ARCHIVE_SHA256.items():
        fpath = REPO_ROOT / fname
        if not fpath.is_file():
            raise AssertionError(f"Frozen archive missing: {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_sha:
            raise AssertionError(f"Frozen archive modified ({fname}): expected {expected_sha}, got {actual}")


def _verify_causal_dag(ledger: list[dict[str, Any]]) -> None:
    assert len(ledger) == 7, f"Expected 7 causal entries F119-F125, got {len(ledger)}"
    forbidden_phrases = (
        "empirical fit", "curve fit", "hand-tuned", "numerological fit",
        "arbitrary constant", "fudge factor", "post-hoc fit", "guessed parameter",
    )

    graph_layers: dict[str, int] = {}
    if CAUSAL_GRAPH_PATH.is_file():
        g_raw = json.loads(CAUSAL_GRAPH_PATH.read_text(encoding="utf-8"))
        nodes = g_raw.get("nodes", [])
        if isinstance(nodes, dict):
            for k, v in nodes.items():
                graph_layers[str(k)] = int(v["layer_num"])
        elif isinstance(nodes, list):
            for v in nodes:
                if isinstance(v, dict) and "id" in v and "layer_num" in v:
                    graph_layers[str(v["id"])] = int(v["layer_num"])

    local_layers: dict[str, int] = {}
    for idx, entry in enumerate(ledger, start=119):
        eid = str(entry.get("id", ""))
        assert eid.startswith(f"F{idx}_"), f"Bad causal id: {eid}"
        for rk in REQUIRED_CAUSAL_KEYS:
            assert rk in entry, f"Missing required causal key {rk!r} in {eid}"
        lnum = int(entry["layer_num"])
        if idx < 125:
            assert lnum == 6, f"Expected layer_num=6 for {eid}, got {lnum}"
        else:
            assert lnum == 7, f"Expected layer_num=7 for {eid}, got {lnum}"
        assert len(str(entry["cause"]).strip()) > 0
        assert len(str(entry["double_count_check"]).strip()) > 0
        comb = (str(entry["cause"]) + " " + str(entry["double_count_check"])).lower()
        for ph in forbidden_phrases:
            if ph in comb:
                assert f"zero {ph}" in comb or f"no {ph}" in comb, f"Forbidden phrase {ph!r} in {eid}"
        local_layers[eid] = lnum

    all_layers = {**graph_layers, **local_layers}
    local_deps: dict[str, list[str]] = {}
    for entry in ledger:
        eid = str(entry["id"])
        deps = [str(d) for d in entry["depends_on"]]
        local_deps[eid] = deps
        for d in deps:
            if all_layers:
                assert d in all_layers, f"Unknown causal dependency {d!r} in {eid}"
                assert all_layers[d] <= all_layers[eid], (
                    f"Causal layer inversion {d} (L{all_layers[d]}) -> {eid} (L{all_layers[eid]})"
                )

    # Check acyclicity within Track 5 subgraph:
    state: dict[str, int] = {}

    def _dfs(nid: str) -> None:
        st = state.get(nid, 0)
        if st == 1:
            raise AssertionError(f"Cycle detected in causal ledger at {nid}")
        if st == 2:
            return
        state[nid] = 1
        for dep in local_deps.get(nid, ()):
            if dep in local_deps:
                _dfs(dep)
        state[nid] = 2

    for eid in local_deps:
        _dfs(eid)


def _assert_no_volatile_keys(obj: Any, path: str = "root") -> None:
    from cufd.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure import (
        _VOLATILE_TIMING_AND_HASH_KEYS,
    )

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _VOLATILE_TIMING_AND_HASH_KEYS:
                raise AssertionError(f"Volatile key {k!r} survived canonical stripping at {path}.{k}")
            _assert_no_volatile_keys(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_volatile_keys(v, f"{path}[{idx}]")


def _verify_payload_contract(res: dict[str, Any]) -> None:
    from cufd.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure import (
        _canonical_payload_sha256,
        _strip_volatile_timing_and_hash_keys,
    )

    assert res.get("suite") == "kilonova_64grp_cqrpa_henyey_kaon_closure"
    assert res.get("suite_number") == 62 and res.get("gate_number") == 39
    assert res.get("version") == "4.0.0"
    assert res.get("theory_framework") == "CUFD"
    assert res.get("k_free_parameters") == 0 and res.get("g_bare") == 0.0
    assert res.get("gate_passed") is True and res.get("all_gate39_passed") is True
    assert all(bool(v) for v in res.get("sector_gate_flags", {}).values())
    assert all(bool(v) for v in res.get("principles_and_exactness_guarantees", {}).values())

    det_sha_expected = _canonical_payload_sha256(res)
    stripped_tree = _strip_volatile_timing_and_hash_keys(res)
    _assert_no_volatile_keys(stripped_tree)

    # Perturb nested wall-clock timing & hash fields and prove _canonical_payload_sha256 invariance:
    assert "wall_time_s" in res["r51_cqrpa"]
    assert "wall_time_s" in res["r52_kilonova"]
    assert "wall_pde_s" in res["r52_kilonova"]["grids"]["fine_grid_diagnostics"]
    assert "wall_raytrace_s" in res["r52_kilonova"]["grids"]["fine_grid_diagnostics"]
    assert "wall_time_s" in res["r53_henyey_kaon"]

    perturbed = dict(res)
    perturbed["elapsed_runtime_s"] = 999999.123
    perturbed["data_provenance_sha256"] = {"deterministic_physics_payload_sha256": "0" * 64}
    perturbed["r51_cqrpa"] = {**res["r51_cqrpa"], "wall_time_s": 111111.1}
    r52_grids = dict(res["r52_kilonova"]["grids"])
    r52_grids["fine_grid_diagnostics"] = {
        **r52_grids["fine_grid_diagnostics"],
        "wall_pde_s": 222.2,
        "wall_raytrace_s": 333.3,
    }
    r52_grids["per_grid"] = [
        {**g, "wall_pde_s": 444.4 + i, "wall_raytrace_s": 555.5 + i}
        for i, g in enumerate(r52_grids["per_grid"])
    ]
    perturbed["r52_kilonova"] = {**res["r52_kilonova"], "wall_time_s": 666666.6, "grids": r52_grids}
    perturbed["r53_henyey_kaon"] = {**res["r53_henyey_kaon"], "wall_time_s": 777777.7}
    assert _canonical_payload_sha256(perturbed) == det_sha_expected, (
        "_canonical_payload_sha256 failed invariance under nested timing perturbations"
    )

    prov = res.get("data_provenance_sha256", {})
    assert prov.get("deterministic_physics_payload_sha256") == det_sha_expected, "Deterministic SHA-256 mismatch"
    assert prov.get("all_sha256_verified") is True
    assert ARCHIVE_PATH.is_file(), f"Missing output archive: {ARCHIVE_PATH}"
    raw_bytes = ARCHIVE_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, f"{ARCHIVE_PATH.name} must use LF line endings (no CRLF)"
    disk_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert res.get("archive_sha256") == disk_sha, "Archive SHA-256 mismatch"

    # R5.1 checks:
    r51 = res["r51_cqrpa"]
    assert r51["gate_passed"] is True
    assert "observable_inventory" not in r51 and "plot_arrays" not in r51
    assert set(r51["nuclei"].keys()) == {"16O", "40Ca", "48Ca", "90Zr", "120Sn", "132Sn", "208Pb"}
    assert r51["nested_limit_and_sum_rule_checks"]["max_zero_g_wep_rel_err"] < 1.0e-8

    # R5.2 checks:
    r52 = res["r52_kilonova"]
    assert r52["gate_passed"] is True
    assert "observable_inventory" not in r52 and "plot_arrays" not in r52
    assert r52["villar_photometry_comparison"]["n_villar2017_allfilter_0p4_to_15p3d"] == 511
    assert r52["villar_photometry_comparison"]["n_villar2017_15band_0p4_to_15d"] == 482
    assert r52["watson_sr_ii_comparison"]["delta_ew_srii_minus_nosrii_A"] > 0.0

    # R5.3 checks:
    r53 = res["r53_henyey_kaon"]
    assert r53["gate_passed"] is True
    assert "observable_inventory" not in r53 and "plot_arrays" not in r53
    assert r53["solar_henyey_ode"]["zero_g_equiv_rel_err"] < 1.0e-13
    assert r53["kaonic_hydrogen_numerov"]["c_wt_sym_err"] < 1.0e-13
    assert r53["nnlo_kaon_rg"]["dop853_cross_check"]["max_rel_diff"] < 1.0e-10
    assert r53["nnlo_kaon_rg"]["koto_bound_satisfied"] is True

    # Zero-G WEP & Layer-0 checks:
    wep = res["zero_g_wep"]
    assert wep["max_wep_rel_err"] < 1.0e-13
    assert wep["mass_span_orders_of_magnitude"] > 55.0
    invs = res["layer0_inversions"]
    assert len(invs) >= 7 and res["max_layer0_inv_err"] < 1.0e-11

    # Causal ledger F119-F125:
    _verify_causal_dag(res.get("causal_ledger_entries", []))

    # Observable inventory Case-A checks:
    obs_entries = res.get("observable_inventory_entries", [])
    assert len(obs_entries) == 25, f"Expected 25 normalized Case-A entries, got {len(obs_entries)}"
    for entry in obs_entries:
        for req_k in ("name", "pred", "obs", "err_pct", "rel_err_pct", "unit", "source"):
            assert req_k in entry, f"Missing {req_k!r} in observable_inventory_entries: {entry}"
        assert isinstance(entry["pred"], (int, float)) and math.isfinite(float(entry["pred"]))
        assert isinstance(entry["obs"], (int, float)) and math.isfinite(float(entry["obs"]))
        assert isinstance(entry["err_pct"], (int, float)) and math.isfinite(float(entry["err_pct"]))

    # _plot_arrays completeness for fig32:
    pa = res.get("_plot_arrays", {})
    assert "r51_cqrpa" in pa and "S_E1" in pa["r51_cqrpa"] and "E_grid_MeV" in pa["r51_cqrpa"]
    assert "r52_kilonova" in pa and "sr_ii_pcygni_profile" in pa["r52_kilonova"] and "mags_25deg_full" in pa["r52_kilonova"]
    r53_pa = pa.get("r53_henyey_kaon", {})
    for subk in ("solar_henyey_ode", "kaonic_hydrogen_numerov", "nnlo_kaon_rg"):
        assert subk in r53_pa and len(r53_pa[subk]) > 0, f"Missing r53 plot array {subk!r}"
    wep_pa = pa.get("wep_and_inversions", {})
    for wk in ("wep_labels", "wep_rel_errs", "inv_ids", "inv_rel_errs"):
        assert wk in wep_pa and len(wep_pa[wk]) > 0, f"Missing wep plot array {wk!r}"

    # Live KAPPA_UNC_SI / uncertainty_radius_m identity check:
    from cufd.theory import C_LIGHT, KAPPA_UNC_SI, L_UV_PLANCK_M, M_SUN, M_UV_PLANCK_KG, uncertainty_radius_m
    kappa_exp = L_UV_PLANCK_M / (M_UV_PLANCK_KG * (C_LIGHT ** 2))
    assert abs(KAPPA_UNC_SI - kappa_exp) / kappa_exp < 1.0e-15
    m_probe = 2.73 * M_SUN
    r_probe = float(uncertainty_radius_m(m_probe))
    assert abs(r_probe - KAPPA_UNC_SI * m_probe * (C_LIGHT ** 2)) / r_probe < 1.0e-15


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Suite [62] / Referee Gate 39 (v4.0.0)")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute full R5.1 + R5.2 + R5.3 3-grid Track 5 solvers and write LF JSON archive",
    )
    args = parser.parse_args()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    n_consts = _run_ast_and_doc_audit(require_doc=not args.recompute)
    _verify_frozen_archives()

    from cufd.benchmarks.kilonova_64grp_cqrpa_henyey_kaon_closure import (
        run_kilonova_64grp_cqrpa_henyey_kaon_suite,
    )

    prev_det_sha = None
    if args.recompute and ARCHIVE_PATH.is_file():
        prev_arch = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
        prev_det_sha = prev_arch.get("data_provenance_sha256", {}).get(
            "deterministic_physics_payload_sha256"
        )

    if not args.recompute:
        assert ARCHIVE_PATH.is_file(), f"Missing cached archive (run --recompute first): {ARCHIVE_PATH}"
        assert b"\r\n" not in ARCHIVE_PATH.read_bytes(), f"{ARCHIVE_PATH.name} must have LF endings"

    t0_call = time.perf_counter()
    res = run_kilonova_64grp_cqrpa_henyey_kaon_suite(
        use_cache=not args.recompute,
        recompute=args.recompute,
        include_plot_arrays=True,
    )
    elapsed_call = time.perf_counter() - t0_call

    if args.recompute and prev_det_sha:
        new_det_sha = res["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
        assert new_det_sha == prev_det_sha, f"Deterministic recompute mismatch: {prev_det_sha} != {new_det_sha}"

    _verify_payload_contract(res)
    if not args.recompute:
        live_dt = float(res.get("live_cache_verification_elapsed_s", elapsed_call))
        assert elapsed_call < 0.50, f"Cached suite call too slow: {elapsed_call:.4f}s >= 0.50s"
        assert live_dt < 0.50, f"live_cache_verification_elapsed_s too slow: {live_dt:.4f}s >= 0.50s"

    pb = res["r51_cqrpa"]["nuclei"]["208Pb"]
    vil = res["r52_kilonova"]["villar_photometry_comparison"]
    wat = res["r52_kilonova"]["watson_sr_ii_comparison"]
    kp = res["r53_henyey_kaon"]["kaonic_hydrogen_numerov"]["grids"]["fine"]
    krg = res["r53_henyey_kaon"]["nnlo_kaon_rg"]
    print(
        f"[Gate 39 / Suite 62 PASS] mode={'recompute' if args.recompute else 'cached'} "
        f"call_dt={elapsed_call:.4f}s consts={n_consts} obs={len(res['observable_inventory_entries'])} "
        f"det_sha={res['data_provenance_sha256']['deterministic_physics_payload_sha256'][:16]}... "
        f"| 208Pb_aD={pb['alpha_D_fm3']:.3f}fm^3 "
        f"| KN_511RMS={vil['villar_511pt_allfilter_rms_mag']:.3f}mag, SrII={wat['trough_wavelength_A']:.1f}A "
        f"| Kp_dE={kp['delta_e_1s_ev']:.1f}eV, epsK={krg['epsilon_k_e3']:.3f}e-3 "
        f"| WEP={res['zero_g_wep']['max_wep_rel_err']:.2e}, L0_inv={res['max_layer0_inv_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
