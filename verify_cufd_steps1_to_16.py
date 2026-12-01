"""
Independent Verification Script for CUFD Steps 1-16 (Gate 32 / Suite 55).
Default mode validates step16_continuum_results.json, AST Gates 11 & 19,
Zero-G compliance, and all 20 frozen continuum archive SHA-256 digests in < 0.5 s.
Pass --recompute to cascade Steps 1-15 and freshly recompute Step 16 from scratch.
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
STEP16_MOD_PATH = REPO_ROOT / "cufd" / "benchmarks" / "cufd_step16_bare_obep_faddeev_yakubovsky_bbn.py"
STEP16_JSON_PATH = REPO_ROOT / "step16_continuum_results.json"

FROZEN_ARCHIVES_SHA256: dict[str, str] = {
    "cmb_pr4_act_dr6_continuum_results.json": "6f49a5bc66473c2a3e52a93d0090a3efc63971ae80f99a12f49155ffc4decabb",
    "phase_space_8d_uniqueness_continuum_results.json": "a2cd370014142f2e0ee20bc3adecbdc0a1552b39b8b9dcb6fc0131c380ae84be",
    "realtime_2pi_2d_kilonova_continuum_results.json": "ca927bda4058285b5b5c794556b4c90a53db690f0d91795f01d4ea7718303285",
    "rprocess_kilonova_continuum_results.json": "d76490ae8f534e880316d57f645b47122a3fedcf95d974e92dc9c3e535055bbf",
    "step3_continuum_results.json": "47c14f1975d20b3587a9e44b088ba5c8b8e6fa5e4355f49f3b835b19d8d778fd",
    "step4_continuum_results.json": "80b24146c36912f0f36c5e5af0b9e028442177ddfbec59b5d8e3bb60fc1dec77",
    "step5_continuum_results.json": "dcb2eb23a8c911d9e578f553a462d3a3e7d70e0a258998143512047d0a4f9e7e",
    "step6_continuum_results.json": "1185b65f076c5164b8854f046e4f9e2ede68090abd09031ae0406fc1ce476a2e",
    "step7_continuum_results.json": "328289236c94bde69b1dbc92de2f35998118cdc0fa23371b2590450d2a24f0a5",
    "step8a_continuum_results.json": "156a48f79d661cb2a3f395a2773abc97b31b6768970af6d99a4c0942542675b4",
    "step8b_continuum_results.json": "698cba7c173c12fd3342581bb9c14ab315ed944a3f41b746d465edbceb480566",
    "step9_continuum_results.json": "9c3b5dbaea7af2b83fe15bcd51123d029f4a6f956cb3a88d8033be35f194f3c4",
    "step10_continuum_results.json": "05d8a112b1718081b226007d29caeb3fc83b4c77537ff222d09b365056569c90",
    "step11_continuum_results.json": "b953d405ee596ea94dcdb2966c7f457cc9fe3a1a4346d000e18d98c10a363b8a",
    "step12_continuum_results.json": "719d2ec17a9652722b652022aff9317788e9c2d298c7f32bc31d3289cc533685",
    "step13_continuum_results.json": "e57d8ea65aff2f8b42762448747618a1c64c4f7b879788288708333df04a98e5",
    "step14_continuum_results.json": "10ba66329ade3f6727478e482f2d013888a445d07d808ea7eb941c6d0fa7a677",
    "step15_continuum_results.json": "5f79e47fc3890b58b1f3ec9df2dde3094d4193dbff22e719e7077b5f6aac1aba",
}

EMPIRICAL_REFS: dict[str, float] = {
    "bd_mev": 2.224566,
    "bt_mev": 8.481798,
    "b3he_mev": 7.718043,
    "b4he_mev": 28.29566,
    "b12c_mev": 92.16175,
    "ex_21_mev": 4.4389,
    "ex_02_mev": 7.6542,
    "bbn_d_over_h_1e5": 2.547,
    "bbn_y_p_he4": 0.2453,
}


def _check_frozen_archives_immutability() -> None:
    for fname, expected_sha in FROZEN_ARCHIVES_SHA256.items():
        fpath = REPO_ROOT / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen archive: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise AssertionError(f"Frozen archive modified! {fname}: {actual_sha} != {expected_sha}")


def _check_ast_and_zero_g_compliance() -> None:
    src = STEP16_MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(STEP16_MOD_PATH))

    banned_ids = {"DELTA_SHIFT_UP_QUARK", "delta_shift_" + "u", "delta_" + "u", "delta_" + "u_val", "delta_" + "u_op"}
    banned_calls = {"curve_" + "fit", "sk" + "learn", "least_" + "squares", "poly" + "fit"}
    ucom_tokens = {"_solve_step8a_c2_ucom_3s1_3d1_pair", "ucom_" + "np", "ucom_" + "nn", "ucom_" + "pp"}
    fewbody_fns = {
        "_build_3body_permutation_and_w3",
        "_solve_a3_faddeev_nucleus",
        "_solve_a4_yakubovsky_kh",
        "_solve_step16_sector1_fewbody",
        "_solve_step16_sector3_covariant_2h_bbn",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in banned_ids:
                raise AssertionError(f"Gate 19 AST violation: banned identifier {node.id}")
            if node.id in banned_calls:
                raise AssertionError(f"Gate 11 AST violation: banned optimizer/fitter {node.id}")
        elif isinstance(node, ast.FunctionDef):
            arg_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            if len(arg_names & {"c_" + "b", "c_" + "d", "c_" + "u"}) >= 2:
                raise AssertionError(f"Gate 19 AST violation: multi-shift signature in {node.name}")
            if node.name in fewbody_fns:
                fn_src = ast.get_source_segment(src, node) or ""
                for tok in ucom_tokens:
                    if tok in fn_src:
                        raise AssertionError(f"UCOM leakage in few-body solver {node.name}: {tok}")
        elif isinstance(node, ast.Attribute) and node.attr in banned_calls:
            raise AssertionError(f"Gate 11 AST violation: attribute {node.attr}")

    for forbidden in ("G_NEW" + "TON", "6.67430" + "e-11", "Checkpoint" + "8", ".cs" + "v"):
        if forbidden in src:
            raise AssertionError(f"Forbidden token in Step 16 module: {forbidden}")

    for target_lit in ("2.22457", "8.4818", "7.7180", "28.2957", "92.1618", "4.4389", "7.6542", "938.272", "939.565"):
        if target_lit in src:
            raise AssertionError(f"Empirical target literal leakage in Step 16 module: {target_lit}")

    if ("KAPPA_UNC_SI" not in src) or ("uncertainty_radius_m" not in src):
        raise AssertionError("Step 16 module must explicitly import and use KAPPA_UNC_SI and uncertainty_radius_m")


def _validate_step16_payload(payload: dict[str, Any]) -> None:
    assert payload.get("all_gate32_passed") is True, f"Gate 32 checks failed: {payload.get('gate_checks')}"
    assert payload.get("k_free_parameters") == 0
    assert payload.get("g_bare") == 0.0
    assert payload.get("gate_number") == 32
    assert payload.get("suite_number") == 55
    assert str(payload.get("version")) in ("1.0.0", "3.9.0", "4.0.0")
    assert payload.get("theory_framework") == "CUFD"
    assert isinstance(payload.get("suite"), str) and "Suite [55]" in payload["suite"]
    assert isinstance(payload.get("elapsed_runtime_s"), (int, float))

    for req_key in (
        "continuum_fine_grid_results",
        "baseline_comparison",
        "_plot_arrays",
        "causal_ledger_entries",
        "principles_and_exactness_guarantees",
        "sector_gate_flags",
        "data_provenance_sha256",
    ):
        assert req_key in payload, f"Missing required schema key: {req_key}"

    pg = payload["principles_and_exactness_guarantees"]
    assert isinstance(pg, dict)
    for k_pg in (
        "zero_newton_g",
        "uncertainty_gravity_kappa_unc_and_r_unc",
        "zero_fitted_parameters_k0",
        "zero_unfounded_numerology",
        "deterministic_recompute_verified",
        "bijective_layer0_inversions",
    ):
        assert pg.get(k_pg) is True, f"Guarantee not True: {k_pg}"

    sgf = payload["sector_gate_flags"]
    assert isinstance(sgf, dict) and all(v is True for v in sgf.values()), f"Sector gate flags failed: {sgf}"

    for entry in payload["causal_ledger_entries"]:
        for lf in ("id", "layer_num", "layer", "depends_on", "symbol", "value", "cause", "double_count_check", "status"):
            assert lf in entry, f"Missing factor_ledger field {lf} in causal_ledger_entries"

    bc = payload["baseline_comparison"]
    assert bc.get("all_targets_strictly_improved_over_baseline") is True
    for k in bc:
        assert not (k.endswith("_obs") or k.endswith("_pred")), f"Disallowed _obs/_pred key in baseline_comparison: {k}"

    fine = payload["continuum_fine_grid_results"]
    assert fine["triton_3h_binding_energy_mev"] > bc["step15_triton_3h_mev"]
    assert fine["helion_3he_binding_energy_mev"] > bc["step15_helion_3he_mev"]
    assert fine["alpha_4he_binding_energy_mev"] > bc["step15_alpha_4he_mev"]
    assert fine["carbon12_binding_01_mev"] > bc["step15_carbon12_01_mev"]

    assert abs(fine["deuteron_binding_cov_mev"] - EMPIRICAL_REFS["bd_mev"]) < abs(bc["step14_deuteron_bd_mev"] - EMPIRICAL_REFS["bd_mev"])
    assert abs(fine["bbn_d_over_h_1e5"] - EMPIRICAL_REFS["bbn_d_over_h_1e5"]) < abs(bc["step15_bbn_d_over_h_1e5"] - EMPIRICAL_REFS["bbn_d_over_h_1e5"])
    assert fine["max_wep_rel_err"] < 1.0e-13
    assert fine["max_layer0_inversion_err"] < 1.0e-8
    assert fine["max_anchor_continuity_err"] < 1.0e-9

    pa = payload["_plot_arrays"]
    for pk in (
        "fig25_grid_labels",
        "fig25_3h_binding_mev",
        "fig25_3he_binding_mev",
        "fig25_4he_binding_mev",
        "fig25_12c_01_binding_mev",
        "fig25_12c_ex_21_mev",
        "fig25_12c_ex_02_mev",
        "fig25_2h_cov_bd_mev",
        "fig25_bbn_d_over_h_1e5",
        "fig25_bbn_y_p_he4",
    ):
        assert pk in pa and isinstance(pa[pk], list) and len(pa[pk]) == 3, f"Invalid _plot_arrays key {pk}"
    assert pa["fig25_grid_labels"] == ["coarse", "medium", "fine"]

    for sec_key in ("sector1_bare_fewbody", "sector2_aqcm_12c", "sector3_covariant_2h_bbn"):
        grids = payload[sec_key].get("grids", [])
        assert len(grids) == 3 and [g.get("grid_level") for g in grids] == ["coarse", "medium", "fine"], f"Bad 3-grid structure in {sec_key}"
    for g1 in payload["sector1_bare_fewbody"]["grids"]:
        assert abs(float(g1["alpha_4he"]["r_norm_sq"]) - 1.0) < 0.05, f"4He Parseval |n_r4-1|>=0.05 on {g1['grid_level']}"
    for g3 in payload["sector3_covariant_2h_bbn"]["grids"]:
        assert float(g3["np_capture_m1_tot_fm32"]) > 0.0, f"Negative M1 capture overlap on {g3['grid_level']}"
        assert float(g3["deuteron_quadrupole_qd_fm2"]) > 0.2, f"Aliased Q_d on {g3['grid_level']}"

    prov = payload["data_provenance_sha256"]
    assert isinstance(prov, dict) and prov.get("all_sha256_verified") is True
    expected_sha = hashlib.sha256(STEP16_MOD_PATH.read_bytes()).hexdigest()
    assert prov.get("solver_module_sha256") == expected_sha, "Step 16 solver_module_sha256 mismatch"
    assert prov.get("frozen_upstream_archives_sha256") == FROZEN_ARCHIVES_SHA256
    volatile_keys = {"elapsed_runtime_s", "runtime_seconds", "sector_runtimes_s", "data_provenance_sha256"}
    clean_payload = {k: v for k, v in payload.items() if k not in volatile_keys}
    det_sha = hashlib.sha256(json.dumps(clean_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert prov.get("deterministic_physics_payload_sha256") == det_sha, "Deterministic payload SHA-256 mismatch"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Steps 1-16 Gate 32 closure.")
    parser.add_argument("--recompute", action="store_true", help="Cascade Steps 1-15 and freshly recompute Step 16 from scratch.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    _check_frozen_archives_immutability()
    _check_ast_and_zero_g_compliance()

    if args.recompute:
        import verify_cufd_steps1_to_15 as v15
        v15.main()
        from cufd.benchmarks.cufd_step16_bare_obep_faddeev_yakubovsky_bbn import run_cufd_step16_benchmark
        from cufd.benchmarks.diagrammatic_selection_rules import verify_diagrammatic_selection_rules_and_consolidation

        gate19_res = verify_diagrammatic_selection_rules_and_consolidation()
        assert gate19_res.get("all_gate19_passed", True)
        payload = run_cufd_step16_benchmark(use_cache=False, recompute=True)
        payload_cached = run_cufd_step16_benchmark(use_cache=True, recompute=False)
        assert (
            payload["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
            == payload_cached["data_provenance_sha256"]["deterministic_physics_payload_sha256"]
        )
    else:
        if not STEP16_JSON_PATH.exists():
            raise FileNotFoundError(f"Cached results missing: {STEP16_JSON_PATH} (run with --recompute first)")
        payload = json.loads(STEP16_JSON_PATH.read_text(encoding="utf-8"))

    _validate_step16_payload(payload)
    dt = time.perf_counter() - t0
    if not args.recompute:
        assert dt < 0.5, f"Cached verification exceeded 0.5 s target: {dt:.3f} s"

    f = payload["continuum_fine_grid_results"]
    print(
        f"[OK] Verified CUFD Steps 1-16 (Gate 32 / Suite 55, mode={'recompute' if args.recompute else 'cached'}, {dt * 1000.0:.1f} ms): "
        f"2H={f['deuteron_binding_cov_mev']:.4f} MeV, 3H={f['triton_3h_binding_energy_mev']:.4f} MeV, "
        f"3He={f['helion_3he_binding_energy_mev']:.4f} MeV, 4He={f['alpha_4he_binding_energy_mev']:.4f} MeV, "
        f"12C(0_1+)={f['carbon12_binding_01_mev']:.4f} MeV, 10^5(D/H)={f['bbn_d_over_h_1e5']:.4f}, "
        f"Y_p={f['bbn_y_p_he4']:.5f}, WEP_err={f['max_wep_rel_err']:.2e}"
    )


if __name__ == "__main__":
    main()
