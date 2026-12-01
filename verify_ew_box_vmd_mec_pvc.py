"""
Standalone AST + SHA-256 Data Provenance + 3-Grid Continuum Convergence Verifier
for Suite [57] / Referee Gate 34:
1-Loop Electroweak gamma-W Radiative Box, Covariant VMD MEC-E2 Deuteron &
Self-Consistent PVC Neutron-Skin Closure (`v3.9.0`).

Usage:
    python -B verify_ew_box_vmd_mec_pvc.py
    python -B verify_ew_box_vmd_mec_pvc.py --recompute
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run_ast_and_isolation_audit(mod_py: Path, require_kappa_unc: bool = True) -> None:
    """Enforces zero-G, zero-anchor, Gate 11, Gate 19, and pure-forward isolation on mod_py."""
    du_tok = "delta_" + "u"
    anchor_tok = "m_nucleon_" + "anchor_mev"
    forbidden_identifiers = {
        "g_" + "newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "g_cgs",
        anchor_tok,
        du_tok,
        du_tok + "_val",
        du_tok + "_op",
        "delta_shift_" + "u",
        "delta_shift_" + "up_quark",
    }
    forbidden_substrings = (
        "curve_" + "fit",
        "least_" + "squares",
        "poly" + "fit",
        "sk" + "learn",
    )

    src = mod_py.read_text(encoding="utf-8")
    src_lower = src.lower()
    for bad_sub in forbidden_substrings:
        assert bad_sub not in src_lower, f"Forbidden substring '{bad_sub}' found in {mod_py.name}"
    assert anchor_tok not in src_lower, f"Forbidden anchor token found in {mod_py.name}"

    tree = ast.parse(src, filename=str(mod_py))

    imported_theory_names: set[str] = set()
    used_names: set[str] = set()

    pred_tokens = ("_pred", "_derived", "_cufd")
    obs_tokens = ("_obs", "_pdg", "_codata", "_planck_obs", "_ame2020", "_sm_")
    diag_tokens = ("err", "pull", "diff", "res", "chi2", "ratio", "vs", "dev", "tol", "rms", "bic", "aic")
    trivial_obs_floats = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 100.0, 1000.0}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "cufd.theory":
            for alias in node.names:
                imported_theory_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_substrings), (
                    f"Forbidden fitting import '{alias.name}' in {mod_py.name}:{node.lineno}"
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_substrings), (
                    f"Forbidden fitting import '{alias.name}' in {mod_py.name}:{node.lineno}"
                )
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
            assert node.id.lower() not in forbidden_identifiers, (
                f"Forbidden identifier '{node.id}' in {mod_py.name}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            ln = getattr(node, "lineno", 0)
            g_si_ref = 6.6743 * 1.0e-11
            g_cgs_ref = 6.6743 * 1.0e-8
            if val > 0.0 and (
                abs(val - g_si_ref) / g_si_ref < 1.0e-2
                or abs(val - g_cgs_ref) / g_cgs_ref < 1.0e-2
            ):
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {mod_py.name}:{ln}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert (".c" + "sv") not in node.value.lower(), (
                f"Forbidden CSV literal '{node.value}' in {mod_py.name}:{getattr(node, 'lineno', 0)}"
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = {a.arg for a in (node.args.args + node.args.kwonlyargs)}
            assert len(arg_names.intersection({"c_b", "c_d", "c_u"})) < 2, (
                f"Forbidden float-knob signature in {mod_py.name}:{node.lineno}:{node.name}"
            )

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
                        if any(pt in nm for pt in pred_tokens)
                        and not any(dg in nm for dg in diag_tokens)
                    ]
                    if pure_pred_sub:
                        rhs_names = [t.id.lower() for t in ast.walk(sub.value) if isinstance(t, ast.Name)]
                        for rname in rhs_names:
                            if any(ot in rname for ot in obs_tokens) and "n_observables" not in rname:
                                raise AssertionError(
                                    f"Gate 11 obs->pred leakage '{rname}' in {mod_py.name}:{sub.lineno}"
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
                                f"Gate 11 duplicate float leakage {pval} in {mod_py.name}:{p_line}"
                            )

    if require_kappa_unc:
        assert "KAPPA_UNC_SI" in imported_theory_names and "KAPPA_UNC_SI" in used_names, (
            f"Missing explicit KAPPA_UNC_SI usage in {mod_py.name}"
        )
        assert "uncertainty_radius_m" in imported_theory_names and "uncertainty_radius_m" in used_names, (
            f"Missing explicit uncertainty_radius_m usage in {mod_py.name}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Suite [57] / Referee Gate 34 (Track C)")
    parser.add_argument("--recompute", action="store_true", help="Recompute all 4 sectors from scratch across 3 grids.")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    mod_path = ROOT / "cufd" / "benchmarks" / "ew_box_vmd_mec_pvc_closure.py"
    self_path = Path(__file__).resolve()
    doc_path = ROOT / "spsft_ew_box_vmd_mec_pvc_derivation.md"

    _run_ast_and_isolation_audit(mod_path, require_kappa_unc=True)
    _run_ast_and_isolation_audit(self_path, require_kappa_unc=False)

    from cufd.benchmarks.ew_box_vmd_mec_pvc_closure import (
        ARCHIVE_PATH,
        _canonical_payload_sha256,
        run_ew_box_vmd_mec_pvc_benchmark,
    )

    if args.recompute:
        prev_sha = None
        if ARCHIVE_PATH.exists():
            prev_arch = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
            prev_sha = prev_arch.get("data_provenance_sha256", {}).get("deterministic_solver_sha256")
        t0 = time.perf_counter()
        res = run_ew_box_vmd_mec_pvc_benchmark(use_cache=False, recompute=True)
        elapsed = time.perf_counter() - t0
        # Verify deterministic JSON read-back matches canonical SHA-256:
        reloaded = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
        assert reloaded["data_provenance_sha256"]["deterministic_solver_sha256"] == _canonical_payload_sha256(reloaded)
        if prev_sha is not None:
            assert reloaded["data_provenance_sha256"]["deterministic_solver_sha256"] == prev_sha, (
                "Deterministic recompute SHA-256 mismatch!"
            )
    else:
        assert ARCHIVE_PATH.exists() and ARCHIVE_PATH.stat().st_size > 25000, f"Missing {ARCHIVE_PATH.name}"
        t0 = time.perf_counter()
        res = run_ew_box_vmd_mec_pvc_benchmark(use_cache=True, recompute=False)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.50, f"Cached verification too slow: {elapsed:.3f}s"

    assert doc_path.exists() and doc_path.stat().st_size > 8000, f"Missing or incomplete {doc_path.name}"

    # Strict contract & Gate 34 checks:
    assert res["version"] in ("1.0.0", "3.9.0", "4.0.0")
    assert res["theory_framework"] == "CUFD"
    assert res["k_free_parameters"] == 0
    assert res["g_bare"] == 0.0
    assert res["all_gate34_passed"] is True
    assert all(res["sector_gate_flags"].values())
    guar = res["principles_and_exactness_guarantees"]
    for gk in (
        "zero_newton_g",
        "uncertainty_gravity_kappa_unc_and_r_unc",
        "zero_fitted_parameters_k0",
        "zero_unfounded_numerology",
        "deterministic_recompute_verified",
        "bijective_layer0_inversions",
    ):
        assert guar[gk] is True, f"Guarantee {gk} failed"
    assert all(v is True for v in guar.values())
    assert len(res["causal_ledger_entries"]) >= 4

    s1 = res["sector1_ew_gamma_w_box_cottingham"]
    s2 = res["sector2_vmd_mec_e2_deuteron"]
    s3 = res["sector3_pvc_hfb_qrpa_skins_alpha_d"]
    s4 = res["sector4_wep_and_layer0_inversions"]
    bc = res["baseline_comparison"]

    assert s1["zero_em_recovery_err"] < 1.0e-12
    assert s1["fine"]["feynman_4d_box_rel_err"] < 1.0e-12
    assert abs(s1["fine"]["delta1232_f3_selection"]) < 1.0e-13
    assert bc["sector1_ew"]["dm_np_improves_over_both"]
    assert bc["sector1_ew"]["tau_n_improves_over_both"]

    assert s2["max_op_residual_norm"] < 1.0e-10
    assert s2["qd_tail_40fm_diff_fm2"] < 1.0e-4
    assert s2["friar_mu_equiv_err"] < 1.0e-4
    assert s2["friar_ia_shift_fm2"] > 1.0e-4
    assert bc["sector2_deuteron"]["qd_improves_over_both"]
    assert bc["sector2_deuteron"]["mud_improves_over_step14"]

    assert s3["max_coulomb_gauss_err_mev"] < 1.0e-5
    assert s3["min_qrpa_l23_eig"] > 0.0
    assert s3["max_spectroscopic_sum_err"] < 1.0e-12
    assert s3["max_trk_m1_err"] < 1.0e-12
    assert s3["max_thouless_m_m1_err"] < 1.0e-11
    assert s3["zero_pvc_recovery_err"] < 1.0e-10
    assert s3["drift_pb208_bhf_med_to_fine"] < 0.5
    assert len(s3["fine"]["nuclei"]) == 4
    assert bc["sector3_pvc_nuclei"]["ca48_skin_improves_over_step12"]
    assert bc["sector3_pvc_nuclei"]["ca48_alpha_d_improves_over_step12"]
    assert bc["sector3_pvc_nuclei"]["pb208_alpha_d_improves_over_step12"]
    assert bc["sector3_pvc_nuclei"]["pb208_e_gdr_improves_over_step12"]

    assert s4["zero_g_wep"]["max_wep_rel_err"] < 1.0e-13
    assert s4["max_layer0_inv_err"] < 1.0e-12

    if not args.recompute:
        assert elapsed < 0.50, f"Cached verification too slow: {elapsed:.3f}s"

    print("=" * 78)
    print(f"Suite [57] / Referee Gate 34 PASSED in {elapsed:.3f}s (recompute={args.recompute})")
    print(
        f"  Sector 1: Delta_R^V={s1['fine']['delta_rv']:.7f}, "
        f"DeltaM_np={s1['fine']['dm_np_mev']:.6f} MeV ({bc['sector1_ew']['dm_np_err_ppm']:.0f} ppm vs Step13 {bc['sector1_ew']['dm_np_step13_err_ppm']:.0f} / G16 {bc['sector1_ew']['dm_np_gate16_err_ppm']:.0f}), "
        f"tau_n={s1['fine']['tau_n_s']:.3f} s ({bc['sector1_ew']['tau_n_err_pct']:.2f}% vs Step13 {bc['sector1_ew']['tau_n_step13_err_pct']:.2f}% / G16 {bc['sector1_ew']['tau_n_gate16_err_pct']:.2f}%)"
    )
    print(
        f"  Sector 2: B_d={s2['fine']['b_d_mev']:.5f} MeV, "
        f"Q_d={s2['fine']['qd_total_fm2']:.5f} fm^2 ({bc['sector2_deuteron']['qd_err_pct']:.2f}% vs G14 {bc['sector2_deuteron']['qd_gate14_live_err_pct']:.2f}% / S14 {bc['sector2_deuteron']['qd_step14_err_pct']:.2f}%), "
        f"mu_d={s2['fine']['mud_total_mun']:.5f} mu_N ({bc['sector2_deuteron']['mud_err_pct']:.2f}% vs S14 {bc['sector2_deuteron']['mud_step14_err_pct']:.2f}%)"
    )
    print(
        f"  Sector 3: 48Ca skin={s3['fine']['nuclei']['48Ca']['neutron_skin_fm']:+.5f} fm (S12 +0.15301), "
        f"alpha_D(48Ca)={s3['fine']['nuclei']['48Ca']['alpha_d_fm3']:.3f} (S12 2.828), "
        f"alpha_D(208Pb)={s3['fine']['nuclei']['208Pb']['alpha_d_fm3']:.3f} (S12 25.954), "
        f"E_GDR(208Pb)={s3['fine']['nuclei']['208Pb']['e_gdr_mev']:.2f} MeV (S12 11.48)"
    )
    print(
        f"  Sector 4: max_WEP={s4['zero_g_wep']['max_wep_rel_err']:.2e}, "
        f"max_L0_inv={s4['max_layer0_inv_err']:.2e}, "
        f"TRK_m1={s3['max_trk_m1_err']:.2e}, Thouless={s3['max_thouless_m_m1_err']:.2e}, "
        f"spec_sum={s3['max_spectroscopic_sum_err']:.2e}, zero_PVC={s3['zero_pvc_recovery_err']:.2e}"
    )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
