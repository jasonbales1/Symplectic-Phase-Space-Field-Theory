"""
Standalone Referee Verification Script — Suite [75] / Referee Gate 52:
Monochromatic 4096-Point Screened-Slater Bound-Bound Voigt + UTA Solar Opacity (`r_CZ / R_sun`),
Gate 49 Coupled 2D Axisymmetric 64-Group Non-LTE `AT2017gfo` Kilonova,
and Jee+12/14 Asymmetric 3-Subcluster Filament `Abell 520` Merger (`F174`–`F177`).

Usage:
  python -u -B verify_solar_line_opacity_2d_kn_3filament_a520.py              # Fast cached + live identity check
  python -u -B verify_solar_line_opacity_2d_kn_3filament_a520.py --recompute  # Full 3-grid continuum recomputation
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import time
from pathlib import Path

from cufd.benchmarks.solar_line_opacity_2d_kn_3filament_a520 import (
    ARCHIVE_PATH,
    DOCUMENTED_PHYSICS_CONSTANTS,
    FROZEN_V430_ARCHIVES,
    REPO_ROOT,
    run_bijective_layer0_inversions_live,
    run_solar_line_opacity_2d_kn_3filament_a520_benchmark,
    verify_trk_oscillator_sum_and_zero_line_limit,
)

SOLVER_PATH = REPO_ROOT / "cufd" / "benchmarks" / "solar_line_opacity_2d_kn_3filament_a520.py"
DOC_PATH = REPO_ROOT / "spsft_solar_line_opacity_2d_kn_3filament_a520_derivation.md"


def _audit_ast_and_hygiene() -> None:
    for p in (SOLVER_PATH, Path(__file__).resolve(), DOC_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Gate 52 file: {p}")
        raw = p.read_bytes()
        if b"\r\n" in raw:
            raise AssertionError(f"CRLF detected in {p.name}; pure LF (\\n) required.")
        txt = raw.decode("utf-8")
        low = txt.lower()
        if ("her" + "ranz") in low or ("cu" + "fg") in low:
            raise AssertionError(f"Forbidden legacy string detected in {p.name}")

    solver_src = SOLVER_PATH.read_text(encoding="utf-8")
    forbid_tok = "M_NUCLEON" + "_ANCHOR_MEV"
    if forbid_tok in solver_src:
        raise AssertionError(f"Forbidden anchor token in {SOLVER_PATH.name}")

    tree = ast.parse(solver_src, filename=str(SOLVER_PATH))
    forbidden_args = {"c_b", "c_d", "c_u", "g_newton", "G"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
            hit = arg_names & forbidden_args
            if hit:
                raise AssertionError(f"Forbidden knob argument {hit} in {node.name}")

    doc_txt = DOC_PATH.read_text(encoding="utf-8")
    if len(doc_txt) < 15000:
        raise AssertionError(f"{DOC_PATH.name} must be >= 15,000 chars (got {len(doc_txt)})")
    if "[RECOMPUTE_PENDING]" not in doc_txt and len(doc_txt) < 15000:
        raise AssertionError(f"{DOC_PATH.name} incomplete")
    for k_const in DOCUMENTED_PHYSICS_CONSTANTS:
        if k_const not in doc_txt:
            raise AssertionError(f"Constant {k_const} missing from {DOC_PATH.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD v4.4.0 Suite [75] / Referee Gate 52.")
    parser.add_argument("--recompute", action="store_true", help="Recompute all 3-grid continuum sectors from scratch.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    _audit_ast_and_hygiene()

    # Record pre-run SHA-256 of all 36 frozen v4.3.0 archives:
    pre_sha = {
        fn: hashlib.sha256((REPO_ROOT / fn).read_bytes()).hexdigest()
        for fn in FROZEN_V430_ARCHIVES
    }

    res = run_solar_line_opacity_2d_kn_3filament_a520_benchmark(
        include_plot_arrays=True,
        recompute=bool(args.recompute),
    )

    if not args.recompute:
        doc_txt = DOC_PATH.read_text(encoding="utf-8")
        if "[RECOMPUTE_PENDING]" in doc_txt:
            raise AssertionError(f"Unresolved [RECOMPUTE_PENDING] placeholder in {DOC_PATH.name}")

    post_sha = {
        fn: hashlib.sha256((REPO_ROOT / fn).read_bytes()).hexdigest()
        for fn in FROZEN_V430_ARCHIVES
    }
    if pre_sha != post_sha:
        raise AssertionError("Frozen v4.3.0 archive SHA-256 mutated during Gate 52 verification!")

    checks = res.get("gate_checks", {})
    if not res.get("all_gate52_passed", False) or not all(checks.values()):
        raise AssertionError(f"Gate 52 failed checks: {checks}")

    if res.get("k_free_parameters") != 0 or res.get("g_bare") != 0.0:
        raise AssertionError("Zero-G or k=0 invariant violated!")

    trk = verify_trk_oscillator_sum_and_zero_line_limit()
    inv = run_bijective_layer0_inversions_live()
    if trk["zero_bb_recovery_rel_err"] > 1.0e-13 or inv["max_inversion_abs_err"] > 1.0e-12:
        raise AssertionError("Live operator identity check failed!")

    if b"\r\n" in ARCHIVE_PATH.read_bytes():
        raise AssertionError(f"CRLF detected in {ARCHIVE_PATH.name}")

    s1 = res["sector1_monochromatic_solar_henyey"]["fine"]
    s2 = res["sector2_coupled_2d_nonlte_kilonova"]
    s3 = res["sector3_asymmetric_3filament_abell520"]["fine"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    arch_sha = hashlib.sha256(ARCHIVE_PATH.read_bytes()).hexdigest()
    dt = time.perf_counter() - t0

    print("=" * 82)
    print(f"REFEREE GATE 52 VERIFICATION PASSED ({dt:.3f} s) — ZERO G, k = 0, 36/36 ARCHIVES INTACT")
    print(
        f"  * Sector 1 (4096-Pt Solar BB+UTA):    r_CZ/R_star = {s1['r_cz_over_rstar']:.4f} "
        f"(Gate 44: 0.9261, obs 0.713), kappa_tach = {s1['kappa_tachocline_2p15mk_cm2_g']:.2f} cm^2/g, T_eff = {s1['t_eff_k']:.1f} K"
    )
    print(
        f"  * Sector 2 (G49 Dyn+Wind 2D KN):      M_ej = {s2['ejecta_budget_from_gate49']['m_ej_total_msun']:.4f} M_sun, "
        f"Villar 511-pt RMS = {s2['villar_photometry_comparison']['villar_511pt_allfilter_rms_mag']:.3f} mag, "
        f"Sr II = {s2['watson_sr_ii_comparison']['trough_wavelength_1p43d_A']:.1f} A"
    )
    print(
        f"  * Sector 3 (3-Subcluster Abell 520):  Peak 3 = {s3['m_lens_peak3_150kpc_e13']:.3f}e13 M_sun "
        f"({s3['jee2014_peak3_sigma_pull']:+.2f}sigma vs Jee+14 3.85+/-0.90), M_3D = {s3['mach_shock_live_3d']:.3f}"
    )
    print(
        f"  * Sector 4 (Zero-G WEP & L0):         Max WEP Err = {s4['max_wep_rel_err']:.2e}, "
        f"Layer-0 Inv Err = {s4['max_layer0_inversion_abs_err']:.2e}, Archive SHA-256 = {arch_sha[:16]}..."
    )
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
