#!/usr/bin/env python3
r"""Standalone CLI verifier for CUFD v5.0.0 Gate 87 / Suite [110]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.nonlinear_cmb_lensing_patchy_ksz_sky_injection_audit import (
    run_nonlinear_cmb_lensing_ksz_sky_injection_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify CUFD Gate 87: Non-Linear 6-Field CMB Lensing, Patchy kSZ & Synthetic-Sky Audit"
    )
    parser.add_argument("--recompute", action="store_true", help="Recompute from scratch and write JSON archive")
    args = parser.parse_args()

    res = run_nonlinear_cmb_lensing_ksz_sky_injection_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    s1 = res["sector1_multiplane_6field_lensing"]
    s2 = res["sector2_patchy_and_ov_ksz"]
    s3 = res["sector3_synthetic_sky_template_audit"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 87: NON-LINEAR CMB LENSING, PATCHY KSZ & SKY-INJECTION AUDIT")
    print("=" * 88)
    print(
        f"  ACT DR6+PR4 Lensing    : chi^2/dof = {s1['act_dr6_pr4_chi2_per_dof']:.3f} | "
        f"A_lens = {s1['a_lens_effective_cufd']:.4f} | <kappa> = {s1['grids']['fine']['mean_kappa_weinberg_abs']:.2e}"
    )
    print(
        f"  Patchy EoR + OV kSZ    : D_3000^kSZ = {s2['d_ell3000_ksz_total_uk2']:.2f} uK^2 "
        f"(OV {s2['d_ell3000_ov_late_uk2']:.2f} + EoR {s2['d_ell3000_patchy_eor_uk2']:.2f} | {s2['z_score_vs_spt3g_ksz']:+.2f} sigma)"
    )
    print(
        f"  v5.0 Sky Template Fit  : True 100*theta_s = {s3['v50_coupled_sky_injection']['true_100_theta_s']:.6f} -> "
        f"Extracted = {s3['v50_coupled_sky_injection']['lcdm_template_extracted_100_theta_s']:.6f} "
        f"(bias {s3['v50_coupled_sky_injection']['template_extraction_bias_100_theta_s']:+.6f})"
    )
    print(
        f"  CMB-S4 Delensing Bias  : |Delta r_delens| = {s3['bmode_delensing_residual_forecast']['cmbs4_non_gaussian_delensing_r_bias']:.2e} "
        f"({s3['bmode_delensing_residual_forecast']['cmbs4_bias_over_sigma_r']:.3f} sigma_S4)"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [CHECK] {k}: {ok}")
    print(f"  GATE 87 PASSED: {res['gate_passed']}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
