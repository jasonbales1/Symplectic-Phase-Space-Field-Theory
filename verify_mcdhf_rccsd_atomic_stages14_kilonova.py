r"""
Standalone Referee Verification CLI for CUFD v5.0.0 — Suite [109] / Gate 86:
MCDHF+RCCSD Z=2..118 Atomic Correlation & Stages I-IV 4f/5f Kilonova Opacities.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.mcdhf_rccsd_atomic_correlation_stages14_kilonova import (
    run_mcdhf_rccsd_atomic_stages14_kilonova_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 86 (MCDHF+RCCSD & Stages I-IV Kilonova)")
    parser.add_argument("--recompute", action="store_true", help="Recompute continuum archive from scratch")
    args = parser.parse_args()

    res = run_mcdhf_rccsd_atomic_stages14_kilonova_benchmark(use_cache=not args.recompute, write_archive=args.recompute)
    s1 = res["sector1_mcdhf_rccsd_periodic_table"]["fine_summary"]
    s23 = res["sector2_and_3_stages14_kilonova"]
    vp = s23["at2017gfo_villar511_progression_mag"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 86: MCDHF+RCCSD Z=2..118 & STAGES I-IV 4F/5F KILONOVA CLOSURE")
    print("=" * 88)
    print(f"  15-Element Mean IP Err : Gate 76 {s1['mean_15element_gate76_err_pct']:.2f}% -> Gate 86 {s1['mean_15element_mcdhf_rccsd_err_pct']:.2f}% ({s1['error_reduction_factor']:.2f}x reduction)")
    print(f"  Cu / Yb Inversion Fix  : Cu {s1['cu_err_pct_g76_to_g86'][0]:.2f}% -> {s1['cu_err_pct_g76_to_g86'][1]:.2f}% | Yb {s1['yb_err_pct_g76_to_g86'][0]:.2f}% -> {s1['yb_err_pct_g76_to_g86'][1]:.2f}%")
    print(f"  32-Ion Stages I-IV     : kappa_4f(5000K) = {s23['kappa_planck_4f_5000K_cm2_g']:.2f} cm^2/g | kappa_5f(5000K) = {s23['kappa_planck_5f_5000K_cm2_g']:.2f} cm^2/g | Saha err = {s23['max_saha_partition_unity_err']:.2e}")
    print(f"  AT2017gfo Villar-511   : {vp['gate74_schematic']:.3f} -> {vp['gate76_single_stage_III']:.3f} -> {vp['gate86_full_stages_I_to_IV']:.3f} mag")
    for k_c, v_c in res["gate_checks"].items():
        print(f"  [CHECK] {k_c}: {v_c}")
    print(f"  GATE 86 PASSED: {res['gate_passed']}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
