#!/usr/bin/env python3
r"""Standalone CLI verifier for CUFD v5.0.0 Gate 90 / Suite [113]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.quasiparticle_g0w0_solids_highpt_prem_transitions import (
    run_quasiparticle_g0w0_highpt_prem_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify CUFD Gate 90: Quasiparticle G0W0 Solids & High-P,T Anharmonic PREM Transitions"
    )
    parser.add_argument("--recompute", action="store_true", help="Recompute from scratch and write JSON archive")
    args = parser.parse_args()

    res = run_quasiparticle_g0w0_highpt_prem_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    s1 = res["sector1_g0w0_and_rpa_solids"]["fine_summary"]
    s23 = res["sector2_and_3_highpt_prem_transitions"]["fine_summary"]
    t410 = s23["transition_410km_olivine_wadsleyite"]
    t660 = s23["transition_660km_ringwoodite_bridgmanite"]
    ticb = s23["icb_5150km_melting_anchor"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 90: QUASIPARTICLE G0W0 SOLIDS & HIGH-P,T PREM TRANSITIONS")
    print("=" * 88)
    print(
        f"  G0W0 Gaps (C/Si/MgO)   : {s1['solids']['C']['Eg_gate90_g0w0_eV']:.2f} / "
        f"{s1['solids']['Si']['Eg_gate90_g0w0_eV']:.2f} / {s1['solids']['MgO']['Eg_gate90_g0w0_eV']:.2f} eV "
        f"(mean err {s1['mean_3insulator_g0w0_gap_err_pct']:.2f}% | Al,Cu = 0.0 eV)"
    )
    print(
        f"  ACFDT-RPA Bulk Moduli  : Gate 78 {s1['mean_5solid_B0_gate78_err_pct']:.2f}% -> "
        f"Gate 90 {s1['mean_5solid_B0_gate90_rpa_err_pct']:.2f}% ({s1['b0_error_reduction_factor']:.2f}x)"
    )
    print(
        f"  Zero-G Mantle Jumps    : d_410 = {t410['depth_pred_km']:.1f} km (+{t410['clapeyron_dP_dT_MPa_K']:.2f} MPa/K) | "
        f"d_660 = {t660['depth_pred_km']:.1f} km ({t660['clapeyron_dP_dT_MPa_K']:.2f} MPa/K)"
    )
    print(
        f"  5,150 km ICB Melting   : T_ICB = {ticb['T_icb_alloy_melt_K']:.0f} K (P_ICB = {ticb['P_icb_GPa']:.1f} GPa) | "
        f"v_S(IC) = {ticb['inner_core_600km_vS_km_s']:.2f} km/s | M_Earth err = {s23['m_earth_rel_err_pct']:.2f}%"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [CHECK] {k}: {ok}")
    print(f"  GATE 90 PASSED: {res['gate_passed']}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
