"""Standalone Referee Gate 94 Verifier (CUFD v5.1.0 — Suite [117])."""

from __future__ import annotations

import sys

from cufd.benchmarks.end_to_end_3d_bns_mri_polarized_kilonova_lvk_o4b import (
    run_end_to_end_3d_bns_mri_kilonova_lvk_o4b_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_end_to_end_3d_bns_mri_kilonova_lvk_o4b_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f = res["sector1_and_2_end2end_3d_kilonova"]["fine_summary"]
    vp = res["sector1_and_2_end2end_3d_kilonova"]["villar511_progression_mag"]
    gw = res["sector3_gw190425_and_lvk_o4ab"]["gw190425_high_mass_bns_closure"]
    print("=" * 78)
    print("CUFD v5.1.0 — REFEREE GATE 94: END-TO-END 3D KILONOVA & GW190425 / LVK O4B")
    print("=" * 78)
    print(
        f"  Villar-511 Progression: {vp['Gate 74 (Schematic)']:.3f} -> {vp['Gate 76 (Stage III)']:.3f} -> "
        f"{vp['Gate 86 (Stages I-IV)']:.3f} -> {vp['Gate 94 (End-to-End 3D)']:.3f} mag"
    )
    print(
        f"  VLT FORS2 4-Epoch Polarimetry chi^2 = {f['fors2_4epoch_chi2']:.3f} "
        f"(P_int: 1.46d={f['p_intrinsic_1p46d_pct']:.3f}%, 5.46d={f['p_intrinsic_5p46d_pct']:.3f}%)"
    )
    print(
        f"  GW190425 (3.40 M_sun): M_thresh = {gw['m_prompt_collapse_threshold_cufd_msun']:.2f} M_sun, "
        f"Prompt Collapse = {gw['undergoes_prompt_collapse']}, tilde_Lambda = {gw['lambda_tilde_cufd']:.1f}, "
        f"M_disk = {gw['remnant_disk_mass_msun']:.4f} M_sun"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not res["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
