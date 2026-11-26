"""Standalone Referee Gate 98 Verifier (CUFD v5.2.0 — Suite [121])."""

from __future__ import annotations

import sys

from cufd.benchmarks.zero_dm_128cubed_cosmological_zoom_sn_feedback_satellites import (
    run_zero_dm_128cubed_zoom_sn_satellites_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_zero_dm_128cubed_zoom_sn_satellites_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f1 = res["sector1_128cubed_zoom_grids"]["fine_128cubed_summary"]
    s2 = res["sector2_sn_knockout_and_fall_scaling"]
    s3 = res["sector3_efe_satellite_planes_and_jwst"]
    print("=" * 78)
    print("CUFD v5.2.0 — REFEREE GATE 98: 128^3 ZERO-DM ZOOM-IN, SN FEEDBACK & VPOS")
    print("=" * 78)
    print(
        f"  128^3 Mesh ({f1['n_voxels_3d']:,d} voxels, {f1['cell_size_pc']:.1f} pc): "
        f"R_d = {f1['r_d_exponential_kpc']:.2f} kpc (R^2 = {f1['exponential_profile_r2']:.4f}), "
        f"h_z = {f1['h_z_thin_disk_kpc']:.3f} kpc, V_rot = {f1['v_rot_asymptotic_kms']:.1f} km/s"
    )
    print(
        f"  Zero-G SN II Feedback: B/T = {s2['no_sn_knockout_64cubed']['bulge_to_total_BT']:.3f} (No-SN) -> "
        f"{f1['bulge_to_total_BT']:.3f} (SN), Fall alpha = {s2['fall_slope_alpha']:.3f} ({s2['fall_slope_pull_sigma']:+.2f}s)"
    )
    print(
        f"  EFE Satellite Plane & JWST: c/a_11 = {s3['c_over_a_11sat_cufd_mean']:.3f} vs Iso {s3['c_over_a_11sat_isotropic_lcdm_mean']:.3f} "
        f"({s3['vpos_pull_sigma']:+.2f}s VPOS), f_corot = {s3['corotation_fraction']:.3f}, "
        f"REBELS-25 V/sigma = {s3['v_over_sigma_z7p31_rebels25']:.2f}"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
