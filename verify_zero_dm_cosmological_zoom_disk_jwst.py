"""Standalone Referee Gate 93 Verifier (CUFD v5.1.0 — Suite [116])."""

from __future__ import annotations

import sys

from cufd.benchmarks.zero_dm_cosmological_zoom_disk_galaxy_formation_jwst import (
    run_zero_dm_cosmological_zoom_disk_jwst_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_zero_dm_cosmological_zoom_disk_jwst_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    mw = res["sector1_mw_zoom_grids"]["grids"]["fine"]
    s2 = res["sector2_fall_and_size_mass_relations"]
    s3 = res["sector3_highz_jwst_rotating_disks"]
    print("=" * 78)
    print("CUFD v5.1.0 — REFEREE GATE 93: ZERO-DM 3D ZOOM DISK FORMATION & JWST DISKS")
    print("=" * 78)
    print(
        f"  MW Zoom (z=50->0): R_d = {mw['r_d_exponential_kpc']:.2f} kpc, exp R^2 = {mw['exponential_profile_r2']:.4f}, "
        f"h_z/R_d = {mw['hz_over_rd_ratio']:.3f}, V_rot = {mw['v_rot_asymptotic_kms']:.1f} km/s"
    )
    print(
        f"  Fall Relation: alpha = {s2['fall_slope_alpha']:.3f} ({s2['fall_slope_pull_sigma']:+.2f}s), "
        f"j_*(10^10.5) = {s2['fall_jstar_at_10p5_kpc_kms']:.0f} kpc km/s ({s2['fall_norm_pull_sigma']:+.2f}s)"
    )
    print(
        f"  High-z Cold Disks: V/sigma(z=7.31 REBELS-25) = {s3['v_over_sigma_z7p31_rebels25']:.2f} ({s3['rebels25_pull_sigma']:+.2f}s), "
        f"V/sigma(z=4.50 SPT0418) = {s3['v_over_sigma_z4p50_spt0418']:.2f} ({s3['spt0418_pull_sigma']:+.2f}s)"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not res["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
