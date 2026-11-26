"""Standalone Referee Gate 103 Verifier (CUFD v5.3.0 — Suite [126])."""

from __future__ import annotations

import sys

from cufd.benchmarks.zero_dm_full_volume_hydro_gsmf_euclid_shear_lyalpha import (
    run_zero_dm_full_volume_gsmf_shear_lyalpha_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_zero_dm_full_volume_gsmf_shear_lyalpha_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f256 = res["sector1_256cubed_periodic_volume_and_gsmf"]["fine_256cubed_summary"]
    s2 = res["sector2_weyl_cosmic_shear_and_euclid"]
    s3 = res["sector3_4096_skewer_lyalpha_forest"]
    print("=" * 78)
    print("CUFD v5.3.0 — REFEREE GATE 103: 256^3 FULL-VOLUME ZERO-DM GSMF, SHEAR & LY-A")
    print("=" * 78)
    print(
        f"  256^3 Periodic (64 Mpc)^3 ({f256['n_voxels_3d']:,d} voxels, {f256['cell_size_kpc']:.0f} kpc): "
        f"GSMF chi^2/dof = {f256['gsmf_chi2_per_dof']:.3f}, z_peak(SFRD) = {f256['z_peak_sfrd']:.2f}"
    )
    print(
        f"  Non-Linear 6-Field Weyl Cosmic Shear: sigma_8 = {s2['sigma_8_weyl_cufd']:.4f}, "
        f"S_8 = {s2['S_8_weyl_cufd']:.4f} ({s2['des_y3_kids_pull_sigma']:+.2f}s DES+KiDS, {s2['act_dr6_pr4_pull_sigma']:+.2f}s ACT+PR4)"
    )
    print(
        f"  4,096-Skewer DESI/eBOSS 1D Ly-alpha (z=3.0): <F> = {s3['mean_transmitted_flux_z3']:.3f}, "
        f"chi^2/dof = {s3['eboss_dr16_chi2_per_dof']:.3f}"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
