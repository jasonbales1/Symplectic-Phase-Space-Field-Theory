"""
Standalone Verifier for CUFD v4.9.0 — Suite [104] / Referee Gate 81:
3D Zero-DM Galactic Bar Fast Pattern Speeds & Solar-Neighborhood EFE Gaia DR3
Wide-Binary Forward Confrontation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries import (
    run_galactic_3d_bar_pattern_gaia_wide_binaries_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 81 Galactic Bars & Gaia DR3 Wide Binaries (Suite [104])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid bar & wide-binary recomputation")
    args = parser.parse_args()

    res = run_galactic_3d_bar_pattern_gaia_wide_binaries_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate81_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_galactic_bar_pattern_speed"]["fine_summary"]
    s23 = res["sector2_and_3_gaia_dr3_wide_binaries"]["fine_summary"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [104] / Referee Gate 81 (Zero-DM Galactic Bars & Gaia Wide Binaries) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Fast Galactic Bars:    R_CR/a_bar = {s1['r_corotation_ratio_cufd']:.3f} (NFW slows to {s1['r_corotation_ratio_nfw_halo']:.2f}) | "
        f"MW Omega_p = {s1['mw_omega_p_5gyr_cufd_km_s_kpc']:.2f} km/s/kpc ({s1['mw_omega_p_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Gaia DR3 Wide Binary:  12 kAU v_boost = {s23['v_boost_12kAU_cufd_efe']:.4f} (Isolated = {s23['v_boost_12kAU_isolated_no_efe']:.3f}, "
        f"refuted at {s23['isolated_no_efe_refuted_sigma']:.1f}s) | Chae24 Pull = {s23['chae2024_pull_sigma']:+.2f}s"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
