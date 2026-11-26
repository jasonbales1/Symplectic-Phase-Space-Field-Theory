#!/usr/bin/env python3
r"""Standalone CLI verifier for CUFD v5.0.0 Gate 88 / Suite [111]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.live_3d_nbody_bar_buckling_gaia_triple_forward import (
    run_live_3d_nbody_bar_gaia_triples_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify CUFD Gate 88: Live 3D N-Body 6-Field Bar Buckling & Gaia Triple Forward Model"
    )
    parser.add_argument("--recompute", action="store_true", help="Recompute from scratch and write JSON archive")
    args = parser.parse_args()

    res = run_live_3d_nbody_bar_gaia_triples_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    s1 = res["sector1_live_3d_nbody_bar"]
    s1f = s1["grids"]["fine"]
    nfw = s1["nfw_halo_drag_counterfactual"]
    s23 = res["sector2_and_3_gaia_triple_forward"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 88: LIVE 3D N-BODY BAR BUCKLING & GAIA TRIPLE FORWARD MODEL")
    print("=" * 88)
    print(
        f"  3D N-Body Fast Bar     : A2 = {s1f['a2_bar_strength']:.3f} | hz_ratio = {s1f['hz_buckling_ratio']:.3f} | "
        f"Omega_p^TW = {s1f['omega_p_tw_km_s_kpc']:.2f} km/s/kpc | R_bar = {s1f['r_bar_fast_ratio']:.3f} (NFW {nfw['r_bar_fast_ratio']:.3f})"
    )
    print(
        f"  Gaia DR3 13 kAU        : Permissive Newt+Trip = {s23['permissive_dr3_13kAU']['newtonian_plus_triples']:.3f} | "
        f"Strict CUFD+EFE = {s23['strict_dr3_pure_binary_13kAU']['cufd_efe_plus_residual_triples']:.3f} "
        f"({s23['strict_dr3_pure_binary_13kAU']['z_score_vs_chae2024']:+.2f} sigma vs Chae24)"
    )
    print(
        f"  Gaia DR4 66mo+RV75m/s  : Clean CUFD = {s23['preregistered_gaia_dr4_66mo_rv75ms_13kAU']['cufd_efe_clean']:.3f} vs "
        f"Newt = {s23['preregistered_gaia_dr4_66mo_rv75ms_13kAU']['newtonian_clean']:.3f} "
        f"({s23['preregistered_gaia_dr4_66mo_rv75ms_13kAU']['dr4_cufd_vs_newtonian_arbitration_sigma']:.2f} sigma)"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [CHECK] {k}: {ok}")
    print(f"  GATE 88 PASSED: {res['gate_passed']}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
