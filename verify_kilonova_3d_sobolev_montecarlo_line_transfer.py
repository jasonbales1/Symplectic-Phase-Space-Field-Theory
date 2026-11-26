"""
Standalone Verifier for CUFD v4.8.0 — Suite [97] / Referee Gate 74:
3D Non-Axisymmetric Homologous Comoving-Frame Sobolev Monte Carlo Line Transfer,
Lucy Macro-Atom 4f/5f Fluorescence, and Stokes (I, Q, U) AT2017gfo Polarimetry.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.kilonova_3d_sobolev_montecarlo_line_transfer import (
    run_kilonova_3d_sobolev_montecarlo_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 74 3D Sobolev Monte Carlo Kilonova (Suite [97])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid 3D Monte Carlo recomputation")
    args = parser.parse_args()

    res = run_kilonova_3d_sobolev_montecarlo_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate74_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s2 = res["sector2_3d_montecarlo_grids_and_polarimetry"]
    s3 = res["sector3_at2017gfo_confrontation"]
    cov = s3["covino_vlt_fors2_polarimetry"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [97] / Referee Gate 74 (3D Sobolev Monte Carlo Kilonova) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Villar-511 Photometry: 3D-MC = {s3['villar_511pt_allfilter_rms_mag_3d_mc']:.3f} mag | "
        f"No-Fluor = {s2['no_fluorescence_ablation_villar_511pt_rms_mag']:.3f} mag | "
        f"Gate 67 2D = {s3['villar_511pt_allfilter_rms_mag_gate67_2d_64grp']:.3f} mag"
    )
    print(
        f"  Waxman-16 & Watson:    |Delta log10 L_bol| = {s3['waxman_16epoch_mean_abs_dex_3d_mc']:.3f} dex | "
        f"Sr II Trough = {s3['watson_sr_ii_1p43d']['trough_wavelength_A']:.1f} A"
    )
    print(
        f"  Stokes Polarimetry:    P_ej(22deg,1.46d) = {cov['intrinsic_ejecta_22deg_1p46d_pct']:.3f}% | "
        f"P_ej(90deg) = {cov['intrinsic_ejecta_90deg_1p46d_pct']:.3f}% | "
        f"VLT FORS2 Pull = {cov['pull_sigma']:+.2f}s"
    )
    print(
        f"  Conservation & WEP:    Packet dE/E = {s4['max_cmf_packet_energy_rel_err']:.2e} | "
        f"WEP = {s4['max_wep_eotvos_rel_err']:.2e} | Frozen v4.7 = {s4['frozen_v47_archives_verified']}/56"
    )


if __name__ == "__main__":
    main()
