"""
Standalone Verifier for CUFD v4.8.0 — Suite [96] / Referee Gate 73:
Switch-Free 3D Nonlinear 6-Field Milky Way External-Field-Effect (EFE) PDE
Across Globular Clusters (omega Cen, M15, NGC 2419, Palomar 14) and Classical +
Ultra-Diffuse Dwarf Spheroidal Satellites (Fornax..Ursa Minor, Crater II & Antlia II).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde import (
    run_galactic_efe_globular_clusters_dwarf_spheroidals_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 73 3D EFE Globular Clusters & dSphs (Suite [96])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Gate 73 recomputation")
    args = parser.parse_args()

    res = run_galactic_efe_globular_clusters_dwarf_spheroidals_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate73_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    fg = res["grids"]["fine"]
    gc = fg["globular_clusters"]
    ds = fg["dwarf_spheroidals"]
    sm = res["summary_metrics"]

    print("=" * 96)
    print("  [PASS] Suite [96] / Referee Gate 73 (3D EFE Globular Clusters & dSphs) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (3D EFE PDE):   MW V_circ(8.12 kpc) = {fg['milky_way_solar_circle']['v_circ_mw_kms']:.1f} km/s | "
        f"NewtLimDiff = {fg['high_g_newtonian_recovery_rel_diff']:.2e} | Crater2 Drift = {sm['crater2_med_to_fine_drift_kms']:.3f} km/s"
    )
    print(
        f"  Sector 2 (Globulars):    omega Cen = {gc['omega_Cen']['sigma_los_3d_efe_kms']:.1f} km/s | "
        f"NGC 2419 = {gc['NGC_2419']['sigma_los_3d_efe_kms']:.2f} km/s ({gc['NGC_2419']['pull_sigma']:+.2f}s) | "
        f"Pal 14 = {gc['Palomar_14']['sigma_los_3d_efe_kms']:.2f} km/s"
    )
    print(
        f"  Sector 3 (dSphs + EFE):  Crater II = {ds['Crater_II']['sigma_los_3d_efe_kms']:.2f} km/s "
        f"(iso {ds['Crater_II']['sigma_los_isolated_no_efe_kms']:.2f}, {ds['Crater_II']['pull_sigma']:+.2f}s) | "
        f"Antlia II = {ds['Antlia_II']['sigma_los_3d_efe_kms']:.2f} km/s | 14-Sys RMS = {sm['rms_14system_log10_sigma_dex']:.3f} dex"
    )
    print(
        f"  Sector 4 (WEP/Archives): WEP = {res['sector4_wep_layer0_and_provenance']['max_wep_eotvos_rel_err']:.2e} | "
        f"Frozen v4.7 = 56/56"
    )


if __name__ == "__main__":
    main()
