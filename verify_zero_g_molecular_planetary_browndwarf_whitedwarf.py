"""
Standalone Verifier for CUFD v4.8.0 — Suite [93] / Referee Gate 70:
Zero-G Molecular-to-White-Dwarf Midrange Matter Bridge Across 57 Decades in Mass
(2D Prolate-Spheroidal H2+/H2 Covalent Bond, Cold Planetary Interiors & Jupiter Turnover,
Brown-Dwarf DBMM/HBMM, and Relativistic Salpeter-Hamada White-Dwarf Sequence & Redshifts).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.zero_g_molecular_planetary_browndwarf_whitedwarf_bridge import (
    run_zero_g_molecular_planetary_browndwarf_whitedwarf_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 70 Midrange Matter Bridge (Suite [93])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Gate 70 recomputation")
    args = parser.parse_args()

    res = run_zero_g_molecular_planetary_browndwarf_whitedwarf_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate70_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_molecular_covalent_bridge"]["grids"]["fine"]
    s2 = res["sector2_cold_planetary_interiors"]["grids"]["fine"]
    s3 = res["sector3_brown_dwarf_minimum_masses"]["grids"]["fine"]
    s4 = res["sector4_white_dwarfs_and_wep"]["grids"]["fine"]

    print("=" * 96)
    print("  [PASS] Suite [93] / Referee Gate 70 (Midrange Matter Bridge) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (H2+ & H2):     H2+ D_e = {s1['H2_plus']['D_e_eV']:.5f} eV | "
        f"H2 R_e = {s1['H2_covalent']['R_e_angstrom']:.4f} A, D_e = {s1['H2_covalent']['D_e_eV']:.3f} eV, "
        f"omega_e = {s1['H2_covalent']['omega_e_cm_inv']:.1f} cm^-1"
    )
    print(
        f"  Sector 2 (Planets):      Earth R = {s2['planets']['Earth']['radius_km']:.1f} km, "
        f"P_c = {s2['planets']['Earth']['p_center_gpa']:.1f} GPa | "
        f"Jupiter R = {s2['planets']['Jupiter']['radius_km']:.0f} km | "
        f"8-Planet Mean Err = {s2['mean_8planet_radius_rel_err_pct']:.2f}%"
    )
    print(
        f"  Sector 3 (Brown Dwarfs): M_DBMM = {s3['M_DBMM_MJup_cufd']:.2f} M_J ({s3['M_DBMM_pull_sigma']:+.2f}s) | "
        f"M_HBMM = {s3['M_HBMM_Msun_cufd']:.4f} M_sun ({s3['M_HBMM_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Sector 4 (White Dwarfs): M_max = {s4['m_chandrasekhar_salpeter_msun']:.3f} M_sun | "
        f"Sirius B v_grav = {s4['white_dwarfs']['Sirius_B']['v_grav_cufd_kms']:.2f} km/s "
        f"({s4['white_dwarfs']['Sirius_B']['v_grav_pull_sigma']:+.2f}s) | "
        f"WEP = {s4['max_wep_eotvos_rel_err']:.2e}"
    )


if __name__ == "__main__":
    main()
