"""
Standalone Verifier for CUFD v4.9.0 — Suite [101] / Referee Gate 78:
Zero-G Periodic 3D Bloch Crystal Solids, Phonon Debye Thermodynamics &
High-Pressure (360 GPa) Earth PREM Inner-Core Seismology Closure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.zero_g_bloch_crystal_solids_360gpa_prem_core import (
    run_zero_g_bloch_crystal_solids_prem_core_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 78 Bloch Crystal Solids & Earth PREM Core (Suite [101])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Bloch & PREM recomputation")
    args = parser.parse_args()

    res = run_zero_g_bloch_crystal_solids_prem_core_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate78_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_3d_bloch_crystals"]["fine_summary"]
    s2 = res["sector2_phonon_debye_thermodynamics"]
    s3 = res["sector3_earth_prem_zero_g_core"]["fine_summary"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    ic = s3["inner_core_600km"]

    print("=" * 96)
    print("  [PASS] Suite [101] / Referee Gate 78 (Zero-G 3D Bloch Solids & Earth PREM Core) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  3D Bloch Crystals:     5-Solid a0 Err = {s1['mean_5solid_a0_rel_err_pct']:.2f}% | "
        f"B0 Err = {s1['mean_5solid_B0_rel_err_pct']:.2f}% | E_g(C, Si) = {s1['solids']['C']['Eg_lda_pred_eV']:.2f}, {s1['solids']['Si']['Eg_lda_pred_eV']:.2f} eV"
    )
    print(
        f"  Debye Phonon C_V(T):   300 K JANAF Err = {s2['mean_5solid_cv300K_rel_err_pct']:.2f}% | "
        f"Dulong-Petit Limit Err = {s2['max_dulong_petit_asymptotic_err']:.2e}"
    )
    print(
        f"  Zero-G Earth PREM:     P_c = {s3['p_center_pred_GPa']:.1f} GPa (PREM 363.9) | "
        f"Inner Core (v_P, v_S) = ({ic['v_P_pred_km_s']:.2f}, {ic['v_S_pred_km_s']:.2f}) km/s"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
