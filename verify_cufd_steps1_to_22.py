"""
Standalone Verifier for CUFD v4.6.0 — Suite [83] / Referee Gate 60 (CUFD Step 22):
Ab-Initio Chiral 2-Body Axial Gamow-Teller Currents (A = 3..100), Relativistic Dirac DWBA
Parity-Violating Electron Scattering (CREX 48Ca & PREX-2 208Pb), and Solar p(p,e+nu)d S_11(0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cufd_step22_axial_2b_gt_dwba_crex_prex2 import (
    run_step22_axial_2b_gt_dwba_crex_prex2_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Steps 1 to 22 (Suite [83] / Gate 60)")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Step 22 recomputation")
    args = parser.parse_args()

    res = run_step22_axial_2b_gt_dwba_crex_prex2_benchmark(recompute=args.recompute)
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate60_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_chiral_2b_axial_gamow_teller"]
    g1f = s1["grids"]["fine"]
    s2 = res["sector2_dirac_dwba_crex_prex2"]
    cf = s2["crex_48Ca_grids"]["fine"]
    pf = s2["prex2_208Pb_grids"]["fine"]
    pves = s2["post_solve_jlab_confrontation"]
    s3 = res["sector3_chiral_pp_s11_and_bbn"]
    p360 = s3["grids"]["fine"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 90)
    print("  [PASS] Suite [83] / Referee Gate 60 (CUFD Step 22) Verified (k = 0, G_bare = 0)")
    print("=" * 90)
    print(
        f"  Sector 1 (Chiral 2B Axial GT): 3H E_1^A/sqrt(3) = {g1f['tritium_3H']['e1a_red_over_sqrt3_1b_plus_2b']:.4f} "
        f"(+{100.0*g1f['tritium_3H']['delta_2b_total_rel']:.2f}% 2B) | "
        f"q_GT(48Ca={g1f['nuclei_quenching']['pf_48Ca']['q_gt_total_derived']:.3f}, "
        f"90Zr={g1f['nuclei_quenching']['g9_90Zr']['q_gt_total_derived']:.3f}, "
        f"100Sn={g1f['nuclei_quenching']['g9_100Sn']['q_gt_total_derived']:.3f})"
    )
    print(
        f"  Sector 2 (Dirac DWBA PVES):    CREX 48Ca = {cf['apv_dwba_ppb']:.1f} ppb "
        f"(PWBA {cf['apv_pwba_ppb']:.1f}, pull {pves['CREX_48Ca']['apv_dwba_pull_sigma']:+.2f}s) | "
        f"PREX-2 208Pb = {pf['apv_dwba_ppb']:.1f} ppb "
        f"(PWBA {pf['apv_pwba_ppb']:.1f}, pull {pves['PREX2_208Pb']['apv_dwba_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Sector 3 (Solar pp & BBN):     S_11(0) = {p360['s11_0_1b_plus_2b_kevb']:.3e} keV b "
        f"(+{100.0*p360['delta_2b_pp_rel']:.2f}% 2B) | "
        f"Y_p = {s3['stiff_radau_bbn_10state']['Y_p']:.5f}, 10^5 D/H = {s3['stiff_radau_bbn_10state']['D_over_H_1e5']:.3f}"
    )
    print(
        f"  Sector 4 (WEP & 46 Archives):  WEP = {s4['max_wep_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_abs_err']:.2e} | "
        f"Frozen v4.5 = {s4['frozen_v45_archives_count']}/46"
    )


if __name__ == "__main__":
    main()
