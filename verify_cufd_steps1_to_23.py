"""
Standalone Verifier for CUFD v4.7.0 — Suite [86] / Referee Gate 63 (CUFD Step 23):
Microscopic Self-Consistent HFB + QRPA-GSC Shell Densities, Bertozzi-Horowitz Relativistic
Spin-Orbit Electromagnetic & Weak-Neutral Currents, 2D Kramers-Kronig Dispersive gamma-Z Box,
and Grazing-Converged Post-YRW 45-Digit Kummer-Tricomi Dirac Partial-Wave DWBA PVES.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cufd_step23_hfb_spin_orbit_gammaz_dwba_pves import (
    run_step23_hfb_spin_orbit_gammaz_dwba_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Steps 1 to 23 (Suite [86] / Gate 63)")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Step 23 recomputation")
    args = parser.parse_args()

    res = run_step23_hfb_spin_orbit_gammaz_dwba_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate63_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_hfb_qrpa_gsc_shells"]["grids"]["fine"]
    s2 = res["sector2_horowitz_spin_orbit_summary"]
    s3 = res["sector3_dispersive_gammaz_and_dwba_pves"]
    post = s3["post_solve_confrontation"]
    abl = s3["four_stage_ablation_ladder"]
    p2 = s3["mesa_p2_155MeV_blind_predictions"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 94)
    print("  [PASS] Suite [86] / Referee Gate 63 (CUFD Step 23) Verified (k = 0, G_bare = 0)")
    print("=" * 94)
    print(
        f"  Sector 1 (HFB + QRPA-GSC):  Norm Err = {s1['max_particle_norm_rel_err']:.2e} | "
        f"48Ca-40Ca dR_ch: HF {s1['ca48_minus_ca40_rch_hf_only_fm']:+.4f} -> GSC+SO {s1['ca48_minus_ca40_rch_full_gsc_so_fm']:+.4f} fm"
    )
    print(
        f"  Sector 2 (Horowitz SO):     48Ca dR_ch^SO = {s2['48Ca']['dr_ch_so_fm']:+.4f} fm, "
        f"dR_wk^SO = {s2['48Ca']['dr_wk_so_fm']:+.4f} fm | 208Pb dR_wk^SO = {s2['208Pb']['dr_wk_so_fm']:+.4f} fm "
        f"(Neutrality = {s1['max_so_neutrality_rel_err']:.2e})"
    )
    print(
        f"  Sector 3 (Box_gZ & DWBA):   Qweak Q_W^p = {post['Qweak_1H_1p16GeV']['qw_p_cufd']:.5f} ({post['Qweak_1H_1p16GeV']['pull_sigma']:+.2f}s) | "
        f"Z->0 Born Err = {s3['production_z_to_0_born_rel_err']:.2e}"
    )
    print(
        f"  4-Stage CREX 48Ca (A->D):   {abl['CREX_48Ca_ppb']['stage_A_frozen_step22_pre_yrw_2pF']:.1f} -> "
        f"{abl['CREX_48Ca_ppb']['stage_B_post_yrw_grazing_2pF']:.1f} -> "
        f"{abl['CREX_48Ca_ppb']['stage_C_microscopic_hfb_gsc_nlj_nospin']:.1f} -> "
        f"{abl['CREX_48Ca_ppb']['stage_D_full_hfb_gsc_horowitz_so_gammaz']:.1f} ppb ({post['CREX_48Ca']['apv_step23_pull_sigma']:+.2f}s)"
    )
    print(
        f"  4-Stage PREX-2 208Pb (A->D):{abl['PREX2_208Pb_ppb']['stage_A_frozen_step22_pre_yrw_2pF']:.1f} -> "
        f"{abl['PREX2_208Pb_ppb']['stage_B_post_yrw_grazing_2pF']:.1f} -> "
        f"{abl['PREX2_208Pb_ppb']['stage_C_microscopic_hfb_gsc_nlj_nospin']:.1f} -> "
        f"{abl['PREX2_208Pb_ppb']['stage_D_full_hfb_gsc_horowitz_so_gammaz']:.1f} ppb ({post['PREX2_208Pb']['apv_step23_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Blind MESA P2 (155 MeV):    1H={p2['1H_20deg_apv_ppb']:.2f}, 12C={p2['12C_22deg_apv_dwba_ppb']:.1f}, "
        f"48Ca={p2['48Ca_25deg_apv_dwba_ppb']:.1f}, 208Pb={p2['208Pb_20deg_apv_dwba_ppb']:.1f} ppb"
    )
    print(
        f"  Sector 4 (WEP & Archives):  WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.6 = {s4['frozen_v46_archive_check']['verified_count']}/51"
    )


if __name__ == "__main__":
    main()
