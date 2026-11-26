"""
Standalone Verification Script for Suite [79] / Referee Gate 56:
Breit-Pauli LSJ CI + Beutler-Fano Autoionizing Solar Opacity, Side-by-Side AGSS09 vs MB22
Zero-G Solar Henyey Structure & 4th-Order Non-Cowling ADIPLS BiSON Helioseismology (CUFD v4.5.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.solar_lsj_fano_opacity_mb22_helioseismology import (
    run_solar_lsj_fano_mb22_helioseismology_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    res = run_solar_lsj_fano_mb22_helioseismology_benchmark(recompute=args.recompute)
    assert res["all_gate56_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0

    s1 = res["sector1_breit_pauli_lsj_fano_opacity"]
    s2 = res["sector2_agss09_vs_mb22_solar_henyey"]
    s3 = res["sector3_noncowling_adipls_bison_helioseismology"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    f_ag = s2["agss09_branch"]["fine"]
    f_mb = s2["mb22_branch"]["fine"]
    h_mb = s3["mb22_adipls"]["fine"]

    assert s1["racah_9j_so_eigenvalue_err"] < 1.0e-14
    assert s1["mcbp_10x10_dipole_unitarity_rel_err"] < 1.0e-14
    assert s1["fano_continuum_subtracted_integral_err"] < 1.0e-12
    assert f_mb["r_cz_over_rstar"] < f_ag["r_cz_over_rstar"] < s2["gate52_agss09_uta_r_cz_over_rstar"]
    assert f_mb["sound_speed_rms_rel_vs_basu2009"] < f_ag["sound_speed_rms_rel_vs_basu2009"]
    assert s3["mb22_adipls"]["r02_med_to_fine_abs_drift"] < 2.0e-3
    assert s4["frozen_v44_archives_all_present"] is True
    assert s4["frozen_v44_archives_count"] == 41

    print("=" * 86)
    print("  [PASS] Suite [79] / Referee Gate 56 Verified (CUFD v4.5.0, G_bare=0, k=0)")
    print(
        f"  • 10x10 MCBP Fe XVII: 3C={s1['fe17_3c_cufd_ev']:.2f} eV (NIST 825.8), "
        f"f(3C)/f(3D)={s1['fe17_f3c_over_f3d_mcbp10']:.3f} (Kuhn+22 EBIT 3.55), "
        f"Fano Int Err={s1['fano_continuum_subtracted_integral_err']:.2e}"
    )
    print(
        f"  • Solar Henyey (4.57 Gyr): r_CZ/R* Gate 52 ({s2['gate52_agss09_uta_r_cz_over_rstar']:.4f}) -> "
        f"AGSS09 ({f_ag['r_cz_over_rstar']:.4f}) -> MB22 ({f_mb['r_cz_over_rstar']:.4f}, obs 0.713), "
        f"T_eff={f_mb['t_eff_k']:.1f} K, Y_surf={f_mb['y_surf']:.4f}"
    )
    print(
        f"  • Non-Cowling ADIPLS vs BiSON: r_02(3180 uHz)={h_mb['r02_at_3180_uhz']:.5f} "
        f"(BiSON n=21: {s3['bison_broomhall2009_reference']['r_02_n21_3034uhz']:.5f}), "
        f"c_s RMS={f_mb['sound_speed_rms_rel_vs_basu2009']*100:.2f}% (AGSS09: {f_ag['sound_speed_rms_rel_vs_basu2009']*100:.2f}%)"
    )
    print(
        f"  • WEP={s4['max_wep_rel_err']:.2e}, Layer-0={s4['max_layer0_inversion_abs_err']:.2e}, "
        f"Frozen Archives={s4['frozen_v44_archives_count']}/41"
    )
    print("=" * 86)


if __name__ == "__main__":
    main()
