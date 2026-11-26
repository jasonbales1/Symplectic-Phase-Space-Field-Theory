"""
Standalone Verification Script for Suite [81] / Referee Gate 58:
Non-Local Kuhfuss-Zahn Turbulent Kinetic-Energy (TKE) Solar Convective Overshoot,
Chapman-Cowling / Thoul-Bahcall-Loeb Core Settling + Spiegel-Zahn Tachocline Shear +
Parker-Bahcall-Fowler PP-II Branching, and 3D Turbulent-Pressure BiSON Helioseismology (CUFD v4.6.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.solar_nonlocal_overshoot_tachocline_surface_bison import (
    run_solar_nonlocal_overshoot_tachocline_surface_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    res = run_solar_nonlocal_overshoot_tachocline_surface_benchmark(recompute=args.recompute)
    assert res["all_gate58_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0

    s1 = res["sector1_kuhfuss_zahn_nonlocal_overshoot"]
    s2 = res["sector2_burgers_settling_pbf_pturb_henyey"]
    s3 = res["sector3_pturb_noncowling_bison_helioseismology"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    f = s2["fine"]
    h = s3["gate58_pturb_noncowling_fine"]

    assert s1["homogeneous_mlt_nabla_max_abs_err"] < 1.0e-14
    assert 0.700 <= s1["gate58_nonlocal_overshoot_pe1_r_cz_over_rstar"] < s1["gate58_schwarzschild_r_cz_over_rstar"] < s1["gate56_mb22_local_mlt_r_cz_over_rstar"]
    assert f["burgers_y_mass_conservation_err"] < 1.0e-13
    assert f["burgers_z_mass_conservation_err"] < 1.0e-13
    assert h["Delta_nu_0_improvement_vs_gate56_uhz"] > 1.5
    assert s4["frozen_v45_archives_all_present"] is True
    assert s4["frozen_v45_archives_count"] == 46

    print("=" * 90)
    print("  [PASS] Suite [81] / Referee Gate 58 Verified (CUFD v4.6.0, G_bare=0, k=0)")
    print(
        f"  • Non-Local Kuhfuss-Zahn Overshoot: MLT Limit Err={s1['homogeneous_mlt_nabla_max_abs_err']:.2e}, "
        f"r_CZ/R* Gate 56 ({s1['gate56_mb22_local_mlt_r_cz_over_rstar']:.4f}) -> "
        f"Schw ({s1['gate58_schwarzschild_r_cz_over_rstar']:.4f}) -> "
        f"Pe=1 Overshoot ({s1['gate58_nonlocal_overshoot_pe1_r_cz_over_rstar']:.4f}, obs 0.7130)"
    )
    print(
        f"  • 4.57 Gyr Solar Structure: R_*/R_sun={f['r_star_over_rsun']:.4f} (G56 0.9680), "
        f"L_*/L_sun={f['l_star_over_lsun']:.4f} (G56 0.9286), T_eff={f['t_eff_k']:.1f} K, "
        f"Y_surf={f['y_surf']:.4f}, Z_surf={f['z_surf']:.5f}, X_c={f['x_center']:.4f}"
    )
    print(
        f"  • P_turb Non-Cowling BiSON: Delta_nu_0={h['Delta_nu_0_uhz']:.2f} uHz (BiSON 134.86, G56 144.21), "
        f"r_02(3180 uHz)={h['r02_at_3180_uhz']:.5f} (BiSON 0.06722, G56 0.07646), "
        f"c_s RMS(r/R_*, r/R_sun)=({f['sound_speed_rms_rel_frac_r']*100:.2f}%, {f['sound_speed_rms_rel_phys_rsun']*100:.2f}%)"
    )
    print(
        f"  • WEP={s4['max_wep_rel_err']:.2e}, Layer-0={s4['max_layer0_inversion_abs_err']:.2e}, "
        f"Frozen Archives={s4['frozen_v45_archives_count']}/46"
    )
    print("=" * 90)


if __name__ == "__main__":
    main()
