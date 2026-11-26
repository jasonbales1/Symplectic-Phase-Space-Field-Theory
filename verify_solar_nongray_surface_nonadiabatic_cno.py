"""
Standalone Reproducibility Verifier for CUFD v4.7.0 Suite [87] / Referee Gate 64:
Differential Non-Gray Hopf-Chandrasekhar Solar Atmosphere, Non-Adiabatic Radiative +
Modal Turbulent-Pressure BiSON Pulsation, and Coupled PP/CNO + 3-Flavor MSW Solar Neutrinos.

Usage:
    python -B verify_solar_nongray_surface_nonadiabatic_cno.py
    python -B verify_solar_nongray_surface_nonadiabatic_cno.py --recompute
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cufd.benchmarks.solar_nongray_surface_nonadiabatic_cno_neutrinos import (
    ARCHIVE_PATH,
    run_solar_nongray_surface_nonadiabatic_cno_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD Suite [87] / Referee Gate 64")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 3-grid continuum archive live")
    args = parser.parse_args()

    res = run_solar_nongray_surface_nonadiabatic_cno_benchmark(recompute=args.recompute)
    raw = ARCHIVE_PATH.read_bytes()
    if b"\r\n" in raw:
        print("FAIL: CRLF detected in solar_nongray_surface_nonadiabatic_cno_continuum_results.json", file=sys.stderr)
        return 1
    if not res.get("gate_passed", False):
        print(f"FAIL: Gate 64 checks failed: {res.get('gate_checks')}", file=sys.stderr)
        return 1

    s1 = res["sector1_hopf_elsasser_solar_henyey"]["gate58_vs_gate64_comparison"]
    s2 = res["sector2_unno_spiegel_houdek_bison_pulsation"]
    s3 = res["sector3_coupled_pp_cno_msw_neutrinos"]["fine"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    flx = s3["fluxes_1au"]
    pee = s3["msw_survival_probabilities"]
    pls = s3["post_solve_pulls_sigma"]

    print("=" * 94)
    print("  [PASS] Suite [87] / Referee Gate 64 (Non-Gray Hopf Sun + Non-Adiabatic BiSON + CNO/MSW) Verified")
    print("=" * 94)
    print(
        f"  Sector 1 (Hopf+UV Sun):     R_*/R_sun: {s1['r_star_over_rsun_gate58']:.4f} -> {s1['r_star_over_rsun_gate64']:.4f} | "
        f"cs_RMS(R_sun): {s1['cs_rms_phys_rsun_pct_gate58']:.2f}% -> {s1['cs_rms_phys_rsun_pct_gate64']:.2f}% | "
        f"P_phot = {s1['p_phot_pa_gate64']:.1f} Pa ({s1['dz_hopf_atm_km_gate64']:.0f} km)"
    )
    print(
        f"  Sector 2 (Unno+Houdek):     Delta_nu_0: {s2['Delta_nu_0_gate58_uhz']:.2f} -> {s2['Delta_nu_0_gate64_fine_uhz']:.2f} uHz "
        f"(BiSON {s2['bison_23yr_reference']['Delta_nu_0_n21_uhz']:.2f} uHz, -{s2['Delta_nu_0_error_reduction_vs_gate58_pct']:.1f}% err) | "
        f"r_02(3050) = {s2['grids']['fine']['r02_at_3050_uhz']:.5f}"
    )
    print(
        f"  Sector 3a (Solar Fluxes):   pp={flx['pp_1e10_cm2_s']:.3f}e10 ({pls['pp_flux_pull']:+.2f}s), "
        f"7Be={flx['Be7_1e9_cm2_s']:.2f}e9 ({pls['Be7_flux_pull']:+.2f}s), "
        f"8B={flx['B8_1e6_cm2_s']:.2f}e6 ({pls['B8_flux_pull']:+.2f}s), "
        f"CNO={flx['CNO_total_1e8_cm2_s']:.2f}e8 ({pls['CNO_flux_pull']:+.2f}s)"
    )
    print(
        f"  Sector 3b (3-Flavor MSW):   P_ee(pp)={pee['Pee_pp']:.4f} ({pls['Pee_pp_pull']:+.2f}s), "
        f"P_ee(7Be)={pee['Pee_Be7_862keV']:.4f} ({pls['Pee_Be7_pull']:+.2f}s), "
        f"P_ee(8B)={pee['Pee_B8_highE']:.4f} ({pls['Pee_B8_sno_pull']:+.2f}s)"
    )
    print(
        f"  Sector 4 (WEP & Archives):  WEP = {s4['max_wep_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_err']:.2e} | "
        f"Frozen v4.6 = {s4['frozen_v46_archive_check']['verified_count']}/51"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
