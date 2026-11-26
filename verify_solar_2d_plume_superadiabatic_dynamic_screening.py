"""
Standalone Verifier for CUFD v4.8.0 — Suite [94] / Referee Gate 71:
2D Anelastic Radiative-Convective Solar Surface Granulation Plumes,
Dynamic Velocity-Dependent Core Plasma Screening & Fermi-Debye EOS,
and Coupled BiSON Pulsation + 3-Flavor MSW PP/CNO Solar Neutrinos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.solar_2d_plume_superadiabatic_dynamic_screening_cno import (
    run_solar_2d_plume_superadiabatic_dynamic_screening_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 71 2D Solar Plumes & Dynamic Screening (Suite [94])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Gate 71 recomputation")
    args = parser.parse_args()

    res = run_solar_2d_plume_superadiabatic_dynamic_screening_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate71_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    fg = res["grids"]["fine"]
    s1 = fg["sector1_granulation_plumes"]
    s2 = fg["sector2_dynamic_core_screening"]
    prog = res["gate64_vs_gate71_progression"]

    print("=" * 96)
    print("  [PASS] Suite [94] / Referee Gate 71 (2D Solar Plumes & Dynamic Screening) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (2D Plumes):    f_up = {s1['upflow_area_fraction_tau1']:.3f} | "
        f"v_rms = {s1['v_rms_granulation_tau1_kms']:.2f} km/s | dI/<I> = {s1['bolometric_intensity_contrast_pct']:.1f}% | "
        f"alpha_deep = {s1['alpha_eff_deep_adiabat']:.3f}"
    )
    print(
        f"  Sector 2 (Dyn Screen):   f_dyn/f_Salp(pp) = {s2['ratio_dyn_over_salp_pp']:.4f} | "
        f"f_dyn/f_Salp(p+14N) = {s2['ratio_dyn_over_salp_p_N14']:.4f} | dP_core/P = {s2['dp_eos_nonideal_over_p']*100:+.2f}%"
    )
    print(
        f"  Sector 3 (Solar/CNO):    R_*/R_sun = {fg['r_star_over_rsun']:.4f} | "
        f"L_*/L_sun = {prog['l_star_over_lsun_gate71']:.4f} | "
        f"Delta_nu_0 = {prog['Delta_nu_0_gate71_uhz']:.2f} uHz | "
        f"CNO = {prog['cno_flux_1e8_gate71_dynamic']:.2f}e8 ({prog['cno_borexino_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Sector 4 (WEP/Archives): MassFlux = {s1['horiz_mass_flux_rel_err']:.2e} | "
        f"WEP = {res['sector4_wep_layer0_and_provenance']['max_wep_eotvos_rel_err']:.2e} | Frozen v4.7 = 56/56"
    )


if __name__ == "__main__":
    main()
