"""
Standalone Verification Script for Suite [80] / Referee Gate 57:
3D Two-Moment (M1 Minerbo) Post-Merger Neutrino Transport, J-Resolved Open-4f Lanthanide
Non-LTE AT2017gfo Kilonova & Odd/Higher Spin-Weighted GW Multipoles (Zero Dipole, CUFD v4.5.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.bns_m1_neutrino_4f_lanthanide_odd_multipole_gw import (
    run_bns_m1_neutrino_4f_lanthanide_odd_gw_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    res = run_bns_m1_neutrino_4f_lanthanide_odd_gw_benchmark(recompute=args.recompute)
    assert res["all_gate57_passed"] is True, f"Failed checks: {res['gate_checks']}"
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0

    s1 = res["sector1_3d_m1_minerbo_neutrino_ye"]
    s2 = res["sector2_j_resolved_4f_lanthanide_kilonova"]
    s3 = res["sector3_odd_gw_multipoles_and_zero_dipole"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    f_m1 = s1["fine"]
    vil = s2["villar_photometry_comparison"]
    wax = s2["waxman_bolometric_comparison"]
    wat = s2["watson_sr_ii_comparison"]
    o3a = s3["o3a_odd_multipole_benchmarks"]
    loc_gw = s3["local_gwosc_asymmetric_and_highmass_events"]

    assert s1["minerbo_hyperbolicity_and_trace"]["strictly_causal_and_hyperbolic"] is True
    assert f_m1["ye_polar_blue"] > 0.28 and f_m1["ye_equatorial_red"] < 0.22
    assert vil["villar_511pt_allfilter_rms_mag"] < 1.35
    assert s3["zero_dipole_and_orthonormality"]["h11_dipole_over_h22_cufd"] < 1.0e-15
    assert s3["gwosc_15file_sha256_manifest"]["all_sha256_verified"] is True
    assert s4["frozen_v44_archives_all_present"] is True
    assert s4["frozen_v44_archives_count"] == 41

    print("=" * 90)
    print("  [PASS] Suite [80] / Referee Gate 57 Verified (CUFD v4.5.0, G_bare=0, k=0)")
    print(
        f"  • 3D M1 Minerbo Neutrino Transport (40^3, g_A=1.2599): Y_e(polar)={f_m1['ye_polar_blue']:.4f} "
        f"(X_lan={f_m1['x_lan_polar_blue']:.4f}, X_Sr={f_m1['x_sr_polar_blue']:.4f}) vs "
        f"Y_e(eq)={f_m1['ye_equatorial_red']:.4f} (X_lan={f_m1['x_lan_equatorial_red']:.4f}), |lam|/c<=1.0"
    )
    print(
        f"  • J-Resolved Open-4f AT2017gfo ({s2['j_resolved_4f_atomic_catalog']['n_j_resolved_e1_lines']} E1 lines): "
        f"Villar-511 RMS={vil['villar_511pt_allfilter_rms_mag']:.3f} mag, "
        f"Waxman L_bol RMS={wax['rms_log10_lbol_dex']:.3f} dex, Sr II={wat['trough_wavelength_1p43d_A']:.0f} A"
    )
    print(
        f"  • Odd/Higher GW Multipoles & Zero Dipole: |h_11/h_22|={s3['zero_dipole_and_orthonormality']['h11_dipole_over_h22_cufd']:.2e}, "
        f"GW190521 SNR={loc_gw['GW190521']['snr_network_multimode']:.2f}, "
        f"GW190412 rho_33={o3a['GW190412']['rho33_orthogonal_cufd']:.2f} ({o3a['GW190412']['rho33_pull_sigma']:+.2f}sig), "
        f"GW190814 rho_33={o3a['GW190814']['rho33_orthogonal_cufd']:.2f} ({o3a['GW190814']['rho33_pull_sigma']:+.2f}sig)"
    )
    print(
        f"  • WEP={s4['max_wep_rel_err']:.2e}, Layer-0={s4['max_layer0_inversion_abs_err']:.2e}, "
        f"GWOSC=15/15, Frozen Archives={s4['frozen_v44_archives_count']}/41"
    )
    print("=" * 90)


if __name__ == "__main__":
    main()
