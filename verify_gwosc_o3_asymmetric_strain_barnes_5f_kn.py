"""
Standalone Verifier for CUFD v4.6.0 — Suite [84] / Referee Gate 61:
Direct Live Multi-Detector O3 GWOSC Strain Confrontation (GW190412, GW190814, GW200115_042309;
24 SHA-256-Verified GWOSC Files), Barnes et al. (2016) 4-Channel Thermalization & Open-5f
Actinide 2D 64-Group Non-LTE AT2017gfo Kilonova (F210-F213).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.gwosc_o3_asymmetric_strain_barnes_5f_kilonova import (
    run_gwosc_o3_asymmetric_strain_barnes_5f_kn_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Suite [84] / Referee Gate 61")
    parser.add_argument("--recompute", action="store_true", help="Force full O3 GWOSC + 5f kilonova recomputation")
    args = parser.parse_args()

    res = run_gwosc_o3_asymmetric_strain_barnes_5f_kn_benchmark(recompute=args.recompute)
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate61_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    ev = res["sector1_live_o3_gwosc_strain"]["live_o3_events"]
    bz = res["sector2_barnes2016_thermalization"]["grids"]["fine"]
    s3 = res["sector3_5f_actinide_at2017gfo_kilonova"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 92)
    print("  [PASS] Suite [84] / Referee Gate 61 Verified (k = 0, G_bare = 0, 24/24 GWOSC SHA-256)")
    print("=" * 92)
    print(
        f"  Sector 1 (Live O3 GWOSC):   GW190412 SNR={ev['GW190412']['snr_network_multimode']:.2f} "
        f"(dSNR^2={ev['GW190412']['delta_rho_sq_live_strain']:+.2f}) | "
        f"GW190814 SNR={ev['GW190814']['snr_network_multimode']:.2f} "
        f"(dSNR^2={ev['GW190814']['delta_rho_sq_live_strain']:+.2f}) | "
        f"GW200115 SNR={ev['GW200115_042309']['snr_network_multimode']:.2f} "
        f"(dSNR^2={ev['GW200115_042309']['delta_rho_sq_live_strain']:+.2f})"
    )
    print(
        f"  Sector 2 (Barnes 4-Ch):     Eq 7d f_therm {bz['equatorial_red']['f_therm_2ch_7d']:.3f} -> "
        f"{bz['equatorial_red']['f_therm_7d']:.3f} | 10d alpha+254Cf boost = "
        f"{bz['equatorial_red']['barnes_4ch_over_2ch_boost_10d']:.3f}x"
    )
    print(
        f"  Sector 3 (Open-5f KN):      511-pt Villar RMS = {s3['villar_511pt_allfilter_rms_mag']:.3f} mag | "
        f"Waxman = {s3['waxman_rms_log10_lbol_dex']:.3f} dex | "
        f"10d K_s brightening = {s3['late_nir_10d_ks_ablation']['ks_10d_brightening_mag']:+.3f} mag"
    )
    print(
        f"  Sector 4 (WEP & Archives):  WEP = {s4['max_wep_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_abs_err']:.2e} | "
        f"Frozen v4.5 = {s4['frozen_v45_archives_count']}/46"
    )


if __name__ == "__main__":
    main()
