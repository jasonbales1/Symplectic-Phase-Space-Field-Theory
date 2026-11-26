"""
Standalone Verifier for CUFD v4.9.0 — Suite [105] / Referee Gate 82:
Post-Merger 2D Axisymmetric Viscous + Neutrino + 4He-Recombination Torus Outflow
and LVK O4a GW230529_181500 Lower-Mass-Gap NSBH Confrontation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529 import (
    run_bns_viscous_torus_lvk_o4a_gw230529_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 82 2D Viscous Torus & LVK O4a GW230529 (Suite [105])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid 2D torus recomputation")
    args = parser.parse_args()

    res = run_bns_viscous_torus_lvk_o4a_gw230529_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate82_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_2d_viscous_neutrino_torus"]["fine_summary"]
    s23 = res["sector2_and_3_lvk_o4a_gw230529"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [105] / Referee Gate 82 (2D Viscous Torus & LVK O4a GW230529) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  2D Viscous Torus Wind: M_wind = {s1['m_wind_ejected_msun']:.4f} M_sun (f_w = {s1['f_wind_unbound_fraction']:.3f}) | "
        f"<v_w>/c = {s1['v_wind_rms_over_c']:.3f} | Y_e in [{s1['ye_equatorial_midplane']:.2f}, {s1['ye_polar_funnel']:.2f}]"
    )
    print(
        f"  LVK O4a GW230529:      3.6 + 1.4 M_sun -> tilde_Lambda = {s23['lambda_tilde_cufd_pred']:.1f} (< 650) | "
        f"M_disk = {s23['remnant_disk_mass_foucart2018_msun']:.4f} M_sun | dPhi = {s23['max_inspiral_phase_dephasing_20_900Hz_rad']:.3f} rad"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
