"""
Standalone Verifier for CUFD v4.9.0 — Suite [99] / Referee Gate 76:
Relativistic Heavy & Superheavy Atomic Electronic Tower (Z = 2..118), Strong-Field
Bound-State QED in U^91+ / U^89+, Atomic Parity Violation & 4f/5f Kilonova Opacity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.relativistic_atomic_tower_dhfb_qed_apv_4f5f import (
    run_relativistic_atomic_tower_dhfb_qed_apv_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 76 Relativistic Atomic Tower (Suite [99])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid RDHF+B+QED recomputation")
    args = parser.parse_args()

    res = run_relativistic_atomic_tower_dhfb_qed_apv_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate76_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_periodic_table_rdhf_breit"]["fine_summary"]
    s2 = res["sector2_strong_field_qed_uranium"]
    s3 = res["sector3_apv_kingplot_and_4f5f_slater"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [99] / Referee Gate 76 (Relativistic Atomic Tower Z=2..118) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Periodic Table IPs:    15-Elem Mean Err = {s1['mean_15element_ip_rel_err_pct']:.2f}% | "
        f"Au Contraction = +{s1['gold_relativistic_contraction_shift_ev']:.2f} eV | Og 7p SO = {s1['og118_7p_spin_orbit_splitting_ev']:.2f} eV"
    )
    print(
        f"  Strong-Field QED U91+: 1s Lamb = {s2['u91_1s_total_lamb_shift_pred_ev']:.2f} eV "
        f"({s2['u91_1s_gsi_pull_sigma']:+.2f}s vs GSI 468 +/- 13 eV) | Sommerfeld BVP err = {s2['point_dirac_bvp_rel_err']:.2e}"
    )
    print(
        f"  APV & 4f/5f Opacity:   133Cs Q_W = {s3['cs133_qw_cufd_pred']:.3f} ({s3['cs133_apv_pull_sigma']:+.2f}s) | "
        f"AT2017gfo Villar-511 = {s3['at2017gfo_villar511_gate74_schematic_mag']:.3f} -> {s3['at2017gfo_villar511_rdhf_4f5f_updated_mag']:.3f} mag"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
