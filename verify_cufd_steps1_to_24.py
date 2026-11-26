"""
Standalone Verifier for CUFD v4.8.0 — Suite [91] / Referee Gate 68 (CUFD Step 24):
Beyond-208Pb 2D Cylindrical (r_perp, z) Deformed Relativistic Dirac-HFB Across Rare-Earth
Rotors, Actinides & the Superheavy Island (A = 154..310), Double-Humped Reflection-Asymmetric
Fission Barriers & 254Cf SF, N=126 Po Alpha Kink, 224Ra Octupole, 229mTh Clock K_alpha & Zero-G WEP.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cufd_step24_actinide_superheavy_deformed_dirac_hfb_fission import (
    run_step24_actinide_superheavy_dirac_hfb_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Steps 1 to 24 (Suite [91] / Gate 68)")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Step 24 recomputation")
    args = parser.parse_args()

    res = run_step24_actinide_superheavy_dirac_hfb_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate68_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_deformed_2d_dirac_hfb"]
    gf = s1["grids"]["fine"]
    nf = gf["nuclei"]
    s2 = res["sector2_double_humped_fission_barriers"]
    s3 = res["sector3_alpha_ra224_th229_cosmochronology"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [91] / Referee Gate 68 (CUFD Step 24) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (2D Dirac-HFB):   Coulomb Err = {gf['coulomb_gaussian_unit_test_rel_err']:.2e} | "
        f"SO(3) Deg Err = {gf['spherical_so3_degeneracy_err_mev']:.2e} MeV | "
        f"208Pb |beta2| = {gf['pb208_spherical_beta2_abs']:.4f}"
    )
    print(
        f"  Actinides & Superheavies:  238U B = {nf['238U']['binding_mev']:.1f} MeV, beta2 = {nf['238U']['beta2']:.3f}, "
        f"R_ch = {nf['238U']['r_ch_fm']:.4f} fm | 17-Nuc AME Err = {s1['mean_ame2020_binding_rel_err_pct']:.2f}%"
    )
    print(
        f"  Sector 2 (Fission PES):    238U (B_A = {s2['nuclei']['238U']['Bf_A_inner_MeV']:.2f}, "
        f"B_B = {s2['nuclei']['238U']['Bf_B_outer_octupole_MeV']:.2f} MeV, dB_oct = -{s2['nuclei']['238U']['octupole_outer_lowering_MeV']:.2f} MeV) | "
        f"10-Barrier MAE = {s2['mean_10barrier_ripl3_abs_err_mev']:.2f} MeV"
    )
    print(
        f"  Sector 3 (Decay & Clock):  Po N=126 Kink = -{s3['po_n126_kink_log10_t12_drop_dex']:.1f} dex | "
        f"224Ra Q3 = {s3['ra224_pear_octupole']['Q3_cufd_efm3']:.0f} e fm^3 ({s3['ra224_pear_octupole']['pull_sigma']:+.2f}s) | "
        f"229mTh K_alpha = {s3['th229m_nuclear_clock']['K_alpha_sensitivity']:.0f}"
    )
    print(
        f"  Sector 4 (WEP & Archives): WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.7 = {s4['frozen_v47_archive_check']['verified_count']}/56"
    )


if __name__ == "__main__":
    main()
