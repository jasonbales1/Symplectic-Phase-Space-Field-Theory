"""
Standalone Verification Script for Suite [77] / Referee Gate 54:
Explicit Wetterich FRG Derivation of the 6-Field Action, Hubbard-Stratonovich
1PI Equivalence & Ostrogradsky-Ghost-Free Positivity (CUFD v4.5.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.wetterich_frg_6field_action_derivation import (
    run_wetterich_frg_6field_action_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    res = run_wetterich_frg_6field_action_benchmark(recompute=args.recompute)
    assert res["all_gate54_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0

    s1 = res["sector1_wetterich_frg_flow"]
    s2 = res["sector2_hubbard_stratonovich_6field_equivalence"]
    s3 = res["sector3_hamiltonian_positivity_sparc_xcop"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    assert s1["regulator_max_spread"] < 1.0e-10
    assert s1["debye_bose_frg_qhat_max_rel_err"] < 1.0e-12
    assert s2["max_1pi_vs_6field_rel_err_fine"] < 1.0e-12
    assert s2["minimality_audit"]["ostrogradsky_ghost_modes"] == 0
    assert s3["convexity_and_hyperbolicity_100x100"]["strictly_elliptic_and_ghost_free"] is True
    assert s3["sparc_and_xcop_1pi_verification"]["n_xcop_clusters_verified"] == 12
    assert s4["frozen_v44_archives_all_present"] is True
    assert s4["frozen_v44_archives_count"] == 41

    print("=" * 82)
    print("  [PASS] Suite [77] / Referee Gate 54 Verified (CUFD v4.5.0, G_bare=0, k=0)")
    print(
        f"  • Wetterich FRG (140.7 e-folds, G_bare=0): 3-Reg Spread={s1['regulator_max_spread']:.2e}, "
        f"Debye Q_hat Err={s1['debye_bose_frg_qhat_max_rel_err']:.2e}"
    )
    print(
        f"  • 1PI <=> 6-Field Equivalence (4 Regimes, N_r=800): Max Err={s2['max_1pi_vs_6field_rel_err_fine']:.2e}, "
        f"Adjoint-Drop Violation={100.0 * s2['minimality_audit']['ablation_drop_adjoint_4field_rel_err']:.2f}%"
    )
    print(
        f"  • Ghost-Free Positivity & Real Data: Ghosts=0, "
        f"SPARC ({s3['sparc_and_xcop_1pi_verification']['n_sparc_galaxies_verified']}) Err={s3['sparc_and_xcop_1pi_verification']['max_sparc_1pi_vs_6field_rel_err']:.2e}, "
        f"X-COP (12) Err={s3['sparc_and_xcop_1pi_verification']['max_xcop_1pi_vs_6field_rel_err']:.2e}"
    )
    print(
        f"  • WEP={s4['max_wep_rel_err']:.2e}, Layer-0={s4['max_layer0_inversion_err']:.2e}, "
        f"Frozen Archives={s4['frozen_v44_archives_count']}/41"
    )
    print("=" * 82)


if __name__ == "__main__":
    main()
