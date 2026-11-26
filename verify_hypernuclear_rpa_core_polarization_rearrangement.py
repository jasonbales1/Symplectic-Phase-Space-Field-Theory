"""
Standalone Verifier for CUFD v4.8.0 — Suite [98] / Referee Gate 75:
Microscopic Hypernuclear Collective RPA Core-Polarization PVC, Finite-A Core
Rearrangement, Deformed 238_Lambda_U Fission, and S = -2 6_LambdaLambda_He Nagara Closure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.hypernuclear_rpa_core_polarization_rearrangement import (
    run_hypernuclear_rpa_core_polarization_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 75 Hypernuclear RPA PVC & Nagara (Suite [98])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid hypernuclear PVC recomputation")
    args = parser.parse_args()

    res = run_hypernuclear_rpa_core_polarization_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate75_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s12 = res["sector1_and_2_periodic_table_pvc_spectroscopy"]
    s3 = res["sector3_double_lambda_nagara_and_s_minus2_tov"]
    u238 = s12["actinide_238_Lambda_U_fission"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [98] / Referee Gate 75 (Hypernuclear RPA PVC & S=-2 Nagara) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  15-Orbital RMS:        Gate 66 (2B+3B) = {s12['rms_15orbital_gate66_2b3b_mev']:.3f} MeV -> "
        f"Gate 75 (Rearr+PVC) = {s12['rms_15orbital_gate75_rearr_plus_pvc_mev']:.3f} MeV"
    )
    print(
        f"  Actinide 238_Lambda_U: B_L(1s) = {u238['b_lambda_1s_238U_gs_mev']:.2f} MeV | "
        f"dB_f,A = +{u238['delta_bf_a_lambda_stabilization_mev']:.3f} MeV"
    )
    print(
        f"  S=-2 6_LL_He (Nagara): a_LL = {s3['grids']['fine']['a_LL_1S0_fm']:.3f} fm | "
        f"dB_LL = {s3['nagara_delta_b_ll_pred_mev']:.3f} MeV ({s3['nagara_pull_sigma']:+.2f}s) | "
        f"M_max = {s3['s_minus2_zero_g_tov']['m_max_s_minus2_yy_msun']:.3f} M_sun"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['layer0_max_inversion_err']:.2e} | Frozen v4.7 = {s4['frozen_v47_archives_verified']}/56"
    )


if __name__ == "__main__":
    main()
