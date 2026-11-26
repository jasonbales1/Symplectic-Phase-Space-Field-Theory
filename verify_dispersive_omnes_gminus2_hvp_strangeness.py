"""
Standalone Verifier for CUFD v4.9.0 — Suite [103] / Referee Gate 80:
Parameter-Free Dispersive Muon g-2 HVP Euclidean Windows, Chiral SU(3) Sigma Terms
(sigma_piN, sigma_s), and Strange Nucleon Form Factors G_E^s(Q^2), G_M^s(Q^2).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.dispersive_omnes_gminus2_hvp_windows_nucleon_strangeness import (
    run_dispersive_omnes_gminus2_hvp_strangeness_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 80 Dispersive Muon g-2 & Strangeness (Suite [103])")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid dispersive HVP recomputation")
    args = parser.parse_args()

    res = run_dispersive_omnes_gminus2_hvp_strangeness_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate80_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_dispersive_hvp_and_windows"]["fine_summary"]
    s2 = res["sector2_sigma_pin_and_strangeness"]
    s3 = res["sector3_strange_form_factors_pves"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [103] / Referee Gate 80 (Dispersive Muon g-2 & Nucleon Strangeness) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Muon g-2 HVP Windows:  a_mu^W = {s1['amu_W_intermediate_1e10']:.2f}e-10 | "
        f"a_mu^HVP,LO = {s1['amu_HVP_LO_total_1e10']:.2f}e-10 | Ward = {s1['f_pi_v_ward_identity_err']:.1e}"
    )
    print(
        f"  Nucleon Sigma Terms:   sigma_piN = {s2['sigma_piN_cufd_MeV']:.2f} MeV ({s2['sigma_piN_roy_steiner_pull_sigma']:+.2f}s) | "
        f"sigma_s = {s2['sigma_s_cufd_MeV']:.2f} MeV ({s2['sigma_s_flag_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Strange Form Factors:  G_E^s(0) = {s3['ge_s_at_Q2_zero']:.1e} | mu_s = {s3['mu_s_strange_magnetic_muN']:.4f} mu_N | "
        f"|dQ_W^s(Qweak)| = {abs(s3['qweak_Q2_0p0248_GeV2']['delta_Q_W_proton_strange_shift']):.2e}"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
