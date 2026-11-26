"""
Standalone Verifier for CUFD v4.8.0 — Suite [92] / Referee Gate 69 (CUFD Step 25):
Non-Local Relativistic Dirac-Hartree-Fock (pi + rho + Coulomb) Exchange, Hugenholtz-Van Hove
Rearrangement Sigma_R^0(rho_B), Coordinate-Space Integro-Differential RHF + alpha_D(48Ca, 208Pb),
5-Stage CREX / PREX-2 / MESA P2 DWBA PVES Audit, and Zero-G Neutron-Star TOV/Tidal Propagation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.cufd_step25_nonlocal_dirac_fock_yukawa_lsym_pves import (
    run_step25_nonlocal_dirac_fock_lsym_pves_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Steps 1 to 25 (Suite [92] / Gate 69)")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid Step 25 recomputation")
    args = parser.parse_args()

    res = run_step25_nonlocal_dirac_fock_lsym_pves_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate69_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_dirac_fock_yukawa_symmetry_energy"]["grids"]["fine"]
    nf = res["sector2_nonlocal_rhf_and_dipole_polarizability"]["grids"]["fine"]["nuclei"]
    s3 = res["sector3_five_stage_pves_and_ns_tov"]
    ns = s3["zero_g_neutron_star_tov_tidal"]
    s4 = res["sector4_hvh_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [92] / Referee Gate 69 (CUFD Step 25) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Sector 1 (Dirac-Fock):     J = {s1['J_sym_rhf_step25_MeV']:.2f} MeV | "
        f"L_sym: {s1['L_sym_local_step23_MeV']:.2f} -> {s1['L_sym_rhf_step25_MeV']:.2f} MeV | "
        f"HVH Err = {s1['hvh_theorem_rel_err_with_rearr']:.2e}"
    )
    print(
        f"  Sector 2 (Integro-RHF):    48Ca dR_np = {nf['48Ca']['delta_r_np_rhf_gsc_fm']:.4f} fm, "
        f"alpha_D = {nf['48Ca']['alpha_D_e1_fm3']:.2f} fm^3 | "
        f"208Pb dR_np = {nf['208Pb']['delta_r_np_rhf_gsc_fm']:.4f} fm, alpha_D = {nf['208Pb']['alpha_D_e1_fm3']:.2f} fm^3"
    )
    print(
        f"  Sector 3 (5-Stage PVES):   CREX = {s3['CREX_48Ca_stage_E']['apv_dwba_ppb']:.1f} ppb ({s3['CREX_48Ca_stage_E']['apv_pull_sigma']:+.2f}s) | "
        f"PREX-2: {s3['PREX2_208Pb_stage_E']['apv_dwba_step23_ppb']:.1f} -> {s3['PREX2_208Pb_stage_E']['apv_dwba_step25_ppb']:.1f} ppb "
        f"({s3['PREX2_208Pb_stage_E']['apv_step25_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Zero-G Neutron Star:       M_max = {ns['m_max_rhf_msun']:.3f} M_sun | "
        f"R_1.4 = {ns['r_1p4_rhf_km']:.2f} km | Lambda_1.4 = {ns['lambda_1p4_rhf']:.1f}"
    )
    print(
        f"  Sector 4 (WEP & Archives): WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer-0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.7 = {s4['frozen_v47_archive_check']['verified_count']}/56"
    )


if __name__ == "__main__":
    main()
