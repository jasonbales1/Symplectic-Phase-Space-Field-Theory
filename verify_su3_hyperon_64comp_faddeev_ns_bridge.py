"""
Standalone Verifier for CUFD v4.6.0 — Suite [85] / Referee Gate 62:
Flavor-SU(3) Strange-Quark BRL DSE, K/K*/phi BSE, 64-Component 5D Octet & Decuplet
Faddeev Spectrum, Minkowskian Hyperon Magnetic Moments & Cabibbo Semileptonic Axial
Ratios (g_1/f_1), and Microscopic 3-Quark Faddeev Overlap Bridge to Hyperon Neutron-Star
TOV/Tidal EOS (F214-F217).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.su3_hyperon_64comp_faddeev_minkowski_ns_bridge import (
    run_su3_hyperon_64comp_faddeev_ns_bridge_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Suite [85] / Referee Gate 62")
    parser.add_argument("--recompute", action="store_true", help="Force full 3-grid SU(3) Faddeev + hyperon NS recomputation")
    args = parser.parse_args()

    res = run_su3_hyperon_64comp_faddeev_ns_bridge_benchmark(recompute=args.recompute)
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate62_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    bse = res["sector1_su3_dse_bse_faddeev"]["bse_grids"]["fine"]
    s2 = res["sector2_minkowski_hyperon_em_cabibbo"]["fine"]
    s3 = res["sector3_faddeev_hyperon_ns_bridge"]
    s4 = res["sector4_wep_layer0_and_provenance"]
    conf = res["post_solve_pdg_confrontation"]
    mo = s2["octet_dressed_mev"]
    md = s2["decuplet_dressed_mev"]

    print("=" * 94)
    print("  [PASS] Suite [85] / Referee Gate 62 Verified (k = 0, G_bare = 0, 64-Comp SU(3) Faddeev)")
    print("=" * 94)
    print(
        f"  Sector 1 (SU(3) DSE/BSE/Fad): m_K={bse['mk_mev']:.1f}, m_K*={bse['mkst_mev']:.1f}, m_phi={bse['mphi_mev']:.1f} MeV | "
        f"Lam={mo['Lambda']:.1f}, Sig={mo['Sigma']:.1f}, Xi={mo['Xi']:.1f}, Om-={md['Omega']:.1f} MeV "
        f"(GMO={100.0*s2['gell_mann_okubo_rel_err']:.2f}%)"
    )
    print(
        f"  Sector 2 (Mag & Cabibbo):     9-moment RMS={conf['magnetic_9state_rms_mun']:.3f} mu_N | "
        f"F/D={s2['fd_ratio_minkowski_dressed']:.3f} | "
        f"Lam->p={s2['cabibbo_g1_over_f1']['Lambda_to_p']:.3f}, Sig-->n={s2['cabibbo_g1_over_f1']['Sigma_minus_to_n']:.3f}"
    )
    print(
        f"  Sector 3 (Faddeev->NS EOS):   R_sig_Lam={s3['faddeev_hyperon_couplings']['R_sigma_Lambda']:.4f} | "
        f"U_Lam(n0)={s3['hypernuclear_potentials_snm_n0_mev']['U_Lambda_n0_2b3b_mev']:.2f} MeV | "
        f"M_max={s3['m_max_hyp_2b3b_msun']:.3f} M_sun | R_1.4={s3['r_circ_1p4_km']:.3f} km | Lam_1.4={s3['lambda_1p4_exp']:.1f}"
    )
    print(
        f"  Sector 4 (WEP & Archives):    WEP={s4['max_wep_rel_err']:.2e} | "
        f"Layer-0={s4['max_layer0_inversion_abs_err']:.2e} | Frozen v4.5={s4['frozen_v45_archives_count']}/46"
    )


if __name__ == "__main__":
    main()
