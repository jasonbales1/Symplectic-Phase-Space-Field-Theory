"""Standalone Referee Gate 97 Verifier (CUFD v5.2.0 — Suite [120])."""

from __future__ import annotations

import sys

from cufd.benchmarks.coupled_pion_loop_bse_3body_faddeev_closure import (
    run_coupled_pion_loop_bse_3body_faddeev_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_coupled_pion_loop_bse_3body_faddeev_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f1 = res["sector1_coupled_4d_bse_and_pion_loop_gminus2"]["fine_summary"]
    cf = res["sector1_coupled_4d_bse_and_pion_loop_gminus2"]["confrontation"]
    s2 = res["sector2_5d_3body_faddeev_and_rcht_cottingham"]
    s3 = res["sector3_camb_100_theta_s_and_desi_closure"]
    print("=" * 78)
    print("CUFD v5.2.0 — REFEREE GATE 97: COUPLED 4D BSE + GS HVP & 5D 3B FADDEEV")
    print("=" * 78)
    print(
        f"  4D BSE + GS HVP: dim={f1['bse_matrix_dim']}, Z_BSE={f1['bse_vertex_dressing_Z']:.4f}, "
        f"d_GS={f1['d_gs_analyticity_constant']:.4f}, <r_pi^2>={f1['r_pi_sq_fm2']:.4f} fm^2"
    )
    print(
        f"  Muon g-2 Window: a_mu^W = {cf['gate92_amu_W_1e10']:.2f} -> {f1['amu_W_1e10']:.2f}e-10 "
        f"({cf['amu_W_vs_WP20_pull_sigma']:+.2f}s WP20, {cf['amu_W_vs_BMW21_pull_sigma']:+.2f}s BMW21), "
        f"a_mu^HVP,LO = {f1['amu_HVP_LO_disp_1e10']:.2f}e-10"
    )
    print(
        f"  5D 3B Faddeev & RChT: M_N = {s2['mn_5d_faddeev_v52_mev']:.4f} MeV ({s2['mn_rel_err_ppm']:+.1f} ppm), "
        f"Delta m_pi = {s2['delta_m_pi_v52_mev']:.4f} MeV, m_pi+- = {s2['m_pi_charged_v52_mev']:.5f} MeV ({s2['m_pi_charged_rel_err_ppm']:+.1f} ppm)"
    )
    print(
        f"  Live CAMB Closure: 100*theta_s^* = {s3['100_theta_s_v52']:.6f} +/- {s3['sigma_th_100_theta_s_v52']:.6f}_th "
        f"({s3['spt3g_d1_tot_pull_sigma']:+.2f}s SPT-3G, {s3['cmb_spa_tot_pull_sigma']:+.2f}s CMB-SPA, DESI chi^2 = {s3['desi_dr2_13pt_chi2_v52']:.2f})"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
