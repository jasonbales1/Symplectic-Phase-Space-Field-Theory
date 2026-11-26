"""Standalone Referee Gate 101 Verifier (CUFD v5.3.0 — Suite [124])."""

from __future__ import annotations

import sys

from cufd.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure import (
    run_twoloop_chpt_p6_weinberg_cottingham_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_twoloop_chpt_p6_weinberg_cottingham_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    s12 = res["sector1_and_2_twoloop_p6_and_wsr_cottingham"]
    uf = s12["grids"]["ultrafine"]
    s3 = res["sector3_camb_theta_s_and_muone_belle2"]
    mb = s3["muone_and_belle2_forecasts"]
    print("=" * 78)
    print("CUFD v5.3.0 — REFEREE GATE 101: 2-LOOP O(p^6) CHPT + WEINBERG COTTINGHAM")
    print("=" * 78)
    print(
        f"  4D O(p^6) Sunset ({uf['n_sunset_4d_evals']:,d} evals): J_sun = {uf['j_sunset_dimless']:.5f}, "
        f"M_pi_bar = {uf['mpi_bar_p4_mev']:.4f} -> {uf['mpi_bar_p6_mev']:.4f} MeV (+{uf['delta_mpi_bar_p6_shift_mev']:.4f} MeV)"
    )
    print(
        f"  FW Weinberg Cottingham: m_pi+- = {s12['m_pi_charged_v53_mev']:.5f} MeV ({s12['m_pi_charged_rel_err_ppm']:+.1f} ppm vs Gate 97 {s12['gate97_m_pi_charged_rel_err_ppm']:+.1f} ppm), "
        f"Delta m_pi = {s12['delta_m_pi_v53_mev']:.4f} MeV ({s12['delta_m_pi_rel_err_pct']:+.2f}%), M_N = {s12['mn_5d_faddeev_v53_mev']:.4f} MeV ({s12['mn_rel_err_ppm']:+.1f} ppm)"
    )
    print(
        f"  Live CAMB & MUonE/Belle II: 100*theta_s^* = {s3['100_theta_s_v53']:.6f} +/- {s3['sigma_th_100_theta_s_v53']:.6f}_th "
        f"({s3['spt3g_d1_tot_pull_sigma']:+.2f}s SPT-3G, {s3['cmb_spa_tot_pull_sigma']:+.2f}s SPA, DESI chi^2 = {s3['desi_dr2_13pt_chi2_v53']:.2f}), "
        f"a_mu^pipi[0.63,0.958] = {mb['belle2_amu_pipi_0p60_0p88_1e10']:.2f}e-10 ({mb['cmd3_pull_sigma']:+.2f}s CMD-3)"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
