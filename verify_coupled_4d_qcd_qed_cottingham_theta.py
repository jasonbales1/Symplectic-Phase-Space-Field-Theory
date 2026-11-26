"""Standalone Referee Gate 91 Verifier (CUFD v5.1.0 — Suite [114])."""

from __future__ import annotations

import sys

from cufd.benchmarks.coupled_4d_qcd_qed_cottingham_sub100ppm_theta_audit import (
    run_coupled_4d_qcd_qed_cottingham_theta_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_coupled_4d_qcd_qed_cottingham_theta_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    s1 = res["sector1_4d_cottingham_pion_splitting"]
    s2 = res["sector2_4grid_faddeev_cottingham_nucleon"]
    s3 = res["sector3_shrunk_sigma_th_and_camb_closure"]
    sb = s3["sigma_th_budget_v51"]
    pr = s3["progression_100_theta_s"]
    print("=" * 78)
    print("CUFD v5.1.0 — REFEREE GATE 91: 4D COTTINGHAM SUB-100 PPM & SHRUNK CMB SIGMA_TH")
    print("=" * 78)
    print(
        f"  m_pi+- (4D Cott Rich) = {s1['m_pi_charged_v51_mev']:.5f} MeV "
        f"({s1['m_pi_charged_rel_err_ppm']:+.1f} ppm vs PDG, sigma_th = {s1['rel_truncation_sigma_th_mpi_ppm']:.1f} ppm)"
    )
    print(
        f"  M_N (4-Grid Faddeev+Cott) = {s2['mn_coupled_v51_mev']:.4f} MeV "
        f"({s2['mn_rel_err_ppm']:+.1f} ppm vs PDG, sigma_th = {s2['rel_truncation_sigma_th_mn_ppm']:.1f} ppm)"
    )
    print(
        f"  100*theta_s^* = {pr['v51_4d_cottingham_richardson']:.6f} +- {sb['sigma_th_total_100_theta_s_v51']:.6f}_th "
        f"({sb['error_bar_shrinkage_factor']:.2f}x shrinkage from {sb['sigma_th_total_100_theta_s_v50']:.6f})"
    )
    print(
        f"  Pulls: SPT-3G D1 = {pr['spt3g_d1_tot_pull_sigma']:+.2f}sigma_tot | "
        f"CMB-SPA = {pr['cmb_spa_tot_pull_sigma']:+.2f}sigma_tot | DESI DR2 chi^2 = {s3['desi_dr2_13pt_exact_camb_chi2_v51']:.2f}"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not res["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
