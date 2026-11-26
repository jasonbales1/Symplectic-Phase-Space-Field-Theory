"""Standalone Referee Gate 100 Verifier (CUFD v5.2.0 — Suite [123])."""

from __future__ import annotations

import sys

from cufd.benchmarks.joint_24walker_bayesian_mcmc_null_test_monograph_v52 import (
    run_joint_24walker_mcmc_null_test_v52_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_joint_24walker_mcmc_null_test_v52_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    s12 = res["sector1_and_2_24walker_mcmc_null_test"]
    cp = s12["catalog_provenance"]
    fm = s12["fine_60k_summary"]
    pm = fm["parameters"]
    s3 = res["sector3_v52_monograph_and_packaging"]
    tx = s3["latex_and_figures"]
    pdf = s3["v52_compiled_pdf_monograph"]
    print("=" * 78)
    print("CUFD v5.2.0 — REFEREE GATE 100: 24-WALKER MCMC NULL-TEST & V5.2 MONOGRAPH")
    print("=" * 78)
    print(
        f"  24-Walker MCMC ({fm['n_total_likelihood_evals']:,d} evals across {cp['n_sparc_radial_points']:,d} SPARC pts + "
        f"12 X-COP + CMB/BAO/SNe): max R_hat = {fm['max_split_R_hat']:.4f}, f_acc = {fm['acceptance_fraction']:.3f}"
    )
    print(
        f"  Posteriors vs k=0: omega_hol = {pm['omega_hol']['posterior_mean']:.5f}+/-{pm['omega_hol']['posterior_std']:.5f} "
        f"({pm['omega_hol']['cufd_pull_sigma']:+.2f}s), a0_10 = {pm['a0_1e10_ms2']['posterior_mean']:.4f}+/-{pm['a0_1e10_ms2']['posterior_std']:.4f} "
        f"({pm['a0_1e10_ms2']['cufd_pull_sigma']:+.2f}s), W_S1 = {pm['W_S1_holonomy']['posterior_mean']:.3f}+/-{pm['W_S1_holonomy']['posterior_std']:.3f} "
        f"({pm['W_S1_holonomy']['cufd_pull_sigma']:+.2f}s)"
    )
    print(
        f"  Null Test: 4D Mahalanobis D_M^2 = {fm['mahalanobis_D2_4d']:.2f} (p = {fm['null_test_p_value_4d']:.3f}), "
        f"Savage-Dickey ln B_01 = +{fm['savage_dickey_ln_B01']:.2f}, Delta BIC = {fm['delta_BIC_k0_minus_k4']:+.2f}"
    )
    print(
        f"  v5.2 Monograph: {tx['n_latex_manuscripts']} LaTeX papers, {tx['n_output_figures_png']} PNGs, "
        f"PDF = {pdf['n_pages']} pp / {pdf['n_outline_bookmarks']} bookmarks, 85/85 Frozen v5.1 SHA-256 = "
        f"{res['data_provenance_sha256']['frozen_v51_all_85_ok']}"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
