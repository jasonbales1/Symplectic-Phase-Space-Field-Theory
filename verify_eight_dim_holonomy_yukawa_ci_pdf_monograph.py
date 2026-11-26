"""Standalone Referee Gate 96 Verifier (CUFD v5.1.0 — Suite [119])."""

from __future__ import annotations

import sys

from cufd.benchmarks.eight_dim_holonomy_yukawa_saddle_ci_pdf_monograph_audit import (
    run_eight_dim_holonomy_yukawa_ci_pdf_monograph_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_eight_dim_holonomy_yukawa_ci_pdf_monograph_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f1 = res["sector1_8d_hosotani_holonomy_saddle"]["fine_summary"]
    s23 = res["sector2_and_3_ci_latex_and_pdf_monograph"]
    tx = s23["latex_and_figures"]
    pdf = s23["compiled_pdf_monograph"]
    print("=" * 78)
    print("CUFD v5.1.0 — REFEREE GATE 96: 8D HOSOTANI YUKAWA SADDLE, CI & PDF MONOGRAPH")
    print("=" * 78)
    print(
        f"  8D Hosotani Saddle: theta* = ({f1['theta_B_saddle']:.8f}, {f1['theta_d_saddle']:.8f}, {f1['theta_u_saddle']:.8f}), "
        f"||grad V|| = {f1['grad_norm_at_minimum']:.2e}, min eig(H) = {min(f1['hessian_eigenvalues']):.2f}"
    )
    print(
        f"  CI + LaTeX AST: CI valid = {s23['github_actions_ci']['ci_valid']}, "
        f"LaTeX Papers = {tx['n_latex_manuscripts']}, PNGs = {tx['n_output_figures_png']}"
    )
    print(
        f"  Compiled PDF Monograph: {pdf['n_pages']} pages, {pdf['n_outline_bookmarks']} bookmarks, "
        f"{pdf['file_size_bytes']:,d} bytes"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not res["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
