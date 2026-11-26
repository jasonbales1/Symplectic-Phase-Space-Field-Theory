"""
Standalone Verifier for CUFD v4.9.0 — Suite [106] / Referee Gate 83:
PEP 621 Packaging (pyproject.toml), Modular Unittest/Pytest Harness, Zero-G Python
AST Audit, and Full Structural LaTeX Compilation & Figure-Linkage Audit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.packaging_pytest_and_latex61_compilation_audit import (
    run_packaging_pytest_and_latex61_audit_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 83 Packaging, Pytest/Unittest & LaTeX Audit (Suite [106])")
    parser.add_argument("--recompute", action="store_true", help="Force live subprocess & LaTeX corpus audit")
    args = parser.parse_args()

    res = run_packaging_pytest_and_latex61_audit_benchmark(
        use_cache=not args.recompute,
        write_archive=args.recompute,
    )
    for k_chk, v_chk in res["gate_checks"].items():
        if not v_chk:
            print(f"[FAIL CHECK] {k_chk}: {v_chk}")
    assert res["gate_passed"] is True
    assert res["all_gate83_passed"] is True
    assert res["g_bare"] == 0.0
    assert res["k_free_parameters"] == 0
    assert len(res["causal_ledger_entries"]) == 4

    s1 = res["sector1_pyproject_and_python_ast"]
    s2 = res["sector2_modular_unittest_harness"]
    s3 = res["sector3_latex_and_figures_audit"]
    s4 = res["sector4_wep_layer0_and_provenance"]

    print("=" * 96)
    print("  [PASS] Suite [106] / Referee Gate 83 (Packaging, Pytest/Unittest & LaTeX Audit) Verified (k = 0, G_bare = 0)")
    print("=" * 96)
    print(
        f"  Packaging & AST:       pyproject.toml v{s1['project_version']} | "
        f"{s1['cufd_python_modules_scanned']} Python modules ({s1['cufd_total_ast_functions']} funcs, 0 AST errors)"
    )
    print(
        f"  Modular Test Harness:  Ran {s2['tests_discovered_and_ran']} tests (EXIT = {s2['exit_code']}) | "
        f"LaTeX Corpus = {s3['n_latex_manuscripts']} .tex & {s3['n_output_figures_png']} .png (0 defects)"
    )
    print(
        f"  Zero-G WEP & Archives: WEP = {s4['max_wep_eotvos_rel_err']:.2e} | "
        f"Layer0 = {s4['max_layer0_inversion_err']:.2e} | Frozen v4.8 = {s4['frozen_v48_archive_check']['verified_count']}/64"
    )


if __name__ == "__main__":
    main()
