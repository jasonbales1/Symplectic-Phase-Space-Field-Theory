"""
Packaged CLI & Self-Test Entry Point (`spsft-run-all`) for SPSFT v1.0.0
=======================================================================
Works in BOTH installation modes:
  1. Source-repository / editable mode (`tests/test_spsft_gates.py` present in
     the current working directory or parent of `spsft/`): runs full `unittest`
     discovery across `tests/`.
  2. Non-editable wheel install (`pip install .` invoked from an arbitrary
     directory without `tests/`): executes a genuine live packaged verification
     suite exercising `spsft` / `cufd` core solvers directly from `site-packages`.
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spsft-run-all",
        description=(
            "Run the SPSFT v1.0.0 automated verification suite "
            "(full tests/ discovery in a repository checkout, or live packaged "
            "self-tests in a standalone wheel install)."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Force live numerical execution (SPSFT_RUN_ALL_LIVE=1) instead of cached archives.",
    )
    parser.add_argument(
        "--self-test-only",
        action="store_true",
        help="Run the packaged in-memory live self-test suite even if tests/ is present.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=True,
        help="Verbose per-test output (default: True).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Concise test output.",
    )
    return parser


class PackagedSPSFTSelfTests(unittest.TestCase):
    """Live in-memory verification tests runnable from any standalone wheel install."""

    def test_public_namespace_version_and_bundled_data(self) -> None:
        import spsft
        from spsft.data import DATA_DIR

        self.assertEqual(spsft.__version__, "1.0.0")
        self.assertEqual(spsft.__acronym__, "SPSFT")
        self.assertTrue(DATA_DIR.is_dir(), f"Bundled data dir missing: {DATA_DIR}")
        self.assertTrue((DATA_DIR / "sparc_table2_massmodels.csv").is_file())

    def test_honest_alpha_pull_and_mdl_gate_disclosures(self) -> None:
        from cufd.first_principles import (
            evaluate_symbolic_formula_mdl_audit,
            verify_anti_numerology_gatekeeper,
        )
        from cufd.theory import ALPHA_EM_0_INV_DERIVED

        alpha_pull = abs(float(ALPHA_EM_0_INV_DERIVED) - 137.035999177) / 0.000000021
        self.assertGreater(alpha_pull, 280.0)
        mdl = evaluate_symbolic_formula_mdl_audit()
        self.assertFalse(bool(mdl["mdl_gate_passed"]))
        self.assertLess(float(mdl["full_ast_kolmogorov_audit"]["dag_net_mdl_surplus_bits"]), -400.0)
        anti = verify_anti_numerology_gatekeeper()
        self.assertFalse(bool(anti["full_ast_mdl_compression_passed"]))

    def test_live_covariant_dust_qumond_bar_and_binary_pulsar(self) -> None:
        from cufd.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde import (
            solve_zero_dm_galactic_bar_corotation_and_halo_friction,
        )
        from cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation import (
            run_spsft_binary_pulsar_quadrupole_benchmark,
        )
        from cufd.benchmarks.spsft_covariant_3p1d_dust_to_qumond_stability import (
            run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark,
        )

        dust = run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(dust["benchmark_passed"])
        self.assertLess(
            float(dust["sector1_covariant_hj_dust_vs_static_qumond_silk_ablation"]["c_ad2_recombination_z1090"]),
            1.0e-30,
        )

        bar = solve_zero_dm_galactic_bar_corotation_and_halo_friction()
        self.assertLess(float(bar["R_bar_zero_dm_5Gyr"]), 1.45)
        self.assertGreater(float(bar["R_bar_lcdm_nfw_5Gyr"]), 2.5)

        bp = run_spsft_binary_pulsar_quadrupole_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(bp["benchmark_passed"])
        self.assertAlmostEqual(
            float(bp["sector1_variational_tt_normalization"]["fine_summary"]["c_rad_5mode_mean"]),
            0.2,
            places=10,
        )


def _locate_checkout_tests_dir() -> Path | None:
    pkg_parent = Path(__file__).resolve().parents[1]
    for candidate_root in (Path.cwd(), pkg_parent):
        td = candidate_root / "tests"
        if (td / "test_spsft_gates.py").is_file():
            return td
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.live:
        os.environ["SPSFT_RUN_ALL_LIVE"] = "1"

    verbosity = 1 if args.quiet else 2
    tests_dir = None if args.self_test_only else _locate_checkout_tests_dir()

    if tests_dir is not None:
        repo_root = tests_dir.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_*.py")
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(PackagedSPSFTSelfTests)

    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
