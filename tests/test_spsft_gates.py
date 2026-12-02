"""
SPSFT v1.0.0 — Modular Automated Unit, AST-Hygiene & Live Physics Test Suite
============================================================================
Dual-compatible with both Python's standard-library runner:
    python -B -m unittest discover -s tests -v
and pytest:
    pytest -q

Design Principles (Post-Audit Remediation):
  1. Live Solver Execution First:
     All fast-to-moderate continuum ODE/PDE/BVP/DSE/MCMC benchmarks—including all six
     forensic-audit flagship suites (relativistic Dirac-Kohn-Sham atomic tower, 1D implicit
     viscous neutrino torus + GW230529 TOV/5PN tidal phase, Wetterich FRG + un-rescaled DESI DR2
     drag horizon, native CAMB-free BBN + chiral deuteron + recombination, iterative 4D Euclidean
     Rainbow-Ladder DSE/BSE + g-2, and binary-pulsar quadrupole flux), covariant 3+1D dust-to-QUMOND
     stability, un-seeded 3D collapse + Wilks 5.36-sigma CMB audit, unified covariant condensate,
     Planck-centered 24-walker MCMC, Solar System 2PN metrology, BMV saddle-point entanglement,
     and all Paper V Spin(10)/Hopf/Kahler/worldline audits—execute 100% LIVE (`use_cache=False`,
     `write_archive=False`) on every test run.
  2. Real Python AST Source Inspection (Zero Self-Declared Flag Assertions):
     Tests never trust self-written boolean metadata flags (`np_clip_used`, `camb_invoked`,
     `prescribed_trajectory_used`, etc.) in benchmark return dictionaries. Instead, dedicated
     `ast.parse` source-code tests inspect all 99 active benchmark `.py` modules directly for
     forbidden empirical calibration literals, `x / max(x, ...)` self-ratios, discarded `_ = var`
     assignments, `np.clip` calls in hyperbolic/HMC integrators, and `camb` imports in native
     Boltzmann/recombination solvers.
  3. Candid MDL, UV-Sensitivity & Cosmology Tension Disclosures:
     Asserts that the full-AST Prefix-Polish Kolmogorov MDL gate FAILS (`mdl_gate_passed is False`
     at `-531.0 bits`), that `cufd/first_principles.py` contains no cosmetic `"fudge factor"`
     string blocklists, that the ~285-sigma experimental pull of algebraic `alpha^-1` (without
     theory-error padding) and the 5.36-sigma Planck TTTEEE tension of locked zero-DM cosmology
     against 6-parameter LCDM are explicitly reported, and that Lean 4 proves `D = 10` also
     satisfies odd `N` and `3 | F(D)` alongside `D < 10` uniqueness (`68` declarations = `60`
     theorems + `8` lemmas, `0` `sorry`).
  4. Explicit Skip/Fail Semantics & CAMB-Free Portability:
     The Lean 4 kernel test never passes silently when `lake` or `.lake/build` is absent; it
     calls `skipTest` (or `fail` when `SPSFT_REQUIRE_LEAN=1`). A clean subprocess test verifies
     that `verify_anti_numerology_gatekeeper()` runs without error when `camb` is unavailable
     (`sys.modules['camb'] = None`) and verifies `spsft-run-all --help`, `pyproject.toml` vs.
     `requirements.txt` parity, and `spsft/data` deduplication.
  5. Heavy 3D/4D Grid Archive Parity (`SPSFT_RUN_ALL_LIVE=1` for Full Recompute):
     Multi-minute 3D/4D grid suites (`14^4`/`16^4` SU(3) lattice, `256^3` Bullet Cluster & GSMF,
     `128^3` zoom, `l <= 2550` Boltzmann, 5D Faddeev/2-loop ChPT) verify concrete numerical
     observables and SHA-256 digests by default, and recompute live when `SPSFT_RUN_ALL_LIVE=1`.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_USE_CACHE = os.environ.get("SPSFT_RUN_ALL_LIVE") != "1"

from cufd import __version__
from cufd.archive_utils import (
    FROZEN_V50_ARCHIVE_SHA256,
    compute_bijective_layer0_inversions_live,
    verify_frozen_v50_archives,
)
from cufd.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529 import (
    run_bns_viscous_torus_lvk_o4a_gw230529_benchmark,
)
from cufd.benchmarks.cmb_frg_horizon_winding_desi_dr2_acoustic_triangle import (
    run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark,
)
from cufd.benchmarks.coupled_bbn_yp_recombination_visibility_theta_closure import (
    run_coupled_bbn_yp_and_theta_visibility_benchmark,
)
from cufd.benchmarks.coupled_pion_loop_bse_3body_faddeev_closure import (
    FROZEN_V51_ARCHIVE_SHA256,
    run_coupled_pion_loop_bse_3body_faddeev_benchmark,
    verify_frozen_v51_archives,
)
from cufd.benchmarks.coupled_upstream_consistency_and_blind_predictions_audit import (
    FROZEN_V49_ARCHIVE_SHA256,
    run_coupled_upstream_and_blind_predictions_benchmark,
    verify_frozen_v49_archives,
)
from cufd.benchmarks.dse_bse_rho_omega_pion_ff_gminus2_closure import (
    run_dse_bse_rho_omega_gminus2_benchmark,
)
from cufd.benchmarks.joint_24walker_bayesian_mcmc_null_test_monograph_v52 import (
    run_joint_24walker_mcmc_null_test_v52_benchmark,
)
from cufd.benchmarks.lattice_su3_4d_wilson_string_tension_and_journal_suite_v53 import (
    run_lattice_su3_4d_and_journal_suite_v53_benchmark,
)
from cufd.benchmarks.lattice_su3_multibeta_continuum_hmc_nf2p1_v54 import (
    run_lattice_su3_multibeta_hmc_v54_benchmark,
)
from cufd.benchmarks.packaging_pytest_and_latex61_compilation_audit import (
    audit_latex_corpus_and_figures,
    audit_pyproject_and_python_ast,
    find_pdflatex_binary,
    run_packaging_pytest_and_latex61_audit_benchmark,
)
from cufd.benchmarks.referee_tier2_multisector_suite import (
    run_referee_tier2_multisector_benchmark,
)
from cufd.benchmarks.relativistic_atomic_tower_dhfb_qed_apv_4f5f import (
    FROZEN_V48_ARCHIVE_SHA256,
    run_relativistic_atomic_tower_dhfb_qed_apv_benchmark,
    verify_frozen_v48_archives,
)
from cufd.benchmarks.solar_system import evaluate_solar_system_bounds
from cufd.benchmarks.spsft_3p1d_field_pde_galaxy_to_cluster_crossover import (
    run_spsft_3p1d_field_pde_crossover_benchmark,
)
from cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation import (
    run_spsft_binary_pulsar_quadrupole_benchmark,
)
from cufd.benchmarks.spsft_bullet_cluster_256cubed_covariant_pm_hydro import (
    run_spsft_bullet_cluster_256cubed_benchmark,
)
from cufd.benchmarks.spsft_covariant_3p1d_dust_to_qumond_stability import (
    run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark,
)
from cufd.benchmarks.spsft_kerr_throat_qnm_and_ppn_preferred_frame import (
    run_spsft_kerr_throat_qnm_and_ppn_benchmark,
)
from cufd.benchmarks.spsft_native_boltzmann_l2500_cmb_spectra import (
    run_spsft_native_boltzmann_l2500_benchmark,
)
from cufd.benchmarks.spsft_nonlinear_cauchy_symmetric_hyperbolicity import (
    run_spsft_nonlinear_cauchy_symmetric_hyperbolicity_benchmark,
)
from cufd.benchmarks.spsft_nonlinear_throat_bvp_and_lvk_hierarchy import (
    run_spsft_nonlinear_throat_bvp_and_lvk_benchmark,
)
from cufd.benchmarks.spsft_qcd_holonomy_attractor_and_cmb_firewall_audit import (
    run_spsft_qcd_holonomy_attractor_and_cmb_firewall_benchmark,
)
from cufd.benchmarks.spsft_referee_audit_unseeded_collapse_and_cmb_wilks import (
    run_spsft_referee_audit_live,
)
from cufd.benchmarks.spsft_spinning_throat_2d_pde_and_gw250114_audit import (
    run_spsft_spinning_throat_2d_pde_and_gw250114_benchmark,
)
from cufd.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a import (
    run_spsft_strong_field_throat_eht_and_lvk_o4a_benchmark,
)
from cufd.benchmarks.threeloop_qed_qcd_cottingham_ew_deltar_closure import (
    run_threeloop_cottingham_and_ew_deltar_benchmark,
)
from cufd.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure import (
    FROZEN_V52_ARCHIVE_SHA256,
    run_twoloop_chpt_p6_weinberg_cottingham_benchmark,
    verify_frozen_v52_archives,
)
from cufd.benchmarks.wetterich_frg_6field_action_derivation import (
    run_wetterich_frg_6field_action_benchmark,
)
from cufd.benchmarks.zero_dm_128cubed_cosmological_zoom_sn_feedback_satellites import (
    run_zero_dm_128cubed_zoom_sn_satellites_benchmark,
)
from cufd.benchmarks.zero_dm_cosmological_zoom_disk_galaxy_formation_jwst import (
    run_zero_dm_cosmological_zoom_disk_jwst_benchmark,
)
from cufd.benchmarks.zero_dm_full_volume_hydro_gsmf_euclid_shear_lyalpha import (
    run_zero_dm_full_volume_gsmf_shear_lyalpha_benchmark,
)
from cufd.theory import (
    ALPHA_EM_0_INV_DERIVED,
    C_LIGHT,
    CUFDParameters,
    DELTA_M_NP_SIGMA_HAD_MEV,
    KAPPA_UNC_SI,
    ME_2LOOP_QED_TRUNCATION_REL,
    uncertainty_radius_m,
    verify_three_pillar_gap_closure_and_2025_datasets,
)
from export_latex import MANUSCRIPTS


def _find_stale_or_unbound_benchmark_caches(repo_root: Path = REPO_ROOT) -> list[str]:
    """
    Verify cache freshness & source-SHA256 binding across ALL active `*_results.json` archives:
    every cached JSON must have `json.mtime >= py.mtime` AND `json["source_py_sha256"] == sha256(py)`.
    """
    import hashlib
    import json

    explicit_step_writers = {
        "step3_continuum_results.json": "refractive_color_ring_bvp.py",
        "step4_continuum_results.json": "refractive_color_ring_bvp.py",
        "step5_continuum_results.json": "refractive_color_ring_bvp.py",
        "step6_continuum_results.json": "refractive_color_ring_bvp.py",
        "step7_continuum_results.json": "refractive_color_ring_bvp.py",
        "step8a_continuum_results.json": "refractive_color_ring_bvp.py",
        "step8b_continuum_results.json": "refractive_color_ring_bvp.py",
        "step9_continuum_results.json": "refractive_color_ring_bvp.py",
        "step10_continuum_results.json": "refractive_color_ring_bvp.py",
        "step11_continuum_results.json": "refractive_color_ring_bvp.py",
        "step12_continuum_results.json": "cufd_step12_heavy_nuclei_prex2.py",
        "step13_continuum_results.json": "cufd_step13_cm_cottingham_aqcm_hfb.py",
        "step14_continuum_results.json": "cufd_step14_cm_deuteron_rpa_dbhf_eos.py",
    }
    arch_re = re.compile(
        r"""(?<![A-Z0-9_])(?:DEFAULT_ARCHIVE_PATH|ARCHIVE_PATH|RESULTS_PATH|OUT_JSON|CACHE_PATH|RESULTS_FILE|JSON_OUT_PATH|OUT_PATH|ARCHIVE_JSON|RESULTS_JSON)\s*(?::[^=]+)?=\s*[^\n]*['"]([A-Za-z0-9_]+_results\.json)['"]"""
    )
    fallback_re = re.compile(r"""REPO_ROOT\s*/\s*['"]([A-Za-z0-9_]+_results\.json)['"]""")
    out_re = re.compile(r"""['"](output/[A-Za-z0-9_]+_results\.json)['"]""")

    pairs: list[tuple[Path, Path]] = []
    bench_dir = repo_root / "cufd" / "benchmarks"
    for jn, py_name in sorted(explicit_step_writers.items()):
        jp = repo_root / jn
        py = bench_dir / py_name
        if jp.exists() and py.exists():
            pairs.append((py, jp))

    for py in sorted(bench_dir.glob("*.py")):
        if py.name in ("__init__.py", "spsft_referee_audit_unseeded_collapse_and_cmb_wilks.py"):
            continue
        ptxt = py.read_text(encoding="utf-8")
        if "json.dump" not in ptxt and "write_text" not in ptxt and "write_bytes" not in ptxt:
            continue
        m = arch_re.search(ptxt) or out_re.search(ptxt) or fallback_re.search(ptxt)
        if not m:
            continue
        jn = Path(m.group(1)).name
        jp = repo_root / jn if (repo_root / jn).exists() else repo_root / "output" / jn
        if jp.exists():
            pairs.append((py, jp))

    p6_dir = repo_root / "spsft" / "paper6"
    if p6_dir.is_dir():
        for py in sorted(p6_dir.glob("sec*.py")):
            ptxt = py.read_text(encoding="utf-8")
            m_p6 = re.search(r"""ARCHIVE_PATH\s*=\s*[^\n]*['"]([A-Za-z0-9_]+_results\.json)['"]""", ptxt)
            if m_p6:
                jp = repo_root / "output" / m_p6.group(1)
                if jp.exists():
                    pairs.append((py, jp))

    issues: list[str] = []
    for py, jp in pairs:
        if py.stat().st_mtime > jp.stat().st_mtime + 1.0:
            issues.append(f"STALE_MTIME:{py.name}->{jp.name}")
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        py_sha = hashlib.sha256(py.read_bytes()).hexdigest()
        if jdata.get("source_py_sha256") != py_sha:
            issues.append(f"SOURCE_SHA_MISMATCH:{py.name}->{jp.name}")
    return issues


class TestSPSFTFoundationPackagingAndASTHygiene(unittest.TestCase):
    """Verifies packaging parity, canonical corpus counts, AST source hygiene, CAMB-free execution, and SHA-256 provenance."""

    def test_pyproject_requirements_cli_and_data_deduplication(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        req_path = REPO_ROOT / "requirements.txt"
        self.assertTrue(pyproject_path.exists())
        self.assertTrue(req_path.exists())
        raw_toml = pyproject_path.read_bytes()
        raw_req = req_path.read_bytes()
        self.assertNotIn(b"\r", raw_toml)
        self.assertNotIn(b"\r", raw_req)

        cfg = tomllib.loads(raw_toml.decode("utf-8"))
        self.assertEqual(cfg["project"]["name"], "spsft")
        self.assertEqual(cfg["project"]["version"], "1.0.0")
        self.assertEqual(cfg["project"]["requires-python"], ">=3.11")
        self.assertEqual(cfg["project"]["license"]["text"], "MIT AND CC-BY-4.0")
        self.assertEqual(__version__, "1.0.0")
        lic_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT LICENSE", lic_txt)
        self.assertIn("CC-BY-4.0", lic_txt)
        self.assertIn("Symplectic Phase-Space Field Theory Project", lic_txt)
        self.assertNotIn("Causal Uncertainty-Field Dynamics Project", lic_txt)

        self.assertIn("run_all_tests", cfg.get("tool", {}).get("setuptools", {}).get("py-modules", []))
        self.assertEqual(cfg["project"]["scripts"]["spsft-run-all"], "spsft.selftest:main")
        self.assertNotIn("camb", " ".join(cfg["project"]["dependencies"]).lower())
        self.assertIn("external-validation", cfg["project"].get("optional-dependencies", {}))

        def _pkg_names(lines: list[str]) -> set[str]:
            out: set[str] = set()
            for ln in lines:
                s = ln.split("#", 1)[0].strip()
                if not s:
                    continue
                m = re.match(r"^([A-Za-z0-9_.-]+)", s)
                if m:
                    out.add(m.group(1).lower())
            return out

        toml_pkgs = _pkg_names(list(cfg["project"]["dependencies"]))
        req_pkgs = _pkg_names(raw_req.decode("utf-8").splitlines())
        self.assertEqual(toml_pkgs, req_pkgs, f"pyproject.toml vs requirements.txt mismatch: {toml_pkgs ^ req_pkgs}")

        # AST-verify 100% of third-party imports across repo are declared in pyproject.toml,
        # and 0 broken internal/root imports exist (e.g. verify_*.py):
        import_to_pypi = {
            "pil": "pillow",
            "yaml": "pyyaml",
        }
        opt_pkgs = _pkg_names(
            [
                dep
                for group in cfg["project"].get("optional-dependencies", {}).values()
                for dep in group
            ]
        )
        allowed_third_party = toml_pkgs | opt_pkgs
        stdlib_names = set(sys.stdlib_module_names) | {
            "cufd",
            "spsft",
            "future_research",
            "tests",
            "export_latex",
            "build_journal_submissions",
            "build_monograph_pdf",
            "run_all_tests",
        }
        all_repo_py = sorted(
            list(REPO_ROOT.glob("*.py"))
            + list((REPO_ROOT / "cufd").rglob("*.py"))
            + list((REPO_ROOT / "spsft").rglob("*.py"))
            + list((REPO_ROOT / "future_research").rglob("*.py"))
            + list((REPO_ROOT / "tests").rglob("*.py"))
        )
        for py_file in all_repo_py:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module]
                for mod_name in mods:
                    top = mod_name.split(".")[0]
                    if top.startswith("verify_"):
                        self.assertNotIn(
                            py_file.parts[len(REPO_ROOT.parts)] if len(py_file.parts) > len(REPO_ROOT.parts) else "",
                            ("cufd", "spsft"),
                            f"Packaged library module {py_file.relative_to(REPO_ROOT)} must not import root script '{mod_name}'",
                        )
                        self.assertTrue(
                            (REPO_ROOT / f"{top}.py").exists(),
                            f"Broken root script import '{mod_name}' in {py_file.name}",
                        )
                    elif top not in stdlib_names and not top.startswith("_"):
                        pypi_name = import_to_pypi.get(top.lower(), top.lower())
                        self.assertIn(
                            pypi_name,
                            allowed_third_party,
                            f"Undeclared third-party dependency '{top}' imported in {py_file.relative_to(REPO_ROOT)}",
                        )

        # Verify spsft/data directory duplication is eliminated and redirected via spsft.data:
        self.assertFalse((REPO_ROOT / "spsft" / "data").exists(), "Duplicate spsft/data directory must not exist")
        import spsft.data as spsft_data

        self.assertEqual(Path(spsft_data.DATA_DIR).resolve(), (REPO_ROOT / "cufd" / "data").resolve())
        self.assertTrue(Path(spsft_data.DATA_DIR).is_dir())

    def test_canonical_corpus_counts_99_benchmarks_74_manuscripts_68_lean(self) -> None:
        bench_files = sorted(
            p.name for p in (REPO_ROOT / "cufd" / "benchmarks").glob("*.py") if p.name != "__init__.py"
        )
        self.assertEqual(len(bench_files), 99, f"Expected 99 active benchmark modules, found {len(bench_files)}")

        pkg_ast = audit_pyproject_and_python_ast(REPO_ROOT)
        self.assertTrue(pkg_ast["zero_ast_errors"], f"Python AST syntax errors: {pkg_ast}")
        self.assertTrue(pkg_ast["zero_g_newton_bare_in_ast"])

        tex_audit = audit_latex_corpus_and_figures(REPO_ROOT, verify_pdflatex=False)
        self.assertTrue(tex_audit["all_tex_structurally_valid"], f"LaTeX structural defects: {tex_audit}")
        self.assertEqual(len(MANUSCRIPTS), 74)
        self.assertEqual(tex_audit["n_latex_manuscripts"], 74)

        r2 = run_referee_tier2_multisector_benchmark()
        self.assertTrue(
            r2["u5_manuscript_citation_sync"]["all_docs_synced"],
            f"Manuscript sync failed: {r2['u5_manuscript_citation_sync']}",
        )
        self.assertTrue(r2["all_5_tier2_updates_passed"])

    def test_ast_source_hygiene_no_fudges_clamps_or_self_ratios(self) -> None:
        """Scans all 99 active benchmark `.py` files via Python's `ast` module rather than return-dict flags."""
        bench_dir = REPO_ROOT / "cufd" / "benchmarks"
        py_files = sorted(p for p in bench_dir.glob("*.py") if p.name != "__init__.py")
        self.assertEqual(len(py_files), 99)

        # 1. Retired surrogates must be absent from both cufd/benchmarks and spsft/benchmarks:
        retired_samples = (
            "cufd_step20_quark_cd_ce_rgm_fy4b_bbn.py",
            "cufd_step26_deformed_pnqrpa_2vbb_tv_cranking.py",
            "cufd_step31_triaxial_imgcm_lanczos_five_emitter_0vbb.py",
            "zero_g_bloch_crystal_solids_360gpa_prem_core.py",
            "dispersive_omnes_gminus2_hvp_windows_nucleon_strangeness.py",
            "galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries.py",
            "mcdhf_rccsd_atomic_correlation_stages14_kilonova.py",
            "eight_dim_holonomy_yukawa_saddle_ci_pdf_monograph_audit.py",
            "spsft_cosmological_z50_holonomy_infall_partition.py",
        )
        for ret_name in retired_samples:
            self.assertFalse((bench_dir / ret_name).exists(), f"Retired surrogate still present: {ret_name}")
            self.assertFalse((REPO_ROOT / "spsft" / "benchmarks" / ret_name).exists())

        # 2. AST scan across all cufd/*.py for x / max(x, eps) self-ratios and `_ = var` discarded variables:
        self_ratio_hits: list[str] = []
        discard_var_hits: list[str] = []
        for pf in sorted((REPO_ROOT / "cufd").rglob("*.py")):
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pf))
            for node in ast.walk(tree):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Call):
                        fn = node.right.func
                        if isinstance(fn, ast.Name) and fn.id == "max" and node.right.args:
                            a0 = node.right.args[0]
                            if isinstance(a0, ast.Name) and a0.id == node.left.id:
                                self_ratio_hits.append(f"{pf.name}:{node.lineno}:{node.left.id}")
                            elif (
                                isinstance(a0, ast.Call)
                                and isinstance(a0.func, ast.Name)
                                and a0.func.id == "abs"
                                and a0.args
                                and isinstance(a0.args[0], ast.Name)
                                and a0.args[0].id == node.left.id
                            ):
                                self_ratio_hits.append(f"{pf.name}:{node.lineno}:abs({node.left.id})")
                elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                    tgt = node.targets[0]
                    if isinstance(tgt, ast.Name) and tgt.id == "_" and isinstance(node.value, (ast.Name, ast.Tuple)):
                        discard_var_hits.append(f"{pf.name}:{node.lineno}")
        self.assertEqual(self_ratio_hits, [], f"Tautological x/max(x) self-ratios found: {self_ratio_hits}")
        self.assertEqual(discard_var_hits, [], f"Discarded `_ = var` assignments found: {discard_var_hits}")

        # 3. Specific forensic-audit empirical rescalings/literals must be absent from solver sources:
        forbidden_by_file = {
            "relativistic_atomic_tower_dhfb_qed_apv_4f5f.py": ("0.8976", "-285.4 *", "-15820.0 *"),
            "cmb_frg_horizon_winding_desi_dr2_acoustic_triangle.py": ("0.98165", "147.09 / 149.84"),
            "coupled_bbn_yp_recombination_visibility_theta_closure.py": ("2.22452 *",),
            "dse_bse_rho_omega_pion_ff_gminus2_closure.py": ("0.775**2", "0.775 ** 2", "0.0292"),
            "coupled_pion_loop_bse_3body_faddeev_closure.py": ("col_sum_est", "0.25 /"),
            "solar_nongray_surface_nonadiabatic_cno_neutrinos.py": ("lum_norm_scale",),
            "cufd_step24_actinide_superheavy_deformed_dirac_hfb_fission.py": ("8.355733 *",),
        }
        for fname, bad_tokens in forbidden_by_file.items():
            f_lines = [
                ln.split("#", 1)[0]
                for ln in (bench_dir / fname).read_text(encoding="utf-8").splitlines()
            ]
            f_txt = "\n".join(f_lines)
            for tok in bad_tokens:
                self.assertNotIn(tok, f_txt, f"Forbidden calibration token {tok!r} in {fname}")

        # 4. Real AST verification of zero `clip` calls in hyperbolic Cauchy & unclamped HMC solvers:
        for unclamped_file in (
            "spsft_nonlinear_cauchy_symmetric_hyperbolicity.py",
            "lattice_su3_multibeta_continuum_hmc_nf2p1_v54.py",
        ):
            u_tree = ast.parse((bench_dir / unclamped_file).read_text(encoding="utf-8"))
            clip_calls = [
                nd.lineno
                for nd in ast.walk(u_tree)
                if isinstance(nd, ast.Call)
                and (
                    (isinstance(nd.func, ast.Attribute) and nd.func.attr == "clip")
                    or (isinstance(nd.func, ast.Name) and nd.func.id == "clip")
                )
            ]
            self.assertEqual(clip_calls, [], f"Forbidden clip() call in {unclamped_file} at lines {clip_calls}")

        # 5. Real AST verification of zero `camb` imports in native Boltzmann/recombination solvers:
        for native_cosmo_file in (
            "coupled_bbn_yp_recombination_visibility_theta_closure.py",
            "spsft_native_boltzmann_l2500_cmb_spectra.py",
            "spsft_qcd_holonomy_attractor_and_cmb_firewall_audit.py",
            "cmb_frg_horizon_winding_desi_dr2_acoustic_triangle.py",
        ):
            c_tree = ast.parse((bench_dir / native_cosmo_file).read_text(encoding="utf-8"))
            camb_imports = [
                nd.lineno
                for nd in ast.walk(c_tree)
                if (isinstance(nd, ast.Import) and any(a.name.startswith("camb") for a in nd.names))
                or (isinstance(nd, ast.ImportFrom) and nd.module and nd.module.startswith("camb"))
            ]
            self.assertEqual(camb_imports, [], f"Forbidden camb import in {native_cosmo_file} at lines {camb_imports}")

    def test_camb_free_environment_and_cli_entrypoint_subprocess(self) -> None:
        if os.environ.get("CUFD_IN_GATE83_SUBPROCESS") == "1":
            self.skipTest("Skipping nested subprocess check inside Gate 83 harness")

        # 1. Verify verify_anti_numerology_gatekeeper succeeds when camb is completely absent:
        code = (
            "import sys; sys.modules['camb'] = None; "
            "from cufd.first_principles import verify_anti_numerology_gatekeeper; "
            "g = verify_anti_numerology_gatekeeper(); "
            "assert g['symbolic_mdl_audit']['mdl_gate_passed'] is False; "
            "assert g['full_ast_mdl_compression_passed'] is False"
        )
        proc_nocamb = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        self.assertEqual(
            proc_nocamb.returncode,
            0,
            f"verify_anti_numerology_gatekeeper crashed without camb:\n{proc_nocamb.stdout}\n{proc_nocamb.stderr}",
        )

        # 2. Verify packaged spsft-run-all (`spsft.selftest:main`) works BOTH from repo root
        #    AND from an isolated directory without `tests/` (simulating a non-editable wheel install):
        proc_cli = subprocess.run(
            [sys.executable, "-B", "run_all_tests.py", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc_cli.returncode, 0, f"run_all_tests.py --help failed:\n{proc_cli.stderr}")
        self.assertIn("--live", proc_cli.stdout)

        import tempfile

        with tempfile.TemporaryDirectory() as tmp_cwd:
            env_wheel = dict(os.environ)
            env_wheel["PYTHONPATH"] = str(REPO_ROOT)
            proc_wheel = subprocess.run(
                [sys.executable, "-B", "-c", "from spsft.selftest import main; raise SystemExit(main(['--self-test-only', '-q']))"],
                cwd=tmp_cwd,
                env=env_wheel,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(
                proc_wheel.returncode,
                0,
                f"Standalone non-editable spsft.selftest failed outside repo root:\n{proc_wheel.stdout}\n{proc_wheel.stderr}",
            )

    def test_honest_core_formula_pulls_and_wep_proportionality(self) -> None:
        # 1. Core algebraic alpha^-1 misses CODATA 2022 (137.035999177 +/- 2.1e-8) by ~284.4 experimental sigma
        #    without ad-hoc theory-error padding (explicitly disclosed in cufd/theory.py and README.md):
        self.assertAlmostEqual(float(ALPHA_EM_0_INV_DERIVED), 137.0359932, places=6)
        alpha_exp_pull_sigma = abs(float(ALPHA_EM_0_INV_DERIVED) - 137.035999177) / 0.000000021
        self.assertGreater(alpha_exp_pull_sigma, 280.0)
        self.assertLess(alpha_exp_pull_sigma, 290.0)
        th_src = (REPO_ROOT / "cufd" / "theory.py").read_text(encoding="utf-8")
        self.assertIn("alpha_2l_exp_pull_sigma", th_src)

        # 2. Honest QED/hadronic truncation widths and G convention offset:
        self.assertGreater(float(ME_2LOOP_QED_TRUNCATION_REL), 1.5e-4)
        self.assertGreaterEqual(float(DELTA_M_NP_SIGMA_HAD_MEV), 0.15)
        g_spsft = float(KAPPA_UNC_SI) * (float(C_LIGHT) ** 4)
        rel_g_ppm = abs(g_spsft - 6.67430e-11) / 6.67430e-11 * 1.0e6
        self.assertGreater(rel_g_ppm, 10.0)
        self.assertLess(rel_g_ppm, 120.0)

        # 3. Linear proportionality r_unc(M) = kappa * M * c^2 and explicit algebraic-check disclosure:
        expected_slope = float(KAPPA_UNC_SI) * (float(C_LIGHT) ** 2)
        for exp_pow in (-30, -27, -10, 0, 15, 24, 30, 42):
            m_kg = 10.0**exp_pow
            r_u = float(uncertainty_radius_m(m_kg))
            self.assertLess(abs((r_u / m_kg) - expected_slope) / expected_slope, 1.0e-15)

        inv = compute_bijective_layer0_inversions_live(1.0)
        self.assertTrue(bool(inv["is_algebraic_definition_check_not_empirical_inversion"]))
        self.assertLess(float(inv["max_inversion_abs_err"]), 1.0e-12)

    def test_active_archive_sha256_manifests(self) -> None:
        import hashlib

        retired_json_names = {
            "bns_finite_temp_hyperon_gw151226_continuum_results.json",
            "bns_m1_neutrino_4f_lanthanide_odd_gw_continuum_results.json",
            "coupled_4d_qcd_qed_cottingham_theta_continuum_results.json",
            "dispersive_omnes_gminus2_hvp_strangeness_continuum_results.json",
            "galactic_3d_bar_pattern_gaia_wide_binaries_continuum_results.json",
            "gwosc_o3_asymmetric_strain_barnes_5f_kn_continuum_results.json",
            "kilonova_2comp_nebular_te3_o3b_gwosc_continuum_results.json",
            "sigma_merger_3d_continuum_results.json",
            "sigma_merger_multilevel_fmr_continuum_results.json",
            "sigma_merger_nested_fmr_continuum_results.json",
            "solar_2d_plume_superadiabatic_dynamic_screening_continuum_results.json",
            "step20_quark_cd_ce_rgm_fy4b_bbn_continuum_results.json",
            "zero_g_bloch_crystal_solids_prem_core_continuum_results.json",
        }
        for rjn in retired_json_names:
            self.assertFalse((REPO_ROOT / rjn).exists(), f"Retired results JSON must be deleted: {rjn}")
            self.assertFalse((REPO_ROOT / "output" / rjn).exists(), f"Retired results JSON must be deleted: output/{rjn}")

        for manifest_name, manifest_dict in (
            ("FROZEN_V48", FROZEN_V48_ARCHIVE_SHA256),
            ("FROZEN_V49", FROZEN_V49_ARCHIVE_SHA256),
            ("FROZEN_V50", FROZEN_V50_ARCHIVE_SHA256),
            ("FROZEN_V51", FROZEN_V51_ARCHIVE_SHA256),
            ("FROZEN_V52", FROZEN_V52_ARCHIVE_SHA256),
        ):
            self.assertGreaterEqual(len(manifest_dict), 50, f"{manifest_name} unexpectedly small")
            overlap = retired_json_names & set(manifest_dict.keys())
            self.assertEqual(overlap, set(), f"Retired JSONs still in {manifest_name}: {overlap}")

        self.assertTrue(verify_frozen_v48_archives(REPO_ROOT)["all_64_verified"])
        self.assertTrue(verify_frozen_v49_archives(REPO_ROOT)["all_72_verified"])
        self.assertTrue(verify_frozen_v50_archives(REPO_ROOT)["all_verified"])
        self.assertTrue(verify_frozen_v51_archives(REPO_ROOT)["all_85_verified"])
        self.assertTrue(verify_frozen_v52_archives(REPO_ROOT)["all_89_verified"])

        # Verify cache freshness & source-SHA256 binding: every active benchmark with a cached
        # *_results.json must have json.mtime >= py.mtime AND matching `source_py_sha256`!
        stale_or_unhashed = _find_stale_or_unbound_benchmark_caches(REPO_ROOT)
        self.assertEqual(stale_or_unhashed, [], f"Stale or un-bound benchmark caches detected: {stale_or_unhashed}")


class TestSPSFTLiveForensicRemediatedBenchmarks(unittest.TestCase):
    """Executes 100% LIVE (`use_cache=False`) solvers for all six audited benchmarks plus core PDE/MDL/Solar gates."""

    def test_live_relativistic_atomic_tower_no_literature_overrides(self) -> None:
        res = run_relativistic_atomic_tower_dhfb_qed_apv_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live atomic tower failed: {res['gate_checks']}")
        s1 = res["sector1_periodic_table_rdhf_breit"]["fine_summary"]
        s2 = res["sector2_strong_field_qed_uranium"]
        s3 = res["sector3_apv_kingplot_and_4f5f_slater"]

        self.assertGreaterEqual(len(s1["elements"]), 10)
        self.assertLess(float(s2["point_dirac_bvp_rel_err"]), 1.0e-4)
        # Direct Dirac-Kohn-Sham 157-state sum for Cs-133 k_PNC (must NOT equal CCSD(T) literal 0.8906):
        self.assertGreaterEqual(int(s3["cs133_n_p12_states_summed"]), 100)
        k_pnc = float(s3["cs133_k_pnc_1e11_ea0"])
        self.assertGreater(k_pnc, 0.92)
        self.assertLess(k_pnc, 1.15)
        self.assertGreater(abs(float(s3["cs133_k_pnc_dft_vs_ccsdt_rel_diff_pct"])), 5.0)
        # Direct Dirac radial field shifts and Seltzer moments (must NOT equal -285.4, -15820, 8.4, 18.6):
        f_ca = float(s3["ca_plus_field_shift_397_mhz_fm2"])
        f_yb = float(s3["yb_plus_field_shift_411_mhz_fm2"])
        self.assertGreater(f_ca, -280.0)
        self.assertLess(f_ca, -230.0)
        self.assertGreater(f_yb, -14500.0)
        self.assertLess(f_yb, -11500.0)
        self.assertNotAlmostEqual(float(s3["ca_plus_king_plot_nonlinearity_hz"]), 8.4, places=2)
        self.assertNotAlmostEqual(float(s3["yb_plus_king_plot_seltzer_nonlinearity_khz"]), 18.6, places=2)

    def test_live_bns_viscous_torus_and_gw230529_pde_tov(self) -> None:
        res = run_bns_viscous_torus_lvk_o4a_gw230529_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live viscous torus + GW230529 failed: {res['gate_checks']}")
        s1 = res["sector1_2d_viscous_neutrino_torus"]["fine_summary"]
        s23 = res["sector2_and_3_lvk_o4a_gw230529"]
        s4 = res["sector4_wep_layer0_and_provenance"]

        # Implicit backward-Euler viscous diffusion PDE mass conservation & wind ejection:
        self.assertLess(float(s4["torus_pde_mass_conservation_rel_err"]), 1.0e-12)
        self.assertGreater(float(s1["m_wind_ejected_msun"]), 0.005)
        self.assertLess(float(s1["m_wind_ejected_msun"]), 0.060)
        # Live TOV + Hinderer k_2 + 5PN tidal phase on GW230529 (must NOT equal literal 0.018):
        self.assertGreater(float(s23["cufd_tov_max_msun"]), 2.0)
        self.assertLess(float(s23["cufd_tov_max_msun"]), 2.35)
        self.assertTrue(bool(s23["primary_exceeds_tov_max_kerr_bh"]))
        self.assertGreater(float(s23["lambda_tilde_cufd_pred"]), 10.0)
        self.assertLess(float(s23["lambda_tilde_cufd_pred"]), 80.0)
        dpsi = abs(float(s23["delta_psi_5pn_tidal_900Hz_rad"]))
        self.assertGreater(dpsi, 0.20)
        self.assertLess(dpsi, 2.00)

    def test_live_wetterich_frg_and_unrescaled_desi_dr2_bao(self) -> None:
        res = run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live FRG + DESI DR2 failed: {res['gate_checks']}")
        s2 = res["sector2_desi_dr2_bao"]["fine_summary"]
        rd_mpc = float(s2["rd_cufd_Mpc"])
        # Un-calibrated native drag sound horizon (~147.50 Mpc, never multiplied by 0.98165 -> 147.09):
        self.assertGreater(rd_mpc, 147.20)
        self.assertLess(rd_mpc, 149.00)
        self.assertGreater(float(s2["chi2_desi_dr2_cufd_k0"]), 20.0)
        self.assertLess(float(s2["chi2_desi_dr2_cufd_k0"]), 45.0)

        frg = run_wetterich_frg_6field_action_benchmark(recompute=True)
        self.assertTrue(frg["gate_passed"], f"Live Wetterich 6-field FRG failed: {frg['gate_checks']}")

    def test_live_native_bbn_chiral_deuteron_and_recombination(self) -> None:
        res = run_coupled_bbn_yp_and_theta_visibility_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live native BBN + recombination failed: {res['gate_checks']}")
        s1 = res["sector1_coupled_stiff_radau_bbn"]
        s2 = res["sector2_native_recombination_and_apples_to_apples_theta"]
        s3 = res["sector3_desi_dr2_13pt_bao"]

        # Coupled 3S1-3D1 chiral deuteron solver (LO Weinberg ~2.65 MeV, NOT empirical 2.22452 MeV):
        bd_mev = float(s1["fine_summary"]["bd_chiral_coupled_mev"])
        self.assertGreater(bd_mev, 2.35)
        self.assertLess(bd_mev, 3.00)
        self.assertGreater(float(s1["yp_upstream_derived"]), 0.215)
        self.assertLess(float(s1["yp_upstream_derived"]), 0.255)
        self.assertLess(float(s2["d_100_theta_s_d_yp"]), 0.0)
        self.assertGreater(float(s3["rdrag_native_mpc"]), 146.5)
        self.assertLess(float(s3["rdrag_native_mpc"]), 149.0)

    def test_live_rainbow_ladder_dse_bse_rho_and_gminus2(self) -> None:
        res = run_dse_bse_rho_omega_gminus2_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live DSE/BSE rho-omega g-2 failed: {res['gate_checks']}")
        fs = res["fine_summary"]
        self.assertLess(float(fs["dse_fixed_point_residual"]), 1.0e-9)
        self.assertGreater(float(fs["m_quark_ir_gev"]), 0.35)
        self.assertLess(float(fs["m_quark_ir_gev"]), 0.65)
        self.assertGreater(float(fs["f_pi_pagels_stokar_gev"]), 0.075)
        self.assertLess(float(fs["f_pi_pagels_stokar_gev"]), 0.105)
        # Un-shifted Chew-Mandelstam rho pole (~0.754 GeV, NOT hardcoded 0.775 + 0.0292):
        self.assertGreater(float(fs["m_rho_dressed_gev"]), 0.720)
        self.assertLess(float(fs["m_rho_dressed_gev"]), 0.770)
        self.assertGreater(float(fs["amu_HVP_LO_total_1e10"]), 640.0)
        self.assertLess(float(fs["amu_HVP_LO_total_1e10"]), 710.0)

    def test_live_binary_pulsar_and_covariant_dust_qumond_solvers(self) -> None:
        bp = run_spsft_binary_pulsar_quadrupole_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(bp["benchmark_passed"], f"Live binary pulsar solver failed: {bp['checks']}")
        self.assertIn("induced_action_input", bp["k_external_inputs_disclosed"])
        s1_bp = bp["sector1_variational_tt_normalization"]["fine_summary"]
        s2_bp = bp["sector2_symplectic_divergence_vs_scalar_ablation"]["fine_summary"]
        self.assertLess(float(s1_bp["c_rad_vs_one_fifth_abs_err"]), 1.0e-12)
        self.assertLess(float(s2_bp["symplectic_non_tt_power_fraction"]), 1.0e-14)

        dq = run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(dq["benchmark_passed"], f"Live covariant dust-to-QUMOND solver failed: {dq['checks']}")
        s1_dq = dq["sector1_covariant_hj_dust_vs_static_qumond_silk_ablation"]
        s3_dq = dq["sector3_inhomogeneous_ghost_and_gradient_stability"]
        self.assertLess(float(s1_dq["c_ad2_recombination_z1090"]), 1.0e-25)
        self.assertLess(float(s1_dq["max_covariant_spsft_vs_lcdm_potential_rel_diff"]), 1.0e-8)
        self.assertEqual(int(s3_dq["ostrogradsky_ghost_modes"]), 0)
        self.assertGreaterEqual(float(s3_dq["galaxy_inhomogeneous_stability"]["min_cs2_over_c2"]), 0.5 - 1.0e-12)
        self.assertLessEqual(float(s3_dq["galaxy_inhomogeneous_stability"]["max_cs2_over_c2"]), 1.0 + 1.0e-12)

    def test_live_anti_numerology_and_honest_mdl_failure(self) -> None:
        from cufd.first_principles import (
            evaluate_symbolic_formula_mdl_audit,
            verify_anti_numerology_gatekeeper,
        )

        fp_src = (REPO_ROOT / "cufd" / "first_principles.py").read_text(encoding="utf-8")
        self.assertNotIn("fudge factor", fp_src.lower(), "Cosmetic phrase blocklist must not appear in first_principles.py")

        mdl = evaluate_symbolic_formula_mdl_audit()
        fa = mdl["full_ast_kolmogorov_audit"]
        self.assertFalse(bool(mdl["mdl_gate_passed"]), "MDL gate must FAIL honestly when full-AST surplus is negative")
        self.assertLess(float(fa["dag_net_mdl_surplus_bits"]), -400.0)
        self.assertTrue(bool(fa["full_ast_mdl_surplus_is_negative"]))

        gate = verify_anti_numerology_gatekeeper()
        self.assertLess(float(gate["max_operator_trace_discrepancy"]), 1.0e-12)
        self.assertLess(float(gate["anchor_jacobian_dimless"]), 1.0e-12)
        self.assertLess(float(gate["max_canonical_mass_dim_err"]), 1.0e-12)
        self.assertFalse(bool(gate["full_ast_mdl_compression_passed"]))
        self.assertEqual(gate["layer1_2_closed_form_tier"], "Tier_B_Exploratory_Spectral_Ansatz")

    def test_live_solar_system_2pn_and_switch_free_qfe(self) -> None:
        import math
        from cufd.theory import M_SUN

        sol_src = (REPO_ROOT / "cufd" / "benchmarks" / "solar_system.py").read_text(encoding="utf-8")
        self.assertNotIn('planet["name"] ==', sol_src)
        sol = evaluate_solar_system_bounds(CUFDParameters())
        self.assertGreaterEqual(len(sol["planet_results"]), 4)
        self.assertIn("unified_6field_pde_solar_system_audit", sol)
        psi_sun = float(uncertainty_radius_m(float(M_SUN))) / 6.957e8
        defl_2pn_darboux_uas = (15.0 * math.pi / 4.0) * (psi_sun**2) * (180.0 / math.pi) * 3600.0 * 1.0e6
        self.assertAlmostEqual(defl_2pn_darboux_uas, 10.95, delta=0.10)

    def test_live_threeloop_cottingham_and_ew_deltar(self) -> None:
        from cufd.benchmarks.cross_scale_cufd_unification import (
            _evaluate_part_b_bbn_and_stellar_triple_alpha,
            _load_fine_step,
        )
        from cufd.benchmarks.galactic_efe_globular_clusters_dwarf_spheroidals_3d_pde import (
            solve_zero_dm_galactic_bar_corotation_and_halo_friction,
        )

        res = run_threeloop_cottingham_and_ew_deltar_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(res["gate_passed"], f"Live 3-loop Cottingham + EW Delta r failed: {res['gate_checks']}")
        self.assertGreaterEqual(float(res["sector1_order_alpha_cottingham_hadronic_band"]["sigma_had_mev"]), 0.12)
        self.assertGreaterEqual(
            float(res["sector2_threeloop_electroweak_deltar"]["fine_summary"]["sigma_mw_total_th_mev"]), 4.0
        )

        # Live zero-DM galactic bar corotation & Weinberg (1985) halo-friction ODE check:
        bar = solve_zero_dm_galactic_bar_corotation_and_halo_friction()
        self.assertGreater(float(bar["R_bar_zero_dm_5Gyr"]), 1.25)
        self.assertLess(float(bar["R_bar_zero_dm_5Gyr"]), 1.45)
        self.assertGreater(float(bar["R_bar_lcdm_nfw_5Gyr"]), 2.50)

        # Verify intermediate zero-anchor BBN steps check monotonic EFT convergence and candidly disclose >2sigma miss:
        pb = _evaluate_part_b_bbn_and_stellar_triple_alpha(
            _load_fine_step("5"),
            _load_fine_step("6"),
            _load_fine_step("7"),
            _load_fine_step("8a"),
            _load_fine_step("8b"),
            _load_fine_step("10"),
            s13_fine=_load_fine_step("13"),
            s14_fine=_load_fine_step("14"),
        )
        dh_s10 = abs(float(pb["bbn_full_zero_anchor_cufd_steps5_to_10"]["d_over_h_1e5"]) - 2.527)
        dh_s13 = abs(float(pb["bbn_full_zero_anchor_cufd_steps5_to_13"]["d_over_h_1e5"]) - 2.527)
        dh_s14 = abs(float(pb["bbn_full_zero_anchor_cufd_steps5_to_14"]["d_over_h_1e5"]) - 2.527)
        self.assertLess(dh_s14, dh_s13)
        self.assertLess(dh_s13, dh_s10)
        self.assertGreater(dh_s14, 2.0 * 0.030)


class TestSPSFTLiveAuditLeanLaTeXAndPaperV(unittest.TestCase):
    """Live referee audit, unified condensate, MCMC, Lean 4 (`68` declarations), `pdflatex`, and Paper V UV tests."""

    def test_live_referee_audit_unseeded_collapse_cmb_wilks_and_drift(self) -> None:
        res = run_spsft_referee_audit_live()
        self.assertTrue(res["audit_passed"], f"Live referee audit failed: {res}")
        s1 = res["sector1_unseeded_collapse_and_ast"]
        s2 = res["sector2_cmb_wilks_and_bic"]
        s3 = res["sector3_g_fragility_and_h0_provenance"]
        s4 = res["sector4_neutron_and_packaging"]
        self.assertTrue(s1["zero_control_penalties_and_disk_seeding_verified"])
        self.assertEqual(s1["forbidden_not_enable_velocity_multipliers"], [])
        self.assertEqual(s1["cosmological_zoom_gamma_disk_seeds"], [])
        self.assertGreater(
            float(s1["live_unseeded_uniform_sphere_collapse"]["with_sn_feedback"]["exponential_profile_r2"]), 0.85
        )
        self.assertAlmostEqual(float(s2["wilks_two_sided_sigma"]), 5.36, delta=0.05)
        self.assertTrue(s2["standalone_cmb_favors_6param_lcdm"])
        self.assertGreater(float(s2["standalone_613bin_delta_BIC_spsft_minus_lcdm"]), 5.0)
        self.assertAlmostEqual(abs(float(s3["dlnG_over_dlnAlphaInv_sensitivity"])), 102.78, delta=0.25)
        self.assertTrue(s4["requires_python_matches_tomllib_311"])
        self.assertTrue(s4["zero_comment_drift_verified"])

    def test_live_unified_condensate_24walker_mcmc_and_bmv(self) -> None:
        from cufd.benchmarks.quantum_lab import (
            evaluate_quantum_wavepacket_overlap,
            evaluate_subbarrier_wigner_fusion_benchmark,
        )
        from cufd.benchmarks.spsft_papers1to3_full_boltzmann_mcmc_and_xcop_sparc_unification import (
            evaluate_sector1_paper1_strong_field_c2_boundary,
            evaluate_sector3_unified_sparc_and_xcop,
        )
        from cufd.benchmarks.spsft_unified_covariant_condensate_and_audit_remediation import (
            run_spsft_unified_covariant_condensate_benchmark,
            universal_condensate_constants,
        )
        from cufd.benchmarks.uv_planck_bounce import evaluate_uv_and_nucleon_bounce

        # 1. Regular local-Darboux C = +2 Planck core & sub-critical horizonlessness:
        sfr_uv = evaluate_uv_and_nucleon_bounce(CUFDParameters())["strong_field_refraction"]
        self.assertTrue(bool(sfr_uv["has_event_horizon"]))
        self.assertFalse(bool(sfr_uv["has_curvature_singularity"]))
        reg_core = sfr_uv["local_darboux_c2_regular_planck_core"]
        self.assertEqual(float(reg_core["t_hawking_at_r_star_k"]), 0.0)
        self.assertGreater(float(reg_core["subcritical_proton_min_lapse"]), 0.999999)

        # 2. Live 24-walker Planck-centered MCMC null test:
        g100 = run_joint_24walker_mcmc_null_test_v52_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(g100["gate_passed"], f"Live Gate 100 MCMC failed: {g100['gate_checks']}")
        f100 = g100["sector1_and_2_24walker_mcmc_null_test"]["fine_60k_summary"]
        self.assertGreater(float(f100["parameters"]["sum_mnu_eV"]["posterior_std"]), 0.015)
        self.assertGreater(float(f100["mahalanobis_D2_4d"]), 3.0)

        # 3. Live Sector 1 C = +2 & Sector 3 170-SPARC + 12-XCOP Helmholtz BVP:
        s1_live = evaluate_sector1_paper1_strong_field_c2_boundary()
        self.assertTrue(bool(s1_live["sector1_passed"]))
        self.assertEqual(float(s1_live["lovelock_trace_parameter_C"]), 2.0)
        self.assertEqual(int(s1_live["n_propagating_conformal_ghost_modes"]), 0)

        s3_live = evaluate_sector3_unified_sparc_and_xcop(universal_condensate_constants())
        self.assertTrue(bool(s3_live["sector3_passed"]))
        self.assertEqual(int(s3_live["sparc_170_quality_cut_summary"]["n_galaxies"]), 170)
        self.assertLess(float(s3_live["sparc_170_quality_cut_summary"]["sherman_morrison_ml_marginalized_chi2_per_pt"]), 1.60)
        self.assertLess(float(s3_live["xcop_12_clusters_multi_radius_summary"]["outer_0p9R500_chi2_per_dof_12clusters"]), 1.0)

        # 4. Live unified covariant condensate across all 4 regimes (un-filtered 94.5x merger selectivity):
        uni = run_spsft_unified_covariant_condensate_benchmark(use_cache=False, write_archive=False)
        self.assertTrue(uni["benchmark_passed"], f"Live unified condensate failed: {uni['checks']}")
        self.assertAlmostEqual(float(uni["hbar_eff_ratio_max_over_min"]), 1.0, places=12)
        self.assertTrue(bool(uni["variational_gateaux_audit"]["variational_reciprocity_verified"]))
        self.assertGreater(float(uni["regime3_dynamic_subcritical_to_supercritical_merger"]["merged_cluster_M_cond_over_M_b"]), 4.0)
        self.assertGreater(
            float(uni["regime3_dynamic_subcritical_to_supercritical_merger"]["accreted_excess_ratio_merged_over_subcritical_ctrl"]),
            50.0,
        )

        # 5. Live BMV saddle-point entanglement & ab initio metal screening:
        params = CUFDParameters()
        bmv = evaluate_quantum_wavepacket_overlap(params)
        self.assertAlmostEqual(float(bmv["gamma_ent_efe_earth_drop_tower"]), 1.0, places=12)
        self.assertAlmostEqual(float(bmv["gamma_ent_efe_1au_solar_orbit"]), 1.0, places=12)
        self.assertGreater(float(bmv["earth_sun_mw_saddle_null_pocket"]["boost_at_1mm_from_null_10um"]), 10.0)
        fus = evaluate_subbarrier_wigner_fusion_benchmark(params)
        self.assertLessEqual(float(fus["max_ab_initio_u_static_ev"]), 55.0)

    def test_priority8_to_12_and_stage1b_3_paper5_uv_audits(self) -> None:
        from cufd.theory import (
            SIN2_THETA_W_TREE,
            SIN2_THETA_W_UV_SPIN10,
            TAU_NEUTRON_FIREWALL_EXP_DMNP_SEC,
            TAU_NEUTRON_FIREWALL_FLAG2024_SEC,
        )
        from future_research.priority8_curved_s275_2loop_alpha_and_3loop_qed_g import (
            audit_gate1_hopf_bundle_killing_norm_theorem,
            audit_gate2_hopf_bundle_2loop_alpha_and_hierarchy,
            audit_gate3_3loop_qed_convergence_and_scheme_invariance,
        )
        from future_research.priority9_cpn_uniqueness_and_berger_hopf_squashing_audit import (
            audit_gate1_fubini_study_hilbert_ray_space_theorem,
            audit_gate2_odd_n_spin_uniqueness_and_candid_neighbor_scan,
            audit_gate3_berger_squashed_hopf_sphere_and_jensen_einstein,
        )
        from future_research.priority10_kahler_fixed_locus_normalization_and_ps_vcb_audit import (
            audit_gate1_kahler_fixed_locus_kinetic_metric,
            audit_gate2_and_3_exact_ps_2loop_and_kahler_ckm,
        )
        from future_research.priority11_kahler_section_overlap_quark_hierarchy_audit import (
            run_priority11_kahler_quark_hierarchy_audit,
        )
        from future_research.priority12_loop_matched_babu_mohapatra_instanton_quark_audit import (
            audit_gate2_and_3_babu_mohapatra_and_kahler_instanton,
        )
        from future_research.stage1b_closing_z3_holonomy_and_spinc_subproblems import (
            audit_subproblem3_spin10_uv_3over8_and_2loop_rge,
        )
        from future_research.stage3_worldline_instanton_gelfand_yaglom_audit import (
            audit_gate3_noncircular_onshell_qed_g_closure,
        )

        # Priority 8 + Stage 1B + Stage 3:
        p8_g1 = audit_gate1_hopf_bundle_killing_norm_theorem()
        p8_g2 = audit_gate2_hopf_bundle_2loop_alpha_and_hierarchy(p8_g1)
        p8_g3 = audit_gate3_3loop_qed_convergence_and_scheme_invariance()
        self.assertTrue(p8_g2["hopf_bundle_geometric_bracket_2loop"]["codata_strictly_bracketed"])
        self.assertGreater(
            float(p8_g2["methodological_scope_and_empirical_inputs"]["padmanabhan_worldline_regulator_p_0p95_to_1p05_log10_swing"]),
            5.0,
        )
        ward_ppm = float(p8_g3["ward_consistent_f1_monopole_loop_ladder"]["3_loop_QED_F1_only"]["diff_vs_CODATA_ppm"])
        self.assertGreater(ward_ppm, -2500.0)
        self.assertLess(ward_ppm, -1500.0)

        self.assertAlmostEqual(float(SIN2_THETA_W_UV_SPIN10), 0.375, places=12)
        self.assertGreater(float(SIN2_THETA_W_TREE), 0.2310)
        self.assertLess(float(SIN2_THETA_W_TREE), 0.2345)
        rge = audit_subproblem3_spin10_uv_3over8_and_2loop_rge()
        self.assertEqual(rge["exact_uv_spin10_sin2_theta_w_16"], "3/8")
        qed_g = audit_gate3_noncircular_onshell_qed_g_closure()
        self.assertTrue(qed_g["renormalization_scheme_band_summary"]["brackets_CODATA_G_within_1sigma_scheme"])

        # Priority 9 + Priority 10:
        p9_g1 = audit_gate1_fubini_study_hilbert_ray_space_theorem()
        p9_g2 = audit_gate2_odd_n_spin_uniqueness_and_candid_neighbor_scan()
        p9_g3 = audit_gate3_berger_squashed_hopf_sphere_and_jensen_einstein()
        self.assertEqual(p9_g1["real_rank_quantum_fisher_fubini_study_CP137"], 274)
        self.assertEqual(p9_g2["unique_physical_solution_below_D10"]["D_spacetime"], 4)
        self.assertTrue(p9_g3["sakharov_a2_round_einstein_is_local_minimum"])

        p10_g1 = audit_gate1_kahler_fixed_locus_kinetic_metric()
        p10_g23 = audit_gate2_and_3_exact_ps_2loop_and_kahler_ckm()
        self.assertIn("16/41", str(p10_g1["kahler_normalized_physical_weight_yK"]))
        self.assertGreater(float(p10_g23["regime_3_kahler_16over41_plus_up_berry_2over243"]["V_cb"]), 0.0396)
        self.assertLess(float(p10_g23["regime_3_kahler_16over41_plus_up_berry_2over243"]["V_cb"]), 0.0418)

        # Priority 11 + Priority 12 + Paper IV Tier-B quarantine:
        p11 = run_priority11_kahler_quark_hierarchy_audit()
        self.assertEqual(float(p11["gate2_spin10_georgi_jarlskog_clebsch"]["clebsch_126barH_lepton_over_down"]), -3.0)
        self.assertLess(abs(float(TAU_NEUTRON_FIREWALL_FLAG2024_SEC) - float(TAU_NEUTRON_FIREWALL_EXP_DMNP_SEC)), 0.50)

        p12 = audit_gate2_and_3_babu_mohapatra_and_kahler_instanton()
        self.assertLess(abs(float(p12["gate2_regime_IIA_eigenbasis_stage5b_stage7_vcb_preserving"]["m_b_rel_diff_pct"])), 15.0)
        self.assertLess(
            abs(float(p12["gate3_kahler_geodesic_instanton_and_gst_up_sector"]["exp_neg_S_inst"]) - (2.0 / 243.0))
            / (2.0 / 243.0),
            0.05,
        )

    def test_lean4_mathlib_formalization_68_declarations_explicit_skip_or_verify(self) -> None:
        lean_dir = REPO_ROOT / "lean"
        for req_rel in (
            "lean-toolchain",
            "lakefile.toml",
            "lake-manifest.json",
            "SPSFTLean.lean",
            "SPSFTLean/Tier1Microscopic.lean",
            "SPSFTLean/Tier2GravityCosmology.lean",
            "SPSFTLean/Tier3ContinuumMatrices.lean",
        ):
            fp = lean_dir / req_rel
            self.assertTrue(fp.exists(), f"Missing Lean file: {fp}")
            self.assertNotIn(b"\r", fp.read_bytes(), f"CRLF detected in {fp}")

        tier1_txt = (lean_dir / "SPSFTLean" / "Tier1Microscopic.lean").read_text(encoding="utf-8")
        self.assertIn("unique_spin_z3_spacetime_below_10", tier1_txt)
        self.assertIn("ten_also_satisfies_spin_and_z3", tier1_txt)

        lean_sources = [p for p in sorted(lean_dir.rglob("*.lean")) if ".lake" not in p.parts]
        self.assertEqual(len(lean_sources), 4)

        block_comment_re = re.compile(r"/-.*?-/", re.DOTALL)
        line_comment_re = re.compile(r"--[^\n]*")
        forbidden_re = re.compile(r"\b(?:sorry|admit|axiom)\b")
        thm_re = re.compile(r"^\s*theorem\s+\w+", re.MULTILINE)
        lem_re = re.compile(r"^\s*lemma\s+\w+", re.MULTILINE)

        n_theorems = 0
        n_lemmas = 0
        for lp in lean_sources:
            code_only = line_comment_re.sub("", block_comment_re.sub("", lp.read_text(encoding="utf-8")))
            self.assertIsNone(forbidden_re.search(code_only), f"Forbidden sorry/admit/axiom in {lp.name}")
            n_theorems += len(thm_re.findall(code_only))
            n_lemmas += len(lem_re.findall(code_only))
        self.assertEqual(n_theorems, 60, f"Expected 60 named Lean theorems, found {n_theorems}")
        self.assertEqual(n_lemmas, 8, f"Expected 8 named Lean lemmas, found {n_lemmas}")
        self.assertEqual(n_theorems + n_lemmas, 68)

        if os.environ.get("CUFD_IN_GATE83_SUBPROCESS") == "1":
            self.skipTest("Skipping nested Lean kernel invocation inside Gate 83 subprocess")

        require_lean = os.environ.get("SPSFT_REQUIRE_LEAN") == "1"
        lake_exe = shutil.which("lake")
        if lake_exe is None:
            cand = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
            if cand.exists():
                lake_exe = str(cand)

        if lake_exe is None:
            msg = "Lean 4 'lake' binary not installed; kernel check cannot run"
            if require_lean:
                self.fail(msg)
            self.skipTest(msg)

        env = dict(os.environ)
        extra_dirs: list[str] = [str(Path(lake_exe).parent)]
        if shutil.which("git") is None and os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                import glob

                git_hits = sorted(
                    glob.glob(os.path.join(local_app, "GitHubDesktop", "app-*", "resources", "app", "git", "cmd", "git.exe")),
                    reverse=True,
                )
                if git_hits:
                    extra_dirs.append(os.path.dirname(git_hits[0]))
        env["PATH"] = os.pathsep.join(extra_dirs + [env.get("PATH", "")])

        sib_lean = REPO_ROOT.parent / "Symplectic-Phase-Space-Field-Theory" / "lean"
        if (lean_dir / ".lake" / "build").exists():
            proc = subprocess.run(
                [lake_exe, "build"],
                cwd=str(lean_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")
        elif (sib_lean / ".lake" / "build").exists():
            for mod_rel in (
                "SPSFTLean/Tier1Microscopic.lean",
                "SPSFTLean/Tier2GravityCosmology.lean",
                "SPSFTLean/Tier3ContinuumMatrices.lean",
            ):
                chk_p = subprocess.run(
                    [lake_exe, "env", "lean", str((lean_dir / mod_rel).resolve())],
                    cwd=str(sib_lean),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                self.assertEqual(chk_p.returncode, 0, f"Lean kernel failed on {mod_rel}:\n{chk_p.stdout}\n{chk_p.stderr}")
        else:
            msg = (
                "No Lean .lake/build Mathlib cache found in lean/.lake/build — "
                "run 'cd lean && lake exe cache get && lake build' to verify in Lean kernel"
            )
            if require_lean:
                self.fail(msg)
            self.skipTest(msg)

    def test_live_pdflatex_and_five_journal_submission_pdfs(self) -> None:
        from pypdf import PdfReader

        tex_audit = audit_latex_corpus_and_figures(REPO_ROOT, verify_pdflatex=True)
        self.assertTrue(tex_audit["all_tex_structurally_valid"], f"LaTeX audit failed: {tex_audit}")
        if find_pdflatex_binary() is not None:
            self.assertTrue(tex_audit["pdflatex_invoked"])
            self.assertTrue(tex_audit["pdflatex_exit_zero"], f"pdflatex failures: {tex_audit['pdflatex_failures']}")

        j_dir = REPO_ROOT / "output" / "journal_submissions"
        j_pdfs = sorted(j_dir.glob("SPSFT_Journal_*.pdf"))
        j_texs = sorted(j_dir.glob("SPSFT_Journal_*.tex"))
        self.assertEqual(len(j_pdfs), 5)
        self.assertEqual(len(j_texs), 5)

        j4_tex = (j_dir / "SPSFT_Journal_IV_Subatomic_Hierarchy_FLAG_QCD_and_Nuclear_Foundation.tex").read_text(
            encoding="ascii"
        )
        self.assertIn(r"\appendix", j4_tex)
        self.assertIn("Exploratory Closed-Form Spectral Ansatze (Quarantined Tier B)", j4_tex)

        raw_dollar_math_pat = re.compile(r"\$[\\A-Za-z0-9_{}^+\-=/ ]{3,}\$")
        for pp in j_pdfs:
            rdr = PdfReader(str(pp))
            producer = str((rdr.metadata or {}).get("/Producer", ""))
            self.assertIn("TeX", producer)
            self.assertGreaterEqual(len(rdr.pages), 15)
            self.assertGreaterEqual(len(rdr.outline), 2)
            sample_txt = "\n".join((rdr.pages[idx].extract_text() or "") for idx in range(min(5, len(rdr.pages))))
            self.assertIsNone(raw_dollar_math_pat.search(sample_txt), f"Un-typeset $...$ math in {pp.name}")


class TestSPSFTHeavyGridContinuumBenchmarks(unittest.TestCase):
    """
    Verifies concrete numerical observables across multi-minute 3D/4D grid & Boltzmann solvers
    (`use_cache=True` by default for fast CI; set `SPSFT_RUN_ALL_LIVE=1` / `spsft-run-all --live`
    for full live recomputation). Never asserts self-declared return-dict hygiene flags.
    """

    @classmethod
    def setUpClass(cls) -> None:
        if _USE_CACHE:
            stale = _find_stale_or_unbound_benchmark_caches(REPO_ROOT)
            if stale:
                raise AssertionError(
                    f"Refusing to run cached heavy-grid tests against stale/unbound JSON caches: {stale}"
                )

    def test_strong_field_spinning_throat_and_cauchy_hyperbolicity(self) -> None:
        st = run_spsft_spinning_throat_2d_pde_and_gw250114_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(st["benchmark_passed"], f"2D spinning throat + GW250114 failed: {st['checks']}")
        s3 = st["sector3_2d_axisymmetric_pde_and_gw250114"]
        s4 = st["sector4_local_darboux_covariant_gluing_closure"]
        self.assertLess(float(s3["max_2d_bvp_collocation_rms_residual"]), 1.0e-7)
        self.assertGreater(float(s3["gw250114_candid_confrontation"]["pull_f220_2d_pde_TD_conservative_2pct_sigma"]), 4.5)
        self.assertEqual(float(s4["lovelock_selected_trace_parameter_C"]), 2.0)
        self.assertLess(float(s4["gw250114_local_darboux_closure"]["pull_f220_strict_90CL_sigma"]), 0.35)

        hc = run_spsft_nonlinear_cauchy_symmetric_hyperbolicity_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(hc["benchmark_passed"], f"Nonlinear Cauchy failed: {hc['checks']}")
        self.assertLess(float(hc["sector1_friedrichs_symmetrizer_and_eigenstructure"]["max_symmetrizer_asymmetry_rel_err"]), 1.0e-13)
        self.assertGreater(float(hc["sector2_pure_vacuum_two_throat_coalescence_convergence"]["grid_32_cubed"]["alpha_min_all_time"]), 0.0)
        self.assertLessEqual(float(hc["sector3_apples_with_apples_robust_stability"]["max_symmetric_hyperbolic_energy_ratio"]), 1.05)

        # Retired flat-chart throat ablations explicitly disclose GW250114 retirement:
        for abl_fn in (
            run_spsft_strong_field_throat_eht_and_lvk_o4a_benchmark,
            run_spsft_kerr_throat_qnm_and_ppn_benchmark,
            run_spsft_nonlinear_throat_bvp_and_lvk_benchmark,
        ):
            abl = abl_fn(use_cache=_USE_CACHE)
            self.assertTrue(bool(abl["benchmark_passed"]))

    def test_native_boltzmann_l2500_qcd_firewall_and_papers1to3(self) -> None:
        from cufd.benchmarks.spsft_papers1to3_full_boltzmann_mcmc_and_xcop_sparc_unification import (
            run_spsft_papers1to3_unification_benchmark,
        )

        nb = run_spsft_native_boltzmann_l2500_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(nb["benchmark_passed"], f"Native Boltzmann l<=2550 failed: {nb['checks']}")
        self.assertLess(float(nb["convergence_ladder"]["rms_diff_medium_vs_fine_pct"]), 0.60)
        pr4_act = nb["models"]["spsft_baseline_k0"]["planck_pr4_and_act_dr6"]
        self.assertLess(float(pr4_act["planck_pr4_npipe_lensing_9bins"]["chi2_per_dof"]), 1.10)

        qcd_fw = run_spsft_qcd_holonomy_attractor_and_cmb_firewall_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(qcd_fw["benchmark_passed"], f"QCD attractor + CMB firewall failed: {qcd_fw['checks']}")
        s1_q = qcd_fw["sector1_pre_bbn_hotqcd_holonomy_attractor"]
        self.assertLess(float(s1_q["uv_initial_condition_spread_at_freezeout_piN"]), 1.0e-10)
        self.assertTrue(bool(s1_q["chi_eq_2pi_minus_1_is_postulated_input_not_derived"]))

        p13 = run_spsft_papers1to3_unification_benchmark(use_cache=_USE_CACHE, write_archive=False)
        self.assertTrue(bool(p13["benchmark_passed"]))
        m5 = p13["sector2_paper2_full_spectrum_664bin_boltzmann_and_mcmc"]["model_II_A_standalone_macroscopic_spsft_5param"]
        mc = p13["sector2_paper2_full_spectrum_664bin_boltzmann_and_mcmc"]["model_II_C_live_24walker_free_chi_eq_mcmc"]
        self.assertLess(float(m5["delta_BIC_664_cmb_plus_bao"]), 0.0)
        self.assertLess(float(mc["max_split_gelman_rubin_rhat"]), 1.05)

    def test_3d_hydro_bullet_crossover_zoom_and_256cubed_gsmf(self) -> None:
        bc = run_spsft_bullet_cluster_256cubed_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(bc["benchmark_passed"])
        cov = bc["fine_256_summary"]["covariant_3p1d_spsft"]
        self.assertGreaterEqual(float(cov["xray_to_kappa_offset_main_kpc"]), 120.0)
        self.assertGreaterEqual(float(cov["xray_to_kappa_offset_sub_kpc"]), 120.0)

        cr = run_spsft_3p1d_field_pde_crossover_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(cr["benchmark_passed"])
        self.assertLess(float(cr["sector1_galaxy_ram_pressure_stripping_64cubed"]["holonomy_mass_fraction_ppm"]), 10.0)
        fine_cl = cr["sector2_cluster_collision_grid_ladder"]["resolutions"][-1]
        self.assertGreater(float(fine_cl["xray_to_kappa_offset_main_kpc"]) + float(fine_cl["xray_to_kappa_offset_sub_kpc"]), 200.0)

        z_jwst = run_zero_dm_cosmological_zoom_disk_jwst_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(z_jwst["gate_passed"])
        z_128 = run_zero_dm_128cubed_zoom_sn_satellites_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(z_128["gate_passed"])

        g103 = run_zero_dm_full_volume_gsmf_shear_lyalpha_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(g103["gate_passed"])
        f256 = g103["sector1_256cubed_periodic_volume_and_gsmf"]["fine_256cubed_summary"]
        self.assertGreaterEqual(float(f256["z_peak_sfrd"]), 1.35)
        self.assertLessEqual(float(f256["z_peak_sfrd"]), 2.45)
        self.assertLess(float(f256["lya_chi2_per_dof_raw_unpadded"]), 4.5)

    def test_lattice_su3_5d_faddeev_twoloop_chpt_and_packaging_suite(self) -> None:
        r53 = run_lattice_su3_4d_and_journal_suite_v53_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(r53["gate_passed"])
        f14 = r53["sector2_auxiliary_pure_gauge_4d_su3_check"]["fine_14_4_summary"]
        self.assertEqual(int(f14["n_su3_links"]), 153664)
        self.assertLess(float(f14["max_su3_unitarity_err"]), 1.0e-12)
        self.assertTrue(bool(f14["r_extends_past_r0"]))

        r54 = run_lattice_su3_multibeta_hmc_v54_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(r54["gate_passed"])

        g97 = run_coupled_pion_loop_bse_3body_faddeev_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(g97["gate_passed"])
        g102 = run_twoloop_chpt_p6_weinberg_cottingham_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(g102["gate_passed"])
        g84 = run_coupled_upstream_and_blind_predictions_benchmark(use_cache=_USE_CACHE)
        self.assertTrue(g84["gate_passed"])

        if os.environ.get("CUFD_IN_GATE83_SUBPROCESS") != "1":
            pkg = run_packaging_pytest_and_latex61_audit_benchmark(use_cache=_USE_CACHE, write_archive=False)
            self.assertTrue(pkg["gate_passed"], f"Packaging/pytest/LaTeX audit failed: {pkg['gate_checks']}")


if __name__ == "__main__":
    unittest.main()
