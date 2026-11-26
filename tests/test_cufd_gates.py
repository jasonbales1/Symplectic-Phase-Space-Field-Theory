"""
SPSFT v1.0.0 — Modular Automated Unit & Verification Test Suite
===============================================================
Dual-compatible with both Python's standard-library runner:
    python -B -m unittest discover -s tests -v
and pytest:
    pytest -q

Verifies:
  1. Zero bare gravitational coupling (G_bare === 0.0) and zero tunable parameters (k === 0) across Layer-0..2 invariants.
  2. Exact Weak Equivalence Principle (WEP) proportionality r_unc(M)/M = kappa_unc * c^2 across 60 decades.
  3. Honest UV truncation uncertainties on alpha_EM^-1(0) and G_SPSFT, PDG 2024 M_H comparison, and binary-pulsar GW flux derivation.
  4. Byte-for-byte SHA-256 preservation of all frozen v4.8-v5.2 continuum JSON archives, PEP 621 pyproject.toml (spsft 1.0.0),
     GitHub Actions CI (.github/workflows/ci.yml), Python AST hygiene, and pure-ASCII LaTeX compilation across all 84 manuscripts.
  5. All active multi-sector SPSFT verification benchmarks (with retired nuclear shell-model Steps 26-31 cleanly removed).
"""

from __future__ import annotations

import os
import sys
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd import __version__
from cufd.benchmarks.bns_viscous_neutrino_torus_outflow_lvk_o4a_gw230529 import (
    run_bns_viscous_torus_lvk_o4a_gw230529_benchmark,
)
from cufd.benchmarks.cmb_frg_horizon_winding_desi_dr2_acoustic_triangle import (
    run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark,
)
from cufd.benchmarks.coupled_4d_qcd_qed_cottingham_sub100ppm_theta_audit import (
    FROZEN_V50_ARCHIVE_SHA256,
    run_coupled_4d_qcd_qed_cottingham_theta_benchmark,
    verify_frozen_v50_archives,
)
from cufd.benchmarks.coupled_bbn_yp_recombination_visibility_theta_closure import (
    run_coupled_bbn_yp_and_theta_visibility_benchmark,
)
from cufd.benchmarks.coupled_multichannel_4pi_luscher_box_gminus2_audit import (
    run_coupled_multichannel_4pi_luscher_gminus2_benchmark,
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
from cufd.benchmarks.dispersive_omnes_gminus2_hvp_windows_nucleon_strangeness import (
    run_dispersive_omnes_gminus2_hvp_strangeness_benchmark,
)
from cufd.benchmarks.dse_bse_rho_omega_pion_ff_gminus2_closure import (
    run_dse_bse_rho_omega_gminus2_benchmark,
)
from cufd.benchmarks.eight_dim_holonomy_yukawa_saddle_ci_pdf_monograph_audit import (
    run_eight_dim_holonomy_yukawa_ci_pdf_monograph_benchmark,
)
from cufd.benchmarks.end_to_end_3d_bns_mri_polarized_kilonova_lvk_o4b import (
    run_end_to_end_3d_bns_mri_kilonova_lvk_o4b_benchmark,
)
from cufd.benchmarks.galactic_3d_bar_pattern_speed_gaia_dr3_wide_binaries import (
    run_galactic_3d_bar_pattern_gaia_wide_binaries_benchmark,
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
from cufd.benchmarks.live_3d_nbody_bar_buckling_gaia_triple_forward import (
    run_live_3d_nbody_bar_gaia_triples_benchmark,
)
from cufd.benchmarks.mcdhf_rccsd_atomic_correlation_stages14_kilonova import (
    run_mcdhf_rccsd_atomic_stages14_kilonova_benchmark,
)
from cufd.benchmarks.nonlinear_cmb_lensing_patchy_ksz_sky_injection_audit import (
    run_nonlinear_cmb_lensing_ksz_sky_injection_benchmark,
)
from cufd.benchmarks.packaging_pytest_and_latex61_compilation_audit import (
    audit_latex_corpus_and_figures,
    audit_pyproject_and_python_ast,
    run_packaging_pytest_and_latex61_audit_benchmark,
)
from cufd.benchmarks.quasiparticle_g0w0_solids_highpt_prem_transitions import (
    run_quasiparticle_g0w0_highpt_prem_benchmark,
)
from cufd.benchmarks.referee_tier2_multisector_suite import (
    run_referee_tier2_multisector_benchmark,
)
from cufd.benchmarks.relativistic_atomic_tower_dhfb_qed_apv_4f5f import (
    FROZEN_V48_ARCHIVE_SHA256,
    run_relativistic_atomic_tower_dhfb_qed_apv_benchmark,
    verify_frozen_v48_archives,
)
from cufd.benchmarks.sigma_merger_multilevel_fmr_gwosc import (
    compute_bijective_layer0_inversions_live,
)
from cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation import (
    run_spsft_binary_pulsar_quadrupole_benchmark,
)
from cufd.benchmarks.threeloop_qed_qcd_cottingham_ew_deltar_closure import (
    run_threeloop_cottingham_and_ew_deltar_benchmark,
)
from cufd.benchmarks.twoloop_chpt_p6_sunset_weinberg_cottingham_closure import (
    FROZEN_V52_ARCHIVE_SHA256,
    run_twoloop_chpt_p6_weinberg_cottingham_benchmark,
    verify_frozen_v52_archives,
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
from cufd.benchmarks.zero_g_bloch_crystal_solids_360gpa_prem_core import (
    run_zero_g_bloch_crystal_solids_prem_core_benchmark,
)
from cufd.benchmarks.spsft_strong_field_throat_eht_and_lvk_o4a import (
    run_spsft_strong_field_throat_eht_and_lvk_o4a_benchmark,
)
from cufd.benchmarks.spsft_covariant_3p1d_dust_to_qumond_stability import (
    run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark,
)
from cufd.benchmarks.spsft_nonlinear_cauchy_symmetric_hyperbolicity import (
    run_spsft_nonlinear_cauchy_symmetric_hyperbolicity_benchmark,
)
from cufd.theory import (
    ALPHA_EM_0_INV_DERIVED,
    C_LIGHT,
    DELTA_M_NP_SIGMA_HAD_MEV,
    KAPPA_UNC_SI,
    ME_2LOOP_QED_TRUNCATION_REL,
    uncertainty_radius_m,
)


class TestSPSFTFoundationAndProvenance(unittest.TestCase):
    """Core SPSFT v1.0.0 Layer-0, WEP, UV truncation budget, LaTeX AST, and frozen-archive SHA-256 tests."""

    def test_pyproject_toml_pep621_valid(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.exists(), "pyproject.toml must exist at repository root")
        raw = pyproject_path.read_bytes()
        self.assertNotIn(b"\r", raw, "pyproject.toml must use pure LF line endings")
        cfg = tomllib.loads(raw.decode("utf-8"))
        self.assertEqual(cfg["project"]["name"], "spsft")
        self.assertEqual(cfg["project"]["version"], "1.0.0")
        self.assertEqual(__version__, "1.0.0")
        self.assertIn("pytest", cfg["tool"])
        self.assertNotIn("camb", " ".join(cfg["project"]["dependencies"]).lower())
        self.assertIn("external-validation", cfg["project"].get("optional-dependencies", {}))

    def test_live_python_ast_and_81_latex_manuscript_sync(self) -> None:
        pkg_ast = audit_pyproject_and_python_ast(REPO_ROOT)
        self.assertTrue(pkg_ast["zero_ast_errors"], f"Python AST errors: {pkg_ast}")
        tex_audit = audit_latex_corpus_and_figures(REPO_ROOT)
        self.assertTrue(tex_audit["all_tex_structurally_valid"], f"LaTeX validation errors: {tex_audit}")
        self.assertEqual(tex_audit["n_latex_manuscripts"], 85)
        r2 = run_referee_tier2_multisector_benchmark()
        self.assertTrue(
            r2["u5_manuscript_citation_sync"]["all_docs_synced"],
            f"Manuscript sync failed: {r2['u5_manuscript_citation_sync']}",
        )
        self.assertTrue(r2["all_5_tier2_updates_passed"], f"Tier-2 suite failure: {r2}")

    def test_honest_uv_truncation_uncertainties(self) -> None:
        self.assertAlmostEqual(float(ALPHA_EM_0_INV_DERIVED), 137.0359932, places=6)
        self.assertGreater(float(ME_2LOOP_QED_TRUNCATION_REL), 1.5e-4)
        self.assertGreaterEqual(float(DELTA_M_NP_SIGMA_HAD_MEV), 0.15)
        g_spsft = float(KAPPA_UNC_SI) * (float(C_LIGHT) ** 4)
        rel_g_ppm = abs(g_spsft - 6.67430e-11) / 6.67430e-11 * 1.0e6
        self.assertGreater(rel_g_ppm, 10.0)
        self.assertLess(rel_g_ppm, 120.0)
        for retired_step in (
            "cufd_step26_deformed_pnqrpa_2vbb_tv_cranking.py",
            "cufd_step27_gcm_2p2h_bb_decay_3d_mri_torus.py",
            "cufd_step28_srg_2body_pvnc_shortrange_0vbb_contact.py",
            "cufd_step29_imsrg2_medium_mass_nuclei_ca48_crex.py",
            "cufd_step30_vs_imsrg2star_heavy_nuclei_ge76_xe136_pb208.py",
            "cufd_step31_triaxial_imgcm_lanczos_five_emitter_0vbb.py",
        ):
            self.assertFalse((REPO_ROOT / "cufd" / "benchmarks" / retired_step).exists())

    def test_zero_g_wep_across_60_decades(self) -> None:
        expected_slope = float(KAPPA_UNC_SI) * (float(C_LIGHT) ** 2)
        for exp_pow in (-30, -27, -10, 0, 15, 24, 30, 42):
            m_kg = 10.0**exp_pow
            r_u = float(uncertainty_radius_m(m_kg))
            rel_err = abs((r_u / m_kg) - expected_slope) / expected_slope
            self.assertLess(rel_err, 1.0e-15)

    def test_layer0_bijective_inversions_live(self) -> None:
        inv = compute_bijective_layer0_inversions_live(1.0)
        self.assertLess(float(inv["max_inversion_abs_err"]), 1.0e-12)

    def test_all_64_frozen_v48_archives_sha256(self) -> None:
        self.assertEqual(len(FROZEN_V48_ARCHIVE_SHA256), 64)
        chk = verify_frozen_v48_archives(REPO_ROOT)
        self.assertTrue(chk["all_64_verified"], f"Frozen v4.8 archive mismatch: {chk['mismatches']}")

    def test_all_71_frozen_v49_archives_sha256(self) -> None:
        self.assertEqual(len(FROZEN_V49_ARCHIVE_SHA256), 71)
        chk = verify_frozen_v49_archives(REPO_ROOT)
        self.assertTrue(chk["all_72_verified"], f"Frozen v4.9 archive mismatch: {chk['mismatches']}")

    def test_all_77_frozen_v50_archives_sha256(self) -> None:
        self.assertEqual(len(FROZEN_V50_ARCHIVE_SHA256), 77)
        chk = verify_frozen_v50_archives(REPO_ROOT)
        self.assertTrue(chk["all_79_verified"], f"Frozen v5.0 archive mismatch: {chk['mismatches']}")

    def test_all_82_frozen_v51_archives_sha256(self) -> None:
        self.assertEqual(len(FROZEN_V51_ARCHIVE_SHA256), 82)
        chk = verify_frozen_v51_archives(REPO_ROOT)
        self.assertTrue(chk["all_85_verified"], f"Frozen v5.1 archive mismatch: {chk['mismatches']}")

    def test_all_85_frozen_v52_archives_sha256(self) -> None:
        self.assertEqual(len(FROZEN_V52_ARCHIVE_SHA256), 85)
        chk = verify_frozen_v52_archives(REPO_ROOT)
        self.assertTrue(chk["all_89_verified"], f"Frozen v5.2 archive mismatch: {chk['mismatches']}")


class TestSPSFTBinaryPulsarAndCleanSectorBenchmarks(unittest.TestCase):
    """Verifies the binary-pulsar GW flux derivation, native CAMB-free recombination, Cottingham band, and FLAG 2024 / SU(3) checks."""

    def test_spsft_binary_pulsar_quadrupole_derivation(self) -> None:
        res = run_spsft_binary_pulsar_quadrupole_benchmark(use_cache=True)
        self.assertTrue(res["benchmark_passed"], f"Binary-pulsar derivation failed: {res['checks']}")
        s1 = res["sector1_variational_tt_normalization"]["fine_summary"]
        s2 = res["sector2_symplectic_divergence_vs_scalar_ablation"]["fine_summary"]
        self.assertLess(s1["c_rad_vs_one_fifth_abs_err"], 1.0e-12)
        self.assertLess(s2["symplectic_non_tt_power_fraction"], 1.0e-14)
        self.assertEqual(res["g_bare"], 0.0)

    def test_spsft_strong_field_throat_eht_and_lvk_o4a(self) -> None:
        res = run_spsft_strong_field_throat_eht_and_lvk_o4a_benchmark(use_cache=True)
        self.assertTrue(res["benchmark_passed"], f"Strong-field throat + EHT + LVK O4a failed: {res['checks']}")
        s2 = res["sector2_broderick_narayan_nonstationary_freezeout"]
        s3 = res["sector3_canonical_a1_adm_2pn_lvk_o4a_and_qnms"]
        self.assertFalse(s2["pure_vacuum_throat_has_hard_surface"])
        self.assertLess(s3["max_abs_delta_hat_phi4_full_quasi_equal_eta_0p20_to_0p25"], 0.07)
        self.assertEqual(res["g_bare"], 0.0)

    def test_spsft_covariant_3p1d_dust_to_qumond_stability(self) -> None:
        res = run_spsft_covariant_3p1d_dust_to_qumond_stability_benchmark(use_cache=True)
        self.assertTrue(res["benchmark_passed"], f"Covariant 3+1D dust-to-QUMOND failed: {res['checks']}")
        s1 = res["sector1_covariant_hj_dust_vs_static_qumond_silk_ablation"]
        s3 = res["sector3_inhomogeneous_ghost_and_gradient_stability"]
        self.assertLess(s1["c_ad2_recombination_z1090"], 1.0e-25)
        self.assertLess(s1["max_covariant_spsft_vs_lcdm_potential_rel_diff"], 1.0e-8)
        self.assertEqual(s3["ostrogradsky_ghost_modes"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_spsft_nonlinear_cauchy_symmetric_hyperbolicity(self) -> None:
        res = run_spsft_nonlinear_cauchy_symmetric_hyperbolicity_benchmark(use_cache=True)
        self.assertTrue(res["benchmark_passed"], f"Nonlinear Cauchy symmetric-hyperbolicity failed: {res['checks']}")
        s1 = res["sector1_friedrichs_symmetrizer_and_eigenstructure"]
        s2 = res["sector2_pure_vacuum_two_throat_coalescence_convergence"]
        s3 = res["sector3_apples_with_apples_robust_stability"]
        self.assertLess(s1["max_symmetrizer_asymmetry_rel_err"], 1.0e-13)
        self.assertGreater(s1["min_friedrichs_symmetrizer_eigenvalue"], 0.0)
        self.assertEqual(s2["external_stress_energy_source"], 0.0)
        self.assertFalse(s2["prescribed_trajectory_used"])
        self.assertFalse(s2["np_clip_used"])
        self.assertGreater(s2["grid_32_cubed"]["psi0_origin_peak_coalescence"], 1.0)
        self.assertGreater(s2["grid_32_cubed"]["alpha_min_all_time"], 0.0)
        self.assertLessEqual(s3["max_symmetric_hyperbolic_energy_ratio"], 1.05)
        self.assertEqual(res["g_bare"], 0.0)

    def test_native_camb_free_bbn_recombination_and_desi_dr2_bao(self) -> None:
        res = run_coupled_bbn_yp_and_theta_visibility_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Native BBN+recomb benchmark failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["omega_cdm"], 0.0)
        self.assertFalse(res["camb_invoked"])
        self.assertLess(res["sector2_native_recombination_and_apples_to_apples_theta"]["d_100_theta_s_d_yp"], 0.0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_order_alpha_cottingham_band_and_3loop_ew_deltar(self) -> None:
        res = run_threeloop_cottingham_and_ew_deltar_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Cottingham + EW Delta r benchmark failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertGreaterEqual(res["sector1_order_alpha_cottingham_hadronic_band"]["sigma_had_mev"], 0.12)
        self.assertGreaterEqual(res["sector2_threeloop_electroweak_deltar"]["fine_summary"]["sigma_mw_total_th_mev"], 4.0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_flag2024_qcd_and_self_contained_su3_lattice_checks(self) -> None:
        r53 = run_lattice_su3_4d_and_journal_suite_v53_benchmark(use_cache=True)
        self.assertTrue(r53["gate_passed"], f"FLAG 2024 + 14^4 SU(3) check failed: {r53['gate_checks']}")
        f14 = r53["sector2_auxiliary_pure_gauge_4d_su3_check"]["fine_14_4_summary"]
        self.assertFalse(f14["sqrt_9_over_11_rescaling_applied"])
        self.assertTrue(f14["r_extends_past_r0"])
        self.assertEqual(r53["sector3_journal_submissions_and_monograph"]["n_journal_submission_pdfs"], 5)

        r54 = run_lattice_su3_multibeta_hmc_v54_benchmark(use_cache=True)
        self.assertTrue(r54["gate_passed"], f"Multi-beta 16^4 SU(3) + HMC audit failed: {r54['gate_checks']}")
        hmc = r54["sector2_unclamped_hmc_integrator_audit"]["fine_8_4_hmc_summary"]
        self.assertFalse(hmc["clamped_or_blended_ratio_applied"])
        self.assertFalse(hmc["small_volume_scale_setting_claimed"])


class TestSPSFTMultiSectorBenchmarksA(unittest.TestCase):
    """End-to-end verification of atomic, condensed-matter, galactic, and gravitational-wave benchmarks (Group A)."""

    def test_relativistic_atomic_tower(self) -> None:
        res = run_relativistic_atomic_tower_dhfb_qed_apv_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Atomic tower failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_bloch_crystal_solids_and_earth_prem(self) -> None:
        res = run_zero_g_bloch_crystal_solids_prem_core_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Bloch solids + PREM failed: {res['gate_checks']}")
        self.assertEqual(res["g_bare"], 0.0)

    def test_wetterich_frg_and_desi_dr2_bao(self) -> None:
        res = run_cmb_frg_horizon_winding_desi_dr2_triangle_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Wetterich FRG + DESI DR2 failed: {res['gate_checks']}")

    def test_dispersive_gminus2_and_nucleon_strangeness(self) -> None:
        res = run_dispersive_omnes_gminus2_hvp_strangeness_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Dispersive g-2 failed: {res['gate_checks']}")

    def test_galactic_bars_and_gaia_dr3_wide_binaries(self) -> None:
        res = run_galactic_3d_bar_pattern_gaia_wide_binaries_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Galactic bars + Gaia DR3 failed: {res['gate_checks']}")

    def test_viscous_torus_and_lvk_o4a_gw230529(self) -> None:
        res = run_bns_viscous_torus_lvk_o4a_gw230529_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Viscous torus + GW230529 failed: {res['gate_checks']}")

    def test_packaging_and_latex_compilation_audit(self) -> None:
        if os.environ.get("CUFD_IN_GATE83_SUBPROCESS") == "1":
            return
        res = run_packaging_pytest_and_latex61_audit_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Packaging audit failed: {res['gate_checks']}")
        self.assertEqual(__version__, "1.0.0")


class TestSPSFTMultiSectorBenchmarksB(unittest.TestCase):
    """End-to-end verification of coupled upstream, DSE-BSE, kilonova, CMB lensing, and N-body benchmarks (Group B)."""

    def test_coupled_upstream_and_blind_predictions(self) -> None:
        res = run_coupled_upstream_and_blind_predictions_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Coupled upstream benchmark failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_dse_bse_rho_omega_gminus2_and_muone(self) -> None:
        res = run_dse_bse_rho_omega_gminus2_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"DSE-BSE rho-omega g-2 failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)

    def test_mcdhf_rccsd_atomic_and_stages14_kilonova(self) -> None:
        res = run_mcdhf_rccsd_atomic_stages14_kilonova_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"MCDHF+RCCSD kilonova failed: {res['gate_checks']}")
        self.assertEqual(res["g_bare"], 0.0)

    def test_nonlinear_cmb_lensing_ksz_and_sky_injection(self) -> None:
        res = run_nonlinear_cmb_lensing_ksz_sky_injection_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Nonlinear CMB lensing + kSZ failed: {res['gate_checks']}")

    def test_live_3d_nbody_bar_and_gaia_triples(self) -> None:
        res = run_live_3d_nbody_bar_gaia_triples_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Live 3D N-body bar + Gaia triples failed: {res['gate_checks']}")

    def test_quasiparticle_g0w0_solids_and_highpt_prem(self) -> None:
        res = run_quasiparticle_g0w0_highpt_prem_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"G0W0 solids + high-P-T PREM failed: {res['gate_checks']}")
        self.assertEqual(res["g_bare"], 0.0)


class TestSPSFTMultiSectorBenchmarksC(unittest.TestCase):
    """End-to-end verification of dispersive/ChPT, 3D hydro/zoom, BNS MRI, Hosotani saddle, and MCMC benchmarks (Group C)."""

    def test_coupled_4d_cottingham_and_shrunk_sigma_th(self) -> None:
        res = run_coupled_4d_qcd_qed_cottingham_theta_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Coupled 4D Cottingham archive failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_coupled_multichannel_4pi_and_luscher_box_gminus2(self) -> None:
        res = run_coupled_multichannel_4pi_luscher_gminus2_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Multichannel 4pi + Luscher g-2 failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)

    def test_cosmological_zoom_disk_and_jwst(self) -> None:
        res = run_zero_dm_cosmological_zoom_disk_jwst_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Cosmological zoom disk + JWST failed: {res['gate_checks']}")
        self.assertEqual(res["omega_cdm"], 0.0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_end_to_end_3d_bns_mri_kilonova_and_lvk_o4b(self) -> None:
        res = run_end_to_end_3d_bns_mri_kilonova_lvk_o4b_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"3D BNS MRI + LVK O4b failed: {res['gate_checks']}")
        self.assertEqual(res["g_bare"], 0.0)

    def test_8d_hosotani_yukawa_saddle_ci_and_pdf_monograph(self) -> None:
        res = run_eight_dim_holonomy_yukawa_ci_pdf_monograph_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"8D Hosotani saddle + CI/PDF failed: {res['gate_checks']}")
        self.assertEqual(res["g_bare"], 0.0)

    def test_coupled_pion_loop_bse_and_3body_faddeev(self) -> None:
        res = run_coupled_pion_loop_bse_3body_faddeev_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Pion-loop BSE + 3-body Faddeev failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_128cubed_zoom_sn_and_satellites(self) -> None:
        res = run_zero_dm_128cubed_zoom_sn_satellites_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"128^3 zoom + satellites failed: {res['gate_checks']}")
        self.assertEqual(res["omega_cdm"], 0.0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_joint_24walker_mcmc_null_test(self) -> None:
        res = run_joint_24walker_mcmc_null_test_v52_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Joint 24-walker MCMC null test failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_twoloop_chpt_p6_and_weinberg_cottingham(self) -> None:
        res = run_twoloop_chpt_p6_weinberg_cottingham_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"Two-loop ChPT O(p^6) failed: {res['gate_checks']}")
        self.assertEqual(res["k_free_parameters"], 0)
        self.assertEqual(res["g_bare"], 0.0)

    def test_256cubed_full_volume_gsmf_shear_lyalpha(self) -> None:
        res = run_zero_dm_full_volume_gsmf_shear_lyalpha_benchmark(use_cache=True)
        self.assertTrue(res["gate_passed"], f"256^3 full-volume GSMF + shear + Ly-alpha failed: {res['gate_checks']}")
        self.assertEqual(res["omega_cdm"], 0.0)
        self.assertEqual(res["g_bare"], 0.0)


if __name__ == "__main__":
    unittest.main()
