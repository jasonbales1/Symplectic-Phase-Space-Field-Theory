"""
Live Automated Verification & Forensic Hygiene Suite for SPSFT Paper VI (`HiggsSPSFT`, Sections 1-10)
====================================================================================================
Executes all ten standalone Paper VI solvers, the LaTeX/PDF figure builder, and the Lean 4 (`v4.16.0`)
kernel check LIVE from scratch, and enforces full Python AST clamp/bare-G/self-ratio hygiene,
`source_py_sha256` archive binding, and pure LF (`\\n`) line endings across `spsft/paper6/`,
`paper6_lean/`, and `paper6_manuscript/`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from spsft.paper6 import (
    build_paper6_manuscript_and_figures,
    solve_section10_neutrino_and_end_to_end_audit,
    solve_section1_so5_internal_fiber_bundle,
    solve_section2_planck_rge_vacuum_stability,
    solve_section3_ewpt_bounce_and_baryogenesis,
    solve_section4_seesaw_bbn_and_colliders,
    solve_section5_radiative_msigma,
    solve_section6_cp_cutoff_and_bl_continuity,
    solve_section7_worldline_and_kahler_charm,
    solve_section8_z3_steiner_up_quark,
    solve_section9_patisalam_c5_and_llp_recast,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPaper6HiggsSPSFT(unittest.TestCase):
    def test_01_ast_zero_clamps_bare_g_and_lf_hygiene(self) -> None:
        p6_dir = REPO_ROOT / "spsft" / "paper6"
        py_files = sorted(p6_dir.glob("*.py"))
        self.assertEqual(
            len(py_files),
            12,
            f"Expected __init__ + 10 section modules + figure/LaTeX builder (12 files), got {[p.name for p in py_files]}",
        )

        # Verify retired confining-Sp(2) modules and stale JSONs are completely absent:
        for retired_name in (
            "sec7_lattice_sp2_montecarlo_and_resonances.py",
            "sec10_dynamical_nf3_sp2_rhmc_lattice.py",
            "sec12_patisalam_vd_and_pagels_stokar_vew.py",
            "sec9_z3_steiner_worldsheet_mu_mass.py",
        ):
            self.assertFalse((p6_dir / retired_name).exists(), f"Retired module still present: {retired_name}")
        for retired_json in (
            "paper6_sec7_lattice_sp2_montecarlo_results.json",
            "paper6_sec10_dynamical_nf3_sp2_rhmc_results.json",
            "paper6_sec12_dse_vew_and_patisalam_vd_results.json",
        ):
            self.assertFalse((REPO_ROOT / "output" / retired_json).exists(), f"Stale JSON still present: {retired_json}")

        manuscript = REPO_ROOT / "spsft_paper6_symplectic_electroweak_higgs_and_baryogenesis.md"
        lean_dir = REPO_ROOT / "paper6_lean"
        lean_file = lean_dir / "Paper6HiggsTheorems.lean"
        lake_file = lean_dir / "lakefile.toml"
        toolchain_file = lean_dir / "lean-toolchain"
        lean_readme = lean_dir / "README.md"
        tex_file = REPO_ROOT / "paper6_manuscript" / "spsft_paper6_symplectic_electroweak_higgs_and_baryogenesis.tex"

        for req_file in (manuscript, lean_file, lake_file, toolchain_file, lean_readme, tex_file):
            self.assertTrue(req_file.is_file(), f"Required Paper VI file missing: {req_file}")

        lean_txt = lean_file.read_text(encoding="utf-8")
        lean_no_block = re.sub(r"/-.*?-/", "", lean_txt, flags=re.DOTALL)
        code_lines = [ln.split("--", 1)[0] for ln in lean_no_block.splitlines()]
        code_only = "\n".join(code_lines)
        self.assertIsNone(
            re.search(r"\b(?:sorry|admit|axiom)\b", code_only),
            f"Forbidden sorry/admit/axiom in {lean_file.name}",
        )
        n_theorems = len(re.findall(r"^\s*theorem\s+\w+", code_only, flags=re.MULTILINE))
        self.assertEqual(n_theorems, 27, f"Expected 27 Lean theorems in {lean_file.name}, found {n_theorems}")

        for fpath in [*py_files, manuscript, lean_file, lake_file, toolchain_file, lean_readme, tex_file, Path(__file__).resolve()]:
            raw = fpath.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR/CRLF bytes found in {fpath.name}")

        # Full AST scan banning .clip, np.maximum, np.minimum, builtin max/min clamps, and bare G_N:
        forbidden_call_names = {"clip", "max", "min"}
        forbidden_attr_names = {"clip", "maximum", "minimum"}
        forbidden_g_names = {"G_NEWTON_BARE", "G_NEWTON", "G_NEWTON_SI", "NEWTON_G_SI"}
        clamp_hits: list[str] = []
        bare_g_hits: list[str] = []

        for py_path in py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in forbidden_call_names:
                        clamp_hits.append(f"{py_path.name}:{node.lineno}:{node.func.id}()")
                    elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_attr_names:
                        clamp_hits.append(f"{py_path.name}:{node.lineno}:.{node.func.attr}()")
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in forbidden_g_names:
                            bare_g_hits.append(f"{py_path.name}:{node.lineno}:{tgt.id}")
        self.assertEqual(clamp_hits, [], f"Disallowed clamp expressions found in Paper VI modules: {clamp_hits}")
        self.assertEqual(bare_g_hits, [], f"Disallowed bare G_N definitions found in Paper VI modules: {bare_g_hits}")

    def test_02_sections_1_and_2_internal_10H_fiber_and_planck_stability(self) -> None:
        res1 = solve_section1_so5_internal_fiber_bundle()
        self.assertTrue(res1["section_passed"], f"Section 1 failed: {res1['checks']}")
        self.assertEqual(res1["bundle_and_lorentz_invariance"]["dim_Cl_x_Lambda_preserved"], 128)
        self.assertEqual(res1["bundle_and_lorentz_invariance"]["dim_direct_sum_preserved"], 137)
        self.assertEqual(res1["bundle_and_lorentz_invariance"]["max_lorentz_internal_10H_commutator_norm"], 0.0)
        self.assertGreater(res1["bundle_and_lorentz_invariance"]["retired_spacetime_cl13_commutator_norm_disclosed"], 0.30)
        self.assertEqual(res1["so5_electroweak_and_octant_potential"]["custodial_rho_EW_tree"], 1.0)

        res2 = solve_section2_planck_rge_vacuum_stability()
        self.assertTrue(res2["section_passed"], f"Section 2 failed: {res2['checks']}")
        self.assertFalse(res2["unified_spin10_patisalam_chain"]["hardcoded_t_ps_span_used"])
        self.assertTrue(res2["empirical_sm_boundary_inputs_disclosed"]["M_H_is_empirical_boundary_input_not_prediction"])
        self.assertNotIn("predicted_M_H_pole_GeV", res2["planck_scale_vacuum_stability"])
        self.assertGreater(res2["planck_scale_vacuum_stability"]["uv_octant_continuous_min_lambda_h"], 0.0)
        self.assertGreater(res2["planck_scale_vacuum_stability"]["uv_octant_MR_threshold_matched_min_lambda_h"], 0.003)

    def test_03_sections_3_4_5_6_end_to_end_cw_debye_bounce_and_survival(self) -> None:
        res5 = solve_section5_radiative_msigma()
        self.assertTrue(res5["section_passed"], f"Section 5 failed: {res5['checks']}")
        self.assertEqual(res5["o5_cancellation_and_bare_mass_elimination"]["max_scalar_loop_phi_vs_sigma_asymmetry"], 0.0)
        cw5 = res5["part_5B_uv_finite_msbar_coleman_weinberg_so5_nda"]
        self.assertGreater(float(cw5["derived_m_sigma_MSbar_at_mu_SO5_GeV"]), 62.65)
        self.assertLess(float(cw5["derived_m_sigma_MSbar_at_mu_SO5_GeV"]), 69.13)
        self.assertGreater(float(cw5["viable_uv_scale_band_expansion_factor"]), 12.0)
        m_sig_der = float(res5["coupled_ewpt_bounce_at_derived_msigma"]["derived_m_sigma_GeV"])

        res3 = solve_section3_ewpt_bounce_and_baryogenesis(m_sig_der)
        self.assertTrue(res3["section_passed"], f"Section 3 failed: {res3['checks']}")
        self.assertTrue(res3["potential_upgrades_verified"]["t0_onshell_coleman_weinberg_included"])
        self.assertTrue(res3["potential_upgrades_verified"]["exact_2x2_longitudinal_W3_B_debye_diagonalized"])
        self.assertGreater(res3["derived_O3_euclidean_bounce_nucleation"]["E_sph_over_T_n"], 48.0)

        res4 = solve_section4_seesaw_bbn_and_colliders(sec3_result=res3, m_sig_gev=m_sig_der)
        self.assertTrue(res4["section_passed"], f"Section 4 failed: {res4['checks']}")
        self.assertEqual(res4["sector_4A_minimal_spin10_type1_seesaw"]["weyl_fermion_count_exact_Spin10"], 48)
        self.assertEqual(res4["sector_4A_minimal_spin10_type1_seesaw"]["extra_sterile_fermions_added"], 0)
        self.assertEqual(
            res4["sector_4B_bbn_lz_edm_microscope"]["pati_salam_dim5_decay_before_BBN"]["present_day_Omega_sigma_h2"],
            0.0,
        )

        res6 = solve_section6_cp_cutoff_and_bl_continuity(sec3_result=res3, sec5_result=res5)
        self.assertTrue(res6["section_passed"], f"Section 6 failed: {res6['checks']}")
        surv = res6["two_epoch_bl_plus_ewbg_continuity"]["broken_phase_sphaleron_washout"]
        self.assertGreater(surv["baryon_survival_fraction"], 0.999)
        self.assertGreater(surv["baryon_survival_fraction_unit_kappadet_bound"], 0.99)

    def test_04_sections_7_and_8_born_worldline_and_kahler_steiner_quarks(self) -> None:
        res7 = solve_section7_worldline_and_kahler_charm()
        self.assertTrue(res7["section_passed"], f"Section 7 failed: {res7['checks']}")
        self.assertFalse(res7["part_7A_worldline_p1_born_reciprocity_theorem"]["uv_kallen_lehmann_positivity_above_cutoff_claimed"])
        self.assertEqual(
            res7["part_7A_worldline_p1_born_reciprocity_theorem"]["unique_born_reciprocal_finite_variance_exponent"],
            [1.0],
        )
        self.assertLess(
            abs(res7["part_7B_kahler_cofactor_charm_and_up_quark_resolution"]["exact_3x3_kahler_cofactor_16_over_41_charm"]["m_c_rel_err_pct"]),
            3.0,
        )
        self.assertLess(
            abs(res7["part_7B_kahler_cofactor_charm_and_up_quark_resolution"]["exact_3x3_kahler_cofactor_16_over_41_charm"]["m_c_spatial_kahler_rel_err_pct"]),
            2.5,
        )

        res8 = solve_section8_z3_steiner_up_quark()
        self.assertTrue(res8["section_passed"], f"Section 8 failed: {res8['checks']}")
        full_band = res8["narrowed_summary"]["full_classical_to_1loop_steiner_band_MeV"]
        self.assertLessEqual(full_band[0], 2.14)
        self.assertGreaterEqual(full_band[1], 2.14)
        self.assertAlmostEqual(
            res8["narrowed_summary"]["full_band_exact_midpoint_MeV"],
            0.5 * (full_band[0] + full_band[1]),
            places=3,
        )
        spec_cp2 = res8["part_8B_caustic_free_2d_cp2_spectral_and_kahler_diffusion"]
        self.assertLess(abs(spec_cp2["geodesic_Delta22_spatial_kahler_pull_vs_FLAG2024_sigma"]), 0.25)

    def test_05_sections_9_10_nufit_oscillations_and_end_to_end_consistency(self) -> None:
        res9 = solve_section9_patisalam_c5_and_llp_recast()
        self.assertTrue(res9["section_passed"], f"Section 9 failed: {res9['checks']}")
        self.assertEqual(res9["part_9A_patisalam_mediator_c5_derivation"]["delta_lambda_hs_at_MR_exact"], 0.0)
        self.assertLess(
            res9["part_9B_fiducial_4vector_collider_recast"]["derived_c5_64p60GeV_Run2_13TeV_139fb"]["expected_ATLAS_MS_2vtx_postcut_events"],
            3.0,
        )

        res10 = solve_section10_neutrino_and_end_to_end_audit(sec9_result=res9)
        self.assertTrue(res10["section_passed"], f"Section 10 failed: {res10['checks']}")
        nu_band = res10["part_10A_patisalam_vd_and_nufit_oscillation_closure"]["narrowed_sum_m_nu_band_eV"]
        self.assertGreater(nu_band[0], 0.05878, "Neutrino mass sum must exceed NuFIT 6.0 Normal-Ordering floor!")
        self.assertLess(nu_band[1], 0.072)
        mbb_band = res10["part_10B_end_to_end_cross_section_consistency_gate"]["majorana_0vbb_band_meV"]
        self.assertGreater(mbb_band[0], 1.0)
        self.assertLess(mbb_band[1], 4.7)
        self.assertEqual(res10["part_10B_end_to_end_cross_section_consistency_gate"]["max_cross_section_M_R_rel_drift"], 0.0)
        pmns10 = res10["part_10C_twisted_tm1_pmns_mixing_and_cp_closure"]
        self.assertLess(abs(float(pmns10["canonical_stage_a7_7over27"]["pull_th13_sigma"])), 1.0)
        self.assertLess(abs(float(pmns10["canonical_stage_a7_7over27"]["pull_th23_sigma"])), 0.2)

    def test_06_lean4_kernel_latex_pdf_and_source_sha256_binding(self) -> None:
        pdf_res = build_paper6_manuscript_and_figures()
        self.assertTrue(pdf_res["passed"], f"Paper VI LaTeX/PDF build failed: {pdf_res}")

        # Verify source_py_sha256 binding across all 10 Paper VI JSON archives:
        p6_dir = REPO_ROOT / "spsft" / "paper6"
        sec_pys = sorted(p6_dir.glob("sec*.py"))
        self.assertEqual(len(sec_pys), 10)
        for py_p in sec_pys:
            m = re.search(r"""ARCHIVE_PATH\s*=\s*[^\n]*['"]([A-Za-z0-9_]+_results\.json)['"]""", py_p.read_text(encoding="utf-8"))
            self.assertIsNotNone(m, f"Missing ARCHIVE_PATH in {py_p.name}")
            assert m is not None
            jp = REPO_ROOT / "output" / m.group(1)
            self.assertTrue(jp.is_file(), f"Missing output JSON {jp.name} for {py_p.name}")
            jdata = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(
                jdata.get("source_py_sha256"),
                hashlib.sha256(py_p.read_bytes()).hexdigest(),
                f"source_py_sha256 mismatch for {py_p.name} -> {jp.name}",
            )

        # Explicit skip/fail Lean 4 kernel check (never silently passes when lean is absent):
        require_lean = os.environ.get("SPSFT_REQUIRE_LEAN") == "1"
        lean_bin = shutil.which("lean")
        if lean_bin is None:
            for cand in (
                Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean"),
                Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.16.0" / "bin" / ("lean.exe" if os.name == "nt" else "lean"),
            ):
                if cand.is_file():
                    lean_bin = str(cand)
                    break

        if lean_bin is None:
            msg = "Lean 4 binary not installed; skipping Paper6HiggsTheorems.lean kernel verification"
            if require_lean:
                self.fail(msg)
            self.skipTest(msg)

        proc = subprocess.run(
            [lean_bin, str(REPO_ROOT / "paper6_lean" / "Paper6HiggsTheorems.lean")],
            cwd=str(REPO_ROOT / "paper6_lean"),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
