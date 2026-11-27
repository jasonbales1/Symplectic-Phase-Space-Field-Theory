"""
Standalone Open Preprint Series Compiler for SPSFT v1.0.0 (Zenodo Release)
==========================================================================
Splits the Symplectic Phase-Space Field Theory (SPSFT v1.0.0) corpus into FIVE focused,
self-contained, venue-agnostic open preprint packages for Zenodo archival
(both vector-typeset PDFs with clickable outlines & embedded diagnostic PNGs,
and standalone pure-ASCII LaTeX master wrappers) under `output/journal_submissions/`:

  1. SPSFT Paper I   — Symplectic Foundations, Binary-Pulsar Quadrupole Flux, Cauchy Dispersion & Matter
  2. SPSFT Paper II  — Emergent Effective-LCDM Linear Cosmology, Native Recombination & Bayesian MCMC
  3. SPSFT Paper III — Sub-Galactic Bose-Einstein Dynamics, Zero-Knob Virial Clusters & 256^3 Hydrodynamics
  4. SPSFT Paper IV  — Effective 4D Continuum & Lattice QCD (FLAG 2024), Cottingham & Few-Body Nuclei
  5. SPSFT Paper V   — Microscopic (4+274)D Spin^c Orbifold Spectral Action, Hopf Instantons & Seesaw Baryogenesis

Usage:
    python -B build_journal_submissions.py
"""

from __future__ import annotations

import hashlib
import re
import xml.sax.saxutils as saxutils
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

from build_monograph_pdf import _BookmarkedDocTemplate, _clean_inline_markdown_for_reportlab
from export_latex import MANUSCRIPTS

REPO_ROOT = Path(__file__).resolve().parent
JOURNAL_OUT_DIR = REPO_ROOT / "output" / "journal_submissions"

JOURNAL_SUBMISSION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "SPSFT_Journal_I_Foundations_PPN_GW_Matter",
        "series_part": "Paper I of V",
        "pdf_filename": "SPSFT_Journal_I_Foundations_Symplectic_Action_and_Relativistic_Gravity.pdf",
        "tex_filename": "SPSFT_Journal_I_Foundations_Symplectic_Action_and_Relativistic_Gravity.tex",
        "title": "Symplectic Phase-Space Field Theory I: Covariant Cotangent-Bundle Action, Binary-Pulsar Quadrupole Derivation, Strong-Field Exponential Throat, Nonlinear Cauchy Hyperbolicity, and Condensed Matter",
        "abstract": (
            "Formulates Symplectic Phase-Space Field Theory (SPSFT v1.0.0) on (T*M_4, Omega_AB) as a standalone "
            "macroscopic theory taking Newton's constant G (kappa = G/c^4, or radar solar parameter mu_sun) as its sole "
            "empirical gravitational input (zero free parameters, independent of Papers IV-V). Proves symplectic "
            "divergence cancellation of scalar wave-zone radiation (C_rad = 1/5 across binary pulsars), establishes "
            "the Boonserm-Visser minimal throat and Hubble-time freeze-out closing the Broderick-Narayan EHT bound, "
            "proves first-order Friedrichs symmetric hyperbolicity (Hughes-Kato-Marsden H^s Cauchy well-posedness), "
            "excision-free 3+1D pure-vacuum two-throat coalescence convergence, and Cartan-Hadamard SL(3,R)/SO(3) "
            "non-positive curvature supercritical dispersion (K <= 0), and confronts canonical A1_ADM 2PN phasing with "
            "LVK O3+O4a, Solar System 2PN, and high-P,T PREM solids."
        ),
        "chapters": [
            "spsft_binary_pulsar_quadrupole_derivation.md",
            "spsft_strong_field_throat_eht_freezeout_and_lvk_o4a_derivation.md",
            "spsft_nonlinear_cauchy_symmetric_hyperbolicity_derivation.md",
            "cufd_trilogy_part1_emergent_gravity_from_overlapping_uncertainty.md",
            "cufd_paper1_macroscopic_uncertainty_dynamics.md",
            "cufd_wetterich_frg_6field_action_derivation.md",
            "cufd_sigma_merger_multilevel_fmr_gwosc_derivation.md",
            "cufd_bns_viscous_torus_lvk_o4a_gw230529_derivation.md",
            "cufd_end_to_end_3d_bns_mri_kilonova_lvk_o4b_derivation.md",
            "cufd_zero_g_bloch_crystal_solids_prem_core_derivation.md",
            "cufd_quasiparticle_g0w0_highpt_prem_transitions_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_II_Cosmology_Holonomy_MCMC",
        "series_part": "Paper II of V",
        "pdf_filename": "SPSFT_Journal_II_Cosmology_Wavefront_Holonomy_and_Bayesian_Null_Test.pdf",
        "tex_filename": "SPSFT_Journal_II_Cosmology_Wavefront_Holonomy_and_Bayesian_Null_Test.tex",
        "title": "Symplectic Phase-Space Field Theory II: Covariant 3+1D Hamilton-Jacobi Dust-to-QUMOND Unification, Non-Silk-Damping Linear Cosmology, Native Recombination, and Joint Bayesian Null Test",
        "abstract": (
            "Formulates a single 3+1D shift-symmetric Hamilton-Jacobi + QUMOND action on (T*M_4, Omega_AB) that "
            "stands autonomously on empirical boundary inputs (G, H_0, Omega_b) with zero dark-sector free parameters "
            "(epoch-invariant Omega_b(z)/Omega_m^eff(z) = 1/(2*pi), Lambda_bare = 0, independent of Papers IV-V). "
            "Proves shift-symmetric Noether dust conservation (c_ad^2 < 10^-30 at z = 1090, preventing static-MOND "
            "Silk-damping collapse), proves ghost-free inhomogeneous stability (0.5 <= c_s^2/c^2 <= 1), verifies "
            "nonlinear 3D particle-mesh clustering (S_8 = 0.811), and confronts Planck PR4, ACT DR6, SPT-3G D1, "
            "and DESI DR2 natively without CAMB alongside a 24-walker joint Bayesian MCMC null test."
        ),
        "chapters": [
            "spsft_covariant_3p1d_dust_to_qumond_stability_derivation.md",
            "cufd_coupled_bbn_yp_recombination_visibility_theta_derivation.md",
            "cufd_cmb_hyrec_multilevel_ew3d_pk_derivation.md",
            "cufd_cmb_2ndorder_mode_coupling_joint627_derivation.md",
            "cufd_cmb_3flavor_nu_boltzmann_qed_theta_audit_derivation.md",
            "cufd_cmb_fokker_planck_lyalpha_raman_tightcoupling_derivation.md",
            "cufd_cmb_frg_horizon_winding_desi_dr2_triangle_derivation.md",
            "cufd_nonlinear_cmb_lensing_ksz_sky_injection_derivation.md",
            "cufd_coupled_upstream_and_blind_predictions_derivation.md",
            "cufd_joint_24walker_mcmc_null_test_v52_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_III_Galactic_256Cubed_Hydro_GSMF",
        "series_part": "Paper III of V",
        "pdf_filename": "SPSFT_Journal_III_Galactic_Dynamics_256Cubed_Hydro_GSMF_and_Satellites.pdf",
        "tex_filename": "SPSFT_Journal_III_Galactic_Dynamics_256Cubed_Hydro_GSMF_and_Satellites.tex",
        "title": "Symplectic Phase-Space Field Theory III: Sub-Galactic Bose-Einstein Permeability, Zero-Knob Gunn-Gott Virial Cluster Threshold, 175 SPARC Galaxies, 12 X-COP Clusters, and 256^3 Hydrodynamics",
        "abstract": (
            "Evaluates switch-free 6-field Bose-Einstein QUMOND dynamics autonomously from empirical boundary scales "
            "(G, a_0 = c*H_0/(pi*sqrt(3)), Omega_b, alpha_EM) with zero dark-matter particles and zero free "
            "phenomenological knobs (independent of Papers IV-V), deriving the galaxy-cluster holonomy threshold "
            "macroscopically from Gunn-Gott spherical virialization across L_IR = (c/H_0)*alpha_EM*Omega_b as "
            "psi_crit^EdS = 9*pi^2*alpha_EM^2*Omega_b^3 = 5.668(11)e-7 (sigma_crit = 225.7 km/s). Confronts Gaia wide "
            "binaries/triples, fast galactic bars, 175 SPARC rotation curves, Chandra/XMM transition groups, 12 X-COP "
            "clusters (-0.021 dex, chi^2/pt = 1.216), 128^3 SN-regulated disk zoom-ins, EFE satellite planes, and "
            "256^3 (64 Mpc)^3 GSMF, S_8 cosmic shear, and DESI Ly-alpha flux power."
        ),
        "chapters": [
            "cufd_trilogy_part2_galaxies_clusters_and_zero_gravity_cosmology.md",
            "cufd_cosmic_web_128_weno5_reionization_derivation.md",
            "cufd_galactic_efe_globular_clusters_dwarf_spheroidals_3d_derivation.md",
            "cufd_galactic_3d_bar_pattern_gaia_wide_binaries_derivation.md",
            "cufd_live_3d_nbody_bar_gaia_triples_derivation.md",
            "cufd_zero_dm_cosmological_zoom_disk_jwst_derivation.md",
            "cufd_zero_dm_128cubed_zoom_sn_satellites_derivation.md",
            "cufd_zero_dm_full_volume_gsmf_shear_lyalpha_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_IV_Subatomic_FLAG_QCD_Nuclear",
        "series_part": "Paper IV of V",
        "pdf_filename": "SPSFT_Journal_IV_Subatomic_Hierarchy_FLAG_QCD_and_Nuclear_Foundation.pdf",
        "tex_filename": "SPSFT_Journal_IV_Subatomic_Hierarchy_FLAG_QCD_and_Nuclear_Foundation.tex",
        "title": "Symplectic Phase-Space Field Theory IV: Effective 4D Continuum & Lattice QCD (FLAG 2024), Dispersive Cottingham Splitting, 3-Loop Electroweak Delta r, and Few-Body Nuclear Structure",
        "abstract": (
            "Tests effective 4D continuum and lattice Quantum Chromodynamics, electroweak precision loops, and "
            "nuclear structure seeded from explicit topological Clifford-Hosotani UV boundary conditions (whose "
            "higher-dimensional orbifold and worldline path-integral derivations are audited in Paper V) and a single "
            "hadronic scale anchor M_N = 938.9187 MeV: 4-loop MS-bar QCD vs. FLAG 2024, self-contained 14^4 and "
            "multi-beta 16^4 pure-gauge SU(3)_C continuum Wilson string tension plus un-clamped 8^4 staggered HMC, "
            "dispersive O(alpha_EM) Cottingham nucleon splitting, Luscher g_mu - 2 windows, 3-loop SM Delta r, and "
            "Steps 1-25 nuclear binding."
        ),
        "chapters": [
            "cufd_trilogy_part3_subatomic_and_nuclear_scale_foundation.md",
            "cufd_paper2_subatomic_and_nuclear_hierarchy.md",
            "cufd_eight_dim_holonomy_yukawa_ci_pdf_monograph_derivation.md",
            "cufd_brl_avwti_pion_meson_axial_derivation.md",
            "cufd_dse_bse_rho_omega_gminus2_derivation.md",
            "cufd_coupled_multichannel_4pi_luscher_gminus2_derivation.md",
            "cufd_coupled_pion_loop_bse_3body_faddeev_derivation.md",
            "cufd_twoloop_chpt_p6_weinberg_cottingham_derivation.md",
            "cufd_threeloop_cottingham_and_ew_deltar_derivation.md",
            "cufd_lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_derivation.md",
            "cufd_lattice_su3_multibeta_continuum_hmc_nf2p1_v54_derivation.md",
            "cufd_step1_to_step16_zero_g_uncertainty_derivation.md",
            "cufd_step20_quark_cd_ce_rgm_fy4b_bbn_derivation.md",
            "cufd_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.md",
            "cufd_step25_nonlocal_dirac_fock_yukawa_lsym_pves_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral",
        "series_part": "Paper V of V",
        "pdf_filename": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral_Program.pdf",
        "tex_filename": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral_Program.tex",
        "title": "Symplectic Phase-Space Field Theory V: Microscopic (4+274)D Spin^c Orbifold Spectral Action, Gross-Perry-Sorkin Hopf Worldline Instantons, Yukawa Overlap Textures, and Seesaw Baryogenesis",
        "abstract": (
            "Audits the UV topological boundary conditions of Paper IV via explicit, non-circular Zero-G quantum "
            "path integrals and spectral geometry (independent of standalone Papers I-III): proves (4+274)D Spin^c "
            "Weyl reduction on CP^137/Z_3 with 1-loop Hosotani global minimum (48, 45, 45) yielding 3 x 16 chiral SM "
            "generations (zero mirrors, all 6 anomalies = 0) and Theorem A1-3 (sin^2 theta_W = 3/13); evaluates the "
            "164,400-branch S^275/Z_3 Sakharov saddle (falsifying bare tree G != 0 by 6.4e-53) with Born-reciprocal "
            "Wigner propagator exp(-tau_0/tau) and O'Neill's 276/275 curvature shift to bracket alpha_EM^-1(0) in "
            "[136.21, 137.58] and simultaneously unify (alpha_EM, sin^2 theta_W, alpha_s) across Spin(10) -> Pati-Salam; "
            "derives the 45-decade G hierarchy on smooth Gross-Perry-Sorkin Hopf solitons with 2-loop QED convergence "
            "(-22.39 ppm, inside CODATA 1-sigma); proves symplectic moment-map equivalence (< 10^-16) to Paper IV's 8D "
            "Bogomol'nyi saddle alongside left-handed 1-loop SM CKM RGE and 2-loop Higgs mu_KK near-criticality; and "
            "closes Parker-Ford Higgs reheating + 12-variable Lindblad seesaw + Zeldovich 2-loop chiral-pion H_0 and "
            "Omega_b(z=0) = 0.04911 (-0.38% vs. Planck)."
        ),
        "chapters": [
            "spsft_paper5_microscopic_orbifold_path_integral_program.md",
            "cufd_eight_dim_holonomy_yukawa_ci_pdf_monograph_derivation.md",
        ],
    },
)


def build_all_five_journal_submissions(out_dir: Path = JOURNAL_OUT_DIR) -> dict[str, Any]:
    """Compiles all 5 standalone venue-agnostic SPSFT v1.0.0 open preprint PDFs + pure-ASCII LaTeX master wrappers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_to_tex = dict(MANUSCRIPTS)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "JTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=21,
        textColor=colors.HexColor("#0f2942"), spaceAfter=10,
    )
    sub_style = ParagraphStyle(
        "JSub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.8, leading=13.5,
        textColor=colors.HexColor("#2c3e50"), spaceAfter=7,
    )
    chap_style = ParagraphStyle(
        "JChap", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13, leading=17,
        textColor=colors.HexColor("#0f2942"), spaceBefore=7, spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "JH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13.5,
        textColor=colors.HexColor("#1b4f72"), spaceBefore=6, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "JBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.9, leading=12.2, spaceAfter=3.8,
    )
    code_style = ParagraphStyle(
        "JCode", parent=styles["Code"], fontName="Courier", fontSize=7.1, leading=9.0, leftIndent=10, spaceAfter=4,
    )

    img_pat = re.compile(r"!\[[^\]]*\]\(([^)]+\.png)\)")
    built_papers: list[dict[str, Any]] = []

    for spec in JOURNAL_SUBMISSION_SPECS:
        pdf_path = out_dir / spec["pdf_filename"]
        tex_path = out_dir / spec["tex_filename"]

        # 1. Write pure-ASCII LaTeX preprint wrapper referencing `../../latex/<section>.tex`:
        tex_lines = [
            "% Pure-ASCII Standalone Open Preprint Master Wrapper (SPSFT v1.0.0 --- Zenodo Archival Release)",
            "\\documentclass[11pt,letterpaper]{article}",
            "\\usepackage[margin=0.9in]{geometry}",
            "\\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref}",
            f"\\title{{{spec['title']}}}",
            "\\author{Jason Bales \\\\ \\small Independent Researcher}",
            "\\date{November 2026 --- SPSFT v1.0.0 Open Preprint Series (" + spec["series_part"] + ")}",
            "\\begin{document}",
            "\\maketitle",
            "\\begin{abstract}",
            spec["abstract"],
            "\\end{abstract}",
            "\\tableofcontents",
            "\\newpage",
        ]
        for md_c in spec["chapters"]:
            tex_c = md_to_tex.get(md_c, md_c.replace(".md", ".tex"))
            tex_lines.append(f"% Included Section Source: ../../latex/{tex_c}")
        tex_lines.append("\\end{document}")
        tex_content = ("\n".join(tex_lines) + "\n").replace("\u2014", "---").replace("\u2013", "--")
        tex_path.write_bytes(tex_content.encode("ascii"))

        # 2. Build standalone vector-typeset PDF with bookmarks & figures:
        story: list[Any] = []
        p_cov = Paragraph(_clean_inline_markdown_for_reportlab(spec["title"]), title_style)
        p_cov._bookmark_key = "cover"
        p_cov._bookmark_title = "00. Title, Abstract & Section Index"
        story.append(Spacer(1, 0.45 * inch))
        story.append(p_cov)
        story.append(HRFlowable(width="100%", thickness=1.4, color=colors.HexColor("#0f2942"), spaceAfter=10))
        story.append(
            Paragraph(
                f"<b>Author:</b> Jason Bales (Independent Researcher)<br/>"
                f"<b>Release Status:</b> Open Preprint --- Zenodo Archival Series ({saxutils.escape(spec['series_part'])}, November 2026)<br/>"
                f"<b>Framework Invariants:</b> G_bare = 0, Lambda_bare = 0, Omega_CDM_particle = 0, k = 0 Free Parameters (SPSFT v1.0.0)",
                sub_style,
            )
        )
        story.append(Paragraph(f"<b>Abstract:</b> {saxutils.escape(spec['abstract'])}", body_style))
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Included Derivation &amp; Benchmark Sections:</b>", h2_style))
        for i_c, md_c in enumerate(spec["chapters"], start=1):
            story.append(Paragraph(f"<b>Section {i_c}:</b> <font name='Courier' size='8'>{saxutils.escape(md_c)}</font>", body_style))
        story.append(PageBreak())

        n_sec = 0
        n_figs = 0
        for i_c, md_c in enumerate(spec["chapters"], start=1):
            md_p = REPO_ROOT / md_c
            if not md_p.exists():
                continue
            n_sec += 1
            raw_md = md_p.read_text(encoding="utf-8")
            lines = raw_md.splitlines()
            first_h = md_c
            for ln in lines[:12]:
                if ln.startswith("# "):
                    first_h = ln[2:].strip()
                    break

            sec_p = Paragraph(f"Section {i_c} — {_clean_inline_markdown_for_reportlab(first_h)}", chap_style)
            sec_p._bookmark_key = f"sec_{i_c:02d}"
            sec_p._bookmark_title = f"Sec {i_c}. {first_h[:60]}"
            story.append(sec_p)
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#aeb6bf"), spaceAfter=5))

            in_code = False
            code_buf: list[str] = []
            in_math = False
            math_buf: list[str] = []
            table_buf: list[list[str]] = []
            fig_added = False

            def _flush_tbl() -> None:
                nonlocal table_buf
                if not table_buf:
                    return
                clean_r = [r for r in table_buf if not all(set(c.strip()) <= set("-: ") for c in r)]
                if clean_r:
                    ncols = max(len(r) for r in clean_r)
                    cw = (6.5 * inch) / float(max(ncols, 1))
                    c_st = ParagraphStyle("JC", parent=body_style, fontSize=7.2, leading=9.0, spaceAfter=0)
                    rl_r = []
                    for r_i, row in enumerate(clean_r[:50]):
                        pad = (row + [""] * ncols)[:ncols]
                        rl_r.append([
                            Paragraph(
                                f"<b>{_clean_inline_markdown_for_reportlab(c[:260])}</b>" if r_i == 0 else _clean_inline_markdown_for_reportlab(c[:260]),
                                c_st,
                            )
                            for c in pad
                        ])
                    tb = Table(rl_r, colWidths=[cw] * ncols, repeatRows=1)
                    tb.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2f8")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#bdc3c7")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ]))
                    story.append(tb)
                    story.append(Spacer(1, 4))
                table_buf = []

            for ln in lines:
                s_ln = ln.strip()
                if s_ln.startswith("```"):
                    _flush_tbl()
                    if in_code:
                        if code_buf:
                            story.append(Preformatted("\n".join(x[:94] for x in code_buf[:60]), code_style))
                        code_buf = []
                        in_code = False
                    else:
                        in_code = True
                    continue
                if in_code:
                    code_buf.append(ln)
                    continue
                if s_ln == "$$":
                    _flush_tbl()
                    if in_math:
                        if math_buf:
                            story.append(Preformatted("  " + "\n  ".join(x[:92] for x in math_buf[:28]), code_style))
                        math_buf = []
                        in_math = False
                    else:
                        in_math = True
                    continue
                if in_math:
                    math_buf.append(ln)
                    continue
                if s_ln.startswith("|") and s_ln.endswith("|") and s_ln.count("|") >= 3:
                    table_buf.append([c.strip() for c in s_ln.strip("|").split("|")])
                    continue
                else:
                    _flush_tbl()

                m_im = img_pat.search(s_ln)
                if m_im:
                    img_f = (REPO_ROOT / m_im.group(1).strip()).resolve()
                    if img_f.exists():
                        with PILImage.open(img_f) as pim:
                            iw, ih = pim.size
                        sc = min((5.6 * inch) / max(iw, 1), (3.1 * inch) / max(ih, 1))
                        story.append(Spacer(1, 4))
                        story.append(Image(str(img_f), width=iw * sc, height=ih * sc))
                        story.append(Spacer(1, 4))
                        fig_added = True
                        n_figs += 1
                    continue
                if not s_ln or s_ln in ("---", "***") or s_ln.startswith("# "):
                    continue
                if s_ln.startswith("## ") or s_ln.startswith("### "):
                    story.append(Paragraph(_clean_inline_markdown_for_reportlab(re.sub(r"^#+\s*", "", s_ln)), h2_style))
                elif s_ln.startswith(("- ", "* ")):
                    story.append(Paragraph("&bull; " + _clean_inline_markdown_for_reportlab(s_ln[2:]), body_style))
                else:
                    story.append(Paragraph(_clean_inline_markdown_for_reportlab(s_ln[:1300]), body_style))

            _flush_tbl()
            if not fig_added:
                all_imgs = img_pat.findall(raw_md)
                if all_imgs:
                    img_f = (REPO_ROOT / all_imgs[0].strip()).resolve()
                    if img_f.exists():
                        with PILImage.open(img_f) as pim:
                            iw, ih = pim.size
                        sc = min((5.5 * inch) / max(iw, 1), (2.75 * inch) / max(ih, 1))
                        story.append(Spacer(1, 4))
                        story.append(Image(str(img_f), width=iw * sc, height=ih * sc))
                        n_figs += 1
            story.append(PageBreak())

        doc = _BookmarkedDocTemplate(
            str(pdf_path), pagesize=letter,
            leftMargin=0.85 * inch, rightMargin=0.85 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch,
            title=spec["title"][:120], author="Jason Bales (Independent Researcher)", subject=f"SPSFT v1.0.0 Open Preprint Series ({spec['series_part']})",
        )
        doc.build(story)
        rdr = PdfReader(str(pdf_path))
        p_bytes = pdf_path.read_bytes()
        built_papers.append({
            "id": spec["id"],
            "series_part": spec["series_part"],
            "pdf_filename": spec["pdf_filename"],
            "tex_filename": spec["tex_filename"],
            "n_sections": n_sec,
            "n_figures_embedded": n_figs,
            "n_pages": len(rdr.pages),
            "n_bookmarks": len(rdr.outline),
            "file_size_bytes": len(p_bytes),
            "pdf_sha256": hashlib.sha256(p_bytes).hexdigest(),
        })

    return {
        "out_dir": str(out_dir),
        "n_journal_papers_built": len(built_papers),
        "papers": built_papers,
    }


if __name__ == "__main__":
    res = build_all_five_journal_submissions()
    for p in res["papers"]:
        print(
            f"Built {p['pdf_filename']} ({p['series_part']}): "
            f"{p['n_pages']} pp, {p['n_sections']} sections, {p['n_figures_embedded']} figs, {p['file_size_bytes']:,d} B"
        )
