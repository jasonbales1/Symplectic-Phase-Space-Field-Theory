"""
Standalone Open Preprint Series Compiler for SPSFT v1.0.0 (Zenodo Release)
==========================================================================
Compiles the Symplectic Phase-Space Field Theory (SPSFT v1.0.0) corpus into FIVE
complete, self-contained LaTeX (`.tex`) manuscripts and vector-typeset LaTeX PDFs
(via MiKTeX / TeX Live `pdflatex` with two-pass TOC, equations, longtables, embedded
PNG figures, and clickable `hyperref` bookmarks) under `output/journal_submissions/`:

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
import shutil
import subprocess
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from export_latex import MANUSCRIPTS, _format_inline, convert_markdown_to_latex

REPO_ROOT = Path(__file__).resolve().parent
JOURNAL_OUT_DIR = REPO_ROOT / "output" / "journal_submissions"

JOURNAL_SUBMISSION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "SPSFT_Journal_I_Foundations_PPN_GW_Matter",
        "series_part": "Paper I of V",
        "pdf_filename": "SPSFT_Journal_I_Foundations_Symplectic_Action_and_Relativistic_Gravity.pdf",
        "tex_filename": "SPSFT_Journal_I_Foundations_Symplectic_Action_and_Relativistic_Gravity.tex",
        "title": "Symplectic Phase-Space Field Theory I: Covariant Cotangent-Bundle Action, Local-Darboux C = +2 Induced General Relativity, Binary-Pulsar Quadrupole Derivation, Nonlinear Cauchy Hyperbolicity, and Condensed Matter",
        "abstract": (
            "Formulates Symplectic Phase-Space Field Theory (SPSFT v1.0.0) on $(T^*M_4, \\Omega_{AB})$ as a standalone "
            "macroscopic theory taking Newton's constant $G$ ($\\kappa = G/c^4$, or radar solar parameter $\\mu_\\odot$) as its sole "
            "empirical gravitational input (zero free parameters, independent of Papers IV--V). Explicitly credits Sakharov (1967) "
            "induced Einstein--Hilbert gravity, linearized General Relativity in harmonic gauge (Fierz--Pauli 1939; Peters--Mathews 1963; "
            "Burke 1971; Thorne 1969) at 1PN/2.5PN, and the Papapetrou (1954) / Yilmaz (1958) / Boonserm--Visser (2018) static "
            "exponential throat geometry as an ablation baseline, proving that local Darboux covariant symplectic gluing "
            "($g_{\\mathrm{eff}} = \\bar{g}\\exp(2\\,\\delta\\hat{\\Psi})$ + 4D Lovelock uniqueness + unimodular $\\Lambda_{\\mathrm{bare}} = 0$, $C = +2$) "
            "selects spin-2 Einstein--Hilbert strong-field dynamics (2 TT modes, 0 conformal scalar ghosts), exact Kerr exterior spectroscopy "
            "($f_{220} = 250.54\\text{ Hz}$, $0.20\\sigma$ on LVK O4b GW250114), and $a_2^{\\mathrm{Darboux}} = 7/4$ ($10.95\\ \\mu\\mathrm{as}$ at 2PN), "
            "formally retiring global flat-chart $\\Delta \\equiv 0$ horizonless throat benchmarks ($227.08\\text{ Hz}$, $4.88\\sigma$--$8.22\\sigma$ vs. GW250114) "
            "as falsified strong-field ablations. Proves that Williamson's unimodular divergence identity $\\bar{\\nabla}_\\mu\\tilde{\\Sigma}^{\\mu\\nu} = 0$ "
            "reproduces $\\mathcal{C}_{\\mathrm{rad}} = 1/5$ while canceling scalar radiation, establishes first-order Friedrichs symmetric hyperbolicity "
            "(Hughes--Kato--Marsden $H^s$ well-posedness), Cartan--Hadamard $\\mathrm{SL}(3,\\mathbb{R})/\\mathrm{SO}(3)$ non-positive curvature dispersion ($K \\le 0$), "
            "DeWitt coarse-grained background-covariant unimodular PPN ($|\\alpha_1|, |\\alpha_2| < 10^{-27}$ inside the Milky Way), "
            "and Strong Equivalence Principle screening across terrestrial drop towers, 1 AU / $L_2$ Solar orbits, and the Bohm-healed ($\\ell_{\\mathrm{Bohm,crit}} = 13.59\\text{ pc}$) Earth--Sun gravitational saddle point ($\\gamma_{\\mathrm{EFE}} = 1.000000\\times$ across all Solar System environments, retiring the zero-range $\\ell_{\\mathrm{coh}} = 0$ saddle-point pocket following Gaia DR4) "
            "across LVK O4a/O4b, implicit 1D viscous $\\alpha$-disk torus evolution, and Solar System metrology."
        ),
        "chapters": [
            "spsft_binary_pulsar_quadrupole_derivation.md",
            "spsft_spinning_throat_2d_pde_and_gw250114_derivation.md",
            "spsft_nonlinear_cauchy_symmetric_hyperbolicity_derivation.md",
            "spsft_trilogy_part1_emergent_gravity_from_overlapping_uncertainty.md",
            "spsft_paper1_macroscopic_uncertainty_dynamics.md",
            "spsft_wetterich_frg_6field_action_derivation.md",
            "spsft_bns_viscous_torus_lvk_o4a_gw230529_derivation.md",
        ],
        "appendix_prefix": "Retired Global Flat-Chart Horizonless Throat Ablation (Superseded by Local-Darboux C = +2 Kerr Exterior): ",
        "appendix_chapters": [
            "spsft_strong_field_throat_eht_freezeout_and_lvk_o4a_derivation.md",
            "spsft_kerr_throat_qnm_and_ppn_preferred_frame_derivation.md",
            "spsft_nonlinear_throat_bvp_and_lvk_hierarchy_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_II_Cosmology_Holonomy_MCMC",
        "series_part": "Paper II of V",
        "pdf_filename": "SPSFT_Journal_II_Cosmology_Wavefront_Holonomy_and_Bayesian_Null_Test.pdf",
        "tex_filename": "SPSFT_Journal_II_Cosmology_Wavefront_Holonomy_and_Bayesian_Null_Test.tex",
        "title": "Symplectic Phase-Space Field Theory II: Covariant 3+1D Hamilton-Jacobi Dust-to-QUMOND Unification, Non-Silk-Damping Linear Cosmology, Native Recombination, and Joint Bayesian Null Test",
        "abstract": (
            "Formulates a single 3+1D shift-symmetric Hamilton--Jacobi + QUMOND action on $(T^*M_4, \\Omega_{AB})$ that "
            "stands autonomously on empirical boundary inputs $(G, H_0, \\Omega_b)$ with zero dark-sector free parameters "
            "(epoch-invariant $\\Omega_b(z)/\\Omega_m^{\\mathrm{eff}}(z) = 1/(2\\pi)$, $\\Lambda_{\\mathrm{bare}} = 0$, independent of Papers IV--V). "
            "Building explicitly on Scherrer (2004) purely kinetic $k$-essence dust and Skordis--Z\\l{}o\\'{s}nik (2021 AeST), proves "
            "pre-BBN HotQCD confinement-crossover dynamical phase-locking ($T_c = 156.5\\text{ MeV}$, UV IC spread $2.1\\times 10^{-13}$, "
            "$T_{\\mathrm{dec}}^{\\pi N} = 3.27\\text{ MeV}$, $\\Delta N_{\\mathrm{eff}} = 1.26\\times 10^{-4}$, freezing out at $\\Omega_{\\mathrm{hol}}/\\Omega_b = 5.254$--$5.283$ vs. $2\\pi - 1$---refined in Priority \\#20 via Einstein heavy-nucleon Fokker--Planck recoil $\\eta_{\\mathrm{FP}} \\approx 0.231$ across S+P-wave $\\pi N$ scattering to $\\chi_{\\mathrm{freeze}} \\in [5.2417, 5.2507]$ at $+0.29\\sigma$--$+0.50\\sigma$ of the MCMC posterior, cutting DESI DR2 BAO $\\chi^2_{13}$ to $13.07$--$13.57$ and strengthening $\\Delta\\mathrm{BIC}_{664}$ to $-6.14$..$-6.37$, while candidly disclosing $2\\pi - 1$ as the postulated topological equilibrium input), "
            "shift-symmetric Noether dust conservation ($c_{\\mathrm{ad}}^2 < 10^{-30}$ at $z = 1090$, preventing static-MOND "
            "Silk-damping collapse), ghost-free inhomogeneous $3\\times 3$ matrix stability ($0.5 \\le c_s^2/c^2 \\le 1$), and coupled 2-fluid "
            "3D particle-mesh clustering matching $\\Lambda$CDM within $1.3\\%$; integrates a 100\\% native CAMB-free "
            "Crank--Nicolson Einstein--Boltzmann hierarchy ($\\ell \\le 2550$, $\\ell_{\\max} = 26$) coupled to untuned ($F_{\\mathrm{fudge}} = 1$) "
            "1,034-state Gordon--Burgess EMLA + Chluba--Sunyaev radiative-transfer recombination and all-orders Hankel CMB lensing, confronting "
            "standalone Macroscopic Firewall Planck PR3 613-bin TTTEEE ($100\\theta_\\ast = 1.04119$, $\\chi^2_{613} = 633.32$ [$1.033/\\mathrm{bin}$], "
            "PR4 NPIPE lensing $8.52/9$, ACT DR6 lensing $14.19/10$) and zero-parameter derived baseline ($\\chi^2_{613} = 628.21$ via CAMB and $705.48$ via the native $\\ell_{\\max}=26$ solver, "
            "candidly reporting that the locked zero-dark-matter cosmology is disfavored by $5.36\\sigma$ [$\\Delta\\chi^2_{613} = +43.79$, $\\Delta\\mathrm{BIC}_{613} = +5.28 > 0$] against 6-parameter $\\Lambda$CDM $584.42$, "
            "and $614.99$ [$1.003/\\mathrm{bin}$, Sherman--Morrison $613.04$] propagating Paper V's ChPT $H_0 = 65.95 \\pm 2.00$ covariance; while candidly retiring $k = 0$ subatomic-to-CMB scale-bridging claims from headline status after Priority \\#27 and Priority \\#35 Gate 3 show that self-consistently pairing Paper IV's pure Tier-A continuum ChPT + 5D Faddeev inputs [$H_0 = 67.4866\\text{ km/s/Mpc}$, $k = 0$] with Priority \\#20's Fokker--Planck $\\chi_{\\mathrm{freeze}} = 5.246$ [Model 2b: $\\Delta\\chi^2_{664} = +63.17$, $7.24\\sigma$ Wilks] or measured-$m_e$ 3-pion Zeldovich Woodbury marginalization [Model 3b: $\\Delta\\chi^2_{664} = +45.95$, $5.87\\sigma$ Wilks] remains strongly disfavored relative to 6-parameter $\\Lambda$CDM---explaining quantitatively why $(H_0, \\omega_b)$ are retained strictly as empirical macroscopic boundary conditions in standalone Papers II--III, with un-recoil-shifted $2\\pi - 1$ Model 2a [$\\chi^2_{613} = 601.85$, $\\Delta\\mathrm{BIC}_{664} = -8.14$] recorded solely as a diagnostic sensitivity point), "
            "converged Gauss--Newton full-spectrum CAMB $\\ell \\le 2550$ 5-parameter standalone optimization ($k = 5$ standard non-DM parameters $\\omega_b, H_0, \\ln(10^{10}A_s), n_s, \\tau_{\\mathrm{reio}}$ vs. $k = 6$ $\\Lambda$CDM across 664 exact CMB+BAO bins: standalone Planck $\\chi^2_{613} = 584.73$ vs. $583.24$, $\\Delta\\chi^2_{613} = +1.48$, $\\Delta\\mathrm{BIC}_{613} = -4.93$, and 664-bin $\\chi^2_{664} = 642.63$ vs. $641.16$, $\\Delta\\chi^2_{664} = +1.48$, $\\Delta\\mathrm{AIC}_{664} = -0.52$, $\\Delta\\mathrm{BIC}_{664} = -5.02$), "
            "an equilibrated $24 \\times 5{,}000 = 120{,}000$-step free-$\\chi_{\\mathrm{eq}}$ Goodman--Weare MCMC evaluated on a 183-call CAMB response surface and importance-checked against 72 exact live-CAMB + exact Helmholtz X-COP draws ($\\max\\hat{R}_{\\mathrm{split}} = 1.0275$, $N_{\\mathrm{eff}} = 1{,}205$, IS ESS $= 99.93\\%$, live CAMB OOS $|\\Delta\\chi^2|_{\\max} = 0.183$, yielding $\\chi_{\\mathrm{eq}}^{\\mathrm{obs}} = 5.230 \\pm 0.043$, $1.26\\sigma$ vs. $2\\pi - 1 = 5.2832$, Savage--Dickey $\\ln B_{01} = +3.39$, explicitly disclosing unit $S^1$ phase-fiber winding as the single topological postulate), "
            "SPT-3G D1, and un-calibrated native drag sound horizon DESI DR2 confrontation alongside a Planck-centered 24-walker joint Bayesian MCMC null test ($D_M^2 = 5.39$, $p = 0.249$, $\\sum m_\\nu = 0.034 \\pm 0.021\\text{ eV}$, un-pooled sector $\\Delta\\mathrm{BIC} = -7.98$), "
            "plus far-future unimodular Gibbons--Hawking quantum horizon leakage ($\\tau_{\\mathrm{break}} = 5.75\\times 10^{132}\\text{ yr}$ corpuscular and $\\tau_{\\mathrm{SK,grey}} = 2.44\\times 10^{134}\\text{ yr}$ 1-loop P\\\"{o}schl--Teller greybody with $8.05 : 1$ discrete photon/graviton flux in Priority \\#21, $2.40\\times 10^{-123}$ fractional drift across $z \\ge 0$) after black-hole Hawking equalization ($2.10\\times 10^{100}\\text{ yr}$ at $10^{11}\\,M_\\odot$) restoring unit-free, $k_\\ast$-pivot-independent ($0.0$ drift across Planck $0.05$, WMAP $0.002$, and COBE $0.0007\\text{ Mpc}^{-1}$ in Priority \\#34 Gate 3, replacing the unit-dependent $k_\\ast = 0.05\\text{ Mpc}^{-1}$ convention) adiabatic closed-$S^3$ ($\\Omega_{k,0}^{(S^3,\\mathrm{unit\\text{-}free})} = -3.771\\times 10^{-5}$, $R_{\\mathrm{phys},0} = 162.85\\,L_{H,0}$; Parker--Ford preheating $-9.585\\times 10^{-7}$) turnaround and an exact $0.0$-drift 5-cycle periodic limit cycle under energy-conserving Williamson UV cell saturation (contrasted candidly against $509.2\\times$ un-reset Tolman monotonic growth)."
        ),
        "chapters": [
            "spsft_covariant_3p1d_dust_to_qumond_stability_derivation.md",
            "spsft_qcd_holonomy_attractor_and_cmb_firewall_derivation.md",
            "spsft_native_boltzmann_l2500_cmb_spectra_derivation.md",
            "spsft_coupled_bbn_yp_recombination_visibility_theta_derivation.md",
            "spsft_cmb_hyrec_multilevel_ew3d_pk_derivation.md",
            "spsft_cmb_2ndorder_mode_coupling_joint627_derivation.md",
            "spsft_cmb_3flavor_nu_boltzmann_qed_theta_audit_derivation.md",
            "spsft_cmb_fokker_planck_lyalpha_raman_tightcoupling_derivation.md",
            "spsft_cmb_frg_horizon_winding_desi_dr2_triangle_derivation.md",
            "spsft_coupled_upstream_and_blind_predictions_derivation.md",
            "spsft_joint_24walker_mcmc_null_test_v52_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_III_Galactic_256Cubed_Hydro_GSMF",
        "series_part": "Paper III of V",
        "pdf_filename": "SPSFT_Journal_III_Galactic_Dynamics_256Cubed_Hydro_GSMF_and_Satellites.pdf",
        "tex_filename": "SPSFT_Journal_III_Galactic_Dynamics_256Cubed_Hydro_GSMF_and_Satellites.tex",
        "title": "Symplectic Phase-Space Field Theory III: Sub-Galactic Bose-Einstein Permeability, Zero-Knob Gunn-Gott Virial Cluster Threshold, 175 SPARC Galaxies, 12 X-COP Clusters, and 256^3 Hydrodynamics",
        "abstract": (
            "Evaluates switch-free 6-field Bose--Einstein QUMOND dynamics autonomously from empirical boundary scales "
            "$(G, a_0 = cH_0/(\\pi\\sqrt{3}), \\Omega_b, \\alpha_{\\mathrm{EM}})$ with zero dark-matter particles "
            "(explicitly disclosing standard SPARC stellar $M/L$ priors, X-COP hydrostatic floors, and $k_{\\mathrm{nuisance}} = 5$ baryonic hydro parameters, independent of Papers IV--V). "
            "Explicitly crediting Milgrom (2010 QUMOND) and the McGaugh--Lelli--Schombert (2016) RAR function $\\nu(y) = (1 - e^{-\\sqrt{y}})^{-1}$, "
            "derives $\\nu_{\\mathrm{BE}}$ as stimulated Bose--Einstein occupancy and addresses the MOND cluster mass deficit via Gunn--Gott spherical virialization across "
            "$L_{\\mathrm{IR}} = (c/H_0)\\alpha_{\\mathrm{EM}}\\Omega_b$ ($\\Psi_{\\mathrm{crit}}^{\\mathrm{EdS}} = 9\\pi^2\\alpha_{\\mathrm{EM}}^2\\Omega_b^3 = 5.668(11)\\times 10^{-7}$, "
            "$\\sigma_{\\mathrm{crit}} = 225.7\\text{ km/s}$). Confronts globular clusters, dwarf spheroidals, 175 SPARC galaxies, "
            "Chandra/XMM groups, 12 X-COP clusters, a switch-free $3+1\\mathrm{D}$ continuum Eulerian field-PDE galaxy-to-cluster crossover solver ($N_{\\mathrm{particles}} = 0$, "
            "$a_{0,\\mathrm{3D}} = cH_0/(\\pi\\sqrt{3})$, $(99.2, 123.1)\\text{ kpc}$ per-halo "
            "[$222.2\\text{ kpc}$ bilateral] X-ray-to-$\\kappa$ offsets [$4.95\\times$ static QUMOND, $1.42\\%$ convergence]), a $64^3 \\to 128^3 \\to 256^3$ "
            "compressible MUSCL-HLLC + live N-body PM covariant $3+1\\mathrm{D}$ Bullet Cluster (`1E 0657-558`) simulation with $100\\%$ of ICM gas on the Eulerian grid "
            "($f_{\\mathrm{ballistic}} = 0$), one self-adjoint variational covariant condensate action with a single universal constant $\\hbar_{\\mathrm{eff}}^{\\mathrm{univ}} = 3.0753\\text{ km/s}\\cdot\\text{kpc}$ ($1.0000\\times$ across all regimes, symmetric half-Helmholtz $\\mathcal{H}_{1/2} = (1 + \\ell_{\\mathrm{Bohm,crit}}^2 k^2)^{-1/2}$ Bohm-QUMOND Gateaux reciprocity $4.98\\times 10^{-11}$ including $\\Phi_{\\mathrm{pol}}$ with $3.95\\times 10^8\\times$ Maxwell--Betti Jacobian symmetry improvement over post-hoc filtering in Priority \\#34 Gate 2 and Lean Theorem 24, $c_s(z=3) = 0.0438\\text{ km/s}$ with Bohm pressure, $(28\\text{ Mpc})^3$ comoving infall merger $M_{\\mathrm{cond}}/M_b = 4.66$ vs. $0.047$ galaxy control [$100.0\\times$ selectivity], Bullet X-ray-to-$\\kappa$ offset $589.7\\text{ kpc}$, post-Gaia-DR4 Bohm-healed polarization at $\\ell_{\\mathrm{Bohm,crit}} = \\hbar_{\\mathrm{eff}}^{\\mathrm{univ}}/\\sigma_{\\mathrm{crit}} = \\alpha_{\\mathrm{EM}}^2 L_{\\mathrm{UV}} = 13.59\\text{ pc}$ reconciling all-sky Gaia DR4 $13\\text{ kAU}$ wide binaries [$1.000002$ vs. retired zero-range $1.1274$ disfavored at $2.6\\sigma$--$5.8\\sigma$] and outer globular clusters NGC 2419 [$6.10\\text{ km/s}$, $+0.5\\sigma$] and Palomar 14 [$1.10\\text{ km/s}$, $+1.0\\sigma$], passing Priority \\#17's 16-bin multi-scale radial double tie-breaker across Gaia DR4 Cut 1A + NGC 2419 King/Osipkov--Merritt Jeans + NGC 5291N/S/SW collisional tidal dwarf galaxies at $\\chi^2_{16} = 19.67$ vs. zero-halo $\\Lambda$CDM $82.99$ and zero-range QUMOND $72.12$ while candidly disclosing NGC 2419's $27$--$50\\text{ pc}$ $\\chi^2_6 = 18.70$ residual vs. Newton $3.45$, predicting NGC 2419's tidal radius from Gaia DR3 eccentric perigalacticon Jacobi stripping [$r_{J,\\mathrm{peri}} = 202.0\\text{ pc}$, $-5.9\\%$ vs. $214.6\\text{ pc}$] in Priority \\#19 across NGC 2419, Palomar 14, and Palomar 4 [$\\chi^2_8: 95.20 \\to 55.39$ static $\\to 7.67$--$8.19$ relaxation-lag EFE vs. 3-component Newton $8.18$], unifying outer-halo GC dynamics from first principles in Priorities \\#24 and \\#26 via the finite-$T_{\\mathrm{GH}}$ 3D Gross--Pitaevskii--Poisson superfluid condensate PDE [$\\xi_{\\mathrm{GP}} \\equiv \\ell_{\\mathrm{Bohm,crit}} = 13.5916\\text{ pc}$, $v_L \\equiv \\sigma_{\\mathrm{crit}} = 226.3\\text{ km/s}$, $490.4\\times$ Cherenkov Mach-cone drag jump at $\\mathcal{M}_{\\mathrm{peri}} = 1.60$ vs. subsonic NGC 5291N TDGs $\\mathcal{M} = 0.42$, proving all $8/8$ Gaia DR3 outer GCs cross $\\mathcal{M}_{\\mathrm{peri}} > 1$ and achieving 5-cluster 10-bin $\\chi^2_{10} = 8.98$--$9.92$ across both Pitaevskii healing couplings $\\gamma_{\\mathrm{P}} \\in \\{\\alpha_{\\mathrm{EM}}^2/(2\\pi), \\alpha_{\\mathrm{EM}}^2\\}$ vs. static elliptic $56.20$ and pure Newton $14.38$, including blind Palomar 3 $1.22$--$1.23\\text{ km/s}$ at $-0.13\\sigma$ vs. $1.27^{+0.39}_{-0.29}\\text{ km/s}$ and Fornax $12.84\\text{ km/s}$ at $+0.57\\sigma$], resolving the supersonic peculiar-velocity SPARC spiral paradox in Priority \\#34 Gate 1 via $>1{,}000\\times$ 2-fluid cosmic-web co-advection damping [$\\mathcal{M}_{\\mathrm{rel}} = 0.243 < 1$, $100.98\\%$ 3D GPP core retention, $0.0023\\text{ dex}$ RAR shift $\\ll 0.016\\text{ dex}$] plus local Thomas--Fermi superfluid Landau self-shielding [$c_{s,\\mathrm{loc}} = 1.744\\,v_L$, $\\mathcal{M}_{\\mathrm{loc}} = 0.83 < 1$ even in an un-coadvected $\\mathcal{M}_\\infty = 1.45$ cross-wind vs. globally supersonic shallow outer GCs $\\mathcal{M}_{\\mathrm{loc}} = 1.45 > 1$, predicting a blind $0.119\\text{ dex}$ outer-HI RAR deficit for $\\mathcal{M} > 2$ WALLABY cluster-shock infalling spirals], and resolving Milky Way vertical thin/thick-disk structure in Priority \\#30 at $12.5\\text{ pc}$ vertical resolution [$0.0785\\%$ converged, $\\Omega_{\\mathrm{CDM}} = 0$] on the McKee+15/BHG16 census $\\Sigma_b(R_\\odot) = 47.1\\,M_\\odot\\,\\mathrm{pc}^{-2}$ with $h_{z,\\mathrm{thin}}(R_\\odot) = 0.3268\\text{ kpc}$ [$+0.54\\sigma$ vs. $0.30 \\pm 0.05\\text{ kpc}$], $h_{z,\\mathrm{thick}} = 0.6842\\text{ kpc}$ [$-1.20\\sigma$], $|K_z(1.1\\text{ kpc})|/(2\\pi G) = 86.98\\,M_\\odot\\,\\mathrm{pc}^{-2}$ [$+1.27\\sigma$ RAVE / $+2.66\\sigma$ Bovy--Rix vs. Newton $-3.81\\sigma$], $2.44\\times$ $32^3$ zoom mesh-softening+hydro inflation $0.304 \\to 0.742\\text{ kpc}$, $0.895\\%$ 8,000-star KDK orbit stationarity, and Toomre $Q \\in [1.33, 3.21] > 1$) plus an exact 1D spherical Helmholtz BVP radial operator across all 3,082 quality-cut points of 170 SPARC galaxies (Sherman--Morrison $\\chi^2/\\mathrm{pt} = 1.413$, $\\Delta\\chi^2 = -17.7$ vs. zero-range QUMOND) and all 151 virial radial bins of all 12 X-COP clusters (median $M_{\\mathrm{unified}}/M_{\\mathrm{HSE}}(0.9 R_{500}) = 0.921$ vs. pure MOND $0.638$, outer $\\chi^2/\\mathrm{dof} = 0.643$ [$0.740 < 1.0$ under radially varying Eckert+2019 $6\\% \\to 15\\%$ non-thermal pressure floor], all-bin $\\chi^2/N = 1.227$), and direct "
            "mesh-measured $256^3$ $(64\\text{ Mpc})^3$ Ma--Bertschinger-initialized hydrodynamics ($k_{\\mathrm{nuisance}} = 5$ disclosed, shared-phase $\\sigma_8 = 0.7616 \\to 0.7601 \\to 0.7621$, $S_8 = 0.775$, GSMF $\\chi^2/\\mathrm{dof} = 4.73$, accretion-fed $z_{\\mathrm{peak}}(\\mathrm{SFRD}) = 2.13$ [$+0.93\\sigma$ vs. Madau--Dickinson], and raw un-padded eBOSS Luki\\'{c}+15 Doppler-RSD Ly-$\\alpha$ $\\chi^2/\\mathrm{dof}_{\\mathrm{raw}} = 2.92$ on $(64\\text{ Mpc})^3$ and $3.24$ on the cell-matched $250\\text{ kpc} \\to 62.5\\text{ kpc}$ McDonald two-box Jeans splice)."
        ),
        "chapters": [
            "spsft_trilogy_part2_galaxies_clusters_and_zero_gravity_cosmology.md",
            "spsft_3p1d_field_pde_galaxy_to_cluster_crossover_derivation.md",
            "spsft_bullet_cluster_256cubed_covariant_pm_hydro_derivation.md",
            "spsft_cosmic_web_128_weno5_reionization_derivation.md",
            "spsft_galactic_efe_globular_clusters_dwarf_spheroidals_3d_derivation.md",
            "spsft_zero_dm_cosmological_zoom_disk_jwst_derivation.md",
            "spsft_zero_dm_128cubed_zoom_sn_satellites_derivation.md",
            "spsft_zero_dm_full_volume_gsmf_shear_lyalpha_derivation.md",
        ],
    },
    {
        "id": "SPSFT_Journal_IV_Subatomic_FLAG_QCD_Nuclear",
        "series_part": "Paper IV of V",
        "pdf_filename": "SPSFT_Journal_IV_Subatomic_Hierarchy_FLAG_QCD_and_Nuclear_Foundation.pdf",
        "tex_filename": "SPSFT_Journal_IV_Subatomic_Hierarchy_FLAG_QCD_and_Nuclear_Foundation.tex",
        "title": "Symplectic Phase-Space Field Theory IV: Effective 4D Continuum & Lattice QCD (FLAG 2024), Dispersive Cottingham Splitting, 3-Loop Electroweak Delta r, and Few-Body Nuclear Structure",
        "abstract": (
            "Tests effective 4D continuum and lattice Quantum Chromodynamics, electroweak precision loops, "
            "nuclear structure, and single-particle relativistic Dirac--Kohn--Sham atomic structure seeded from explicit topological $\\mathrm{Spin}(10)$ Clifford--Hosotani UV boundary conditions "
            "($\\sin^2\\theta_W(M_{\\mathrm{GUT}}) = 3/8 \\to \\sin^2\\hat{\\theta}_W(M_Z) = 0.2326 \\pm 0.0020_{\\mathrm{th}}$ under 2-loop "
            "Pati--Salam $\\to$ SM RGEs, audited in Paper V), explicitly disclosed SM/PDG electroweak, Maris--Tandy DSE gluon-kernel ($\\omega = 0.40\\text{ GeV}$, $(\\omega D)^{1/3} = 0.72\\text{ GeV}$, $\\Lambda_{\\mathrm{QCD}} = 0.234\\text{ GeV}$), and hadronic form-factor inputs where used, and a single hadronic scale anchor $M_N = 938.9187\\text{ MeV}$. "
            "All primary scientific claims of Paper IV reside strictly in Tier A (anchored effective-QFT continuum and lattice QFT/nuclear/atomic solvers: "
            "4-loop $\\overline{\\mathrm{MS}}$ QCD vs. FLAG 2024, self-contained $14^4$ and multi-$\\beta$ $16^4$ pure-gauge "
            "$\\mathrm{SU}(3)_C$ continuum Wilson string tension plus un-clamped $8^4$ staggered HMC, Curtis--Pennington AVWTI "
            "DSE/BSE + 64-Dirac-component Poincar\\'{e}-covariant 5D Faddeev + Minkowskian Omn\\`{e}s dispersion, subtracted dispersive "
            "$\\mathcal{O}(\\alpha_{\\mathrm{EM}})$ Cottingham nucleon splitting, 3-loop SM $\\Delta r$, "
            "Steps 1--19 and 21--25 nuclear binding, and un-rescaled $Z = 2$--$118$ Dirac--Kohn--Sham atomic orbitals), while Tier B (all 11 closed-form symbolic expressions---including the 9 Layer 1--2 elementary-fermion/boson and constituent-cavity hadron expressions plus the symbolic $\\alpha_s(M_Z) = \\frac{3}{8\\pi}(1 - \\frac{\\delta_B}{6\\pi})$ [$-67.63\\text{ bits}$] and late-time rational $\\Omega_b = (2/9)^2 = 4/81$ [$-6.04\\text{ bits}$] ans\\\"{a}tze---whose expanded 11-formula full-AST Prefix-Polish Kolmogorov audit in Priority \\#35 Gate 3 fails compression with a $-604.68\\text{ bit}$ net MDL deficit) is explicitly quarantined to "
            "Appendix A as exploratory spectral ans\\\"{a}tze rather than continuum QCD theorems."
        ),
        "chapters": [
            "spsft_lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_derivation.md",
            "spsft_lattice_su3_multibeta_continuum_hmc_nf2p1_v54_derivation.md",
            "spsft_brl_avwti_pion_meson_axial_derivation.md",
            "spsft_dse_bse_rho_omega_gminus2_derivation.md",
            "spsft_coupled_pion_loop_bse_3body_faddeev_derivation.md",
            "spsft_twoloop_chpt_p6_weinberg_cottingham_derivation.md",
            "spsft_threeloop_cottingham_and_ew_deltar_derivation.md",
            "spsft_step1_to_step16_zero_g_uncertainty_derivation.md",
            "spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.md",
            "spsft_step25_nonlocal_dirac_fock_yukawa_lsym_pves_derivation.md",
            "spsft_relativistic_atomic_tower_dhfb_qed_apv_derivation.md",
            "spsft_trilogy_part3_subatomic_and_nuclear_scale_foundation.md",
        ],
        "appendix_chapters": [
            "spsft_paper2_subatomic_and_nuclear_hierarchy.md",
        ],
    },
    {
        "id": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral",
        "series_part": "Paper V of V",
        "pdf_filename": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral_Program.pdf",
        "tex_filename": "SPSFT_Journal_V_Microscopic_Orbifold_Path_Integral_Program.tex",
        "title": "Symplectic Phase-Space Field Theory V: Microscopic (4+274)D Spin^c Orbifold Spectral Action, Gross-Perry-Sorkin Hopf Worldline Instantons, Yukawa Overlap Textures, and Seesaw Baryogenesis",
        "abstract": (
            "Audits the UV topological boundary conditions of Paper IV via explicit, non-circular Zero-$G$ quantum "
            "path integrals and spectral geometry (Stages A1--A8 and Priorities \\#1--\\#36, completely decoupled from standalone Macroscopic Firewall Papers I--III): proves "
            "Quantum Fisher--Bures ray-space uniqueness of $\\mathbb{CP}^{137}$ (rank $274$ vs. separable $\\mathbb{CP}^{127}\\times\\mathbb{CP}^9$ rank $272$, with Priority \\#36 and Lean Theorems 26--27 proving zero $\\mathfrak{e}_{7(7)}$ supergravity dependence via ADM foliation + Schwinger time-gauge Dirac constraint reduction $16 - 4 - 3 = 9$ [$\\det C_{6\\times 6} = +1$] and canonical K\\\"{a}hler--Darboux Whitney-sum phase-space pairing $256 + 18 = 274$ real $\\leftrightarrow 128 + 9 = 137$ complex [$\\mathcal{S}_{128}\\oplus\\mathrm{End}(\\mathbb{C}^3)_9$], inhomogeneous vacuum-ray compactification $\\mathbb{P}(\\mathcal{V}\\oplus\\mathbb{C}_{\\mathrm{vac}}) = \\mathbb{CP}^{137}$ [$+1$ ray], and exhaustive $(T^*M_4, \\Omega_8)$ operator-sector classification uniquely selecting $\\mathrm{End}(\\mathbb{C}^3)_9 = \\mathfrak{gl}(3,\\mathbb{C})$ [$w_2 = 0$, $3 \\mid (N+1)$, $128 + 9 + 1 = 138 = 48 + 45_\\omega + 45_{\\omega^2}$, narrowing `[M5].(i)` strictly down to the Projective Phase-Space Compactification Postulate $\\mathbb{C}^{137}\\hookrightarrow\\mathbb{CP}^{137}$]), "
            "the arithmetic congruence $2^{2D-1}+(D-1)^2+1 \\equiv 0 \\pmod 6 \\iff D_{\\mathrm{st}} \\equiv 4 \\pmod 6$ selecting $(4, 137)$ as the minimal $m=0$ member (with Priority \\#32 and Lean Theorem 22 proving across all $524{,}288$ $D=10$ blades and all $m \\ge 1$ that internal $C_{D-1}$ spatial-phase-space triality fails [$683$ generations at $D=10$, $b_0 < 0$] while Ehrenfest/YM power-counting exclude uncompactified macroscopic $D = 6m+4$), "
            "$(4+274)\\mathrm{D}$ $\\mathrm{Spin}^c$ Weyl reduction on $\\mathbb{CP}^{137}/\\mathbb{Z}_3$ with 1-loop Hosotani global minimum "
            "$(48, 45, 45)$ yielding $3 \\times \\mathbf{16}$ chiral SM generations (zero mirrors, all 6 anomalies $= 0$) and "
            "$\\mathrm{Spin}(10)$ UV $\\sin^2\\theta_W(M_{\\mathrm{GUT}}) = 3/8 \\to \\sin^2\\hat{\\theta}_W(M_Z) = 0.23262 \\pm 0.00195_{\\mathrm{th}}$ "
            "under 2-loop Pati--Salam $\\to$ SM RGEs ($+0.61\\%$ vs. PDG); proves Berger-squashed $S^{275}_\\lambda/\\mathbb{Z}_3$ Killing-norm "
            "interpolation between horizontal $\\mathbb{CP}^{137}$ ($1/139 \\to 136.55$, $-0.36\\%$) and Jensen-Einstein round $S^{275}/\\mathbb{Z}_3$ "
            "($1/138 \\to 137.32$, $+0.21\\%$, CODATA at $\\lambda = 0.7957$) under $\\mu$-independent Kaplunovsky--Hall matching ($\\alpha_{\\mathrm{EM}}^{-1}(0) \\in [136.55, 137.32]$, "
            "midpoint $136.93 \\pm 0.38_{\\mathrm{Hopf}}$ [$-0.075\\%$], narrowed $8.16\\times$ on the faithful Boothby--Wang principal $U(1)_{\\mathrm{Spin}^c}$ total space $S(\\mathcal{O}(-70)) \\cong S^{275}_\\lambda/\\mathbb{Z}_{70}$ [proven uniquely at $q_{\\mathrm{Spin}^c} = 70$ via Bott vanishing + Lichnerowicz $R > 0$ in Priority \\#36 Gate 2, zero $\\mathrm{lcm}(7,10)$ heuristic] over $S^{275}_\\lambda/(\\mathbb{Z}_{70}\\times\\mathbb{Z}_3)$ via B\\\"{a}r's 275D Dirac--Laplace eigensolver and Priority \\#22 Gate 1's Sasakian $w_{\\mathrm{tor}} = 1/3$ Clifford-cancellation lock to $[136.9374, 137.0317]$, narrowed a further $10.4\\times$ in Priority \\#25 via $\\pi_1(S^{275}_\\lambda/\\mathbb{Z}_{70}) = \\mathbb{Z}_{70}$ lens holonomy selection of unshifted Kostant $\\not\\!D(1/3)$, a $0.170\\text{ ppm}$ curvature-gapped $50{,}875$-boson bound, and the exact UV-bounded chord-regulated 2-loop $\\mathrm{Spin}(10)$ worldline sunset to $[137.0111, 137.0316]$, and collapsed in Priority \\#29 via $b_1(\\mathbb{CP}^{137}) = 0$ horizontal zero-mode absence [$-2.620\\text{ ppm}$] and self-consistent 1L+2L+$50{,}967$-boson Berger minimization [$\\lambda_\\star = 0.7922726$] to single-point $\\alpha_{\\mathrm{EM}}^{-1}(0) = 137.031404$ [$-33.53\\text{ ppm}$ vs. CODATA $137.0360$, $-0.41\\sigma$ of the $\\pm 81.7\\text{ ppm}$ IR $\\Delta\\alpha_{\\mathrm{had}}^{(5)}$ matching budget] and coupled zero-$\\alpha_{\\mathrm{EM}}$-input $|n_{\\mathrm{Hopf}}| = 1$ $G = 6.6972\\times 10^{-11}$ [$+0.344\\%$ vs. propagated $\\pm 0.840\\%$ IR hadronic threshold uncertainty $= +0.41\\sigma_{\\mathrm{IR}}$ across 45 decades, with pre-exponential $3/4 = (D-1)/D$ derived from 4D Euclidean conserved-current transverse Ward projection $\\langle u^\\mu\\Pi_{\\mu\\nu}u^\\nu\\rangle_{S^3} = 3/4$ and pinned Gelfand--Yaglom $\\det M/\\det M_0 = 1$ in Priority \\#36 Gate 3]); "
            "proves 3-loop QED convergence ($+0.11\\text{ ppm}$ 3L--2L shift) at "
            "empirical $m_{e,\\mathrm{pole}}$ giving Ward-consistent $F_1(0) = 1$ monopole $G$ at $-1{,}929\\text{ ppm}$ ($-0.193\\%$ vs. CODATA $G$, $G = (6.67412 \\pm 0.00277_{\\mathrm{wp}})\\times 10^{-11}$ static Pauli, $+233.5\\text{ ppm}$ [$6.67586\\times 10^{-11}$] 1D Schwinger $F_2(Q^2)$ Compton wavepacket, and $-17.5\\text{ ppm}$ [$6.67418\\times 10^{-11}$, $-0.78\\sigma$] 3D spherical Dirac spin curl in Priority \\#22 Gate 2, while explicitly disclosing 6 empirical SM RG inputs and proving in Priority \\#23 that 1D Polyakov einbein worldline diffeomorphism gauge symmetry protects $p \\equiv 1$ with $>10^8\\times$ UV cutoff stability inside a unified $(n_{\\mathrm{cell}}, n_{\\mathrm{Hopf}}) \\in \\mathbb{Z}^2$ partition function); proves canonical $(48, 45, 45)$ "
            "Fubini--Study K\\\"{a}hler kinetic normalization maps holomorphic $3/8 \\mapsto y_{\\mathrm{K}} = 16/41$ ($1.14\\sigma_{\\mathrm{tot}}$ universal), "
            "$+2/243$ singlet Berry quantum yields $|V_{cb}| = 0.04055$ (CKM RMS $0.45\\sigma_{\\mathrm{tot}}$ / $1.36\\sigma_{\\mathrm{exp}}$), "
            "$\\mathrm{Spin}(10)$ $\\mathbf{10}_H\\oplus\\overline{\\mathbf{126}}_H$ Georgi--Jarlskog / Stage A5b--A7 Babu--Mohapatra "
            "running with 3L QCD + 2L EW + 2L Machacek--Vaughn Pati--Salam ($-13795/64\\,g_4^4$) + 2D $\\mathbb{CP}^2$ Laplace heat-kernel overlaps ($m_u = 2.139\\text{ MeV}$ [$-0.01\\sigma$], $m_c = 1.299\\text{ GeV}$ [$+2.05\\%$], $m_d \\in [4.47, 5.13]\\text{ MeV}$, $m_s \\in [88.8, 101.1]\\text{ MeV}$, $m_b \\in [4.43, 4.49]\\text{ GeV}$ under complete 2-loop Pati--Salam $\\gamma_{Y_d}^{(2),\\mathrm{PS}}$ in Priority \\#28 vs. $4.80\\text{ GeV}$ in $48/138$, $|V_{us}| \\in [0.211, 0.239]$ [midpoint $0.2249$]), Stage A7 $\\psi = 7/27$ 2L MV+AKLR $\\mathrm{TM}_1$ PMNS closure ($\\sin^2\\theta_{13} = 0.02191$ [$-0.58\\sigma$], $\\sin^2\\theta_{23} = 0.5456$ [$-0.02\\sigma$], $\\sin^2\\theta_{12} = 0.3184$ [$+0.95\\sigma$], $\\delta_{\\mathrm{CP}} = 281.6^\\circ$, Priority \\#18; passing 2025--2026 JUNO $\\Delta m^2_{21}$ midpoint at $-0.045\\sigma$ / $\\sin^2\\theta_{12}$ at $+1.06\\sigma$ and T2K+NOvA joint $SU(4)_c$ $\\Delta m^2_{32}$ at $-0.034\\sigma$ / $\\sin^2\\theta_{23}$ at $-0.48\\sigma$ in Priority \\#26 Gate 4, with Priority \\#28 proving exact 1-loop $SU(2)_R$ seesaw cancellation $-9/2 - (-9/2) = 0$ and $-0.53\\sigma$ T2K+NOvA under 2-loop quark--lepton matching), and UV-finite $\\overline{\\mathrm{MS}}$ CW $m_\\sigma(\\mu_{\\mathrm{SO(5)}}) = 66.39\\text{ GeV}$ ($14.85\\times$ wider UV window, "
            "Priorities \\#11--\\#36, alongside standalone axion-free gauged $\\mathrm{Spin}(10)\\times\\mathrm{Sp}(8,\\mathbb{R})$ $D$-parity + heat-kernel $\\gamma^0$-parity Strong-CP closure in Priorities \\#31 and \\#33 [$c_6^{\\mathrm{grav+gauge}} \\equiv 0$, $|c_6^{(3\\mathrm{L})}| \\le 3.01\\times 10^{-15}$, $\\bar{\\theta}_{\\mathrm{QCD}} \\approx 2.64\\times 10^{-20}$, $4.49\\times 10^9\\times$ below PSI 2020 nEDM with zero axions], Priority \\#35's zero-new-TeV-particle $M_R = 6.211\\times 10^{10}\\text{ GeV}$ $SO(5)$ singlet threshold audit [Regime I $m_\\sigma \\sim M_R$ decoupling vs. Regime II shift-protected $m_\\sigma(M_R) = 184.55\\text{ GeV}$, $c\\tau_\\sigma = 28.57\\text{ m}$ yielding $92.5$ HL-LHC underground ATLAS MS 1-vertex displaced $WW/ZZ$ events] and self-consistent 2-phase 4-zero Hermitian $\\mathrm{Spin}(10)$ $\\mathbf{10}_H + \\overline{\\mathbf{126}}_H$ hierarchical Type-I seesaw + $N_1$ thermal leptogenesis closure [zero Tier-B Koide neutrino weights, zero $v_D = \\sqrt{3/4}\\,M_N$: FLAG $m_b(m_b) = 4.180\\text{ GeV}$ ($0.0\\sigma$), PDG $J_{\\mathrm{CP}} = 3.08\\times 10^{-5}$ ($0.0\\sigma$), $\\arg\\det(M_u M_d) = 2.8\\times 10^{-17}\\text{ rad}$, JUNO $\\Delta m^2_{21}$ ($0.0\\sigma$), T2K+NOvA $\\Delta m^2_{32}$ ($0.0\\sigma$), $\\sum m_\\nu = 0.0603\\text{ eV}$, $m_{\\beta\\beta} = 2.66\\text{ meV}$, and $\\eta_B = 5.72\\times 10^{-10}$ ($-0.43\\sigma$)], plus 60 machine-checked Lean 4 theorems and 8 lemmas across 68 declarations in core \\texttt{lean/} and 27 Lean 4 theorems in \\texttt{paper6\\_lean/}); "
            "and evaluates $\\mathbb{CP}^{47}_{\\mathrm{fix}}$ seesaw leptogenesis "
            "($\\eta_B \\in [2.27, 6.20]\\times 10^{-10}$) and full 3-pion Zeldovich $H_0 = 65.95 \\pm 2.00_{\\mathrm{ChPT}}\\text{ km/s/Mpc}$."
        ),
        "chapters": [
            "spsft_paper5_microscopic_orbifold_path_integral_program.md",
        ],
    },
)


def find_pdflatex_executable() -> Path:
    """Locate pdflatex on PATH or standard user/system MiKTeX / TeX Live paths."""
    which_hit = shutil.which("pdflatex")
    if which_hit:
        return Path(which_hit)
    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdflatex.exe",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64/pdflatex.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "pdflatex executable not found on PATH or standard MiKTeX paths. Install MiKTeX or TeX Live."
    )


def _extract_chapter_latex_body(md_path: Path, chapter_idx: int) -> tuple[str, int]:
    """
    Convert a Markdown chapter into pure-ASCII LaTeX body suitable for inclusion inside
    a multi-section journal preprint (`output/journal_submissions/*.tex`), demoting
    intra-chapter headings by one level under a top-level `\\section{...}`.
    """
    raw_md = md_path.read_text(encoding="utf-8")
    chapter_title_raw = md_path.stem
    for ln in raw_md.splitlines()[:15]:
        if ln.startswith("# "):
            chapter_title_raw = ln[2:].strip()
            break
    chapter_title_tex = _format_inline(chapter_title_raw)

    full_tex = convert_markdown_to_latex(raw_md)
    m_body = re.search(r"\\begin\{document\}\s*(?:\\maketitle\s*)?([\s\S]*?)\\end\{document\}", full_tex)
    body = m_body.group(1).strip() if m_body else full_tex

    # Shift intra-chapter headings down one level under the chapter's \section{...}:
    body = re.sub(r"\\subsection\{", r"\\subsubsection{", body)
    body = re.sub(r"\\section\*?\{", r"\\subsection{", body)

    # Rewrite figure relative paths from `../output/` (for `latex/*.tex`) to `../../output/` (for `output/journal_submissions/*.tex`):
    body = body.replace("../output/", "../../output/")
    n_figs = len(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{", body))

    section_block = (
        f"\n% =============================================================================\n"
        f"% Part {chapter_idx}: {md_path.name}\n"
        f"% =============================================================================\n"
        f"\\clearpage\n"
        f"\\section{{{chapter_title_tex}}}\n\n"
        f"{body}\n"
    )
    return section_block, n_figs


def build_all_five_journal_submissions(out_dir: Path = JOURNAL_OUT_DIR) -> dict[str, Any]:
    """
    Writes complete, self-contained pure-ASCII LaTeX manuscripts for all 5 SPSFT v1.0.0
    open preprints and compiles each into a genuine vector-typeset PDF via two passes of `pdflatex`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pdflatex_bin = find_pdflatex_executable()
    md_to_tex = dict(MANUSCRIPTS)

    # Ensure `latex/*.tex` is also synchronized with `export_latex.py`:
    latex_dir = REPO_ROOT / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)
    for md_name, tex_name in md_to_tex.items():
        md_p = REPO_ROOT / md_name
        if md_p.exists():
            (latex_dir / tex_name).write_text(
                convert_markdown_to_latex(md_p.read_text(encoding="utf-8")),
                encoding="utf-8",
                newline="\n",
            )

    built_papers: list[dict[str, Any]] = []

    for spec in JOURNAL_SUBMISSION_SPECS:
        pdf_path = out_dir / spec["pdf_filename"]
        tex_path = out_dir / spec["tex_filename"]
        title_tex = _format_inline(spec["title"])

        section_blocks: list[str] = []
        n_sec = 0
        n_figs = 0
        for i_c, md_c in enumerate(spec["chapters"], start=1):
            md_p = REPO_ROOT / md_c
            if not md_p.exists():
                continue
            n_sec += 1
            sec_tex, c_figs = _extract_chapter_latex_body(md_p, i_c)
            section_blocks.append(sec_tex)
            n_figs += c_figs

        appendix_list = spec.get("appendix_chapters", [])
        app_prefix = spec.get("appendix_prefix", "Exploratory Closed-Form Spectral Ansatze (Quarantined Tier B): ")
        if appendix_list:
            section_blocks.append("\n\\clearpage\n\\appendix\n")
            for i_a, md_a in enumerate(appendix_list, start=1):
                md_p = REPO_ROOT / md_a
                if not md_p.exists():
                    continue
                n_sec += 1
                sec_tex, c_figs = _extract_chapter_latex_body(md_p, len(spec["chapters"]) + i_a)
                sec_tex = sec_tex.replace(
                    "\\section{",
                    f"\\section{{{app_prefix}",
                    1,
                )
                section_blocks.append(sec_tex)
                n_figs += c_figs

        tex_doc = (
            "% =============================================================================\n"
            f"% SPSFT v1.0.0 Standalone Open Preprint Manuscript ({spec['series_part']})\n"
            "% Compiled directly into PDF by pdflatex (two-pass vector LaTeX typesetting)\n"
            "% =============================================================================\n"
            "\\documentclass[11pt,letterpaper]{article}\n"
            "\\usepackage[utf8]{inputenc}\n"
            "\\usepackage[T1]{fontenc}\n"
            "\\usepackage[margin=0.85in]{geometry}\n"
            "\\usepackage{amsmath,amssymb,amsfonts,mathtools,bm}\n"
            "\\usepackage{graphicx}\n"
            "\\usepackage{booktabs,longtable,array}\n"
            "\\usepackage{xcolor}\n"
            "\\usepackage{enumitem}\n"
            "\\usepackage[colorlinks=true,linkcolor=blue!70!black,citecolor=blue!70!black,urlcolor=blue!70!black,bookmarksnumbered=true]{hyperref}\n\n"
            "\\graphicspath{{../../output/}{../../}}\n"
            "\\setlength{\\parindent}{0pt}\n"
            "\\setlength{\\parskip}{0.5em}\n"
            "\\allowdisplaybreaks\n\n"
            f"\\title{{\\textbf{{{title_tex}}}}}\n"
            "\\author{Jason Bales \\\\ \\small Independent Researcher \\\\ "
            "\\small\\texttt{https://github.com/jasonbales1/Symplectic-Phase-Space-Field-Theory}}\n"
            f"\\date{{November 2026 --- SPSFT v1.0.0 Open Preprint Series ({spec['series_part']})}}\n\n"
            "\\begin{document}\n"
            "\\maketitle\n"
            "\\begin{abstract}\n"
            f"{spec['abstract']}\n"
            "\\end{abstract}\n"
            "\\tableofcontents\n"
            + "".join(section_blocks)
            + "\n\\end{document}\n"
        )
        # Enforce strict 7-bit ASCII and pure LF (\n) line endings:
        tex_ascii = "".join(ch for ch in tex_doc.replace("\r\n", "\n").replace("\r", "\n") if ord(ch) < 128)
        tex_path.write_bytes(tex_ascii.encode("ascii"))

        # Compile twice with pdflatex for TOC, longtable widths, and hyperref PDF bookmarks:
        for pass_idx in (1, 2):
            proc = subprocess.run(
                [
                    str(pdflatex_bin),
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    tex_path.name,
                ],
                cwd=str(out_dir),
                capture_output=True,
                encoding="latin-1",
                errors="replace",
                timeout=300,
                check=False,
            )
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout or "").splitlines()[-40:])
                raise RuntimeError(
                    f"pdflatex failed on {tex_path.name} (pass {pass_idx}, exit {proc.returncode}):\n{tail}"
                )

        # Clean auxiliary TeX build files while preserving .tex and .pdf:
        stem = tex_path.stem
        for ext in (".aux", ".log", ".out", ".toc"):
            aux_p = out_dir / f"{stem}{ext}"
            if aux_p.exists():
                aux_p.unlink()

        rdr = PdfReader(str(pdf_path))
        producer = str((rdr.metadata or {}).get("/Producer", ""))
        if "pdfTeX" not in producer and "TeX" not in producer:
            raise RuntimeError(f"Expected TeX-produced PDF for {pdf_path.name}, got Producer={producer!r}")

        p_bytes = pdf_path.read_bytes()
        built_papers.append({
            "id": spec["id"],
            "series_part": spec["series_part"],
            "pdf_filename": spec["pdf_filename"],
            "tex_filename": spec["tex_filename"],
            "tex_bytes": len(tex_ascii),
            "pdf_producer": producer,
            "n_sections": n_sec,
            "n_figures_embedded": n_figs,
            "n_pages": len(rdr.pages),
            "n_bookmarks": len(rdr.outline),
            "file_size_bytes": len(p_bytes),
            "pdf_sha256": hashlib.sha256(p_bytes).hexdigest(),
        })

    return {
        "out_dir": str(out_dir),
        "pdflatex_executable": str(pdflatex_bin),
        "n_journal_papers_built": len(built_papers),
        "papers": built_papers,
    }


if __name__ == "__main__":
    res = build_all_five_journal_submissions()
    for p in res["papers"]:
        print(
            f"Built {p['pdf_filename']} ({p['series_part']}) via {p['pdf_producer']}: "
            f"{p['n_pages']} pp, {p['n_sections']} sections, {p['n_figures_embedded']} figs, "
            f"tex={p['tex_bytes']:,d} B, pdf={p['file_size_bytes']:,d} B"
        )
