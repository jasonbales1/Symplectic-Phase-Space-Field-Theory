"""
Automated Markdown-to-LaTeX (`.tex`) Manuscript Exporter for SPSFT v1.0.0
=========================================================================
Converts all 88 core and technical Markdown manuscripts in the repository root into
self-contained, Overleaf- and arXiv-ready LaTeX (`.tex`) files inside `latex/`.

Usage:
    python -B export_latex.py
"""

from __future__ import annotations

import re
from pathlib import Path

MANUSCRIPTS = [
    ("spsft_summary_paper.md", "spsft_summary_paper.tex"),
    (
        "spsft_trilogy_part1_emergent_gravity_from_overlapping_uncertainty.md",
        "spsft_trilogy_part1_emergent_gravity.tex",
    ),
    (
        "spsft_trilogy_part2_galaxies_clusters_and_zero_gravity_cosmology.md",
        "spsft_trilogy_part2_galaxies_and_cosmology.tex",
    ),
    (
        "spsft_trilogy_part3_subatomic_and_nuclear_scale_foundation.md",
        "spsft_trilogy_part3_subatomic_and_nuclear.tex",
    ),
    (
        "spsft_paper1_macroscopic_uncertainty_dynamics.md",
        "spsft_paper1_macroscopic_uncertainty_dynamics.tex",
    ),
    (
        "spsft_paper2_subatomic_and_nuclear_hierarchy.md",
        "spsft_paper2_subatomic_and_nuclear_hierarchy.tex",
    ),
    (
        "spsft_theoretical_and_numerical_report.md",
        "spsft_theoretical_and_numerical_report.tex",
    ),
    (
        "causal_dependency_graph_and_predictions.md",
        "causal_dependency_graph_and_predictions.tex",
    ),
    (
        "spsft_cosmic_chronology_and_scifi_companion.md",
        "spsft_cosmic_chronology_and_scifi_companion.tex",
    ),
    (
        "spsft_step1_to_step16_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step16_zero_g_uncertainty_derivation.tex",
    ),
    (
        "spsft_multigroup_sobolev_kilonova_derivation.md",
        "spsft_multigroup_sobolev_kilonova_derivation.tex",
    ),
    (
        "spsft_ew_box_vmd_mec_pvc_derivation.md",
        "spsft_ew_box_vmd_mec_pvc_derivation.tex",
    ),
    (
        "spsft_brl_64comp_faddeev_qcd_derivation.md",
        "spsft_brl_64comp_faddeev_qcd_derivation.tex",
    ),
    (
        "spsft_step17_chiral_svm_aqcm_amd_bbn_derivation.md",
        "spsft_step17_chiral_svm_aqcm_amd_bbn_derivation.tex",
    ),
    (
        "spsft_sigma_merger_multilevel_fmr_gwosc_derivation.md",
        "spsft_sigma_merger_multilevel_fmr_gwosc_derivation.tex",
    ),
    (
        "spsft_cosmic_web_128_weno5_reionization_derivation.md",
        "spsft_cosmic_web_128_weno5_reionization_derivation.tex",
    ),
    (
        "spsft_kilonova_64grp_cqrpa_henyey_kaon_derivation.md",
        "spsft_kilonova_64grp_cqrpa_henyey_kaon_derivation.tex",
    ),
    (
        "spsft_faddeev_2b_exchange_pin_derivation.md",
        "spsft_faddeev_2b_exchange_pin_derivation.tex",
    ),
    (
        "spsft_step18_srg_3nf_aqcm_bbn_derivation.md",
        "spsft_step18_srg_3nf_aqcm_bbn_derivation.tex",
    ),
    (
        "spsft_cqrpa_rearrangement_64grp_fluorescence_derivation.md",
        "spsft_cqrpa_rearrangement_64grp_fluorescence_derivation.tex",
    ),
    (
        "spsft_cmb_theta_star_oblique_mergers_derivation.md",
        "spsft_cmb_theta_star_oblique_mergers_derivation.tex",
    ),
    (
        "spsft_r53_nlo_chiral_kaon_nnlo_etacc_henyey_derivation.md",
        "spsft_r53_nlo_chiral_kaon_nnlo_etacc_henyey_derivation.tex",
    ),
    (
        "spsft_step19_srg_4nf_tensor_svm_faddeev_bbn_derivation.md",
        "spsft_step19_srg_4nf_tensor_svm_faddeev_bbn_derivation.tex",
    ),
    (
        "spsft_brl_avwti_pion_meson_axial_derivation.md",
        "spsft_brl_avwti_pion_meson_axial_derivation.tex",
    ),
    (
        "spsft_bns_finite_temp_hyperon_gw151226_derivation.md",
        "spsft_bns_finite_temp_hyperon_gw151226_derivation.tex",
    ),
    (
        "spsft_spt3g_d1_nlo_sphaleron_theta_star_derivation.md",
        "spsft_spt3g_d1_nlo_sphaleron_theta_star_derivation.tex",
    ),
    (
        "spsft_qrpa_2qp_pvc_step15_bns_derivation.md",
        "spsft_qrpa_2qp_pvc_step15_bns_derivation.tex",
    ),
    (
        "spsft_minkowski_twomeson_omnes_a1_delta_derivation.md",
        "spsft_minkowski_twomeson_omnes_a1_delta_derivation.tex",
    ),
    (
        "spsft_step20_quark_cd_ce_rgm_fy4b_bbn_derivation.md",
        "spsft_step20_quark_cd_ce_rgm_fy4b_bbn_derivation.tex",
    ),
    (
        "spsft_solar_line_opacity_2d_kn_3filament_a520_derivation.md",
        "spsft_solar_line_opacity_2d_kn_3filament_a520_derivation.tex",
    ),
    (
        "spsft_cmb_hyrec_multilevel_ew3d_pk_derivation.md",
        "spsft_cmb_hyrec_multilevel_ew3d_pk_derivation.tex",
    ),
    (
        "spsft_wetterich_frg_6field_action_derivation.md",
        "spsft_wetterich_frg_6field_action_derivation.tex",
    ),
    (
        "spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.md",
        "spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle_derivation.tex",
    ),
    (
        "spsft_solar_lsj_fano_opacity_mb22_helioseismology_derivation.md",
        "spsft_solar_lsj_fano_opacity_mb22_helioseismology_derivation.tex",
    ),
    (
        "spsft_bns_m1_neutrino_4f_lanthanide_odd_gw_derivation.md",
        "spsft_bns_m1_neutrino_4f_lanthanide_odd_gw_derivation.tex",
    ),
    (
        "spsft_solar_nonlocal_overshoot_tachocline_surface_derivation.md",
        "spsft_solar_nonlocal_overshoot_tachocline_surface_derivation.tex",
    ),
    (
        "spsft_cmb_2ndorder_mode_coupling_joint627_derivation.md",
        "spsft_cmb_2ndorder_mode_coupling_joint627_derivation.tex",
    ),
    (
        "spsft_step22_axial_2b_gt_dwba_crex_prex2_derivation.md",
        "spsft_step22_axial_2b_gt_dwba_crex_prex2_derivation.tex",
    ),
    (
        "spsft_gwosc_o3_asymmetric_strain_barnes_5f_kn_derivation.md",
        "spsft_gwosc_o3_asymmetric_strain_barnes_5f_kn_derivation.tex",
    ),
    (
        "spsft_su3_hyperon_64comp_faddeev_ns_bridge_derivation.md",
        "spsft_su3_hyperon_64comp_faddeev_ns_bridge_derivation.tex",
    ),
    (
        "spsft_step23_hfb_spin_orbit_gammaz_dwba_pves_derivation.md",
        "spsft_step23_hfb_spin_orbit_gammaz_dwba_pves_derivation.tex",
    ),
    (
        "spsft_solar_nongray_surface_nonadiabatic_cno_derivation.md",
        "spsft_solar_nongray_surface_nonadiabatic_cno_derivation.tex",
    ),
    (
        "spsft_cmb_3flavor_nu_boltzmann_qed_theta_audit_derivation.md",
        "spsft_cmb_3flavor_nu_boltzmann_qed_theta_audit_derivation.tex",
    ),
    (
        "spsft_chiral_su3_ynn_3bf_hypernuclei_bns_fmr_derivation.md",
        "spsft_chiral_su3_ynn_3bf_hypernuclei_bns_fmr_derivation.tex",
    ),
    (
        "spsft_kilonova_2comp_nebular_te3_o3b_gwosc_derivation.md",
        "spsft_kilonova_2comp_nebular_te3_o3b_gwosc_derivation.tex",
    ),
    (
        "spsft_step24_actinide_superheavy_dirac_hfb_fission_derivation.md",
        "spsft_step24_actinide_superheavy_dirac_hfb_fission_derivation.tex",
    ),
    (
        "spsft_step25_nonlocal_dirac_fock_yukawa_lsym_pves_derivation.md",
        "spsft_step25_nonlocal_dirac_fock_yukawa_lsym_pves_derivation.tex",
    ),
    (
        "spsft_zero_g_molecular_planetary_browndwarf_whitedwarf_derivation.md",
        "spsft_zero_g_molecular_planetary_browndwarf_whitedwarf_derivation.tex",
    ),
    (
        "spsft_solar_2d_plume_superadiabatic_dynamic_screening_derivation.md",
        "spsft_solar_2d_plume_superadiabatic_dynamic_screening_derivation.tex",
    ),
    (
        "spsft_cmb_fokker_planck_lyalpha_raman_tightcoupling_derivation.md",
        "spsft_cmb_fokker_planck_lyalpha_raman_tightcoupling_derivation.tex",
    ),
    (
        "spsft_galactic_efe_globular_clusters_dwarf_spheroidals_3d_derivation.md",
        "spsft_galactic_efe_globular_clusters_dwarf_spheroidals_3d_derivation.tex",
    ),
    (
        "spsft_kilonova_3d_sobolev_montecarlo_line_transfer_derivation.md",
        "spsft_kilonova_3d_sobolev_montecarlo_line_transfer_derivation.tex",
    ),
    (
        "spsft_hypernuclear_rpa_core_polarization_rearrangement_derivation.md",
        "spsft_hypernuclear_rpa_core_polarization_rearrangement_derivation.tex",
    ),
    (
        "spsft_relativistic_atomic_tower_dhfb_qed_apv_derivation.md",
        "spsft_relativistic_atomic_tower_dhfb_qed_apv_derivation.tex",
    ),
    (
        "spsft_zero_g_bloch_crystal_solids_prem_core_derivation.md",
        "spsft_zero_g_bloch_crystal_solids_prem_core_derivation.tex",
    ),
    (
        "spsft_cmb_frg_horizon_winding_desi_dr2_triangle_derivation.md",
        "spsft_cmb_frg_horizon_winding_desi_dr2_triangle_derivation.tex",
    ),
    (
        "spsft_dispersive_omnes_gminus2_hvp_strangeness_derivation.md",
        "spsft_dispersive_omnes_gminus2_hvp_strangeness_derivation.tex",
    ),
    (
        "spsft_galactic_3d_bar_pattern_gaia_wide_binaries_derivation.md",
        "spsft_galactic_3d_bar_pattern_gaia_wide_binaries_derivation.tex",
    ),
    (
        "spsft_bns_viscous_torus_lvk_o4a_gw230529_derivation.md",
        "spsft_bns_viscous_torus_lvk_o4a_gw230529_derivation.tex",
    ),
    (
        "spsft_packaging_pytest_and_latex61_audit_derivation.md",
        "spsft_packaging_pytest_and_latex61_audit_derivation.tex",
    ),
    (
        "spsft_coupled_upstream_and_blind_predictions_derivation.md",
        "spsft_coupled_upstream_and_blind_predictions_derivation.tex",
    ),
    (
        "spsft_dse_bse_rho_omega_gminus2_derivation.md",
        "spsft_dse_bse_rho_omega_gminus2_derivation.tex",
    ),
    (
        "spsft_mcdhf_rccsd_atomic_stages14_kilonova_derivation.md",
        "spsft_mcdhf_rccsd_atomic_stages14_kilonova_derivation.tex",
    ),
    (
        "spsft_nonlinear_cmb_lensing_ksz_sky_injection_derivation.md",
        "spsft_nonlinear_cmb_lensing_ksz_sky_injection_derivation.tex",
    ),
    (
        "spsft_live_3d_nbody_bar_gaia_triples_derivation.md",
        "spsft_live_3d_nbody_bar_gaia_triples_derivation.tex",
    ),
    (
        "spsft_quasiparticle_g0w0_highpt_prem_transitions_derivation.md",
        "spsft_quasiparticle_g0w0_highpt_prem_transitions_derivation.tex",
    ),
    (
        "spsft_coupled_4d_qcd_qed_cottingham_theta_derivation.md",
        "spsft_coupled_4d_qcd_qed_cottingham_theta_derivation.tex",
    ),
    (
        "spsft_coupled_multichannel_4pi_luscher_gminus2_derivation.md",
        "spsft_coupled_multichannel_4pi_luscher_gminus2_derivation.tex",
    ),
    (
        "spsft_zero_dm_cosmological_zoom_disk_jwst_derivation.md",
        "spsft_zero_dm_cosmological_zoom_disk_jwst_derivation.tex",
    ),
    (
        "spsft_end_to_end_3d_bns_mri_kilonova_lvk_o4b_derivation.md",
        "spsft_end_to_end_3d_bns_mri_kilonova_lvk_o4b_derivation.tex",
    ),
    (
        "spsft_eight_dim_holonomy_yukawa_ci_pdf_monograph_derivation.md",
        "spsft_eight_dim_holonomy_yukawa_ci_pdf_monograph_derivation.tex",
    ),
    (
        "spsft_coupled_pion_loop_bse_3body_faddeev_derivation.md",
        "spsft_coupled_pion_loop_bse_3body_faddeev_derivation.tex",
    ),
    (
        "spsft_zero_dm_128cubed_zoom_sn_satellites_derivation.md",
        "spsft_zero_dm_128cubed_zoom_sn_satellites_derivation.tex",
    ),
    (
        "spsft_joint_24walker_mcmc_null_test_v52_derivation.md",
        "spsft_joint_24walker_mcmc_null_test_v52_derivation.tex",
    ),
    (
        "spsft_twoloop_chpt_p6_weinberg_cottingham_derivation.md",
        "spsft_twoloop_chpt_p6_weinberg_cottingham_derivation.tex",
    ),
    (
        "spsft_zero_dm_full_volume_gsmf_shear_lyalpha_derivation.md",
        "spsft_zero_dm_full_volume_gsmf_shear_lyalpha_derivation.tex",
    ),
    (
        "spsft_lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_derivation.md",
        "spsft_lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_derivation.tex",
    ),
    (
        "spsft_threeloop_cottingham_and_ew_deltar_derivation.md",
        "spsft_threeloop_cottingham_and_ew_deltar_derivation.tex",
    ),
    (
        "spsft_coupled_bbn_yp_recombination_visibility_theta_derivation.md",
        "spsft_coupled_bbn_yp_recombination_visibility_theta_derivation.tex",
    ),
    (
        "spsft_lattice_su3_multibeta_continuum_hmc_nf2p1_v54_derivation.md",
        "spsft_lattice_su3_multibeta_continuum_hmc_nf2p1_v54_derivation.tex",
    ),
    (
        "spsft_binary_pulsar_quadrupole_derivation.md",
        "spsft_binary_pulsar_quadrupole_derivation.tex",
    ),
    (
        "spsft_strong_field_throat_eht_freezeout_and_lvk_o4a_derivation.md",
        "spsft_strong_field_throat_eht_freezeout_and_lvk_o4a_derivation.tex",
    ),
    (
        "spsft_covariant_3p1d_dust_to_qumond_stability_derivation.md",
        "spsft_covariant_3p1d_dust_to_qumond_stability_derivation.tex",
    ),
    (
        "spsft_nonlinear_cauchy_symmetric_hyperbolicity_derivation.md",
        "spsft_nonlinear_cauchy_symmetric_hyperbolicity_derivation.tex",
    ),
    (
        "spsft_paper5_microscopic_orbifold_path_integral_program.md",
        "spsft_paper5_microscopic_orbifold_path_integral_program.tex",
    ),
    (
        "spsft_native_boltzmann_l2500_cmb_spectra_derivation.md",
        "spsft_native_boltzmann_l2500_cmb_spectra_derivation.tex",
    ),
    (
        "spsft_bullet_cluster_256cubed_covariant_pm_hydro_derivation.md",
        "spsft_bullet_cluster_256cubed_covariant_pm_hydro_derivation.tex",
    ),
    (
        "spsft_3p1d_field_pde_galaxy_to_cluster_crossover_derivation.md",
        "spsft_3p1d_field_pde_galaxy_to_cluster_crossover_derivation.tex",
    ),
    (
        "spsft_cosmological_z50_holonomy_infall_partition_derivation.md",
        "spsft_cosmological_z50_holonomy_infall_partition_derivation.tex",
    ),
    (
        "spsft_kerr_throat_qnm_and_ppn_preferred_frame_derivation.md",
        "spsft_kerr_throat_qnm_and_ppn_preferred_frame_derivation.tex",
    ),
    (
        "spsft_nonlinear_throat_bvp_and_lvk_hierarchy_derivation.md",
        "spsft_nonlinear_throat_bvp_and_lvk_hierarchy_derivation.tex",
    ),
    (
        "spsft_qcd_holonomy_attractor_and_cmb_firewall_derivation.md",
        "spsft_qcd_holonomy_attractor_and_cmb_firewall_derivation.tex",
    ),
    (
        "spsft_spinning_throat_2d_pde_and_gw250114_derivation.md",
        "spsft_spinning_throat_2d_pde_and_gw250114_derivation.tex",
    ),
]

UNICODE_MATH_MAP = {
    "“": "``",
    "”": "''",
    "≲": r"\lesssim ",
    "☉": r"\odot ",
    "§": r"\text{\S{}}",
    "Å": r"\text{\AA{}}",
    "É": r"\text{\'{E}}",
    "Ü": r'\text{\"{U}}',
    "ß": r"\text{\ss{}}",
    "á": r"\text{\'{a}}",
    "â": r"\text{\^{a}}",
    "ä": r'\text{\"{a}}',
    "ç": r"\text{\c{c}}",
    "è": r"\text{\`{e}}",
    "é": r"\text{\'{e}}",
    "í": r"\text{\'{\i}}",
    "ï": r'\text{\"{\i}}',
    "ñ": r"\text{\~{n}}",
    "ó": r"\text{\'{o}}",
    "ò": r"\text{\`{o}}",
    "ö": r'\text{\"{o}}',
    "ø": r"\text{\o{}}",
    "ú": r"\text{\'{u}}",
    "ü": r'\text{\"{u}}',
    "ý": r"\text{\'{y}}",
    "ă": r"\text{\u{a}}",
    "ć": r"\text{\'{c}}",
    "č": r"\text{\v{c}}",
    "ė": r"\text{\.{e}}",
    "ł": r"\text{\l{}}",
    "ś": r"\text{\'{s}}",
    "š": r"\text{\v{s}}",
    "ū": r"\text{\={u}}",
    "ź": r"\text{\'{z}}",
    "−": "-",
    "–": "--",
    "—": "---",
    "×": r"\times ",
    "·": r"\cdot ",
    "±": r"\pm ",
    "∓": r"\mp ",
    "≈": r"\approx ",
    "≃": r"\simeq ",
    "≅": r"\cong ",
    "≡": r"\equiv ",
    "≠": r"\neq ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≪": r"\ll ",
    "≫": r"\gg ",
    "→": r"\to ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "⇒": r"\implies ",
    "⇔": r"\iff ",
    "↦": r"\mapsto ",
    "∝": r"\propto ",
    "∞": r"\infty ",
    "∂": r"\partial ",
    "∇": r"\nabla ",
    "√": r"\sqrt{}",
    "⊕": r"\oplus ",
    "⊗": r"\otimes ",
    "⊖": r"\ominus ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊆": r"\subseteq ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "∀": r"\forall ",
    "∃": r"\exists ",
    "∑": r"\sum ",
    "∏": r"\prod ",
    "∫": r"\int ",
    "∮": r"\oint ",
    "°": r"^\circ ",
    "′": "'",
    "″": "''",
    "ħ": r"\hbar ",
    "⊙": r"\odot ",
    "⊥": r"\perp ",
    "∥": r"\parallel ",
    "⟨": r"\langle ",
    "⟩": r"\rangle ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\varepsilon ",
    "ϵ": r"\epsilon ",
    "ζ": r"\zeta ",
    "η": r"\eta ",
    "θ": r"\theta ",
    "ϑ": r"\vartheta ",
    "ι": r"\iota ",
    "κ": r"\kappa ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "ν": r"\nu ",
    "ξ": r"\xi ",
    "π": r"\pi ",
    "ρ": r"\rho ",
    "σ": r"\sigma ",
    "ς": r"\varsigma ",
    "τ": r"\tau ",
    "υ": r"\upsilon ",
    "φ": r"\phi ",
    "ϕ": r"\varphi ",
    "χ": r"\chi ",
    "ψ": r"\psi ",
    "ω": r"\omega ",
    "Γ": r"\Gamma ",
    "Δ": r"\Delta ",
    "Θ": r"\Theta ",
    "Λ": r"\Lambda ",
    "Ξ": r"\Xi ",
    "Π": r"\Pi ",
    "Σ": r"\Sigma ",
    "Υ": r"\Upsilon ",
    "Φ": r"\Phi ",
    "Ψ": r"\Psi ",
    "Ω": r"\Omega ",
    "₀": "_0",
    "₁": "_1",
    "₂": "_2",
    "₃": "_3",
    "₄": "_4",
    "₅": "_5",
    "₆": "_6",
    "₇": "_7",
    "₈": "_8",
    "₉": "_9",
    "⁰": "^0",
    "¹": "^1",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
    "⁵": "^5",
    "⁶": "^6",
    "⁷": "^7",
    "⁸": "^8",
    "⁹": "^9",
    "⁺": "^+",
    "⁻": "^-",
    "ℓ": r"\ell ",
    "ℝ": r"\mathbb{R}",
    "ℂ": r"\mathbb{C}",
    "ℤ": r"\mathbb{Z}",
    "ℕ": r"\mathbb{N}",
    "𝕀": r"\mathbb{I}",
}

UNICODE_TEXT_MAP = {
    "−": "-",
    "–": "--",
    "—": "---",
    "’": "'",
    "‘": "`",
    "“": "``",
    "”": "''",
    "•": r"\textbullet{}",
    "·": r"\textperiodcentered{}",
    "×": r"$\times$",
    "±": r"$\pm$",
    "∓": r"$\mp$",
    "≈": r"$\approx$",
    "≃": r"$\simeq$",
    "≡": r"$\equiv$",
    "≠": r"$\neq$",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "≪": r"$\ll$",
    "≫": r"$\gg$",
    "→": r"$\to$",
    "←": r"$\leftarrow$",
    "↔": r"$\leftrightarrow$",
    "⇒": r"$\implies$",
    "⇔": r"$\iff$",
    "∝": r"$\propto$",
    "∞": r"$\infty$",
    "∂": r"$\partial$",
    "∇": r"$\nabla$",
    "√": r"$\sqrt{}$",
    "⊕": r"$\oplus$",
    "⊗": r"$\otimes$",
    "∈": r"$\in$",
    "∀": r"$\forall$",
    "∑": r"$\sum$",
    "∏": r"$\prod$",
    "∫": r"$\int$",
    "∮": r"$\oint$",
    "°": r"$^\circ$",
    "′": "'",
    "″": "''",
    "ħ": r"$\hbar$",
    "⊙": r"$\odot$",
    "⊥": r"$\perp$",
    "∥": r"$\parallel$",
    "⟨": r"$\langle$",
    "⟩": r"$\rangle$",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "γ": r"$\gamma$",
    "δ": r"$\delta$",
    "ε": r"$\varepsilon$",
    "ϵ": r"$\epsilon$",
    "ζ": r"$\zeta$",
    "η": r"$\eta$",
    "θ": r"$\theta$",
    "κ": r"$\kappa$",
    "λ": r"$\lambda$",
    "μ": r"$\mu$",
    "ν": r"$\nu$",
    "ξ": r"$\xi$",
    "π": r"$\pi$",
    "ρ": r"$\rho$",
    "σ": r"$\sigma$",
    "τ": r"$\tau$",
    "υ": r"$\upsilon$",
    "φ": r"$\phi$",
    "χ": r"$\chi$",
    "ψ": r"$\psi$",
    "ω": r"$\omega$",
    "Γ": r"$\Gamma$",
    "Δ": r"$\Delta$",
    "Θ": r"$\Theta$",
    "Λ": r"$\Lambda$",
    "Ξ": r"$\Xi$",
    "Π": r"$\Pi$",
    "Σ": r"$\Sigma$",
    "Υ": r"$\Upsilon$",
    "Φ": r"$\Phi$",
    "Ψ": r"$\Psi$",
    "Ω": r"$\Omega$",
    "₀": r"$_0$",
    "₁": r"$_1$",
    "₂": r"$_2$",
    "₃": r"$_3$",
    "₄": r"$_4$",
    "₅": r"$_5$",
    "₆": r"$_6$",
    "₇": r"$_7$",
    "₈": r"$_8$",
    "₉": r"$_9$",
    "⁰": r"$^0$",
    "¹": r"$^1$",
    "²": r"$^2$",
    "³": r"$^3$",
    "⁴": r"$^4$",
    "⁵": r"$^5$",
    "⁶": r"$^6$",
    "⁷": r"$^7$",
    "⁸": r"$^8$",
    "⁹": r"$^9$",
    "⁺": r"$^+$",
    "⁻": r"$^-$",
    "ℓ": r"$\ell$",
    "ℝ": r"$\mathbb{R}$",
    "ℂ": r"$\mathbb{C}$",
    "ℤ": r"$\mathbb{Z}$",
    "▼": r"$\blacktriangledown$",
    "▲": r"$\blacktriangle$",
    "★": r"$\star$",
    "≲": r"$\lesssim$",
    "☉": r"$\odot$",
    "§": r"\S{}",
    "Å": r"\AA{}",
    "É": r"\'{E}",
    "Ü": r'\"{U}',
    "ß": r"\ss{}",
    "á": r"\'{a}",
    "â": r"\^{a}",
    "ä": r'\"{a}',
    "ç": r"\c{c}",
    "è": r"\`{e}",
    "é": r"\'{e}",
    "í": r"\'{\i}",
    "ï": r'\"{\i}',
    "ñ": r"\~{n}",
    "ó": r"\'{o}",
    "ò": r"\`{o}",
    "ö": r'\"{o}',
    "ø": r"\o{}",
    "ú": r"\'{u}",
    "ü": r'\"{u}',
    "ý": r"\'{y}",
    "ă": r"\u{a}",
    "ć": r"\'{c}",
    "č": r"\v{c}",
    "ė": r"\.{e}",
    "ł": r"\l{}",
    "ś": r"\'{s}",
    "š": r"\v{s}",
    "ū": r"\={u}",
    "ź": r"\'{z}",
}

UNICODE_ASCII_CODE_MAP = {
    "−": "-",
    "–": "-",
    "—": "--",
    "×": "x",
    "·": "*",
    "±": "+/-",
    "∓": "-/+",
    "≈": "~",
    "≃": "~",
    "≡": "==",
    "≠": "!=",
    "≤": "<=",
    "≥": ">=",
    "≪": "<<",
    "≫": ">>",
    "→": "->",
    "←": "<-",
    "↔": "<->",
    "⇒": "=>",
    "⇔": "<=>",
    "∝": "~",
    "∞": "inf",
    "∂": "d",
    "∇": "grad",
    "√": "sqrt",
    "⊕": "(+)",
    "⊗": "(x)",
    "∈": "in",
    "∀": "forall",
    "∑": "sum",
    "∏": "prod",
    "∫": "int",
    "∮": "oint",
    "°": "deg",
    "′": "'",
    "″": "''",
    "ħ": "hbar",
    "⊙": "sun",
    "⊥": "perp",
    "∥": "par",
    "⟨": "<",
    "⟩": ">",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "eps",
    "ϵ": "eps",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "u",
    "ν": "nu",
    "ξ": "xi",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "Γ": "Gamma",
    "Δ": "Delta",
    "Θ": "Theta",
    "Λ": "Lambda",
    "Ξ": "Xi",
    "Π": "Pi",
    "Σ": "Sigma",
    "Υ": "Upsilon",
    "Φ": "Phi",
    "Ψ": "Psi",
    "Ω": "Omega",
    "₀": "_0",
    "₁": "_1",
    "₂": "_2",
    "₃": "_3",
    "₄": "_4",
    "₅": "_5",
    "₆": "_6",
    "₇": "_7",
    "₈": "_8",
    "₉": "_9",
    "⁰": "^0",
    "¹": "^1",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
    "⁵": "^5",
    "⁶": "^6",
    "⁷": "^7",
    "⁸": "^8",
    "⁹": "^9",
    "⁺": "+",
    "⁻": "-",
    "ℓ": "l",
    "ℝ": "R",
    "ℂ": "C",
    "ℤ": "Z",
    "▼": "v",
    "“": '"',
    "”": '"',
    "≲": "<~",
    "☉": "sun",
    "§": "S",
    "Å": "A",
    "É": "E",
    "Ü": "U",
    "ß": "ss",
    "á": "a",
    "â": "a",
    "ä": "a",
    "ç": "c",
    "è": "e",
    "é": "e",
    "í": "i",
    "ï": "i",
    "ñ": "n",
    "ó": "o",
    "ò": "o",
    "ö": "o",
    "ø": "o",
    "ú": "u",
    "ü": "u",
    "ý": "y",
    "ă": "a",
    "ć": "c",
    "č": "c",
    "ė": "e",
    "ł": "l",
    "ś": "s",
    "š": "s",
    "ū": "u",
    "ź": "z",
}


def _escape_latex_text(s: str) -> str:
    """Escape plain-text characters for LaTeX outside math/code tokens."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch in UNICODE_TEXT_MAP:
            out.append(UNICODE_TEXT_MAP[ch])
        elif ch in ("\u0302", "\u0304", "\u0307"):
            accent = {"\u0302": "hat", "\u0304": "bar", "\u0307": "dot"}[ch]
            if out and out[-1].strip():
                prev = out.pop()
                if prev.startswith("$") and prev.endswith("$") and len(prev) >= 2:
                    out.append(rf"$\{accent}{{{prev[1:-1]}}}$")
                else:
                    out.append(rf"$\{accent}{{{prev}}}$")
        elif ord(ch) > 127:
            # Preserve nothing silently broken; skip stray unmapped control/combining codepoints
            continue
        else:
            out.append(ch)
    return "".join(out)


def _escape_code_text(s: str) -> str:
    """Escape inline code strings for \\texttt{...}."""
    s = (
        s.replace("\u0302", "_hat")
        .replace("\u0304", "_bar")
        .replace("\u0307", "_dot")
    )
    out = []
    for ch in s:
        if ch in UNICODE_ASCII_CODE_MAP:
            mapped = UNICODE_ASCII_CODE_MAP[ch]
            for mch in mapped:
                out.append(_escape_latex_text(mch))
        elif ord(ch) > 127:
            continue
        else:
            out.append(_escape_latex_text(ch))
    return "".join(out)


def _clean_math_content(m: str) -> str:
    """Sanitize Unicode characters inside math mode and forbid blank lines in display math."""
    out = []
    for ch in m:
        if ch in UNICODE_MATH_MAP:
            out.append(UNICODE_MATH_MAP[ch])
        elif ch in ("\u0302", "\u0304", "\u0307"):
            accent = {"\u0302": "hat", "\u0304": "bar", "\u0307": "dot"}[ch]
            if out and out[-1].strip():
                prev = out.pop().strip()
                out.append(rf"\{accent}{{{prev}}}")
        elif ord(ch) > 127:
            continue
        else:
            out.append(ch)
    cleaned = "".join(out)
    # Escape text-mode specials and math-only macros inside \text{...}:
    def _fix_text_arg(match: re.Match) -> str:
        inner = match.group(1)
        inner = re.sub(r"\\ast\s*", "*", inner)
        inner = inner.replace("`", "")
        inner = re.sub(r"(?<!\\)%", r"\%", inner)
        inner = re.sub(r"(?<!\\)&", r"\&", inner)
        inner = re.sub(r"(?<!\\)#", r"\#", inner)
        inner = re.sub(r"(?<!\\)_", r"\_", inner)
        inner = re.sub(r"(?<!\\)\$", r"\$", inner)
        return r"\text{" + inner + "}"

    cleaned = re.sub(r"\\text\{([^{}]*)\}", _fix_text_arg, cleaned)
    cleaned = "\n".join(ln for ln in cleaned.splitlines() if ln.strip())
    return cleaned.strip()


def _format_inline(text: str) -> str:
    """Convert inline Markdown (math, code, links, bold, italics) to LaTeX."""
    tokens: dict[str, str] = {}
    counter = 0

    def _stash(latex_str: str) -> str:
        nonlocal counter
        key = f"@@TOK{counter}@@"
        counter += 1
        tokens[key] = latex_str
        return key

    # 1. Protect inline code `...`
    def _repl_code(m: re.Match) -> str:
        code_str = m.group(1)
        return _stash(r"\texttt{" + _escape_code_text(code_str) + "}")

    text = re.sub(r"`([^`]+)`", _repl_code, text)

    # 2. Protect display math $$...$$ inside a line
    def _repl_dmath(m: re.Match) -> str:
        dm_clean = _clean_math_content(m.group(1))
        return _stash(r"\[" + dm_clean + r"\]") if dm_clean else ""

    text = re.sub(r"\$\$(.+?)\$\$", _repl_dmath, text)

    # 3. Protect inline math $...$
    def _repl_imath(m: re.Match) -> str:
        return _stash("$" + _clean_math_content(m.group(1)) + "$")

    text = re.sub(r"(?<!\\)\$([^\$\n]+?)(?<!\\)\$", _repl_imath, text)

    # 4. Handle Markdown images ![alt](path)
    def _repl_img(m: re.Match) -> str:
        alt = _escape_latex_text(m.group(1))
        path = m.group(2).strip()
        if path.startswith("output/"):
            path = "../" + path
        return _stash(
            "\n\\begin{figure}[htbp]\n\\centering\n"
            f"\\includegraphics[width=0.95\\textwidth]{{{path}}}\n"
            f"\\caption{{{alt}}}\n\\end{{figure}}\n"
        )

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _repl_img, text)

    # 5. Handle Markdown links [label](url) -> keep formatted label
    def _repl_link(m: re.Match) -> str:
        label = m.group(1)
        url = m.group(2).strip()
        formatted_label = _format_inline_plain(label, tokens)
        if url.startswith("http://") or url.startswith("https://"):
            safe_url = url.replace("%", r"\%").replace("#", r"\#")
            return _stash(f"\\href{{{safe_url}}}{{{formatted_label}}}")
        return _stash(formatted_label)

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _repl_link, text)

    # 6. Escape plain text outside tokens, preserving **bold** and *italic*
    text = _format_inline_plain(text, tokens)

    # 7. Restore tokens (possibly nested)
    for _ in range(4):
        changed = False
        for k, v in tokens.items():
            if k in text:
                text = text.replace(k, v)
                changed = True
        if not changed:
            break
    return text


def _format_inline_plain(text: str, tokens: dict[str, str]) -> str:
    """Format bold/italics and escape remaining plain text outside @@TOK@@ markers."""
    # Split by @@TOK\d+@@ so we never alter token markers
    parts = re.split(r"(@@TOK\d+@@)", text)
    escaped_parts = []
    for p in parts:
        if p.startswith("@@TOK") and p.endswith("@@"):
            escaped_parts.append(p)
        else:
            escaped_parts.append(_escape_latex_text(p))
    joined = "".join(escaped_parts)

    # Bold **...**
    joined = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", joined)
    # Italic *...*
    joined = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"\\textit{\1}", joined)
    return joined


def _convert_table(table_lines: list[str]) -> str:
    """Convert a Markdown table block into a wrapped LaTeX longtable."""
    rows: list[list[str]] = []
    for line in table_lines:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        # Split on unescaped pipes
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s)]
        rows.append(cells)

    if len(rows) < 2:
        return ""

    header = rows[0]
    n_cols = len(header)
    # Check if row 1 is separator (---, :---, :---:)
    start_idx = 2 if all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in rows[1] if c) else 1
    body_rows = rows[start_idx:]

    # Compute relative column widths based on average text length per column
    col_weights = []
    for c_idx in range(n_cols):
        max_len = len(header[c_idx]) if c_idx < len(header) else 10
        for r in body_rows:
            if c_idx < len(r):
                max_len = max(max_len, min(len(r[c_idx]), 90))
        col_weights.append(max(max_len, 8) ** 0.65)
    total_w = sum(col_weights) if sum(col_weights) > 0 else 1.0
    col_fracs = [max(0.08, w / total_w * 0.94) for w in col_weights]
    scale = 0.94 / sum(col_fracs)
    col_fracs = [f * scale for f in col_fracs]

    col_spec = " ".join(
        f">{{\\raggedright\\arraybackslash}}p{{{frac:.3f}\\textwidth}}" for frac in col_fracs
    )

    out = [
        r"\begingroup\small",
        r"\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}",
        f"\\begin{{longtable}}{{{col_spec}}}",
        r"\toprule",
    ]
    header_cells = [
        r"\textbf{" + _format_inline(header[i] if i < len(header) else "") + "}"
        for i in range(n_cols)
    ]
    out.append(" & ".join(header_cells) + r" \\")
    out.append(r"\midrule")
    out.append(r"\endhead")

    for r in body_rows:
        cells = [
            _format_inline(r[i] if i < len(r) else "")
            for i in range(n_cols)
        ]
        out.append(" & ".join(cells) + r" \\")
        out.append(r"\addlinespace[3pt]")

    out.append(r"\bottomrule")
    out.append(r"\end{longtable}")
    out.append(r"\endgroup")
    return "\n".join(out)


def _convert_mermaid(lines: list[str]) -> str:
    """Convert a Mermaid diagram into a readable LaTeX flowchart summary box."""
    cleaned_lines = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("flowchart ") or s.startswith("graph ") or s == "end":
            continue
        s = s.replace("<br/>", " | ").replace("<br>", " | ")
        cleaned_lines.append("  " + _escape_code_text(s))
    body = "\n".join(cleaned_lines)
    return (
        "\n\\begin{quote}\\small\n"
        "\\noindent\\textbf{[Causal Flowchart / Architecture Diagram]}\n"
        "\\begin{verbatim}\n"
        f"{body}\n"
        "\\end{verbatim}\n"
        "\\end{quote}\n"
    )


def convert_markdown_to_latex(md_text: str) -> str:
    """Convert a complete CUFD Markdown manuscript into a standalone LaTeX document."""
    lines = md_text.lstrip("\ufeff").splitlines()
    title = "Causal Uncertainty-Field Dynamics (CUFD)"
    start_line = 0
    for idx, line in enumerate(lines):
        if line.startswith("# "):
            title = _format_inline(line[2:].strip())
            start_line = idx + 1
            break

    out_blocks: list[str] = []
    i = start_line
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            out_blocks.append("")
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped):
            out_blocks.append(r"\bigskip\noindent\hrulefill\bigskip")
            i += 1
            continue

        # Fenced code block ```...```
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            i += 1
            block_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                block_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if lang == "mermaid":
                out_blocks.append(_convert_mermaid(block_lines))
            else:
                safe_code = "\n".join(
                    "".join(UNICODE_ASCII_CODE_MAP.get(ch, ch if ord(ch) < 128 else "") for ch in bl)
                    for bl in block_lines
                )
                out_blocks.append(
                    "\\begin{verbatim}\n" + safe_code + "\n\\end{verbatim}"
                )
            continue

        # Multi-line display math $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_inner = _clean_math_content(stripped[2:-2].strip())
                if math_inner:
                    out_blocks.append("\\[\n" + math_inner + "\n\\]")
                i += 1
                continue
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                math_inner = _clean_math_content("\n".join(math_lines))
                if math_inner:
                    out_blocks.append("\\[\n" + math_inner + "\n\\]")
                continue

        # Markdown Table
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            out_blocks.append(_convert_table(table_lines))
            continue

        # Blockquote / GitHub Alert (> [!NOTE], > ...)
        if stripped.startswith(">"):
            quote_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q = re.sub(r"^>\s?", "", lines[i].strip())
                q = re.sub(
                    r"^\[!(NOTE|IMPORTANT|TIP|WARNING|CAUTION)\]\s*",
                    r"**[\1]** ",
                    q,
                )
                quote_lines.append(_format_inline(q))
                i += 1
            out_blocks.append(
                "\\begin{quote}\n" + "\n\n".join(ql for ql in quote_lines if ql) + "\n\\end{quote}"
            )
            continue

        # Headings
        if stripped.startswith("#### "):
            out_blocks.append(r"\paragraph{" + _format_inline(stripped[5:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("### "):
            out_blocks.append(r"\subsection{" + _format_inline(stripped[4:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("## "):
            out_blocks.append(r"\section{" + _format_inline(stripped[3:].strip()) + "}")
            i += 1
            continue
        if stripped.startswith("# "):
            out_blocks.append(r"\section*{" + _format_inline(stripped[2:].strip()) + "}")
            i += 1
            continue

        # Lists (-, *, 1.) with support for 2-level nested lists
        list_match = re.match(r"^(\s*)([-*\u2022]|\d+\.)\s+(.*)$", line)
        if list_match:
            list_items: list[tuple[int, str, str]] = []
            while i < n:
                lm = re.match(r"^(\s*)([-*\u2022]|\d+\.)\s+(.*)$", lines[i])
                if lm:
                    indent_len = len(lm.group(1).replace("\t", "    "))
                    env_kind = "enumerate" if lm.group(2).endswith(".") else "itemize"
                    item_text = lm.group(3).strip()
                    i += 1
                    # Continuation lines of the same list item
                    while i < n:
                        nxt = lines[i]
                        nxt_s = nxt.strip()
                        if (
                            not nxt_s
                            or re.match(r"^(\s*)([-*\u2022]|\d+\.)\s+", nxt)
                            or nxt_s.startswith("#")
                            or nxt_s.startswith("|")
                            or nxt_s.startswith("```")
                            or nxt_s.startswith(">")
                            or nxt_s.startswith("---")
                        ):
                            break
                        if nxt_s.startswith("$$"):
                            if nxt_s.endswith("$$") and len(nxt_s) > 4:
                                m_clean = _clean_math_content(nxt_s[2:-2])
                                if m_clean:
                                    item_text += "\n\\[\n" + m_clean + "\n\\]"
                                i += 1
                            else:
                                m_lines = [nxt_s[2:]]
                                i += 1
                                while i < n and not lines[i].strip().endswith("$$"):
                                    m_lines.append(lines[i])
                                    i += 1
                                if i < n:
                                    m_lines.append(lines[i].strip()[:-2])
                                    i += 1
                                m_clean = _clean_math_content("\n".join(m_lines))
                                if m_clean:
                                    item_text += "\n\\[\n" + m_clean + "\n\\]"
                            continue
                        else:
                            item_text += " " + nxt_s
                        i += 1
                    list_items.append((indent_len, env_kind, item_text))
                else:
                    break

            env_stack: list[tuple[int, str]] = [(list_items[0][0], list_items[0][1])]
            out_blocks.append(f"\\begin{{{env_stack[0][1]}}}")
            for indent_len, env_kind, it_txt in list_items:
                while len(env_stack) > 1 and indent_len < env_stack[-1][0]:
                    _, closed_env = env_stack.pop()
                    out_blocks.append("  " * len(env_stack) + f"\\end{{{closed_env}}}")
                if indent_len > env_stack[-1][0]:
                    out_blocks.append("  " * len(env_stack) + f"\\begin{{{env_kind}}}")
                    env_stack.append((indent_len, env_kind))
                elif env_kind != env_stack[-1][1]:
                    _, closed_env = env_stack.pop()
                    out_blocks.append("  " * len(env_stack) + f"\\end{{{closed_env}}}")
                    out_blocks.append("  " * len(env_stack) + f"\\begin{{{env_kind}}}")
                    env_stack.append((indent_len, env_kind))
                # Split out any embedded \[ ... \] blocks
                subparts = re.split(r"(\\\[[\s\S]*?\\\])", it_txt)
                rendered_subparts = [
                    sp if sp.startswith(r"\[") else _format_inline(sp) for sp in subparts
                ]
                out_blocks.append("  " * len(env_stack) + "\\item " + "".join(rendered_subparts))
            while env_stack:
                _, closed_env = env_stack.pop()
                out_blocks.append("  " * len(env_stack) + f"\\end{{{closed_env}}}")
            continue

        # Regular paragraph line
        if (
            line.endswith("  ")
            and i + 1 < n
            and lines[i + 1].strip()
            and not lines[i + 1].strip().startswith(("#", "---", "```", "|", ">"))
        ):
            out_blocks.append(_format_inline(stripped) + r"\\")
        else:
            out_blocks.append(_format_inline(stripped))
        i += 1

    preamble = rf"""% =============================================================================
% Symplectic Phase-Space Field Theory (SPSFT v1.0.0) -- Auto-Generated LaTeX
% Author: Jason Bales (Independent Researcher)
% Repository: https://github.com/jasonbales1/Symplectic-Phase-Space-Field-Theory
% Note: Open Preprint Archival Export; compiles cleanly with pdflatex or xelatex.
% =============================================================================
\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=0.85in]{{geometry}}
\usepackage{{amsmath,amssymb,amsfonts,mathtools,bm}}
\usepackage{{graphicx}}
\usepackage{{booktabs,longtable,array}}
\usepackage{{xcolor}}
\usepackage{{enumitem}}
\usepackage[colorlinks=true,linkcolor=blue!70!black,citecolor=blue!70!black,urlcolor=blue!70!black]{{hyperref}}

\graphicspath{{{{../output/}}{{output/}}}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{0.55em}}
\allowdisplaybreaks

\title{{\textbf{{{title}}}}}
\author{{Jason Bales \\ \small Independent Researcher \\ \small\texttt{{https://github.com/jasonbales1/Symplectic-Phase-Space-Field-Theory}}}}
\date{{November 2026}}

\begin{{document}}
\maketitle
"""

    footer = "\n\\end{document}\n"
    return preamble + "\n".join(out_blocks) + footer


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    latex_dir = root_dir / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    exported = []
    for md_name, tex_name in MANUSCRIPTS:
        md_path = root_dir / md_name
        if not md_path.exists():
            continue
        md_text = md_path.read_text(encoding="utf-8")
        tex_content = convert_markdown_to_latex(md_text)
        tex_path = latex_dir / tex_name
        tex_path.write_text(tex_content, encoding="utf-8", newline="\n")
        exported.append((md_name, tex_path, len(tex_content)))

    print(f"Exported {len(exported)} LaTeX (.tex) manuscripts to {latex_dir}:")
    for md_name, tex_path, n_chars in exported:
        print(f"  - {md_name} -> latex/{tex_path.name} ({n_chars:,} chars)")


if __name__ == "__main__":
    main()
