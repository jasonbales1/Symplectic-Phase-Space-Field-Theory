"""
SPSFT Paper VI (`HiggsSPSFT`) — Internal Custodial SO(5) subset SO(10) Fiber Bundle,
2-Loop Planck Vacuum Stability, Upgraded Coleman-Weinberg + Debye Electroweak Bounce,
Radiative m_sigma(2 v_EW) Splitting, Threshold-Consistent Pati-Salam LLP Recast,
NuFIT 6.0 Inverse Seesaw Closure, and Born-Reciprocal / Kahler-Steiner Quark Closures
(Sections 1-10 + Lean 4 + LaTeX/PDF, Zero Confining Sp(2) Fifth Force, Zero Clamps).
"""

from spsft.paper6.sec1_so5_internal_fiber_bundle import solve_section1_so5_internal_fiber_bundle
from spsft.paper6.sec2_planck_rge_vacuum_stability import (
    singlet_1loop_pole_and_zh_shifts,
    solve_section2_planck_rge_vacuum_stability,
    solve_unified_spin10_patisalam_chain,
    solve_uv_octant_lambda_s_at_mt,
)
from spsft.paper6.sec3_ewpt_cw_debye_bounce_and_ewbg import (
    TwoFieldThermalPotential,
    UpgradedTwoFieldThermalPotential,
    find_viable_msigma_sphaleron_ceiling,
    solve_nucleation_at_msigma,
    solve_section3_ewpt_bounce_and_baryogenesis,
)
from spsft.paper6.sec4_seesaw_bbn_colliders_and_gw import (
    solve_section4_seesaw_bbn_and_colliders,
)
from spsft.paper6.sec5_radiative_so5_msigma_splitting import (
    compute_radiative_so5_msigma,
    solve_section5_radiative_msigma,
)
from spsft.paper6.sec6_coset_cp_and_baryon_continuity import (
    solve_section6_cp_cutoff_and_bl_continuity,
)
from spsft.paper6.sec7_worldline_reciprocity_and_kahler_charm import (
    solve_section7_worldline_and_kahler_charm,
)
from spsft.paper6.sec8_z3_steiner_up_quark_mass import (
    solve_section8_z3_steiner_up_quark,
)
from spsft.paper6.sec9_patisalam_c5_and_llp_recast import (
    solve_section9_patisalam_c5_and_llp_recast,
)
from spsft.paper6.sec10_patisalam_neutrino_oscillation_and_end_to_end_audit import (
    solve_section10_neutrino_and_end_to_end_audit,
)
def build_paper6_manuscript_and_figures() -> dict:
    from spsft.paper6.build_paper6_latex_and_figures import (
        build_paper6_manuscript_and_figures as _build,
    )
    return _build()

__all__ = [
    "TwoFieldThermalPotential",
    "UpgradedTwoFieldThermalPotential",
    "build_paper6_manuscript_and_figures",
    "compute_radiative_so5_msigma",
    "find_viable_msigma_sphaleron_ceiling",
    "singlet_1loop_pole_and_zh_shifts",
    "solve_nucleation_at_msigma",
    "solve_section10_neutrino_and_end_to_end_audit",
    "solve_section1_so5_internal_fiber_bundle",
    "solve_section2_planck_rge_vacuum_stability",
    "solve_section3_ewpt_bounce_and_baryogenesis",
    "solve_section4_seesaw_bbn_and_colliders",
    "solve_section5_radiative_msigma",
    "solve_section6_cp_cutoff_and_bl_continuity",
    "solve_section7_worldline_and_kahler_charm",
    "solve_section8_z3_steiner_up_quark",
    "solve_section9_patisalam_c5_and_llp_recast",
    "solve_unified_spin10_patisalam_chain",
    "solve_uv_octant_lambda_s_at_mt",
]
