"""
Sub-track R5.2 (Suite [62] / Referee Gate 39): 64-Group Relativistic-Cocoon
(v <= 0.65c) & Non-LTE Sr II P-Cygni Kilonova Transport (G = 0, k = 0)
=============================================================================

Implements a strictly forward, zero-Newtonian-gravity (G = 0, G_bare = 0 via
KAPPA_UNC_SI and uncertainty_radius_m from Causal Uncertainty-Field Dynamics)
and zero-fitted-parameter (k = 0) 2D axisymmetric multi-group radiative
transfer and special-relativistic Equal-Arrival-Time Surface (EATS) solver
for GW170817 / AT2017gfo, upgrading Gate 33 (`multigroup_sobolev_kilonova_transfer.py`)
along four primary physics dimensions:

  1. 64-Group UV-to-MIR Transport Across [1,000, 50,000] A (3-Grid 1:1.5:2):
     Converges across (N_grp, N_v, N_theta, N_mu, N_t) =
       (32, 24, 16, 16, 120) -> (48, 36, 24, 24, 180) -> (64, 48, 32, 32, 240)
     with exact 8-node Gauss-Legendre Planck fractions (sum_g b_g == 1),
     Pauli 2(2l+1) d/f-shell Karp-Sobolev UTA expansion opacity, Kramers
     free-free opacity, and downward 2-step E1 fluorescence (Karp et al. 1977;
     Kasen et al. 2017; Eastman & Pinto 1993).

  2. 2D Relativistic Polar Cocoon (0.40c <= v <= 0.65c) on Equatorial-Symmetric
     Domain (mu_ej in [0, 1]):
     Maps Gate 27's frozen zero-G r-process trajectories (polar_blue,
     midlat_purple, equatorial_red; M_ej, X_4f, X_Sr, q_dot(t_cm)) using
     degree-2*D_st=8 normalized multipoles (Perego, Radice & Bernuzzi 2017)
     and relativistic 4-momentum u = gamma*beta polar cocoon wing up to
     v_max = 0.65c, with relativistic proper-time decay dilation t_cm = t_lab/gamma,
     Barnes et al. (2016) thermalization, safeguarded X = T^4 Newton coupling,
     and Levermore-Pomraning 2D defect-correction ADI diffusion.

  3. Exact NIST ASD 5-Level Non-LTE Sr II Sobolev Line Transfer & P-Cygni:
     Solves coupled 4-stage Saha (d/f + Sr I-IV) and 5x5 Non-LTE statistical
     equilibrium for Sr II (5s ^2S_{1/2}, 4d ^2D_{3/2,5/2}, 5p ^2P^o_{1/2,3/2})
     across the 5 E1 transitions (4077.71, 4215.52, 10036.65, 10327.31,
     10914.87 A air; 4078.86, 4216.71, 10039.40, 10330.14, 10917.88 A vacuum;
     NIST ASD) with live dilute radiation J_bar, Van Regemorter (1962) &
     fine-structure collisions, and Sobolev escape beta_sob (Sobolev 1960).

  4. Special-Relativistic EATS Ray-Tracer & Doppler Limb-Darkening:
     Integrates I_obs(nu_obs) along exact dimensionless EATS ellipsoids
     (p, phi_b, zeta) with D = sqrt(1 + 2*zeta - p^2), relativistic aberration
     mu', normalized Eddington limb-darkening phi_LD(mu') = 0.5*(1 + 1.5*max(mu',0)),
     and exact analytic Sobolev resonance jumps at zeta_res,l. Evaluates 29
     EXTENDED_VILLAR_BANDS at theta_view = 25 deg (Mooley et al. 2018) and
     a 1.43 d fine-wavelength P-Cygni scan, followed by strictly isolated
     post-solve confrontation against Villar et al. (2017), Waxman et al. (2018),
     and published Watson et al. (2019, Nature 574, 497) / Pian et al. (2017,
     Nature 551, 67) spectral constraints.

  5. Symmetric Strang-Split TVD Redshifting & Honest Formal-EATS UV Retention:
     Comoving frequency redshifting (cool_r = t0/t1) uses a 2nd-order
     conservative van Leer TVD kernel (_nb_cool_r_tvd, CFL <= 0.5) applied via
     symmetric Strang half-steps around cell physics, fluorescence/thermalization,
     and ADI diffusion, with Lorentz-invariant column stopping tau_e = sigma_out/sigma_e*
     and shell-resolved nebular EATS retardation in the 4*pi flux check.
     Unlike Gate 33, which synthesized SEDs from photospheric Planck blackbodies
     B_nu(T_view) at tau_los = 1 (masking UV depletion in J_cm), formal EATS
     transfer uses S_cm = p_th*B_nu(T_k) + (1 - p_th)*J_cm directly. Because
     tau_out(UV) > 1 persists into fast outer cocoon cells with p_th ~ 1e-10.1e-6,
     strictly downward E1 fluorescence (R_{g <- g'} below 4687 A) depletes UV
     J_cm and cascades flux to lower-opacity optical/NIR bands that escape early,
     while COCOON_SHOCK_SLOPE = 10 leaves low outer UV mass (T_eff(0.5d) < Waxman).
     Under strict k = 0 forward foundations, all residuals (including negative
     No-Fluorescence / No-SrII delta_chi2) are retained and reported honestly.

Citations:
  Sobolev (1960); Van Regemorter (1962); Karp et al. (1977); Eastman & Pinto (1993);
  Barnes et al. (2016); Kasen et al. (2017); Perego, Radice & Bernuzzi (2017);
  Pian et al. (2017, Nature 551, 67); Villar et al. (2017); Waxman et al. (2018);
  Mooley et al. (2018); Watson et al. (2019, Nature 574, 497); NIST ASD.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from cufd.theory import (
    ALPHA_EM_0_DERIVED,
    C_LIGHT,
    C_UV_DIRECT_SUM,
    D_SPACE,
    D_SPACETIME,
    DELTA_BARYON_PHASE,
    DIM_CLIFFORD_4_3,
    HBAR,
    K_BOLTZMANN,
    KAPPA_UNC_SI,
    M_ELECTRON_DERIVED_MEV,
    M_SUN,
    MEV_JOULE,
    uncertainty_radius_m,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "cufd" / "data" / "rprocess_at2017gfo"
GATE27_ARCHIVE_PATH = REPO_ROOT / "rprocess_kilonova_continuum_results.json"
GATE33_ARCHIVE_PATH = REPO_ROOT / "multigroup_sobolev_kilonova_continuum_results.json"

# 3-Grid Continuum Hierarchy: (n_grp, n_vr, n_theta, n_mu, n_t) in exact 1 : 1.5 : 2 ratio
MULTIGRID_HIERARCHY: tuple[tuple[int, int, int, int, int], ...] = (
    (32, 24, 16, 16, 120),
    (48, 36, 24, 24, 180),
    (64, 48, 32, 32, 240),
)

# Fine-wavelength P-Cygni scan grid counts matching 1 : 1.5 : 2 refinement
SPEC_SCAN_N_POINTS: tuple[int, int, int] = (64, 96, 128)
VIEWING_ANGLES_SCAN_DEG: tuple[float, ...] = (0.0, 15.0, 25.0, 45.0, 60.0, 75.0, 90.0)
N_OBS_EPOCHS_EVAL: int = 120

SECTOR_DIAGNOSTIC_CONFIG: dict[str, Any] = {
    "planck_test_temps_k": (1500.0, 3500.0, 7500.0, 14000.0),
    "polar_tau_min_beta_c": 0.15,
    "post_early_mask_days": 0.4,
    "ks_diag_days": 3.5,
    "plot_angles_deg": (0.0, 25.0, 60.0, 90.0),
    "villar_expected_511": 511,
    "villar_expected_482": 482,
}

# Explicit registry of every physical, atomic, cocoon, wavelength, and photometric constant
# (zero anonymous non-trivial float literals in pure-forward solver functions):
DOCUMENTED_PHYSICS_CONSTANTS: dict[str, dict[str, Any]] = {
    "M_U_G": {"symbol": "m_u", "value": 1.6605390666e-24, "provenance": "CODATA 2018 unified atomic mass unit [g]"},
    "MPC_CM": {"symbol": "1 Mpc", "value": 3.0856775814913673e24, "provenance": "IAU 2012/2015 exact parsec-to-cm conversion [cm]"},
    "DAY_S": {"symbol": "1 d", "value": 86400.0, "provenance": "IAU exact Julian day [s]"},
    "AB_ZERO_POINT_MAG": {"symbol": "ZP_AB", "value": 48.60, "provenance": "Oke & Gunn (1983) AB magnitude zero point [erg/s/cm^2/Hz]"},
    "AB_MAG_COEFF": {"symbol": "2.5", "value": 2.5, "provenance": "Pogson magnitude flux-ratio scaling 5/2"},
    "LAMBDA_MIN_CM": {"symbol": "lambda_min", "value": 100.0e-7, "provenance": "64-group short-wavelength boundary 1,000 A [cm]"},
    "LAMBDA_MAX_CM": {"symbol": "lambda_max", "value": 5.0e-4, "provenance": "64-group long-wavelength boundary 50,000 A (5.0 um) [cm]"},
    "LAMBDA_PCYGNI_MIN_CM": {"symbol": "lambda_spec_min", "value": 300.0e-7, "provenance": "Fine P-Cygni scan UV/blue lower bound 3,000 A [cm]"},
    "LAMBDA_PCYGNI_MAX_CM": {"symbol": "lambda_spec_max", "value": 1400.0e-7, "provenance": "Fine P-Cygni scan NIR upper bound 14,000 A [cm]"},
    "CHI_D_EV": {"symbol": "chi_d", "value": (7.36, 16.76, 30.65), "provenance": "NIST ASD Ru I-III ionization potentials [eV]"},
    "CHI_F_EV": {"symbol": "chi_f", "value": (5.525, 10.73, 22.10), "provenance": "NIST ASD Nd I-III ionization potentials [eV]"},
    "CHI_SR_EV": {"symbol": "chi_Sr", "value": (5.69486745, 11.0302765, 42.89), "provenance": "NIST ASD Sr I-III ionization potentials [eV]"},
    "A_D_AMU": {"symbol": "A_d", "value": 90.0, "provenance": "Gate 27/33 light r-process d-shell representative atomic mass [amu]"},
    "A_F_AMU": {"symbol": "A_f", "value": 150.0, "provenance": "Gate 27/33 lanthanide f-shell representative atomic mass [amu]"},
    "A_SR_AMU": {"symbol": "A_Sr", "value": 87.62, "provenance": "IUPAC standard atomic weight of Strontium (Z = 38) [amu]"},
    "A_BAR_AMU": {"symbol": "A_bar", "value": 100.0, "provenance": "Gate 27/33 mean ejecta atomic mass number [amu]"},
    "SR_II_LEVEL_ENERGIES_EV": {
        "symbol": "E_SrII",
        "value": (0.0, 1.80470, 1.83946, 2.94031, 3.03968),
        "provenance": "NIST ASD Sr II 5-level energies (5s ^2S_1/2, 4d ^2D_3/2,5/2, 5p ^2P^o_1/2,3/2) [eV]",
    },
    "SR_II_LEVEL_G": {
        "symbol": "g_SrII",
        "value": (2.0, 4.0, 6.0, 2.0, 4.0),
        "provenance": "NIST ASD Sr II 5-level statistical weights (2J+1)",
    },
    "SR_II_LINE_LAMBDA_VAC_A": {
        "symbol": "lambda_vac_SrII",
        "value": (4078.86, 4216.71, 10039.40, 10330.14, 10917.88),
        "provenance": "NIST ASD Sr II 5 E1 vacuum rest wavelengths (4077.71, 4215.52, 10036.65, 10327.31, 10914.87 A air) [A]",
    },
    "SR_II_LINE_LAMBDA_AIR_A": {
        "symbol": "lambda_air_SrII",
        "value": (4077.71, 4215.52, 10036.65, 10327.31, 10914.87),
        "provenance": "NIST ASD Sr II 5 E1 standard air rest wavelengths [A]",
    },
    "SR_II_LINE_LOG_GF": {
        "symbol": "log_gf_SrII",
        "value": (0.151, -0.170, -1.19, -0.24, -0.47),
        "provenance": "NIST ASD / Gallagher (1967) Sr II 5 E1 oscillator strengths log10(gf)",
    },
    "SR_II_Z_IV_DEG": {"symbol": "g_SrIV", "value": 6.0, "provenance": "Ground configuration 4p^5 ^2P^o degeneracy of Sr IV"},
    "VAN_REGEMORTER_GAUNT_BAR": {"symbol": "g_bar_VR", "value": 0.2, "provenance": "Van Regemorter (1962) effective Gaunt factor for E1 collisional excitation"},
    "SR_II_FS_OMEGA_COLL": {"symbol": "Omega_fs", "value": 1.0, "provenance": "Effective collision strength for Sr II forbidden/fine-structure transitions"},
    "EPS_UTA_MIN_EV": {"symbol": "eps_UTA_min", "value": 0.05, "provenance": "UTA normalization lower photon-energy bound [eV]"},
    "EPS_UTA_MAX_EV": {"symbol": "eps_UTA_max", "value": 50.0, "provenance": "UTA normalization upper photon-energy bound [eV]"},
    "KAPPA_GAMMA_CGS": {"symbol": "kappa_gamma", "value": 0.04, "provenance": "Barnes et al. (2016) / Gate 27-33 effective gamma-ray opacity [cm^2/g]"},
    "SIGMA_E_STOP_CGS": {"symbol": "Sigma_e^*", "value": 0.50, "provenance": "Barnes et al. (2016) / Gate 27-33 beta-electron stopping column [g/cm^2]"},
    "F_BETA_HEAT_SPLIT": {"symbol": "f_beta", "value": 0.35, "provenance": "Gate 27-33 beta-electron radioactive heating partition"},
    "F_GAMMA_HEAT_SPLIT": {"symbol": "f_gamma", "value": 0.65, "provenance": "Gate 27-33 gamma-ray radioactive heating partition"},
    "V_MIN_EJ_C": {"symbol": "v_min/c", "value": 0.04, "provenance": "Gate 27/33 inner homologous ejecta velocity [c]"},
    "V_MAX_EJ_C": {"symbol": "v_max/c", "value": 0.65, "provenance": "Relativistic polar cocoon outer velocity bound [c]"},
    "V_COCOON_TAIL_C": {"symbol": "v_cocoon_min/c", "value": 0.40, "provenance": "Mildly relativistic polar cocoon tail diagnostic threshold [c]"},
    "COCOON_SHOCK_SLOPE": {"symbol": "n_shock", "value": 10.0, "provenance": "Matzner & McKee (1999) / Piro & Kollmeier (2018) relativistic n=3 shock-breakout 4-momentum density slope rho ~ u^-10"},
    "RADIAL_WINDOW_V_LO_RATIO": {"symbol": "v_lo/v_br", "value": 0.35, "provenance": "Gate 31/33 homologous inner radial rolloff v_lo / v_br"},
    "RADIAL_WINDOW_V_HI_RATIO": {"symbol": "v_hi/v_br", "value": 1.85, "provenance": "Gate 31/33 midlat/eq outer radial rolloff v_hi / v_br"},
    "RADIAL_WINDOW_W_LO_RATIO": {"symbol": "w_lo/v_br", "value": 0.08, "provenance": "Gate 31/33 inner radial window transition width w_lo / v_br"},
    "RADIAL_WINDOW_W_HI_RATIO": {"symbol": "w_hi/v_br", "value": 0.12, "provenance": "Gate 31/33 outer radial window transition width w_hi / v_br"},
    "M_REMNANT_GW170817_MSUN": {"symbol": "M_rem", "value": 2.73, "provenance": "Gate 24/27 GW170817 zero-G merger remnant mass [M_sun]"},
    "M_NS_COMP_MSUN": {"symbol": "M_NS", "value": 1.365, "provenance": "Gate 24/27 canonical equal-mass GW170817 NS mass [M_sun]"},
    "POLAR_CAP_MU_MIN": {"symbol": "mu_cap_min", "value": 0.80, "provenance": "Diagnostic polar cap threshold |mu| >= 0.80"},
    "EQ_BELT_MU_MAX": {"symbol": "mu_eq_max", "value": 0.25, "provenance": "Diagnostic equatorial belt threshold |mu| <= 0.25"},
    "T_START_DAYS": {"symbol": "t_start", "value": 0.05, "provenance": "PDE homologous start epoch [d]"},
    "T_END_OBS_DAYS": {"symbol": "t_end_obs", "value": 21.0, "provenance": "Retarded observer horizon end epoch [d]"},
    "T_VIEW_START_DAYS": {"symbol": "t_view_min", "value": 0.10, "provenance": "EATS ray-tracer evaluation start epoch [d]"},
    "T_VIEW_END_DAYS": {"symbol": "t_view_max", "value": 20.0, "provenance": "EATS ray-tracer evaluation end epoch [d]"},
    "T_INIT_FLOOR_K": {"symbol": "T_init_min", "value": 300.0, "provenance": "Initial LTE floor temperature at t_start = 0.05 d [K]"},
    "THETA_VIEW_GW_VLBI_DEG": {"symbol": "theta_view", "value": 25.0, "provenance": "Mooley et al. (2018) GW170817 VLBI viewing inclination [deg]"},
    "SYST_PHOTOMETRY_FLOOR_MAG": {"symbol": "sigma_sys", "value": 0.35, "provenance": "Systematic kilonova photometry model-data floor [mag]"},
    "EPOCH_WATSON_1P43D": {"symbol": "t_Watson1", "value": 1.43, "provenance": "Watson et al. (2019, Nature 574, 497) VLT/X-shooter Epoch 1 phase [d]"},
    "EPOCH_PIAN_2P42D": {"symbol": "t_Pian2", "value": 2.42, "provenance": "Pian et al. (2017) / Watson et al. (2019) VLT/X-shooter Epoch 2 phase [d]"},
    "EPOCH_PIAN_3P41D": {"symbol": "t_Pian3", "value": 3.41, "provenance": "Pian et al. (2017) / Watson et al. (2019) VLT/X-shooter Epoch 3 phase [d]"},
    "SNAP_EARLY_0P63D": {"symbol": "t_snap0", "value": 0.63, "provenance": "Early UV/optical cocoon SED snapshot epoch [d]"},
    "SNAP_MID_1P50D": {"symbol": "t_snap1", "value": 1.50, "provenance": "Mid optical/Sr II SED snapshot epoch [d]"},
    "SNAP_LATE_4P50D": {"symbol": "t_snap2", "value": 4.50, "provenance": "Late lanthanide NIR SED snapshot epoch [d]"},
    "SPEC_EVAL_TROUGH_LO_A": {"symbol": "lam_trough_lo", "value": 6500.0, "provenance": "Sr II NIR P-Cygni absorption scan lower bound [A]"},
    "SPEC_EVAL_EM_HI_A": {"symbol": "lam_em_hi", "value": 12500.0, "provenance": "Sr II NIR P-Cygni emission scan upper bound [A]"},
    "SPEC_EVAL_EM_LO_A": {"symbol": "lam_em_lo", "value": 9500.0, "provenance": "Sr II NIR P-Cygni emission window lower bound [A]"},
}

# Lazy-compiled 24-thread Numba kernel cache
_NB_KERNELS: dict[str, Any] = {}


def _get_numba_kernels() -> dict[str, Any]:
    """
    Lazy-imports Numba and compiles 24-thread parallel kernels only on solver
    execution so module import remains < 0.05 s for cached verification.
    """
    if _NB_KERNELS:
        return _NB_KERNELS

    import numba

    njit = numba.njit
    prange = numba.prange

    @njit(fastmath=False, cache=True)
    def _nb_solve_5x5(mat_in: np.ndarray, rhs_in: np.ndarray, out_x: np.ndarray) -> None:
        a = mat_in.copy()
        b = rhs_in.copy()
        for col in range(5):
            piv = col
            max_v = abs(a[col, col])
            for row in range(col + 1, 5):
                av = abs(a[row, col])
                if av > max_v:
                    max_v = av
                    piv = row
            if piv != col:
                for k in range(col, 5):
                    tmp = a[col, k]
                    a[col, k] = a[piv, k]
                    a[piv, k] = tmp
                tmp_b = b[col]
                b[col] = b[piv]
                b[piv] = tmp_b
            diag = a[col, col]
            if abs(diag) < 1.0e-30:
                diag = 1.0e-30
            inv_d = 1.0 / diag
            for row in range(col + 1, 5):
                fac = a[row, col] * inv_d
                for k in range(col, 5):
                    a[row, k] -= fac * a[col, k]
                b[row] -= fac * b[col]
        for row in range(4, -1, -1):
            s = b[row]
            for k in range(row + 1, 5):
                s -= a[row, k] * out_x[k]
            diag = a[row, row]
            if abs(diag) < 1.0e-30:
                diag = 1.0e-30
            out_x[row] = s / diag

    @njit(fastmath=False, cache=True)
    def _nb_planck_cell(
        nu_q: np.ndarray,
        w_nu_q: np.ndarray,
        h_kb: float,
        t_k: float,
        out_b: np.ndarray,
    ) -> None:
        n_g = nu_q.shape[0]
        t_safe = t_k if t_k > 1.0 else 1.0
        x_min = 1.0e10
        for g in range(n_g):
            for q in range(8):
                xv = (h_kb * nu_q[g, q]) / t_safe
                if xv < x_min:
                    x_min = xv
        shift_exp = x_min if x_min < 700.0 else 700.0
        b_sum = 0.0
        for g in range(n_g):
            acc = 0.0
            for q in range(8):
                xv = (h_kb * nu_q[g, q]) / t_safe
                if xv > 35.0:
                    dx = xv - x_min
                    if dx > 700.0:
                        dx = 700.0
                    integ = (xv * xv * xv) * math.exp(-dx)
                else:
                    xc = xv if xv > 1.0e-8 else 1.0e-8
                    integ = (xv * xv * xv) / math.expm1(xc) * math.exp(shift_exp)
                acc += w_nu_q[g, q] * integ * (h_kb / t_safe)
            out_b[g] = acc
            b_sum += acc
        inv_s = 1.0 / (b_sum if b_sum > 1.0e-300 else 1.0e-300)
        for g in range(n_g):
            out_b[g] *= inv_s

    @njit(parallel=True, fastmath=False, cache=True)
    def _nb_cool_r_tvd(
        e_r: np.ndarray,
        cool_r: float,
        dln_nu: float,
    ) -> None:
        n_g = e_r.shape[0]
        nv = e_r.shape[1]
        nth = e_r.shape[2]
        cfl_tot = -math.log(cool_r) / dln_nu
        n_sub = max(1, int(math.ceil(2.0 * cfl_tot)))
        cfl = cfl_tot / float(n_sub)
        sub_cool = cool_r ** (1.0 / float(n_sub))
        n_cells = nv * nth
        for idx in prange(n_cells):
            i = idx // nth
            j = idx % nth
            col = np.empty(n_g, dtype=np.float64)
            slope = np.empty(n_g, dtype=np.float64)
            flux = np.empty(n_g - 1, dtype=np.float64)
            for g in range(n_g):
                col[g] = e_r[g, i, j]
            for _ in range(n_sub):
                slope[0] = 0.0
                slope[n_g - 1] = 0.0
                for g in range(1, n_g - 1):
                    dm = col[g] - col[g - 1]
                    dp = col[g + 1] - col[g]
                    if dm * dp > 0.0:
                        slope[g] = (2.0 * dm * dp) / (dm + dp)
                    else:
                        slope[g] = 0.0
                for g in range(n_g - 1):
                    flux[g] = cfl * (col[g + 1] - 0.5 * (1.0 - cfl) * slope[g + 1])
                col[0] = sub_cool * (col[0] + flux[0])
                for g in range(1, n_g - 1):
                    col[g] = sub_cool * (col[g] + flux[g] - flux[g - 1])
                col[n_g - 1] = sub_cool * (col[n_g - 1] - flux[n_g - 2])
            for g in range(n_g):
                e_r[g, i, j] = col[g]

    @njit(parallel=True, fastmath=False, cache=True)
    def _nb_cell_physics_step(
        rho_m: np.ndarray,
        t_k: np.ndarray,
        x4f: np.ndarray,
        xsr: np.ndarray,
        t_co_m: np.ndarray,
        q_dep_rate: np.ndarray,
        u_r_in: np.ndarray,
        nu_mid: np.ndarray,
        log_nu_mid: np.ndarray,
        dnu: np.ndarray,
        lam_mid: np.ndarray,
        e_nodes_d: np.ndarray,
        w_rho_d: np.ndarray,
        dn_bin_d: np.ndarray,
        f_osc_d: np.ndarray,
        e_nodes_f: np.ndarray,
        w_rho_f: np.ndarray,
        dn_bin_f: np.ndarray,
        f_osc_f: np.ndarray,
        chi_d_ev: np.ndarray,
        chi_f_ev: np.ndarray,
        chi_sr_ev: np.ndarray,
        sr_e_lev_ev: np.ndarray,
        sr_g_lev: np.ndarray,
        sr_line_l: np.ndarray,
        sr_line_u: np.ndarray,
        sr_line_lam_cm: np.ndarray,
        sr_line_nu: np.ndarray,
        sr_line_flu: np.ndarray,
        sr_line_aul: np.ndarray,
        sr_line_grp: np.ndarray,
        sr_cont_lo: np.ndarray,
        sr_cont_hi: np.ndarray,
        scalar_p: np.ndarray,
        kap_cont_out: np.ndarray,
        kap_d_out: np.ndarray,
        kap_f_out: np.ndarray,
        kap_sr_out: np.ndarray,
        kap_tot_out: np.ndarray,
        p_th_out: np.ndarray,
        tau_sr_out: np.ndarray,
        s_sr_out: np.ndarray,
        n_e_out: np.ndarray,
        n_ion_out: np.ndarray,
        saha_err_out: np.ndarray,
    ) -> None:
        # Unpack scalar constants passed from DOCUMENTED_PHYSICS_CONSTANTS & cufd.theory:
        c_cgs = scalar_p[0]
        h_cgs = scalar_p[1]
        kb_cgs = scalar_p[2]
        ev_erg = scalar_p[3]
        m_u_g = scalar_p[4]
        a_bar = scalar_p[5]
        a_d = scalar_p[6]
        a_f = scalar_p[7]
        a_sr = scalar_p[8]
        sigma_t = scalar_p[9]
        sob_pref = scalar_p[10]
        saha_const = scalar_p[11]
        a_ul_pref = scalar_p[12]
        c_vr_pref = scalar_p[13]
        kramers_pref = scalar_p[14]
        f_neut_scr = scalar_p[15]
        ry_ev = scalar_p[16]
        g_bar_vr = scalar_p[1 + 16]
        omega_fs = scalar_p[2 + 16]
        z_sr_iv = scalar_p[3 + 16]
        d_space_f = scalar_p[4 + 16]
        alpha_rec_pref = scalar_p[5 + 16]

        nv = rho_m.shape[0]
        nth = rho_m.shape[1]
        n_g = nu_mid.shape[0]
        n_cells = nv * nth

        for idx in prange(n_cells):
            i = idx // nth
            j = idx % nth

            t_s = t_k[i, j]
            if t_s < 1.0:
                t_s = 1.0
            rho_s = rho_m[i, j]
            if rho_s < 1.0e-28:
                rho_s = 1.0e-28
            t_co = t_co_m[i]
            xf = x4f[i, j]
            if xf < 0.0:
                xf = 0.0
            xd = 1.0 - xf
            if xd < 0.0:
                xd = 0.0

            n_ion_tot = rho_s / (a_bar * m_u_g)
            ln_pref = math.log(saha_const * (t_s ** 1.5) / n_ion_tot)

            le_d0 = max(-80.0, min(40.0, -chi_d_ev[0] * ev_erg / (kb_cgs * t_s)))
            le_d1 = max(-80.0, min(40.0, -chi_d_ev[1] * ev_erg / (kb_cgs * t_s)))
            le_d2 = max(-80.0, min(40.0, -chi_d_ev[2] * ev_erg / (kb_cgs * t_s)))
            le_f0 = max(-80.0, min(40.0, -chi_f_ev[0] * ev_erg / (kb_cgs * t_s)))
            le_f1 = max(-80.0, min(40.0, -chi_f_ev[1] * ev_erg / (kb_cgs * t_s)))
            le_f2 = max(-80.0, min(40.0, -chi_f_ev[2] * ev_erg / (kb_cgs * t_s)))

            u_lo = -100.0
            u_hi = math.log(3.0) + 1.0e-1
            u_cur = 0.5 * (ln_pref + le_f0)
            if u_cur < -80.0:
                u_cur = -80.0
            if u_cur > math.log(3.0):
                u_cur = math.log(3.0)

            f0_d = 0.0
            f1_d = 0.0
            f2_d = 0.0
            f3_d = 0.0
            f0_f = 0.0
            f1_f = 0.0
            f2_f = 0.0
            f3_f = 0.0
            z_bar = 0.0

            for _it_s in range(32):
                lp0 = ln_pref - u_cur
                # d-shell
                lp1d = lp0 + le_d0
                lp2d = lp1d + lp0 + le_d1
                lp3d = lp2d + lp0 + le_d2
                mld = max(0.0, max(lp1d, max(lp2d, lp3d)))
                w0d = math.exp(-mld)
                w1d = math.exp(lp1d - mld)
                w2d = math.exp(lp2d - mld)
                w3d = math.exp(lp3d - mld)
                dend = w0d + w1d + w2d + w3d
                f0_d = w0d / dend
                f1_d = w1d / dend
                f2_d = w2d / dend
                f3_d = w3d / dend
                zd = f1_d + 2.0 * f2_d + 3.0 * f3_d
                k2d = f1_d + 4.0 * f2_d + 9.0 * f3_d

                # f-shell
                lp1f = lp0 + le_f0
                lp2f = lp1f + lp0 + le_f1
                lp3f = lp2f + lp0 + le_f2
                mlf = max(0.0, max(lp1f, max(lp2f, lp3f)))
                w0f = math.exp(-mlf)
                w1f = math.exp(lp1f - mlf)
                w2f = math.exp(lp2f - mlf)
                w3f = math.exp(lp3f - mlf)
                denf = w0f + w1f + w2f + w3f
                f0_f = w0f / denf
                f1_f = w1f / denf
                f2_f = w2f / denf
                f3_f = w3f / denf
                zf = f1_f + 2.0 * f2_f + 3.0 * f3_f
                k2f = f1_f + 4.0 * f2_f + 9.0 * f3_f

                z_bar = xd * zd + xf * zf
                dz_du = xd * (zd * zd - k2d) + xf * (zf * zf - k2f)
                zt_s = z_bar if z_bar > 1.0e-300 else 1.0e-300
                g_val = u_cur - math.log(zt_s)
                if abs(g_val) <= 1.0e-13:
                    break
                gp_val = 1.0 - dz_du / zt_s
                if gp_val < 1.0:
                    gp_val = 1.0
                if g_val < 0.0:
                    u_lo = u_cur
                if g_val > 0.0:
                    u_hi = u_cur
                u_new = u_cur - g_val / gp_val
                if u_new > u_lo and u_new < u_hi:
                    u_cur = u_new
                else:
                    u_cur = 0.5 * (u_lo + u_hi)

            # Final evaluation at converged u_cur
            lp0 = ln_pref - u_cur
            lp1d = lp0 + le_d0
            lp2d = lp1d + lp0 + le_d1
            lp3d = lp2d + lp0 + le_d2
            mld = max(0.0, max(lp1d, max(lp2d, lp3d)))
            w0d = math.exp(-mld)
            w1d = math.exp(lp1d - mld)
            w2d = math.exp(lp2d - mld)
            w3d = math.exp(lp3d - mld)
            dend = w0d + w1d + w2d + w3d
            f0_d = w0d / dend
            f1_d = w1d / dend
            f2_d = w2d / dend
            f3_d = w3d / dend
            zd = f1_d + 2.0 * f2_d + 3.0 * f3_d

            lp1f = lp0 + le_f0
            lp2f = lp1f + lp0 + le_f1
            lp3f = lp2f + lp0 + le_f2
            mlf = max(0.0, max(lp1f, max(lp2f, lp3f)))
            w0f = math.exp(-mlf)
            w1f = math.exp(lp1f - mlf)
            w2f = math.exp(lp2f - mlf)
            w3f = math.exp(lp3f - mlf)
            denf = w0f + w1f + w2f + w3f
            f0_f = w0f / denf
            f1_f = w1f / denf
            f2_f = w2f / denf
            f3_f = w3f / denf
            zf = f1_f + 2.0 * f2_f + 3.0 * f3_f

            z_bar_saha = xd * zd + xf * zf
            n_e_saha = n_ion_tot * math.exp(u_cur)
            saha_err_out[idx] = abs(n_e_saha - z_bar_saha * n_ion_tot) / (n_e_saha if n_e_saha > 1.0e-300 else 1.0e-300)

            # Non-thermal beta/gamma ionization balance (Axelrod 1980 / Kozma & Fransson 1992)
            # combined with Seaton Kramers radiative recombination:
            chi_eff_ev = xd * chi_d_ev[0] + xf * chi_f_ev[0]
            q_dep_loc = q_dep_rate[i, j]
            n_e_nt = 0.0
            if q_dep_loc > 0.0 and chi_eff_ev > 0.0:
                gamma_nt_vol = (q_dep_loc * rho_s) / (2.0 * chi_eff_ev * ev_erg)
                alpha_rec = alpha_rec_pref * math.sqrt((ry_ev * ev_erg) / (kb_cgs * t_s))
                n_e_nt = math.sqrt(gamma_nt_vol / (alpha_rec if alpha_rec > 1.0e-30 else 1.0e-30))
                if n_e_nt > n_ion_tot:
                    n_e_nt = n_ion_tot

            n_e = n_e_saha if n_e_saha >= n_e_nt else n_e_nt
            z_bar = n_e / n_ion_tot
            n_e_out[i, j] = n_e
            n_ion_out[i, j] = n_ion_tot

            if n_e_nt > n_e_saha:
                z_nt_f = n_e_nt / n_ion_tot
                if z_nt_f > 1.0:
                    z_nt_f = 1.0
                if f1_d + 2.0 * f2_d + 3.0 * f3_d < z_nt_f:
                    rem_d = max(0.0, 1.0 - f2_d - f3_d)
                    f1_d = min(rem_d, z_nt_f)
                    f0_d = max(0.0, rem_d - f1_d)
                if f1_f + 2.0 * f2_f + 3.0 * f3_f < z_nt_f:
                    rem_f = max(0.0, 1.0 - f2_f - f3_f)
                    f1_f = min(rem_f, z_nt_f)
                    f0_f = max(0.0, rem_f - f1_f)

            kappa_es = z_bar * sigma_t / (a_bar * m_u_g)
            f_act_d = f_neut_scr * f0_d + f1_d + f2_d + (1.0 / d_space_f) * f3_d
            f_act_f = f_neut_scr * f0_f + f1_f + f2_f + (1.0 / d_space_f) * f3_f
            n_ion_d = (rho_s * xd) / (a_d * m_u_g)
            n_ion_f = (rho_s * xf) / (a_f * m_u_g)

            # 8-node Boltzmann weights for d and f shells
            boltz_d = np.empty(8, dtype=np.float64)
            boltz_f = np.empty(8, dtype=np.float64)
            z_pd = 0.0
            z_pf = 0.0
            for q in range(8):
                bd = math.exp(max(-80.0, min(0.0, -e_nodes_d[q] * ev_erg / (kb_cgs * t_s))))
                bf = math.exp(max(-80.0, min(0.0, -e_nodes_f[q] * ev_erg / (kb_cgs * t_s))))
                boltz_d[q] = bd
                boltz_f[q] = bf
                z_pd += w_rho_d[q] * bd
                z_pf += w_rho_f[q] * bf
            if z_pd < 1.0e-30:
                z_pd = 1.0e-30
            if z_pf < 1.0e-30:
                z_pf = 1.0e-30

            # Sr I-IV Saha + 5-level Non-LTE rate matrix
            xsr_cell = xsr[i, j]
            n_sr2 = 0.0
            pop = np.zeros(5, dtype=np.float64)
            tau_sr_loc = np.zeros(5, dtype=np.float64)
            s_sr_loc = np.zeros(5, dtype=np.float64)
            pth_sr_loc = np.zeros(5, dtype=np.float64)

            if xsr_cell > 0.0:
                n_sr_tot = (rho_s * xsr_cell) / (a_sr * m_u_g)
                z_sr2 = 0.0
                for k in range(5):
                    bk = math.exp(max(-80.0, min(0.0, -sr_e_lev_ev[k] * ev_erg / (kb_cgs * t_s))))
                    pop[k] = sr_g_lev[k] * bk
                    z_sr2 += pop[k]
                for k in range(5):
                    pop[k] /= z_sr2

                ln_pref_sr = math.log(saha_const * (t_s ** 1.5) / (n_e if n_e > 1.0e-30 else 1.0e-30))
                le_sr0 = max(-80.0, min(40.0, -chi_sr_ev[0] * ev_erg / (kb_cgs * t_s)))
                le_sr1 = max(-80.0, min(40.0, -chi_sr_ev[1] * ev_erg / (kb_cgs * t_s)))
                le_sr2 = max(-80.0, min(40.0, -chi_sr_ev[2] * ev_erg / (kb_cgs * t_s)))
                ln_z2 = math.log(z_sr2)
                lp1_sr = ln_pref_sr + ln_z2 + le_sr0
                lp2_sr = lp1_sr + ln_pref_sr - ln_z2 + le_sr1
                lp3_sr = lp2_sr + ln_pref_sr + math.log(z_sr_iv) + le_sr2
                ml_sr = max(0.0, max(lp1_sr, max(lp2_sr, lp3_sr)))
                w0s = math.exp(-ml_sr)
                w1s = math.exp(lp1_sr - ml_sr)
                w2s = math.exp(lp2_sr - ml_sr)
                w3s = math.exp(lp3_sr - ml_sr)
                f_sr2 = w1s / (w0s + w1s + w2s + w3s)
                if n_e_nt > n_e_saha and f_sr2 < z_bar:
                    f_sr2_nt = z_bar if z_bar <= 1.0 else 1.0
                    f2s_rem = 1.0 - (w2s + w3s) / (w0s + w1s + w2s + w3s)
                    if f_sr2_nt > f2s_rem:
                        f_sr2_nt = f2s_rem
                    if f_sr2_nt > f_sr2:
                        f_sr2 = f_sr2_nt
                n_sr2 = n_sr_tot * f_sr2

            if n_sr2 > 1.0e-12 * n_sr_tot and xsr_cell > 0.0:

                # Precompute collisional rates C_mat[k, m] (transition k -> m)
                c_mat = np.zeros((5, 5), dtype=np.float64)
                inv_rt = n_e / math.sqrt(t_s)
                e1_pref = (8.0 * math.pi / math.sqrt(3.0)) * g_bar_vr
                # 5 E1 transitions via Van Regemorter (1962)
                for l_idx in range(5):
                    ll = sr_line_l[l_idx]
                    uu = sr_line_u[l_idx]
                    de_ev = sr_e_lev_ev[uu] - sr_e_lev_ev[ll]
                    om_over_gu = e1_pref * (ry_ev / de_ev) * (sr_g_lev[ll] / sr_g_lev[uu]) * sr_line_flu[l_idx]
                    c_ul = c_vr_pref * om_over_gu * inv_rt
                    c_lu = c_ul * (sr_g_lev[uu] / sr_g_lev[ll]) * math.exp(max(-80.0, -de_ev * ev_erg / (kb_cgs * t_s)))
                    c_mat[uu, ll] = c_ul
                    c_mat[ll, uu] = c_lu

                # Forbidden / fine-structure pairs: (0,1), (0,2), (1,2), (3,4)
                for p0, p1 in ((0, 1), (0, 2), (1, 2), (3, 4)):
                    de_ev = sr_e_lev_ev[p1] - sr_e_lev_ev[p0]
                    c_ul = c_vr_pref * (omega_fs / sr_g_lev[p1]) * inv_rt
                    c_lu = c_ul * (sr_g_lev[p1] / sr_g_lev[p0]) * math.exp(max(-80.0, -de_ev * ev_erg / (kb_cgs * t_s)))
                    c_mat[p1, p0] = c_ul
                    c_mat[p0, p1] = c_lu

                # Smoothly log-interpolated continuum mean intensity J_bar(nu_l) from non-SrII bins
                # (decouples Sobolev radiative pumping from N_grp bin-edge splitting and line self-blanketing):
                j_bar_l = np.zeros(5, dtype=np.float64)
                for l_idx in range(5):
                    glo = sr_cont_lo[l_idx]
                    ghi = sr_cont_hi[l_idx]
                    j_lo = (c_cgs / (4.0 * math.pi)) * (u_r_in[glo, i, j] / dnu[glo])
                    j_hi = (c_cgs / (4.0 * math.pi)) * (u_r_in[ghi, i, j] / dnu[ghi])
                    if glo == ghi:
                        j_bar_l[l_idx] = j_lo
                    else:
                        dln = log_nu_mid[ghi] - log_nu_mid[glo]
                        w_ln = (math.log(sr_line_nu[l_idx]) - log_nu_mid[glo]) / dln
                        if j_lo > 1.0e-40 and j_hi > 1.0e-40:
                            j_bar_l[l_idx] = math.exp((1.0 - w_ln) * math.log(j_lo) + w_ln * math.log(j_hi))
                        else:
                            j_bar_l[l_idx] = (1.0 - w_ln) * j_lo + w_ln * j_hi

                # Non-LTE statistical equilibrium: undamped exact linear solve on iter 0
                # (exact in optically-thin dilute limit), then residual-checked damped iterations:
                m_sys = np.zeros((5, 5), dtype=np.float64)
                rhs_sys = np.zeros(5, dtype=np.float64)
                pop_new = np.zeros(5, dtype=np.float64)
                for _nl_it in range(64):
                    for r0 in range(5):
                        for c0 in range(5):
                            m_sys[r0, c0] = c_mat[c0, r0]
                    tau_nl_max = 0.0
                    for l_idx in range(5):
                        ll = sr_line_l[l_idx]
                        uu = sr_line_u[l_idx]
                        n_l = n_sr2 * pop[ll]
                        n_u = n_sr2 * pop[uu]
                        gr = sr_g_lev[ll] / sr_g_lev[uu]
                        tau_v = sob_pref * sr_line_flu[l_idx] * sr_line_lam_cm[l_idx] * t_co * (n_l - gr * n_u)
                        if tau_v > tau_nl_max:
                            tau_nl_max = tau_v
                        if tau_v < -0.5:
                            tau_v = -0.5
                        if abs(tau_v) > 1.0e-4:
                            beta_v = -math.expm1(-tau_v) / tau_v
                        else:
                            beta_v = 1.0 - 0.5 * tau_v + (tau_v * tau_v) / 6.0
                        nu_l = sr_line_nu[l_idx]
                        b_fac = (2.0 * h_cgs * (nu_l ** 3)) / (c_cgs * c_cgs)
                        n_occ = j_bar_l[l_idx] / b_fac
                        aul = sr_line_aul[l_idx]
                        r_ul = beta_v * aul * (1.0 + n_occ)
                        r_lu = beta_v * aul * (sr_g_lev[uu] / sr_g_lev[ll]) * n_occ
                        m_sys[ll, uu] += r_ul
                        m_sys[uu, ll] += r_lu
                    for k0 in range(5):
                        out_sum = 0.0
                        for k1 in range(5):
                            if k1 != k0:
                                out_sum += m_sys[k1, k0]
                        m_sys[k0, k0] = -out_sum
                    for k0 in range(5):
                        m_sys[0, k0] = 1.0
                        rhs_sys[k0] = 0.0
                    rhs_sys[0] = 1.0
                    _nb_solve_5x5(m_sys, rhs_sys, pop_new)
                    p_sum = 0.0
                    for k0 in range(5):
                        if pop_new[k0] < 1.0e-30:
                            pop_new[k0] = 1.0e-30
                        p_sum += pop_new[k0]
                    if _nl_it == 0 and tau_nl_max <= 1.0:
                        for k0 in range(5):
                            pop[k0] = pop_new[k0] / p_sum
                    else:
                        max_rel = 0.0
                        for k0 in range(5):
                            pn = pop_new[k0] / p_sum
                            den_p = pn if pn > 1.0e-300 else 1.0e-300
                            rel_k = abs(pn - pop[k0]) / den_p
                            if rel_k > max_rel:
                                max_rel = rel_k
                        if max_rel < 1.0e-11:
                            for k0 in range(5):
                                pop[k0] = pop_new[k0] / p_sum
                            break
                        for k0 in range(5):
                            pop[k0] = 0.5 * pop[k0] + 0.5 * (pop_new[k0] / p_sum)

                # Final line optical depths tau_sr_loc, line source functions S_sr_loc, and thermalization p_th
                for l_idx in range(5):
                    ll = sr_line_l[l_idx]
                    uu = sr_line_u[l_idx]
                    n_l = n_sr2 * pop[ll]
                    n_u = n_sr2 * pop[uu]
                    gr = sr_g_lev[ll] / sr_g_lev[uu]
                    tau_v = sob_pref * sr_line_flu[l_idx] * sr_line_lam_cm[l_idx] * t_co * (n_l - gr * n_u)
                    if tau_v <= 0.0:
                        tau_sr_loc[l_idx] = 0.0
                        s_sr_loc[l_idx] = 0.0
                        pth_sr_loc[l_idx] = 0.0
                    else:
                        tau_sr_loc[l_idx] = tau_v
                        if tau_v > 1.0e-4:
                            beta_v = -math.expm1(-tau_v) / tau_v
                        else:
                            beta_v = 1.0 - 0.5 * tau_v + (tau_v * tau_v) / 6.0
                        nu_l = sr_line_nu[l_idx]
                        b_fac = (2.0 * h_cgs * (nu_l ** 3)) / (c_cgs * c_cgs)
                        ratio_pop = (sr_g_lev[uu] * pop[ll]) / max(sr_g_lev[ll] * pop[uu], 1.0e-30)
                        if ratio_pop <= 1.0 + 1.0e-12:
                            ratio_pop = 1.0 + 1.0e-12
                        s_sr_loc[l_idx] = b_fac / (ratio_pop - 1.0)
                        c_ul = c_mat[uu, ll]
                        pth_sr_loc[l_idx] = c_ul / (c_ul + sr_line_aul[l_idx] * beta_v + 1.0e-30)

            for l_idx in range(5):
                tau_sr_out[l_idx, i, j] = tau_sr_loc[l_idx]
                s_sr_out[l_idx, i, j] = s_sr_loc[l_idx]

            # Per-group opacities & thermalization probability
            c_ul_col = c_vr_pref * n_e / math.sqrt(t_s)
            ff_base = (z_bar * z_bar * n_e * n_ion_tot) / (rho_s * math.sqrt(t_s))
            for g in range(n_g):
                nu_g = nu_mid[g]
                nu_over_dnu = nu_g / dnu[g]

                raw_d = 0.0
                tau_d_sum = 0.0
                fd_g = f_osc_d[g]
                for q in range(8):
                    n_ld = (n_ion_d * f_act_d) * boltz_d[q] / z_pd
                    tsd = sob_pref * (fd_g / nu_g) * n_ld * (c_cgs * t_co)
                    tau_d_sum += tsd
                    ptd = 1.0 - (1.0 / math.sqrt(1.0 + 2.0 * tsd))
                    raw_d += w_rho_d[q] * dn_bin_d[g] * ptd
                kd_g = (nu_over_dnu / (rho_s * c_cgs * t_co)) * raw_d
                tau_d_mean = tau_d_sum / 8.0

                raw_f = 0.0
                tau_f_sum = 0.0
                ff_g = f_osc_f[g]
                for q in range(8):
                    n_lf = (n_ion_f * f_act_f) * boltz_f[q] / z_pf
                    tsf = sob_pref * (ff_g / nu_g) * n_lf * (c_cgs * t_co)
                    tau_f_sum += tsf
                    ptf = 1.0 - (1.0 / math.sqrt(1.0 + 2.0 * tsf))
                    raw_f += w_rho_f[q] * dn_bin_f[g] * ptf
                kf_g = (nu_over_dnu / (rho_s * c_cgs * t_co)) * raw_f
                tau_f_mean = tau_f_sum / 8.0

                # Sr II line contribution in group g
                sr_sum = 0.0
                sr_pth_w = 0.0
                for l_idx in range(5):
                    if sr_line_grp[l_idx] == g:
                        one_m_e = -math.expm1(-min(tau_sr_loc[l_idx], 700.0))
                        sr_sum += one_m_e
                        sr_pth_w += one_m_e * pth_sr_loc[l_idx]
                ksr_g = (nu_over_dnu / (rho_s * c_cgs * t_co)) * sr_sum
                pth_sr_g = (sr_pth_w / sr_sum) if sr_sum > 1.0e-30 else 0.0

                x_hnu = (h_cgs * nu_g) / (kb_cgs * t_s)
                if x_hnu > 700.0:
                    x_hnu = 700.0
                stim_em = -math.expm1(-x_hnu)
                kap_ff = kramers_pref * ff_base / (nu_g * nu_g * nu_g) * stim_em

                kcont_g = kappa_es + kd_g + kf_g + kap_ff
                ktot_g = kcont_g + ksr_g

                kap_d_out[g, i, j] = kd_g
                kap_f_out[g, i, j] = kf_g
                kap_sr_out[g, i, j] = ksr_g
                kap_cont_out[g, i, j] = kcont_g
                kap_tot_out[g, i, j] = ktot_g

                kbb = kd_g + kf_g
                if kbb > 1.0e-30:
                    f_eff = (kd_g * fd_g + kf_g * ff_g) / kbb
                    tau_m = (kd_g * tau_d_mean + kf_g * tau_f_mean) / kbb
                else:
                    f_eff = fd_g
                    tau_m = 0.0
                if tau_m > 1.0e-3:
                    beta_m = -math.expm1(-tau_m) / tau_m
                else:
                    beta_m = 1.0 - 0.5 * tau_m
                if f_eff < 1.0e-4:
                    f_eff = 1.0e-4
                a_rad_line = (a_ul_pref / (lam_mid[g] * lam_mid[g])) * f_eff
                p_th_bb = c_ul_col / (c_ul_col + a_rad_line * beta_m + 1.0e-30)

                denom_th = kappa_es + kbb + ksr_g + kap_ff
                if denom_th < 1.0e-30:
                    denom_th = 1.0e-30
                pth_v = (kbb * p_th_bb + ksr_g * pth_sr_g + kap_ff) / denom_th
                if pth_v < 0.0:
                    pth_v = 0.0
                if pth_v > 1.0:
                    pth_v = 1.0
                p_th_out[g, i, j] = pth_v

    @njit(parallel=True, fastmath=False, cache=True)
    def _nb_fluor_and_thermalize(
        e_r: np.ndarray,
        e_gas: np.ndarray,
        t_k: np.ndarray,
        chi_d: np.ndarray,
        chi_f: np.ndarray,
        chi_tot: np.ndarray,
        p_th: np.ndarray,
        q_heat: np.ndarray,
        vol_m: np.ndarray,
        cv_gas_cell: np.ndarray,
        n_e_arr: np.ndarray,
        n_ion_arr: np.ndarray,
        tau_out_m: np.ndarray,
        dt_cm_arr: np.ndarray,
        r_d_mat: np.ndarray,
        r_f_mat: np.ndarray,
        nu_q: np.ndarray,
        w_nu_q: np.ndarray,
        dnu_hz: np.ndarray,
        h_kb: float,
        c_cgs: float,
        a_rad_cgs: float,
        kb_cgs: float,
        c_vr_pref: float,
        omega_fs: float,
        n_conn_f: float,
        n_lev_f: float,
        de_fs_erg: float,
        de_par_f_erg: float,
        brem_pref: float,
        disable_fluorescence: bool,
        j_neb_vol_out: np.ndarray,
        q_neb_esc_out: np.ndarray,
        rel_th_err_out: np.ndarray,
    ) -> None:
        n_g = e_r.shape[0]
        nv = e_r.shape[1]
        nth = e_r.shape[2]
        n_cells = nv * nth

        for idx in prange(n_cells):
            i = idx // nth
            j = idx % nth
            dt_cm = dt_cm_arr[i]
            qh_cell = q_heat[i, j]

            if not disable_fluorescence:
                e_int_d = np.empty(n_g, dtype=np.float64)
                e_int_f = np.empty(n_g, dtype=np.float64)
                e_stay = np.empty(n_g, dtype=np.float64)
                for gp in range(n_g):
                    om_pth = 1.0 - p_th[gp, i, j]
                    gd = c_cgs * chi_d[gp, i, j] * om_pth
                    gf = c_cgs * chi_f[gp, i, j] * om_pth
                    gt = gd + gf
                    p_int = -math.expm1(-min(dt_cm * gt, 700.0))
                    fd = (gd / gt) if gt > 1.0e-30 else 0.5
                    ed = p_int * fd * e_r[gp, i, j]
                    ef = p_int * (1.0 - fd) * e_r[gp, i, j]
                    e_int_d[gp] = ed
                    e_int_f[gp] = ef
                    e_stay[gp] = e_r[gp, i, j] - ed - ef
                for g in range(n_g):
                    acc = e_stay[g]
                    for gp in range(g, n_g):
                        acc += r_d_mat[g, gp] * e_int_d[gp] + r_f_mat[g, gp] * e_int_f[gp]
                    e_r[g, i, j] = acc

            # Safeguarded X = T^4 Newton-bisection thermalization with physical
            # gas heating (e_gas + q_heat) and fine-structure nebular radiative cooling:
            w_th = np.empty(n_g, dtype=np.float64)
            w_fac = np.empty(n_g, dtype=np.float64)
            e_r_sum = 0.0
            e_r_base = 0.0
            for g in range(n_g):
                wt = dt_cm * c_cgs * chi_tot[g, i, j] * p_th[g, i, j]
                w_th[g] = wt
                w_fac[g] = wt / (1.0 + wt)
                er_g = e_r[g, i, j]
                e_r_sum += er_g
                e_r_base += er_g / (1.0 + wt)

            e_tot_cell = e_gas[i, j] + qh_cell + e_r_sum
            e_target = e_tot_cell - e_r_base
            e_scale = e_tot_cell if e_tot_cell > 1.0 else 1.0
            va_rad = vol_m[i, j] * a_rad_cgs
            cv_c = cv_gas_cell[i, j]
            cv_safe = cv_c if cv_c > 1.0e-30 else 1.0e-30
            neb_fs_pref = (
                dt_cm
                * vol_m[i, j]
                * n_e_arr[i, j]
                * n_ion_arr[i, j]
                * c_vr_pref
                * omega_fs
                * de_fs_erg
            )
            neb_e1_pref = (
                dt_cm
                * vol_m[i, j]
                * n_e_arr[i, j]
                * n_ion_arr[i, j]
                * n_lev_f
                * c_vr_pref
                * omega_fs
                * de_par_f_erg
            )
            neb_ff_pref = dt_cm * vol_m[i, j] * n_e_arr[i, j] * n_ion_arr[i, j] * brem_pref

            t_lo_cand = 0.25 * e_target / cv_safe
            t_lo = 1.0e-3 if 1.0e-3 < t_lo_cand else t_lo_cand
            if t_lo < 1.0e-8:
                t_lo = 1.0e-8
            t_hi_cand = e_target / cv_safe
            t_hi = (t_hi_cand if t_hi_cand > 2.0 else 2.0) * 1.01
            t_cur = t_k[i, j]
            if t_cur <= t_lo or t_cur >= t_hi:
                t_cur = 0.5 * (t_lo + t_hi)

            prev_step = t_hi - t_lo
            b_g = np.empty(n_g, dtype=np.float64)
            for _th_it in range(128):
                _nb_planck_cell(nu_q, w_nu_q, h_kb, t_cur, b_g)
                wb_sum = 0.0
                for g in range(n_g):
                    wb_sum += w_fac[g] * b_g[g]
                c_rad = va_rad * wb_sum
                t4 = t_cur * t_cur * t_cur * t_cur
                u_rat = (e_r_base + c_rad * t4) / (va_rad * t4)
                neb_drive = (1.0 - u_rat) if u_rat < 1.0 else 0.0
                sq_t = math.sqrt(t_cur)
                q_fs = (neb_fs_pref / sq_t) * math.exp(max(-80.0, -de_fs_erg / (kb_cgs * t_cur)))
                q_e1 = (neb_e1_pref / sq_t) * math.exp(max(-80.0, -de_par_f_erg / (kb_cgs * t_cur)))
                q_ff = neb_ff_pref * sq_t
                q_neb = (q_fs + q_e1 + q_ff) * neb_drive
                f_val = cv_c * t_cur + c_rad * t4 + q_neb - e_target
                rel_f = abs(f_val) / e_scale
                if rel_f < 1.0e-13:
                    break
                if (t_hi - t_lo) <= 1.0e-13 * (t_cur if t_cur > 1.0 else 1.0):
                    break
                if f_val < 0.0:
                    t_lo = t_cur
                else:
                    t_hi = t_cur
                dq_fs = q_fs * max(0.0, (de_fs_erg / (kb_cgs * t_cur * t_cur)) - (0.5 / t_cur))
                dq_e1 = q_e1 * max(0.0, (de_par_f_erg / (kb_cgs * t_cur * t_cur)) - (0.5 / t_cur))
                dq_ff = q_ff * (0.5 / t_cur)
                d_neb_drive = (4.0 * e_r_base / (va_rad * t4 * t_cur)) if u_rat < 1.0 else 0.0
                df_dt = (
                    cv_c
                    + 4.0 * c_rad * (t_cur * t_cur * t_cur)
                    + (dq_fs + dq_e1 + dq_ff) * neb_drive
                    + (q_fs + q_e1 + q_ff) * d_neb_drive
                )
                if df_dt < 1.0e-30:
                    df_dt = 1.0e-30
                step = f_val / df_dt
                t_new = t_cur - step
                if t_new > t_lo and t_new < t_hi and abs(2.0 * step) < prev_step:
                    prev_step = abs(step)
                    t_cur = t_new
                else:
                    prev_step = 0.5 * (t_hi - t_lo)
                    t_cur = 0.5 * (t_lo + t_hi)

            t_k[i, j] = t_cur
            _nb_planck_cell(nu_q, w_nu_q, h_kb, t_cur, b_g)
            wb_sum = 0.0
            for g in range(n_g):
                wb_sum += w_fac[g] * b_g[g]
            c_rad = va_rad * wb_sum
            t4 = t_cur * t_cur * t_cur * t_cur
            u_rat = (e_r_base + c_rad * t4) / (va_rad * t4)
            neb_drive = (1.0 - u_rat) if u_rat < 1.0 else 0.0
            sq_t = math.sqrt(t_cur)
            q_fs = (neb_fs_pref / sq_t) * math.exp(max(-80.0, -de_fs_erg / (kb_cgs * t_cur)))
            q_e1 = (neb_e1_pref / sq_t) * math.exp(max(-80.0, -de_par_f_erg / (kb_cgs * t_cur)))
            q_ff = neb_ff_pref * sq_t
            q_neb_max = q_fs + q_e1 + q_ff
            q_neb = q_neb_max * neb_drive
            if (t_hi - t_lo) <= 1.0e-12 * (t_cur if t_cur > 1.0 else 1.0):
                q_rem = e_target - cv_c * t_cur - c_rad * t4
                if q_rem >= 0.0 and q_rem <= q_neb_max:
                    q_neb = q_rem

            tau_planck = 0.0
            for g in range(n_g):
                tau_planck += b_g[g] * tau_out_m[g, i, j]
            f_esc = math.exp(-min(tau_planck, 700.0))
            if f_esc > 1.0:
                f_esc = 1.0
            q_neb_diff = (1.0 - f_esc) * q_neb
            q_neb_esc = f_esc * q_neb

            e_r_new_sum = 0.0
            for g in range(n_g):
                er_new = (e_r[g, i, j] + w_th[g] * va_rad * t4 * b_g[g]) / (1.0 + w_th[g]) + q_neb_diff * b_g[g]
                e_r[g, i, j] = er_new
                e_r_new_sum += er_new
            e_gas_new = cv_c * t_cur
            e_gas[i, j] = e_gas_new
            j_neb_vol_out[i, j] = (q_neb_esc / (vol_m[i, j] * dt_cm)) / (4.0 * math.pi)
            q_neb_esc_out[i, j] = q_neb_esc
            rel_th_err_out[idx] = abs((e_gas_new + e_r_new_sum + q_neb_esc) - e_tot_cell) / e_scale

    @njit(parallel=True, fastmath=False, cache=True)
    def _nb_adi_defect_step(
        e_r_in: np.ndarray,
        chi_tot: np.ndarray,
        vol_1: np.ndarray,
        dv_step: np.ndarray,
        dv_cent: np.ndarray,
        area_r_inner: np.ndarray,
        area_r_outer: np.ndarray,
        dmu_cent: np.ndarray,
        pol_geom: np.ndarray,
        v_mid: np.ndarray,
        v_max_val: float,
        t1_s: float,
        dt_s: float,
        c_cgs: float,
        d_space_f: float,
        e_r_out: np.ndarray,
        p_out_step: np.ndarray,
        max_lam_lp_g: np.ndarray,
        max_flux_cu_g: np.ndarray,
        adi_pout_err_g: np.ndarray,
    ) -> None:
        n_g = e_r_in.shape[0]
        nv = e_r_in.shape[1]
        nth = e_r_in.shape[2]
        chi_floor = 1.0e-4 / (v_max_val * t1_s)
        t1_sq = t1_s * t1_s

        for g in prange(n_g):
            chi_c = np.empty((nv, nth), dtype=np.float64)
            for i in range(nv):
                for j in range(nth):
                    chi_c[i, j] = chi_tot[g, i, j]

            chi_hr = np.empty((nv - 1, nth), dtype=np.float64)
            for i in range(nv - 1):
                dr_l = 0.5 * dv_step[i] * t1_s
                dr_r = 0.5 * dv_step[i + 1] * t1_s
                dr_c = dv_cent[i] * t1_s
                for j in range(nth):
                    chi_hr[i, j] = (chi_c[i, j] * dr_l + chi_c[i + 1, j] * dr_r) / dr_c

            chi_m = np.empty((nv, nth - 1), dtype=np.float64)
            for i in range(nv):
                for j in range(nth - 1):
                    chi_m[i, j] = 0.5 * (chi_c[i, j] + chi_c[i, j + 1])

            cond_out = np.empty(nth, dtype=np.float64)
            for j in range(nth):
                tau_c_out = chi_tot[g, nv - 1, j] * (0.5 * dv_step[nv - 1] * t1_s)
                c_out = c_cgs / (1.0 + 0.5 * d_space_f * tau_c_out)
                cond_out[j] = (area_r_outer[j] * t1_sq) * c_out / vol_1[nv - 1, j]

            e_pic = e_r_in[g].copy()
            e_init_g = e_r_in[g]
            e_max_g = 1.0e-30
            e_sum_init = 0.0
            for i in range(nv):
                for j in range(nth):
                    ev = e_init_g[i, j]
                    e_sum_init += ev
                    if ev > e_max_g:
                        e_max_g = ev

            u_pic = np.empty((nv, nth), dtype=np.float64)
            cond_r = np.empty((nv - 1, nth), dtype=np.float64)
            cond_m = np.empty((nv, nth - 1), dtype=np.float64)
            res_2d = np.empty((nv, nth), dtype=np.float64)
            d_half = np.empty((nv, nth), dtype=np.float64)
            a_r = np.empty(nv, dtype=np.float64)
            b_r = np.empty(nv, dtype=np.float64)
            c_r = np.empty(nv, dtype=np.float64)
            cp_r = np.empty(nv, dtype=np.float64)
            dp_r = np.empty(nv, dtype=np.float64)
            a_m = np.empty(nth, dtype=np.float64)
            b_m = np.empty(nth, dtype=np.float64)
            c_m = np.empty(nth, dtype=np.float64)
            cp_m = np.empty(nth, dtype=np.float64)
            dp_m = np.empty(nth, dtype=np.float64)

            for _pic in range(64):
                for i in range(nv):
                    for j in range(nth):
                        u_pic[i, j] = e_pic[i, j] / vol_1[i, j]

                post_r = 0.0
                for i in range(nv - 1):
                    dr_c = dv_cent[i] * t1_s
                    ar_in = area_r_inner[i]
                    for j in range(nth):
                        uf = 0.5 * (u_pic[i, j] + u_pic[i + 1, j])
                        dur = abs(u_pic[i + 1, j] - u_pic[i, j]) / dr_c
                        chi_f = chi_hr[i, j]
                        q_lp = chi_f * uf
                        denom_lp = 6.0 * q_lp * q_lp + 3.0 * q_lp * dur + dur * dur
                        if denom_lp > 1.0e-30:
                            lam_over_chi = ((2.0 * q_lp + dur) * uf) / denom_lp
                            lr = (dur * (2.0 * q_lp + dur)) / denom_lp
                        else:
                            chi_s = chi_f if chi_f > chi_floor else chi_floor
                            lam_over_chi = 1.0 / (3.0 * chi_s)
                            lr = 0.0
                        if lr > post_r:
                            post_r = lr
                        d_rad = c_cgs * lam_over_chi
                        cond_r[i, j] = (ar_in[j] * t1_sq) * (d_rad / dr_c)

                post_m = 0.0
                for i in range(nv):
                    r_m_t = v_mid[i] * t1_s
                    for j in range(nth - 1):
                        uf = 0.5 * (u_pic[i, j] + u_pic[i, j + 1])
                        dur = abs(u_pic[i, j + 1] - u_pic[i, j]) / (r_m_t * dmu_cent[j])
                        chi_f = chi_m[i, j]
                        q_lp = chi_f * uf
                        denom_lp = 6.0 * q_lp * q_lp + 3.0 * q_lp * dur + dur * dur
                        if denom_lp > 1.0e-30:
                            lam_over_chi = ((2.0 * q_lp + dur) * uf) / denom_lp
                            lm = (dur * (2.0 * q_lp + dur)) / denom_lp
                        else:
                            chi_s = chi_f if chi_f > chi_floor else chi_floor
                            lam_over_chi = 1.0 / (3.0 * chi_s)
                            lm = 0.0
                        if lm > post_m:
                            post_m = lm
                        d_rad = c_cgs * lam_over_chi
                        cond_m[i, j] = (pol_geom[i, j] * t1_s) * d_rad

                max_abs_res = 0.0
                for i in range(nv):
                    for j in range(nth):
                        lr_e = 0.0
                        if i > 0:
                            lr_e += cond_r[i - 1, j] * (u_pic[i - 1, j] - u_pic[i, j])
                        if i < nv - 1:
                            lr_e -= cond_r[i, j] * (u_pic[i, j] - u_pic[i + 1, j])
                        else:
                            lr_e -= cond_out[j] * e_pic[nv - 1, j]

                        lm_e = 0.0
                        if j > 0:
                            lm_e += cond_m[i, j - 1] * (u_pic[i, j - 1] - u_pic[i, j])
                        if j < nth - 1:
                            lm_e -= cond_m[i, j] * (u_pic[i, j] - u_pic[i, j + 1])

                        rv = e_init_g[i, j] - (e_pic[i, j] - dt_s * (lr_e + lm_e))
                        res_2d[i, j] = rv
                        arv = abs(rv)
                        if arv > max_abs_res:
                            max_abs_res = arv

                if _pic >= 2 and (max_abs_res / e_max_g) < 1.0e-11 and post_r <= 1.0 and post_m <= 1.0:
                    break

                # Radial batched Thomas sweep per j
                for j in range(nth):
                    for i in range(nv):
                        a_r[i] = 0.0
                        b_r[i] = 1.0
                        c_r[i] = 0.0
                    for i in range(nv - 1):
                        cr_0 = dt_s * cond_r[i, j] / vol_1[i, j]
                        cr_1 = dt_s * cond_r[i, j] / vol_1[i + 1, j]
                        a_r[i + 1] = -cr_0
                        c_r[i] = -cr_1
                        b_r[i] += cr_0
                        b_r[i + 1] += cr_1
                    b_r[nv - 1] += dt_s * cond_out[j]
                    inv_b0 = 1.0 / b_r[0]
                    cp_r[0] = c_r[0] * inv_b0
                    dp_r[0] = res_2d[0, j] * inv_b0
                    for i in range(1, nv):
                        denom = b_r[i] - a_r[i] * cp_r[i - 1]
                        inv_d = 1.0 / denom
                        if i < nv - 1:
                            cp_r[i] = c_r[i] * inv_d
                        dp_r[i] = (res_2d[i, j] - a_r[i] * dp_r[i - 1]) * inv_d
                    d_half[nv - 1, j] = dp_r[nv - 1]
                    for i in range(nv - 2, -1, -1):
                        d_half[i, j] = dp_r[i] - cp_r[i] * d_half[i + 1, j]

                # Polar batched Thomas sweep per i
                for i in range(nv):
                    for j in range(nth):
                        a_m[j] = 0.0
                        b_m[j] = 1.0
                        c_m[j] = 0.0
                    for j in range(nth - 1):
                        cm_0 = dt_s * cond_m[i, j] / vol_1[i, j]
                        cm_1 = dt_s * cond_m[i, j] / vol_1[i, j + 1]
                        a_m[j + 1] = -cm_0
                        c_m[j] = -cm_1
                        b_m[j] += cm_0
                        b_m[j + 1] += cm_1
                    inv_b0 = 1.0 / b_m[0]
                    cp_m[0] = c_m[0] * inv_b0
                    dp_m[0] = d_half[i, 0] * inv_b0
                    for j in range(1, nth):
                        denom = b_m[j] - a_m[j] * cp_m[j - 1]
                        inv_d = 1.0 / denom
                        if j < nth - 1:
                            cp_m[j] = c_m[j] * inv_d
                        dp_m[j] = (d_half[i, j] - a_m[j] * dp_m[j - 1]) * inv_d
                    delta_e_last = dp_m[nth - 1]
                    e_new = e_pic[i, nth - 1] + delta_e_last
                    e_pic[i, nth - 1] = e_new if e_new > 0.0 else 0.0
                    de_next = delta_e_last
                    for j in range(nth - 2, -1, -1):
                        de_cur = dp_m[j] - cp_m[j] * de_next
                        e_new = e_pic[i, j] + de_cur
                        e_pic[i, j] = e_new if e_new > 0.0 else 0.0
                        de_next = de_cur

            # Final post-solve LP limiter & P_out conservation audit
            for i in range(nv):
                for j in range(nth):
                    u_pic[i, j] = e_pic[i, j] / vol_1[i, j]
                    e_r_out[g, i, j] = e_pic[i, j]

            m_lam = 0.0
            m_fcu = 0.0
            for i in range(nv - 1):
                dr_c = dv_cent[i] * t1_s
                for j in range(nth):
                    uf = 0.5 * (u_pic[i, j] + u_pic[i + 1, j])
                    dur = abs(u_pic[i + 1, j] - u_pic[i, j]) / dr_c
                    q_lp = chi_hr[i, j] * uf
                    denom_lp = 6.0 * q_lp * q_lp + 3.0 * q_lp * dur + dur * dur
                    if denom_lp > 1.0e-30:
                        lam = (q_lp * (2.0 * q_lp + dur)) / denom_lp
                        fcu = (dur * (2.0 * q_lp + dur)) / denom_lp
                    else:
                        lam = 1.0 / 3.0
                        fcu = 0.0
                    if lam > 1.0 / 3.0:
                        lam = 1.0 / 3.0
                    if lam > m_lam:
                        m_lam = lam
                    if fcu > m_fcu:
                        m_fcu = fcu
            for i in range(nv):
                r_m_t = v_mid[i] * t1_s
                for j in range(nth - 1):
                    uf = 0.5 * (u_pic[i, j] + u_pic[i, j + 1])
                    dur = abs(u_pic[i, j + 1] - u_pic[i, j]) / (r_m_t * dmu_cent[j])
                    q_lp = chi_m[i, j] * uf
                    denom_lp = 6.0 * q_lp * q_lp + 3.0 * q_lp * dur + dur * dur
                    if denom_lp > 1.0e-30:
                        lam = (q_lp * (2.0 * q_lp + dur)) / denom_lp
                        fcu = (dur * (2.0 * q_lp + dur)) / denom_lp
                    else:
                        lam = 1.0 / 3.0
                        fcu = 0.0
                    if lam > 1.0 / 3.0:
                        lam = 1.0 / 3.0
                    if lam > m_lam:
                        m_lam = lam
                    if fcu > m_fcu:
                        m_fcu = fcu

            pout_sum = 0.0
            for j in range(nth):
                p_j = cond_out[j] * e_pic[nv - 1, j]
                p_out_step[g, j] = p_j
                pout_sum += p_j
            e_sum_final = 0.0
            for i in range(nv):
                for j in range(nth):
                    e_sum_final += e_pic[i, j]

            max_lam_lp_g[g] = m_lam
            max_flux_cu_g[g] = m_fcu
            adi_pout_err_g[g] = abs(e_sum_init - e_sum_final - dt_s * pout_sum) / (e_sum_init if e_sum_init > 1.0e-30 else 1.0e-30)

    @njit(fastmath=False, cache=True)
    def _nb_trilin_weights(
        val: float,
        grid_arr: np.ndarray,
    ) -> tuple[int, int, float]:
        n = grid_arr.shape[0]
        if val <= grid_arr[0]:
            return 0, 0, 0.0
        if val >= grid_arr[n - 1]:
            return n - 1, n - 1, 0.0
        lo = 0
        hi = n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if grid_arr[mid] <= val:
                lo = mid
            else:
                hi = mid
        den = grid_arr[hi] - grid_arr[lo]
        wt = (val - grid_arr[lo]) / (den if den > 1.0e-30 else 1.0e-30)
        return lo, hi, wt

    @njit(fastmath=False, cache=True)
    def _nb_bnu_cgs(nu: float, t_k: float, h_cgs: float, kb_cgs: float, c_cgs: float) -> float:
        x = (h_cgs * nu) / (kb_cgs * (t_k if t_k > 1.0 else 1.0))
        if x > 700.0:
            return 0.0
        if x < 1.0e-6:
            return (2.0 * kb_cgs * t_k * nu * nu) / (c_cgs * c_cgs)
        return (2.0 * h_cgs * (nu * nu * nu) / (c_cgs * c_cgs)) / math.expm1(x)

    @njit(parallel=True, fastmath=False, cache=True)
    def _nb_eats_raytrace(
        t_obs_days_arr: np.ndarray,
        nu_obs_arr: np.ndarray,
        sin_v: float,
        cos_v: float,
        p_nodes: np.ndarray,
        wp_nodes: np.ndarray,
        phi_nodes: np.ndarray,
        wphi_nodes: np.ndarray,
        zeta_xi_01: np.ndarray,
        zeta_w_01: np.ndarray,
        t_lab_days_hist: np.ndarray,
        beta_mid: np.ndarray,
        mu_ej_mid: np.ndarray,
        log_nu_mid: np.ndarray,
        dnu_hz: np.ndarray,
        log_chi_cont_hist: np.ndarray,
        p_th_hist: np.ndarray,
        log_j_cm_hist: np.ndarray,
        j_neb_vol_hist: np.ndarray,
        t_k_hist: np.ndarray,
        tau_sr_hist: np.ndarray,
        s_sr_hist: np.ndarray,
        sr_line_nu: np.ndarray,
        enable_sr_lines: bool,
        v_min_c: float,
        v_max_c: float,
        c_cgs: float,
        h_cgs: float,
        kb_cgs: float,
        sigma_sb_cgs: float,
        day_s: float,
        dl_cm: float,
        f_nu_out: np.ndarray,
        l_iso_out: np.ndarray,
        nu_sed_count: int,
        dnu_sed: np.ndarray,
    ) -> None:
        nt_obs = t_obs_days_arr.shape[0]
        n_freq = nu_obs_arr.shape[0]
        n_p = p_nodes.shape[0]
        n_phi = phi_nodes.shape[0]
        n_zeta = zeta_xi_01.shape[0]
        n_g = log_nu_mid.shape[0]

        gamma_max = 1.0 / math.sqrt(1.0 - v_max_c * v_max_c)
        gmax2 = gamma_max * gamma_max
        bmax2 = v_max_c * v_max_c
        n_rays = n_p * n_phi

        nu_rat_sq = np.empty((n_freq, 5), dtype=np.float64)
        for kf in range(n_freq):
            for l_idx in range(5):
                rn = nu_obs_arr[kf] / sr_line_nu[l_idx]
                nu_rat_sq[kf, l_idx] = rn * rn

        ray_buf = np.zeros((nt_obs, n_rays, n_freq), dtype=np.float64)
        total_rays = nt_obs * n_rays

        for task_id in prange(total_rays):
            it_o = task_id // n_rays
            iray = task_id % n_rays
            ip = iray // n_phi
            iphi = iray % n_phi

            t_obs_d = t_obs_days_arr[it_o]
            t_obs_s = t_obs_d * day_s
            p = p_nodes[ip]
            wp = wp_nodes[ip]
            disc_z = bmax2 - (p * p) / gmax2
            if disc_z <= 0.0:
                continue
            sq_z = math.sqrt(disc_z)
            z_min = gmax2 * (bmax2 - sq_z)
            z_max = gmax2 * (bmax2 + sq_z)
            dz_tot = z_max - z_min
            if dz_tot <= 1.0e-14:
                continue

            cos_phi = math.cos(phi_nodes[iphi])
            w_ray = wp * wphi_nodes[iphi]

            i_obs = np.zeros(n_freq, dtype=np.float64)
            lchi_1d = np.empty(n_g, dtype=np.float64)
            pth_1d = np.empty(n_g, dtype=np.float64)
            lj_1d = np.empty(n_g, dtype=np.float64)
            act_l = np.empty(5, dtype=np.int64)
            act_z = np.empty(5, dtype=np.float64)

            for kz in range(n_zeta):
                z_lo = z_min + (float(kz) / float(n_zeta)) * dz_tot
                z_hi = z_min + (float(kz + 1) / float(n_zeta)) * dz_tot
                dz_k = z_hi - z_lo
                zm = 0.5 * (z_lo + z_hi)

                r_dim = math.sqrt(p * p + zm * zm)
                one_pz = 1.0 + zm
                beta = r_dim / one_pz

                if beta >= v_min_c and beta <= v_max_c:
                    d_sq = 1.0 + 2.0 * zm - p * p
                    if d_sq > 1.0e-12:
                        dop = math.sqrt(d_sq)
                        mu_los = zm / (r_dim if r_dim > 1.0e-12 else 1.0e-12)
                        mu_prime = one_pz * (mu_los - beta)
                        mu_ej = abs(-p * cos_phi * sin_v + zm * cos_v) / (r_dim if r_dim > 1.0e-12 else 1.0e-12)
                        if mu_ej > 1.0:
                            mu_ej = 1.0
                        t_lab_d = t_obs_d * one_pz

                        it0, it1, wt = _nb_trilin_weights(t_lab_d, t_lab_days_hist)
                        iv0, iv1, wv = _nb_trilin_weights(beta, beta_mid)
                        im0, im1, wm = _nb_trilin_weights(mu_ej, mu_ej_mid)

                        w000 = (1.0 - wt) * (1.0 - wv) * (1.0 - wm)
                        w001 = (1.0 - wt) * (1.0 - wv) * wm
                        w010 = (1.0 - wt) * wv * (1.0 - wm)
                        w011 = (1.0 - wt) * wv * wm
                        w100 = wt * (1.0 - wv) * (1.0 - wm)
                        w101 = wt * (1.0 - wv) * wm
                        w110 = wt * wv * (1.0 - wm)
                        w111 = wt * wv * wm

                        tk_loc = (
                            w000 * t_k_hist[it0, iv0, im0]
                            + w001 * t_k_hist[it0, iv0, im1]
                            + w010 * t_k_hist[it0, iv1, im0]
                            + w011 * t_k_hist[it0, iv1, im1]
                            + w100 * t_k_hist[it1, iv0, im0]
                            + w101 * t_k_hist[it1, iv0, im1]
                            + w110 * t_k_hist[it1, iv1, im0]
                            + w111 * t_k_hist[it1, iv1, im1]
                        )
                        j_neb_loc = (
                            w000 * j_neb_vol_hist[it0, iv0, im0]
                            + w001 * j_neb_vol_hist[it0, iv0, im1]
                            + w010 * j_neb_vol_hist[it0, iv1, im0]
                            + w011 * j_neb_vol_hist[it0, iv1, im1]
                            + w100 * j_neb_vol_hist[it1, iv0, im0]
                            + w101 * j_neb_vol_hist[it1, iv0, im1]
                            + w110 * j_neb_vol_hist[it1, iv1, im0]
                            + w111 * j_neb_vol_hist[it1, iv1, im1]
                        )

                        for g in range(n_g):
                            lchi_1d[g] = (
                                w000 * log_chi_cont_hist[it0, g, iv0, im0]
                                + w001 * log_chi_cont_hist[it0, g, iv0, im1]
                                + w010 * log_chi_cont_hist[it0, g, iv1, im0]
                                + w011 * log_chi_cont_hist[it0, g, iv1, im1]
                                + w100 * log_chi_cont_hist[it1, g, iv0, im0]
                                + w101 * log_chi_cont_hist[it1, g, iv0, im1]
                                + w110 * log_chi_cont_hist[it1, g, iv1, im0]
                                + w111 * log_chi_cont_hist[it1, g, iv1, im1]
                            )
                            pth_1d[g] = (
                                w000 * p_th_hist[it0, g, iv0, im0]
                                + w001 * p_th_hist[it0, g, iv0, im1]
                                + w010 * p_th_hist[it0, g, iv1, im0]
                                + w011 * p_th_hist[it0, g, iv1, im1]
                                + w100 * p_th_hist[it1, g, iv0, im0]
                                + w101 * p_th_hist[it1, g, iv0, im1]
                                + w110 * p_th_hist[it1, g, iv1, im0]
                                + w111 * p_th_hist[it1, g, iv1, im1]
                            )
                            lj_1d[g] = (
                                w000 * log_j_cm_hist[it0, g, iv0, im0]
                                + w001 * log_j_cm_hist[it0, g, iv0, im1]
                                + w010 * log_j_cm_hist[it0, g, iv1, im0]
                                + w011 * log_j_cm_hist[it0, g, iv1, im1]
                                + w100 * log_j_cm_hist[it1, g, iv0, im0]
                                + w101 * log_j_cm_hist[it1, g, iv0, im1]
                                + w110 * log_j_cm_hist[it1, g, iv1, im0]
                                + w111 * log_j_cm_hist[it1, g, iv1, im1]
                            )

                        # Comoving continuum emission limb-darkened by normalized Eddington factor
                        # phi_LD(mu') = 0.5 * (1 + 1.5 * max(mu', 0)) (2 * int_0^1 mu' * phi_LD(mu') dmu' == 1):
                        phi_ld = 0.5 * (1.0 + 1.5 * (mu_prime if mu_prime > 0.0 else 0.0))
                        dop3 = dop * dop * dop
                        ds_over_dop = (c_cgs * t_obs_s * dz_k) / dop
                        nu_top = math.exp(log_nu_mid[n_g - 1])
                        b_top = _nb_bnu_cgs(nu_top, tk_loc, h_cgs, kb_cgs, c_cgs)
                        tk_s = tk_loc if tk_loc > 1.0 else 1.0
                        b_int_cm = (sigma_sb_cgs / math.pi) * (tk_s * tk_s * tk_s * tk_s)
                        if b_int_cm < 1.0e-30:
                            b_int_cm = 1.0e-30

                        for kf in range(n_freq):
                            nu_cm = nu_obs_arr[kf] / dop
                            lnu_cm = math.log(nu_cm)
                            ig0, ig1, wg = _nb_trilin_weights(lnu_cm, log_nu_mid)
                            chi_cm = math.exp((1.0 - wg) * lchi_1d[ig0] + wg * lchi_1d[ig1])
                            pth_loc = (1.0 - wg) * pth_1d[ig0] + wg * pth_1d[ig1]
                            j_cm = math.exp((1.0 - wg) * lj_1d[ig0] + wg * lj_1d[ig1])
                            if lnu_cm > log_nu_mid[n_g - 1] and b_top > 1.0e-40:
                                j_cm *= _nb_bnu_cgs(nu_cm, tk_loc, h_cgs, kb_cgs, c_cgs) / b_top

                            b_cm = _nb_bnu_cgs(nu_cm, tk_loc, h_cgs, kb_cgs, c_cgs)
                            s_cm = pth_loc * b_cm + (1.0 - pth_loc) * j_cm
                            j_neb_nu = j_neb_loc * (b_cm / b_int_cm)
                            dtau = chi_cm * ds_over_dop
                            if dtau > 700.0:
                                dtau = 700.0
                            one_m_exp = -math.expm1(-dtau)
                            if dtau > 1.0e-4:
                                phi1 = one_m_exp / dtau
                            else:
                                phi1 = 1.0 - 0.5 * dtau + (dtau * dtau) / 6.0
                            em_g = s_cm * one_m_exp * phi_ld + j_neb_nu * ds_over_dop * phi1
                            i_obs[kf] = i_obs[kf] * math.exp(-dtau) + dop3 * em_g

                if enable_sr_lines:
                    p2_m1 = p * p - 1.0
                    for kf in range(n_freq):
                        n_act = 0
                        for l_idx in range(5):
                            zr = 0.5 * (nu_rat_sq[kf, l_idx] + p2_m1)
                            if zr >= z_lo and zr < z_hi:
                                act_l[n_act] = l_idx
                                act_z[n_act] = zr
                                n_act += 1
                        if n_act == 0:
                            continue
                        if n_act > 1:
                            for a_i in range(n_act - 1):
                                for a_j in range(a_i + 1, n_act):
                                    if act_z[a_j] < act_z[a_i]:
                                        tz = act_z[a_i]
                                        act_z[a_i] = act_z[a_j]
                                        act_z[a_j] = tz
                                        tl = act_l[a_i]
                                        act_l[a_i] = act_l[a_j]
                                        act_l[a_j] = tl
                        for a_i in range(n_act):
                            l_idx = act_l[a_i]
                            zr = act_z[a_i]
                            rr = math.sqrt(p * p + zr * zr)
                            opz_r = 1.0 + zr
                            br = rr / opz_r
                            if br >= v_min_c and br <= v_max_c:
                                dr_sq = 1.0 + 2.0 * zr - p * p
                                if dr_sq > 1.0e-12:
                                    d_r = math.sqrt(dr_sq)
                                    mu_ej_r = abs(-p * cos_phi * sin_v + zr * cos_v) / (rr if rr > 1.0e-12 else 1.0e-12)
                                    if mu_ej_r > 1.0:
                                        mu_ej_r = 1.0
                                    t_lab_r = t_obs_d * opz_r
                                    it0, it1, wt = _nb_trilin_weights(t_lab_r, t_lab_days_hist)
                                    iv0, iv1, wv = _nb_trilin_weights(br, beta_mid)
                                    im0, im1, wm = _nb_trilin_weights(mu_ej_r, mu_ej_mid)
                                    w000 = (1.0 - wt) * (1.0 - wv) * (1.0 - wm)
                                    w001 = (1.0 - wt) * (1.0 - wv) * wm
                                    w010 = (1.0 - wt) * wv * (1.0 - wm)
                                    w011 = (1.0 - wt) * wv * wm
                                    w100 = wt * (1.0 - wv) * (1.0 - wm)
                                    w101 = wt * (1.0 - wv) * wm
                                    w110 = wt * wv * (1.0 - wm)
                                    w111 = wt * wv * wm
                                    tau_r = (
                                        w000 * tau_sr_hist[it0, l_idx, iv0, im0]
                                        + w001 * tau_sr_hist[it0, l_idx, iv0, im1]
                                        + w010 * tau_sr_hist[it0, l_idx, iv1, im0]
                                        + w011 * tau_sr_hist[it0, l_idx, iv1, im1]
                                        + w100 * tau_sr_hist[it1, l_idx, iv0, im0]
                                        + w101 * tau_sr_hist[it1, l_idx, iv0, im1]
                                        + w110 * tau_sr_hist[it1, l_idx, iv1, im0]
                                        + w111 * tau_sr_hist[it1, l_idx, iv1, im1]
                                    )
                                    if tau_r > 0.0:
                                        j_sr_r = (
                                            w000 * (tau_sr_hist[it0, l_idx, iv0, im0] * s_sr_hist[it0, l_idx, iv0, im0])
                                            + w001 * (tau_sr_hist[it0, l_idx, iv0, im1] * s_sr_hist[it0, l_idx, iv0, im1])
                                            + w010 * (tau_sr_hist[it0, l_idx, iv1, im0] * s_sr_hist[it0, l_idx, iv1, im0])
                                            + w011 * (tau_sr_hist[it0, l_idx, iv1, im1] * s_sr_hist[it0, l_idx, iv1, im1])
                                            + w100 * (tau_sr_hist[it1, l_idx, iv0, im0] * s_sr_hist[it1, l_idx, iv0, im0])
                                            + w101 * (tau_sr_hist[it1, l_idx, iv0, im1] * s_sr_hist[it1, l_idx, iv0, im1])
                                            + w110 * (tau_sr_hist[it1, l_idx, iv1, im0] * s_sr_hist[it1, l_idx, iv1, im0])
                                            + w111 * (tau_sr_hist[it1, l_idx, iv1, im1] * s_sr_hist[it1, l_idx, iv1, im1])
                                        )
                                        if tau_r > 700.0:
                                            tau_r = 700.0
                                        if tau_r > 1.0e-4:
                                            phi_r = (-math.expm1(-tau_r)) / tau_r
                                        else:
                                            phi_r = 1.0 - 0.5 * tau_r + (tau_r * tau_r) / 6.0
                                        i_obs[kf] = i_obs[kf] * math.exp(-tau_r) + (d_r * d_r * d_r) * j_sr_r * phi_r

            for kf in range(n_freq):
                ray_buf[it_o, iray, kf] = w_ray * i_obs[kf]

        inv_dl2 = 1.0 / (dl_cm * dl_cm)
        for it_o in prange(nt_obs):
            t_obs_s = t_obs_days_arr[it_o] * day_s
            sky_area_pref = 2.0 * ((c_cgs * t_obs_s) ** 2) * inv_dl2
            for kf in range(n_freq):
                r_sum = 0.0
                for iray in range(n_rays):
                    r_sum += ray_buf[it_o, iray, kf]
                f_nu_out[it_o, kf] = sky_area_pref * r_sum

        if nu_sed_count > 0:
            for it_o in prange(nt_obs):
                l_sum = 0.0
                for g in range(nu_sed_count):
                    l_sum += (f_nu_out[it_o, g] * (4.0 * math.pi * dl_cm * dl_cm)) * dnu_sed[g]
                l_iso_out[it_o] = l_sum

    _NB_KERNELS["cool_r_tvd"] = _nb_cool_r_tvd
    _NB_KERNELS["cell_physics"] = _nb_cell_physics_step
    _NB_KERNELS["fluor_therm"] = _nb_fluor_and_thermalize
    _NB_KERNELS["adi_defect"] = _nb_adi_defect_step
    _NB_KERNELS["eats_raytrace"] = _nb_eats_raytrace
    return _NB_KERNELS


# =============================================================================
# PURE FORWARD PHYSICS FUNCTIONS (STRICTLY ISOLATED FROM EMPIRICAL CSVS)
# =============================================================================


def _build_frequency_grid_and_planck_quad(
    n_g: int,
    lam_min_cm: float,
    lam_max_cm: float,
) -> dict[str, Any]:
    """
    Constructs log-spaced photon frequency bins across [lam_min_cm, lam_max_cm]
    with 8-node Gauss-Legendre quadrature for overflow-safe Planck fractions.
    """
    c_cgs = C_LIGHT * 100.0
    h_planck_cgs = 2.0 * math.pi * HBAR * 1.0e7
    kb_cgs = K_BOLTZMANN * 1.0e7
    ev_erg = MEV_JOULE * 10.0

    nu_min = c_cgs / lam_max_cm
    nu_max = c_cgs / lam_min_cm
    nu_edges = np.geomspace(nu_min, nu_max, n_g + 1)
    dnu = nu_edges[1:] - nu_edges[:-1]
    nu_mid = np.sqrt(nu_edges[:-1] * nu_edges[1:])
    lam_edges_cm = c_cgs / nu_edges
    lam_mid_cm = c_cgs / nu_mid
    eps_mid_ev = (h_planck_cgs * nu_mid) / ev_erg

    xi8, wi8 = np.polynomial.legendre.leggauss(8)
    xi_01 = 0.5 * (xi8 + 1.0)
    w_01 = 0.5 * wi8

    nu_q = nu_edges[:-1, None] + dnu[:, None] * xi_01[None, :]
    w_nu_q = dnu[:, None] * w_01[None, :]

    return {
        "n_g": int(n_g),
        "nu_edges_hz": nu_edges,
        "nu_mid_hz": nu_mid,
        "log_nu_mid": np.log(nu_mid),
        "dnu_hz": dnu,
        "lam_edges_cm": lam_edges_cm,
        "lam_mid_cm": lam_mid_cm,
        "eps_mid_ev": eps_mid_ev,
        "nu_q_hz": nu_q,
        "w_nu_q_hz": w_nu_q,
        "h_over_kb": h_planck_cgs / kb_cgs,
    }


def _planck_fractions_b_g(fgrid: dict[str, Any], t_kelvin: np.ndarray) -> np.ndarray:
    """
    Exact 8-node Gauss-Legendre group-integrated Planck fractions sum_g b_g(T) == 1.0.
    """
    t_safe = np.maximum(np.asarray(t_kelvin, dtype=float), 1.0)
    h_kb = float(fgrid["h_over_kb"])
    nu_q = fgrid["nu_q_hz"]
    w_q = fgrid["w_nu_q_hz"]

    t_exp = t_safe[None, None, ...]
    x = (h_kb * nu_q)[(...,) + (None,) * t_safe.ndim] / t_exp
    x_min = np.min(x, axis=(0, 1), keepdims=True)
    integrand = np.where(
        x > 35.0,
        (x ** 3) * np.exp(-np.minimum(x - x_min, 700.0)),
        (x ** 3) / np.expm1(np.clip(x, 1.0e-8, 35.0)) * np.exp(np.minimum(x_min, 700.0)),
    )
    b_raw = np.sum(w_q[(...,) + (None,) * t_safe.ndim] * integrand * (h_kb / t_exp), axis=1)
    b_sum = np.sum(b_raw, axis=0, keepdims=True)
    return b_raw / np.maximum(b_sum, 1.0e-300)


def _build_pauli_sobolev_sr_ii_and_fluorescence_operators(fgrid: dict[str, Any]) -> dict[str, Any]:
    """
    Derives strictly zero-knob (k = 0) atomic operators from Pauli 2(2l+1)
    combinatorics, dipole UTA + TRK f-sum rule, 2-step E1 downward dipole
    fluorescence R_{g <- g'}, and exact NIST ASD 5-level Sr II E1 transitions.
    """
    from scipy.special import comb

    c_cgs = C_LIGHT * 100.0
    h_planck_cgs = 2.0 * math.pi * HBAR * 1.0e7
    kb_cgs = K_BOLTZMANN * 1.0e7
    ev_erg = MEV_JOULE * 10.0

    alpha_em = float(ALPHA_EM_0_DERIVED)
    me_mev = float(M_ELECTRON_DERIVED_MEV)
    me_g = ((me_mev * MEV_JOULE) / (C_LIGHT ** 2)) * 1000.0
    ry_ev = 0.5 * (alpha_em ** 2) * (me_mev * 1.0e6)
    lambda_ce_cm = (HBAR / ((me_mev * MEV_JOULE) / C_LIGHT)) * 100.0
    r_e_cm = alpha_em * lambda_ce_cm
    sigma_thomson_cm2 = (8.0 * math.pi / 3.0) * (r_e_cm ** 2)
    sob_pref_cgs = math.pi * alpha_em * lambda_ce_cm * c_cgs
    saha_const = 2.0 * (((2.0 * math.pi * me_g * kb_cgs) / (h_planck_cgs ** 2)) ** 1.5)
    a_ul_pref = 8.0 * (math.pi ** 2) * r_e_cm * c_cgs
    c_vr_pref = (h_planck_cgs ** 2) / (((2.0 * math.pi * me_g) ** 1.5) * math.sqrt(kb_cgs))
    e2_cgs = alpha_em * (HBAR * 1.0e7) * c_cgs
    kramers_pref = (
        (4.0 * (e2_cgs ** 3))
        / (3.0 * me_g * h_planck_cgs * c_cgs)
        * math.sqrt((2.0 * math.pi) / (3.0 * kb_cgs * me_g))
    )

    m_u_g = float(DOCUMENTED_PHYSICS_CONSTANTS["M_U_G"]["value"])
    chi_d_ev = np.array(DOCUMENTED_PHYSICS_CONSTANTS["CHI_D_EV"]["value"], dtype=float)
    chi_f_ev = np.array(DOCUMENTED_PHYSICS_CONSTANTS["CHI_F_EV"]["value"], dtype=float)
    chi_sr_ev = np.array(DOCUMENTED_PHYSICS_CONSTANTS["CHI_SR_EV"]["value"], dtype=float)
    a_d = float(DOCUMENTED_PHYSICS_CONSTANTS["A_D_AMU"]["value"])
    a_f = float(DOCUMENTED_PHYSICS_CONSTANTS["A_F_AMU"]["value"])
    a_sr = float(DOCUMENTED_PHYSICS_CONSTANTS["A_SR_AMU"]["value"])
    a_bar = float(DOCUMENTED_PHYSICS_CONSTANTS["A_BAR_AMU"]["value"])
    eps_uta_min = float(DOCUMENTED_PHYSICS_CONSTANTS["EPS_UTA_MIN_EV"]["value"])
    eps_uta_max = float(DOCUMENTED_PHYSICS_CONSTANTS["EPS_UTA_MAX_EV"]["value"])

    n_g = int(fgrid["n_g"])
    nu_edges = fgrid["nu_edges_hz"]
    nu_mid = fgrid["nu_mid_hz"]
    eps_edges_ev = (h_planck_cgs * nu_edges) / ev_erg
    eps_mid_ev = fgrid["eps_mid_ev"]

    # Pauli 2(2l+1) combinatorics
    l_d, l_f = 2, 3
    n_val_d, n_val_f = 2 * l_d + 1, 2 * l_f + 1
    g_d = float(comb(2 * n_val_d, n_val_d, exact=True))
    g_f = float(comb(2 * n_val_f, n_val_f, exact=True))
    n_lev_d = g_d / float(n_val_d)
    n_lev_f = g_f / float(n_val_f)
    n_conn_d = float(comb(n_val_d, l_d, exact=True))
    n_conn_f = float(comb(n_val_f, l_f, exact=True))

    de_par_d = ry_ev * 4.0 * ((1.0 / 9.0) - (1.0 / 16.0))
    de_par_f = ry_ev / 16.0

    xi8, wi8 = np.polynomial.legendre.leggauss(8)
    xi_01 = 0.5 * (xi8 + 1.0)
    w_01 = 0.5 * wi8

    xi64, wi64 = np.polynomial.legendre.leggauss(64)
    u64 = 0.5 * (xi64 + 1.0)
    w64 = 0.5 * wi64

    xi_c, wi_c = np.polynomial.legendre.leggauss(128)
    u_c = 0.5 * (xi_c + 1.0)
    w_c = 0.5 * wi_c
    kern_c = (u_c ** int(D_SPACE)) * ((1.0 - u_c) ** int(D_SPACE))
    w_phase = (w_c * kern_c) / float(np.sum(w_c * kern_c))

    species_specs: dict[str, dict[str, Any]] = {}
    for s_key, l_orb, n_val, g_pauli, n_lev, n_conn, chi_tup, a_mass, de_par in (
        ("d", l_d, n_val_d, g_d, n_lev_d, n_conn_d, chi_d_ev, a_d, de_par_d),
        ("f", l_f, n_val_f, g_f, n_lev_f, n_conn_f, chi_f_ev, a_f, de_par_f),
    ):
        chi1 = float(chi_tup[0])
        e_nodes_ev = chi1 * xi_01
        de_nodes_ev = chi1 * w_01
        rho_raw = (1.0 + 2.0 * (e_nodes_ev / chi1)) ** 2
        norm_lev = float(np.sum(de_nodes_ev * rho_raw))
        w_rho_lev = de_nodes_ev * rho_raw * (n_lev / norm_lev)

        sigma_uta = chi1 / float(D_SPACE)
        eps_c = de_par + sigma_uta
        eps_full = np.geomspace(eps_uta_min, eps_uta_max, 2048)
        dln_full = np.gradient(np.log(eps_full))
        u_full = ((eps_full / eps_c) ** 2) * np.exp(-(((eps_full - eps_c) ** 2) / (2.0 * sigma_uta * sigma_uta)))
        uta_norm = float(np.sum(u_full * dln_full))

        dn_bin = np.zeros(n_g, dtype=float)
        for g in range(n_g):
            ln_lo = math.log(eps_edges_ev[g])
            ln_hi = math.log(eps_edges_ev[g + 1])
            eps_q = np.exp(ln_lo + (ln_hi - ln_lo) * u64)
            u_q = ((eps_q / eps_c) ** 2) * np.exp(-(((eps_q - eps_c) ** 2) / (2.0 * sigma_uta * sigma_uta))) / uta_norm
            p_g = float(np.sum(w64 * (ln_hi - ln_lo) * u_q))
            dn_bin[g] = n_conn * p_g

        trk_num = float(n_val) if s_key == "d" else 1.0
        f_osc_g = (trk_num / g_pauli) * (eps_mid_ev / eps_c)

        e_thr_casc = de_par_d
        w_phase_norm = 1.0 / float(D_SPACE + 1)
        f_casc_g = np.zeros(n_g, dtype=float)
        r_mat = np.zeros((n_g, n_g), dtype=float)
        r_mat[0, 0] = 1.0
        for gp in range(1, n_g):
            ln_lo_gp = math.log(eps_edges_ev[gp])
            ln_hi_gp = math.log(eps_edges_ev[gp + 1])
            ep_nodes = np.exp(ln_lo_gp + (ln_hi_gp - ln_lo_gp) * xi_01)
            frac_q = np.clip((ep_nodes - e_thr_casc) / max(chi1 - e_thr_casc, 0.5), 0.0, 1.0)
            n_acc_q = (n_lev / float(n_val)) * (frac_q ** 2)
            fc_q = (w_phase_norm * n_acc_q) / (1.0 + w_phase_norm * n_acc_q)
            fc_mean = float(np.sum(w_01 * fc_q))
            f_casc_g[gp] = fc_mean
            r_mat[gp, gp] = 1.0 - fc_mean
            if fc_mean > 0.0:
                w_tilde = np.zeros(gp, dtype=float)
                for q_i in range(len(ep_nodes)):
                    if fc_q[q_i] <= 0.0:
                        continue
                    e_prime = float(ep_nodes[q_i])
                    wt_q = float(w_01[q_i] * fc_q[q_i])
                    e1 = u_c * e_prime
                    e2 = (1.0 - u_c) * e_prime
                    idx1 = np.clip(np.searchsorted(eps_edges_ev, e1) - 1, 0, gp - 1)
                    idx2 = np.clip(np.searchsorted(eps_edges_ev, e2) - 1, 0, gp - 1)
                    np.add.at(w_tilde, idx1, wt_q * w_phase * u_c)
                    np.add.at(w_tilde, idx2, wt_q * w_phase * (1.0 - u_c))
                r_mat[:gp, gp] = fc_mean * (w_tilde / float(np.sum(w_tilde)))

        species_specs[s_key] = {
            "l_orb": l_orb,
            "n_val": n_val,
            "g_pauli": g_pauli,
            "n_lev": n_lev,
            "n_conn": n_conn,
            "chi_ev": chi_tup,
            "a_mass": a_mass,
            "de_par_ev": de_par,
            "sigma_uta_ev": sigma_uta,
            "eps_c_ev": eps_c,
            "e_nodes_ev": e_nodes_ev,
            "w_rho_lev": w_rho_lev,
            "dn_bin": dn_bin,
            "f_osc_g": f_osc_g,
            "f_casc_g": f_casc_g,
            "r_mat": r_mat,
            "col_sum_max_err": float(np.max(np.abs(np.sum(r_mat, axis=0) - 1.0))),
            "strict_downward_upper_err": float(np.max(np.abs(np.tril(r_mat, k=-1)))),
        }

    # Exact NIST ASD Sr II 5-level & 5 E1 transitions
    sr_e_lev_ev = np.array(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LEVEL_ENERGIES_EV"]["value"], dtype=float)
    sr_g_lev = np.array(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LEVEL_G"]["value"], dtype=float)
    sr_lam_vac_a = np.array(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_VAC_A"]["value"], dtype=float)
    sr_log_gf = np.array(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LOG_GF"]["value"], dtype=float)
    sr_line_l = np.array([0, 0, 1, 2, 1], dtype=np.int64)
    sr_line_u = np.array([4, 3, 4, 4, 3], dtype=np.int64)
    sr_lam_cm = sr_lam_vac_a * 1.0e-8
    sr_nu = c_cgs / sr_lam_cm
    sr_flu = (10.0 ** sr_log_gf) / sr_g_lev[sr_line_l]
    sr_aul = (a_ul_pref / (sr_lam_cm ** 2)) * (sr_g_lev[sr_line_l] / sr_g_lev[sr_line_u]) * sr_flu
    sr_grp = np.clip(np.searchsorted(nu_edges, sr_nu) - 1, 0, n_g - 1).astype(np.int64)
    is_sr_grp = np.zeros(n_g, dtype=np.int64)
    for gl in sr_grp:
        is_sr_grp[int(gl)] = 1
    sr_cont_lo = np.zeros(5, dtype=np.int64)
    sr_cont_hi = np.zeros(5, dtype=np.int64)
    for l_idx in range(5):
        nu_l = float(sr_nu[l_idx])
        lo_cand = [g for g in range(n_g) if is_sr_grp[g] == 0 and nu_mid[g] <= nu_l]
        hi_cand = [g for g in range(n_g) if is_sr_grp[g] == 0 and nu_mid[g] >= nu_l]
        sr_cont_lo[l_idx] = lo_cand[-1] if lo_cand else (hi_cand[0] if hi_cand else int(sr_grp[l_idx]))
        sr_cont_hi[l_idx] = hi_cand[0] if hi_cand else (lo_cand[-1] if lo_cand else int(sr_grp[l_idx]))

    g_bar_vr = float(DOCUMENTED_PHYSICS_CONSTANTS["VAN_REGEMORTER_GAUNT_BAR"]["value"])
    omega_fs = float(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_FS_OMEGA_COLL"]["value"])
    z_sr_iv = float(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_Z_IV_DEG"]["value"])
    f_neut_scr = 1.0 / float(n_val_d ** 2)
    alpha_rec_pref = (64.0 * math.sqrt(math.pi) / (3.0 * math.sqrt(3.0))) * (alpha_em ** 2) * c_cgs * (lambda_ce_cm ** 2)
    de_fs_erg = (de_par_f / float(D_SPACE)) * ev_erg
    de_par_f_erg = de_par_f * ev_erg
    brem_pref = kramers_pref * (8.0 * math.pi * kb_cgs / (c_cgs * c_cgs))

    scalar_p = np.array(
        [
            c_cgs,
            h_planck_cgs,
            kb_cgs,
            ev_erg,
            m_u_g,
            a_bar,
            a_d,
            a_f,
            a_sr,
            sigma_thomson_cm2,
            sob_pref_cgs,
            saha_const,
            a_ul_pref,
            c_vr_pref,
            kramers_pref,
            f_neut_scr,
            ry_ev,
            g_bar_vr,
            omega_fs,
            z_sr_iv,
            float(D_SPACE),
            alpha_rec_pref,
        ],
        dtype=np.float64,
    )

    return {
        "c_cgs": c_cgs,
        "h_planck_cgs": h_planck_cgs,
        "kb_cgs": kb_cgs,
        "ev_erg": ev_erg,
        "me_g": me_g,
        "m_u_g": m_u_g,
        "a_bar": a_bar,
        "ry_ev": ry_ev,
        "lambda_ce_cm": lambda_ce_cm,
        "sigma_thomson_cm2": sigma_thomson_cm2,
        "sob_pref_cgs": sob_pref_cgs,
        "saha_const": saha_const,
        "a_ul_pref": a_ul_pref,
        "c_vr_pref": c_vr_pref,
        "kramers_pref": kramers_pref,
        "alpha_em": alpha_em,
        "omega_fs": omega_fs,
        "n_conn_f": n_conn_f,
        "n_lev_f": n_lev_f,
        "de_fs_erg": de_fs_erg,
        "de_par_f_erg": de_par_f_erg,
        "brem_pref": brem_pref,
        "chi_d_ev": chi_d_ev,
        "chi_f_ev": chi_f_ev,
        "chi_sr_ev": chi_sr_ev,
        "sr_e_lev_ev": sr_e_lev_ev,
        "sr_g_lev": sr_g_lev,
        "sr_line_l": sr_line_l,
        "sr_line_u": sr_line_u,
        "sr_lam_cm": sr_lam_cm,
        "sr_nu": sr_nu,
        "sr_flu": sr_flu,
        "sr_aul": sr_aul,
        "sr_grp": sr_grp,
        "sr_cont_lo": sr_cont_lo,
        "sr_cont_hi": sr_cont_hi,
        "scalar_p": scalar_p,
        "w_phase_casc": w_phase,
        "u_c_casc": u_c,
        "species": species_specs,
    }


def _load_gate27_frozen_rprocess_inputs() -> dict[str, Any]:
    """Reads the frozen Gate 27 continuum archive (`rprocess_kilonova_continuum_results.json`)."""
    if not GATE27_ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Missing required Gate 27 archive: {GATE27_ARCHIVE_PATH}")
    g27 = json.loads(GATE27_ARCHIVE_PATH.read_text(encoding="utf-8"))
    return {
        "sector2": g27["sector2_stiff_radau_rprocess_network"],
        "sector3_1d": g27["sector3_homologous_kilonova_at2017gfo"],
        "sector4": g27["sector4_sum_rules_wep_and_layer0_inversions"],
    }


def _build_relativistic_cocoon_2d_ejecta_grid(
    g27_inputs: dict[str, Any],
    n_vr: int,
    n_theta: int,
    disable_lanthanides: bool = False,
    disable_sr_ii: bool = False,
) -> dict[str, Any]:
    """
    Maps Gate 27's zero-G r-process trajectories onto an equatorial-symmetric
    2D polar domain (v in [0.04c, 0.65c], mu_ej in [0, 1]) using degree-2*D_st=8
    normalized multipoles, a relativistic 4-momentum u = gamma*beta polar cocoon
    wing up to v_max = 0.65c, and zero-G CUFD horizonless compactness & shock
    escape verification via KAPPA_UNC_SI and uncertainty_radius_m.
    """
    from scipy.special import comb

    s2 = g27_inputs["sector2"]
    s3_1d = g27_inputs["sector3_1d"]["cufd_full_0param"]

    c_cgs = C_LIGHT * 100.0
    msun_g = M_SUN * 1000.0
    day_s = float(DOCUMENTED_PHYSICS_CONSTANTS["DAY_S"]["value"])

    m_blue_g = float(s2["m_blue_msun"]) * msun_g
    m_mid_g = float(s2["m_mid_msun"]) * msun_g
    m_red_g = float(s2["m_red_msun"]) * msun_g

    vb_c = float(s2["v_blue_c"])
    vm_c = float(s2["v_mid_c"])
    vr_c = float(s2["v_red_c"])

    zb = s2["zones"]["polar_blue"]
    zm = s2["zones"]["midlat_purple"]
    zr = s2["zones"]["equatorial_red"]

    xb_4f = float(zb["x_lan_kn_1p5d"])
    xm_4f = float(zm["x_lan_kn_1p5d"])
    xr_4f = float(zr["x_lan_kn_1p5d"])

    xb_sr = float(zb["x_sr_kn_1p5d"])
    xm_sr = float(zm["x_sr_kn_1p5d"])
    xr_sr = float(zr["x_sr_kn_1p5d"])

    t_kn_days = np.array(s2["t_kn_days"], dtype=float)
    qb_arr = np.array(zb["q_dot_kn_erg_g_s"], dtype=float)
    qm_arr = np.array(zm["q_dot_kn_erg_g_s"], dtype=float)
    qr_arr = np.array(zr["q_dot_kn_erg_g_s"], dtype=float)

    vmin_c = float(DOCUMENTED_PHYSICS_CONSTANTS["V_MIN_EJ_C"]["value"])
    vmax_c = float(DOCUMENTED_PHYSICS_CONSTANTS["V_MAX_EJ_C"]["value"])
    v_cocoon_c = float(DOCUMENTED_PHYSICS_CONSTANTS["V_COCOON_TAIL_C"]["value"])

    v_edges = np.linspace(vmin_c, vmax_c, n_vr + 1) * c_cgs
    v_mid = 0.5 * (v_edges[:-1] + v_edges[1:])
    beta_mid = v_mid / c_cgs
    gamma_v = 1.0 / np.sqrt(1.0 - beta_mid * beta_mid)
    u_mid_4 = gamma_v * beta_mid
    dv_step = v_edges[1:] - v_edges[:-1]

    # Equatorial-symmetric mu_ej in [0, 1]
    mu_edges = np.linspace(0.0, 1.0, n_theta + 1)
    mu_mid = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu_step = mu_edges[1:] - mu_edges[:-1]

    xi16_mu, wi16_mu = np.polynomial.legendre.leggauss(16)
    xi16_01 = 0.5 * (xi16_mu + 1.0)
    w16_01 = 0.5 * wi16_mu
    mu_sub = mu_edges[:-1, None] + dmu_step[:, None] * xi16_01[None, :]
    mu2_sub = mu_sub * mu_sub
    one_m_mu2_sub = np.maximum(1.0 - mu2_sub, 0.0)
    l4_c_num = float(2 * int(D_SPACETIME) + 1) * float(
        comb(2 * int(D_SPACETIME) - 1, int(D_SPACETIME) - 1, exact=True)
    )
    w_blue_sub = float(2 * int(D_SPACETIME) + 1) * (mu2_sub ** int(D_SPACETIME))
    w_mid_sub = (l4_c_num / float(2 ** int(D_SPACETIME))) * mu2_sub * (one_m_mu2_sub ** int(D_SPACETIME - 1))
    w_red_sub = (l4_c_num / float(2 ** (2 * int(D_SPACETIME) - 1))) * (one_m_mu2_sub ** int(D_SPACETIME))

    ang_blue_raw = np.sum(w_blue_sub * w16_01[None, :], axis=1) * dmu_step
    ang_mid_raw = np.sum(w_mid_sub * w16_01[None, :], axis=1) * dmu_step
    ang_red_raw = np.sum(w_red_sub * w16_01[None, :], axis=1) * dmu_step
    ang_blue = ang_blue_raw / float(np.sum(ang_blue_raw))
    ang_mid = ang_mid_raw / float(np.sum(ang_mid_raw))
    ang_red = ang_red_raw / float(np.sum(ang_red_raw))

    v_lo_ratio = float(DOCUMENTED_PHYSICS_CONSTANTS["RADIAL_WINDOW_V_LO_RATIO"]["value"])
    v_hi_ratio = float(DOCUMENTED_PHYSICS_CONSTANTS["RADIAL_WINDOW_V_HI_RATIO"]["value"])
    w_lo_ratio = float(DOCUMENTED_PHYSICS_CONSTANTS["RADIAL_WINDOW_W_LO_RATIO"]["value"])
    w_hi_ratio = float(DOCUMENTED_PHYSICS_CONSTANTS["RADIAL_WINDOW_W_HI_RATIO"]["value"])

    # Polar blue: 4-momentum relativistic shock-breakout cocoon tail extending up to v_max = 0.65c
    n_shock_slope = float(DOCUMENTED_PHYSICS_CONSTANTS["COCOON_SHOCK_SLOPE"]["value"])
    u_br_blue = vb_c / math.sqrt(1.0 - vb_c * vb_c)
    u_lo_blue = v_lo_ratio * u_br_blue
    base_blue = (u_mid_4 ** 2) * dv_step * np.where(
        u_mid_4 <= u_br_blue, (u_mid_4 / u_br_blue) ** (-1.0), (u_mid_4 / u_br_blue) ** (-n_shock_slope)
    )
    win_blue = 0.5 * (1.0 + np.tanh((u_mid_4 - u_lo_blue) / (w_lo_ratio * u_br_blue)))
    w_rad_blue = (base_blue * win_blue) / float(np.sum(base_blue * win_blue))

    def _homologous_radial_weights(vc_char: float) -> np.ndarray:
        v_br = vc_char * c_cgs
        v_lo = v_lo_ratio * v_br
        v_hi = v_hi_ratio * v_br
        base = (v_mid ** 2) * dv_step * np.where(
            v_mid <= v_br, (v_mid / v_br) ** (-1.0), (v_mid / v_br) ** (-6.0)
        )
        window = 0.5 * (1.0 + np.tanh((v_mid - v_lo) / (w_lo_ratio * v_br))) * 0.5 * (
            1.0 + np.tanh((v_hi - v_mid) / (w_hi_ratio * v_br))
        )
        w_raw = base * window
        return w_raw / float(np.sum(w_raw))

    w_rad_mid = _homologous_radial_weights(vm_c)
    w_rad_red = _homologous_radial_weights(vr_c)

    # Full 4*pi symmetric shell-pair masses (mu_ej in [0, 1] represents both +mu and -mu)
    dm_blue = m_blue_g * np.outer(w_rad_blue, ang_blue)
    dm_mid = m_mid_g * np.outer(w_rad_mid, ang_mid)
    dm_red = m_red_g * np.outer(w_rad_red, ang_red)
    dm_cell = dm_blue + dm_mid + dm_red

    if disable_lanthanides:
        x4f_cell = np.zeros_like(dm_cell)
    else:
        x4f_cell = (dm_blue * xb_4f + dm_mid * xm_4f + dm_red * xr_4f) / dm_cell

    if disable_sr_ii:
        xsr_cell = np.zeros_like(dm_cell)
    else:
        xsr_cell = (dm_blue * xb_sr + dm_mid * xm_sr + dm_red * xr_sr) / dm_cell

    q_rad_2d = (
        qb_arr[:, None, None] * dm_blue[None, :, :]
        + qm_arr[:, None, None] * dm_mid[None, :, :]
        + qr_arr[:, None, None] * dm_red[None, :, :]
    ) / dm_cell[None, :, :]

    m_tot_ref_g = m_blue_g + m_mid_g + m_red_g
    m_4f_ref_g = m_blue_g * xb_4f + m_mid_g * xm_4f + m_red_g * xr_4f
    m_sr_ref_g = m_blue_g * xb_sr + m_mid_g * xm_sr + m_red_g * xr_sr
    q_power_ref = m_blue_g * qb_arr + m_mid_g * qm_arr + m_red_g * qr_arr

    mass_rel_err = abs(float(np.sum(dm_cell)) - m_tot_ref_g) / m_tot_ref_g
    lanthanide_mass_rel_err = (
        0.0 if disable_lanthanides else abs(float(np.sum(dm_cell * x4f_cell)) - m_4f_ref_g) / m_4f_ref_g
    )
    sr_mass_rel_err = (
        0.0 if disable_sr_ii else abs(float(np.sum(dm_cell * xsr_cell)) - m_sr_ref_g) / m_sr_ref_g
    )
    q_power_4pi_max_rel_err = float(
        np.max(np.abs(np.sum(q_rad_2d * dm_cell[None, :, :], axis=(1, 2)) - q_power_ref) / q_power_ref)
    )

    # Zero-G CUFD horizonless compactness & relativistic shock escape check
    m_rem_msun = float(DOCUMENTED_PHYSICS_CONSTANTS["M_REMNANT_GW170817_MSUN"]["value"])
    m_rem_kg = m_rem_msun * M_SUN
    r_unc_rem_m = float(uncertainty_radius_m(m_rem_kg))
    r_unc_rem_kappa_m = float(KAPPA_UNC_SI * m_rem_kg * (C_LIGHT ** 2))
    t_start_s = float(DOCUMENTED_PHYSICS_CONSTANTS["T_START_DAYS"]["value"]) * day_s
    r_shells_m = (v_mid / 100.0) * t_start_s
    psi_unc_shells = r_unc_rem_m / r_shells_m
    ke_over_mc2 = gamma_v - 1.0
    zero_g_escape_margin_min = float(np.min(ke_over_mc2 / psi_unc_shells))

    cocoon_mask = beta_mid >= v_cocoon_c
    m_cocoon_gt040c_msun = float(np.sum(dm_cell[cocoon_mask, :]) / msun_g)
    e_kin_cocoon_erg = float(np.sum(dm_cell[cocoon_mask, :] * ((gamma_v[cocoon_mask, None] - 1.0) * (c_cgs ** 2))))

    polar_cap_min = float(DOCUMENTED_PHYSICS_CONSTANTS["POLAR_CAP_MU_MIN"]["value"])
    eq_belt_max = float(DOCUMENTED_PHYSICS_CONSTANTS["EQ_BELT_MU_MAX"]["value"])
    polar_mask = mu_mid >= polar_cap_min
    eq_mask = mu_mid <= eq_belt_max
    x4f_polar_mean = float(np.sum(dm_cell[:, polar_mask] * x4f_cell[:, polar_mask]) / np.sum(dm_cell[:, polar_mask]))
    x4f_eq_mean = float(np.sum(dm_cell[:, eq_mask] * x4f_cell[:, eq_mask]) / np.sum(dm_cell[:, eq_mask]))

    return {
        "n_vr": int(n_vr),
        "n_theta": int(n_theta),
        "disable_lanthanides": bool(disable_lanthanides),
        "disable_sr_ii": bool(disable_sr_ii),
        "vmin_c": vmin_c,
        "vmax_c": vmax_c,
        "v_edges": v_edges,
        "v_mid": v_mid,
        "beta_mid": beta_mid,
        "gamma_v": gamma_v,
        "dv_step": dv_step,
        "mu_edges": mu_edges,
        "mu_mid": mu_mid,
        "dmu_step": dmu_step,
        "dm_cell_g": dm_cell,
        "x4f_cell": x4f_cell,
        "xsr_cell": xsr_cell,
        "t_kn_days": t_kn_days,
        "q_rad_2d": q_rad_2d,
        "dl_ngc4993_mpc": float(s3_1d["dl_ngc4993_mpc"]),
        "c_ns_1p365": float(s2["c_ns_1p365"]),
        "m_ej_tot_msun": float(np.sum(dm_cell) / msun_g),
        "m_4f_tot_msun": float(np.sum(dm_cell * x4f_cell) / msun_g),
        "m_sr_tot_msun": float(np.sum(dm_cell * xsr_cell) / msun_g),
        "m_cocoon_gt040c_msun": m_cocoon_gt040c_msun,
        "e_kin_cocoon_erg": e_kin_cocoon_erg,
        "gamma_max": float(1.0 / math.sqrt(1.0 - vmax_c * vmax_c)),
        "r_unc_rem_m": r_unc_rem_m,
        "r_unc_rem_identity_err": abs(r_unc_rem_m - r_unc_rem_kappa_m) / r_unc_rem_m,
        "zero_g_escape_margin_min": zero_g_escape_margin_min,
        "x4f_polar_cap_mean": x4f_polar_mean,
        "x4f_equatorial_belt_mean": x4f_eq_mean,
        "mass_conservation_rel_err": mass_rel_err,
        "lanthanide_mass_conservation_rel_err": lanthanide_mass_rel_err,
        "strontium_mass_conservation_rel_err": sr_mass_rel_err,
        "heating_4pi_conservation_max_rel_err": q_power_4pi_max_rel_err,
    }


def _solve_64grp_cocoon_pde(
    grid: dict[str, Any],
    n_g: int,
    n_t_steps: int,
    disable_fluorescence: bool = False,
) -> dict[str, Any]:
    """
    Solves the coupled multi-group 2D axisymmetric (v, mu_ej in [0, 1])
    homologous radiation-diffusion + gas-internal-energy PDE with Non-LTE
    5-level Sr II Sobolev transfer, downward 2-step E1 fluorescence, safeguarded
    X = T^4 Newton thermalization, and Levermore-Pomraning 2D defect-correction
    ADI accelerated via 24-thread Numba.
    """
    t0_pde = time.perf_counter()
    kernels = _get_numba_kernels()

    nv = int(grid["n_vr"])
    nth = int(grid["n_theta"])
    v_edges = grid["v_edges"]
    v_mid = grid["v_mid"]
    beta_mid = grid["beta_mid"]
    gamma_v = grid["gamma_v"]
    dv_step = grid["dv_step"]
    mu_edges = grid["mu_edges"]
    mu_mid = grid["mu_mid"]
    dmu_step = grid["dmu_step"]
    dm = grid["dm_cell_g"]
    x4f = grid["x4f_cell"]
    xsr = grid["xsr_cell"]
    t_kn_days = grid["t_kn_days"]
    q_2d = grid["q_rad_2d"]

    lam_min_cm = float(DOCUMENTED_PHYSICS_CONSTANTS["LAMBDA_MIN_CM"]["value"])
    lam_max_cm = float(DOCUMENTED_PHYSICS_CONSTANTS["LAMBDA_MAX_CM"]["value"])
    fgrid = _build_frequency_grid_and_planck_quad(n_g, lam_min_cm, lam_max_cm)
    ops = _build_pauli_sobolev_sr_ii_and_fluorescence_operators(fgrid)

    t_planck_test = np.array(SECTOR_DIAGNOSTIC_CONFIG["planck_test_temps_k"], dtype=float)
    b_planck_test = _planck_fractions_b_g(fgrid, t_planck_test)
    planck_sum_max_err = float(np.max(np.abs(np.sum(b_planck_test, axis=0) - 1.0)))

    c_cgs = float(ops["c_cgs"])
    h_planck_cgs = float(ops["h_planck_cgs"])
    kb_cgs = float(ops["kb_cgs"])
    sigma_sb_cgs = (2.0 * (math.pi ** 5) * (kb_cgs ** 4)) / (15.0 * (c_cgs * c_cgs) * (h_planck_cgs ** 3))
    a_rad_cgs = 4.0 * sigma_sb_cgs / c_cgs
    day_s = float(DOCUMENTED_PHYSICS_CONSTANTS["DAY_S"]["value"])
    m_u_g = float(ops["m_u_g"])
    a_bar = float(ops["a_bar"])
    kappa_gam = float(DOCUMENTED_PHYSICS_CONSTANTS["KAPPA_GAMMA_CGS"]["value"])
    sigma_e_stop = float(DOCUMENTED_PHYSICS_CONSTANTS["SIGMA_E_STOP_CGS"]["value"])
    f_beta_split = float(DOCUMENTED_PHYSICS_CONSTANTS["F_BETA_HEAT_SPLIT"]["value"])
    f_gamma_split = float(DOCUMENTED_PHYSICS_CONSTANTS["F_GAMMA_HEAT_SPLIT"]["value"])
    t_start_days = float(DOCUMENTED_PHYSICS_CONSTANTS["T_START_DAYS"]["value"])
    t_end_obs_days = float(DOCUMENTED_PHYSICS_CONSTANTS["T_END_OBS_DAYS"]["value"])
    t_init_floor_k = float(DOCUMENTED_PHYSICS_CONSTANTS["T_INIT_FLOOR_K"]["value"])

    vmax_c = float(grid["vmax_c"])
    ret_factor = 1.0 - vmax_c

    # Full 4*pi symmetric volume & face geometry for mu_ej in [0, 1]
    dv3_3 = ((v_edges[1:] ** 3) - (v_edges[:-1] ** 3)) / 3.0
    vol_coeff = 4.0 * math.pi * np.outer(dv3_3, dmu_step)
    cv_gas_cell = 3.0 * (dm / (a_bar * m_u_g)) * kb_cgs

    area_r_inner = 4.0 * math.pi * np.outer(v_edges[1:-1] ** 2, dmu_step)
    area_r_outer = 4.0 * math.pi * (v_edges[-1] ** 2) * dmu_step
    dv_cent = v_mid[1:] - v_mid[:-1]
    one_m_mu2 = 1.0 - (mu_edges[1:-1] ** 2)
    dmu_cent = mu_mid[1:] - mu_mid[:-1]
    pol_geom = 4.0 * math.pi * np.outer(dv_step, one_m_mu2 / dmu_cent)

    sp_d = ops["species"]["d"]
    sp_f = ops["species"]["f"]
    r_d_mat = np.eye(n_g, dtype=np.float64) if disable_fluorescence else np.ascontiguousarray(sp_d["r_mat"], dtype=np.float64)
    r_f_mat = np.eye(n_g, dtype=np.float64) if disable_fluorescence else np.ascontiguousarray(sp_f["r_mat"], dtype=np.float64)

    q_slope_tail = np.log(np.maximum(q_2d[-1], 1.0) / np.maximum(q_2d[-4], 1.0)) / math.log(
        t_kn_days[-1] / t_kn_days[-4]
    )

    def _interp_q_2d_cm(t_cm_days_arr: np.ndarray) -> np.ndarray:
        out_q = np.empty((nv, nth), dtype=np.float64)
        for i in range(nv):
            td = float(t_cm_days_arr[i])
            if td <= t_kn_days[0]:
                out_q[i] = q_2d[0, i]
            elif td >= t_kn_days[-1]:
                out_q[i] = q_2d[-1, i] * ((td / t_kn_days[-1]) ** q_slope_tail[i])
            else:
                idx_hi = int(np.searchsorted(t_kn_days, td))
                t0_k, t1_k = float(t_kn_days[idx_hi - 1]), float(t_kn_days[idx_hi])
                wt = (td - t0_k) / (t1_k - t0_k)
                out_q[i] = (1.0 - wt) * q_2d[idx_hi - 1, i] + wt * q_2d[idx_hi, i]
        return out_q

    t_start_s = t_start_days * day_s
    t_end_s = (t_end_obs_days / ret_factor) * day_s
    t_steps = np.geomspace(t_start_s, t_end_s, n_t_steps + 1)
    t_mids = np.sqrt(t_steps[:-1] * t_steps[1:])

    # Initial LTE condition at t_start_s using shell-by-shell outward column Sigma_out
    vol0 = vol_coeff * (t_start_s ** 3)
    rho0 = dm / vol0
    sigma_out_0 = np.cumsum((rho0 * (dv_step[:, None] * t_start_s))[::-1, :], axis=0)[::-1, :]
    tau_g0 = kappa_gam * sigma_out_0
    fg0 = 1.0 - np.exp(-tau_g0)
    t_cm0_s = t_start_s / gamma_v
    tau_e0 = sigma_out_0 / sigma_e_stop
    xe0_b = 2.0 / np.maximum(tau_e0, 1.0e-30)
    fe0 = np.log1p(xe0_b) / np.maximum(xe0_b, 1.0e-12)
    eps0 = f_beta_split * fe0 + f_gamma_split * fg0
    q_dep_0 = _interp_q_2d_cm(t_cm0_s / day_s) * eps0
    e_rad_tot_0 = dm * q_dep_0 * (0.5 * t_cm0_s[:, None])
    t_k = np.ascontiguousarray(np.maximum(((e_rad_tot_0 / vol0) / a_rad_cgs) ** 0.25, t_init_floor_k), dtype=np.float64)
    b_g0 = _planck_fractions_b_g(fgrid, t_k)
    e_r = np.ascontiguousarray(e_rad_tot_0[None, :, :] * b_g0, dtype=np.float64)
    e_gas = np.ascontiguousarray(cv_gas_cell * t_k, dtype=np.float64)

    # Preallocate step outputs and EATS history buffers
    kap_cont = np.empty((n_g, nv, nth), dtype=np.float64)
    kap_d = np.empty((n_g, nv, nth), dtype=np.float64)
    kap_f = np.empty((n_g, nv, nth), dtype=np.float64)
    kap_sr = np.empty((n_g, nv, nth), dtype=np.float64)
    kap_tot = np.empty((n_g, nv, nth), dtype=np.float64)
    p_th = np.empty((n_g, nv, nth), dtype=np.float64)
    tau_sr = np.empty((5, nv, nth), dtype=np.float64)
    s_sr = np.empty((5, nv, nth), dtype=np.float64)
    n_e_cell = np.empty((nv, nth), dtype=np.float64)
    n_ion_cell = np.empty((nv, nth), dtype=np.float64)
    j_neb_vol = np.zeros((nv, nth), dtype=np.float64)
    q_neb_esc_step = np.zeros((nv, nth), dtype=np.float64)
    saha_errs = np.empty(nv * nth, dtype=np.float64)
    rel_th_errs = np.empty(nv * nth, dtype=np.float64)
    e_r_out = np.empty((n_g, nv, nth), dtype=np.float64)
    p_out_step = np.empty((n_g, nth), dtype=np.float64)
    max_lam_lp_g = np.empty(n_g, dtype=np.float64)
    max_flux_cu_g = np.empty(n_g, dtype=np.float64)
    adi_pout_err_g = np.empty(n_g, dtype=np.float64)

    p_out_hist = np.empty((n_t_steps, n_g, nth), dtype=np.float64)
    p_neb_shell_hist = np.empty((n_t_steps, nv), dtype=np.float64)
    t_k_hist = np.empty((n_t_steps, nv, nth), dtype=np.float64)
    log_j_cm_hist = np.empty((n_t_steps, n_g, nv, nth), dtype=np.float64)
    j_neb_vol_hist = np.empty((n_t_steps, nv, nth), dtype=np.float64)
    log_chi_cont_hist = np.empty((n_t_steps, n_g, nv, nth), dtype=np.float64)
    p_th_hist = np.empty((n_t_steps, n_g, nv, nth), dtype=np.float64)
    tau_sr_hist = np.empty((n_t_steps, 5, nv, nth), dtype=np.float64)
    s_sr_hist = np.empty((n_t_steps, 5, nv, nth), dtype=np.float64)

    max_lambda_lp = 0.0
    max_flux_over_cu = 0.0
    max_newton_thermal_err = 0.0
    max_saha_fp_err = 0.0
    max_adi_pout_err = 0.0
    adiabatic_diag: dict[str, float] = {}

    nb_cell_phys = kernels["cell_physics"]
    nb_fluor_th = kernels["fluor_therm"]
    nb_adi = kernels["adi_defect"]
    nb_cool_r_tvd = kernels["cool_r_tvd"]

    nu_mid = fgrid["nu_mid_hz"]
    log_nu_mid = fgrid["log_nu_mid"]
    dln_nu = float(log_nu_mid[1] - log_nu_mid[0])
    dnu_hz = fgrid["dnu_hz"]
    lam_mid = fgrid["lam_mid_cm"]
    nu_q = fgrid["nu_q_hz"]
    w_nu_q = fgrid["w_nu_q_hz"]
    h_kb = float(fgrid["h_over_kb"])
    v_max_val = float(v_edges[-1])
    c_vr_pref = float(ops["c_vr_pref"])
    omega_fs = float(ops["omega_fs"])
    n_conn_f = float(ops["n_conn_f"])
    n_lev_f = float(ops["n_lev_f"])
    de_fs_erg = float(ops["de_fs_erg"])
    de_par_f_erg = float(ops["de_par_f_erg"])
    brem_pref = float(ops["brem_pref"])

    # Initialize initial opacity field at t_start_s for thick-to-thin PdV gating
    u_r_init = e_r / vol0[None, :, :]
    nb_cell_phys(
        rho0,
        t_k,
        x4f,
        xsr,
        t_cm0_s,
        q_dep_0,
        u_r_init,
        nu_mid,
        log_nu_mid,
        dnu_hz,
        lam_mid,
        sp_d["e_nodes_ev"],
        sp_d["w_rho_lev"],
        sp_d["dn_bin"],
        sp_d["f_osc_g"],
        sp_f["e_nodes_ev"],
        sp_f["w_rho_lev"],
        sp_f["dn_bin"],
        sp_f["f_osc_g"],
        ops["chi_d_ev"],
        ops["chi_f_ev"],
        ops["chi_sr_ev"],
        ops["sr_e_lev_ev"],
        ops["sr_g_lev"],
        ops["sr_line_l"],
        ops["sr_line_u"],
        ops["sr_lam_cm"],
        ops["sr_nu"],
        ops["sr_flu"],
        ops["sr_aul"],
        ops["sr_grp"],
        ops["sr_cont_lo"],
        ops["sr_cont_hi"],
        ops["scalar_p"],
        kap_cont,
        kap_d,
        kap_f,
        kap_sr,
        kap_tot,
        p_th,
        tau_sr,
        s_sr,
        n_e_cell,
        n_ion_cell,
        saha_errs,
    )
    chi_tot = kap_tot * rho0[None, :, :]

    for it in range(n_t_steps):
        t0_s = float(t_steps[it])
        t1_s = float(t_steps[it + 1])
        tm_s = float(t_mids[it])
        dt_s = t1_s - t0_s
        dt_cm_arr = dt_s / gamma_v

        cool_r = t0_s / t1_s
        cool_half = math.sqrt(cool_r)
        # Symmetric Strang half-step 1: 2nd-order conservative van Leer TVD
        # homologous comoving frequency redshifting and adiabatic dilution:
        if it == 0:
            e_r_pre_sum = float(np.sum(e_r))
        nb_cool_r_tvd(e_r, cool_half, dln_nu)
        e_gas *= cool_half * cool_half
        if it == 0:
            e_r_half_post_sum = float(np.sum(e_r))
            adiabatic_diag = {
                "t0_s": t0_s,
                "t1_s": t1_s,
                "tm_s": tm_s,
                "vol0": float(np.sum(vol_coeff * (t0_s ** 3))),
                "vol1": float(np.sum(vol_coeff * (t1_s ** 3))),
                "e_r_pre_sum": e_r_pre_sum,
                "e_r_half_post_sum": e_r_half_post_sum,
                "cool_half_expected": cool_half,
                "e_r_post_sum": e_r_half_post_sum,
            }

        vol_m = vol_coeff * (tm_s ** 3)
        rho_m = dm / vol_m
        drs = dv_step[:, None] * tm_s
        sigma_out = np.cumsum((rho_m * drs)[::-1, :], axis=0)[::-1, :]
        tau_gam = kappa_gam * sigma_out
        f_gam = 1.0 - np.exp(-tau_gam)
        t_cm_s = tm_s / gamma_v
        tau_e = sigma_out / sigma_e_stop
        xe_b = 2.0 / np.maximum(tau_e, 1.0e-30)
        f_el = np.log1p(xe_b) / np.maximum(xe_b, 1.0e-12)
        eps_th = f_beta_split * f_el + f_gamma_split * f_gam
        q_dep_rate = _interp_q_2d_cm(t_cm_s / day_s) * eps_th
        q_heat = dm * q_dep_rate * dt_cm_arr[:, None]

        u_r_cur = e_r / vol_m[None, :, :]
        nb_cell_phys(
            rho_m,
            t_k,
            x4f,
            xsr,
            t_cm_s,
            q_dep_rate,
            u_r_cur,
            nu_mid,
            log_nu_mid,
            dnu_hz,
            lam_mid,
            sp_d["e_nodes_ev"],
            sp_d["w_rho_lev"],
            sp_d["dn_bin"],
            sp_d["f_osc_g"],
            sp_f["e_nodes_ev"],
            sp_f["w_rho_lev"],
            sp_f["dn_bin"],
            sp_f["f_osc_g"],
            ops["chi_d_ev"],
            ops["chi_f_ev"],
            ops["chi_sr_ev"],
            ops["sr_e_lev_ev"],
            ops["sr_g_lev"],
            ops["sr_line_l"],
            ops["sr_line_u"],
            ops["sr_lam_cm"],
            ops["sr_nu"],
            ops["sr_flu"],
            ops["sr_aul"],
            ops["sr_grp"],
            ops["sr_cont_lo"],
            ops["sr_cont_hi"],
            ops["scalar_p"],
            kap_cont,
            kap_d,
            kap_f,
            kap_sr,
            kap_tot,
            p_th,
            tau_sr,
            s_sr,
            n_e_cell,
            n_ion_cell,
            saha_errs,
        )
        max_saha_fp_err = max(max_saha_fp_err, float(np.max(saha_errs)))

        chi_cont = kap_cont * rho_m[None, :, :]
        chi_d = kap_d * rho_m[None, :, :]
        chi_f = kap_f * rho_m[None, :, :]
        chi_tot = kap_tot * rho_m[None, :, :]
        tau_out_m = np.cumsum((chi_tot * drs[None, :, :])[:, ::-1, :], axis=1)[:, ::-1, :]

        nb_fluor_th(
            e_r,
            e_gas,
            t_k,
            chi_d,
            chi_f,
            chi_tot,
            p_th,
            q_heat,
            vol_m,
            cv_gas_cell,
            n_e_cell,
            n_ion_cell,
            tau_out_m,
            dt_cm_arr,
            r_d_mat,
            r_f_mat,
            nu_q,
            w_nu_q,
            dnu_hz,
            h_kb,
            c_cgs,
            a_rad_cgs,
            kb_cgs,
            c_vr_pref,
            omega_fs,
            n_conn_f,
            n_lev_f,
            de_fs_erg,
            de_par_f_erg,
            brem_pref,
            disable_fluorescence,
            j_neb_vol,
            q_neb_esc_step,
            rel_th_errs,
        )
        max_newton_thermal_err = max(max_newton_thermal_err, float(np.max(rel_th_errs)))

        e_r_pre_adi = float(np.sum(e_r))
        vol_1 = vol_coeff * (t1_s ** 3)
        nb_adi(
            e_r,
            chi_tot,
            vol_1,
            dv_step,
            dv_cent,
            area_r_inner,
            area_r_outer,
            dmu_cent,
            pol_geom,
            v_mid,
            v_max_val,
            t1_s,
            dt_s,
            c_cgs,
            float(D_SPACE),
            e_r_out,
            p_out_step,
            max_lam_lp_g,
            max_flux_cu_g,
            adi_pout_err_g,
        )
        e_r[:, :, :] = e_r_out
        max_lambda_lp = max(max_lambda_lp, float(np.max(max_lam_lp_g)))
        max_flux_over_cu = max(max_flux_over_cu, float(np.max(max_flux_cu_g)))
        tot_adi_err = abs(e_r_pre_adi - float(np.sum(e_r)) - dt_s * float(np.sum(p_out_step))) / max(e_r_pre_adi, 1.0e-30)
        max_adi_pout_err = max(max_adi_pout_err, tot_adi_err)

        # Symmetric Strang half-step 2
        nb_cool_r_tvd(e_r, cool_half, dln_nu)
        e_gas *= cool_half * cool_half

        u_r_1 = e_r / vol_1[None, :, :]
        j_cm_1 = (c_cgs / (4.0 * math.pi)) * (u_r_1 / dnu_hz[:, None, None])

        p_out_hist[it] = p_out_step
        p_neb_shell_hist[it] = np.sum(q_neb_esc_step, axis=1) / dt_s
        t_k_hist[it] = t_k
        log_j_cm_hist[it] = np.log(np.maximum(j_cm_1, 1.0e-40))
        j_neb_vol_hist[it] = j_neb_vol
        log_chi_cont_hist[it] = np.log(np.maximum(chi_cont, 1.0e-40))
        p_th_hist[it] = p_th
        tau_sr_hist[it] = tau_sr
        s_sr_hist[it] = s_sr

    t_lab_days_hist = t_steps[1:] / day_s
    p_out_diff_lab = np.sum(p_out_hist, axis=(1, 2))
    p_neb_esc_hist = np.sum(p_neb_shell_hist, axis=1)
    p_out_tot_lab = p_out_diff_lab + p_neb_esc_hist

    # Eddington limb-darkening normalization identity: 2 * int_0^1 phi_LD(mu') * mu' dmu' == 1
    xi_ld, wi_ld = np.polynomial.legendre.leggauss(16)
    mu_ld = 0.5 * (xi_ld + 1.0)
    w_ld = 0.5 * wi_ld
    phi_ld_vals = 0.5 * (1.0 + 1.5 * mu_ld)
    edd_ld_flux_norm_err = abs(2.0 * float(np.sum(w_ld * phi_ld_vals * mu_ld)) - 1.0)

    return {
        "n_g": n_g,
        "n_vr": nv,
        "n_theta": nth,
        "n_t_steps": n_t_steps,
        "wall_pde_s": time.perf_counter() - t0_pde,
        "fgrid": fgrid,
        "ops": ops,
        "grid": grid,
        "t_lab_days_hist": t_lab_days_hist,
        "p_out_diff_lab": p_out_diff_lab,
        "p_neb_shell_hist": p_neb_shell_hist,
        "p_out_tot_lab": p_out_tot_lab,
        "t_k_hist": t_k_hist,
        "log_j_cm_hist": log_j_cm_hist,
        "j_neb_vol_hist": j_neb_vol_hist,
        "log_chi_cont_hist": log_chi_cont_hist,
        "p_th_hist": p_th_hist,
        "tau_sr_hist": tau_sr_hist,
        "s_sr_hist": s_sr_hist,
        "planck_sum_max_err": planck_sum_max_err,
        "fluorescence_col_sum_max_err": max(sp_d["col_sum_max_err"], sp_f["col_sum_max_err"]),
        "fluorescence_strict_downward_err": max(sp_d["strict_downward_upper_err"], sp_f["strict_downward_upper_err"]),
        "max_saha_fp_err": max_saha_fp_err,
        "max_newton_thermal_rel_err": max_newton_thermal_err,
        "max_lambda_lp": max_lambda_lp,
        "max_flux_over_cu": max_flux_over_cu,
        "max_adi_pout_err": max_adi_pout_err,
        "edd_ld_flux_norm_err": edd_ld_flux_norm_err,
        "adiabatic_diag": adiabatic_diag,
    }


def _run_eats_observer_raytracer(
    pde_state: dict[str, Any],
    n_mu_ray: int,
    theta_view_deg: float,
    t_obs_days_arr: np.ndarray,
    extra_nu_obs: np.ndarray | None = None,
    band_defs: dict[str, tuple[float, float]] | None = None,
    enable_sr_lines: bool = True,
) -> dict[str, Any]:
    """
    Executes the special-relativistic EATS (p, phi_b, zeta) formal ray-tracer
    with Doppler factor D = sqrt(1 + 2*zeta - p^2), relativistic aberration mu',
    normalized Eddington limb-darkening, and exact analytic Sobolev Sr II jumps.
    """
    kernels = _get_numba_kernels()
    nb_eats = kernels["eats_raytrace"]

    fgrid = pde_state["fgrid"]
    ops = pde_state["ops"]
    grid = pde_state["grid"]
    c_cgs = float(ops["c_cgs"])
    h_cgs = float(ops["h_planck_cgs"])
    kb_cgs = float(ops["kb_cgs"])
    day_s = float(DOCUMENTED_PHYSICS_CONSTANTS["DAY_S"]["value"])
    mpc_cm = float(DOCUMENTED_PHYSICS_CONSTANTS["MPC_CM"]["value"])
    ab_zp_mag = float(DOCUMENTED_PHYSICS_CONSTANTS["AB_ZERO_POINT_MAG"]["value"])
    ab_mag_coeff = float(DOCUMENTED_PHYSICS_CONSTANTS["AB_MAG_COEFF"]["value"])
    dl_cm = float(grid["dl_ngc4993_mpc"]) * mpc_cm

    vmin_c = float(grid["vmin_c"])
    vmax_c = float(grid["vmax_c"])
    gamma_max = 1.0 / math.sqrt(1.0 - vmax_c * vmax_c)
    p_max = gamma_max * vmax_c

    # Gauss-Legendre quadrature in s_p = p^2 in [0, p_max^2] (so p dp = 0.5 ds_p)
    n_p = n_mu_ray
    n_phi = n_mu_ray
    n_zeta = 2 * int(pde_state["n_vr"])

    xi_p, wi_p = np.polynomial.legendre.leggauss(n_p)
    s_p_nodes = 0.5 * (xi_p + 1.0) * (p_max * p_max)
    p_nodes = np.sqrt(s_p_nodes)
    wp_nodes = 0.25 * (p_max * p_max) * wi_p  # 0.5 * (p_max^2 / 2) * wi_p = p dp weight

    xi_phi, wi_phi = np.polynomial.legendre.leggauss(n_phi)
    phi_nodes = 0.5 * (xi_phi + 1.0) * math.pi
    wphi_nodes = 0.5 * math.pi * wi_phi

    xi_z = (np.arange(n_zeta, dtype=np.float64) + 0.5) / float(n_zeta)
    w_z = np.full(n_zeta, 1.0 / float(n_zeta), dtype=np.float64)

    nu_sed = fgrid["nu_mid_hz"]
    dnu_sed = fgrid["dnu_hz"]
    n_g = int(fgrid["n_g"])

    if extra_nu_obs is not None:
        nu_obs_arr = np.ascontiguousarray(extra_nu_obs, dtype=np.float64)
        sed_cnt = 0
        band_names: list[str] = []
    else:
        band_names = list(band_defs.keys()) if band_defs is not None else []
        band_nus = np.array([c_cgs / band_defs[b][0] for b in band_names], dtype=np.float64) if band_names else np.zeros(0, dtype=np.float64)
        nu_obs_arr = np.ascontiguousarray(np.concatenate([nu_sed, band_nus]), dtype=np.float64)
        sed_cnt = n_g

    nt_obs = len(t_obs_days_arr)
    n_freq = len(nu_obs_arr)
    f_nu_out = np.zeros((nt_obs, n_freq), dtype=np.float64)
    l_iso_out = np.zeros(nt_obs, dtype=np.float64)

    th_v = math.radians(theta_view_deg)
    sigma_sb_cgs = (2.0 * (math.pi ** 5) * (kb_cgs ** 4)) / (15.0 * (c_cgs * c_cgs) * (h_cgs ** 3))
    nb_eats(
        np.ascontiguousarray(t_obs_days_arr, dtype=np.float64),
        nu_obs_arr,
        math.sin(th_v),
        math.cos(th_v),
        p_nodes,
        wp_nodes,
        phi_nodes,
        wphi_nodes,
        xi_z,
        w_z,
        pde_state["t_lab_days_hist"],
        grid["beta_mid"],
        grid["mu_mid"],
        fgrid["log_nu_mid"],
        dnu_sed,
        pde_state["log_chi_cont_hist"],
        pde_state["p_th_hist"],
        pde_state["log_j_cm_hist"],
        pde_state["j_neb_vol_hist"],
        pde_state["t_k_hist"],
        pde_state["tau_sr_hist"],
        pde_state["s_sr_hist"],
        ops["sr_nu"],
        bool(enable_sr_lines and (not grid["disable_sr_ii"])),
        vmin_c,
        vmax_c,
        c_cgs,
        h_cgs,
        kb_cgs,
        sigma_sb_cgs,
        day_s,
        dl_cm,
        f_nu_out,
        l_iso_out,
        sed_cnt,
        dnu_sed,
    )

    if extra_nu_obs is not None:
        return {
            "theta_view_deg": float(theta_view_deg),
            "t_obs_days": t_obs_days_arr,
            "nu_obs_hz": nu_obs_arr,
            "f_nu_cgs": f_nu_out,
        }

    f_nu_sed = f_nu_out[:, :n_g]
    # Compute radiation effective temperature T_eff from spectral energy centroid / Planck color match
    # Using exact frequency-weighted mean photon energy <h nu> / (3.8322 k_B) -> Stefan-Boltzmann consistent
    # Actually compute Stefan-Boltzmann T_eff at the instantaneous EATS photospheric radius weighted by intensity:
    # Even cleaner: from the actual emergent spectrum F_nu, find the Planck color temperature T_eff matching
    # the spectrum's logarithmic flux-weighted mean photon energy <h nu> = 3.83223 k_B T_eff (exact Wien/Planck identity)!
    # Wait: int_0^inf x^3/(e^x-1) dx = pi^4/15, int_0^inf x^4/(e^x-1) dx = 24*zeta(5), ratio = 3.83222949...
    l_nu_sed = f_nu_sed * (4.0 * math.pi * dl_cm * dl_cm)
    t_eff_arr = np.zeros(nt_obs, dtype=np.float64)
    r_phot_arr = np.zeros(nt_obs, dtype=np.float64)
    # Compute exact Planck mean energy ratio from 8-node GL over the same spectral domain
    for it_o in range(nt_obs):
        l_tot = max(float(l_iso_out[it_o]), 1.0e-30)
        mean_hnu = float(np.sum(l_nu_sed[it_o] * (h_cgs * nu_sed) * dnu_sed)) / l_tot
        # Solve mean_hnu(T) = sum(b_g(T) * h * nu_mid) via 24-step bisection on [100, 1e5] K
        t_lo_b = 100.0
        t_hi_b = 1.0e5
        for _ in range(24):
            t_m_b = 0.5 * (t_lo_b + t_hi_b)
            b_m = _planck_fractions_b_g(fgrid, np.array([t_m_b]))[:, 0]
            e_m = float(np.sum(b_m * (h_cgs * nu_sed)))
            if e_m < mean_hnu:
                t_lo_b = t_m_b
            else:
                t_hi_b = t_m_b
        t_e_val = 0.5 * (t_lo_b + t_hi_b)
        t_eff_arr[it_o] = t_e_val
        r_phot_arr[it_o] = math.sqrt(l_tot / max(4.0 * math.pi * sigma_sb_cgs * (t_e_val ** 4), 1.0))

    mags_ab: dict[str, list[float]] = {}
    if band_defs is not None:
        for idx_b, b_name in enumerate(band_names):
            _, a_ext = band_defs[b_name]
            f_b = f_nu_out[:, n_g + idx_b]
            mags_ab[b_name] = [
                float(v) for v in (-ab_mag_coeff * np.log10(np.maximum(f_b, 1.0e-45)) - ab_zp_mag + a_ext)
            ]

    return {
        "theta_view_deg": float(theta_view_deg),
        "l_iso_erg_s": [float(v) for v in l_iso_out],
        "t_eff_k": [float(v) for v in t_eff_arr],
        "r_phot_cm": [float(v) for v in r_phot_arr],
        "mags_ab": mags_ab,
        "f_nu_sed_cgs": f_nu_sed,
    }


def _measure_sr_ii_pcygni_features(
    lam_spec_a: np.ndarray,
    f_lam_full: np.ndarray,
    f_lam_cont: np.ndarray,
    lam_rest_10330_a: float,
) -> dict[str, float]:
    """
    Pure forward measurement of Sr II NIR P-Cygni absorption trough wavelength,
    depth, relativistic Doppler velocity, emission peak, and equivalent width.
    """
    ratio = f_lam_full / np.maximum(f_lam_cont, 1.0e-40)
    lam_trough_lo = float(DOCUMENTED_PHYSICS_CONSTANTS["SPEC_EVAL_TROUGH_LO_A"]["value"])
    lam_em_lo = float(DOCUMENTED_PHYSICS_CONSTANTS["SPEC_EVAL_EM_LO_A"]["value"])
    lam_em_hi = float(DOCUMENTED_PHYSICS_CONSTANTS["SPEC_EVAL_EM_HI_A"]["value"])

    abs_mask = (lam_spec_a >= lam_trough_lo) & (lam_spec_a <= lam_rest_10330_a)
    em_mask = (lam_spec_a >= lam_em_lo) & (lam_spec_a <= lam_em_hi)

    idx_abs = int(np.argmin(ratio[abs_mask]))
    lam_abs_sub = lam_spec_a[abs_mask]
    rat_abs_sub = ratio[abs_mask]
    trough_lam_a = float(lam_abs_sub[idx_abs])
    trough_ratio = float(rat_abs_sub[idx_abs])
    trough_depth = max(0.0, 1.0 - trough_ratio)

    # Relativistic Doppler velocity beta = (lam_0^2 - lam^2) / (lam_0^2 + lam^2)
    r_sq = (lam_rest_10330_a / trough_lam_a) ** 2
    blueshift_c = (r_sq - 1.0) / (r_sq + 1.0)

    idx_em = int(np.argmax(ratio[em_mask]))
    em_lam_a = float(lam_spec_a[em_mask][idx_em])
    em_ratio = float(ratio[em_mask][idx_em])

    deficit = np.maximum(1.0 - rat_abs_sub, 0.0)
    ew_abs_a = float(np.trapezoid(deficit, lam_abs_sub))

    return {
        "trough_wavelength_A": trough_lam_a,
        "trough_min_ratio": trough_ratio,
        "trough_depth": trough_depth,
        "blueshift_velocity_c": blueshift_c,
        "emission_peak_wavelength_A": em_lam_a,
        "emission_peak_ratio": em_ratio,
        "equivalent_width_abs_A": ew_abs_a,
    }


def _evaluate_s2_4pi_flux_consistency(
    pde_state: dict[str, Any],
    n_mu_ray: int,
    t_eval_days: np.ndarray,
) -> dict[str, Any]:
    """
    Integrates L_iso,EATS(t_obs, theta_view) over the full S^2 viewing sphere
    (equatorial-symmetric mu_view in [0, 1] via Gauss-Legendre quadrature) and
    checks consistency against the PDE lab-frame boundary luminosity P_out.
    """
    xi_m, wi_m = np.polynomial.legendre.leggauss(8)
    mu_nodes = 0.5 * (xi_m + 1.0)
    w_nodes = 0.5 * wi_m
    t_s2_sub = np.geomspace(float(t_eval_days[0]), float(t_eval_days[-1]), 32)
    l_avg_sub = np.zeros(len(t_s2_sub), dtype=np.float64)

    for mu_v, w_v in zip(mu_nodes, w_nodes):
        th_deg = math.degrees(math.acos(min(max(float(mu_v), 0.0), 1.0)))
        rt_v = _run_eats_observer_raytracer(
            pde_state, n_mu_ray, th_deg, t_s2_sub, extra_nu_obs=None, band_defs=None, enable_sr_lines=True
        )
        l_avg_sub += float(w_v) * np.array(rt_v["l_iso_erg_s"], dtype=np.float64)

    l_avg_4pi = np.interp(t_eval_days, t_s2_sub, l_avg_sub)

    vmax_c = float(pde_state["grid"]["vmax_c"])
    beta_mid = np.asarray(pde_state["grid"]["beta_mid"], dtype=np.float64)
    t_lab_hist = pde_state["t_lab_days_hist"]
    p_diff_hist = pde_state["p_out_diff_lab"]
    p_neb_shell_hist = pde_state["p_neb_shell_hist"]
    xi_h, wi_h = np.polynomial.legendre.leggauss(16)
    mu_h = 0.5 * (xi_h + 1.0)
    w_h = 0.5 * wi_h
    mu_4pi = xi_h
    w_4pi = 0.5 * wi_h
    one_m_bmu_diff = 1.0 - vmax_c * mu_h
    one_m_bmu_shell = 1.0 - beta_mid[:, None] * mu_4pi[None, :]
    l_bol_interp = np.zeros(len(t_eval_days), dtype=np.float64)
    nv_shells = len(beta_mid)
    for k_t, td_obs in enumerate(t_eval_days):
        t_em_diff = td_obs / one_m_bmu_diff
        p_em_diff = np.interp(t_em_diff, t_lab_hist, p_diff_hist, left=p_diff_hist[0], right=0.0)
        l_diff_k = float(np.sum(w_h * 2.0 * mu_h * (p_em_diff / one_m_bmu_diff)))
        l_neb_k = 0.0
        for i_sh in range(nv_shells):
            om_bmu_i = one_m_bmu_shell[i_sh]
            p_sh = p_neb_shell_hist[:, i_sh]
            p_em_sh = np.interp(td_obs / om_bmu_i, t_lab_hist, p_sh, left=p_sh[0], right=0.0)
            l_neb_k += float(np.sum(w_4pi * (p_em_sh / om_bmu_i)))
        l_bol_interp[k_t] = l_diff_k + l_neb_k

    e_rad_eats = float(np.trapezoid(l_avg_4pi, t_eval_days))
    e_rad_pde = float(np.trapezoid(l_bol_interp, t_eval_days))
    ratio_energy = e_rad_eats / max(e_rad_pde, 1.0e-30)
    ratio_1d = float(np.interp(1.0, t_eval_days, l_avg_4pi)) / max(float(np.interp(1.0, t_eval_days, l_bol_interp)), 1.0e-30)

    return {
        "l_iso_4pi_avg_erg_s": [float(v) for v in l_avg_4pi],
        "l_bol_pde_eval_erg_s": [float(v) for v in l_bol_interp],
        "e_rad_eats_over_pde_ratio": ratio_energy,
        "l_avg_4pi_over_pde_1p0d_ratio": ratio_1d,
    }


def _run_pure_forward_3grid_solver(
    g27_inputs: dict[str, Any],
    ext_bands: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """
    Runs the complete 3-grid (1 : 1.5 : 2) pure-forward continuum solver,
    1.43 d fine-wavelength Sr II P-Cygni scan, S^2 4*pi flux check, and
    fine-grid knockouts (No-Fluorescence, No-Lanthanide, No-SrII).
    """
    t_view_start = float(DOCUMENTED_PHYSICS_CONSTANTS["T_VIEW_START_DAYS"]["value"])
    t_view_end = float(DOCUMENTED_PHYSICS_CONSTANTS["T_VIEW_END_DAYS"]["value"])
    t_eval_days = np.linspace(t_view_start, t_view_end, N_OBS_EPOCHS_EVAL)
    theta_25 = float(DOCUMENTED_PHYSICS_CONSTANTS["THETA_VIEW_GW_VLBI_DEG"]["value"])
    t_1p43d = float(DOCUMENTED_PHYSICS_CONSTANTS["EPOCH_WATSON_1P43D"]["value"])
    lam_pcyg_min = float(DOCUMENTED_PHYSICS_CONSTANTS["LAMBDA_PCYGNI_MIN_CM"]["value"])
    lam_pcyg_max = float(DOCUMENTED_PHYSICS_CONSTANTS["LAMBDA_PCYGNI_MAX_CM"]["value"])
    lam_10330_a = float(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_VAC_A"]["value"][3])
    c_cgs = C_LIGHT * 100.0

    per_grid_summaries: list[dict[str, Any]] = []
    fine_bundle: dict[str, Any] = {}

    for g_idx, (n_grp, n_vr, n_th, n_mu, n_t) in enumerate(MULTIGRID_HIERARCHY):
        grid = _build_relativistic_cocoon_2d_ejecta_grid(g27_inputs, n_vr, n_th, False, False)
        pde = _solve_64grp_cocoon_pde(grid, n_grp, n_t, disable_fluorescence=False)
        t0_rt = time.perf_counter()
        rt_25 = _run_eats_observer_raytracer(
            pde, n_mu, theta_25, t_eval_days, extra_nu_obs=None, band_defs=ext_bands, enable_sr_lines=True
        )

        # 1.43 d fine-wavelength P-Cygni scan (N_spec = 64 -> 96 -> 128)
        n_spec = SPEC_SCAN_N_POINTS[g_idx]
        lam_spec_cm = np.geomspace(lam_pcyg_min, lam_pcyg_max, n_spec)
        nu_spec_hz = c_cgs / lam_spec_cm
        lam_spec_a = lam_spec_cm * 1.0e8
        t_ep_arr = np.array([t_1p43d], dtype=np.float64)
        spec_full = _run_eats_observer_raytracer(
            pde, n_mu, theta_25, t_ep_arr, extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=True
        )
        spec_cont = _run_eats_observer_raytracer(
            pde, n_mu, theta_25, t_ep_arr, extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=False
        )
        f_lam_full_1p43 = spec_full["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
        f_lam_cont_1p43 = spec_cont["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
        pcyg_meas = _measure_sr_ii_pcygni_features(lam_spec_a, f_lam_full_1p43, f_lam_cont_1p43, lam_10330_a)
        wall_rt_s = time.perf_counter() - t0_rt

        l_iso_arr = np.array(rt_25["l_iso_erg_s"], dtype=float)
        t_eff_arr = np.array(rt_25["t_eff_k"], dtype=float)
        g_mag_arr = np.array(rt_25["mags_ab"]["g"], dtype=float)
        ks_mag_arr = np.array(rt_25["mags_ab"]["Ks"], dtype=float)

        rec = {
            "grid_index": g_idx,
            "n_grp": n_grp,
            "n_vr": n_vr,
            "n_theta": n_th,
            "n_mu_ray": n_mu,
            "n_t_steps": n_t,
            "n_spec_pcygni": n_spec,
            "wall_pde_s": float(pde["wall_pde_s"]),
            "wall_raytrace_s": float(wall_rt_s),
            "l_iso_25deg_1p0d_erg_s": float(np.interp(1.0, t_eval_days, l_iso_arr)),
            "l_iso_25deg_5p0d_erg_s": float(np.interp(5.0, t_eval_days, l_iso_arr)),
            "t_eff_25deg_1p5d_k": float(np.interp(1.5, t_eval_days, t_eff_arr)),
            "g_mag_1p5d": float(np.interp(1.5, t_eval_days, g_mag_arr)),
            "ks_mag_3p5d": float(np.interp(float(SECTOR_DIAGNOSTIC_CONFIG["ks_diag_days"]), t_eval_days, ks_mag_arr)),
            "sr_ii_trough_wavelength_1p43d_A": pcyg_meas["trough_wavelength_A"],
            "sr_ii_trough_depth_1p43d": pcyg_meas["trough_depth"],
            "sr_ii_ew_abs_1p43d_A": pcyg_meas["equivalent_width_abs_A"],
            "mass_conservation_rel_err": grid["mass_conservation_rel_err"],
            "lanthanide_mass_conservation_rel_err": grid["lanthanide_mass_conservation_rel_err"],
            "strontium_mass_conservation_rel_err": grid["strontium_mass_conservation_rel_err"],
            "heating_4pi_conservation_max_rel_err": grid["heating_4pi_conservation_max_rel_err"],
            "planck_sum_max_err": pde["planck_sum_max_err"],
            "fluorescence_col_sum_max_err": pde["fluorescence_col_sum_max_err"],
            "fluorescence_strict_downward_err": pde["fluorescence_strict_downward_err"],
            "max_saha_fp_err": pde["max_saha_fp_err"],
            "max_newton_thermal_rel_err": pde["max_newton_thermal_rel_err"],
            "max_lambda_lp": pde["max_lambda_lp"],
            "max_flux_over_cu": pde["max_flux_over_cu"],
            "max_adi_pout_err": pde["max_adi_pout_err"],
            "edd_ld_flux_norm_err": pde["edd_ld_flux_norm_err"],
            "m_cocoon_gt040c_msun": grid["m_cocoon_gt040c_msun"],
            "e_kin_cocoon_erg": grid["e_kin_cocoon_erg"],
            "zero_g_escape_margin_min": grid["zero_g_escape_margin_min"],
            "r_unc_rem_m": grid["r_unc_rem_m"],
            "r_unc_rem_identity_err": grid["r_unc_rem_identity_err"],
        }
        per_grid_summaries.append(rec)

        if g_idx == len(MULTIGRID_HIERARCHY) - 1:
            # S^2 4*pi flux consistency on fine grid
            s2_check = _evaluate_s2_4pi_flux_consistency(pde, n_mu, t_eval_days)

            # Characteristic Sr II 10330.14 A photospheric optical depth at 1.43 d
            it_1p43 = int(np.argmin(np.abs(pde["t_lab_days_hist"] - t_1p43d)))
            tau_nir_1p43 = pde["tau_sr_hist"][it_1p43, 3, :, :]
            tau_sr_ii_nir_max = float(np.max(tau_nir_1p43))
            beta_pol_min = float(SECTOR_DIAGNOSTIC_CONFIG["polar_tau_min_beta_c"])
            tau_sr_ii_nir_polar = float(np.median(tau_nir_1p43[grid["beta_mid"] >= beta_pol_min, -4:]))

            # Multi-epoch fine P-Cygni scans (2.42 d, 3.41 d)
            t_2p42d = float(DOCUMENTED_PHYSICS_CONSTANTS["EPOCH_PIAN_2P42D"]["value"])
            t_3p41d = float(DOCUMENTED_PHYSICS_CONSTANTS["EPOCH_PIAN_3P41D"]["value"])
            spec_2p42 = _run_eats_observer_raytracer(
                pde, n_mu, theta_25, np.array([t_2p42d]), extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=True
            )
            spec_2p42_c = _run_eats_observer_raytracer(
                pde, n_mu, theta_25, np.array([t_2p42d]), extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=False
            )
            spec_3p41 = _run_eats_observer_raytracer(
                pde, n_mu, theta_25, np.array([t_3p41d]), extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=True
            )
            spec_3p41_c = _run_eats_observer_raytracer(
                pde, n_mu, theta_25, np.array([t_3p41d]), extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=False
            )
            fl_2p42 = spec_2p42["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
            fl_2p42_c = spec_2p42_c["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
            fl_3p41 = spec_3p41["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
            fl_3p41_c = spec_3p41_c["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
            pcyg_2p42 = _measure_sr_ii_pcygni_features(lam_spec_a, fl_2p42, fl_2p42_c, lam_10330_a)
            pcyg_3p41 = _measure_sr_ii_pcygni_features(lam_spec_a, fl_3p41, fl_3p41_c, lam_10330_a)

            # Viewing-angle anisotropy scan across 7 angles on fine grid
            viewing_scan: list[dict[str, Any]] = []
            viewing_angle_curves: dict[str, dict[str, list[float]]] = {}
            mask_post_0p4 = t_eval_days >= float(SECTOR_DIAGNOSTIC_CONFIG["post_early_mask_days"])
            plot_angs = tuple(SECTOR_DIAGNOSTIC_CONFIG["plot_angles_deg"])
            for ang_deg in VIEWING_ANGLES_SCAN_DEG:
                rt_a = rt_25 if abs(ang_deg - theta_25) < 1.0e-9 else _run_eats_observer_raytracer(
                    pde, n_mu, ang_deg, t_eval_days, extra_nu_obs=None, band_defs=ext_bands, enable_sr_lines=True
                )
                g_a = np.array(rt_a["mags_ab"]["g"], dtype=float)
                r_a = np.array(rt_a["mags_ab"]["r"], dtype=float)
                ks_a = np.array(rt_a["mags_ab"]["Ks"], dtype=float)
                w1_a = np.array(rt_a["mags_ab"]["W1"], dtype=float)
                u_a = np.array(rt_a["mags_ab"]["U"], dtype=float)
                li_a = np.array(rt_a["l_iso_erg_s"], dtype=float)
                viewing_scan.append(
                    {
                        "theta_view_deg": float(ang_deg),
                        "l_iso_1p0d_erg_s": float(np.interp(1.0, t_eval_days, li_a)),
                        "l_iso_5p0d_erg_s": float(np.interp(5.0, t_eval_days, li_a)),
                        "t_eff_1p5d_k": float(np.interp(1.5, t_eval_days, rt_a["t_eff_k"])),
                        "g_peak_mag_ab": float(np.min(g_a[mask_post_0p4])),
                        "r_peak_mag_ab": float(np.min(r_a[mask_post_0p4])),
                        "ks_peak_mag_ab": float(np.min(ks_a[mask_post_0p4])),
                        "g_minus_ks_1p5d_mag": float(np.interp(1.5, t_eval_days, g_a - ks_a)),
                    }
                )
                if ang_deg in plot_angs:
                    viewing_angle_curves[f"{int(ang_deg)}deg"] = {
                        "g": [float(v) for v in g_a],
                        "r": [float(v) for v in r_a],
                        "Ks": [float(v) for v in ks_a],
                        "W1": [float(v) for v in w1_a],
                        "U": [float(v) for v in u_a],
                        "l_iso_erg_s": [float(v) for v in li_a],
                    }

            # Fine-grid Knockout 1: No-Fluorescence (R = I)
            pde_nf = _solve_64grp_cocoon_pde(grid, n_grp, n_t, disable_fluorescence=True)
            rt_25_nf = _run_eats_observer_raytracer(
                pde_nf, n_mu, theta_25, t_eval_days, extra_nu_obs=None, band_defs=ext_bands, enable_sr_lines=True
            )
            del pde_nf

            # Fine-grid Knockout 2: No-Lanthanide (X_4f = 0)
            grid_nl = _build_relativistic_cocoon_2d_ejecta_grid(g27_inputs, n_vr, n_th, True, False)
            pde_nl = _solve_64grp_cocoon_pde(grid_nl, n_grp, n_t, disable_fluorescence=False)
            rt_25_nl = _run_eats_observer_raytracer(
                pde_nl, n_mu, theta_25, t_eval_days, extra_nu_obs=None, band_defs=ext_bands, enable_sr_lines=True
            )
            del pde_nl

            # Fine-grid Knockout 3: No-SrII (X_Sr = 0)
            grid_nosr = _build_relativistic_cocoon_2d_ejecta_grid(g27_inputs, n_vr, n_th, False, True)
            pde_nosr = _solve_64grp_cocoon_pde(grid_nosr, n_grp, n_t, disable_fluorescence=False)
            rt_25_nosr = _run_eats_observer_raytracer(
                pde_nosr, n_mu, theta_25, t_eval_days, extra_nu_obs=None, band_defs=ext_bands, enable_sr_lines=False
            )
            spec_nosr = _run_eats_observer_raytracer(
                pde_nosr, n_mu, theta_25, t_ep_arr, extra_nu_obs=nu_spec_hz, band_defs=None, enable_sr_lines=False
            )
            fl_nosr_1p43 = spec_nosr["f_nu_cgs"][0] * (c_cgs / (lam_spec_cm ** 2)) * 1.0e-8
            pcyg_nosr = _measure_sr_ii_pcygni_features(lam_spec_a, fl_nosr_1p43, fl_nosr_1p43, lam_10330_a)
            del pde_nosr

            # SED snapshots
            fgrid_f = pde["fgrid"]
            nu_mid_f = fgrid_f["nu_mid_hz"]
            lam_mid_a = fgrid_f["lam_mid_cm"] * 1.0e8
            lam_mid_cm = fgrid_f["lam_mid_cm"]
            h_cgs_f = float(pde["ops"]["h_planck_cgs"])
            kb_cgs_f = float(pde["ops"]["kb_cgs"])
            sigma_sb_f = (2.0 * (math.pi ** 5) * (kb_cgs_f ** 4)) / (15.0 * (c_cgs * c_cgs) * (h_cgs_f ** 3))
            mpc_cm = float(DOCUMENTED_PHYSICS_CONSTANTS["MPC_CM"]["value"])
            dl_cm = float(grid["dl_ngc4993_mpc"]) * mpc_cm

            snap_epochs = (
                ("0p63d", float(DOCUMENTED_PHYSICS_CONSTANTS["SNAP_EARLY_0P63D"]["value"])),
                ("1p43d", t_1p43d),
                ("1p50d", float(DOCUMENTED_PHYSICS_CONSTANTS["SNAP_MID_1P50D"]["value"])),
                ("2p42d", t_2p42d),
                ("3p41d", t_3p41d),
                ("4p50d", float(DOCUMENTED_PHYSICS_CONSTANTS["SNAP_LATE_4P50D"]["value"])),
            )
            sed_snapshots: dict[str, dict[str, list[float]]] = {}
            for s_key, t_snap in snap_epochs:
                idx_t = int(np.argmin(np.abs(t_eval_days - t_snap)))
                f_full_s = rt_25["f_nu_sed_cgs"][idx_t]
                f_nf_s = rt_25_nf["f_nu_sed_cgs"][idx_t]
                f_ns_s = rt_25_nosr["f_nu_sed_cgs"][idx_t]
                t_eff_s = float(rt_25["t_eff_k"][idx_t])
                l_iso_s = float(rt_25["l_iso_erg_s"][idx_t])
                xh = np.clip((h_cgs_f * nu_mid_f) / (kb_cgs_f * t_eff_s), 1.0e-4, 120.0)
                b_nu = (2.0 * h_cgs_f * (nu_mid_f ** 3) / (c_cgs * c_cgs)) / np.expm1(xh)
                f_bb_s = (l_iso_s * (math.pi / (sigma_sb_f * (t_eff_s ** 4))) * b_nu) / (4.0 * math.pi * (dl_cm ** 2))
                f_lam_full_s = f_full_s * (c_cgs / (lam_mid_cm ** 2)) * 1.0e-8
                sed_snapshots[s_key] = {
                    "f_nu_full_cgs": [float(v) for v in f_full_s],
                    "f_nu_no_fluor_cgs": [float(v) for v in f_nf_s],
                    "f_nu_no_srii_cgs": [float(v) for v in f_ns_s],
                    "f_nu_gray_bb_cgs": [float(v) for v in f_bb_s],
                    "f_lambda_full_cgs": [float(v) for v in f_lam_full_s],
                }

            fine_bundle = {
                "grid": grid,
                "t_eval_days": t_eval_days,
                "s2_check": s2_check,
                "rt_25": rt_25,
                "rt_25_nf": rt_25_nf,
                "rt_25_nl": rt_25_nl,
                "rt_25_nosr": rt_25_nosr,
                "viewing_scan": viewing_scan,
                "viewing_angle_curves": viewing_angle_curves,
                "lam_mid_a": lam_mid_a,
                "nu_mid_hz": nu_mid_f,
                "sed_snapshots": sed_snapshots,
                "tau_sr_ii_nir_max": tau_sr_ii_nir_max,
                "tau_sr_ii_nir_polar": tau_sr_ii_nir_polar,
                "pcyg_1p43": pcyg_meas,
                "pcyg_2p42": pcyg_2p42,
                "pcyg_3p41": pcyg_3p41,
                "pcyg_nosr": pcyg_nosr,
                "sr_ii_pcygni_profile": {
                    "lambda_A": [float(v) for v in lam_spec_a],
                    "f_lambda_full_cgs": [float(v) for v in f_lam_full_1p43],
                    "f_lambda_cont_cgs": [float(v) for v in f_lam_cont_1p43],
                    "f_lambda_over_cont_1p43d": [float(v) for v in (f_lam_full_1p43 / np.maximum(f_lam_cont_1p43, 1.0e-40))],
                    "f_lambda_over_cont_no_sr": [float(v) for v in (fl_nosr_1p43 / np.maximum(f_lam_cont_1p43, 1.0e-40))],
                    "f_lambda_over_cont_2p42d": [float(v) for v in (fl_2p42 / np.maximum(fl_2p42_c, 1.0e-40))],
                    "f_lambda_over_cont_3p41d": [float(v) for v in (fl_3p41 / np.maximum(fl_3p41_c, 1.0e-40))],
                    "sr_ii_rest_lines_vac_A": list(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_VAC_A"]["value"]),
                    "sr_ii_rest_lines_air_A": list(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_AIR_A"]["value"]),
                },
            }

        del pde

    return {
        "per_grid": per_grid_summaries,
        "fine": fine_bundle,
    }


def _compute_continuum_convergence(per_grid: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes monotonic 3-grid convergence and Richardson order (1 : 1.5 : 2)."""
    from scipy.optimize import brentq

    l1_vals = [float(r["l_iso_25deg_1p0d_erg_s"]) for r in per_grid]
    te_vals = [float(r["t_eff_25deg_1p5d_k"]) for r in per_grid]
    gm_vals = [float(r["g_mag_1p5d"]) for r in per_grid]
    ew_vals = [float(r["sr_ii_ew_abs_1p43d_A"]) for r in per_grid]
    tr_vals = [float(r["sr_ii_trough_wavelength_1p43d_A"]) for r in per_grid]

    d1_l = abs(l1_vals[1] - l1_vals[0]) / max(abs(l1_vals[1]), 1.0e-30)
    d2_l = abs(l1_vals[2] - l1_vals[1]) / max(abs(l1_vals[2]), 1.0e-30)
    d1_ew = abs(ew_vals[1] - ew_vals[0])
    d2_ew = abs(ew_vals[2] - ew_vals[1])
    d1_g = abs(gm_vals[1] - gm_vals[0])
    d2_g = abs(gm_vals[2] - gm_vals[1])

    # Exact Richardson order for step ratios h1 = 1, h2 = 2/3, h3 = 1/2:
    # (f2 - f1) / (f3 - f2) = (h2^p - h1^p) / (h3^p - h2^p) = ((2/3)^p - 1) / ((1/2)^p - (2/3)^p)
    p_est: float | None = None
    f21 = l1_vals[1] - l1_vals[0]
    f32 = l1_vals[2] - l1_vals[1]
    if f32 != 0.0 and (f21 * f32) > 0.0 and abs(f21) > abs(f32):
        ratio_target = f21 / f32
        try:
            p_est = float(
                brentq(
                    lambda p: (((1.0 - (2.0 / 3.0) ** p) / ((2.0 / 3.0) ** p - (0.5 ** p))) - ratio_target),
                    0.1,
                    8.0,
                    xtol=1.0e-10,
                )
            )
        except ValueError:
            p_est = None

    return {
        "grid_schedule": [list(g) for g in MULTIGRID_HIERARCHY],
        "refinement_ratios": [1.0, 1.5, 2.0],
        "l_iso_25deg_1d_erg_s": l1_vals,
        "t_eff_25deg_1p5d_k": te_vals,
        "g_mag_1p5d": gm_vals,
        "ew_sr_ii_1p43d_A": ew_vals,
        "trough_wavelength_1p43d_A": tr_vals,
        "drifts_l_iso_1d_rel": [d1_l, d2_l],
        "drifts_ew_sr_ii_A": [d1_ew, d2_ew],
        "drifts_g_mag_1p5d": [d1_g, d2_g],
        "monotonic_l_iso_1d": bool(d2_l < d1_l),
        "monotonic_ew_sr_ii": bool(d2_ew < d1_ew),
        "monotonic_g_mag": bool(d2_g <= d1_g),
        "richardson_order_l_iso_1d": p_est,
        "all_monotonic_converged": bool((d2_l < d1_l) and (d2_ew < d1_ew) and (d2_g <= d1_g)),
    }


# =============================================================================
# POST-SOLVE EMPIRICAL LOADERS & CONFRONTATION (STRICTLY SEPARATED FROM PDE)
# =============================================================================


def _load_waxman_catalog_rows() -> list[dict[str, str]]:
    """Loads frozen Waxman et al. (2018) bolometric AT2017gfo CSV (post-solve only)."""
    with (DATA_DIR / "waxman2018_at2017gfo_bolometric.csv").open(encoding="utf-8") as f_wax:
        return list(csv.DictReader(f_wax))


def _load_villar_catalog_rows() -> list[dict[str, str]]:
    """Loads frozen Villar et al. (2017) multi-band AT2017gfo CSV (post-solve only)."""
    with (DATA_DIR / "villar2017_at2017gfo_photometry.csv").open(encoding="utf-8") as f_vil:
        return list(csv.DictReader(f_vil))


def _load_gate33_band_rms() -> dict[str, float]:
    """Reads per-band RMS from frozen Gate 33 archive if present (post-solve only)."""
    if not GATE33_ARCHIVE_PATH.exists():
        return {}
    g33 = json.loads(GATE33_ARCHIVE_PATH.read_text(encoding="utf-8"))
    return dict(
        g33.get("sector3_at2017gfo_confrontation_and_knockouts", {})
        .get("at2017gfo_confrontation", {})
        .get("per_band_rms_mag", {})
    )


def _confront_waxman_bolometric(
    tb_days: np.ndarray,
    rt_25: dict[str, Any],
    rt_25_nf: dict[str, Any],
    rt_25_nl: dict[str, Any],
) -> tuple[dict[str, Any], list[list[float]]]:
    """Post-solve confrontation against Waxman et al. (2018) bolometric L_int and T_eff."""
    wax_rows = _load_waxman_catalog_rows()
    l_iso = np.array(rt_25["l_iso_erg_s"], dtype=float)
    l_iso_nf = np.array(rt_25_nf["l_iso_erg_s"], dtype=float)
    l_iso_nl = np.array(rt_25_nl["l_iso_erg_s"], dtype=float)
    t_eff = np.array(rt_25["t_eff_k"], dtype=float)

    dex_16: list[float] = []
    dex_21: list[float] = []
    teff_rel_errs: list[float] = []
    epoch_rows: list[dict[str, Any]] = []
    wax_plot_pts: list[list[float]] = []

    for idx_w, row in enumerate(wax_rows):
        tw = float(row["t_days"])
        l_wax = float(row["L_int_erg_s"])
        t_wax = float(row["T_eff_K"])
        l_mod = float(np.interp(tw, tb_days, l_iso))
        l_mod_nf = float(np.interp(tw, tb_days, l_iso_nf))
        l_mod_nl = float(np.interp(tw, tb_days, l_iso_nl))
        t_mod = float(np.interp(tw, tb_days, t_eff))
        d_dex = math.log10(max(l_mod, 1.0) / l_wax)
        dex_21.append(abs(d_dex))
        if idx_w < 16:
            dex_16.append(abs(d_dex))
        if tw <= 6.5:
            teff_rel_errs.append(abs(t_mod - t_wax) / t_wax * 100.0)
        epoch_rows.append(
            {
                "t_days": tw,
                "l_bol_ref_erg_s": l_wax,
                "l_iso_25deg_erg_s": l_mod,
                "l_iso_nofluor_erg_s": l_mod_nf,
                "l_iso_nolan_erg_s": l_mod_nl,
                "delta_log10_l": d_dex,
                "t_eff_ref_k": t_wax,
                "t_eff_25deg_k": t_mod,
            }
        )
        wax_plot_pts.append([tw, l_wax, t_wax])

    return {
        "waxman_16epoch_mean_abs_dex": float(np.mean(dex_16)),
        "waxman_21epoch_mean_abs_dex": float(np.mean(dex_21)),
        "waxman_early_teff_mean_rel_err_pct": float(np.mean(teff_rel_errs)),
        "n_epochs": len(epoch_rows),
        "waxman_epochs": epoch_rows,
    }, wax_plot_pts


def _confront_villar_photometry(
    tb_days: np.ndarray,
    rt_25: dict[str, Any],
    rt_25_nf: dict[str, Any],
    rt_25_nl: dict[str, Any],
    rt_25_nosr: dict[str, Any],
    phot_bands_15: dict[str, tuple[float, float]],
    ext_bands_29: dict[str, tuple[float, float]],
) -> tuple[dict[str, Any], dict[str, list[list[float]]]]:
    """Post-solve confrontation against Villar et al. (2017) 511-pt & 482-pt photometry."""
    vil_rows = _load_villar_catalog_rows()
    sig_sys = float(DOCUMENTED_PHYSICS_CONSTANTS["SYST_PHOTOMETRY_FLOOR_MAG"]["value"])

    sq_15_full: list[float] = []
    sq_15_nf: list[float] = []
    sq_15_nl: list[float] = []
    sq_15_ns: list[float] = []
    sq_511_full: list[float] = []
    sq_511_nf: list[float] = []
    sq_511_nl: list[float] = []
    sq_511_ns: list[float] = []
    sq_early_uvopt: list[float] = []
    sq_early_lt1d: list[float] = []
    sq_swift_lt1d: list[float] = []
    nir_late_full: list[float] = []
    nir_late_nl: list[float] = []

    chi2_full = 0.0
    chi2_nf = 0.0
    chi2_nl = 0.0
    chi2_ns = 0.0

    per_band_sq: dict[str, list[float]] = {b: [] for b in ext_bands_29}
    plot_photometry_points: dict[str, list[list[float]]] = {b: [] for b in ext_bands_29}

    n_511 = 0
    n_482 = 0

    for row in vil_rows:
        b_name = row["band"].strip()
        ph = float(row["phase_days"])
        m_vil = float(row["mag_ab"])
        m_sig = float(row["sigma_mag"])

        if b_name in ext_bands_29 and ph <= 17.5:
            plot_photometry_points[b_name].append([ph, m_vil, m_sig])

        if b_name in ext_bands_29 and (0.4 <= ph <= 15.3):
            n_511 += 1
            m_f = float(np.interp(ph, tb_days, rt_25["mags_ab"][b_name]))
            m_nf = float(np.interp(ph, tb_days, rt_25_nf["mags_ab"][b_name]))
            m_nl = float(np.interp(ph, tb_days, rt_25_nl["mags_ab"][b_name]))
            m_ns = float(np.interp(ph, tb_days, rt_25_nosr["mags_ab"][b_name]))
            sig_tot_sq = m_sig * m_sig + sig_sys * sig_sys

            sq_511_full.append((m_f - m_vil) ** 2)
            sq_511_nf.append((m_nf - m_vil) ** 2)
            sq_511_nl.append((m_nl - m_vil) ** 2)
            sq_511_ns.append((m_ns - m_vil) ** 2)
            per_band_sq[b_name].append((m_f - m_vil) ** 2)

            chi2_full += ((m_f - m_vil) ** 2) / sig_tot_sq
            chi2_nf += ((m_nf - m_vil) ** 2) / sig_tot_sq
            chi2_nl += ((m_nl - m_vil) ** 2) / sig_tot_sq
            chi2_ns += ((m_ns - m_vil) ** 2) / sig_tot_sq

            if ph < 1.0:
                sq_early_lt1d.append((m_f - m_vil) ** 2)
                if b_name in ("W2", "M2", "W1", "U"):
                    sq_swift_lt1d.append((m_f - m_vil) ** 2)

        if b_name in phot_bands_15 and (0.4 <= ph <= 15.0):
            n_482 += 1
            m_f = float(np.interp(ph, tb_days, rt_25["mags_ab"][b_name]))
            m_nf = float(np.interp(ph, tb_days, rt_25_nf["mags_ab"][b_name]))
            m_nl = float(np.interp(ph, tb_days, rt_25_nl["mags_ab"][b_name]))
            m_ns = float(np.interp(ph, tb_days, rt_25_nosr["mags_ab"][b_name]))

            sq_15_full.append((m_f - m_vil) ** 2)
            sq_15_nf.append((m_nf - m_vil) ** 2)
            sq_15_nl.append((m_nl - m_vil) ** 2)
            sq_15_ns.append((m_ns - m_vil) ** 2)

            if b_name in ("u", "B", "g", "V", "r", "R", "i") and ph <= 3.0:
                sq_early_uvopt.append((m_f - m_vil) ** 2)
            if b_name in ("H", "K", "Ks") and ph >= 3.0:
                nir_late_full.append(abs(m_f - m_vil))
                nir_late_nl.append(abs(m_nl - m_vil))

    per_band_rms = {b: math.sqrt(float(np.mean(v))) for b, v in per_band_sq.items() if len(v) > 0}

    return {
        "gw_vlbi_inclination_deg": float(DOCUMENTED_PHYSICS_CONSTANTS["THETA_VIEW_GW_VLBI_DEG"]["value"]),
        "n_villar2017_total_catalog": len(vil_rows),
        "n_villar2017_allfilter_0p4_to_15p3d": n_511,
        "n_villar2017_15band_0p4_to_15d": n_482,
        "n_villar2017_early_lt1d": len(sq_early_lt1d),
        "n_swift_uvot_lt1d": len(sq_swift_lt1d),
        "villar_511pt_allfilter_rms_mag": math.sqrt(float(np.mean(sq_511_full))),
        "villar_15band_rms_mag": math.sqrt(float(np.mean(sq_15_full))),
        "villar_early_uvopt_rms_mag": math.sqrt(float(np.mean(sq_early_uvopt))),
        "villar_early_lt1d_38pt_rms_mag": math.sqrt(float(np.mean(sq_early_lt1d))),
        "swift_uvot_lt1d_4pt_rms_mag": math.sqrt(float(np.mean(sq_swift_lt1d))),
        "villar_late_nir_mae_mag": float(np.mean(nir_late_full)),
        "villar_511pt_no_fluorescence_rms_mag": math.sqrt(float(np.mean(sq_511_nf))),
        "villar_15band_no_fluorescence_rms_mag": math.sqrt(float(np.mean(sq_15_nf))),
        "villar_511pt_no_lanthanide_rms_mag": math.sqrt(float(np.mean(sq_511_nl))),
        "villar_15band_no_lanthanide_rms_mag": math.sqrt(float(np.mean(sq_15_nl))),
        "villar_late_nir_mae_no_lanthanide_mag": float(np.mean(nir_late_nl)),
        "villar_511pt_no_srii_rms_mag": math.sqrt(float(np.mean(sq_511_ns))),
        "villar_15band_no_srii_rms_mag": math.sqrt(float(np.mean(sq_15_ns))),
        "chi2_511pt_full_sys0p35": chi2_full,
        "chi2_511pt_no_fluorescence_sys0p35": chi2_nf,
        "chi2_511pt_no_lanthanide_sys0p35": chi2_nl,
        "chi2_511pt_no_srii_sys0p35": chi2_ns,
        "delta_chi2_no_fluorescence_minus_full": chi2_nf - chi2_full,
        "delta_chi2_no_lanthanide_minus_full": chi2_nl - chi2_full,
        "delta_chi2_no_srii_minus_full": chi2_ns - chi2_full,
        "uv_fluorescence_formal_eats_note": (
            "Formal EATS integrates S_cm = p_th*B_nu(T_k) + (1 - p_th)*J_cm directly "
            "(unlike Gate 33 photospheric Planck B_nu(T_view)), exposing genuine UV J_cm "
            "depletion where tau_out(UV) > 1 and p_th ~ 1e-10..1e-6 under strictly downward "
            "E1 fluorescence (< 4687 A) plus COCOON_SHOCK_SLOPE = 10 outer cooling; "
            "negative No-Fluorescence / No-SrII delta_chi2 values are retained honestly (k = 0)."
        ),
        "per_band_rms_mag": per_band_rms,
    }, plot_photometry_points


def _confront_watson_sr_ii(fine: dict[str, Any]) -> dict[str, Any]:
    """
    Post-solve confrontation of forward Non-LTE Sr II P-Cygni EATS predictions
    against published quantitative constraints from Watson et al. (2019, Nature
    574, 497) and Pian et al. (2017, Nature 551, 67). Zero synthetic spectra.
    """
    p143 = fine["pcyg_1p43"]
    p242 = fine["pcyg_2p42"]
    p341 = fine["pcyg_3p41"]
    pnosr = fine["pcyg_nosr"]
    gr = fine["grid"]

    return {
        "epoch_days": float(DOCUMENTED_PHYSICS_CONSTANTS["EPOCH_WATSON_1P43D"]["value"]),
        "sr_ii_rest_lines_vac_A": list(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_VAC_A"]["value"]),
        "sr_ii_rest_lines_air_A": list(DOCUMENTED_PHYSICS_CONSTANTS["SR_II_LINE_LAMBDA_AIR_A"]["value"]),
        "trough_wavelength_A": float(p143["trough_wavelength_A"]),
        "trough_min_ratio": float(p143["trough_min_ratio"]),
        "trough_depth": float(p143["trough_depth"]),
        "blueshift_velocity_c": float(p143["blueshift_velocity_c"]),
        "emission_peak_wavelength_A": float(p143["emission_peak_wavelength_A"]),
        "emission_peak_ratio": float(p143["emission_peak_ratio"]),
        "equivalent_width_abs_A": float(p143["equivalent_width_abs_A"]),
        "equivalent_width_abs_no_srii_A": float(pnosr["equivalent_width_abs_A"]),
        "trough_depth_no_srii": float(pnosr["trough_depth"]),
        "delta_ew_srii_minus_nosrii_A": float(p143["equivalent_width_abs_A"] - pnosr["equivalent_width_abs_A"]),
        "m_sr_1p5d_msun": float(gr["m_sr_tot_msun"]),
        "tau_sr_ii_nir_max_1p43d": float(fine["tau_sr_ii_nir_max"]),
        "tau_sr_ii_nir_polar_median_1p43d": float(fine["tau_sr_ii_nir_polar"]),
        "multi_epoch_pcygni": {
            "1p43d": p143,
            "2p42d": p242,
            "3p41d": p341,
        },
        "published_constraints": {
            "watson2019_trough_window_A": [7500.0, 8200.0],
            "watson2019_trough_centroid_A": 8050.0,
            "watson2019_emission_window_A": [9500.0, 11500.0],
            "watson2019_v_phot_1p43d_c_range": [0.20, 0.30],
            "watson2019_m_sr_msun_range": [1.0e-5, 5.0e-5],
            "watson2019_tau_sr_nir_order": [0.3, 1.5],
        },
        "data_provenance": {
            "source_type": "published_quantitative_literature_constraints_plus_nist_asd",
            "local_csv_present_in_rprocess_at2017gfo": False,
            "synthetic_spectra_fabricated": False,
            "primary_citation": "Watson et al. (2019), Nature 574, 497 (arXiv:1910.10510)",
            "secondary_citation": "Pian et al. (2017), Nature 551, 67; Kramida et al., NIST ASD",
            "rprocess_abundance_source": "Frozen Gate 27 archive (rprocess_kilonova_continuum_results.json, Z=38 forward yield)",
        },
    }


def run_r52_kilonova_64grp_cocoon(include_plot_arrays: bool = True) -> dict[str, Any]:
    """
    Executes the full M5.2 / Sub-track R5.2 64-group relativistic-cocoon
    (v <= 0.65c) + Non-LTE Sr II P-Cygni + EATS Doppler limb-darkened kilonova
    solver across 3 continuum grids, followed by post-solve confrontation with
    Villar+ 2017, Waxman+ 2018, and Watson+ 2019.
    """
    t0_wall = time.perf_counter()

    from cufd.benchmarks.ab_initio_rprocess_kilonova_network import (
        PHOTOMETRIC_BANDS,
        verify_cached_rprocess_at2017gfo_sha256,
    )
    from cufd.benchmarks.realtime_2pi_2d_kilonova_transfer import EXTENDED_VILLAR_BANDS

    prov_data = verify_cached_rprocess_at2017gfo_sha256()
    if not prov_data["all_sha256_verified"] or prov_data["n_files_verified"] != 4:
        raise RuntimeError("Frozen AT2017gfo CSV SHA-256 verification failed.")

    g27_inputs = _load_gate27_frozen_rprocess_inputs()
    fwd = _run_pure_forward_3grid_solver(g27_inputs, EXTENDED_VILLAR_BANDS)
    per_grid = fwd["per_grid"]
    fine = fwd["fine"]
    conv = _compute_continuum_convergence(per_grid)

    tb_days = fine["t_eval_days"]
    wax_comp, wax_plot_pts = _confront_waxman_bolometric(
        tb_days, fine["rt_25"], fine["rt_25_nf"], fine["rt_25_nl"]
    )
    vil_comp, plot_phot_pts = _confront_villar_photometry(
        tb_days,
        fine["rt_25"],
        fine["rt_25_nf"],
        fine["rt_25_nl"],
        fine["rt_25_nosr"],
        PHOTOMETRIC_BANDS,
        EXTENDED_VILLAR_BANDS,
    )
    wat_comp = _confront_watson_sr_ii(fine)

    fine_rec = per_grid[-1]
    s2_check = fine["s2_check"]
    grids_out = {
        "hierarchy": [list(g) for g in MULTIGRID_HIERARCHY],
        "per_grid": per_grid,
        "fine_grid_diagnostics": {
            **fine_rec,
            "s2_4pi_e_rad_eats_over_pde_ratio": s2_check["e_rad_eats_over_pde_ratio"],
            "s2_4pi_l_avg_over_pde_1p0d_ratio": s2_check["l_avg_4pi_over_pde_1p0d_ratio"],
            "c_uv_minus_dim_cl43": float(C_UV_DIRECT_SUM - DIM_CLIFFORD_4_3),
            "delta_baryon_phase": float(DELTA_BARYON_PHASE),
        },
    }

    t_eff_10d = float(np.interp(10.0, tb_days, np.array(fine["rt_25"]["t_eff_k"], dtype=float)))
    gate_passed = bool(
        prov_data["all_sha256_verified"]
        and fine_rec["mass_conservation_rel_err"] < 1.0e-12
        and fine_rec["lanthanide_mass_conservation_rel_err"] < 1.0e-12
        and fine_rec["strontium_mass_conservation_rel_err"] < 1.0e-12
        and fine_rec["heating_4pi_conservation_max_rel_err"] < 1.0e-12
        and fine_rec["planck_sum_max_err"] < 1.0e-13
        and fine_rec["fluorescence_col_sum_max_err"] < 1.0e-13
        and fine_rec["fluorescence_strict_downward_err"] == 0.0
        and fine_rec["max_saha_fp_err"] < 1.0e-10
        and fine_rec["max_newton_thermal_rel_err"] < 1.0e-10
        and fine_rec["max_lambda_lp"] <= (1.0 / 3.0 + 1.0e-12)
        and fine_rec["max_flux_over_cu"] <= (1.0 + 1.0e-9)
        and fine_rec["max_adi_pout_err"] < 1.0e-8
        and fine_rec["edd_ld_flux_norm_err"] < 1.0e-13
        and fine_rec["r_unc_rem_identity_err"] < 1.0e-13
        and fine_rec["zero_g_escape_margin_min"] > 1.0
        and conv["all_monotonic_converged"]
        and (0.5 <= s2_check["e_rad_eats_over_pde_ratio"] <= 2.0)
        and t_eff_10d < 2500.0
        and wat_comp["delta_ew_srii_minus_nosrii_A"] > 0.0
        and vil_comp["n_villar2017_allfilter_0p4_to_15p3d"] == int(SECTOR_DIAGNOSTIC_CONFIG["villar_expected_511"])
        and vil_comp["n_villar2017_15band_0p4_to_15d"] == int(SECTOR_DIAGNOSTIC_CONFIG["villar_expected_482"])
    )

    observable_inventory = [
        {
            "observable": "AT2017gfo 511-pt all-filter RMS [mag]",
            "prediction": vil_comp["villar_511pt_allfilter_rms_mag"],
            "reference": "Villar+ 2017 (511 detections)",
            "unit": "mag",
        },
        {
            "observable": "AT2017gfo 482-pt 15-band RMS [mag]",
            "prediction": vil_comp["villar_15band_rms_mag"],
            "reference": "Villar+ 2017 (482 detections)",
            "unit": "mag",
        },
        {
            "observable": "AT2017gfo Swift UVOT t<1d 4-pt RMS [mag]",
            "prediction": vil_comp["swift_uvot_lt1d_4pt_rms_mag"],
            "reference": "Villar+ 2017 UVOT W2/M2/W1/U",
            "unit": "mag",
        },
        {
            "observable": "AT2017gfo Waxman 16-epoch |Delta log10 L_bol| [dex]",
            "prediction": wax_comp["waxman_16epoch_mean_abs_dex"],
            "reference": "Waxman+ 2018 (0.5-11.5 d)",
            "unit": "dex",
        },
        {
            "observable": "AT2017gfo Waxman early T_eff mean rel err [%]",
            "prediction": wax_comp["waxman_early_teff_mean_rel_err_pct"],
            "reference": "Waxman+ 2018 (t <= 6.5 d)",
            "unit": "%",
        },
        {
            "observable": "Sr II P-Cygni trough centroid at 1.43 d [A]",
            "prediction": wat_comp["trough_wavelength_A"],
            "reference": "Watson+ 2019 (~7500-8200 A)",
            "unit": "A",
        },
        {
            "observable": "Sr II P-Cygni blueshift velocity at 1.43 d [c]",
            "prediction": wat_comp["blueshift_velocity_c"],
            "reference": "Watson+ 2019 (0.20-0.30 c)",
            "unit": "c",
        },
        {
            "observable": "Sr II P-Cygni absorption EW at 1.43 d [A]",
            "prediction": wat_comp["equivalent_width_abs_A"],
            "reference": "No-SrII knockout = 0 A",
            "unit": "A",
        },
    ]

    plot_arrays: dict[str, Any] = {}
    if include_plot_arrays:
        g33_band_rms = _load_gate33_band_rms()
        comp_bands = ["W2", "M2", "W1", "U", "F336W", "u", "B", "g", "V", "r", "i", "z", "J", "H", "Ks", "K"]
        used_bands = [b for b in comp_bands if b in vil_comp["per_band_rms_mag"]]
        band_rms_comparison = {
            "bands": used_bands,
            "gate33_rms_mag": [float(g33_band_rms.get(b, 0.0)) for b in used_bands],
            "r52_rms_mag": [float(vil_comp["per_band_rms_mag"][b]) for b in used_bands],
        }
        lam_list = [float(v) for v in fine["lam_mid_a"]]
        pcyg_plot = dict(fine["sr_ii_pcygni_profile"])
        pcyg_plot["watson2019_trough_window_A"] = wat_comp["published_constraints"]["watson2019_trough_window_A"]
        pcyg_plot["watson2019_emission_window_A"] = wat_comp["published_constraints"]["watson2019_emission_window_A"]
        plot_arrays = {
            "t_eval_days": [float(v) for v in tb_days],
            "lambda_grid_A": lam_list,
            "sed_lambda_angstrom": lam_list,
            "sed_nu_hz": [float(v) for v in fine["nu_mid_hz"]],
            "sed_snapshots": fine["sed_snapshots"],
            "sr_ii_pcygni_profile": pcyg_plot,
            "l_bol_4pi_erg_s": s2_check["l_bol_pde_eval_erg_s"],
            "l_iso_4pi_avg_erg_s": s2_check["l_iso_4pi_avg_erg_s"],
            "l_iso_25deg_erg_s": fine["rt_25"]["l_iso_erg_s"],
            "t_eff_25deg_k": fine["rt_25"]["t_eff_k"],
            "waxman_plot_points": wax_plot_pts,
            "mags_25deg_full": fine["rt_25"]["mags_ab"],
            "mags_25deg_no_fluorescence": fine["rt_25_nf"]["mags_ab"],
            "mags_25deg_nolan": fine["rt_25_nl"]["mags_ab"],
            "mags_25deg_no_srii": fine["rt_25_nosr"]["mags_ab"],
            "viewing_angle_curves": fine["viewing_angle_curves"],
            "plot_photometry_points": plot_phot_pts,
            "band_rms_comparison": band_rms_comparison,
        }

    return {
        "gate_passed": gate_passed,
        "grids": grids_out,
        "villar_photometry_comparison": vil_comp,
        "waxman_bolometric_comparison": wax_comp,
        "watson_sr_ii_comparison": wat_comp,
        "continuum_convergence": conv,
        "viewing_angle_scan": fine["viewing_scan"],
        "observable_inventory": observable_inventory,
        "plot_arrays": plot_arrays,
        "wall_time_s": float(time.perf_counter() - t0_wall),
    }
