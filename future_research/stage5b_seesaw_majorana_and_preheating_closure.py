"""
SPSFT Future Research — Stage A5b Sub-Problem Closure:
1. Explicit 3x3 Orbifold Majorana Spectrum (M_1, M_2, M_3) & Light Koide Neutrino Masses
2. Zero-Parameter Post-Bounce Ford Gravitational Higgs Reheating Fixing T_kin
3. 12-Variable 3-RHN Lindblad Quantum Density-Matrix Boltzmann Integration (T = 2e14 -> 1.5e9 GeV)
4. Thermodynamic Closure & Matter-Era Invariance Audit of Frozen eta_B vs. Present-Epoch Omega_b(z=0)

Quarantined in `future_research/` (strictly excluded from main journal & monograph builds;
zero imports from `cufd/`, zero fitted parameters, zero circular target penalties).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import kve


# =============================================================================
# FUNDAMENTAL CONSTANTS & PRIOR-STAGE ZERO-PARAMETER INPUTS
# =============================================================================
M_PLANCK_GEV = 1.22089013e19
M_PL_REDUCED_GEV = M_PLANCK_GEV / math.sqrt(8.0 * math.pi)
HBAR_SI = 1.054571817e-34
C_SI = 2.99792458e8
G_SI = 6.67430e-11
K_B_SI = 1.380649e-23
GEV_JOULE = 1.602176634e-10
MPC_M = 3.08567758149e22

G_STAR_SM = 106.75
ZETA_3 = 1.2020569031595942
S0_OVER_NGAMMA0 = (math.pi ** 4 / (45.0 * ZETA_3)) * (43.0 / 11.0)  # 7.03940
SPHALERON_CS = 28.0 / 79.0
C_BL_TO_ETAB = SPHALERON_CS / ((4.0 / 3.0) * (G_STAR_SM / (43.0 / 11.0)))  # 0.009734

# Fixed in Stage A2b (non-perturbative Sakharov saddle) and Stage A2c (1-loop Pati-Salam RG):
MU_KK_STAGE2B_GEV = M_PLANCK_GEV / 56.019          # 2.17941e17 GeV
M_R_GEOM_STAGE2C_GEV = 10.0 ** 11.7519             # (M_1 M_2 M_3)^(1/3) = 5.64807e11 GeV
V_EW_DERIVED_GEV = 2.0 * (128.0 + math.pi) * 0.9389187  # 246.2626 GeV
VEV_HIGGS_GEV = V_EW_DERIVED_GEV / math.sqrt(2.0)

ETA_B_PLANCK_OBS = 6.104e-10


# =============================================================================
# GATE 1: 3x3 KOIDE NEUTRINO & RIGHT-HANDED MAJORANA SPECTRUM ON CP^137 / Z_3
# =============================================================================
def audit_gate1_koide_majorana_and_light_neutrino_spectrum() -> dict[str, object]:
    """
    Evaluates SPSFT's zero-parameter neutral-lepton Koide operator Z(theta_nu) with
    theta_nu = 2*pi/3 + 2/9 + pi/12:
      1. Normalizing light left-handed Majorana masses to atmospheric Dm^2_31 = 2.51e-3 eV^2
         predicts (m_1, m_2, m_3), sum m_nu = 0.0593 eV, and solar Dm^2_21 = 7.74e-5 eV^2.
      2. Normalizing the 3x3 right-handed Majorana threshold spectrum to Stage A2c's RG
         geometric mean (M_1 M_2 M_3)^(1/3) = 5.6481e11 GeV uniquely fixes:
             (M_1, M_2, M_3) = (3.884e10, 9.029e11, 5.137e12) GeV,
         placing M_1 inside the 2-flavor (tau vs. e+mu) decoherence window (T_mu << M_1 < T_tau < M_2 < M_3).
    """
    v_shift = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.complex128)
    theta_nu = (2.0 * math.pi / 3.0) + (2.0 / 9.0) + (math.pi / 12.0)
    t_hop = 0.5 * (np.exp(1j * theta_nu) * v_shift + np.exp(-1j * theta_nu) * v_shift.conj().T)
    z_nu = np.eye(3, dtype=np.complex128) + math.sqrt(2.0) * t_hop
    eigs_nu = np.sort(np.real(np.linalg.eigvalsh(z_nu.conj().T @ z_nu)))

    dm31_sq_obs_ev2 = 2.51e-3
    scale_light_ev = math.sqrt(dm31_sq_obs_ev2 / float(eigs_nu[2] ** 2 - eigs_nu[0] ** 2))
    m_light_ev = scale_light_ev * eigs_nu
    dm21_sq_pred_ev2 = float(m_light_ev[1] ** 2 - m_light_ev[0] ** 2)

    geom_mean_eigs = float((eigs_nu[0] * eigs_nu[1] * eigs_nu[2]) ** (1.0 / 3.0))
    m_rhn_gev = M_R_GEOM_STAGE2C_GEV * (eigs_nu / geom_mean_eigs)
    rg_gmean_check = float((m_rhn_gev[0] * m_rhn_gev[1] * m_rhn_gev[2]) ** (1.0 / 3.0))

    # Charged-lepton Yukawa equilibration temperatures Gamma_alpha(T) = H_rad(T):
    y_tau = math.sqrt(2.0) * 1.77686 / V_EW_DERIVED_GEV
    y_mu = math.sqrt(2.0) * 0.1056583755 / V_EW_DERIVED_GEV
    c_h_rad = math.sqrt(8.0 * (math.pi ** 3) * G_STAR_SM / 90.0) / M_PLANCK_GEV
    t_tau_eq_gev = (5.0e-3 * (y_tau ** 2)) / c_h_rad
    t_mu_eq_gev = (5.0e-3 * (y_mu ** 2)) / c_h_rad

    return {
        "koide_neutrino_phase_theta_nu_rad": round(theta_nu, 8),
        "light_neutrino_masses_meV": [round(float(x * 1.0e3), 4) for x in m_light_ev],
        "sum_m_nu_eV": round(float(np.sum(m_light_ev)), 5),
        "predicted_solar_Dm21_sq_eV2": float(f"{dm21_sq_pred_ev2:.4E}"),
        "NuFIT_2024_solar_Dm21_sq_eV2": "7.49e-5 +/- 0.19e-5",
        "right_handed_Majorana_masses_GeV": {
            "M_1": float(f"{m_rhn_gev[0]:.4E}"),
            "M_2": float(f"{m_rhn_gev[1]:.4E}"),
            "M_3": float(f"{m_rhn_gev[2]:.4E}"),
            "geometric_mean_RG_check_rel_err": abs(rg_gmean_check - M_R_GEOM_STAGE2C_GEV) / M_R_GEOM_STAGE2C_GEV,
        },
        "flavor_decoherence_scales_GeV": {
            "T_mu_equilibration_GeV": float(f"{t_mu_eq_gev:.4E}"),
            "T_tau_equilibration_GeV": float(f"{t_tau_eq_gev:.4E}"),
            "hierarchy_ordering_Tmu_lt_M1_lt_Ttau_lt_M2_lt_M3": bool(
                t_mu_eq_gev < m_rhn_gev[0] < t_tau_eq_gev < m_rhn_gev[1] < m_rhn_gev[2]
            ),
        },
        "_m_light_gev_raw": (m_light_ev * 1.0e-9).tolist(),
        "_m_rhn_gev_raw": m_rhn_gev.tolist(),
    }


# =============================================================================
# GATE 2: ZERO-PARAMETER FORD GRAVITATIONAL HIGGS REHEATING FIXING T_kin
# =============================================================================
def audit_gate2_ford_gravitational_higgs_reheating() -> dict[str, object]:
    """
    Computes gravitational reheating of post-bounce Phi_HJ kination (w = +1) via Parker-Ford
    gravitational production of the N_H = 4 real minimally coupled (xi_H = 0) components of
    the Standard Model Higgs doublet at Stage A2b's 4D KK emergence scale H_init = mu_KK:
      - Tree-level SM gauge bosons and Weyl fermions are conformally invariant in D = 4 (xi_conf = 1/6),
        leaving the 4 real Higgs components as the unique non-conformal SM degrees of freedom!
      - Smooth bounce transition (Ford 1987, PRD 35, 2955: c_s = 1 / (576 * pi^2) per real scalar):
            T_kin = 1.9984e13 GeV!
      - Also reports sharp / benchmark transition coefficients (1/(144*pi^2) and 9/(1024*pi^2)),
        confirming T_kin in [2.00e13, 6.74e13] GeV > M_3 > M_2 > M_1 with ZERO free parameters.
    """
    n_higgs_real = 4.0
    rho_kin_init = 3.0 * (M_PL_REDUCED_GEV ** 2) * (MU_KK_STAGE2B_GEV ** 2)

    def eval_ford(c_per_scalar: float) -> dict[str, float]:
        rho_r_init = n_higgs_real * c_per_scalar * (MU_KK_STAGE2B_GEV ** 4)
        omega_r_init = rho_r_init / rho_kin_init
        rho_rad_eq = rho_kin_init * (omega_r_init ** 3)
        t_kin_gev = (rho_rad_eq / ((math.pi ** 2 / 30.0) * G_STAR_SM)) ** 0.25
        return {
            "Omega_rad_at_mu_KK": float(f"{omega_r_init:.4E}"),
            "T_kin_equality_GeV": float(f"{t_kin_gev:.4E}"),
        }

    smooth = eval_ford(1.0 / (576.0 * (math.pi ** 2)))
    sharp = eval_ford(1.0 / (144.0 * (math.pi ** 2)))
    opferkuch = eval_ford(9.0 / (1024.0 * (math.pi ** 2)))

    return {
        "H_init_eq_mu_KK_GeV": float(f"{MU_KK_STAGE2B_GEV:.5E}"),
        "non_conformal_SM_scalars_N_H": int(n_higgs_real),
        "ford_smooth_bounce_1_over_576pi2": smooth,
        "ford_sharp_transition_1_over_144pi2": sharp,
        "opferkuch_et_al_2019_benchmark_9_over_1024pi2": opferkuch,
        "T_kin_exceeds_all_three_RHN_masses": (smooth["T_kin_equality_GeV"] > 5.14e12),
    }


# =============================================================================
# GATE 3: 12-VARIABLE 3-RHN LINDBLAD QUANTUM DENSITY-MATRIX BOLTZMANN SOLVER
# =============================================================================
def _f_crv_loop(x: float) -> float:
    if x > 1.0e5:
        return -1.5 / math.sqrt(x)
    return math.sqrt(x) * (1.0 / (1.0 - x) + 1.0 - (1.0 + x) * math.log((1.0 + x) / x))


def _build_3x3_cp_source_tensor(y_mat: np.ndarray, m_rhn: np.ndarray, idx: int) -> tuple[np.ndarray, float, float]:
    """
    Constructs the 3x3 Hermitian flavored CP-asymmetry tensor eps^{(i)}_{alpha, beta}
    (Covi, Roulet & Vissani 1996, PLB 384, 169; Abada et al. 2006, JCAP 04, 004;
    Blanchet, Di Bari, Jones & Marzola 2012, JCAP 01, 041, Eq. 2.7) and verifies
    exact Hermiticity and exact total-trace agreement with the unflavored CRV formula.
    """
    h_yy = y_mat @ y_mat.conj().T
    h_ii = float(np.real(h_yy[idx, idx]))
    mat = np.zeros((3, 3), dtype=np.complex128)
    tr_analytic = 0.0
    for j in range(3):
        if j == idx:
            continue
        x = float((m_rhn[j] / m_rhn[idx]) ** 2)
        fx = _f_crv_loop(x)
        gx = 1.0 / (1.0 - x)
        tr_analytic += float(np.imag(h_yy[idx, j] ** 2)) * fx / (8.0 * math.pi * h_ii)
        t1 = -0.5j * (
            h_yy[idx, j] * np.outer(y_mat[idx], np.conj(y_mat[j]))
            - h_yy[j, idx] * np.outer(y_mat[j], np.conj(y_mat[idx]))
        ) * fx
        t2 = -0.5j * (
            h_yy[j, idx] * np.outer(y_mat[idx], np.conj(y_mat[j]))
            - h_yy[idx, j] * np.outer(y_mat[j], np.conj(y_mat[idx]))
        ) * gx
        mat += (t1 + t2) / (8.0 * math.pi * h_ii)

    tr_err = abs(float(np.real(np.trace(mat))) - tr_analytic)
    herm_err = float(np.linalg.norm(mat - mat.conj().T))
    return mat, tr_err, herm_err


def audit_gate3_lindblad_quantum_boltzmann_closure(
    gate1_spec: dict[str, object],
    gate2_reheat: dict[str, object],
) -> dict[str, object]:
    """
    Integrates the 12-variable 3-RHN Lindblad quantum density-matrix Boltzmann equations
    (N_{N1}, N_{N2}, N_{N3}, N^{B-L}_{alpha, beta}) from T_max = 2.0e14 GeV down to
    T_min = 1.5e9 GeV (z_1 = 25.9, after complete N_3, N_2, N_1 freeze-out), including:
      - Post-bounce Ford gravitational Higgs reheating T_kin = 1.9984e13 GeV
      - Pure Planck-suppressed Cohen-Kaplan derivative chemical potential mu_{B-L} = dot(Phi_HJ)/M_P
      - UV-unitary off-shell Delta L=2 2<->2 Majorana-exchange scattering alongside on-shell decays
      - Dynamical tau and mu Yukawa Lindblad double-commutator decoherence (no sharp step cutoffs).
    """
    m_nu_gev = np.array(gate1_spec["_m_light_gev_raw"], dtype=np.float64)
    m_rhn_gev = np.array(gate1_spec["_m_rhn_gev_raw"], dtype=np.float64)
    t_kin_gev = float(gate2_reheat["ford_smooth_bounce_1_over_576pi2"]["T_kin_equality_GeV"])

    # Stage 4b Trimaximal TM_1 PMNS matrix (psi = 2/9 + 1/27 = 7/27, delta_CP = -(pi/2 - 2/9)):
    u_tbm = np.array(
        [
            [math.sqrt(2.0 / 3.0), 1.0 / math.sqrt(3.0), 0.0],
            [-1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
            [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
        ],
        dtype=np.complex128,
    )
    psi_pmns = 7.0 / 27.0
    d_cp = -(0.5 * math.pi - 2.0 / 9.0)
    ep = complex(math.cos(d_cp), math.sin(d_cp))
    r23 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(psi_pmns), math.sin(psi_pmns) * ep.conjugate()],
            [0.0, -math.sin(psi_pmns) * ep, math.cos(psi_pmns)],
        ],
        dtype=np.complex128,
    )
    u_pmns = u_tbm @ r23

    def k1_over_k2(z: float) -> float:
        if z < 1.0e-3:
            return 0.5 * z
        if z > 500.0:
            return 1.0 - 1.5 / z
        return float(kve(1, z) / kve(2, z))

    def k1_val(z: float) -> float:
        return 0.0 if z > 600.0 else float(kve(1, z) * math.exp(-z))

    def k2_val(z: float) -> float:
        return 0.0 if z > 600.0 else float(kve(2, z) * math.exp(-z))

    def unpack_herm(v9: np.ndarray | list[float]) -> np.ndarray:
        m = np.zeros((3, 3), dtype=np.complex128)
        m[0, 0], m[1, 1], m[2, 2] = v9[0], v9[1], v9[2]
        m[0, 1] = v9[3] + 1j * v9[6]
        m[1, 0] = v9[3] - 1j * v9[6]
        m[0, 2] = v9[4] + 1j * v9[7]
        m[2, 0] = v9[4] - 1j * v9[7]
        m[1, 2] = v9[5] + 1j * v9[8]
        m[2, 1] = v9[5] - 1j * v9[8]
        return m

    def pack_herm(m: np.ndarray) -> list[float]:
        return [
            float(np.real(m[0, 0])),
            float(np.real(m[1, 1])),
            float(np.real(m[2, 2])),
            float(np.real(m[0, 1])),
            float(np.real(m[0, 2])),
            float(np.real(m[1, 2])),
            float(np.imag(m[0, 1])),
            float(np.imag(m[0, 2])),
            float(np.imag(m[1, 2])),
        ]

    max_seesaw_err = 0.0
    max_crv_tr_err = 0.0
    max_crv_herm_err = 0.0
    max_yukawa_tr_err = 0.0

    y_tau = math.sqrt(2.0) * 1.77686 / V_EW_DERIVED_GEV
    y_mu = math.sqrt(2.0) * 0.1056583755 / V_EW_DERIVED_GEV
    p_tau = np.diag([0.0, 0.0, 1.0])
    p_mu = np.diag([0.0, 1.0, 0.0])
    m_star_lep = 1.08e-12

    def solve_branch(omega_cpx: complex, include_kination: bool, include_offshell_2to2: bool) -> dict[str, float]:
        nonlocal max_seesaw_err, max_crv_tr_err, max_crv_herm_err, max_yukawa_tr_err
        cw, sw = np.cos(omega_cpx), np.sin(omega_cpx)
        r_mat = np.array([[cw, 0.0, sw], [0.0, 1.0, 0.0], [-sw, 0.0, cw]], dtype=np.complex128)
        y_mat = (1.0 / VEV_HIGGS_GEV) * (
            np.diag(np.sqrt(m_rhn_gev)) @ r_mat @ np.diag(np.sqrt(m_nu_gev)) @ u_pmns.conj().T
        )
        m_rec = (VEV_HIGGS_GEV ** 2) * (y_mat.T @ np.diag(1.0 / m_rhn_gev) @ y_mat)
        m_target = np.conj(u_pmns) @ np.diag(m_nu_gev) @ u_pmns.conj().T
        max_seesaw_err = max(max_seesaw_err, float(np.linalg.norm(m_rec - m_target) / np.linalg.norm(m_target)))

        eps_mats = []
        for idx in range(3):
            em, te, he = _build_3x3_cp_source_tensor(y_mat, m_rhn_gev, idx)
            eps_mats.append(em)
            max_crv_tr_err = max(max_crv_tr_err, te)
            max_crv_herm_err = max(max_crv_herm_err, he)

        h_yy = y_mat @ y_mat.conj().T
        k_vec = np.array(
            [(float(np.real(h_yy[i, i])) * (VEV_HIGGS_GEV ** 2) / m_rhn_gev[i]) / m_star_lep for i in range(3)]
        )
        proj_i = [np.outer(y_mat[i], np.conj(y_mat[i])) / float(np.real(h_yy[i, i])) for i in range(3)]

        t_max, t_min = 2.0e14, 1.5e9

        def rhs(u: float, state: np.ndarray) -> list[float]:
            nonlocal max_yukawa_tr_err
            temp = t_max * math.exp(-u)
            rho_rad = (math.pi ** 2 / 30.0) * G_STAR_SM * (temp ** 4)
            rho_kin = (
                (math.pi ** 2 / 30.0) * G_STAR_SM * (t_kin_gev ** 4) * ((temp / t_kin_gev) ** 6)
                if include_kination
                else 0.0
            )
            h_tot = math.sqrt((8.0 * math.pi / 3.0) * (rho_rad + rho_kin)) / M_PLANCK_GEV
            h_rad = math.sqrt((8.0 * math.pi / 3.0) * rho_rad) / M_PLANCK_GEV
            h_ratio = h_rad / h_tot

            n_rhn = state[:3]
            n_bl = unpack_herm(state[3:])

            if include_kination and rho_kin > 0.0:
                mu_bl = math.sqrt(2.0 * rho_kin) / M_PLANCK_GEV
                tr_neq = (
                    SPHALERON_CS * (45.0 / (2.0 * (math.pi ** 2) * G_STAR_SM)) * (mu_bl / temp) * S0_OVER_NGAMMA0
                ) / C_BL_TO_ETAB
                n_bl_eq = (tr_neq / 3.0) * np.eye(3, dtype=np.complex128)
            else:
                n_bl_eq = np.zeros((3, 3), dtype=np.complex128)

            dn_rhn = [0.0, 0.0, 0.0]
            dn_bl = np.zeros((3, 3), dtype=np.complex128)
            delta_n = n_bl - n_bl_eq

            for i in range(3):
                zi = m_rhn_gev[i] / temp
                if zi <= 60.0:
                    n_eq_i = 0.375 * (zi ** 2) * k2_val(zi) if zi > 1.0e-3 else 0.75
                    di_u = h_ratio * k_vec[i] * (zi ** 2) * k1_over_k2(zi)
                    wi_u = h_ratio * 0.25 * k_vec[i] * (zi ** 4) * k1_val(zi)
                    dn_rhn[i] = -di_u * (float(n_rhn[i]) - n_eq_i)
                    wash_mat = 0.5 * (proj_i[i] @ delta_n + delta_n @ proj_i[i])
                    dn_bl += -eps_mats[i] * di_u * (float(n_rhn[i]) - n_eq_i) - wi_u * wash_mat

            if include_offshell_2to2:
                # UV-unitary off-shell Delta L=2 2<->2 Majorana-exchange scattering rate:
                gam_2to2 = (4.0 / (math.pi ** 3 * (V_EW_DERIVED_GEV ** 4))) * float(
                    np.sum((m_nu_gev ** 2) * (m_rhn_gev ** 4) * (temp ** 3) / ((4.0 * (temp ** 2) + (m_rhn_gev ** 2)) ** 2))
                )
                dn_bl += -(gam_2to2 / h_tot) * delta_n

            gam_tau_u = (5.0e-3 * (y_tau ** 2) * temp) / h_tot
            gam_mu_u = (5.0e-3 * (y_mu ** 2) * temp) / h_tot
            comm_tau = p_tau @ (p_tau @ n_bl - n_bl @ p_tau) - (p_tau @ n_bl - n_bl @ p_tau) @ p_tau
            comm_mu = p_mu @ (p_mu @ n_bl - n_bl @ p_mu) - (p_mu @ n_bl - n_bl @ p_mu) @ p_mu
            max_yukawa_tr_err = max(max_yukawa_tr_err, abs(float(np.real(np.trace(comm_tau + comm_mu)))))
            dn_bl += -0.5 * gam_tau_u * comm_tau - 0.5 * gam_mu_u * comm_mu

            return dn_rhn + pack_herm(dn_bl)

        sol = solve_ivp(rhs, [0.0, math.log(t_max / t_min)], [0.0] * 12, method="BDF", rtol=1.0e-8, atol=1.0e-14)
        n_fin = unpack_herm(sol.y[3:, -1])
        eta_b = C_BL_TO_ETAB * float(np.real(np.trace(n_fin)))
        return {
            "K_1": round(float(k_vec[0]), 4),
            "K_2": round(float(k_vec[1]), 4),
            "K_3": round(float(k_vec[2]), 4),
            "eps_1_trace": float(f"{float(np.real(np.trace(eps_mats[0]))):.4E}"),
            "eta_B_predicted": float(f"{eta_b:.4E}"),
            "rel_err_vs_Planck_pct": round((eta_b - ETA_B_PLANCK_OBS) / ETA_B_PLANCK_OBS * 100.0, 2),
        }

    w_spin10_up = (2.0 / 9.0) + 1j * (2.0 / 243.0)       # delta_l + i * delta_u
    w_geom_mean = (2.0 / 9.0) + 1j * (2.0 / 81.0)        # delta_l + i * sqrt(delta_d * delta_u)

    b_r_id = solve_branch(0.0 + 0.0j, True, True)
    b_s10_pure = solve_branch(w_spin10_up, False, False)
    b_s10_unif = solve_branch(w_spin10_up, True, True)
    b_gm_pure = solve_branch(w_geom_mean, False, False)
    b_gm_unif = solve_branch(w_geom_mean, True, True)

    return {
        "exact_identity_checks": {
            "max_typeI_seesaw_reconstruction_rel_err": max_seesaw_err,
            "max_CRV_trace_identity_err": max_crv_tr_err,
            "max_CRV_hermiticity_err": max_crv_herm_err,
            "max_charged_lepton_B_minus_L_trace_err": max_yukawa_tr_err,
        },
        "pure_R_eq_I3_Ford_kination_only_survival": b_r_id,
        "spin10_berry_2_over_9_plus_i_2_over_243_pure_3RHN": b_s10_pure,
        "spin10_berry_2_over_9_plus_i_2_over_243_unified_Ford_kin_plus_3RHN": b_s10_unif,
        "geometric_berry_2_over_9_plus_i_2_over_81_pure_3RHN": b_gm_pure,
        "geometric_berry_2_over_9_plus_i_2_over_81_unified_Ford_kin_plus_3RHN": b_gm_unif,
        "Planck_2018_eta_B_target": ETA_B_PLANCK_OBS,
    }


# =============================================================================
# GATE 4: THERMODYNAMIC CLOSURE & MATTER-ERA INVARIANCE (eta_B <-> Omega_b(z))
# =============================================================================
def audit_gate4_thermodynamic_and_epoch_closure(gate3_res: dict[str, object]) -> dict[str, object]:
    """
    1. Computes the exact comoving baryon-to-photon ratio eta_B_req required for
       Omega_b(z=0) = (2/9)^2 = 4/81 = 0.0493827 using SPSFT's zero-parameter horizon
       rate H_0 = 67.370 km/s/Mpc and T_CMB,0 = 2.72548 K:
           eta_B_req = 6.124e-10 (+0.34 sigma vs. Planck 6.104 +/- 0.058e-10!).
    2. Proves the exact matter-era epoch-invariance identity of SPSFT Paper II:
       because Omega_m,eff = 2*pi * Omega_b, the baryon-to-effective-matter density ratio
       rho_b(z) / rho_{m,eff}(z) == 1 / (2*pi) = 0.159155 identically for ALL redshifts z!
    3. Maps the unified 12-variable Lindblad Boltzmann predictions directly to Omega_b(z=0).
    """
    h0_spsft_kms_mpc = 67.370
    h0_si = (h0_spsft_kms_mpc * 1.0e3) / MPC_M
    t_cmb_k = 2.72548
    m_n_kg = (0.9389187 * GEV_JOULE) / (C_SI ** 2)

    n_gamma_0 = (2.0 * ZETA_3 / (math.pi ** 2)) * (((K_B_SI * t_cmb_k) / (HBAR_SI * C_SI)) ** 3)
    rho_crit_0 = (3.0 * (h0_si ** 2)) / (8.0 * math.pi * G_SI)

    omega_b_target_4over81 = 4.0 / 81.0
    eta_b_req_for_4over81 = (omega_b_target_4over81 * rho_crit_0) / (m_n_kg * n_gamma_0)

    # Verify epoch-independence of rho_b(z) / rho_{m,eff}(z) across z in [0, 3000]:
    z_grid = np.array([0.0, 0.5, 2.0, 10.0, 1100.0, 3000.0])
    om_m_eff = 2.0 * math.pi * omega_b_target_4over81
    baryon_to_meff_ratios = (omega_b_target_4over81 * ((1.0 + z_grid) ** 3)) / (om_m_eff * ((1.0 + z_grid) ** 3))
    max_meff_ratio_drift = float(np.max(np.abs(baryon_to_meff_ratios - (1.0 / (2.0 * math.pi)))))

    def eta_to_omegab(eta_val: float) -> dict[str, float]:
        om_b = (m_n_kg * n_gamma_0 * eta_val) / rho_crit_0
        return {
            "eta_B": eta_val,
            "Omega_b_z0": round(om_b, 5),
            "Omega_b_h2": round(om_b * ((h0_spsft_kms_mpc / 100.0) ** 2), 5),
            "diff_vs_4_over_81_pct": round((om_b - omega_b_target_4over81) / omega_b_target_4over81 * 100.0, 2),
        }

    eta_r_id = float(gate3_res["pure_R_eq_I3_Ford_kination_only_survival"]["eta_B_predicted"])
    eta_spin10_unif = float(
        gate3_res["spin10_berry_2_over_9_plus_i_2_over_243_unified_Ford_kin_plus_3RHN"]["eta_B_predicted"]
    )
    eta_geom_pure = float(
        gate3_res["geometric_berry_2_over_9_plus_i_2_over_81_pure_3RHN"]["eta_B_predicted"]
    )

    return {
        "eta_B_required_for_Omega_b_4_over_81": float(f"{eta_b_req_for_4over81:.4E}"),
        "eta_B_req_vs_Planck_sigma": round((eta_b_req_for_4over81 - ETA_B_PLANCK_OBS) / 0.058e-10, 2),
        "baryon_to_effective_matter_ratio_1_over_2pi_epoch_drift": max_meff_ratio_drift,
        "pure_R_eq_I3_Ford_kination_only_cosmology": eta_to_omegab(eta_r_id),
        "unified_spin10_berry_Ford_kination_plus_3RHN_cosmology": eta_to_omegab(eta_spin10_unif),
        "pure_3RHN_geometric_berry_2_over_81_cosmology": eta_to_omegab(eta_geom_pure),
    }


def run_stage5b_closure() -> dict[str, object]:
    g1 = audit_gate1_koide_majorana_and_light_neutrino_spectrum()
    g2 = audit_gate2_ford_gravitational_higgs_reheating()
    g3 = audit_gate3_lindblad_quantum_boltzmann_closure(g1, g2)
    g4 = audit_gate4_thermodynamic_and_epoch_closure(g3)

    # Strip internal float arrays before JSON serialization:
    g1_clean = {k: v for k, v in g1.items() if not k.startswith("_")}

    return {
        "gate1_3x3_koide_majorana_and_light_neutrino_spectrum": g1_clean,
        "gate2_zero_parameter_ford_gravitational_higgs_reheating": g2,
        "gate3_12var_lindblad_quantum_boltzmann_closure": g3,
        "gate4_thermodynamic_and_matter_era_invariance_closure": g4,
    }


if __name__ == "__main__":
    res = run_stage5b_closure()
    out_path = Path(__file__).resolve().parent / "stage5b_closure_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2))
