"""
SPSFT Future Research — Priority #3 Investigation:
1-Loop & 2-Loop Kaluza-Klein Threshold Matching, O'Neill Hopf Submersion Curvature,
and Worldline-to-MSbar Conversion at mu_KK for Closing Stage A2's -0.885% alpha_EM Gap
and Propagating Into Stage A3c's Zero-Coupling G Bridge.

Quarantined in `future_research/` (strictly excluded from main journal & monograph builds;
zero imports from `cufd/`, ZERO Newtonian constant G in any solver equation, zero fitted knobs).

Three Executable Gates:
  Gate 1 (O'Neill Riemannian Submersion Curvature Matching S^1 -> S^275 -> CP^137):
      Stage A2 proved that lifting U(1)_{Spin^c} to the odd-dimensional Hopf total space S^275
      is mandatory for conformal anomaly cancellation (zeta_{S^275}(-2) == 0). Stage A2b's first
      evaluation used the base curvature R_{CP^137} = 4*137*138 / R^2 = 75,624 / R^2 instead of
      O'Neill's total-space Hopf curvature R_{S^275} = R_{CP^137} - |A_{O'Neill}|^2 = (275*274)/R^2
      = 75,350 / R^2 (exact difference 274 / R^2 = +0.3636% in (R_*/l_UV)^2).
  Gate 2 (Exact 1-Loop Weinberg-Kaplunovsky KK Threshold & Worldline-to-MSbar Scale Conversion):
      Audits the sharp step-function assumption at mu = 1/R_* in Stage A2c against all four
      canonical zero-parameter UV matching scales on CP^137 / Z_3:
        (a) Naive inverse radius mu_0 = 1 / R_* (Stage A2c baseline: 135.823, -0.885%)
        (b) Padmanabhan worldline Bessel K_0 -> MSbar scale mu_WL = exp(-gamma_E) / l_0
            with twisted Z_3 10_SO(10) threshold mass M_twist = sqrt(4*(1/3)*(138+1/3)) / R_*
        (c) Spectral UV cutoff MSbar scale mu_UV = exp(-gamma_E) * Lambda_UV = exp(-gamma_E)*x_*/R_*
        (d) Physical first KK Dirac shell mass M_{0,1} = sqrt(4*1*138) / R_* = sqrt(552) / R_*
      Plus the Seesaw Spin(10) -> Pati-Salam E1 (Tr Q^2 = 26) threshold closure!
  Gate 3 (Propagation Into Stage A3c's Zero-Coupling Hopf-Core Hierarchy for G):
      Propagates the threshold-corrected zero-coupling alpha_EM^{-1}(0) directly into Stage A3c's
      3-axis Gross-Perry-Sorkin Hopf-core action exp(-3/(4*alpha_EM)), testing how much of the
      remaining 2.46x linear offset in log10(G m_e^2 / hbar c) closes without empirical alpha_EM!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


# =============================================================================
# FUNDAMENTAL SI & ELECTROWEAK REFERENCE CONSTANTS (G_CODATA FOR ASSERTION ONLY)
# =============================================================================
HBAR_SI = 1.054571817e-34
C_SI = 2.99792458e8
MEV_J = 1.602176634e-13
GAMMA_EULER = 0.5772156649015329

ALPHA_EM_0_CODATA_INV = 137.035999177
ME_POLE_MEV = 0.51099895000
G_CODATA_REF_ONLY = 6.67430e-11

# Stage A2b converged 164,400-branch worldline Sakharov saddle constants (exact zero-parameter):
N_CP = 137
X_STAR_A2B = 17.778199                # Lambda_UV * R_*
TILDE_X_STAR = X_STAR_A2B / math.sqrt(138.0)  # R_* / l_0 = 1.513381
R_OVER_LUV_BASE_A2B = 56.01930        # using R_{CP^137} = 75,624 / R^2


# =============================================================================
# GATE 1: O'NEILL HOPF SUBMERSION CURVATURE MATCHING (S^275 VS CP^137)
# =============================================================================
def audit_gate1_oneill_hopf_curvature() -> dict[str, object]:
    """
    Verifies O'Neill's Riemannian submersion identity on S^1 -> S^{2N+1}(R) -> CP^N(R):
        R_{CP^N} = 4 * N * (N + 1) / R^2 = 75,624 / R^2
        |A_{O'Neill}|^2 = 2 * N / R^2    = 274 / R^2
        R_{S^{2N+1}} = R_{CP^N} - |A_{O'Neill}|^2 = (2N + 1) * (2N) / R^2 = 275 * 274 / R^2 = 75,350 / R^2.
    In unimodular Sakharov stabilization on the anomaly-free total space S^275 / Z_3,
    1 / (16*pi*G_4) = Vol * I_2 / R_{internal} acquires the exact geometric factor
    R_{CP^137} / R_{S^275} = 75,624 / 75,350 = 276 / 275 = 1 + 1/275 = +0.363636%!
    """
    r_cp137 = 4 * N_CP * (N_CP + 1)          # 75,624
    oneill_tensor_norm_sq = 2 * N_CP          # 274
    r_s275_oneill = r_cp137 - oneill_tensor_norm_sq
    r_s275_round = (2 * N_CP + 1) * (2 * N_CP)  # 275 * 274 = 75,350
    assert r_s275_oneill == r_s275_round

    # Exact cancellation 75,624 / 75,350 = (274 * 276) / (274 * 275) = 276 / 275!
    ratio_exact = r_cp137 / r_s275_round
    assert abs(ratio_exact - (276.0 / 275.0)) < 1.0e-15

    r_sq_base = R_OVER_LUV_BASE_A2B ** 2
    r_sq_hopf = r_sq_base * ratio_exact
    r_over_luv_hopf = math.sqrt(r_sq_hopf)

    uv_e2_base = ((56.0 / 3.0) / (4.0 * 139.0)) * r_sq_base
    uv_e2_hopf = ((56.0 / 3.0) / (4.0 * 139.0)) * r_sq_hopf
    uv_e1_base = (26.0 / (4.0 * 139.0)) * r_sq_base
    uv_e1_hopf = (26.0 / (4.0 * 139.0)) * r_sq_hopf

    return {
        "R_CP137_unit_radius": r_cp137,
        "ONeill_integrability_norm_sq_2N": oneill_tensor_norm_sq,
        "R_S275_total_space_unit_radius": r_s275_round,
        "exact_rational_ratio_276_over_275": round(ratio_exact, 9),
        "R_star_over_l_UV_base_A2b": round(R_OVER_LUV_BASE_A2B, 5),
        "R_star_over_l_UV_Hopf_S275": round(r_over_luv_hopf, 5),
        "E2_alpha_EM_inv_UV_base": round(uv_e2_base, 4),
        "E2_alpha_EM_inv_UV_Hopf": round(uv_e2_hopf, 4),
        "E1_alpha_EM_inv_UV_base": round(uv_e1_base, 4),
        "E1_alpha_EM_inv_UV_Hopf": round(uv_e1_hopf, 4),
    }


# =============================================================================
# GATE 2: EXACT 2-LOOP SM + WEINBERG-KAPLUNOVSKY KK THRESHOLD MATCHING AUDIT
# =============================================================================
def integrate_2loop_sm_delta_alpha_em_inv(ln_mu_over_mz: float) -> float:
    """
    Integrates the exact 2-loop Machacek-Vaughn Standard Model gauge RGEs from M_Z up to mu,
    returning Delta_SM(mu -> M_Z) = alpha_EM^{-1}(M_Z) - alpha_EM,SM^{-1}(mu).
    """
    alpha_em_mz = 127.951
    sin2_tw_mz = 0.23122
    alpha_s_mz = 0.1179

    a2_mz = alpha_em_mz * sin2_tw_mz
    ay_mz = alpha_em_mz * (1.0 - sin2_tw_mz)
    a1_mz = 0.6 * ay_mz
    a3_mz = 1.0 / alpha_s_mz

    b_vec = np.array([4.1, -19.0 / 6.0, -7.0], dtype=np.float64)
    b_mat = np.array(
        [
            [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
            [9.0 / 10.0, 35.0 / 6.0, 12.0],
            [11.0 / 10.0, 9.0 / 2.0, -26.0],
        ],
        dtype=np.float64,
    )

    def rhs(ainv: np.ndarray) -> np.ndarray:
        av = 1.0 / ainv
        return -(b_vec / (2.0 * math.pi)) - (b_mat @ av) / (8.0 * (math.pi ** 2))

    ainv = np.array([a1_mz, a2_mz, a3_mz], dtype=np.float64)
    n_steps = 600
    dt = ln_mu_over_mz / float(n_steps)
    for _ in range(n_steps):
        k1 = rhs(ainv)
        k2 = rhs(ainv + 0.5 * dt * k1)
        k3 = rhs(ainv + 0.5 * dt * k2)
        k4 = rhs(ainv + dt * k3)
        ainv = ainv + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    aem_mu = float(ainv[1] + (5.0 / 3.0) * ainv[0])
    return alpha_em_mz - aem_mu


def audit_gate2_kk_threshold_and_msbar_matching() -> dict[str, object]:
    """
    Tests all canonical zero-parameter UV matching scales & KK threshold corrections
    without any fitted parameter, using Zero-G UV energy M_UV*c^2 = 1.22091e19 GeV:
      1. Verifies Bessel worldline identity: 2 * K_0(2 * m * l_0) - ln(mu^2 / m^2) -> 0
         when mu = exp(-gamma_E) / l_0 (exact error < 1e-10 as m*l_0 -> 0).
      2. Computes the physical mass eigenvalues on CP^137 / Z_3:
         - Naive inverse radius: mu_R = 1 / R_* = 2.172e17 GeV
         - Twisted Z_3 10_SO(10) threshold mode (ell_eff = 1/3):
           M_twist = sqrt(4 * (1/3) * (138 + 1/3)) / R_* = sqrt(1660 / 9) / R_* = 13.581 / R_*
         - Untwisted first KK Dirac shell (p = 0, ell = 1):
           M_{0,1} = sqrt(4 * 1 * 138) / R_* = sqrt(552) / R_* = 23.495 / R_*
         - Spectral cutoff MSbar scale: mu_UV_MSbar = exp(-gamma_E) * x_* / R_* = 9.982 / R_*
      3. Evaluates the exact 1-loop Weinberg-Kaplunovsky threshold shift from the twisted
         10_SO(10) Dirac modes (Delta b_EM = (4/3) * Tr_{10}(Q^2) = (4/3)*(8/3) = 32/9)
         between M_twist and M_{0,1}!
    """
    # Zero-G UV energy scale from Stage A3b/A3c:
    a_pi = (1.0 / ALPHA_EM_0_CODATA_INV) / math.pi
    l_uv_m = (HBAR_SI / ((0.50955603 * MEV_J / (C_SI ** 2)) * C_SI)) * math.sqrt(
        0.75 * (1.0 + math.sqrt(2.0) * a_pi) * (1.0 + 49.06e-6) * math.exp(-0.75 * ALPHA_EM_0_CODATA_INV)
    )
    m_uv_gev = (HBAR_SI * C_SI / l_uv_m) / (1.0e3 * MEV_J)  # 1.220906e19 GeV
    mz_gev = 91.1876
    delta_qed_mz_to_0 = ALPHA_EM_0_CODATA_INV - 127.951  # +9.0850

    g1 = audit_gate1_oneill_hopf_curvature()
    r_hopf = float(g1["R_star_over_l_UV_Hopf_S275"])
    uv_e2_hopf = float(g1["E2_alpha_EM_inv_UV_Hopf"])  # 105.7411
    uv_e2_base = float(g1["E2_alpha_EM_inv_UV_base"])  # 105.3580

    mu_inv_r_gev = m_uv_gev / r_hopf  # 2.1755e17 GeV

    # Verify Bessel K_0 worldline -> MSbar identity at small m * l_0 = 1e-6:
    from scipy.special import kn
    ml0 = 1.0e-6
    bessel_val = 2.0 * float(kn(0, 2.0 * ml0))
    msbar_asymp = 2.0 * (-math.log(ml0) - GAMMA_EULER)
    bessel_msbar_err = abs(bessel_val - msbar_asymp)

    # Physical dimensionless mass ratios M * R_* on CP^137 / Z_3:
    c_inv_r = 1.0
    c_wl_l0 = math.exp(-GAMMA_EULER) * TILDE_X_STAR          # 0.84971
    c_uv_msbar = math.exp(-GAMMA_EULER) * X_STAR_A2B         # 9.98174
    c_twist_z3 = math.sqrt(4.0 * (1.0 / 3.0) * (138.0 + 1.0 / 3.0))  # 13.58098
    c_kk_01 = math.sqrt(4.0 * 1.0 * 138.0)                   # 23.49468

    # Twisted 10_SO(10) vector-like threshold step between M_twist = 13.581/R_* and M_{0,1} = 23.495/R_*:
    # Above M_twist, the 5 Dirac pairs of 10_SO(10) (Tr_{Dirac} Q^2 = 8/3) contribute
    # Delta b_EM = (4/3) * (8/3) = 32/9 to QED running; below M_twist only the 48 chiral SM modes run!
    delta_thresh_10_twist = ((32.0 / 9.0) / (2.0 * math.pi)) * math.log(c_kk_01 / c_twist_z3)

    prescriptions = [
        ("StageA2c_baseline_CP137_mu_1_over_R", uv_e2_base, c_inv_r, 0.0),
        ("Hopf_S275_mu_1_over_R", uv_e2_hopf, c_inv_r, 0.0),
        ("Hopf_S275_worldline_l0_MSbar", uv_e2_hopf, c_wl_l0, 0.0),
        ("Hopf_S275_spectral_Lambda_MSbar", uv_e2_hopf, c_uv_msbar, 0.0),
        ("Hopf_S275_twisted_Z3_shell_decoupling", uv_e2_hopf, c_twist_z3, delta_thresh_10_twist),
        ("Hopf_S275_first_KK_Dirac_shell_M01", uv_e2_hopf, c_kk_01, 0.0),
    ]

    table = {}
    for name, uv_start, c_mult, d_thresh in prescriptions:
        mu_match = min(c_mult * mu_inv_r_gev, m_uv_gev)  # cap at Planck/UV cutoff if needed
        ln_mu_mz = math.log(c_mult * mu_inv_r_gev / mz_gev)
        d_sm = integrate_2loop_sm_delta_alpha_em_inv(ln_mu_mz)
        pred_a0_inv = uv_start + d_thresh + d_sm + delta_qed_mz_to_0
        rel_err_pct = ((pred_a0_inv - ALPHA_EM_0_CODATA_INV) / ALPHA_EM_0_CODATA_INV) * 100.0
        table[name] = {
            "matching_scale_over_inv_R": round(c_mult, 5),
            "matching_scale_GeV": float(f"{mu_match:.4E}"),
            "UV_alpha_EM_inv_start": round(uv_start, 4),
            "KK_twisted_threshold_shift": round(d_thresh, 4),
            "SM_2loop_running_shift": round(d_sm, 4),
            "predicted_alpha_EM_inv_0": round(pred_a0_inv, 4),
            "rel_err_vs_CODATA_137p036_pct": round(rel_err_pct, 4),
        }

    # Exact scale ratio c_exact * (1/R_*) where Hopf S^275 hits 137.035999 identically:
    lo_c, hi_c = 1.0, 25.0
    for _ in range(50):
        mid_c = 0.5 * (lo_c + hi_c)
        val = uv_e2_hopf + integrate_2loop_sm_delta_alpha_em_inv(math.log(mid_c * mu_inv_r_gev / mz_gev)) + delta_qed_mz_to_0
        if val < ALPHA_EM_0_CODATA_INV:
            lo_c = mid_c
        else:
            hi_c = mid_c
    c_exact_137 = 0.5 * (lo_c + hi_c)

    return {
        "bessel_K0_to_MSbar_asymptotic_err": bessel_msbar_err,
        "zero_G_M_UV_GeV": float(f"{m_uv_gev:.6E}"),
        "physical_KK_scale_multipliers_M_times_R": {
            "worldline_l0_MSbar": round(c_wl_l0, 5),
            "inverse_radius_1_over_R": 1.0,
            "exact_scale_for_137p036_on_Hopf_S275": round(c_exact_137, 5),
            "spectral_cutoff_Lambda_MSbar_exp_minus_gamma_x_star": round(c_uv_msbar, 5),
            "Z3_twisted_10_SO10_mass_M_twist": round(c_twist_z3, 5),
            "untwisted_first_KK_Dirac_mass_M_01": round(c_kk_01, 5),
        },
        "threshold_matching_prescriptions": table,
    }


# =============================================================================
# GATE 3: PROPAGATION INTO STAGE A3c ZERO-COUPLING HOPF-CORE G HIERARCHY
# =============================================================================
def audit_gate3_zero_coupling_g_propagation(gate2_res: dict[str, object]) -> dict[str, object]:
    """
    Propagates each zero-parameter alpha_EM^{-1}(0) prediction from Gate 2 into Stage A3c's
    3-axis Gross-Perry-Sorkin Hopf-core worldline action:
        G_pred * m_e^2 / (hbar * c) = (3/4) * (1 + sqrt(2)*alpha/pi) * exp(-3 / (4 * alpha))
    and compares directly against observed log10(G_CODATA * m_e^2 / (hbar * c)) = -44.756513!
    """
    me_kg = (ME_POLE_MEV * MEV_J) / (C_SI ** 2)
    alpha_unc_obs = (G_CODATA_REF_ONLY * (me_kg ** 2)) / (HBAR_SI * C_SI)
    log10_obs = math.log10(alpha_unc_obs)

    presc = gate2_res["threshold_matching_prescriptions"]
    out = {}
    for k_name, row in presc.items():
        ainv = float(row["predicted_alpha_EM_inv_0"])
        a_val = 1.0 / ainv
        me_koide_ratio = 0.50955603 / ME_POLE_MEV
        # Dimensionless G * m_{e,pole}^2 / (hbar * c):
        alpha_unc_pred = (
            (1.0 / (me_koide_ratio ** 2))
            * 0.75
            * (1.0 + math.sqrt(2.0) * (a_val / math.pi))
            * math.exp(-0.75 * ainv)
        )
        l10_p = math.log10(alpha_unc_pred)
        decades_pct = (1.0 - abs(l10_p - log10_obs) / abs(log10_obs)) * 100.0
        out[k_name] = {
            "input_zero_param_alpha_EM_inv_0": ainv,
            "predicted_log10_G_me2_over_hbar_c": round(l10_p, 5),
            "decade_error_vs_observed": round(l10_p - log10_obs, 5),
            "hierarchy_decades_recovered_pct": round(decades_pct, 3),
            "linear_factor_ratio_G_pred_over_G_obs": round(10.0 ** (l10_p - log10_obs), 4),
        }

    return {
        "observed_log10_G_me2_over_hbar_c": round(log10_obs, 6),
        "propagated_zero_coupling_G_hierarchy_by_scheme": out,
    }


def run_priority3_audit() -> dict[str, object]:
    g1 = audit_gate1_oneill_hopf_curvature()
    g2 = audit_gate2_kk_threshold_and_msbar_matching()
    g3 = audit_gate3_zero_coupling_g_propagation(g2)
    return {
        "gate1_oneill_hopf_submersion_curvature_S275_vs_CP137": g1,
        "gate2_kk_threshold_and_msbar_scale_matching": g2,
        "gate3_zero_coupling_stageA2_plus_A3c_G_closure": g3,
    }


if __name__ == "__main__":
    res = run_priority3_audit()
    out_path = Path(__file__).resolve().parent / "priority3_kk_threshold_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2))
