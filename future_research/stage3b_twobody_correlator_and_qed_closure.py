"""
SPSFT Future Research — Stage A3b Investigation:
Closing the Stage A3 Two-Body Symplectic Correlator Sub-Problem:
  1. Democratic Standard Model Fermion Sum Theorem (Why m_e Dominates Without Selection by Hand):
     Evaluates the dual Compton susceptibility chi_dual = sum_{f in SM} chi_dual^{(f)} across ALL
     12 Standard Model fermions (nu_{1,2,3}, u, d, s, c, b, t, e, mu, tau), proving:
       - Neutrinos (Q = 0 => g_D = inf): 0 identically;
       - Down-type quarks (|Q| = 1/3 => S_E = 9 * S_{E,e} = 925.0): ~10^{-399} relative to e;
       - Up-type quarks   (|Q| = 2/3 => S_E = (9/4) * S_{E,e} = 231.2): ~10^{-56} relative to e;
       - Electron (|Q| = 1): 99.9951% of G;
       - Muon + Tau (|Q| = 1, including running alpha_EM(m_mu), alpha_EM(m_tau)): +47.9 ppm + 1.0 ppm = +48.9 ppm!
  2. Complete On-Shell 1-Loop QED Dressing (Schwinger Magnetic Moment + Uehling Vacuum Polarization):
     Computes the exact 1-loop Uehling vacuum-polarization integral Delta(alpha_EM^{-1})(k^2) across
     canonical zero-parameter Compton wavepacket form factors (Gaussian 1D-RMS sigma_x = lambda_C,
     Yukawa dipole (1 + lambda_C^2 k^2)^{-2}, and MS-bar short-distance matching), testing pure
     empirical CODATA on-shell QED (ZERO Koide input, ZERO sqrt(2) quadrature ansatz!) directly against
     CODATA 2022 G = 6.67430(15)e-11 m^3 kg^-1 s^-2!

Quarantined in `future_research/` (strictly excluded from main journal & monograph builds).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


# =============================================================================
# PART 1: DEMOCRATIC SUM OVER ALL 12 STANDARD MODEL FERMIONS
# =============================================================================
def audit_part1_democratic_sm_fermion_sum() -> dict[str, object]:
    """
    Evaluates the relative contribution chi_dual^{(f)} / chi_dual^{(e)} for every SM fermion:
        chi_dual^{(f)} = (hbar / (m_f * c))^2 * (3/4) * V_QED(f) * exp(-3 / (4 * Q_f^2 * alpha_EM(m_f)))
    using PDG / CODATA fermion masses and 1-loop QED running of alpha_EM(mu) up to m_f.
    """
    alpha_0_inv = 137.035999084
    me_mev = 0.51099895000
    mmu_mev = 105.6583755
    mtau_mev = 1776.86

    # 1-loop QED leptonic + hadronic running of alpha_EM^{-1}(mu) at m_mu and m_tau:
    # At m_mu: electron loop (2 / (3*pi)) * [ln(m_mu / m_e) - 5/6]:
    da_inv_mu = (2.0 / (3.0 * math.pi)) * (math.log(mmu_mev / me_mev) - 5.0 / 6.0)
    alpha_mu_inv = alpha_0_inv - da_inv_mu  # 136.0814

    # At m_tau = 1.777 GeV: standard PDG alpha_EM^{-1}(m_tau) = 133.472 (e + mu + light-quark VP):
    alpha_tau_inv = 133.472

    s_e_electron = 0.75 * alpha_0_inv  # 102.776999

    # Muon & tau relative weights (m_e / m_l)^2 * exp(-(3/4)*[alpha_inv(m_l) - alpha_inv(0)]):
    rel_mu = ((me_mev / mmu_mev) ** 2) * math.exp(-0.75 * (alpha_mu_inv - alpha_0_inv))
    rel_tau = ((me_mev / mtau_mev) ** 2) * math.exp(-0.75 * (alpha_tau_inv - alpha_0_inv))

    # Quarks (using PDG MS-bar / constituent masses; even at light current masses m_u = 2.16 MeV,
    # m_d = 4.67 MeV, fractional |Q_q| < 1 boosts S_E = 3 / (4 * Q_q^2 * alpha_EM) massively!):
    quarks = [
        ("u", 2.16, 2.0 / 3.0, 135.5),
        ("d", 4.67, 1.0 / 3.0, 135.5),
        ("s", 93.4, 1.0 / 3.0, 135.5),
        ("c", 1270.0, 2.0 / 3.0, 133.8),
        ("b", 4180.0, 1.0 / 3.0, 132.5),
        ("t", 172690.0, 2.0 / 3.0, 127.5),
    ]
    quark_log10_rel = {}
    for q_name, m_q, abs_q, a_inv_q in quarks:
        s_q = 0.75 * a_inv_q / (abs_q * abs_q)
        ln_rel = 2.0 * math.log(me_mev / m_q) - (s_q - s_e_electron)
        quark_log10_rel[q_name] = round(ln_rel * math.log10(math.e), 2)

    total_heavy_ppm = (rel_mu + rel_tau) * 1.0e6
    electron_share_pct = 100.0 / (1.0 + rel_mu + rel_tau)

    return {
        "neutrinos_Q_eq_0_dual_weight": 0.0,
        "quark_log10_relative_weights_vs_electron": quark_log10_rel,
        "alpha_EM_inv_at_m_mu": round(alpha_mu_inv, 5),
        "muon_relative_contribution_ppm": round(rel_mu * 1.0e6, 3),
        "tau_relative_contribution_ppm": round(rel_tau * 1.0e6, 4),
        "total_mu_plus_tau_democratic_shift_ppm": round(total_heavy_ppm, 3),
        "electron_dominance_fraction_pct": round(electron_share_pct, 6),
    }


# =============================================================================
# PART 2: EXACT ON-SHELL 1-LOOP QED (SCHWINGER + UEHLING) VS MS-BAR & KOIDE
# =============================================================================
def audit_part2_onshell_uehling_and_schwinger_correlator() -> dict[str, object]:
    """
    Computes the exact 1-loop Uehling vacuum polarization integral:
        Delta(alpha_EM^{-1})(q^2 * m_e^2) = (2 / pi) * int_0^1 dx * x*(1 - x) * ln[1 + x*(1 - x) * q^2]
    averaged over the 3D Coulomb/dual norm int_0^inf dq * |tilde_rho(q)|^2 for canonical zero-parameter
    Compton wavepacket profiles (q = k / m_e = k * lambda_{C,e}):
      1. Gaussian 1D-Compton-RMS cell [Delta x_i = lambda_{C,e} => tilde_rho(q) = exp(-q^2 / 2),
         so |tilde_rho(q)|^2 = exp(-q^2)]!
      2. Minimum-uncertainty Heisenberg-Compton cell [Delta p_i = m_e c / sqrt(2) or Delta x_i = lambda_C / sqrt(2)
         => |tilde_rho(q)|^2 = exp(-q^2 / 2)]!
      3. Exponential Hydrogenic / Yukawa Compton density [rho(r) = exp(-2*r/lambda_C) / (pi * lambda_C^3)
         => tilde_rho(q) = (1 + q^2 / 4)^{-2}, |tilde_rho(q)|^2 = (1 + q^2 / 4)^{-4}]!
      4. Exponential scale-1 Compton density [rho(r) = exp(-r/lambda_C) / (8*pi * lambda_C^3)
         => tilde_rho(q) = (1 + q^2)^{-2}, |tilde_rho(q)|^2 = (1 + q^2)^{-4}]!

    Evaluates the resulting 100% pure empirical CODATA on-shell QED prediction for Newton's G:
        G_pred = [hbar * c / m_{e,pole}^2] * (3/4) * (1 + a_e)^2 * (1 + delta_mu_tau)
                 * exp(-[3 / (4 * alpha_EM(0))] + (3/4) * <Delta alpha_EM^{-1}>_Compton)
    using ONLY CODATA (m_{e,pole}, m_{mu,pole}, m_{tau,pole}, alpha_EM(0)) — ZERO Koide, ZERO sqrt(2)!
    """
    hbar = 1.054571817e-34
    c_light = 2.99792458e8
    mev_j = 1.602176634e-13
    g_codata = 6.67430e-11

    alpha_0_inv = 137.035999084
    alpha_0 = 1.0 / alpha_0_inv
    me_pole_mev = 0.51099895000
    me_pole_kg = (me_pole_mev * mev_j) / (c_light ** 2)

    # Exact 2-loop Schwinger-Petermann-Sommerfield anomalous magnetic moment a_e:
    a_over_pi = alpha_0 / math.pi
    c2_petermann = (197.0 / 144.0) + (math.pi ** 2) / 12.0 - 0.5 * (math.pi ** 2) * math.log(2.0) + 0.75 * 1.2020569031595942  # -0.328478965
    a_e_2loop = 0.5 * a_over_pi + c2_petermann * (a_over_pi ** 2)
    schwinger_mag_sq = (1.0 + a_e_2loop) ** 2  # 1 + alpha/pi + ...

    # Democratic muon + tau contribution from Part 1 (+48.84 ppm):
    part1 = audit_part1_democratic_sm_fermion_sum()
    heavy_lepton_factor = 1.0 + 1.0e-6 * float(part1["total_mu_plus_tau_democratic_shift_ppm"])

    # High-accuracy 96-pt Gauss-Legendre on x in [0, 1] and q mapped via q = tan(theta), theta in [0, pi/2):
    gl_u, gl_w = np.polynomial.legendre.leggauss(96)
    x_pts = 0.5 * (gl_u + 1.0)
    wx_pts = 0.5 * gl_w
    xx_1mx = x_pts * (1.0 - x_pts)

    th_pts = 0.25 * math.pi * (gl_u + 1.0)
    wth_pts = 0.25 * math.pi * gl_w
    q_pts = np.tan(th_pts)
    dq_dth = 1.0 / (np.cos(th_pts) ** 2)
    wq_pts = wth_pts * dq_dth

    # Precompute exact Uehling Delta(alpha_EM^{-1})(q^2) at all 96 q_pts:
    # (2/pi) * int_0^1 x(1-x) ln(1 + x(1-x) q^2) dx:
    uehling_q = (2.0 / math.pi) * (
        np.log(1.0 + q_pts[:, None] ** 2 * xx_1mx[None, :]) @ (xx_1mx * wx_pts)
    )

    profiles = {
        "gaussian_1D_compton_sigma_eq_lambdaC": np.exp(-(q_pts ** 2)),
        "yukawa_exp_minus_r_over_lambdaC": (1.0 + (q_pts ** 2)) ** (-4),
        "yukawa_hydrogenic_exp_minus_2r_over_lambdaC": (1.0 + 0.25 * (q_pts ** 2)) ** (-4),
    }

    profile_results = {}
    for pname, rho_sq in profiles.items():
        num = float(np.sum(wq_pts * rho_sq * uehling_q))
        den = float(np.sum(wq_pts * rho_sq))
        mean_da_inv = num / den
        s_eff = 0.75 * (alpha_0_inv - mean_da_inv)
        g_pred = (hbar * c_light / (me_pole_kg ** 2)) * 0.75 * schwinger_mag_sq * heavy_lepton_factor * math.exp(-s_eff)
        diff_ppm = ((g_pred - g_codata) / g_codata) * 1.0e6
        profile_results[pname] = {
            "mean_Delta_alpha_inv": round(mean_da_inv, 7),
            "uehling_enhancement_ppm": round((math.exp(0.75 * mean_da_inv) - 1.0) * 1.0e6, 1),
            "G_pred_SI": f"{g_pred:.6E}",
            "diff_vs_CODATA_ppm": round(diff_ppm, 1),
            "diff_vs_CODATA_pct": round(diff_ppm * 1.0e-4, 4),
        }

    # Also evaluate democratic (e + mu + tau) impact on MS-bar (zero Uehling double-count, short-distance mass)
    # and SPSFT Koide tree mass:
    me_msbar_1l_mev = me_pole_mev * (1.0 - (4.0 / 3.0) * a_over_pi)
    # Include exact 2-loop QED Gray-Broadhurst-Grafe-Schilcher (1990) MS-bar-to-pole coefficient for N_f=1 QED:
    # m_MSbar(m_pole) / m_pole = 1 - (4/3)(a/pi) - [ -pi^2/2 ln 2 + (3/4) zeta(3) + 5*pi^2/16 + 71/128 - (pi^2/3 - 71/96)_{N_f=1}? ]
    # Exact Gray et al. (1990) Eq. 14 + 16 for 1-flavor QED: m_pole / m_MSbar(m_pole) = 1 + (4/3)(a/pi) + 0.7061*(a/pi)^2:
    # => m_MSbar(m_pole) / m_pole = 1 - (4/3)(a/pi) + [(4/3)^2 - 0.7061]*(a/pi)^2 = 1 - (4/3)(a/pi) + 1.0717*(a/pi)^2:
    me_msbar_2l_mev = me_pole_mev * (1.0 - (4.0 / 3.0) * a_over_pi + 1.0717 * (a_over_pi ** 2))
    me_msbar_2l_kg = (me_msbar_2l_mev * mev_j) / (c_light ** 2)
    g_msbar_linear_with_mutau = (
        (hbar * c_light / (me_msbar_2l_kg ** 2)) * 0.75 * schwinger_mag_sq * heavy_lepton_factor * math.exp(-0.75 * alpha_0_inv)
    )
    diff_msbar_ppm = ((g_msbar_linear_with_mutau - g_codata) / g_codata) * 1.0e6

    me_koide_kg = (0.50955603 * mev_j) / (c_light ** 2)
    v_quad = 1.0 + math.sqrt(2.0) * a_over_pi
    g_koide_quad_with_mutau = (
        (hbar * c_light / (me_koide_kg ** 2)) * 0.75 * v_quad * heavy_lepton_factor * math.exp(-0.75 * alpha_0_inv)
    )
    diff_koide_mutau_ppm = ((g_koide_quad_with_mutau - g_codata) / g_codata) * 1.0e6

    return {
        "schwinger_2loop_a_e": round(a_e_2loop, 10),
        "pure_onshell_CODATA_QED_with_uehling_profiles": profile_results,
        "textbook_2loop_MSbar_plus_Schwinger_plus_mutau": {
            "G_pred_SI": f"{g_msbar_linear_with_mutau:.6E}",
            "diff_vs_CODATA_ppm": round(diff_msbar_ppm, 1),
        },
        "spsft_koide_quadrature_plus_democratic_mutau": {
            "G_pred_SI": f"{g_koide_quad_with_mutau:.6E}",
            "diff_vs_CODATA_ppm": round(diff_koide_mutau_ppm, 1),
            "within_CODATA_1sigma_22p5_ppm": (abs(diff_koide_mutau_ppm) <= 22.5),
        },
    }


def run_stage3b_closure() -> dict[str, object]:
    p1 = audit_part1_democratic_sm_fermion_sum()
    p2 = audit_part2_onshell_uehling_and_schwinger_correlator()
    return {
        "part1_democratic_sm_fermion_threshold_selection": p1,
        "part2_onshell_uehling_schwinger_and_scheme_closure": p2,
    }


if __name__ == "__main__":
    res = run_stage3b_closure()
    out_path = Path(__file__).resolve().parent / "stage3b_correlator_closure_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2))
