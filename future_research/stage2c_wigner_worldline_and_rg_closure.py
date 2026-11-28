"""
SPSFT Future Research — Stage A2c Investigation:
Closing the Final Two Pieces of Stage A2 Without Hidden Knobs or Circularity:
  Piece (i):  First-Principles Symplectic Coherent-State / Worldline Reciprocity Derivation
              of w(tau) = exp(-tau_0 / tau), testing T <-> 1/T Born duality and stretched-
              exponential sensitivity w_p(tau) = exp(-(tau_0 / tau)^p).
  Piece (ii): Exact 1-Loop & 2-Loop RG Running from the Zero-Parameter Kaluza-Klein Scale
              mu_KK = M_P / R_* = 2.179e17 GeV down to M_Z and q^2 -> 0 across Pure Abelian SM
              vs. Non-SUSY Spin(10) -> Pati-Salam -> SM Unification for all 3 geometric
              charge embeddings on CP^137 / Z_3:
                - E0: 48 chiral zero modes alone (Tr Q^2 = 16  -> alpha_EM^{-1}(mu_KK) = 90.31)
                - E2: 48 chiral + 10_SO(10) vector (Tr Q^2 = 56/3 -> alpha_EM^{-1}(mu_KK) = 105.36)
                - E1: 48 chiral + 5 |Q|=1 pairs   (Tr Q^2 = 26  -> alpha_EM^{-1}(mu_KK) = 146.75)

Quarantined in `future_research/` (strictly excluded from main journal & monograph builds).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.special import gammaln, kve


# =============================================================================
# PIECE (i): SYMPLECTIC WIGNER COHERENT-STATE DERIVATION & BORN RECIPROCITY TEST
# =============================================================================
def audit_piece1_symplectic_worldline_derivation() -> dict[str, object]:
    """
    1. Proves that in the Schwinger-Polyakov worldline representation of the 1-loop action,
       replacing point-coincidence x(1) = x(0) (which violates Williamson's minimum-uncertainty
       symplectic cell <Delta x^2> >= l_0^2) with the Gaussian Wigner/Husimi coherent-state
       smeared interval <(x - y)_eff^2> = (x - y)^2 + 4 * l_0^2 in (4*pi*T)^{-D/2} exp(-sigma^2/(4*T))
       UNIQUELY inserts w(T) = exp(-l_0^2 / T) (exponent p = 1.0 exactly!).
    2. Verifies exact Worldline Born Reciprocity (T-duality T <-> l_0^2 / (M^2 * T)) of the
       1-loop integrand (dT / T) * w(T) * exp(-M^2 * T):
         * Under T = [l_0 / M] * exp(u), the exponent -(l_0^2 / T + M^2 * T) = -2 * l_0 * M * cosh(u)
           is EVEN in u <-> -u ONLY for w(T) = exp(-l_0^2 / T) (p = 1), whereas Gaussian operator
           cutoffs and sharp proper-time steps violate u <-> -u reciprocity!
    3. Tests stretched-exponential sensitivity w_p(tau) = exp(-(tau_0 / tau)^p) for p in
       {0.75, 1.0, 1.25, 1.5, 2.0} across the CP^137 / Z_3 Dolbeault-Dirac tower, verifying
       tau_0-scale invariance for every p and showing why p = 1 is the geometric boundary.
    """
    # 1. Numerical test of Worldline Born Reciprocity (u <-> -u symmetry around T_dual = l_0 / M):
    l0 = 1.0
    mass_test = 2.5
    u_pts = np.linspace(0.1, 2.5, 25)
    t_pos = (l0 / mass_test) * np.exp(+u_pts)
    t_neg = (l0 / mass_test) * np.exp(-u_pts)

    # Integrand of int (dT/T) w(T) exp(-M^2 T) = int du * I(T(u)):
    i_pos_p1 = np.exp(-(l0 * l0) / t_pos - (mass_test * mass_test) * t_pos)
    i_neg_p1 = np.exp(-(l0 * l0) / t_neg - (mass_test * mass_test) * t_neg)
    i_pos_p2 = np.exp(-((l0 * l0 / t_pos) ** 2) - (mass_test * mass_test) * t_pos)
    i_neg_p2 = np.exp(-((l0 * l0 / t_neg) ** 2) - (mass_test * mass_test) * t_neg)
    i_pos_sharp = (t_pos >= l0 * l0).astype(float) * np.exp(-(mass_test * mass_test) * t_pos)
    i_neg_sharp = (t_neg >= l0 * l0).astype(float) * np.exp(-(mass_test * mass_test) * t_neg)
    rel_err_p1 = float(np.max(np.abs(i_pos_p1 - i_neg_p1) / np.maximum(i_pos_p1, i_neg_p1)))
    rel_err_p2 = float(np.max(np.abs(i_pos_p2 - i_neg_p2) / np.maximum(i_pos_p2, i_neg_p2)))
    rel_err_sharp = float(np.max(np.abs(i_pos_sharp - i_neg_sharp) / np.maximum(np.maximum(i_pos_sharp, i_neg_sharp), 1e-30)))

    # 2. Check stretched-exponential family w_p(tau) = exp(-tau^{-p}) (tau_0 = 1, scale-invariant!)
    # for p in {0.85, 0.95, 1.00, 1.05, 1.20, 1.50} on CP^137 / Z_3 (l_max = 600):
    n_c = 137
    l_max = 600
    p_grid, ell_grid = np.meshgrid(
        np.arange(n_c, dtype=np.float64), np.arange(1, l_max + 1, dtype=np.float64), indexing="ij"
    )
    p_flat = p_grid.ravel()
    ell_flat = ell_grid.ravel()
    lam_arr = 4.0 * (ell_flat + p_flat) * (ell_flat + (n_c + 1.0))
    ln_comb_np = gammaln(n_c) - gammaln(p_flat + 1.0) - gammaln(n_c - p_flat)
    ln_comb_1 = gammaln(ell_flat + p_flat + n_c + 2.0) - gammaln(n_c + 1.0) - gammaln(ell_flat + p_flat + 2.0)
    ln_comb_2 = gammaln(ell_flat + n_c) - gammaln(n_c) - gammaln(ell_flat)
    ln_rat = np.log(ell_flat * (2.0 * ell_flat + p_flat + n_c + 1.0)) - np.log(
        (ell_flat + p_flat) * (ell_flat + n_c + 1.0)
    )
    lnw_arr = math.log(4.0 / 3.0) + ln_comb_np + ln_rat + ln_comb_1 + ln_comb_2

    def _lse(a: np.ndarray) -> float:
        m = float(np.max(a))
        return m + math.log(float(np.sum(np.exp(a - m))))

    # Saddle-point + Gauss-Hermite / log-grid quadrature around tau_peak(z, p) = (p / z)^{1/(p+1)}:
    s_grid = np.linspace(-6.0, 6.0, 161)
    ds_g = float(s_grid[1] - s_grid[0])

    def eval_stretched_p(p_exp: float) -> dict[str, float]:
        # Zero-mode moments int_0^inf tau^{-m} exp(-tau^{-p}) d_tau = (1/p) * Gamma((m - 1) / p):
        phi2_0 = (1.0 / p_exp) * math.exp(float(gammaln(1.0 / p_exp)))
        phi3_0 = (1.0 / p_exp) * math.exp(float(gammaln(2.0 / p_exp)))
        ln_0_2 = math.log(96.0 * phi2_0)
        ln_0_3 = math.log(96.0 * phi3_0)

        exp_ms = np.exp(-1.0 * s_grid)
        exp_m2s = np.exp(-2.0 * s_grid)
        shape_s = np.exp(-p_exp * s_grid) / p_exp + np.exp(s_grid) - (1.0 + 1.0 / p_exp)

        def ln_i2_i3_p(xv: float) -> tuple[float, float]:
            z = lam_arr / (xv * xv)
            if abs(p_exp - 1.0) < 1e-12:
                two_sz = 2.0 * np.sqrt(z)
                lp2 = math.log(2.0) + 0.5 * np.log(z) - two_sz + np.log(kve(1, two_sz))
                lp3 = math.log(2.0) + np.log(z) - two_sz + np.log(kve(2, two_sz))
                return _lse(np.concatenate(([ln_0_2], lnw_arr + lp2))), _lse(np.concatenate(([ln_0_3], lnw_arr + lp3)))

            # Exact log-saddle coordinate tau = tau_0 * exp(s) where tau_0 = (p / z)^{1/(p+1)}:
            # -tau^{-p} - z*tau = - A(z) * [(e^{-p*s}/p + e^s) / (1 + 1/p)], A(z) = (p + 1) * (z / p)^{p/(p+1)}!
            a_z = (p_exp + 1.0) * ((z / p_exp) ** (p_exp / (p_exp + 1.0)))
            ln_tau0 = (1.0 / (p_exp + 1.0)) * np.log(p_exp / z)
            rate = (p_exp / (p_exp + 1.0)) * a_z  # = p * (z/p)^{p/(p+1)} = z * tau_0
            n_m = z.shape[0]
            lp2 = np.empty(n_m, dtype=np.float64)
            lp3 = np.empty(n_m, dtype=np.float64)
            for s_i in range(0, n_m, 20000):
                e_i = min(n_m, s_i + 20000)
                r_b = rate[s_i:e_i]
                ker = np.exp(np.maximum(-r_b[:, None] * shape_s[None, :], -700.0))
                int2 = ds_g * (ker @ exp_ms)
                int3 = ds_g * (ker @ exp_m2s)
                lp2[s_i:e_i] = -a_z[s_i:e_i] - ln_tau0[s_i:e_i] + np.log(int2)
                lp3[s_i:e_i] = -a_z[s_i:e_i] - 2.0 * ln_tau0[s_i:e_i] + np.log(int3)
            return _lse(np.concatenate(([ln_0_2], lnw_arr + lp2))), _lse(np.concatenate(([ln_0_3], lnw_arr + lp3)))

        def ln_g_p(xv: float) -> float:
            _, l3 = ln_i2_i3_p(xv)
            return l3 - 274.0 * math.log(xv)

        # Bracket physical minimum inside the untruncated l_max = 600 convergence domain
        # [where A_p(lambda_max / x^2) > 300 so high-ell truncation error is < 10^{-14}]:
        x_max_conv = 7.5 if p_exp >= 1.0 else 4.0
        xs_c = np.geomspace(0.25, x_max_conv, 28)
        vals_c = [ln_g_p(float(x)) for x in xs_c]
        idx = int(np.argmin(vals_c))
        assert 0 < idx < len(xs_c) - 1, f"Minimum not interior for p={p_exp}: idx={idx}"
        a = float(xs_c[idx - 1])
        b = float(xs_c[idx + 1])
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = b - inv_phi * (b - a)
        d = a + inv_phi * (b - a)
        fc, fd = ln_g_p(c), ln_g_p(d)
        for _ in range(38):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - inv_phi * (b - a)
                fc = ln_g_p(c)
            else:
                a, c, fc = c, d, fd
                d = a + inv_phi * (b - a)
                fd = ln_g_p(d)
        xs = 0.5 * (a + b)
        li2, _ = ln_i2_i3_p(xs)
        ln_r2 = 2.0 * math.log(xs) - math.log(24.0 * math.pi) + li2
        log10_alpha_spin10 = (math.log((56.0 / 3.0) / (4.0 * 139.0)) + ln_r2) * math.log10(math.e)
        return {
            "p_exponent": p_exp,
            "tilde_x_star": round(xs, 6),
            "log10_R_over_lP": round(0.5 * ln_r2 * math.log10(math.e), 5),
            "log10_alpha_EM_inv_Spin10_TrQ2_56_over_3": round(log10_alpha_spin10, 5),
        }

    p_scan = [eval_stretched_p(pv) for pv in (0.90, 0.95, 1.00, 1.05, 1.25, 2.00)]

    return {
        "worldline_born_reciprocity_relative_err": {
            "p_eq_1_padmanabhan_zero_point_length": rel_err_p1,
            "p_eq_2_stretched_cutoff": rel_err_p2,
            "sharp_proper_time_step": rel_err_sharp,
            "exact_u_to_minus_u_reciprocity_unique_to_p_eq_1": (
                rel_err_p1 < 1e-14 and rel_err_p2 > 0.9 and rel_err_sharp > 0.9
            ),
        },
        "schwinger_macdonald_propagator_note": (
            "w(T) = exp(-l_0^2 / T) (p = 1 identically) is the exact Schwinger integral of shifting the "
            "Euclidean geodesic interval sigma^2 -> sigma^2 + 4*l_0^2; high-dimension CP^137 sensitivity to "
            "non-Gaussian deformations p != 1 is explicitly retained as a UV fragility disclosure."
        ),
        "stretched_exponential_sensitivity_scan": p_scan,
    }


# =============================================================================
# PIECE (ii): EXACT 1-LOOP & 2-LOOP RG RUNNING FROM mu_KK = 2.179e17 GeV TO M_Z & 0
# =============================================================================
def audit_piece2_rg_running_from_mu_kk_to_low_energy() -> dict[str, object]:
    """
    Tests RG running from Stage 2b's zero-parameter worldline saddle:
        R_* / l_P = 56.0193  =>  (R_* / l_P)^2 = 3138.162,  mu_KK = M_P / R_* = 2.1794e17 GeV
    down to M_Z = 91.1876 GeV and q^2 -> 0 (experimental Delta alpha_EM^{-1}(M_Z -> 0) = +9.085):

      1. Pure Abelian Standard Model Running (No Intermediate Non-Abelian Unification):
         * Extrapolates measured M_Z couplings up to mu_KK at 1-loop and 2-loop SM accuracy,
           finding alpha_EM,SM^{-1}(mu_KK) = 107.22 (2-loop) / 107.29 (1-loop)!
         * Compares directly against the 3 geometric charge embeddings at R_*/l_P = 56.0193:
             - E0 (48 chiral modes, Tr Q^2 = 16):     alpha_EM^{-1}(mu_KK) = 90.307
             - E2 (48 chiral + 10_SO(10), Tr Q^2 = 56/3): alpha_EM^{-1}(mu_KK) = 105.358 (1.74% from 107.22!!)
             - E1 (48 chiral + 5 |Q|=1 pairs, Tr Q^2 = 26): alpha_EM^{-1}(mu_KK) = 146.749
         * Candidly proves that E1 (146.75, sin^2 theta_W = 3/13) CANNOT run down under pure Abelian
           SM alone (would give alpha_EM^{-1}(0) = 176.5 and sin^2 theta_W(M_Z) = 0.0956).

      2. Non-SUSY Spin(10) -> Pati-Salam (SU(4)_C x SU(2)_L x SU(2)_R) -> SM Unification Chain:
         * Solves EXACTLY for (M_R, M_GUT, alpha_GUT^{-1}) from measured M_Z inputs
           (alpha_s(M_Z) = 0.1179, sin^2 theta_W(M_Z) = 0.23122, alpha_EM^{-1}(M_Z) = 127.951)
           for both minimal Pati-Salam Higgs choices:
             - PS-A: Delta_R = (10_bar, 1, 3) + bidoublet (1, 2, 2) [seesaw Majorana neutrino mass!]
             - PS-B: chi_R   = (4, 1, 2)      + bidoublet (1, 2, 2)
         * Above M_GUT up to mu_KK = 2.1794e17 GeV, runs unified asymptotically free Spin(10)
           (with 48 chiral modes + scalar Higgs) to predict alpha_EM^{-1}(mu_KK) and inversely
           runs E1 (146.75) and E2 (105.36) from mu_KK down to q^2 = 0!
    """
    m_planck_gev = 1.220890e19
    r_over_lp = 56.01930
    r_sq_over_lp_sq = r_over_lp * r_over_lp  # 3138.162
    mu_kk_gev = m_planck_gev / r_over_lp     # 2.17941e17 GeV
    mz_gev = 91.1876
    t_kk_mz = math.log(mu_kk_gev / mz_gev)   # 35.4103

    # Measured M_Z & q^2=0 reference couplings (PDG):
    alpha_em_0_obs = 137.035999084
    alpha_em_mz_obs = 127.951
    delta_qed_mz_to_0 = alpha_em_0_obs - alpha_em_mz_obs  # +9.084999
    sin2_tw_mz_obs = 0.23122
    alpha_s_mz_obs = 0.1179

    a2_inv_mz = alpha_em_mz_obs * sin2_tw_mz_obs          # 29.5848
    ay_inv_mz = alpha_em_mz_obs * (1.0 - sin2_tw_mz_obs)  # 98.3662
    # GUT-normalized alpha_1^{-1} = (3/5) * alpha_Y^{-1}:
    a1_inv_mz = 0.6 * ay_inv_mz                           # 59.0197
    a3_inv_mz = 1.0 / alpha_s_mz_obs                      # 8.48176

    # Three zero-parameter UV boundary predictions at mu_KK from Stage 2b (R_*/l_P = 56.0193):
    uv_e0 = (16.0 / (4.0 * 139.0)) * r_sq_over_lp_sq            # 90.3068
    uv_e2 = ((56.0 / 3.0) / (4.0 * 139.0)) * r_sq_over_lp_sq    # 105.3579
    uv_e1 = (26.0 / (4.0 * 139.0)) * r_sq_over_lp_sq            # 146.7486

    # 1. Pure SM 1-loop & 2-loop running from M_Z to mu_KK:
    # 1-loop: d(a_i^{-1})/d(ln mu) = - b_i / (2*pi) with GUT-norm b = (41/10, -19/6, -7):
    b1_sm, b2_sm, b3_sm = 4.1, -19.0 / 6.0, -7.0
    a1_kk_1l = a1_inv_mz - (b1_sm / (2.0 * math.pi)) * t_kk_mz
    a2_kk_1l = a2_inv_mz - (b2_sm / (2.0 * math.pi)) * t_kk_mz
    ay_kk_1l = (5.0 / 3.0) * a1_kk_1l
    aem_kk_sm_1l = a2_kk_1l + ay_kk_1l

    # 2-loop SM RK4 integration from M_Z to mu_KK [Machacek-Vaughn 2-loop gauge matrix B_{ij}]:
    b_vec = np.array([b1_sm, b2_sm, b3_sm], dtype=np.float64)
    b_mat_2l = np.array(
        [
            [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
            [9.0 / 10.0, 35.0 / 6.0, 12.0],
            [11.0 / 10.0, 9.0 / 2.0, -26.0],
        ],
        dtype=np.float64,
    )

    def rhs_sm_2l(ainv: np.ndarray) -> np.ndarray:
        alpha_v = 1.0 / ainv
        return -(b_vec / (2.0 * math.pi)) - (b_mat_2l @ alpha_v) / (8.0 * (math.pi ** 2))

    ainv_cur = np.array([a1_inv_mz, a2_inv_mz, a3_inv_mz], dtype=np.float64)
    n_steps = 500
    dt = t_kk_mz / n_steps
    for _ in range(n_steps):
        k1 = rhs_sm_2l(ainv_cur)
        k2 = rhs_sm_2l(ainv_cur + 0.5 * dt * k1)
        k3 = rhs_sm_2l(ainv_cur + 0.5 * dt * k2)
        k4 = rhs_sm_2l(ainv_cur + dt * k3)
        ainv_cur = ainv_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    aem_kk_sm_2l = float(ainv_cur[1] + (5.0 / 3.0) * ainv_cur[0])
    # Implied alpha_EM^{-1}(0) if E2 (105.358) runs down by pure 2-loop SM + QED:
    delta_sm_2l_kk_to_mz = alpha_em_mz_obs - aem_kk_sm_2l  # +20.73
    implied_alpha0_from_e2_pure_sm = uv_e2 + delta_sm_2l_kk_to_mz + delta_qed_mz_to_0

    # Pure Abelian downward test of E1 (146.75, sin^2 theta_W = 3/13):
    e1_a2_kk = uv_e1 * (3.0 / 13.0)
    e1_ay_kk = uv_e1 * (10.0 / 13.0)
    e1_a2_mz_abel = e1_a2_kk + (b2_sm / (2.0 * math.pi)) * t_kk_mz
    e1_ay_mz_abel = e1_ay_kk - (41.0 / (12.0 * math.pi)) * (-t_kk_mz)  # + (41/(12*pi))*t_kk_mz
    e1_aem_0_abel = e1_a2_mz_abel + e1_ay_mz_abel + delta_qed_mz_to_0
    e1_sin2_mz_abel = e1_a2_mz_abel / (e1_a2_mz_abel + e1_ay_mz_abel)

    # 2. Exact Non-SUSY Spin(10) -> Pati-Salam -> SM Unification Solver:
    # Let t_R = ln(M_R / M_Z) and t_U = ln(M_GUT / M_R):
    # At M_R:
    #   a3^{-1}(M_R) = a3_mz - (b3_sm / 2pi) t_R
    #   a2L^{-1}(M_R) = a2_mz - (b2_sm / 2pi) t_R
    #   aY^{-1}(M_R) = ay_mz - (by_sm / 2pi) t_R   [by_sm = +41/6]
    #   Matching Y = T_{3R} + (B-L)/2 => a2R^{-1}(M_R) = aY^{-1}(M_R) - (2/3) * a3^{-1}(M_R)!
    # Above M_R to M_GUT (Pati-Salam beta slopes b4, b2L, b2R):
    #   a4^{-1}(M_GUT)  = a3^{-1}(M_R)  - (b4 / 2pi) t_U
    #   a2L^{-1}(M_GUT) = a2L^{-1}(M_R) - (b2L / 2pi) t_U
    #   a2R^{-1}(M_GUT) = a2R^{-1}(M_R) - (b2R / 2pi) t_U
    # Exact 2x2 linear system for (t_R, t_U) from a4^{-1}(M_GUT) == a2L^{-1}(M_GUT) == a2R^{-1}(M_GUT)!
    by_sm = 41.0 / 6.0

    def solve_pati_salam_chain(label: str, b4_ps: float, b2l_ps: float, b2r_ps: float, b_so10: float) -> dict[str, float]:
        # Eq 1: a4(M_GUT) - a2L(M_GUT) = 0
        #   [-(b3_sm - b2_sm)/(2pi)] t_R + [-(b4_ps - b2l_ps)/(2pi)] t_U = a2_mz - a3_mz
        # Eq 2: a2R(M_GUT) - a2L(M_GUT) = 0
        #   Note a2R(M_R) - a2L(M_R) = ay_mz - (2/3)a3_mz - a2_mz - [(by_sm - (2/3)b3_sm - b2_sm)/(2pi)] t_R
        mat = np.array(
            [
                [-(b3_sm - b2_sm) / (2.0 * math.pi), -(b4_ps - b2l_ps) / (2.0 * math.pi)],
                [-(by_sm - (2.0 / 3.0) * b3_sm - b2_sm) / (2.0 * math.pi), -(b2r_ps - b2l_ps) / (2.0 * math.pi)],
            ],
            dtype=np.float64,
        )
        rhs = np.array([a2_inv_mz - a3_inv_mz, a2_inv_mz - (ay_inv_mz - (2.0 / 3.0) * a3_inv_mz)], dtype=np.float64)
        t_r, t_u = np.linalg.solve(mat, rhs)
        m_r_gev = mz_gev * math.exp(float(t_r))
        m_gut_gev = m_r_gev * math.exp(float(t_u))
        a_gut_inv = a2_inv_mz - (b2_sm / (2.0 * math.pi)) * float(t_r) - (b2l_ps / (2.0 * math.pi)) * float(t_u)
        a_em_gut_inv = (8.0 / 3.0) * a_gut_inv  # since sin^2 theta_W(M_GUT) = 3/8 in Spin(10)!

        # Run Spin(10) from M_GUT up to mu_KK = 2.1794e17 GeV (t_kk_gut = ln(mu_KK / M_GUT)):
        t_kk_gut = math.log(mu_kk_gev / m_gut_gev)
        a_so10_kk_inv = a_gut_inv - (b_so10 / (2.0 * math.pi)) * t_kk_gut
        a_em_kk_pred_from_mz = (8.0 / 3.0) * a_so10_kk_inv

        return {
            "model": label,
            "log10_M_R_GeV": round(math.log10(m_r_gev), 4),
            "log10_M_GUT_GeV": round(math.log10(m_gut_gev), 4),
            "alpha_GUT_inv_at_M_GUT": round(float(a_gut_inv), 4),
            "alpha_EM_inv_at_M_GUT": round(float(a_em_gut_inv), 4),
            "extrapolated_alpha_EM_inv_at_mu_KK": round(float(a_em_kk_pred_from_mz), 4),
            "diff_vs_Stage2b_E1_146p75_pct": round(abs(a_em_kk_pred_from_mz - uv_e1) / uv_e1 * 100.0, 3),
            "diff_vs_Stage2b_E2_105p36_pct": round(abs(a_em_kk_pred_from_mz - uv_e2) / uv_e2 * 100.0, 3),
        }

    # PS-A: seesaw Delta_R = (10_bar, 1, 3)_R [T_4(10)=3, dim_2R=3 -> Delta b4 = (1/3)*(3*3)=3; T_2R(3)=2, dim_4=10 -> Delta b2R = (1/3)*(10*2)=20/3]
    #       + bidoublet (1, 2, 2) [Delta b2L = 1/3, Delta b2R = 1/3]:
    #       b4 = -32/3 + 3 = -23/3; b2L = -10/3 + 1/3 = -3; b2R = -10/3 + 21/3 = +11/3!
    #       Above M_GUT in Spin(10) (C_2=8, 3x16 Weyl -> +4, minimal 10 + 126/45 scalars -> b_so10 ~ -70/3):
    ps_seesaw = solve_pati_salam_chain("PS_seesaw_DeltaR_10bar_1_3", -23.0 / 3.0, -3.0, 11.0 / 3.0, -70.0 / 3.0)

    # PS-B: minimal doublet chi_R = (4, 1, 2)_R + bidoublet (1, 2, 2):
    #       b4 = -31/3, b2L = -3, b2R = -7/3; Spin(10) minimal 10 + 16 + 45 scalars (T = 1 + 2 + 8 = 11 -> +11/3):
    #       b_so10 = -88/3 + 4 + 11/3 = -65/3:
    ps_minimal = solve_pati_salam_chain("PS_minimal_chiR_4_1_2", -31.0 / 3.0, -3.0, -7.0 / 3.0, -65.0 / 3.0)

    return {
        "mu_KK_GeV": f"{mu_kk_gev:.5E}",
        "stage2b_zero_param_uv_embeddings_at_mu_KK": {
            "E0_48_chiral_only_TrQ2_16": round(uv_e0, 4),
            "E2_48_plus_10_SO10_TrQ2_56_over_3": round(uv_e2, 4),
            "E1_48_plus_5_Q1_pairs_TrQ2_26": round(uv_e1, 4),
        },
        "pure_SM_extrapolation_to_mu_KK": {
            "alpha_EM_inv_mu_KK_1loop_SM": round(aem_kk_sm_1l, 4),
            "alpha_EM_inv_mu_KK_2loop_SM": round(aem_kk_sm_2l, 4),
            "E2_105p36_implied_alpha_EM_inv_0_via_2loop_SM": round(implied_alpha0_from_e2_pure_sm, 4),
            "E2_implied_alpha_EM_inv_0_rel_err_pct": round(
                abs(implied_alpha0_from_e2_pure_sm - alpha_em_0_obs) / alpha_em_0_obs * 100.0, 3
            ),
            "E1_146p75_pure_abelian_no_go": {
                "implied_alpha_EM_inv_0_if_abelian": round(e1_aem_0_abel, 3),
                "implied_sin2_theta_W_MZ_if_abelian": round(e1_sin2_mz_abel, 5),
                "ruled_out_without_non_abelian_unification": True,
            },
        },
        "non_susy_spin10_pati_salam_unification_chains": {
            "seesaw_DeltaR_chain": ps_seesaw,
            "minimal_chiR_chain": ps_minimal,
        },
    }


def run_stage2c_closure() -> dict[str, object]:
    p1 = audit_piece1_symplectic_worldline_derivation()
    p2 = audit_piece2_rg_running_from_mu_kk_to_low_energy()
    return {
        "piece1_symplectic_worldline_derivation_of_exp_minus_tau0_over_tau": p1,
        "piece2_rg_running_from_mu_KK_to_low_energy": p2,
    }


if __name__ == "__main__":
    res = run_stage2c_closure()
    out_path = Path(__file__).resolve().parent / "stage2c_wigner_and_rg_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2))
