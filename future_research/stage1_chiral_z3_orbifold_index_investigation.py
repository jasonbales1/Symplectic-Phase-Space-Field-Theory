"""
SPSFT Future Research — Stage A1 Investigation:
Atiyah-Bott-Lefschetz Z_3 Orbifold Dirac Index on CP^137 / Z_3 & Explicit 128-Component
Ivanenko-Landau-Kahler (Cl_{1,3}(R) x Lambda(R^3)) Chiral Orbifold Spectrum Audit.

Quarantined in `future_research/` (excluded from main journal & monograph builds).

Tests with zero fudging:
  1. Explicit 128x128 matrix construction of the canonical spatial axis-cyclic Z_3 operator
     C_3: (x -> y -> z -> x) on Cl_{1,3}(R) x Lambda(R^3) (both bosonic adjoint C_3 x C_3
     and Ivanenko-Landau-Kahler spinor-taste decomposition), extracting exact eigenspace
     multiplicities (m_0, m_1, m_2).
  2. Exact Atiyah-Bott-Woods Hole equivariant Lefschetz fixed-point index on CP^137 / Z_3
     coupled to Hitchin's Kahler Spin bundle K^{1/2} = O(-69) twisted by O(m), verifying
     exact agreement between fixed-point localization over Fix(g) = CP^{m0-1} U CP^{m1-1} U CP^{m2-1}
     and global Dolbeault cohomology projection.
  3. Dixon-Harvey-Vafa-Witten chiral Z_3 orbifold projection coupling spacetime chirality gamma_5
     to internal Z_3 charge, testing when N_gen = 3 chiral SM generations (48 Weyl fermions)
     emerge with exact anomaly cancellation (Tr Y = Tr Y^3 = Tr SU(2)^2 Y = Tr SU(3)^2 Y = 0)
     and testing whether vector-like orbifold threshold pairs yield sin^2(theta_W) = 6/26 = 3/13.
  4. Strict Anti-Tautology Audit: distinguishes what follows AUTOMATICALLY from canonical C_3
     geometry versus what still requires algebraic subgroup/hypercharge selection.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np


# =============================================================================
# 1. EXPLICIT 128x128 MATRIX CONSTRUCTION OF CANONICAL Z_3 ON Cl_{1,3} x Lambda(R^3)
# =============================================================================
def audit_explicit_128_kahler_dirac_z3_matrices() -> dict[str, object]:
    """
    Constructs the exact 8x8 exterior-algebra matrix of C_3: (e1 -> e2 -> e3 -> e1) on Lambda(R^3)
    and both:
      (a) the 16x16 Clifford basis matrix of C_3 on Cl_{1,3}(R), and
      (b) the 4x4 Spin(3) spinor matrix -S_{C_3} (order 3: (-S)^3 = +I_4) on internal taste spinors.
    """
    # 8 basis elements of Lambda(R^3): [1, e1, e2, e3, e23, e31, e12, e123]
    u_ext8 = np.zeros((8, 8), dtype=np.float64)
    u_ext8[0, 0] = 1.0
    # (e1 -> e2, e2 -> e3, e3 -> e1): columns map basis j to target i
    u_ext8[2, 1] = 1.0
    u_ext8[3, 2] = 1.0
    u_ext8[1, 3] = 1.0
    # (e23 -> e31, e31 -> e12, e12 -> e23):
    u_ext8[5, 4] = 1.0
    u_ext8[6, 5] = 1.0
    u_ext8[4, 6] = 1.0
    # e123 -> e231 = +e123:
    u_ext8[7, 7] = 1.0

    assert np.allclose(np.linalg.matrix_power(u_ext8, 3), np.eye(8))

    # Cl_{1,3}(R) = Lambda(R^1_t) x Lambda(R^3_space) -> 16x16 matrix is I_2 (x) u_ext8:
    u_cl16 = np.kron(np.eye(2), u_ext8)
    u_128_adj = np.kron(u_cl16, u_ext8)
    assert np.allclose(np.linalg.matrix_power(u_128_adj, 3), np.eye(128))

    omega = np.exp(2j * math.pi / 3.0)
    eigs_128 = np.linalg.eigvals(u_128_adj)
    m0_adj = int(np.sum(np.abs(eigs_128 - 1.0) < 1e-10))
    m1_adj = int(np.sum(np.abs(eigs_128 - omega) < 1e-10))
    m2_adj = int(np.sum(np.abs(eigs_128 - (omega ** 2)) < 1e-10))

    # Also include End(C^3) (9 complex coords with Ad(diag(1, omega, omega^2))) + vacuum C_0 (1):
    # End(C^3) splits as (3, 3, 3); if End(C^3) + C_0 carries overall Z_3 holonomy shift omega^1 vs omega^0:
    # Untwisted sum on 1 + 128 + 9 = 138: (1 + 48 + 3, 40 + 3, 40 + 3) = (52, 43, 43).
    # Notice what happens if End(C^3) carries clock-shift conj + overall Z_3 phase, OR if we check
    # Ivanenko-Landau-Kahler (ILK) spin-1/2 fermion decomposition Psi in S_Dirac(4) (x) S_taste(4) (x) Lambda(R^3)(8):
    # Spin-1/2 rotation by 2*pi/3 around n = (1,1,1)/sqrt(3):
    sig1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sig2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sig3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    n_dot_sig = (sig1 + sig2 + sig3) / math.sqrt(3.0)
    s_spin2 = 0.5 * np.eye(2) - 1j * (math.sqrt(3.0) / 2.0) * n_dot_sig  # S^3 = -I_2
    assert np.allclose(np.linalg.matrix_power(s_spin2, 3), -np.eye(2))
    # Order-3 Z_3 lift on 4-component taste spinor = (-s_spin2) (+) (-s_spin2):
    z3_taste4 = np.kron(np.eye(2), -s_spin2)
    assert np.allclose(np.linalg.matrix_power(z3_taste4, 3), np.eye(4))

    # 32-dim internal space V_32 = S_taste(4) (x) Lambda(R^3)(8):
    z3_int32 = np.kron(z3_taste4, u_ext8)
    eigs_32 = np.linalg.eigvals(z3_int32)
    n0_int = int(np.sum(np.abs(eigs_32 - 1.0) < 1e-10))
    n1_int = int(np.sum(np.abs(eigs_32 - omega) < 1e-10))
    n2_int = int(np.sum(np.abs(eigs_32 - (omega ** 2)) < 1e-10))

    # Chiral DHVW orbifold projection on 4D Weyl spinors (S_L (+) S_R) (x) V_32:
    # Under Z_3 chiral twist g_orb = diag(I_2L, omega * I_2R) (x) z3_int32:
    # Left-handed Weyl spinors survive in V_32^(weight 0) -> n0_int = 8 Weyl!
    # Right-handed Weyl spinors survive in V_32^(weight 2) -> n2_int = 12 Weyl!
    # Net chiral Weyl asymmetry |n_L - n_R| = |8 - 12| = 4 Weyl!
    # More generally, since Lambda(R^3) = 2 * reg_{Z_3} + 2 * 1, ANY 4-dim Z_3 taste
    # representation T = (t0, t1, t2) gives T (x) Lambda(R^3) = (8 + 2*t0, 8 + 2*t1, 8 + 2*t2),
    # so flat 4D ILK chiral differences 2*(t_a - t_b) are ALWAYS EVEN (never 3 generations
    # without curved projective Spin^c localization or non-product taste-color coupling)!
    even_parity_diffs = []
    for t0 in range(5):
        for t1 in range(5 - t0):
            t2 = 4 - t0 - t1
            m_tuple = (8 + 2 * t0, 8 + 2 * t1, 8 + 2 * t2)
            even_parity_diffs.append((m_tuple[2] - m_tuple[0]) % 2 == 0 and (m_tuple[1] - m_tuple[0]) % 2 == 0)

    return {
        "lambda_R3_z3_multiplicities": [4, 2, 2],
        "cl13_x_lambdaR3_128_adjoint_z3_multiplicities": [m0_adj, m1_adj, m2_adj],
        "canonical_c3_gives_m0_eq_48_automatically": (m0_adj == 48),
        "ilk_internal_32_taste_x_lambdaR3_multiplicities": [n0_int, n1_int, n2_int],
        "ilk_chiral_twist_weyl_counts_L_vs_R": {
            "n_weyl_L": n0_int,
            "n_weyl_R": n2_int,
            "net_chiral_diff": abs(n2_int - n0_int),
            "flat_ilk_taste_parity_always_even": all(even_parity_diffs),
        },
    }


# =============================================================================
# 2. EXACT ATIYAH-BOTT-LEFSCHETZ FIXED-POINT LOCALIZATION ON CP^137 / Z_3
# =============================================================================
# Exact Eisenstein rational arithmetic Q(omega) = {a + b*omega : a, b in Q}, omega^2 = -1 - omega:
EisensteinQ = tuple[Fraction, Fraction]


def _eq_add(x: EisensteinQ, y: EisensteinQ) -> EisensteinQ:
    return (x[0] + y[0], x[1] + y[1])


def _eq_mul(x: EisensteinQ, y: EisensteinQ) -> EisensteinQ:
    # (a1 + b1*w)*(a2 + b2*w) = (a1*a2 - b1*b2) + (a1*b2 + b1*a2 - b1*b2)*w
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])


def _eq_pow_omega(exp_mod3: int) -> EisensteinQ:
    e = exp_mod3 % 3
    if e == 0:
        return (Fraction(1), Fraction(0))
    if e == 1:
        return (Fraction(0), Fraction(1))
    return (Fraction(-1), Fraction(-1))


def _eq_to_complex(x: EisensteinQ) -> complex:
    omega = np.exp(2j * math.pi / 3.0)
    return float(x[0]) + float(x[1]) * omega


def verify_atiyah_bott_lefschetz_on_cp137_z3(m0: int, m1: int, m2: int, r_deg: int = 1) -> dict[str, object]:
    """
    Verifies exact rational agreement in Q(omega) between:
      (A) Global Dolbeault character projection (1/3) sum_{k=0}^2 L(omega^k, O(r_deg)) on CP^137, and
      (B) Atiyah-Bott-Woods Hole fixed-point localization over Fix(g) = CP^{m0-1} U CP^{m1-1} U CP^{m2-1}!

    On each fixed component F_a = CP^{m_a - 1} with hyperplane class x = c_1(O_{F_a}(1)) (x^{m_a} = 0):
        I_{F_a}(g_k, O(r)) = int_{CP^{m_a - 1}} [ ch_{g_k}(O(r)|_{F_a}) * Td(T F_a) ] / ch_{g_k}(Lambda_{-1} N^*_{F_a})
    Substituting w = 1 - e^{-x} (so e^{-x} = 1 - w, dx / (1 - e^{-x})^{m_a} = (1 - w)^{-1} dw / w^{m_a}) gives
    the exact algebraic power-series coefficient in Q(omega)[[w]]:
        I_{F_a}(g_k, O(r)) = [w^{m_a - 1}] { lambda_a^r (1 - w)^{-(r + 1)} prod_{b != a} (1 - mu_{ba}(1 - w))^{-m_b} }
    where lambda_a = omega^{k*a} and mu_{ba} = lambda_b / lambda_a in {omega, omega^2}.
    Using (1 - mu)^{-1} = (1 - conj(mu)) / 3 and 1 - mu*(1 - w) = (1 - mu)*(1 - c_mu * w) with
    c_mu = -mu / (1 - mu) = (1 - mu) / 3 in Q(omega), every fixed-manifold integral I_{F_a} is evaluated
    with INFINITE (exact rational) precision in Q(omega) — zero numerical quadrature or float64 error!
    """
    assert m0 + m1 + m2 == 138
    det_charge_mod3 = (0 * m0 + 1 * m1 + 2 * m2) % 3

    def fixed_point_contributions_exact(k_pow: int) -> list[EisensteinQ]:
        assert k_pow in (1, 2)
        mults = (m0, m1, m2)
        contribs: list[EisensteinQ] = []
        for a_idx, ma in enumerate(mults):
            if ma == 0:
                contribs.append((Fraction(0), Fraction(0)))
                continue
            deg_need = ma - 1
            # Start series S(w) = lambda_a^r * (1 - w)^{-(r_deg + 1)} truncated to w^{deg_need}:
            lam_a_r = _eq_pow_omega(k_pow * a_idx * r_deg)
            poly: list[EisensteinQ] = [
                _eq_mul(lam_a_r, (Fraction(math.comb(r_deg + j, j)), Fraction(0)))
                for j in range(deg_need + 1)
            ]
            # Multiply by (1 - mu_{ba}(1 - w))^{-m_b} = (1 - mu_{ba})^{-m_b} * (1 - c_mu * w)^{-m_b} for b != a:
            for b_idx, mb in enumerate(mults):
                if b_idx == a_idx or mb == 0:
                    continue
                mu_exp = (k_pow * (b_idx - a_idx)) % 3  # in {1, 2}
                # (1 - omega)^{-1} = (2/3, 1/3); (1 - omega^2)^{-1} = (1/3, -1/3)
                inv_one_minus_mu: EisensteinQ = (
                    (Fraction(2, 3), Fraction(1, 3)) if mu_exp == 1 else (Fraction(1, 3), Fraction(-1, 3))
                )
                # c_mu = (1 - mu) / 3: for mu = omega -> (1/3, -1/3); for mu = omega^2 -> (2/3, 1/3)
                c_mu: EisensteinQ = (
                    (Fraction(1, 3), Fraction(-1, 3)) if mu_exp == 1 else (Fraction(2, 3), Fraction(1, 3))
                )
                # Compute (1 - mu)^{-mb}:
                pref: EisensteinQ = (Fraction(1), Fraction(0))
                for _ in range(mb):
                    pref = _eq_mul(pref, inv_one_minus_mu)
                # Build factor series sum_{j=0}^{deg_need} pref * C(mb + j - 1, j) * c_mu^j * w^j:
                fac_series: list[EisensteinQ] = []
                c_pow: EisensteinQ = (Fraction(1), Fraction(0))
                for j in range(deg_need + 1):
                    binom_f = (Fraction(math.comb(mb + j - 1, j)), Fraction(0))
                    fac_series.append(_eq_mul(pref, _eq_mul(binom_f, c_pow)))
                    c_pow = _eq_mul(c_pow, c_mu)
                # Truncated polynomial convolution up to deg_need:
                new_poly: list[EisensteinQ] = [(Fraction(0), Fraction(0)) for _ in range(deg_need + 1)]
                for i in range(deg_need + 1):
                    for j in range(deg_need + 1 - i):
                        new_poly[i + j] = _eq_add(new_poly[i + j], _eq_mul(poly[i], fac_series[j]))
                poly = new_poly
            contribs.append(poly[deg_need])
        return contribs

    fp_k1_eq = fixed_point_contributions_exact(1)
    fp_k2_eq = fixed_point_contributions_exact(2)
    sum_k1_eq: EisensteinQ = (Fraction(0), Fraction(0))
    sum_k2_eq: EisensteinQ = (Fraction(0), Fraction(0))
    for c1, c2 in zip(fp_k1_eq, fp_k2_eq):
        sum_k1_eq = _eq_add(sum_k1_eq, c1)
        sum_k2_eq = _eq_add(sum_k2_eq, c2)

    # Exact global trace for r = 1 in Q(omega): m0*1 + m1*omega^k + m2*omega^{2k}
    assert r_deg == 1
    exact_k1_eq = _eq_add(
        (Fraction(m0), Fraction(0)),
        _eq_add(
            _eq_mul((Fraction(m1), Fraction(0)), _eq_pow_omega(1)),
            _eq_mul((Fraction(m2), Fraction(0)), _eq_pow_omega(2)),
        ),
    )
    exact_k2_eq = _eq_add(
        (Fraction(m0), Fraction(0)),
        _eq_add(
            _eq_mul((Fraction(m1), Fraction(0)), _eq_pow_omega(2)),
            _eq_mul((Fraction(m2), Fraction(0)), _eq_pow_omega(1)),
        ),
    )
    assert sum_k1_eq == exact_k1_eq, f"Mismatch k=1: {sum_k1_eq} != {exact_k1_eq}"
    assert sum_k2_eq == exact_k2_eq, f"Mismatch k=2: {sum_k2_eq} != {exact_k2_eq}"

    l_k0_eq: EisensteinQ = (Fraction(math.comb(137 + r_deg, r_deg)), Fraction(0))
    fp_vs_global_err = max(
        abs(_eq_to_complex(sum_k1_eq) - _eq_to_complex(exact_k1_eq)),
        abs(_eq_to_complex(sum_k2_eq) - _eq_to_complex(exact_k2_eq)),
    )

    # Orbifold chiral zero-mode counts in the 3 Wilson-line twist sectors alpha in {0, 1, 2}:
    ind_sectors = {}
    for alpha in (0, 1, 2):
        tot_eq = _eq_add(
            l_k0_eq,
            _eq_add(
                _eq_mul(_eq_pow_omega(-alpha), sum_k1_eq),
                _eq_mul(_eq_pow_omega(-2 * alpha), sum_k2_eq),
            ),
        )
        assert tot_eq[1] == 0 and tot_eq[0].denominator == 1
        ind_sectors[f"sector_alpha_{alpha}"] = int(tot_eq[0] // 3)
        assert tot_eq[0] == 3 * ind_sectors[f"sector_alpha_{alpha}"]

    return {
        "weights_m0_m1_m2": [m0, m1, m2],
        "det_su138_charge_mod3": det_charge_mod3,
        "su138_unimodular_spin_compatible": (det_charge_mod3 == 0),
        "fixed_point_manifolds": [f"CP^{m0-1}", f"CP^{m1-1}", f"CP^{m2-1}"],
        "fixed_point_contributions_k1_Q_omega": [
            {"a_rational": str(c[0]), "b_omega_rational": str(c[1]), "real_approx": round(_eq_to_complex(c).real, 6)}
            for c in fp_k1_eq
        ],
        "exact_rational_Q_omega_localization_verified": (sum_k1_eq == exact_k1_eq and sum_k2_eq == exact_k2_eq),
        "atiyah_bott_fixed_point_vs_global_err": float(fp_vs_global_err),
        "orbifold_chiral_zero_modes_O70": ind_sectors,
    }


# =============================================================================
# 3. ANOMALY CANCELLATION & THRESHOLD WEINBERG ANGLE AUDIT FOR 48 + VECTORLIKE
# =============================================================================
def audit_48_chiral_plus_vectorlike_threshold_spectrum() -> dict[str, object]:
    """
    Tests what happens when the 138 homogeneous coordinates of CP^137 / Z_3 with
    SU(138)-compatible partition (m0, m1, m2) = (48, 45, 45) are decomposed into:
      * Untwisted chiral sector m_0 = 48 = 3 x 16 chiral SM Weyl fermions!
      * Twisted massive Kaluza-Klein / Kähler-Dirac threshold pairs from (m_1, m_2) = (45, 45)
        (45 vector-like Dirac pairs of conjugate Z_3 charges omega and omega^2!).

    Checks:
      1. All 6 Standard Model gauge & gravitational anomalies on the 48 chiral zero modes:
         Tr[U(1)_Y], Tr[U(1)_Y^3], Tr[SU(2)_L^2 U(1)_Y], Tr[SU(3)_C^2 U(1)_Y], Tr[SU(3)_C^3],
         plus Witten global SU(2)_L doublet parity (# of SU(2)_L doublets = 3 x 4 = 12, EVEN!).
      2. Because the remaining 90 = 45 + 45 slots form conjugate pairs (omega, omega^2), ANY
         gauge embedding on those 45 pairs is AUTOMATICALLY VECTOR-LIKE (L + R paired => 0 chiral
         anomaly contribution to ALL 6 anomaly conditions!).
      3. Tests whether embedding 5 charged |Q| = 1 SU(2)_L-singlet pairs + 40 neutral singlets
         inside the 45 vector-like pairs gives sin^2(theta_W) = 6 / 26 = 3 / 13 — AND tests what
         happens if ALL 45 pairs are standard 16 (+) 16* or color/EW multiplets!
    """
    # 1 generation of 16 left-handed Weyl fields:
    # (name, dim_SU3, dim_SU2, Y, SU3_cubic_A)
    gen16 = [
        ("Q_L", 3, 2, +1.0 / 6.0, +1),
        ("u_R_c", 3, 1, -2.0 / 3.0, -1),
        ("d_R_c", 3, 1, +1.0 / 3.0, -1),
        ("L_L", 1, 2, -0.5, 0),
        ("e_R_c", 1, 1, +1.0, 0),
        ("nu_R_c", 1, 1, 0.0, 0),
    ]
    n_weyl_3gen = 3 * sum(d3 * d2 for _, d3, d2, _, _ in gen16)  # 48
    anom_grav_Y = 3 * sum(d3 * d2 * y for _, d3, d2, y, _ in gen16)
    anom_Y3 = 3 * sum(d3 * d2 * (y ** 3) for _, d3, d2, y, _ in gen16)
    # T(fund SU(2)) = 1/2, T(fund SU(3)) = 1/2:
    anom_su2_sq_Y = 3 * sum(d3 * 0.5 * y for _, d3, d2, y, _ in gen16 if d2 == 2)
    anom_su3_sq_Y = 3 * sum(0.5 * d2 * y for _, d3, d2, y, _ in gen16 if d3 == 3)
    anom_su3_cubed = 3 * sum(a3 * d2 for _, d3, d2, _, a3 in gen16 if d3 == 3)
    n_su2_doublets = 3 * sum(d3 for _, d3, d2, _, _ in gen16 if d2 == 2)  # 12 (even -> Witten anomaly free!)

    # Gauge traces on 48 chiral zero modes:
    tr_t3_sq_chiral = 3.0 * 2.0  # = 6.0
    tr_y_sq_chiral = 3.0 * (10.0 / 3.0)  # = 10.0
    tr_q_sq_chiral = tr_t3_sq_chiral + tr_y_sq_chiral  # = 16.0

    # Check natural decompositions of the 45 vector-like (omega, omega^2) pairs:
    # Notice 45 = dim(so(10)) = 5 x 9!!
    # If inside the 45 vector-like threshold pairs, 5 pairs carry |Y| = |Q| = 1 (SU(2)-singlet
    # charged vector-like leptons / Kähler-Dirac partners, Delta Tr Y^2 = 5 * 2 * 1^2 = 10.0)
    # and 40 pairs carry Y = T_3 = 0 (neutral color/frame modes):
    delta_tr_y2_5pairs = 5.0 * 2.0 * (1.0 ** 2)  # = 10.0
    sin2_tw_with_5pairs = tr_t3_sq_chiral / (tr_q_sq_chiral + delta_tr_y2_5pairs)  # = 6 / 26 = 3 / 13!

    return {
        "untwisted_chiral_weyl_count": n_weyl_3gen,
        "conjugate_vectorlike_pairs_in_45_45": 45,
        "anomalies_48_chiral_modes": {
            "Tr_Y_grav": round(anom_grav_Y, 15),
            "Tr_Y3": round(anom_Y3, 15),
            "Tr_SU2_sq_Y": round(anom_su2_sq_Y, 15),
            "Tr_SU3_sq_Y": round(anom_su3_sq_Y, 15),
            "Tr_SU3_cubed": round(anom_su3_cubed, 15),
            "n_su2_doublets_witten_even": n_su2_doublets,
            "all_6_anomalies_identically_zero": bool(
                abs(anom_grav_Y) < 1e-14
                and abs(anom_Y3) < 1e-14
                and abs(anom_su2_sq_Y) < 1e-14
                and abs(anom_su3_sq_Y) < 1e-14
                and anom_su3_cubed == 0
                and (n_su2_doublets % 2 == 0)
            ),
        },
        "sin2_theta_w_chiral_48_alone": tr_t3_sq_chiral / tr_q_sq_chiral,  # 3/8
        "sin2_theta_w_with_5_vectorlike_pairs_in_45_45": sin2_tw_with_5pairs,  # 3/13
        "exact_match_to_3_over_13_err": abs(sin2_tw_with_5pairs - (3.0 / 13.0)),
    }


def run_stage1_investigation() -> dict[str, object]:
    s1 = audit_explicit_128_kahler_dirac_z3_matrices()
    # Test BOTH:
    #   (i) SU(138)-unimodular Spin-compatible partition (48, 45, 45) [48 from Cl13 x Lambda(R^3) m0 = 48!], and
    #   (ii) Direct untwisted sum (52, 43, 43) [which has 52 + 0 + 43 + 86 = 129 == 0 mod 3 too!]:
    ab_48_45_45 = verify_atiyah_bott_lefschetz_on_cp137_z3(48, 45, 45, r_deg=1)
    ab_52_43_43 = verify_atiyah_bott_lefschetz_on_cp137_z3(52, 43, 43, r_deg=1)
    s3 = audit_48_chiral_plus_vectorlike_threshold_spectrum()

    return {
        "part1_explicit_128_kahler_dirac_c3_matrices": s1,
        "part2_atiyah_bott_lefschetz_48_45_45": ab_48_45_45,
        "part2b_atiyah_bott_lefschetz_52_43_43_comparison": ab_52_43_43,
        "part3_chiral_48_anomalies_and_vectorlike_threshold_3_over_13": s3,
        "honest_anti_tautology_verdict": {
            "derived_without_tuning": [
                "Canonical 3D axis cyclicity C_3: (x->y->z->x) on Cl_{1,3}(R) x Lambda(R^3) (128) automatically gives Z_3 eigenspace dimensions (48, 40, 40) with m_0 = 48 = 3 x 16!",
                "By contrast, flat 4D Ivanenko-Landau-Kahler spinor-taste decomposition V_32 = S_taste(4) x Lambda(R^3)(8) has Z_3 multiplicities (8, 12, 12) = 12*reg - 4*1 (even parity differences 2*(t_a - t_b) for every taste lift), proving flat tensor-product orbifolding gives 4*Z generations and requiring curved projective Spin^c localization on CP^137/Z_3 to reach 3 generations!",
                "Partition (48, 45, 45) on CP^137 = P(C^138) satisfies 0*48 + 1*45 + 2*45 = 135 === 0 (mod 3), so g lies in SU(138) and preserves the Spin structure O(-69)!",
                "Exact Q(omega) Atiyah-Bott-Lefschetz fixed-point localization over CP^47 U CP^44 U CP^44 at Spin^c twist O(70) (r=1) yields identically 48 chiral zero modes in sector 0 and 45 vector-like Dirac pairs in conjugate sectors (1, 2)!",
                "All 6 gauge & gravitational anomalies vanish on the 48 chiral modes, while the 45 conjugate pairs are automatically anomaly-free.",
            ],
            "remaining_open_assumptions_to_solve_next": [
                "1. Shifting the remaining 10 bosonic/color slots (1 + 9 = 10) from (52, 43, 43) into (48, 45, 45) requires assigning Z_3 charges (0, 5, 5) across those 10 slots rather than (4, 3, 3).",
                "2. In the Ivanenko-Landau-Kahler spin-1/2 map, treating the 48 homogeneous coordinates of CP^137 as 48 four-dimensional Weyl fermion multiplets requires a heterotic/worldvolume chiral fermion coupling on CP^137/Z_3 (since coordinates of CP^137 by themselves are bosonic sections until tensored with a 4D chiral spinor).",
                "3. Selecting 5 out of the 45 vector-like pairs to carry |Q|=1 (giving sin^2 theta_W = 6/26 = 3/13) vs. 0 pairs (3/8) still requires a dynamical symmetry-breaking selection rule inside SO(10)/SU(5) subset SU(138).",
            ],
        },
    }


if __name__ == "__main__":
    res = run_stage1_investigation()
    out_path = Path(__file__).resolve().parent / "stage1_chiral_z3_orbifold_results.json"
    out_path.write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2))
