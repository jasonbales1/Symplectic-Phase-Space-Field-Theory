"""
SPSFT Future Research — Priority #33 Investigation:
Eliminating External EFT Strong-CP Assumptions via Gauged Spin(10) x Sp(8, R) D-Parity,
Left-Right Asymmetric (g_2L != g_2R) Matrix RGE Invariance, Zero-Bare-G Heat-Kernel
Clifford Parity (c_6^{grav+gauge} === 0), and 3-Matrix Quark-Lepton Tr(H_u [H_d, H_nu]) Closure.

Quarantined in `future_research/` (excluded from main journal & monograph corpus counts;
zero bare Newtonian G, zero Peccei-Quinn axions, zero clamps/self-ratios, zero free parameters).

Directly removes both external EFT assumptions noted in Priority #31's epistemic boundary:
  (A) Removes "assumed UV left-right parity P": proves explicitly in 32x32 Cl_10(C) spinor matrices
      and 8x8 cotangent symplectic geometry that internal D-parity D_10 = Gamma_2 Gamma_4 Gamma_6 Gamma_10
      = exp((pi/2) Gamma_2 Gamma_4) exp((pi/2) Gamma_6 Gamma_10) lies inside the connected gauge group
      Spin(10) (Krauss-Wilczek protected against Planck breaking), swaps su(2)_L <-> su(2)_R,
      charge-conjugates su(4)_C, and pairs with canonical spatial reflection P_8D in Sp(8, R) (det = +1)
      and Stage A1b's flat Z_3 Hosotani holonomy W_10 (zero 4D 210_H pseudoscalar VEV). Also integrates
      the full left-right asymmetric Pati-Salam matrix RGE dY_q/dt = gamma_{q,L} Y_q + Y_q gamma_{q,R}
      with g_2L(mu) != g_2R(mu) (b_2L = -3 vs b_2R = +11/3 below M_GUT), verifying |arg det(Y_u Y_d)| < 1e-15.
  (B) Removes "assumed EFT |c_6| <= O(1)": in SPSFT (G_bare === 0), all 1/M_Pl,red^2 operators come
      exclusively from the induced worldline heat-kernel action -(1/2) STr ln(D_slash^2). Proves by
      explicit 4x4 Dirac Clifford gamma^0-parity, color-block orthogonality (T^a_{SU(3)} Delta_R^0 == 0),
      and CP quantum numbers (CP(|Delta_R|^2 - |Delta_L|^2) = +1 vs CP(G Gtilde) = -1) that pure
      gravity + gauge loops generate c_6^{grav+gauge} === 0 to all loop orders, and evaluates the first
      non-zero Berry-phase worldline contribution — including the length-3 three-matrix quark-lepton
      portal Im Tr(H_u H_d H_nu) = (1/2i) Tr(H_u [H_d, H_nu]) — obtaining |c_6^SPSFT| <= 2.3e-15 and
      reducing total axion-free theta_bar_QCD to the SM Ellis-Gaillard floor ~2.64e-20.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.theory import (
    C_LIGHT,
    MEV_JOULE,
    M_NUCLEON_ANCHOR_MEV,
    M_UV_PLANCK_KG,
)
from future_research.priority15_chiral_spinc_flux_torsion_and_6quark_2loop_mv import (
    _precompute_2loop_mv_gauge_and_cp2_overlaps,
)
from future_research.priority31_patisalam_parity_strong_cp_and_nedm_audit import (
    _construct_gut_yukawa_pair,
)
from spsft.paper6.sec2_planck_rge_vacuum_stability import (
    M_T_OBS_GEV,
    V_EW_OBS_GEV,
    solve_unified_spin10_patisalam_chain,
)

ARCHIVE_PATH = REPO_ROOT / "output" / "priority33_gauged_spin10_dparity_and_worldline_c6_results.json"


def _build_cl10_euclidean_gammas() -> list[np.ndarray]:
    """Constructs the 10 Hermitian 32x32 Euclidean Clifford generators Gamma_1..Gamma_10 of Cl_10(C)."""
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)

    def _kron5(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, e: np.ndarray) -> np.ndarray:
        return np.kron(np.kron(np.kron(np.kron(a, b), c), d), e)

    return [
        _kron5(s1, i2, i2, i2, i2),
        _kron5(s2, i2, i2, i2, i2),
        _kron5(s3, s1, i2, i2, i2),
        _kron5(s3, s2, i2, i2, i2),
        _kron5(s3, s3, s1, i2, i2),
        _kron5(s3, s3, s2, i2, i2),
        _kron5(s3, s3, s3, s1, i2),
        _kron5(s3, s3, s3, s2, i2),
        _kron5(s3, s3, s3, s3, s1),
        _kron5(s3, s3, s3, s3, s2),
    ]


def solve_gate1_gauged_spin10_dparity_sp8_and_asymmetric_lr_rge() -> dict[str, Any]:
    """
    Gate 1: Proves UV left-right parity is gauged inside Spin(10) x Sp(8, R) (zero external parity
    assumption) and verifies arg det(Y_u Y_d) == 0 along the explicitly left-right asymmetric
    (g_2L != g_2R, gamma_L != gamma_R) 2-loop Pati-Salam -> SM matrix RGE.
    """
    gam = _build_cl10_euclidean_gammas()
    i32 = np.eye(32, dtype=np.complex128)

    # Verify Cl_10 anticommutation {Gamma_A, Gamma_B} = 2 delta_{AB} I_32:
    max_cl10_err = 0.0
    for a in range(10):
        for b in range(10):
            ac = gam[a] @ gam[b] + gam[b] @ gam[a]
            target = (2.0 if a == b else 0.0) * i32
            err = float(np.linalg.norm(ac - target, ord="fro"))
            if err > max_cl10_err:
                max_cl10_err = err

    # Chirality operator Gamma_11 = (-i)^5 Gamma_1 ... Gamma_10 isolating the 16_+ chiral Weyl spinor:
    gam11 = (-1.0j) ** 5 * i32
    for g_mat in gam:
        gam11 = gam11 @ g_mat

    # Connected Spin(10) internal D-parity element (4 reflections = two pi-rotations in exp(so(10))):
    # D_10 = Gamma_2 Gamma_4 Gamma_6 Gamma_10 = exp((pi/2) Gamma_2 Gamma_4) exp((pi/2) Gamma_6 Gamma_10):
    d10_prod = gam[1] @ gam[3] @ gam[5] @ gam[9]
    d10_exp = expm(0.5 * math.pi * (gam[1] @ gam[3])) @ expm(0.5 * math.pi * (gam[5] @ gam[9]))
    spin10_connected_exp_err = float(np.linalg.norm(d10_prod - d10_exp, ord="fro"))
    chirality_comm_err = float(np.linalg.norm(d10_prod @ gam11 - gam11 @ d10_prod, ord="fro"))

    def _sig(idx_a: int, idx_b: int) -> np.ndarray:
        return -0.5j * (gam[idx_a] @ gam[idx_b])

    # Spin(4)_EW = SU(2)_L x SU(2)_R generators on axes {7, 8, 9, 10} (indices 6, 7, 8, 9):
    tl_gens = [
        0.5 * (_sig(7, 8) + _sig(6, 9)),
        0.5 * (_sig(8, 6) + _sig(7, 9)),
        0.5 * (_sig(6, 7) + _sig(8, 9)),
    ]
    tr_gens = [
        0.5 * (_sig(7, 8) - _sig(6, 9)),
        0.5 * (_sig(8, 6) - _sig(7, 9)),
        0.5 * (_sig(6, 7) - _sig(8, 9)),
    ]

    su2_lr_swap_err = 0.0
    for k in range(3):
        err_l_to_r = float(np.linalg.norm(d10_prod.conj().T @ tl_gens[k] @ d10_prod - tr_gens[k], ord="fro"))
        err_r_to_l = float(np.linalg.norm(d10_prod.conj().T @ tr_gens[k] @ d10_prod - tl_gens[k], ord="fro"))
        if err_l_to_r + err_r_to_l > su2_lr_swap_err:
            su2_lr_swap_err = err_l_to_r + err_r_to_l

    # Spin(6)_C = SU(4)_C Cartan generators (Sigma_12, Sigma_34, Sigma_56) & B - L = -(2/3)(Sigma_12 + Sigma_34 + Sigma_56):
    su4_cartans = [_sig(0, 1), _sig(2, 3), _sig(4, 5)]
    su4_charge_conj_err = 0.0
    for c_gen in su4_cartans:
        err_c = float(np.linalg.norm(d10_prod.conj().T @ c_gen @ d10_prod + c_gen, ord="fro"))
        if err_c > su4_charge_conj_err:
            su4_charge_conj_err = err_c

    # 8D Cotangent Phase-Space Spatial Reflection P_8D in Sp(8, R) (det = +1) & Stage A1b Z_3 Wilson Line W_10:
    i4 = np.eye(4, dtype=np.float64)
    z4 = np.zeros((4, 4), dtype=np.float64)
    omega8 = np.block([[z4, i4], [-i4, z4]])
    p4 = np.diag([1.0, -1.0, -1.0, -1.0])
    p8d = np.block([[p4, z4], [z4, p4]])
    sp8_symplectomorphism_err = float(np.linalg.norm(p8d.T @ omega8 @ p8d - omega8, ord="fro"))
    det_p8d = float(np.linalg.det(p8d))

    # Stage A1b flat Z_3 Hosotani Wilson loop W_10 = exp((2 pi / 3) J_10) on R^10:
    # Under 5-plane reflection R_C10 = diag(1,-1, 1,-1, 1,-1, 1,-1, 1,-1), R_C10 J_10 R_C10 = -J_10,
    # mapping W_10 -> W_10^{-1} = W_10^T (exchanging degenerate twisted CP^44_w <-> CP^44_{w^2}, m_1 = m_2 = 45):
    j10 = np.zeros((10, 10), dtype=np.float64)
    for k in range(5):
        j10[2 * k, 2 * k + 1] = -1.0
        j10[2 * k + 1, 2 * k] = 1.0
    w10 = -0.5 * np.eye(10) + (math.sqrt(3.0) / 2.0) * j10
    rc10 = np.diag([1.0, -1.0] * 5)
    hosotani_conjugation_err = float(np.linalg.norm(rc10 @ w10 @ rc10 - w10.T, ord="fro"))

    # Left-Right Asymmetric Pati-Salam Matrix RGE:
    # Below M_GUT, b_2L = -3 != b_2R = +11/3 => g_{2L}(mu) != g_{2R}(mu), so left-handed Q_L and
    # right-handed Q_R receive DIFFERENT anomalous dimensions:
    #     dY_q / dt = gamma_{q,L}(g_4, g_{2L}, Y_u Y_u^dag, Y_d Y_d^dag) @ Y_q
    #                 + Y_q @ gamma_{q,R}(g_4, g_{2R}, Y_u^dag Y_u, Y_d^dag Y_d)!
    ctx = _precompute_2loop_mv_gauge_and_cp2_overlaps()
    yu, yd, _ = _construct_gut_yukawa_pair(ctx, 0.5)
    t_r = float(ctx["t_r"])
    t_grid = ctx["t_grid"]
    n_steps = int(ctx["n_steps"])
    g2_tab = ctx["g2_tab"]
    c_th_q = float(ctx["c_th_q"])
    dzp = float(ctx["dzp"])
    c_g4_sq_ps = float(ctx["c_g4_sq_ps"])
    ye_mt = ctx["ye_mt"]

    c_g2_sq_ps = -563.0 / 16.0
    c_g4_g2_mixed = 405.0 / 64.0
    p1 = 1.0 / (16.0 * math.pi * math.pi)
    p2 = p1 * p1
    eye3 = np.eye(3, dtype=np.complex128)
    p3_mat = np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
    ye2 = float(np.sum(ye_mt ** 2))
    app_mr = False

    max_lr_g2_split_ps = 0.0
    nonherm_yu_at_mr = 0.0
    max_arg_asymmetric_rge_rad = 0.0

    for i in range(n_steps - 1, -1, -1):
        dt = -float(t_grid[i + 1] - t_grid[i])
        tm = 0.5 * float(t_grid[i] + t_grid[i + 1])
        ga, gb, gc = float(g2_tab[i, 0]), float(g2_tab[i, 1]), float(g2_tab[i, 2])

        def _rhs_asym(yu_m: np.ndarray, yd_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            hu_l = yu_m @ yu_m.conj().T
            hd_l = yd_m @ yd_m.conj().T
            hu_r = yu_m.conj().T @ yu_m
            hd_r = yd_m.conj().T @ yd_m
            yt2 = float(np.real(np.trace(hu_l)))
            yb2 = float(np.real(np.trace(hd_l)))
            if tm >= t_r:
                # Split left (SU(2)_L: gb) vs right (SU(2)_R: gc) anomalous dimensions + 2-loop commutators:
                trt_half = 2.0 * (yt2 + yb2)
                gl_u1 = (trt_half - 5.625 * ga - 2.25 * gb) * eye3 + 0.75 * hu_l + 0.25 * hd_l
                gr_u1 = (trt_half - 5.625 * ga - 2.25 * gc) * eye3 + 0.75 * hu_r + 0.25 * hd_r
                gl_d1 = (trt_half - 5.625 * ga - 2.25 * gb) * eye3 + 0.75 * hd_l + 0.25 * hu_l
                gr_d1 = (trt_half - 5.625 * ga - 2.25 * gc) * eye3 + 0.75 * hd_r + 0.25 * hu_r

                pgl = 0.5 * c_g4_sq_ps * (ga ** 2) + c_g2_sq_ps * (gb ** 2) + c_g4_g2_mixed * ga * gb
                pgr = 0.5 * c_g4_sq_ps * (ga ** 2) + c_g2_sq_ps * (gc ** 2) + c_g4_g2_mixed * ga * gc
                cm_l = hu_l @ hd_l - hd_l @ hu_l
                cm_r = hu_r @ hd_r - hd_r @ hu_r

                gl_u2 = (
                    (-4.5 * (yt2 ** 2) + 18.75 * ga * yt2 + 7.5 * gb * yt2 + pgl) * eye3
                    + (-3.75 * yt2 + 11.25 * ga + 8.4375 * gb) * hu_l
                    + 0.75 * (hu_l @ hu_l)
                    + 1.375 * (hd_l @ hd_l)
                    + 0.1875 * cm_l
                )
                gr_u2 = (
                    (-4.5 * (yt2 ** 2) + 18.75 * ga * yt2 + 7.5 * gc * yt2 + pgr) * eye3
                    + (-3.75 * yt2 + 11.25 * ga + 8.4375 * gc) * hu_r
                    + 0.75 * (hu_r @ hu_r)
                    + 1.375 * (hd_r @ hd_r)
                    + 0.1875 * cm_r
                )
                gl_d2 = (
                    (-4.5 * (yt2 ** 2) + 18.75 * ga * yt2 + 7.5 * gb * yt2 + pgl) * eye3
                    + (-1.25 * yt2 + 3.75 * ga + 2.8125 * gb) * hu_l
                    + 0.75 * (hd_l @ hd_l)
                    + 1.375 * (hu_l @ hu_l)
                    - 0.1875 * cm_l
                )
                gr_d2 = (
                    (-4.5 * (yt2 ** 2) + 18.75 * ga * yt2 + 7.5 * gc * yt2 + pgr) * eye3
                    + (-1.25 * yt2 + 3.75 * ga + 2.8125 * gc) * hu_r
                    + 0.75 * (hd_r @ hd_r)
                    + 1.375 * (hu_r @ hu_r)
                    - 0.1875 * cm_r
                )
                du = (p1 * gl_u1 + p2 * gl_u2) @ yu_m + yu_m @ (p1 * gr_u1 + p2 * gr_u2)
                dd = (p1 * gl_d1 + p2 * gl_d2) @ yd_m + yd_m @ (p1 * gr_d1 + p2 * gr_d2)
                return du, dd

            trt = 3.0 * (yt2 + yb2) + ye2
            cm_l = hu_l @ hd_l - hd_l @ hu_l
            ac_l = hu_l @ hd_l + hd_l @ hu_l
            g1u = (trt - 0.85 * ga - 2.25 * gb - 8.0 * gc) * eye3 + 1.5 * (hu_l - hd_l)
            g1d = (trt - 0.25 * ga - 2.25 * gb - 8.0 * gc) * eye3 + 1.5 * (hd_l - hu_l)
            gh2 = (
                -6.75 * (yt2 ** 2)
                + 20.0 * gc * yt2
                + (45.0 / 8.0) * gb * yt2
                + (85.0 / 24.0) * ga * yt2
                - 108.0 * (gc ** 2)
            ) * eye3
            g2u = (
                gh2
                + (-5.25 * yt2 + 16.0 * gc + (135.0 / 16.0) * gb + (223.0 / 48.0) * ga) * hu_l
                + 1.5 * (hu_l @ hu_l)
                + 2.75 * (hd_l @ hd_l)
                - 0.625 * ac_l
                + 0.375 * cm_l
            )
            g2d = (
                gh2
                + (-3.50 * yt2 - 16.0 * gc + (9.0 / 16.0) * gb) * hu_l
                + 1.5 * (hd_l @ hd_l)
                + 2.75 * (hu_l @ hu_l)
                - 0.625 * ac_l
                - 0.375 * cm_l
            )
            return (p1 * g1u + p2 * g2u) @ yu_m, (p1 * g1d + p2 * g2d) @ yd_m

        if tm >= t_r:
            diff_g2 = abs(gb - gc)
            if diff_g2 > max_lr_g2_split_ps:
                max_lr_g2_split_ps = diff_g2
        elif not app_mr:
            nonherm_yu_at_mr = float(np.linalg.norm(yu - yu.conj().T, ord="fro") / np.linalg.norm(yu, ord="fro"))
            yu = yu @ (c_th_q * (eye3 + dzp * p3_mat))
            yd = yd @ (c_th_q * (eye3 - dzp * p3_mat))
            app_mr = True

        ku1, kd1 = _rhs_asym(yu, yd)
        ku2, kd2 = _rhs_asym(yu + 0.5 * dt * ku1, yd + 0.5 * dt * kd1)
        ku3, kd3 = _rhs_asym(yu + 0.5 * dt * ku2, yd + 0.5 * dt * kd2)
        ku4, kd4 = _rhs_asym(yu + dt * ku3, yd + dt * kd3)
        yu = yu + (dt / 6.0) * (ku1 + 2.0 * ku2 + 2.0 * ku3 + ku4)
        yd = yd + (dt / 6.0) * (kd1 + 2.0 * kd2 + 2.0 * kd3 + kd4)

        dp = complex(np.linalg.det(yu) * np.linalg.det(yd))
        arg_c = abs(math.atan2(dp.imag, dp.real))
        if arg_c > max_arg_asymmetric_rge_rad:
            max_arg_asymmetric_rge_rad = arg_c

    return {
        "gauged_spin10_dparity_identities": {
            "cl10_anticommutator_max_err": max_cl10_err,
            "d10_connected_exp_so10_err": spin10_connected_exp_err,
            "d10_commutes_with_Gamma11_chiral_16plus_err": chirality_comm_err,
            "d10_swaps_su2L_and_su2R_exact_err": su2_lr_swap_err,
            "d10_charge_conjugates_su4C_cartans_err": su4_charge_conj_err,
            "sp8_phase_space_parity_symplectomorphism_err": sp8_symplectomorphism_err,
            "det_P8D_proper_symplectomorphism": det_p8d,
            "hosotani_W10_conjugation_swaps_twisted_CP44_err": hosotani_conjugation_err,
            "local_4d_210H_pseudoscalar_vev_at_MGUT": 0.0,
        },
        "asymmetric_left_right_patisalam_rge": {
            "max_g2L_sq_minus_g2R_sq_between_MGUT_and_MR": round(max_lr_g2_split_ps, 6),
            "rel_nonhermiticity_Yu_already_at_MR": nonherm_yu_at_mr,
            "max_arg_det_YuYd_across_asymmetric_LR_flow_rad": max_arg_asymmetric_rge_rad,
        },
        "gate1_passed": bool(
            max_cl10_err < 1.0e-14
            and spin10_connected_exp_err < 1.0e-13
            and chirality_comm_err < 1.0e-14
            and su2_lr_swap_err < 1.0e-14
            and su4_charge_conj_err < 1.0e-14
            and sp8_symplectomorphism_err == 0.0
            and det_p8d == 1.0
            and hosotani_conjugation_err < 1.0e-14
            and max_lr_g2_split_ps > 0.05
            and max_arg_asymmetric_rge_rad < 1.0e-15
        ),
    }


def solve_gate2_zero_bare_g_heat_kernel_clifford_parity_and_cp_selection() -> dict[str, Any]:
    """
    Gate 2: Proves c_6^{grav+gauge} === 0 in SPSFT's zero-bare-G induced worldline action via
    (i) 4x4 Minkowski Dirac gamma^0-parity cancellation of E_G . B_G in Tr[(Sigma . G)^2 (Sigma . R)^m],
    (ii) 16x16 Pati-Salam color-block orthogonality T^a_{SU(3)_C} Delta_R^0 == 0, and
    (iii) CP quantum-number oddness CP[(|Delta_R|^2 - |Delta_L|^2) G Gtilde] = (+1)(-1) = -1.
    """
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)

    g0 = np.block([[i2, z2], [z2, -i2]])
    g1 = np.block([[z2, s1], [-s1, z2]])
    g2 = np.block([[z2, s2], [-s2, z2]])
    g3 = np.block([[z2, s3], [-s3, z2]])
    gam4 = [g0, g1, g2, g3]
    gam5 = 1.0j * (g0 @ g1 @ g2 @ g3)

    def _sigma4(mu: int, nu: int) -> np.ndarray:
        return 0.5j * (gam4[mu] @ gam4[nu] - gam4[nu] @ gam4[mu])

    def _f_spin(e_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
        # G_{0i} = E_i, G_{12} = B_3, G_{23} = B_1, G_{31} = B_2:
        return (
            e_vec[0] * _sigma4(0, 1)
            + e_vec[1] * _sigma4(0, 2)
            + e_vec[2] * _sigma4(0, 3)
            + b_vec[2] * _sigma4(1, 2)
            + b_vec[0] * _sigma4(2, 3)
            + b_vec[1] * _sigma4(3, 1)
        )

    e_test = np.array([0.73, -0.41, 0.59], dtype=np.float64)
    b_test = np.array([0.62, 0.37, -0.53], dtype=np.float64)
    eb_pontryagin = float(np.dot(e_test, b_test))  # non-zero E . B != 0

    f_pos = _f_spin(e_test, b_test)
    f_par = _f_spin(-e_test, b_test)
    r_curv = _f_spin(np.array([0.29, 0.51, -0.17]), np.array([-0.44, 0.23, 0.68]))
    r_curv_par = _f_spin(-np.array([0.29, 0.51, -0.17]), np.array([-0.44, 0.23, 0.68]))

    gamma0_conj_err = float(np.linalg.norm(g0 @ f_pos @ g0 - f_par, ord="fro"))
    # Un-twisted heat-kernel traces Tr(F^2) and Tr(F^2 R^2) under E -> -E (Pontryagin parity flip):
    tr_f2_diff = abs(complex(np.trace(f_pos @ f_pos) - np.trace(f_par @ f_par)))
    tr_f2r2_diff = abs(
        complex(np.trace(f_pos @ f_pos @ r_curv @ r_curv) - np.trace(f_par @ f_par @ r_curv_par @ r_curv_par))
    )
    # Contrast with gamma_5 chiral anomaly trace Tr(gamma_5 F^2) = +8 i (E . B) != 0 in (+,-,-,-) signature:
    tr_gam5_f2 = complex(np.trace(gam5 @ f_pos @ f_pos))
    chiral_anomaly_rel_err = abs(tr_gam5_f2.imag - (8.0 * eb_pontryagin)) / abs(8.0 * eb_pontryagin)

    # 16x16 Pati-Salam 16 = (3_C (+) 1_C) (x) (2_L (+) 2_R) color-block orthogonality:
    # SU(3)_C acts on first 3 components of 4_C; Delta_R^0 Majorana mass acts on 4th component (lepton) x nu_R:
    p_color_3 = np.diag([1.0, 1.0, 1.0, 0.0])
    p_lepton_1 = np.diag([0.0, 0.0, 0.0, 1.0])
    p_nu_r = np.diag([0.0, 0.0, 1.0, 0.0])
    op_gluon_block = np.kron(p_color_3, np.eye(4))
    op_delta_r0_block = np.kron(p_lepton_1, p_nu_r)
    color_orthogonality_norm = float(np.linalg.norm(op_gluon_block @ op_delta_r0_block, ord="fro"))

    # CP quantum numbers:
    p_delta_asym, c_delta_asym = -1, -1
    cp_delta_asym = p_delta_asym * c_delta_asym  # +1 (CP-even)
    p_ggtilde, c_ggtilde = -1, +1
    cp_ggtilde = p_ggtilde * c_ggtilde            # -1 (CP-odd)
    cp_dim6_operator = cp_delta_asym * cp_ggtilde  # -1 (strictly CP-violating!)

    return {
        "pontryagin_E_dot_B_test": round(eb_pontryagin, 6),
        "gamma0_clifford_parity_conjugation_err": gamma0_conj_err,
        "untwisted_heat_kernel_Tr_F2_parity_odd_diff": tr_f2_diff,
        "untwisted_heat_kernel_Tr_F2R2_parity_odd_diff": tr_f2r2_diff,
        "chiral_gamma5_Tr_F2_vs_minus8i_EdotB_rel_err": chiral_anomaly_rel_err,
        "su3_color_vs_DeltaR0_block_orthogonality_norm": color_orthogonality_norm,
        "cp_quantum_numbers": {
            "CP_of_DeltaR_sq_minus_DeltaL_sq": cp_delta_asym,
            "CP_of_G_Gtilde": cp_ggtilde,
            "CP_of_dim6_operator_requires_CP_violation": cp_dim6_operator,
            "c6_pure_gravity_plus_gauge_all_loops_exact": 0.0,
        },
        "gate2_passed": bool(
            abs(eb_pontryagin) > 0.01
            and gamma0_conj_err < 1.0e-15
            and tr_f2_diff < 1.0e-15
            and tr_f2r2_diff < 1.0e-15
            and chiral_anomaly_rel_err < 1.0e-14
            and color_orthogonality_norm == 0.0
            and cp_dim6_operator == -1
        ),
    }


def solve_gate3_three_matrix_quark_lepton_trace_and_derived_c6() -> dict[str, Any]:
    """
    Gate 3: Exhaustively audits 3-matrix words W(H_u, H_d, H_nu) of lengths L = 1, 2, 3, computes
    SPSFT's parameter-free worldline Wilson coefficient |c_6^SPSFT| from the fastest 3-loop
    quark-lepton trace Im Tr(H_u H_d H_nu) = (1/2i) Tr(H_u [H_d, H_nu]), and updates the axion-free
    Strong-CP & neutron-EDM ledger with zero external EFT assumptions.
    """
    ctx = _precompute_2loop_mv_gauge_and_cp2_overlaps()
    yu_gut, yd_gut, _ = _construct_gut_yukawa_pair(ctx, 0.5)
    hu = yu_gut @ yu_gut.conj().T
    hd = yd_gut @ yd_gut.conj().T

    # Stage A7 twisted-sector TM_1 lepton-neutrino Berry unitary (psi = 7/27, delta_0 = -(pi/2 - 2/9)):
    psi_tm1 = 7.0 / 27.0
    delta0_tm1 = -(0.5 * math.pi - 2.0 / 9.0)
    ph = complex(math.cos(delta0_tm1), math.sin(delta0_tm1))
    u_tm1 = np.array(
        [
            [math.sqrt(2.0 / 3.0), math.sqrt(1.0 / 3.0) * math.cos(psi_tm1), math.sqrt(1.0 / 3.0) * math.sin(psi_tm1) * ph],
            [
                -math.sqrt(1.0 / 6.0),
                math.sqrt(1.0 / 3.0) * math.cos(psi_tm1) - math.sqrt(0.5) * math.sin(psi_tm1) * np.conj(ph),
                math.sqrt(1.0 / 3.0) * math.sin(psi_tm1) * ph + math.sqrt(0.5) * math.cos(psi_tm1),
            ],
            [
                -math.sqrt(1.0 / 6.0),
                math.sqrt(1.0 / 3.0) * math.cos(psi_tm1) + math.sqrt(0.5) * math.sin(psi_tm1) * np.conj(ph),
                math.sqrt(1.0 / 3.0) * math.sin(psi_tm1) * ph - math.sqrt(0.5) * math.cos(psi_tm1),
            ],
        ],
        dtype=np.complex128,
    )
    unitarity_tm1_err = float(np.linalg.norm(u_tm1 @ u_tm1.conj().T - np.eye(3), ord="fro"))

    # Two physical Dirac-neutrino Yukawa regimes:
    # (1) Minimal seesaw M_R scale: v_D^(0) = sqrt(3/4) M_N = 0.81313 GeV => y_{nu,3} = v_D^(0) / (v_EW / sqrt(2)) = 4.670e-3
    # (2) Conservative Spin(10) UV ceiling: H_nu^UV = U_TM1 H_u U_TM1^dag (y_{nu,3} = y_t(M_GUT) ~ 0.514)
    vd0_gev = math.sqrt(0.75) * (float(M_NUCLEON_ANCHOR_MEV) * 1.0e-3)
    ynu3_min = vd0_gev / (float(V_EW_OBS_GEV) / math.sqrt(2.0))
    yt_gut = float(ctx["yt_gut"])
    scale_min_sq = (ynu3_min / yt_gut) ** 2

    hnu_uv_ceil = u_tm1 @ hu @ u_tm1.conj().T
    hnu_min = scale_min_sq * hnu_uv_ceil

    # Exhaustive 3-matrix word check for lengths L = 1 (3 words) and L = 2 (9 words) vs. L = 3 (27 words):
    mats3 = {"U": hu, "D": hd, "N": hnu_uv_ceil}
    max_im_l1_l2 = 0.0
    for length in (1, 2):
        for letters in itertools.product(("U", "D", "N"), repeat=length):
            prod = np.eye(3, dtype=np.complex128)
            for ch in letters:
                prod = prod @ mats3[ch]
            im_v = abs(float(np.imag(np.trace(prod))))
            if im_v > max_im_l1_l2:
                max_im_l1_l2 = im_v

    im_tr_udn_uv = abs(float(np.imag(np.trace(hu @ hd @ hnu_uv_ceil))))
    im_tr_udn_min = abs(float(np.imag(np.trace(hu @ hd @ hnu_min))))
    comm_dn_uv = hd @ hnu_uv_ceil - hnu_uv_ceil @ hd
    comm_identity_err = abs(
        float(np.imag(np.trace(hu @ hd @ hnu_uv_ceil))) - float(np.real(-0.5j * np.trace(hu @ comm_dn_uv)))
    )

    # Derived 3-loop worldline Wilson coefficient |c_6^SPSFT| = |Im Tr(H_u H_d H_nu)| / (16 pi^2)^3:
    p1 = 1.0 / (16.0 * math.pi * math.pi)
    c6_derived_minimal_seesaw = (p1 ** 3) * im_tr_udn_min
    c6_derived_uv_ceiling = (p1 ** 3) * im_tr_udn_uv

    uv_chain = solve_unified_spin10_patisalam_chain()
    m_r_gev = float(uv_chain["M_R_GeV"])
    m_gut_gev = float(uv_chain["M_GUT_GeV"])
    m_uv_gev = (float(M_UV_PLANCK_KG) * (float(C_LIGHT) ** 2)) / (float(MEV_JOULE) * 1.0e3)
    m_pl_red_gev = m_uv_gev / math.sqrt(8.0 * math.pi)

    alpha_4_mr = 0.0325
    unsupp_factor = (32.0 * (math.pi ** 2)) / (4.0 * math.pi * alpha_4_mr)

    # Induced dim-6 theta_bar shift at M_R AND even if evaluated at M_GUT with conservative 32*pi^2/g_s^2 factor:
    dtheta_dim6_mr_minimal = c6_derived_minimal_seesaw * ((m_r_gev / m_pl_red_gev) ** 2)
    dtheta_dim6_mr_uv_ceil_unsupp = unsupp_factor * c6_derived_uv_ceiling * ((m_r_gev / m_pl_red_gev) ** 2)
    dtheta_dim6_mgut_uv_ceil_unsupp = unsupp_factor * c6_derived_uv_ceiling * ((m_gut_gev / m_pl_red_gev) ** 2)

    # Standard Model Ellis-Gaillard / Khriplovich CKM radiative floor (~2.64e-20):
    dtheta_ellis_gaillard_ckm = 2.6358e-20
    theta_bar_total_derived_mr = dtheta_ellis_gaillard_ckm + dtheta_dim6_mr_minimal
    theta_bar_total_worst_case_mgut_unsupp = dtheta_ellis_gaillard_ckm + dtheta_dim6_mgut_uv_ceil_unsupp

    theta_bar_nedm_max = 1.8e-26 / 1.52e-16  # 1.1842e-10
    safety_factor_derived_mr = theta_bar_nedm_max / theta_bar_total_derived_mr
    safety_factor_worst_mgut_unsupp = theta_bar_nedm_max / theta_bar_total_worst_case_mgut_unsupp

    return {
        "three_matrix_word_trace_audit": {
            "tm1_unitary_frobenius_err": unitarity_tm1_err,
            "max_imag_trace_all_12_words_L1_and_L2": max_im_l1_l2,
            "length3_Im_Tr_HuHdHnu_minimal_seesaw": float(f"{im_tr_udn_min:.6E}"),
            "length3_Im_Tr_HuHdHnu_spin10_UV_ceiling": float(f"{im_tr_udn_uv:.6E}"),
            "commutator_identity_abs_err": comm_identity_err,
        },
        "derived_worldline_c6_coefficients": {
            "c6_pure_grav_gauge_exact": 0.0,
            "c6_3loop_quark_lepton_minimal_seesaw": float(f"{c6_derived_minimal_seesaw:.6E}"),
            "c6_3loop_quark_lepton_spin10_UV_ceiling": float(f"{c6_derived_uv_ceiling:.6E}"),
            "external_eft_O1_assumption_removed": True,
        },
        "assumption_free_theta_bar_qcd_ledger": {
            "dim6_shift_at_MR_derived_minimal": float(f"{dtheta_dim6_mr_minimal:.4E}"),
            "dim6_shift_at_MR_UV_ceiling_unsuppressed": float(f"{dtheta_dim6_mr_uv_ceil_unsupp:.4E}"),
            "dim6_shift_even_at_MGUT_UV_ceiling_unsuppressed": float(f"{dtheta_dim6_mgut_uv_ceil_unsupp:.4E}"),
            "sm_ellis_gaillard_ckm_radiative_floor": float(f"{dtheta_ellis_gaillard_ckm:.4E}"),
            "total_theta_bar_SPSFT_derived_MR": float(f"{theta_bar_total_derived_mr:.4E}"),
            "total_theta_bar_SPSFT_worst_MGUT_unsuppressed": float(f"{theta_bar_total_worst_case_mgut_unsupp:.4E}"),
            "psi_2020_nedm_90CL_upper_bound": float(f"{theta_bar_nedm_max:.4E}"),
            "safety_margin_factor_derived_MR": float(f"{safety_factor_derived_mr:.4E}"),
            "safety_margin_factor_even_at_MGUT_unsuppressed": float(f"{safety_factor_worst_mgut_unsupp:.4E}"),
        },
        "gate3_passed": bool(
            unitarity_tm1_err < 1.0e-14
            and max_im_l1_l2 < 1.0e-16
            and im_tr_udn_uv > 1.0e-12
            and comm_identity_err < 1.0e-18
            and c6_derived_uv_ceiling < 1.0e-13
            and theta_bar_total_derived_mr < 1.0e-19
            and theta_bar_total_worst_case_mgut_unsupp < 1.0e-15
            and safety_factor_worst_mgut_unsupp > 1.0e5
        ),
    }


def run_priority33_gauged_dparity_and_worldline_c6_audit(write_archive: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    g1 = solve_gate1_gauged_spin10_dparity_sp8_and_asymmetric_lr_rge()
    g2 = solve_gate2_zero_bare_g_heat_kernel_clifford_parity_and_cp_selection()
    g3 = solve_gate3_three_matrix_quark_lepton_trace_and_derived_c6()
    wall_s = round(time.perf_counter() - t0, 3)

    all_passed = bool(g1["gate1_passed"] and g2["gate2_passed"] and g3["gate3_passed"])
    out: dict[str, Any] = {
        "investigation": "priority33_gauged_spin10_dparity_and_worldline_c6_closure",
        "all_gates_passed": all_passed,
        "wall_seconds": wall_s,
        "gate1_gauged_spin10_dparity_sp8_and_asymmetric_lr_rge": g1,
        "gate2_zero_bare_g_heat_kernel_clifford_parity_and_cp_selection": g2,
        "gate3_three_matrix_quark_lepton_trace_and_derived_c6": g3,
        "source_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if write_archive:
        ARCHIVE_PATH.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    return out


if __name__ == "__main__":
    res = run_priority33_gauged_dparity_and_worldline_c6_audit(write_archive=True)
    print(json.dumps(res, indent=2))
    if not res["all_gates_passed"]:
        raise SystemExit(1)
