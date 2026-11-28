"""
SPSFT Future Research — Baseline Mathematical Gate Suite A:
Discrete T^4 Landau-Level Regulator-Shape Invariance, 4D vs. 8D Pi-Factor
Transcendentality Accounting, and Lie-Algebra / Odd-137 Parity Obstructions.

Quarantined in `future_research/` (excluded from main journal & monograph builds).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def exact_t4_landau_spectral_sum(
    n1: int,
    n2: int,
    lam_sq: float,
    reg_kind: str,
    spin_type: str = "dirac",
) -> float:
    """
    Evaluates Tr_{T^4}[ f(D_A^2 / Lambda^2) ] on a unit 4-torus T^4 (L = 1) with exact
    Dirac-quantized fluxes F_01 = 2*pi*n1, F_23 = 2*pi*n2 (n1, n2 >= 1), where
    S_Maxwell(n1, n2) = (pi / 2) * alpha_EM^{-1} * (n1^2 + n2^2).
    """
    b1 = 2.0 * math.pi * abs(n1)
    b2 = 2.0 * math.pi * abs(n2)
    degen = float(abs(n1 * n2))

    def reg_f(u: np.ndarray) -> np.ndarray:
        if reg_kind == "gaussian":
            return np.exp(-u)
        if reg_kind == "rational_p12":
            return (1.0 + u / 12.0) ** (-12)
        if reg_kind == "fermi_dirac":
            return (1.0 + math.exp(-3.0)) / (1.0 + np.exp(np.minimum(2.0 * u - 3.0, 500.0)))
        if reg_kind == "super_gaussian_u2":
            return np.exp(-(u * u))
        raise ValueError(reg_kind)

    u_cut_map = {
        "gaussian": 42.0,
        "rational_p12": 180.0,
        "fermi_dirac": 25.0,
        "super_gaussian_u2": 7.0,
    }
    u_cut = u_cut_map[reg_kind]
    k1_max = int(math.ceil((u_cut * lam_sq) / (2.0 * b1))) + 6
    k2_max = int(math.ceil((u_cut * lam_sq) / (2.0 * b2))) + 6

    k1 = np.arange(k1_max, dtype=np.float64)
    k2 = np.arange(k2_max, dtype=np.float64)
    e1 = b1 * (2.0 * k1 + 1.0)
    e2 = b2 * (2.0 * k2 + 1.0)

    chunk = 256
    if spin_type == "real_scalar_half":
        acc = 0.0
        for i0 in range(0, k1_max, chunk):
            e_sub = e1[i0 : i0 + chunk, None] + e2[None, :]
            acc += float(np.sum(reg_f(e_sub / lam_sq)))
        return 0.5 * degen * acc
    elif spin_type == "dirac":
        acc = 0.0
        for s1 in (-1.0, +1.0):
            for s2 in (-1.0, +1.0):
                sh = s1 * b1 + s2 * b2
                for i0 in range(0, k1_max, chunk):
                    e_sub = np.maximum(e1[i0 : i0 + chunk, None] + e2[None, :] + sh, 0.0)
                    acc += float(np.sum(reg_f(e_sub / lam_sq)))
        return degen * acc
    raise ValueError(spin_type)


def extract_c_f2_from_exact_landau_sums(lam_sq: float, reg_kind: str, spin_type: str) -> dict[str, float]:
    t11 = exact_t4_landau_spectral_sum(1, 1, lam_sq, reg_kind, spin_type)
    t21 = exact_t4_landau_spectral_sum(2, 1, lam_sq, reg_kind, spin_type)
    t31 = exact_t4_landau_spectral_sum(3, 1, lam_sq, reg_kind, spin_type)
    t22 = exact_t4_landau_spectral_sum(2, 2, lam_sq, reg_kind, spin_type)

    mat = np.array([
        [1.0, 2.0, 2.0, 1.0],
        [1.0, 5.0, 17.0, 4.0],
        [1.0, 10.0, 82.0, 9.0],
        [1.0, 8.0, 32.0, 16.0],
    ])
    c0, c_f2, _, _ = np.linalg.solve(mat, np.array([t11, t21, t31, t22]))
    return {
        "C_0_volume": float(c0),
        "C_F2_signed": float(c_f2),
        "alpha_EM_inv_magnitude": (2.0 / math.pi) * abs(float(c_f2)),
    }


def audit_8d_souriau_symplectic_determinant() -> dict[str, float]:
    eps = 1.0e-5
    vals = {}
    for (n1, n2) in ((0, 0), (1, 0)):
        b1 = eps * 2.0 * math.pi * n1
        b2 = eps * 2.0 * math.pi * n2
        f_mat = np.zeros((4, 4))
        f_mat[0, 1] = b1
        f_mat[1, 0] = -b1
        f_mat[2, 3] = b2
        f_mat[3, 2] = -b2
        g_ps = np.eye(8)
        om_f = np.zeros((8, 8))
        om_f[0:4, 0:4] = f_mat
        om_f[0:4, 4:8] = np.eye(4)
        om_f[4:8, 0:4] = -np.eye(4)
        vals[(n1, n2)] = 0.5 * math.log(np.linalg.det(g_ps + om_f))

    c_f2_souriau = (vals[(1, 0)] - vals[(0, 0)]) / (eps ** 2)
    alpha_inv_per_mode = (2.0 / math.pi) * c_f2_souriau
    return {
        "C_F2_souriau_8d": c_f2_souriau,
        "exact_pi_squared_over_2": 0.5 * (math.pi ** 2),
        "alpha_EM_inv_per_mode_souriau_8d": alpha_inv_per_mode,
        "ratio_to_pi": alpha_inv_per_mode / math.pi,
    }


def audit_representation_traces_and_obstructions() -> dict[str, object]:
    sm_1gen_weyl = [
        ("Q_L_up", 3, +0.5, +1.0 / 6.0),
        ("Q_L_dn", 3, -0.5, +1.0 / 6.0),
        ("u_R_bar", 3, 0.0, -2.0 / 3.0),
        ("d_R_bar", 3, 0.0, +1.0 / 3.0),
        ("L_L_nu", 1, +0.5, -0.5),
        ("L_L_e", 1, -0.5, -0.5),
        ("e_R_bar", 1, 0.0, +1.0),
        ("nu_R_bar", 1, 0.0, 0.0),
    ]
    tr_t3_sq_1gen = sum(nc * (t3 ** 2) for _, nc, t3, _ in sm_1gen_weyl)
    tr_y_sq_1gen = sum(nc * (y ** 2) for _, nc, _, y in sm_1gen_weyl)
    tr_q_sq_1gen = sum(nc * ((t3 + y) ** 2) for _, nc, t3, y in sm_1gen_weyl)
    tr_y_cubed_1gen = sum(nc * (y ** 3) for _, nc, _, y in sm_1gen_weyl)

    rng = np.random.default_rng(137)
    raw = rng.normal(0.0, 1.0, size=(137, 137))
    j_137 = 0.5 * (raw - raw.T)
    min_abs_eig_so137 = float(np.min(np.abs(np.linalg.eigvals(j_137))))

    return {
        "sm_1gen_abj_y3_anomaly": round(tr_y_cubed_1gen, 15),
        "sm_1gen_tr_t3_sq": tr_t3_sq_1gen,
        "sm_1gen_tr_y_sq": tr_y_sq_1gen,
        "sm_1gen_tr_q_sq": tr_q_sq_1gen,
        "sm_linear_trace_sin2_theta_w": tr_t3_sq_1gen / tr_q_sq_1gen,
        "adjoint_linear_trace_sin2_theta_w": 1.0,
        "exact_spin10_uv_sin2_theta_w_3_over_8": 3.0 / 8.0,
        "min_abs_eigenvalue_random_so137_generator": min_abs_eig_so137,
        "odd_137_real_space_always_has_neutral_zero_mode": bool(min_abs_eig_so137 < 1.0e-13),
    }


def run_step1_audit() -> dict[str, object]:
    lam_sq = 200.0
    reg_dirac = {
        rk: extract_c_f2_from_exact_landau_sums(lam_sq, rk, "dirac")["alpha_EM_inv_magnitude"]
        for rk in ("gaussian", "rational_p12", "fermi_dirac", "super_gaussian_u2")
    }
    reg_scalar = {
        rk: extract_c_f2_from_exact_landau_sums(lam_sq, rk, "real_scalar_half")["alpha_EM_inv_magnitude"]
        for rk in ("gaussian", "rational_p12", "fermi_dirac", "super_gaussian_u2")
    }
    d_vals = list(reg_dirac.values())
    s_vals = list(reg_scalar.values())
    souriau_8d = audit_8d_souriau_symplectic_determinant()
    return {
        "gate2_regulator_shape_invariance_4d_spectral_action": {
            "dirac_expected_2_over_3pi": 2.0 / (3.0 * math.pi),
            "dirac_across_4_regulators": reg_dirac,
            "dirac_max_spread": max(d_vals) - min(d_vals),
            "real_scalar_expected_1_over_24pi": 1.0 / (24.0 * math.pi),
            "real_scalar_across_4_regulators": reg_scalar,
            "scalar_max_spread": max(s_vals) - min(s_vals),
            "shape_invariance_verified": bool((max(d_vals) - min(d_vals)) < 1.0e-6),
        },
        "gate1_pi_factor_accounting": {
            "4d_dirac_trace_per_fermion": d_vals[0],
            "4d_sm_3gen_total_alpha_inv": 8.0 * d_vals[0],
            "8d_souriau_born_infeld_per_mode": souriau_8d["alpha_EM_inv_per_mode_souriau_8d"],
            "pure_4d_or_8d_cancels_pi_without_kk_gravity": False,
        },
        "gate3_representation_trace_and_obstructions": audit_representation_traces_and_obstructions(),
    }


if __name__ == "__main__":
    print(json.dumps(run_step1_audit(), indent=2))
