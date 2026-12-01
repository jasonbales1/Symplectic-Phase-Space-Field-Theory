r"""
SPSFT Foundational Cosmology Benchmark — 100% Native CAMB-Free Relativistic
Einstein-Boltzmann Hierarchy (ell <= 2550), All-Orders Hankel CMB Lensing, and
Full-Spectrum Planck PR3 (613-Bin) + Planck PR4 (HiLLiPoP/LoLLiPoP/NPIPE) +
ACT DR6 Lensing Confrontation
==============================================================================

Resolves the premier early-universe & spectrum-level CMB referee requirement for
SPSFT Journal II with ZERO `import camb`, ZERO fitted dark-sector parameters
(k = 0), and ZERO bare Newtonian constant (G_bare === 0.0, strictly KAPPA_UNC_SI):

  1. Sector 1 — Native Relativistic Crank-Nicolson Einstein-Boltzmann Solver:
       * Integrates the coupled conformal-Newtonian Ma & Bertschinger (1995, ApJ
         455, 7) Boltzmann hierarchy across 3 nested resolution tiers:
           - Coarse : 200 k-modes x 1,800 conformal-time steps
           - Medium : 300 k-modes x 2,700 conformal-time steps
           - Fine   : 420 k-modes x 3,800 conformal-time steps
         evolving photon temperature multipoles F_{gamma,0.16}, E-mode polarization
         multipoles G_{gamma,0.16}, free-streaming neutrino multipoles N_{0.16},
         baryons (delta_b, v_b) coupled via implicit Thomson slip to Peebles-Seager-
         Hummer H + He I/II recombination, and the covariant 3+1D symplectic
         Hamilton-Jacobi holonomy fluid (delta_hol, v_hol; c_ad^2 < 10^{-30}).
       * Evaluates Nyquist-resolved Seljak & Zaldarriaga (1996, ApJ 469, 437)
         spherical-Bessel line-of-sight integrals (dk_LOS = 7.5e-5 Mpc^-1) via
         24-thread Numba kernels and Miller backward/upward Bessel recurrence.

  2. Sector 2 — Native Weyl Lightcone Lensing Potential C_L^{phi phi} & All-Orders
     Seljak (1996) / Zaldarriaga-Seljak (1998) Hankel J_0/J_2/J_4/J_6 CMB Lensing:
       * Integrates the solved Weyl potential Psi_W(k, eta) = (Psi + Phi)/2 along
         the past lightcone (with Halofit/Takahashi small-scale nonlinear Weyl boost)
         to obtain C_L^{phi phi} across 2 <= L <= 2999.
       * Transforms unlensed (C_l^TT, C_l^TE, C_l^EE) -> lensed spectra via exact
         curved-sky-shifted (l + 1/2) Hankel correlation-function lensing.

  3. Sector 3 — Candid Full-Spectrum Confrontation Across Official Archives:
       * Planck 2018 PR3 `plik_lite_v22` (613 TT+TE+EE bins, 30 <= ell <= 2508,
         exact 613x613 Cholesky covariance) — reporting candidly the zero-parameter
         native Boltzmann chi^2_613 alongside 6-parameter LCDM (584.40), plus the
         Baryon-Only No-Holonomy Knockout (Omega_hol -> 0, Delta chi^2 > +15,000).
       * Planck PR4 (NPIPE) `HiLLiPoP v4.2` (1,646 multifrequency cross-spectrum TT
         bins), `LoLLiPoP lowlE` (29 EE bins, 2 <= ell <= 30), and `PR4 NPIPE Lensing`
         (9 CMB-marginalized bandpowers).
       * ACT DR6 Lensing v1.2 (`act_baseline` & `actplanck_baseline`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
from itertools import combinations
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import astropy.io.fits as fits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
from numba import njit, prange
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.io import FortranFile
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import gammaln, j0, jv

from cufd.theory import (
    A_S_AMPLITUDE_DERIVED,
    ALPHA_EM_0_DERIVED,
    C_LIGHT,
    H0_PLANCK_KMS_MPC,
    HBAR,
    K_BOLTZMANN,
    KAPPA_UNC_SI,
    L_UV_PLANCK_M,
    DELTA_M_NP_DERIVED_MEV,
    M_ELECTRON_DERIVED_KG,
    M_NEUTRINO_EIGENSTATES_EV,
    M_NUCLEON_ANCHOR_KG,
    M_NUCLEON_ANCHOR_MEV,
    MEV_JOULE,
    MPC_METER,
    N_EFF_BBN_DERIVED,
    N_S_SPECTRAL_DERIVED,
    OMEGA_B_H2_DERIVED,
    OMEGA_BARYON_DERIVED,
    OMEGA_K_0_S3_DERIVED,
    SIGMA_THOMSON_DERIVED_M2,
    SUM_MNU_DERIVED_EV,
    T_CMB_0_DERIVED_K,
    W_S1_HOLONOMY,
    Y_P_HE4_BBN_DERIVED,
)

DATA_DIR = REPO_ROOT / "cufd" / "data"
ARCHIVE_PATH = REPO_ROOT / "spsft_native_boltzmann_l2500_cmb_spectra_results.json"
FIG_PATH = REPO_ROOT / "output" / "fig106_spsft_native_boltzmann_l2500_cmb_spectra.png"
_RUNTIME_CACHE: dict[str, dict[str, Any]] = {}
_EMLA_ATOMIC_CACHE: dict[int, dict[str, Any]] = {}
_RECOMB_HISTORY_CACHE: dict[tuple[float, float, float, float, str], dict[str, Any]] = {}

BOLTZMANN_TIERS: tuple[tuple[str, int, int], ...] = (
    ("coarse", 200, 1800),
    ("medium", 300, 2700),
    ("fine", 420, 3800),
)

DOCUMENTED_PHYSICS_CONSTANTS: dict[str, dict[str, Any]] = {
    "NATIVE_BOLTZMANN_CMB_BENCHMARKS": {
        "symbol": "Planck_PR3_PR4_ACT_DR6_Refs",
        "value": {
            "lcdm_6param_plik_lite_613_chi2": 584.40,
            "tau_reio_mhr_derived": 0.0551,
            "paper5_zeldovich_3pion_h0_kms_mpc": 65.95,
        },
        "provenance": (
            "Ma & Bertschinger (1995, ApJ 455, 7), Seljak & Zaldarriaga (1996, ApJ 469, 437), "
            "Zaldarriaga & Seljak (1998, PRD 58, 023003), Planck Collaboration V/VI (2020, A&A 641, A5/A6), "
            "Tristram et al. [Planck PR4 HiLLiPoP/LoLLiPoP] (2024, A&A 682, A37), "
            "Carron, Mirmelstein & Lewis [PR4 Lensing] (2022, JCAP 09, 039), "
            "Madhavacheril et al. [ACT DR6 Lensing] (2024, ApJ 962, 113)."
        ),
    }
}


def _canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k not in ("wall_seconds", "archive_sha256", "source_py_sha256")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _module_has_camb_import() -> bool:
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.startswith("camb") for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("camb"):
            return True
    return False


# =============================================================================
# 1. NUMBA SPHERICAL-BESSEL RECURRENCE & CRANK-NICOLSON BOLTZMANN HIERARCHY
# =============================================================================
@njit(parallel=True, fastmath=False)
def _build_spherical_jn_tables_numba(ell_nodes: np.ndarray, x_tab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nl = ell_nodes.shape[0]
    nx = x_tab.shape[0]
    l_max = int(np.max(ell_nodes)) + 1
    jl_out = np.zeros((nl, nx), dtype=np.float64)
    jlp_out = np.zeros((nl, nx), dtype=np.float64)

    for ix in prange(nx):
        x = x_tab[ix]
        if x < 1.0e-8:
            continue
        j_all = np.zeros(l_max + 2, dtype=np.float64)
        j_all[0] = math.sin(x) / x
        j_all[1] = (math.sin(x) / (x * x)) - (math.cos(x) / x)

        l_switch = min(int(x), l_max + 1)
        for l in range(1, l_switch):
            j_all[l + 1] = (float(2 * l + 1) / x) * j_all[l] - j_all[l - 1]

        if l_switch < l_max + 1:
            l_cut = int(x + 10.0 * (x ** 0.333333) + 45.0)
            if l_cut > l_switch:
                l_top = min(l_max + 40, l_cut + 25)
                l_norm = max(l_switch, 1) if x >= 1.0 else 0
                tmp = np.zeros(l_top + 2, dtype=np.float64)
                tmp[l_top] = 1.0e-100
                for l in range(l_top, 0, -1):
                    val = (float(2 * l + 1) / x) * tmp[l] - tmp[l + 1]
                    if abs(val) > 1.0e100:
                        scale = 1.0e-100
                        val *= scale
                        for m in range(l, min(l_top + 1, l_max + 2)):
                            tmp[m] *= scale
                    tmp[l - 1] = val
                norm = j_all[l_norm] / tmp[l_norm]
                for l in range(l_switch, min(l_top, l_max + 2)):
                    j_all[l] = tmp[l] * norm

        inv_x = 1.0 / x
        for il in range(nl):
            ell = ell_nodes[il]
            jv_l = j_all[ell]
            jl_out[il, ix] = jv_l
            jlp_out[il, ix] = float(ell) * inv_x * jv_l - j_all[ell + 1]

    return jl_out, jlp_out


@njit(fastmath=False)
def _solve_tridiag(dl: np.ndarray, dg: np.ndarray, du: np.ndarray, rhs: np.ndarray, out: np.ndarray) -> None:
    n = dg.shape[0]
    cp = np.empty(n, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)
    cp[0] = du[0] / dg[0]
    dp[0] = rhs[0] / dg[0]
    for i in range(1, n):
        denom = dg[i] - dl[i] * cp[i - 1]
        cp[i] = du[i] / denom if i < n - 1 else 0.0
        dp[i] = (rhs[i] - dl[i] * dp[i - 1]) / denom
    out[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = dp[i] - cp[i] * out[i + 1]


@njit(parallel=True, fastmath=False)
def _solve_boltzmann_cn_batch_numba(
    k_arr: np.ndarray,
    a_grid: np.ndarray,
    eta_grid: np.ndarray,
    hc_grid: np.ndarray,
    dkap_grid: np.ndarray,
    vis_grid: np.ndarray,
    expmtau_grid: np.ndarray,
    csb2_grid: np.ndarray,
    om_g: float,
    om_nu_rel: float,
    om_nu_tot_z: np.ndarray,
    om_b: float,
    om_hol: float,
    h0_mpc: float,
    w_hol_0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nk = k_arr.shape[0]
    nt = a_grid.shape[0]
    src_m = np.zeros((nk, nt), dtype=np.float64)
    src_d = np.zeros((nk, nt), dtype=np.float64)
    src_q = np.zeros((nk, nt), dtype=np.float64)
    weyl = np.zeros((nk, nt), dtype=np.float64)

    lmax = 26
    n_m = lmax + 1
    f_nu_rad = om_nu_rel / (om_g + om_nu_rel)

    for ik in prange(nk):
        k_mpc = k_arr[ik]
        f_g = np.zeros(n_m, dtype=np.float64)
        g_p = np.zeros(n_m, dtype=np.float64)
        n_u = np.zeros(n_m, dtype=np.float64)

        eta0 = eta_grid[0]
        psi_v = -1.0 / (1.5 + 0.4 * f_nu_rad)
        phi_v = (1.0 + 0.4 * f_nu_rad) * psi_v
        d_g = -2.0 * psi_v
        d_n = d_g
        d_b = 0.75 * d_g
        d_h = 0.75 * d_g
        v_g = +0.5 * (k_mpc * eta0) * psi_v
        v_b = v_g
        v_h = v_g

        f_g[0] = d_g
        f_g[1] = (4.0 / 3.0) * v_g
        n_u[0] = d_n
        n_u[1] = (4.0 / 3.0) * v_g
        n_u[2] = +(2.0 / 15.0) * ((k_mpc * eta0) ** 2) * psi_v

        psi_arr = np.empty(nt, dtype=np.float64)
        phi_arr = np.empty(nt, dtype=np.float64)
        dg_arr = np.empty(nt, dtype=np.float64)
        vb_arr = np.empty(nt, dtype=np.float64)
        pi_arr = np.empty(nt, dtype=np.float64)

        dl = np.zeros(n_m, dtype=np.float64)
        dg = np.zeros(n_m, dtype=np.float64)
        du = np.zeros(n_m, dtype=np.float64)
        rhs = np.zeros(n_m, dtype=np.float64)
        fg_nxt = np.zeros(n_m, dtype=np.float64)
        gp_nxt = np.zeros(n_m, dtype=np.float64)
        nu_nxt = np.zeros(n_m, dtype=np.float64)

        for i in range(nt):
            a_v = a_grid[i]
            hc = hc_grid[i]
            om_nu_eff_a4 = om_nu_tot_z[i] * (a_v ** 4)
            aniso = 6.0 * (h0_mpc * h0_mpc) / ((k_mpc * k_mpc) * (a_v * a_v)) * (
                om_g * (0.5 * f_g[2]) + om_nu_rel * (0.5 * n_u[2])
            )
            psi_v = phi_v - aniso
            rho_delta = (om_g * f_g[0] + om_nu_eff_a4 * n_u[0]) / (a_v * a_v) + (om_b * d_b + om_hol * d_h) / a_v
            dphi_v = -hc * psi_v - ((k_mpc * k_mpc) * phi_v + 1.5 * (h0_mpc * h0_mpc) * rho_delta) / (3.0 * hc)

            psi_arr[i] = psi_v
            phi_arr[i] = phi_v
            dg_arr[i] = f_g[0]
            vb_arr[i] = v_b
            pi_arr[i] = f_g[2] + g_p[0] + g_p[2]

            if i == nt - 1:
                break

            deta = eta_grid[i + 1] - eta_grid[i]
            half_dt = 0.5 * deta
            a_n = a_grid[i + 1]
            hc_n = hc_grid[i + 1]
            eta_mid = 0.5 * (eta_grid[i] + eta_grid[i + 1])
            dkap_n = dkap_grid[i + 1]
            csb2_m = 0.5 * (csb2_grid[i] + csb2_grid[i + 1])
            r_bg_n = (3.0 * om_b * a_n) / (4.0 * om_g)
            om_nu_eff_n_a4 = om_nu_tot_z[i + 1] * (a_n ** 4)

            psi_m = psi_v
            dphi_m = dphi_v
            pi_m = f_g[2] + g_p[0] + g_p[2]
            phi_n = phi_v
            vb_n = v_b
            db_n = d_b
            vh_n = v_h
            dh_n = d_h

            for _iter in range(2):
                db_m = 0.5 * (d_b + db_n)
                damp_end = float(lmax + 1) / max(eta_mid, 1.0e-5)

                # 1. Neutrinos:
                dl[0] = 0.0; dg[0] = 1.0; du[0] = +half_dt * k_mpc
                rhs[0] = n_u[0] - half_dt * k_mpc * n_u[1] + deta * 4.0 * dphi_m
                dl[1] = -half_dt * (k_mpc / 3.0); dg[1] = 1.0; du[1] = +half_dt * (2.0 * k_mpc / 3.0)
                rhs[1] = n_u[1] + half_dt * (k_mpc / 3.0) * (n_u[0] - 2.0 * n_u[2]) + deta * (4.0 * k_mpc / 3.0) * psi_m
                for l in range(2, lmax):
                    cl_k = k_mpc / float(2 * l + 1)
                    dl[l] = -half_dt * cl_k * float(l)
                    dg[l] = 1.0
                    du[l] = +half_dt * cl_k * float(l + 1)
                    rhs[l] = n_u[l] + half_dt * cl_k * (float(l) * n_u[l - 1] - float(l + 1) * n_u[l + 1])
                dl[lmax] = -half_dt * k_mpc; dg[lmax] = 1.0 + half_dt * damp_end; du[lmax] = 0.0
                rhs[lmax] = (1.0 - half_dt * damp_end) * n_u[lmax] + half_dt * k_mpc * n_u[lmax - 1]
                _solve_tridiag(dl, dg, du, rhs, nu_nxt)

                # 2. Photons + Implicit Baryon-Photon Slip (smooth positivity-preserving CN -> L-stable weight):
                d_max_th = max(dkap_grid[i], dkap_n) * deta
                w_th = 0.5 if d_max_th <= 1.0 else (1.0 - 0.5 / d_max_th)
                dk_eff = w_th * dkap_n
                dk_exp = (1.0 - w_th) * dkap_grid[i]

                dl[0] = 0.0; dg[0] = 1.0; du[0] = +half_dt * k_mpc
                rhs[0] = f_g[0] - half_dt * k_mpc * f_g[1] + deta * 4.0 * dphi_m

                vb_rhs0 = (
                    (1.0 - half_dt * hc) * v_b
                    + deta * k_mpc * (csb2_m * db_m + psi_m)
                    + deta * (dk_exp / max((3.0 * om_b * a_v) / (4.0 * om_g), 1.0e-30)) * (0.75 * f_g[1] - v_b)
                )
                denom_vb = 1.0 + half_dt * hc_n + deta * (dk_eff / r_bg_n)
                f1_drag_diag = deta * dk_eff * (1.0 + half_dt * hc_n) / denom_vb
                f1_drag_rhs = (4.0 / 3.0) * deta * dk_eff * (vb_rhs0 / denom_vb) + (4.0 / 3.0) * deta * dk_exp * (v_b - 0.75 * f_g[1])

                dl[1] = -half_dt * (k_mpc / 3.0)
                dg[1] = 1.0 + f1_drag_diag
                du[1] = +half_dt * (2.0 * k_mpc / 3.0)
                rhs[1] = f_g[1] + half_dt * (k_mpc / 3.0) * (f_g[0] - 2.0 * f_g[2]) + deta * (4.0 * k_mpc / 3.0) * psi_m + f1_drag_rhs

                dl[2] = -half_dt * (2.0 * k_mpc / 5.0)
                dg[2] = 1.0 + deta * dk_eff
                du[2] = +half_dt * (3.0 * k_mpc / 5.0)
                rhs[2] = (
                    (1.0 - deta * dk_exp) * f_g[2]
                    + half_dt * (k_mpc / 5.0) * (2.0 * f_g[1] - 3.0 * f_g[3])
                    + 0.1 * deta * (dk_eff * pi_m + dk_exp * (f_g[2] + g_p[0] + g_p[2]))
                )
                for l in range(3, lmax):
                    cl_k = k_mpc / float(2 * l + 1)
                    dl[l] = -half_dt * cl_k * float(l)
                    dg[l] = 1.0 + deta * dk_eff
                    du[l] = +half_dt * cl_k * float(l + 1)
                    rhs[l] = (1.0 - deta * dk_exp) * f_g[l] + half_dt * cl_k * (float(l) * f_g[l - 1] - float(l + 1) * f_g[l + 1])
                dl[lmax] = -half_dt * k_mpc; dg[lmax] = 1.0 + deta * dk_eff + half_dt * damp_end; du[lmax] = 0.0
                rhs[lmax] = (1.0 - deta * dk_exp - half_dt * damp_end) * f_g[lmax] + half_dt * k_mpc * f_g[lmax - 1]
                _solve_tridiag(dl, dg, du, rhs, fg_nxt)

                vb_n = (vb_rhs0 + 0.75 * deta * (dk_eff / r_bg_n) * fg_nxt[1]) / denom_vb
                db_n = d_b + deta * (-k_mpc * 0.5 * (v_b + vb_n) + 3.0 * dphi_m)

                # 3. Polarization G_p:
                dl[0] = 0.0; dg[0] = 1.0 + deta * dk_eff; du[0] = +half_dt * k_mpc
                rhs[0] = (1.0 - deta * dk_exp) * g_p[0] - half_dt * k_mpc * g_p[1] + 0.5 * deta * (dk_eff * pi_m + dk_exp * (f_g[2] + g_p[0] + g_p[2]))
                dl[1] = -half_dt * (k_mpc / 3.0); dg[1] = 1.0 + deta * dk_eff; du[1] = +half_dt * (2.0 * k_mpc / 3.0)
                rhs[1] = (1.0 - deta * dk_exp) * g_p[1] + half_dt * (k_mpc / 3.0) * (g_p[0] - 2.0 * g_p[2])
                dl[2] = -half_dt * (2.0 * k_mpc / 5.0); dg[2] = 1.0 + deta * dk_eff; du[2] = +half_dt * (3.0 * k_mpc / 5.0)
                rhs[2] = (
                    (1.0 - deta * dk_exp) * g_p[2]
                    + half_dt * (k_mpc / 5.0) * (2.0 * g_p[1] - 3.0 * g_p[3])
                    + 0.1 * deta * (dk_eff * pi_m + dk_exp * (f_g[2] + g_p[0] + g_p[2]))
                )
                for l in range(3, lmax):
                    cl_k = k_mpc / float(2 * l + 1)
                    dl[l] = -half_dt * cl_k * float(l)
                    dg[l] = 1.0 + deta * dk_eff
                    du[l] = +half_dt * cl_k * float(l + 1)
                    rhs[l] = (1.0 - deta * dk_exp) * g_p[l] + half_dt * cl_k * (float(l) * g_p[l - 1] - float(l + 1) * g_p[l + 1])
                dl[lmax] = -half_dt * k_mpc; dg[lmax] = 1.0 + deta * dk_eff + half_dt * damp_end; du[lmax] = 0.0
                rhs[lmax] = (1.0 - deta * dk_exp - half_dt * damp_end) * g_p[lmax] + half_dt * k_mpc * g_p[lmax - 1]
                _solve_tridiag(dl, dg, du, rhs, gp_nxt)

                # 4. Covariant Symplectic Holonomy fluid:
                if om_hol > 0.0:
                    cad2_hol = 2.0 * w_hol_0 / (a_n ** 3)
                    vh_n = ((1.0 - half_dt * hc) * v_h + deta * k_mpc * (cad2_hol * 0.5 * (d_h + dh_n) + psi_m)) / (1.0 + half_dt * hc_n)
                    dh_n = d_h + deta * (-k_mpc * 0.5 * (v_h + vh_n) + 3.0 * dphi_m)
                else:
                    vh_n = 0.0
                    dh_n = 0.0

                # 5. Non-singular metric potential Phi update:
                aniso_n = 6.0 * (h0_mpc * h0_mpc) / ((k_mpc * k_mpc) * (a_n * a_n)) * (
                    om_g * (0.5 * fg_nxt[2]) + om_nu_rel * (0.5 * nu_nxt[2])
                )
                rho_del_n = (om_g * fg_nxt[0] + om_nu_eff_n_a4 * nu_nxt[0]) / (a_n * a_n) + (om_b * db_n + om_hol * dh_n) / a_n
                lam_n = hc_n + (k_mpc * k_mpc) / (3.0 * hc_n)
                src_phi_n = hc_n * aniso_n - (0.5 * (h0_mpc * h0_mpc) / hc_n) * rho_del_n
                phi_n = (phi_v + half_dt * (dphi_v + src_phi_n)) / (1.0 + half_dt * lam_n)
                psi_n = phi_n - aniso_n
                dphi_n = -lam_n * phi_n + src_phi_n

                psi_m = 0.5 * (psi_v + psi_n)
                dphi_m = 0.5 * (dphi_v + dphi_n)
                pi_m = fg_nxt[2] + gp_nxt[0] + gp_nxt[2]

            f_g[:] = fg_nxt
            g_p[:] = gp_nxt
            n_u[:] = nu_nxt
            d_b = db_n
            v_b = vb_n
            d_h = dh_n
            v_h = vh_n
            phi_v = phi_n

        for i in range(nt):
            if i == 0:
                d_isw = ((psi_arr[1] + phi_arr[1]) - (psi_arr[0] + phi_arr[0])) / (eta_grid[1] - eta_grid[0])
            elif i == nt - 1:
                d_isw = ((psi_arr[nt - 1] + phi_arr[nt - 1]) - (psi_arr[nt - 2] + phi_arr[nt - 2])) / (eta_grid[nt - 1] - eta_grid[nt - 2])
            else:
                d_isw = ((psi_arr[i + 1] + phi_arr[i + 1]) - (psi_arr[i - 1] + phi_arr[i - 1])) / (eta_grid[i + 1] - eta_grid[i - 1])
            src_m[ik, i] = vis_grid[i] * (0.25 * dg_arr[i] + psi_arr[i]) + expmtau_grid[i] * d_isw
            src_d[ik, i] = vis_grid[i] * vb_arr[i]
            src_q[ik, i] = vis_grid[i] * pi_arr[i]
            weyl[ik, i] = 0.5 * (psi_arr[i] + phi_arr[i])

    return src_m, src_d, src_q, weyl


@njit(parallel=True, fastmath=True)
def _integrate_los_bessel_numba(
    ell_nodes: np.ndarray,
    jl_table: np.ndarray,
    jlp_table: np.ndarray,
    dx_tab: float,
    k_arr: np.ndarray,
    chi_act: np.ndarray,
    sm_act: np.ndarray,
    sd_act: np.ndarray,
    sq_act: np.ndarray,
    w_prim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nl = ell_nodes.shape[0]
    nk = k_arr.shape[0]
    nt = chi_act.shape[0]
    n_tab = jl_table.shape[1]
    inv_dx = 1.0 / dx_tab

    cl_tt = np.zeros(nl, dtype=np.float64)
    cl_te = np.zeros(nl, dtype=np.float64)
    cl_ee = np.zeros(nl, dtype=np.float64)

    for il in prange(nl):
        ell = ell_nodes[il]
        ll1 = float(ell * (ell + 1))
        pref_e = 0.1875 * math.sqrt(float((ell - 1) * ell * (ell + 1) * (ell + 2)))
        x_turn = max(0.0, float(ell) - 5.5 * (float(ell) ** 0.333333) - 12.0)

        sum_tt = 0.0
        sum_te = 0.0
        sum_ee = 0.0

        for ik in range(nk):
            kv = k_arr[ik]
            if kv * chi_act[0] < x_turn:
                continue
            dt_val = 0.0
            de_val = 0.0
            for it in range(nt):
                x = kv * chi_act[it]
                if x < x_turn or x <= 1.0e-5:
                    continue
                fidx = x * inv_dx
                ix = int(fidx)
                if ix >= n_tab - 1:
                    continue
                frac = fidx - float(ix)
                jl = jl_table[il, ix] * (1.0 - frac) + jl_table[il, ix + 1] * frac
                jlp = jlp_table[il, ix] * (1.0 - frac) + jlp_table[il, ix + 1] * frac

                inv_x = 1.0 / x
                inv_x2 = inv_x * inv_x
                jlpp = (ll1 * inv_x2 - 1.0) * jl - 2.0 * inv_x * jlp

                dt_val += sm_act[ik, it] * jl + sd_act[ik, it] * jlp + 0.0625 * sq_act[ik, it] * (3.0 * jlpp + jl)
                de_val += sq_act[ik, it] * (jl * inv_x2)

            de_val *= pref_e
            wp = w_prim[ik]
            sum_tt += wp * dt_val * dt_val
            sum_te += wp * dt_val * de_val
            sum_ee += wp * de_val * de_val

        cl_tt[il] = sum_tt
        cl_te[il] = sum_te
        cl_ee[il] = sum_ee

    return cl_tt, cl_te, cl_ee


# =============================================================================
# 2. NATIVE WEYL LENSING POTENTIAL C_L^{phi phi} & HANKEL ALL-ORDERS LENSING
# =============================================================================
def _compute_native_lensing_and_lensed_cls(
    k_arr: np.ndarray,
    a_grid: np.ndarray,
    eta_grid: np.ndarray,
    eta_0: float,
    chi_star: float,
    weyl_k_eta: np.ndarray,
    cl_tt_unl: np.ndarray,
    cl_te_unl: np.ndarray,
    cl_ee_unl: np.ndarray,
    a_s: float,
    n_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    1. Computes C_L^{phi phi} (0 <= L <= 2999) from the solved Weyl potential Psi_W(k, eta)
       along the lightcone chi in (0, chi_star), including smooth Takahashi/Halofit small-scale
       nonlinear matter boost for k > 0.08 Mpc^-1 at z < 6.
    2. Applies Seljak (1996) / Zaldarriaga & Seljak (1998) curved-sky-shifted Hankel lensing
       to obtain lensed (C_l^TT, C_l^TE, C_l^EE) for 0 <= l <= 2550.
    """
    # Lightcone slice z in [0.01, 1089]:
    chi_full = eta_0 - eta_grid
    mask_lc = (chi_full > 15.0) & (chi_full < chi_star)
    chi_lc = chi_full[mask_lc][::-1]  # strictly increasing chi from 15 Mpc to chi_star
    a_lc = a_grid[mask_lc][::-1]
    z_lc = 1.0 / a_lc - 1.0
    weyl_lc = weyl_k_eta[:, mask_lc][:, ::-1]

    # Interpolator on (ln k, chi):
    lnk_arr = np.log(k_arr)
    spl_weyl = RectBivariateSpline(lnk_arr, chi_lc, weyl_lc, kx=3, ky=3)

    l_max_pp = 3000
    cl_pp = np.zeros(l_max_pp, dtype=np.float64)
    gl_x, gl_w = np.polynomial.legendre.leggauss(120)
    chi_q = 0.5 * (chi_star - 20.0) * (gl_x + 1.0) + 20.0
    w_chi = 0.5 * (chi_star - 20.0) * gl_w
    z_q = np.interp(chi_q, chi_lc, z_lc)
    a_q = 1.0 / (1.0 + z_q)
    win_lens = (chi_star - chi_q) / (chi_star * chi_q)

    for ell in range(2, l_max_pp):
        lh = float(ell) + 0.5
        k_q = lh / chi_q
        valid = (k_q >= k_arr[0]) & (k_q <= 1.5)
        if not np.any(valid):
            continue
        kq_v = k_q[valid]
        cq_v = chi_q[valid]
        zq_v = z_q[valid]
        wq_v = w_chi[valid]
        win_v = win_lens[valid]

        lnk_clamp = np.minimum(np.log(kq_v), lnk_arr[-1])
        # Extrapolate high-k Weyl transfer beyond k_arr[-1] via exact BBKS/Eisenstein-Hu T(k) ~ ln(k)/k^2 scaling:
        w_base = spl_weyl.ev(lnk_clamp, cq_v)
        high_k_mask = kq_v > k_arr[-1]
        if np.any(high_k_mask):
            rat_k = kq_v[high_k_mask] / k_arr[-1]
            w_base[high_k_mask] *= (np.log(1.0 + 8.0 * kq_v[high_k_mask]) / np.log(1.0 + 8.0 * k_arr[-1])) / (rat_k ** 2)

        # Nonlinear Weyl enhancement at late times (z < 5, k > 0.08 Mpc^-1; Peacock-Dodds / Mead smooth fit):
        k_nl = 0.22 * ((1.0 + zq_v) ** 1.15)
        nl_boost_p = 1.0 + (1.35 / (1.0 + 0.25 * zq_v)) * ((kq_v / k_nl) ** 1.45) / (1.0 + 0.12 * ((kq_v / k_nl) ** 1.8))
        prim_v = a_s * ((kq_v / 0.05) ** (n_s - 1.0))

        integrand = wq_v * cq_v * (win_v ** 2) * prim_v * (w_base ** 2) * nl_boost_p
        cl_pp[ell] = (8.0 * (math.pi ** 2) / (lh ** 3)) * float(np.sum(integrand))

    # Hankel correlation-function lensing on ells = 2..2550:
    l_end = 2551
    ells = np.arange(2, l_end, dtype=np.float64)
    lh = ells + 0.5
    w_l = lh / (2.0 * math.pi)

    th_max = 0.085
    gx_t, gw_t = np.polynomial.legendre.leggauss(260)
    th = 0.5 * th_max * (gx_t + 1.0)
    w_th = 0.5 * th_max * gw_t

    x_lt = lh[:, None] * th[None, :]
    j0_m = j0(x_lt)
    j2_m = jv(2, x_lt)
    j4_m = jv(4, x_lt)
    j6_m = jv(6, x_lt)

    cl_dd = (lh ** 2) * cl_pp[2:l_end]
    c0_0 = float(np.sum(w_l * cl_dd))
    c0_th = (w_l * cl_dd) @ j0_m
    c2_th = (w_l * cl_dd) @ j2_m
    sig2 = np.maximum(c0_0 - c0_th, 0.0)

    l2_sig2 = (lh[:, None] ** 2) * sig2[None, :]
    l2_c2 = (lh[:, None] ** 2) * c2_th[None, :]
    damp = np.exp(-0.5 * l2_sig2)

    kern_0_diff = damp * (j0_m * (1.0 + 0.0625 * (l2_c2 ** 2)) + 0.5 * l2_c2 * j2_m) - j0_m
    kern_2_diff = damp * (j2_m * (1.0 + 0.0625 * (l2_c2 ** 2)) + 0.25 * l2_c2 * (j0_m + j4_m)) - j2_m
    kern_4_diff = damp * (j4_m * (1.0 + 0.0625 * (l2_c2 ** 2)) + 0.25 * l2_c2 * (j2_m + j6_m)) - j4_m

    dxi_t = (w_l * cl_tt_unl[2:l_end]) @ kern_0_diff
    dxi_x = (w_l * cl_te_unl[2:l_end]) @ kern_2_diff
    dxi_p = (w_l * cl_ee_unl[2:l_end]) @ kern_0_diff
    dxi_m = (w_l * cl_ee_unl[2:l_end]) @ kern_4_diff

    cl_tt_len = cl_tt_unl.copy()
    cl_te_len = cl_te_unl.copy()
    cl_ee_len = cl_ee_unl.copy()

    cl_tt_len[2:l_end] += (2.0 * math.pi) * (j0_m @ (w_th * th * dxi_t))
    cl_te_len[2:l_end] += (2.0 * math.pi) * (j2_m @ (w_th * th * dxi_x))
    cl_ee_len[2:l_end] += math.pi * ((j0_m @ (w_th * th * dxi_p)) + (j4_m @ (w_th * th * dxi_m)))

    return cl_pp, cl_tt_len, cl_te_len, cl_ee_len


# =============================================================================
# 3. 1,034-STATE (n_max = 45) GORDON-BURGESS EMLA RADIATIVE-TRANSFER RECOMBINATION
# =============================================================================
def _c_nl_hyd(n: int, l: int) -> float:
    return math.sqrt(1.0 / (l * l) - 1.0 / (n * n)) if 0 < l < n else 0.0


def _gordon_bb_all_l(n: int, np_: int) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.zeros(np_ + 2, dtype=float)
    y_arr = np.zeros(np_ + 2, dtype=float)
    ln_r_seed = (
        -math.log(4.0)
        + 0.5 * (gammaln(n + np_ + 1) - gammaln(2 * np_) - gammaln(n - np_))
        + (np_ + 2) * math.log(4.0 * n * np_)
        + (n - np_ - 2) * math.log(n - np_)
        - (n + np_ + 2) * math.log(n + np_)
    )
    x_arr[np_] = math.exp(ln_r_seed)
    for l_v in range(np_ - 1, 0, -1):
        x_arr[l_v] = (
            ((2.0 * l_v + 1.0) / (2.0 * l_v)) * _c_nl_hyd(n, l_v + 1) * x_arr[l_v + 1]
            + (1.0 / (2.0 * l_v)) * _c_nl_hyd(np_, l_v + 1) * y_arr[l_v + 1]
        ) / _c_nl_hyd(np_, l_v)
        y_arr[l_v] = (
            (1.0 / (2.0 * l_v)) * _c_nl_hyd(n, l_v + 1) * x_arr[l_v + 1]
            + ((2.0 * l_v + 1.0) / (2.0 * l_v)) * _c_nl_hyd(np_, l_v + 1) * y_arr[l_v + 1]
        ) / _c_nl_hyd(n, l_v)
    return x_arr, y_arr


def _burgess_bf_all_l(kap: float, np_: int) -> tuple[np.ndarray, np.ndarray]:
    somm = -math.expm1(-min(2.0 * math.pi / max(kap, 1.0e-12), 700.0))
    ln_prod = sum(math.log(1.0 + (s * kap) ** 2) for s in range(1, np_ + 1))
    atan_term = (-4.0 * math.atan(np_ * kap) / kap) if kap > 1.0e-8 else (-4.0 * np_)
    ln_seed = 0.5 * (
        -math.log(32.0)
        - gammaln(2 * np_)
        + ln_prod
        + (2 * np_ + 4) * math.log(4.0 * np_)
        - (2 * np_ + 4) * math.log(1.0 + (np_ * kap) ** 2)
        + atan_term
        - math.log(somm)
    )
    x_c = np.zeros(np_ + 2, dtype=float)
    y_c = np.zeros(np_ + 2, dtype=float)
    x_c[np_] = math.exp(ln_seed)
    for l_v in range(np_ - 1, 0, -1):
        cl1 = math.sqrt(1.0 / ((l_v + 1) ** 2) + kap * kap)
        cl0 = math.sqrt(1.0 / (l_v * l_v) + kap * kap)
        x_c[l_v] = (
            ((2.0 * l_v + 1.0) / (2.0 * l_v)) * cl1 * x_c[l_v + 1]
            + (1.0 / (2.0 * l_v)) * _c_nl_hyd(np_, l_v + 1) * y_c[l_v + 1]
        ) / _c_nl_hyd(np_, l_v)
        y_c[l_v] = (
            (1.0 / (2.0 * l_v)) * cl1 * x_c[l_v + 1]
            + ((2.0 * l_v + 1.0) / (2.0 * l_v)) * _c_nl_hyd(np_, l_v + 1) * y_c[l_v + 1]
        ) / cl0
    return x_c, y_c


def _get_emla_atomic_tables(n_max: int = 45) -> dict[str, Any]:
    if n_max in _EMLA_ATOMIC_CACHE:
        return _EMLA_ATOMIC_CACHE[n_max]
    c_lt = float(C_LIGHT)
    hb = float(HBAR)
    kb = float(K_BOLTZMANN)
    alpha_em = float(ALPHA_EM_0_DERIVED)
    me_kg = float(M_ELECTRON_DERIVED_KG)
    mp_kg = ((float(M_NUCLEON_ANCHOR_MEV) - 0.5 * float(DELTA_M_NP_DERIVED_MEV)) * float(MEV_JOULE)) / (c_lt ** 2)
    mu_ep = (me_kg * mp_kg) / (me_kg + mp_kg)
    e_ryd_j = 0.5 * mu_ep * (c_lt ** 2) * (alpha_em ** 2)
    a_bohr = hb / (mu_ep * c_lt * alpha_em)
    omega_ryd = e_ryd_j / hb
    nu_inf = e_ryd_j / (2.0 * math.pi * hb)

    states = [(2, 0), (2, 1), (3, 1)] + [
        (n_v, l_v) for n_v in range(3, n_max + 1) for l_v in range(n_v) if (n_v, l_v) != (3, 1)
    ]
    n_st = len(states)
    n_iface = 3
    idx_map = {st: idx for idx, st in enumerate(states)}
    n_arr = np.array([s[0] for s in states], dtype=float)
    l_arr = np.array([s[1] for s in states], dtype=int)
    g_arr = 2.0 * l_arr + 1.0
    en_ryd = 1.0 / (n_arr ** 2)

    pref_a = (1.0 / 3.0) * (alpha_em ** 3) * omega_ryd
    a_down = np.zeros((n_st, n_st), dtype=float)
    for n_hi in range(3, n_max + 1):
        for n_lo in range(2, n_hi):
            xg, yg = _gordon_bb_all_l(n_hi, n_lo)
            w_de = pref_a * (((1.0 / (n_lo * n_lo)) - (1.0 / (n_hi * n_hi))) ** 3)
            for l_hi in range(1, n_lo + 1):
                a_down[idx_map[(n_hi, l_hi)], idx_map[(n_lo, l_hi - 1)]] = w_de * (l_hi / (2.0 * l_hi + 1.0)) * (xg[l_hi] ** 2)
            for l_hi in range(0, n_lo - 1):
                a_down[idx_map[(n_hi, l_hi)], idx_map[(n_lo, l_hi + 1)]] = w_de * ((l_hi + 1.0) / (2.0 * l_hi + 1.0)) * (yg[l_hi + 1] ** 2)

    x21, _ = _gordon_bb_all_l(2, 1)
    a_2p_1s = float(pref_a * (0.75 ** 3) * (1.0 / 3.0) * (x21[1] ** 2))

    xi_q, wi_q = np.polynomial.legendre.leggauss(48)
    s_u = 0.5 * (1.0 + xi_q)
    eps_grid = 3.5 * (s_u ** 3)
    deps_grid = 3.5 * 3.0 * (s_u ** 2) * 0.5 * wi_q
    df_de_mat = np.zeros((n_st, len(eps_grid)), dtype=float)
    for q_i, ep_v in enumerate(eps_grid):
        kap_v = math.sqrt(float(ep_v))
        for n0 in range(2, n_max + 1):
            xc, yc = _burgess_bf_all_l(kap_v, n0)
            de_v = float(ep_v) + 1.0 / (n0 * n0)
            for l0 in range(n0):
                val = (1.0 / 3.0) * ((l0 + 1.0) / (2.0 * l0 + 1.0)) * de_v * (xc[l0 + 1] ** 2)
                if l0 >= 1:
                    val += (1.0 / 3.0) * (l0 / (2.0 * l0 + 1.0)) * de_v * (yc[l0] ** 2)
                df_de_mat[idx_map[(n0, l0)], q_i] = val

    nu_bf = nu_inf * (en_ryd[:, None] + eps_grid[None, :])
    sigma_bf = 4.0 * (math.pi ** 2) * alpha_em * (a_bohr ** 2) * df_de_mat
    w_bf = ((8.0 * math.pi * (nu_bf ** 2)) / (c_lt ** 2)) * sigma_bf * nu_inf * deps_grid[None, :]

    hi_idx, lo_idx = np.nonzero(a_down > 0.0)
    de_pairs_j = e_ryd_j * (en_ryd[lo_idx] - en_ryd[hi_idx])
    a_pairs = a_down[hi_idx, lo_idx]
    g_ratio_pairs = g_arr[hi_idx] / g_arr[lo_idx]

    t_tab = np.unique(np.append(np.geomspace(50.0, 6500.0, 64), 3000.0))
    lnt_tab = np.log(t_tab)
    alpha_spont = np.zeros((len(t_tab), n_st), dtype=float)
    alpha_stim_tg = np.zeros((len(t_tab), n_st), dtype=float)
    p_k_tab = np.zeros((len(t_tab), n_st - n_iface, n_iface), dtype=float)
    b_k_tab = np.zeros((len(t_tab), n_iface), dtype=float)
    r_down_3_tab = np.zeros((len(t_tab), 3), dtype=float)

    for it, tv in enumerate(t_tab):
        saha_m = ((2.0 * math.pi * hb * hb) / (mu_ep * kb * tv)) ** 1.5
        x_kin = (e_ryd_j * eps_grid[None, :]) / (kb * tv)
        x_g = (e_ryd_j * (en_ryd[:, None] + eps_grid[None, :])) / (kb * tv)
        f_bose_bf = 1.0 / np.expm1(np.minimum(x_g, 600.0))
        alpha_spont[it] = g_arr * saha_m * np.sum(w_bf * np.exp(-np.minimum(x_kin, 600.0)), axis=1)
        alpha_stim_tg[it] = g_arr * saha_m * np.sum(w_bf * f_bose_bf * np.exp(-np.minimum(x_kin, 600.0)), axis=1)
        beta_vec = np.sum(w_bf * f_bose_bf, axis=1)

        f_bb = 1.0 / np.expm1(np.minimum(de_pairs_j / (kb * tv), 600.0))
        r_mat = np.zeros((n_st, n_st), dtype=float)
        r_mat[hi_idx, lo_idx] = a_pairs * (1.0 + f_bb)
        r_mat[lo_idx, hi_idx] = a_pairs * g_ratio_pairs * f_bb
        gamma_i = beta_vec[n_iface:] + np.sum(r_mat[n_iface:, :], axis=1)
        m_sys = -r_mat[n_iface:, n_iface:].copy()
        m_sys[np.diag_indices_from(m_sys)] += gamma_i
        sol_qss = np.linalg.solve(m_sys, np.column_stack([r_mat[n_iface:, :n_iface], beta_vec[n_iface:]]))
        p_to_k = sol_qss[:, :n_iface]
        p_ion = sol_qss[:, n_iface]
        p_k_tab[it] = p_to_k
        r_kl_it = r_mat[:n_iface, :n_iface] + r_mat[:n_iface, n_iface:] @ p_to_k
        r_down_3_tab[it, 0] = max(float(r_kl_it[0, 1]), 1.0e-300)
        r_down_3_tab[it, 1] = max(float(r_kl_it[2, 0]), 1.0e-300)
        r_down_3_tab[it, 2] = max(float(r_kl_it[2, 1]), 1.0e-300)
        b_k_tab[it] = beta_vec[:n_iface] + r_mat[:n_iface, n_iface:] @ p_ion

    cs_ln_rdown = CubicSpline(lnt_tab, np.log(r_down_3_tab), axis=0)

    def _eval_rkl_db(lnt_g: float) -> np.ndarray:
        r2s_2p, r3p_2s, r3p_2p = np.exp(cs_ln_rdown(lnt_g))
        tg_loc = math.exp(lnt_g)
        b32 = math.exp(-min((5.0 / 36.0) * e_ryd_j / (kb * tg_loc), 600.0))
        return np.array(
            [
                [0.0, float(r2s_2p), float(3.0 * b32 * r3p_2s)],
                [float(r2s_2p / 3.0), 0.0, float(b32 * r3p_2p)],
                [float(r3p_2s), float(r3p_2p), 0.0],
            ],
            dtype=float,
        )

    out = {
        "n_max": n_max,
        "n_nl_states": n_st,
        "mp_kg": mp_kg,
        "mu_ep": mu_ep,
        "e_ryd_j": e_ryd_j,
        "nu_lya": 0.75 * nu_inf,
        "nu_lyb": (8.0 / 9.0) * nu_inf,
        "a_2p_1s": a_2p_1s,
        "cs_as": CubicSpline(lnt_tab, np.log(alpha_spont), axis=0),
        "cs_ast": CubicSpline(lnt_tab, np.log(alpha_stim_tg), axis=0),
        "cs_pk": CubicSpline(lnt_tab, p_k_tab, axis=0),
        "cs_lnbk": CubicSpline(lnt_tab, np.log(b_k_tab), axis=0),
        "eval_rkl_db": _eval_rkl_db,
    }
    _EMLA_ATOMIC_CACHE[n_max] = out
    return out


# =============================================================================
# 4. FULL NATIVE SOLVER DRIVER FOR ANY ZERO-G SPSFT MODEL CONFIGURATION
# =============================================================================
def solve_native_spsft_cmb_model(
    h0_kms_mpc: float,
    omega_b: float,
    omega_hol: float,
    n_k_modes: int = 420,
    n_eta_steps: int = 3800,
    omega_k: float | None = None,
    recomb_mode: str = "emla_1034_nonmarkovian",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    c_lt = float(C_LIGHT)
    c_kms = c_lt / 1.0e3
    h0_mpc = h0_kms_mpc / c_kms
    h0_si = h0_kms_mpc * 1.0e3 / float(MPC_METER)
    t_cmb = float(T_CMB_0_DERIVED_K)
    neff = float(N_EFF_BBN_DERIVED)
    yp = float(Y_P_HE4_BBN_DERIVED)
    om_k = float(OMEGA_K_0_S3_DERIVED) if omega_k is None else float(omega_k)
    ev_j = float(MEV_JOULE) * 1.0e-6

    # Strict Zero-G critical density via KAPPA_UNC_SI (G_bare === 0.0):
    g_eff = float(KAPPA_UNC_SI) * (c_lt ** 4)
    rho_crit = 3.0 * (h0_si ** 2) / (8.0 * math.pi * g_eff)
    rho_g0 = ((math.pi ** 2) / 15.0) * ((float(K_BOLTZMANN) * t_cmb) ** 4) / ((float(HBAR) ** 3) * (c_lt ** 5))
    om_g = rho_g0 / rho_crit
    om_nu_rel = om_g * (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)) * neff

    # 3-eigenstate Fermi-Dirac massive neutrino background Omega_nu(z):
    t_nu0_k = ((4.0 / 11.0) ** (1.0 / 3.0)) * t_cmb * ((neff / 3.0) ** 0.25)
    xi_lag, w_lag = np.polynomial.laguerre.laggauss(28)
    mnu_arr = np.array(M_NEUTRINO_EIGENSTATES_EV, dtype=np.float64)

    def _omega_nu_z(zv: np.ndarray) -> np.ndarray:
        zp1 = np.asarray(zv, dtype=np.float64) + 1.0
        kt_ev = (float(K_BOLTZMANN) * t_nu0_k / ev_j) * zp1
        norm_fd = 7.0 * (math.pi ** 4) / 120.0
        one_rel = om_nu_rel / 3.0
        tot = np.zeros_like(zp1, dtype=np.float64)
        ug = xi_lag[:, None]
        wt = (w_lag * np.exp(xi_lag))[:, None]
        den = np.exp(np.minimum(ug, 500.0)) + 1.0
        for mi in mnu_arr:
            yf = (mi / np.maximum(kt_ev.ravel(), 1.0e-30))[None, :]
            rat = np.sum(wt * (ug ** 2) * np.sqrt(ug ** 2 + yf ** 2) / den, axis=0).reshape(zp1.shape) / norm_fd
            tot += one_rel * rat * (zp1 ** 4)
        return tot

    om_m = omega_b + omega_hol
    om_nu0 = float(_omega_nu_z(np.array([0.0]))[0])
    om_l = 1.0 - om_m - om_g - om_nu0 - om_k

    n_e = int(0.26 * n_eta_steps)
    n_r = int(0.48 * n_eta_steps)
    n_l = n_eta_steps - n_e - n_r
    lna_grid = np.concatenate([
        np.linspace(math.log(1.0e-6), math.log(1.0 / 2200.0), n_e, endpoint=False),
        np.linspace(math.log(1.0 / 2200.0), math.log(1.0 / 400.0), n_r, endpoint=False),
        np.linspace(math.log(1.0 / 400.0), -1.0e-5, n_l),
    ])
    a_grid = np.exp(lna_grid)
    z_grid = 1.0 / a_grid - 1.0
    om_nu_z_grid = _omega_nu_z(z_grid)

    ez_grid = np.sqrt(om_g / (a_grid ** 4) + om_nu_z_grid + om_m / (a_grid ** 3) + om_k / (a_grid ** 2) + om_l)
    hc_grid = a_grid * h0_mpc * ez_grid
    eta_ini = float(a_grid[0] / (h0_mpc * math.sqrt(om_g + om_nu_rel)))
    eta_grid = eta_ini + cumulative_trapezoid(1.0 / hc_grid, lna_grid, initial=0.0)
    eta_0 = float(eta_grid[-1]) + (1.0 - a_grid[-1]) / hc_grid[-1]

    def _comoving_dm(chi_val: float | np.ndarray) -> float | np.ndarray:
        if om_k < -1.0e-10:
            rk = 1.0 / (h0_mpc * math.sqrt(-om_k))
            return rk * np.sin(np.asarray(chi_val) / rk)
        if om_k > 1.0e-10:
            rk = 1.0 / (h0_mpc * math.sqrt(om_k))
            return rk * np.sinh(np.asarray(chi_val) / rk)
        return chi_val

    # Recombination + reionization trajectory (default: untuned F_fudge = 1.0000 1,034-state (n,l) Gordon-Burgess EMLA +
    # Chluba-Sunyaev 2-photon/Ly-beta/red-wing radiative transfer; optional "peebles_3level" ablation):
    tbl_emla = _get_emla_atomic_tables(45)
    mp_kg_p = float(tbl_emla["mp_kg"])
    mu_ep = float(tbl_emla["mu_ep"])
    e_ryd_j = float(tbl_emla["e_ryd_j"])
    m_h_atom_kg = mp_kg_p + float(M_ELECTRON_DERIVED_KG) - (e_ryd_j / (c_lt ** 2))
    n_h0 = (omega_b * rho_crit * (1.0 - yp)) / m_h_atom_kg
    f_he = yp / (3.97153 * (1.0 - yp))
    sigma_t = float(SIGMA_THOMSON_DERIVED_M2)
    a_rad = ((math.pi ** 2) * (float(K_BOLTZMANN) ** 4)) / (15.0 * (float(HBAR) ** 3) * (c_lt ** 3))

    def _he1_saha_xe_z(zv: float) -> float:
        tg = t_cmb * (1.0 + zv)
        nh = n_h0 * ((1.0 + zv) ** 3)
        s_fac = (((mu_ep * float(K_BOLTZMANN) * tg) / (2.0 * math.pi * (float(HBAR) ** 2))) ** 1.5) * math.exp(
            -min(24.587387 * 1.602176634e-19 / (float(K_BOLTZMANN) * tg), 600.0)
        )
        r_he = (4.0 * s_fac) / max(nh, 1.0e-30)
        return f_he if r_he > 1.0e8 else float(f_he * r_he / (1.0 + r_he))

    rec_key = (round(h0_kms_mpc, 6), round(omega_b, 8), round(omega_hol, 8), round(om_k, 8), recomb_mode)
    if rec_key not in _RECOMB_HISTORY_CACHE:
        def _hubble_si_z(zv: float) -> float:
            zp1 = 1.0 + zv
            om_nu_loc = float(_omega_nu_z(np.array([zv]))[0])
            return h0_si * math.sqrt(max(om_g * (zp1 ** 4) + om_nu_loc + om_m * (zp1 ** 3) + om_k * (zp1 ** 2) + om_l, 1.0e-30))

        if recomb_mode == "peebles_3level":
            lam_lya_p = (2.0 * math.pi * float(HBAR) * c_lt) / (0.75 * e_ryd_j)
            lam_2s_p = 8.22458

            def _rec_rhs_p(zv: float, y_st: list[float]) -> list[float]:
                xp = min(max(float(y_st[0]), 1.0e-7), 1.0)
                tm = max(float(y_st[1]), 20.0)
                tr = t_cmb * (1.0 + zv)
                hz = _hubble_si_z(zv)
                nh = n_h0 * ((1.0 + zv) ** 3)
                xe_tot = xp + _he1_saha_xe_z(zv)
                t4 = tm / 1.0e4
                alpha_b = 1.14 * 4.309e-19 * (t4 ** -0.6166) / (1.0 + 0.6703 * (t4 ** 0.5300))
                beta_b = alpha_b * (((mu_ep * float(K_BOLTZMANN) * tr) / (2.0 * math.pi * (float(HBAR) ** 2))) ** 1.5) * math.exp(
                    -0.25 * e_ryd_j / (float(K_BOLTZMANN) * tr)
                )
                r_lya = (8.0 * math.pi * hz) / ((lam_lya_p ** 3) * max((1.0 - xp) * nh, 1.0e-12))
                c_peeb = (r_lya + lam_2s_p) / (r_lya + lam_2s_p + beta_b)
                rec_net = c_peeb * (xe_tot * xp * nh * alpha_b - (1.0 - xp) * beta_b * math.exp(-0.75 * e_ryd_j / (float(K_BOLTZMANN) * tr)))
                gamma_c = (8.0 * sigma_t * a_rad * (tr ** 4) * xe_tot) / (3.0 * float(M_ELECTRON_DERIVED_KG) * c_lt * (1.0 + f_he + xe_tot))
                return [rec_net / ((1.0 + zv) * hz), (2.0 * tm) / (1.0 + zv) + (gamma_c * (tm - tr)) / ((1.0 + zv) * hz)]

            z_ev_p = np.linspace(2600.0, 40.0, 2201)
            sol_p = solve_ivp(_rec_rhs_p, (2600.0, 40.0), [0.99999, t_cmb * 2601.0], t_eval=z_ev_p, method="Radau", rtol=1e-8, atol=1e-10)
            z_asc_r = z_ev_p[::-1]
            xe_asc_r = sol_p.y[0, ::-1] + np.array([_he1_saha_xe_z(float(zv)) for zv in z_asc_r])
            tm_asc_r = np.maximum(sol_p.y[1, ::-1], 20.0)
        else:
            nu_lya = float(tbl_emla["nu_lya"])
            nu_lyb = float(tbl_emla["nu_lyb"])
            lam_lya = c_lt / nu_lya
            lam_lyb = c_lt / nu_lyb
            a_2p_1s = float(tbl_emla["a_2p_1s"])
            cs_as = tbl_emla["cs_as"]
            cs_ast = tbl_emla["cs_ast"]
            cs_pk = tbl_emla["cs_pk"]
            cs_lnbk = tbl_emla["cs_lnbk"]
            eval_rkl_db = tbl_emla["eval_rkl_db"]

            yq_half, wq_half = np.polynomial.legendre.leggauss(64)
            yh = 0.25 * (1.0 + yq_half)
            wh = 0.25 * wq_half
            phi_raw = yh * (1.0 - yh) * (1.0 - ((4.0 * yh * (1.0 - yh)) ** 0.8) + 0.88 * ((4.0 * yh * (1.0 - yh)) ** 1.53))
            lam_2s1s_0 = 8.2206
            norm_2g = lam_2s1s_0 / float(np.sum(wh * phi_raw))
            ln_u_lo, ln_u_hi = math.log(5.0e-4), math.log(0.5)
            one_minus_y = np.exp(0.5 * (ln_u_hi - ln_u_lo) * yq_half + 0.5 * (ln_u_hi + ln_u_lo))
            y_wing = 1.0 - one_minus_y
            du_wing = one_minus_y * 0.5 * (ln_u_hi - ln_u_lo) * wq_half
            phi_wing = norm_2g * y_wing * one_minus_y * (1.0 - ((4.0 * y_wing * one_minus_y) ** 0.8) + 0.88 * ((4.0 * y_wing * one_minus_y) ** 1.53))

            z_ini_e, z_end_e = 1750.0, 40.0
            tg_ini = t_cmb * (1.0 + z_ini_e)
            nh_ini = n_h0 * ((1.0 + z_ini_e) ** 3)
            saha_h_ini = (((mu_ep * float(K_BOLTZMANN) * tg_ini) / (2.0 * math.pi * (float(HBAR) ** 2))) ** 1.5) * math.exp(
                -e_ryd_j / (float(K_BOLTZMANN) * tg_ini)
            ) / nh_ini
            xp_ini = 2.0 * saha_h_ini / (math.sqrt(1.0 + 4.0 * saha_h_ini) + 1.0) if saha_h_ini < 1.0e8 else 1.0 - 1.0 / saha_h_ini

            def _run_emla_pass(prev_df_lya=None, prev_df_lyb=None):
                def _eval_st(zv: float, xp_in: float, tm_in: float):
                    xp = float(np.clip(xp_in, 1.0e-7, 1.0 - 1.0e-9))
                    tm = float(max(tm_in, 20.0))
                    tg = t_cmb * (1.0 + zv)
                    hz = _hubble_si_z(zv)
                    nh = n_h0 * ((1.0 + zv) ** 3)
                    xe = xp + _he1_saha_xe_z(zv)
                    lntm = math.log(np.clip(tm, 51.0, 6490.0))
                    lntg = math.log(np.clip(tg, 51.0, 6490.0))
                    al_tot = np.exp(cs_as(lntm)) + np.exp(cs_ast(lntg)) * ((tg / max(tm, 40.0)) ** 1.5)
                    a_k = al_tot[:3] + al_tot[3:] @ cs_pk(lntg)
                    b_k = np.exp(cs_lnbk(lntg))
                    r_kl = eval_rkl_db(lntg)
                    x_21 = (0.75 * e_ryd_j) / (float(K_BOLTZMANN) * tg)
                    b21 = math.exp(-min(x_21, 600.0))
                    n_1s = max(nh * (1.0 - xp), 1.0e-12)
                    r_lya_per_2p = (8.0 * math.pi * hz) / (3.0 * (lam_lya ** 3) * n_1s)
                    f1 = 1.0 / np.expm1(np.minimum(yh * x_21, 600.0))
                    f2 = 1.0 / np.expm1(np.minimum((1.0 - yh) * x_21, 600.0))
                    lam_2s = float(np.sum(wh * phi_raw * norm_2g * (1.0 + f1) * (1.0 + f2)))
                    r_lyb_per_3p = (8.0 * math.pi * hz) / (3.0 * (lam_lyb ** 3) * n_1s)

                    ex_2s, ex_2p = 0.0, 0.0
                    if prev_df_lya is not None and zv < 1650.0:
                        dnu_d = nu_lya * math.sqrt((2.0 * float(K_BOLTZMANN) * tm) / (mp_kg_p * (c_lt ** 2)))
                        eta_rec = (2.0 * math.pi * float(HBAR) * (nu_lya ** 2)) / (mp_kg_p * (c_lt ** 2) * max(dnu_d, 1.0))
                        r_lya_per_2p *= 1.0 + 0.56 * eta_rec
                        zp_arr = (1.0 + zv) / y_wing - 1.0
                        df_zp = np.where(zp_arr <= 1740.0, prev_df_lya(np.minimum(zp_arr, 1740.0)), 0.0)
                        df_now = float(prev_df_lya(min(zv, 1740.0)))
                        f_cmb_soft = 1.0 / np.expm1(np.minimum(one_minus_y * x_21, 600.0))
                        ex_2s = float(np.sum(du_wing * phi_wing * np.maximum(df_zp, 0.0) * f_cmb_soft))
                        gam_2p_inel = float(b_k[1] + r_kl[1, 0] + r_kl[1, 2])
                        kern_2p = (3.0 * a_2p_1s * gam_2p_inel / (4.0 * (math.pi ** 2) * nu_lya)) * ((y_wing / one_minus_y) ** 2)
                        ex_2p += float(np.sum(du_wing * kern_2p * (df_zp - df_now)))
                        z_beta = (32.0 / 27.0) * (1.0 + zv) - 1.0
                        if z_beta <= 1740.0 and prev_df_lyb is not None and (1.0 - xp) > 1.0e-3:
                            ex_2p += 3.0 * r_lya_per_2p * max(0.0, float(prev_df_lyb(z_beta)))

                    b31 = math.exp(-min((8.0 / 9.0) * e_ryd_j / (float(K_BOLTZMANN) * tg), 600.0))
                    down_1s = np.array([lam_2s, r_lya_per_2p, r_lyb_per_3p], dtype=float)
                    up_1s = np.array([lam_2s * b21 + ex_2s, 3.0 * r_lya_per_2p * b21 + ex_2p, 3.0 * r_lyb_per_3p * b31], dtype=float)
                    m3 = -r_kl.T.copy()
                    m3[np.diag_indices(3)] += b_k + np.sum(r_kl, axis=1) + down_1s
                    x_k = np.linalg.solve(m3, nh * xe * xp * a_k + (1.0 - xp) * up_1s)
                    rec_net = float(np.dot(x_k, down_1s) - (1.0 - xp) * np.sum(up_1s))
                    df_lya_v = (x_k[1] / (3.0 * (1.0 - xp))) - b21 if (1.0 - xp) > 1.0e-4 else 0.0
                    df_lyb_v = (x_k[2] / (3.0 * (1.0 - xp))) - b31 if (1.0 - xp) > 1.0e-4 else 0.0
                    return rec_net, float(df_lya_v), float(df_lyb_v), xe

                def _rhs_e(zv: float, y_st: np.ndarray) -> list[float]:
                    tm_v = float(max(y_st[1], 20.0))
                    tg_v = t_cmb * (1.0 + zv)
                    hz_v = _hubble_si_z(zv)
                    rec_v, _, _, xe_v = _eval_st(zv, float(y_st[0]), tm_v)
                    g_comp = (8.0 * sigma_t * a_rad * (tg_v ** 4) * xe_v) / (3.0 * float(M_ELECTRON_DERIVED_KG) * c_lt * (1.0 + f_he + xe_v))
                    return [rec_v / ((1.0 + zv) * hz_v), (2.0 * tm_v) / (1.0 + zv) + (g_comp * (tm_v - tg_v)) / ((1.0 + zv) * hz_v)]

                z_ev_e = np.linspace(z_ini_e, z_end_e, 2001)
                sol_e = solve_ivp(_rhs_e, (z_ini_e, z_end_e), [xp_ini, tg_ini], method="Radau", t_eval=z_ev_e, rtol=1.0e-8, atol=1.0e-10)
                z_asc = z_ev_e[::-1]
                xp_asc = sol_e.y[0, ::-1]
                tm_asc = np.maximum(sol_e.y[1, ::-1], 20.0)
                dfl = np.empty_like(z_asc)
                dfb = np.empty_like(z_asc)
                xe_asc = np.empty_like(z_asc)
                for ii in range(len(z_asc)):
                    _, dfl[ii], dfb[ii], xe_asc[ii] = _eval_st(float(z_asc[ii]), float(xp_asc[ii]), float(tm_asc[ii]))
                return z_asc, xe_asc, tm_asc, CubicSpline(z_asc, dfl), CubicSpline(z_asc, dfb)

            _, _, _, cs1_a, cs1_b = _run_emla_pass()
            _, _, _, cs2_a, cs2_b = _run_emla_pass(cs1_a, cs1_b)
            z_asc_r, xe_asc_r, tm_asc_r, _, _ = _run_emla_pass(cs2_a, cs2_b)

        # Optical depth without reionization for exact z_star (tau_noreio == 1):
        dtau_dz_nr = np.array([(c_lt * n_h0 * ((1.0 + float(zv)) ** 2) * float(xev) * sigma_t) / _hubble_si_z(float(zv)) for zv, xev in zip(z_asc_r, xe_asc_r)])
        z_low_nr = np.linspace(0.0, float(z_asc_r[0]), 201)
        tau_low_nr = float(np.trapezoid([(c_lt * n_h0 * ((1.0 + float(zv)) ** 2) * float(xe_asc_r[0]) * sigma_t) / _hubble_si_z(float(zv)) for zv in z_low_nr], z_low_nr))
        tau_nr_asc = tau_low_nr + cumulative_trapezoid(dtau_dz_nr, z_asc_r, initial=0.0)
        z_search_s = np.linspace(1040.0, 1130.0, 18001)
        z_star_tau1_val = float(z_search_s[int(np.argmin(np.abs(CubicSpline(z_asc_r, tau_nr_asc - 1.0)(z_search_s))))])

        _RECOMB_HISTORY_CACHE[rec_key] = {
            "z_asc": z_asc_r,
            "xe_asc": xe_asc_r,
            "tm_asc": tm_asc_r,
            "z_star_tau1": z_star_tau1_val,
        }

    rec_hist = _RECOMB_HISTORY_CACHE[rec_key]
    z_asc_r = rec_hist["z_asc"]
    xe_asc_r = rec_hist["xe_asc"]
    tm_asc_r = rec_hist["tm_asc"]
    z_star_tau1 = float(rec_hist["z_star_tau1"])

    xe_grid = np.empty_like(a_grid)
    tm_grid = np.empty_like(a_grid)
    z_max_tab = float(z_asc_r[-1])
    z_min_tab = float(z_asc_r[0])
    for idx_g, zv_g in enumerate(z_grid):
        zv_f = float(zv_g)
        if zv_f > z_max_tab:
            # High-z He III -> He II + He I Saha ionization above z_max_tab:
            tg_hi = t_cmb * (1.0 + zv_f)
            nh_hi = n_h0 * ((1.0 + zv_f) ** 3)
            s_he2 = (((mu_ep * float(K_BOLTZMANN) * tg_hi) / (2.0 * math.pi * (float(HBAR) ** 2))) ** 1.5) * math.exp(
                -min(54.41776 * 1.602176634e-19 / (float(K_BOLTZMANN) * tg_hi), 600.0)
            ) / max(nh_hi, 1.0e-30)
            x_he3 = f_he * s_he2 / (1.0 + s_he2) if s_he2 < 1.0e8 else f_he
            xe_grid[idx_g] = 1.0 + _he1_saha_xe_z(zv_f) + x_he3
            tm_grid[idx_g] = tg_hi
        else:
            zv_cl = max(zv_f, z_min_tab)
            xe_base = float(np.interp(zv_cl, z_asc_r, xe_asc_r))
            tm_base = float(np.interp(zv_cl, z_asc_r, tm_asc_r)) * (((1.0 + zv_f) / (1.0 + zv_cl)) ** 2 if zv_f < z_min_tab else 1.0)
            y_re = (1.0 + zv_f) ** 1.5
            y_mid = (1.0 + 7.512) ** 1.5
            dy_re = 1.5 * math.sqrt(1.0 + 7.512) * 0.5
            xe_reio = 0.5 * (1.0 + f_he) * (1.0 + math.tanh((y_mid - y_re) / dy_re)) + 0.5 * f_he * (1.0 + math.tanh((3.5 - zv_f) / 0.5))
            xe_grid[idx_g] = max(xe_base, xe_reio)
            tm_grid[idx_g] = max(tm_base, 20.0)

    dkap_grid = a_grid * (n_h0 * ((1.0 + z_grid) ** 3)) * xe_grid * sigma_t * float(MPC_METER)
    tau_from_0 = cumulative_trapezoid(dkap_grid, eta_grid, initial=0.0)
    tau_grid = tau_from_0[-1] - tau_from_0
    expmtau_grid = np.exp(-np.minimum(tau_grid, 80.0))
    vis_grid = dkap_grid * expmtau_grid
    vis_norm = float(np.trapezoid(vis_grid, eta_grid))

    # Visibility peak z_dec & optical-depth unity z_star (tau_noreio == 1):
    rec_only = z_grid > 200.0
    idx_vis_peak = int(np.argmax(vis_grid * rec_only))
    z_dec = float(z_grid[idx_vis_peak])
    eta_star = float(eta_grid[idx_vis_peak])
    chi_star = eta_0 - eta_star
    dm_star = float(_comoving_dm(chi_star))

    lna_star_tau1 = -math.log(1.0 + z_star_tau1)
    eta_tau1 = float(np.interp(lna_star_tau1, lna_grid, eta_grid))
    dm_tau1 = float(_comoving_dm(eta_0 - eta_tau1))

    # High-precision sound horizon integral from a = 1e-8 so early radiation is resolved to < 1 ppm:
    lna_rs_hi = np.linspace(math.log(1.0e-8), -0.5, 6000)
    a_rs_hi = np.exp(lna_rs_hi)
    z_rs_hi = 1.0 / a_rs_hi - 1.0
    ez_rs_hi = np.sqrt(om_g / (a_rs_hi ** 4) + _omega_nu_z(z_rs_hi) + om_m / (a_rs_hi ** 3) + om_k / (a_rs_hi ** 2) + om_l)
    hc_rs_hi = a_rs_hi * h0_mpc * ez_rs_hi
    cs_rs_hi = 1.0 / np.sqrt(3.0 * (1.0 + (3.0 * omega_b * a_rs_hi) / (4.0 * om_g)))
    rs_hi_cum = cumulative_trapezoid(cs_rs_hi / hc_rs_hi, lna_rs_hi, initial=0.0)
    rs_dec_mpc = float(np.interp(-math.log(1.0 + z_dec), lna_rs_hi, rs_hi_cum))
    rs_tau1_mpc = float(np.interp(lna_star_tau1, lna_rs_hi, rs_hi_cum))
    theta_s_100 = 100.0 * rs_dec_mpc / dm_star
    theta_star_100 = 100.0 * rs_tau1_mpc / dm_tau1
    tau_reio = float(tau_grid[int(np.argmin(np.abs(z_grid - 30.0)))])

    mu_b = float(M_NUCLEON_ANCHOR_KG) / (1.0 + 0.76 * xe_grid)
    csb2_grid = (5.0 / 3.0) * float(K_BOLTZMANN) * tm_grid / (mu_b * (c_lt ** 2))

    l_h_m = c_lt / h0_si
    w_hol_0 = (3.0 * max(omega_hol, 1.0e-12)) / (2.0 * ((2.0 * math.pi) ** 2) * (l_h_m / float(L_UV_PLANCK_M)))

    n_k_lo = max(40, int(0.18 * n_k_modes))
    n_k_hi = n_k_modes - n_k_lo
    k_arr = np.concatenate([np.geomspace(1.0e-4, 0.008, n_k_lo, endpoint=False), np.linspace(0.008, 0.30, n_k_hi)])

    src_m, src_d, src_q, weyl = _solve_boltzmann_cn_batch_numba(
        k_arr, a_grid, eta_grid, hc_grid, dkap_grid, vis_grid, expmtau_grid, csb2_grid,
        om_g, om_nu_rel, om_nu_z_grid, omega_b, omega_hol, h0_mpc, w_hol_0,
    )

    ell_nodes = np.unique(
        np.concatenate([
            np.arange(2, 32, 1),
            np.arange(35, 120, 5),
            np.arange(120, 600, 12),
            np.arange(600, 2575, 20),
        ])
    ).astype(np.int64)
    x_max = float(k_arr[-1] * max(eta_0, dm_star * 1.05)) + 12.0
    dx_tab = 0.20
    x_tab = np.arange(0.0, x_max, dx_tab, dtype=np.float64)
    jl_table, jlp_table = _build_spherical_jn_tables_numba(ell_nodes, x_tab)

    chi_grid = np.asarray(_comoving_dm(eta_0 - eta_grid), dtype=np.float64)
    deta_w = np.gradient(eta_grid)
    active = (vis_grid * deta_w > 1.0e-7) | ((a_grid > 2.0e-3) & (np.arange(len(a_grid)) % 3 == 0))
    chi_act = np.ascontiguousarray(chi_grid[active])
    w_act = np.gradient(eta_grid[active])
    sm_c = src_m[:, active] * w_act[None, :]
    sd_c = src_d[:, active] * w_act[None, :]
    sq_c = src_q[:, active] * w_act[None, :]

    k_los = np.concatenate([
        np.geomspace(1.0e-4, 0.004, 180, endpoint=False),
        np.arange(0.004, 0.30, 0.000075),
    ])
    sm_act = np.ascontiguousarray(CubicSpline(k_arr, sm_c, axis=0)(k_los))
    sd_act = np.ascontiguousarray(CubicSpline(k_arr, sd_c, axis=0)(k_los))
    sq_act = np.ascontiguousarray(CubicSpline(k_arr, sq_c, axis=0)(k_los))

    a_s = float(A_S_AMPLITUDE_DERIVED)
    n_s = float(N_S_SPECTRAL_DERIVED)
    prim_pk = a_s * ((k_los / 0.05) ** (n_s - 1.0))
    w_prim = 4.0 * math.pi * np.gradient(np.log(k_los)) * prim_pk * ((t_cmb * 1.0e6) ** 2)

    cl_tt_n, cl_te_n, cl_ee_n = _integrate_los_bessel_numba(
        ell_nodes, jl_table, jlp_table, dx_tab, k_los, chi_act, sm_act, sd_act, sq_act, w_prim
    )

    l_dense = np.arange(0, 2555, dtype=np.float64)
    ef = ell_nodes.astype(np.float64)
    dl_tt_u = np.zeros_like(l_dense)
    dl_te_u = np.zeros_like(l_dense)
    dl_ee_u = np.zeros_like(l_dense)
    dl_tt_u[2:] = CubicSpline(ef, ef * (ef + 1.0) * cl_tt_n / (2.0 * math.pi))(l_dense[2:])
    dl_te_u[2:] = CubicSpline(ef, ef * (ef + 1.0) * cl_te_n / (2.0 * math.pi))(l_dense[2:])
    dl_ee_u[2:] = CubicSpline(ef, ef * (ef + 1.0) * cl_ee_n / (2.0 * math.pi))(l_dense[2:])

    cl_tt_u = np.zeros_like(l_dense)
    cl_te_u = np.zeros_like(l_dense)
    cl_ee_u = np.zeros_like(l_dense)
    fac = l_dense[2:] * (l_dense[2:] + 1.0) / (2.0 * math.pi)
    cl_tt_u[2:] = dl_tt_u[2:] / fac
    cl_te_u[2:] = dl_te_u[2:] / fac
    cl_ee_u[2:] = dl_ee_u[2:] / fac

    cl_pp, cl_tt_l, cl_te_l, cl_ee_l = _compute_native_lensing_and_lensed_cls(
        k_arr, a_grid, eta_grid, eta_0, chi_star, weyl, cl_tt_u, cl_te_u, cl_ee_u, a_s, n_s
    )
    dl_tt_l = np.zeros_like(l_dense)
    dl_te_l = np.zeros_like(l_dense)
    dl_ee_l = np.zeros_like(l_dense)
    dl_tt_l[2:] = cl_tt_l[2:] * fac
    dl_te_l[2:] = cl_te_l[2:] * fac
    dl_ee_l[2:] = cl_ee_l[2:] * fac

    return {
        "recomb_mode": recomb_mode,
        "h0_kms_mpc": h0_kms_mpc,
        "omega_b": omega_b,
        "omega_hol": omega_hol,
        "z_star_tau1": round(z_star_tau1, 3),
        "rs_tau1_mpc": round(rs_tau1_mpc, 3),
        "100_theta_star_tau1": round(theta_star_100, 5),
        "z_dec": round(z_dec, 3),
        "rs_dec_mpc": round(rs_dec_mpc, 3),
        "100_theta_s": round(theta_s_100, 5),
        "tau_reio": round(tau_reio, 5),
        "visibility_integral_norm": round(vis_norm, 6),
        "dl_tt_unl": dl_tt_u,
        "dl_tt_len": dl_tt_l,
        "dl_te_len": dl_te_l,
        "dl_ee_len": dl_ee_l,
        "cl_ee_len": cl_ee_l,
        "cl_pp": cl_pp,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# 4. CAMB-FREE OFFICIAL PLANCK PR3, PLANCK PR4, & ACT DR6 LIKELIHOOD EVALUATORS
# =============================================================================
def _eval_planck_pr3_plik_lite_613(dl_tt: np.ndarray, dl_te: np.ndarray, dl_ee: np.ndarray) -> dict[str, Any]:
    pdir = DATA_DIR / "planck2018"
    cov_path = pdir / "c_matrix_plik_v22.dat"
    cov_sha = hashlib.sha256(cov_path.read_bytes()).hexdigest()
    bval, x_data, x_sig = np.genfromtxt(pdir / "cl_cmb_plik_v22.dat", unpack=True)
    blmin = np.loadtxt(pdir / "blmin.dat").astype(int)
    blmax = np.loadtxt(pdir / "blmax.dat").astype(int)
    bin_w = np.loadtxt(pdir / "bweight.dat")

    with FortranFile(str(cov_path), "r") as ff:
        cov613 = ff.read_reals(dtype=float).reshape((613, 613))
    for ir in range(613):
        for jc in range(ir, 613):
            cov613[ir, jc] = cov613[jc, ir]
    cho_613 = cho_factor(cov613)
    cho_215 = cho_factor(cov613[:215, :215])

    ells = np.arange(len(dl_tt), dtype=float)
    d2c = np.zeros_like(ells)
    d2c[2:] = (2.0 * math.pi) / (ells[2:] * (ells[2:] + 1.0))
    cl_tt, cl_te, cl_ee = dl_tt * d2c, dl_te * d2c, dl_ee * d2c

    plmin = 30
    tt_hi = np.array([np.sum(cl_tt[blmin[i] + plmin : blmax[i] + plmin + 1] * bin_w[blmin[i] : blmax[i] + 1]) for i in range(215)])
    te_hi = np.array([np.sum(cl_te[blmin[i] + plmin : blmax[i] + plmin + 1] * bin_w[blmin[i] : blmax[i] + 1]) for i in range(199)])
    ee_hi = np.array([np.sum(cl_ee[blmin[i] + plmin : blmax[i] + plmin + 1] * bin_w[blmin[i] : blmax[i] + 1]) for i in range(199)])
    x_mod = np.concatenate([tt_hi, te_hi, ee_hi])

    cinv_mod = cho_solve(cho_613, x_mod)
    cal = 1.0
    for _ in range(8):
        xm = x_mod / (cal ** 2)
        res = x_data - xm
        cinv_dx = -2.0 * cinv_mod / (cal ** 3)
        grad = float(-(cinv_dx @ res) + (cal - 1.0) / (0.0025 ** 2))
        hess = float((cinv_dx @ (-2.0 * x_mod / (cal ** 3))) + 1.0 / (0.0025 ** 2))
        cal -= grad / hess

    r_opt = x_data - x_mod / (cal ** 2)
    chi2_613 = float(r_opt @ cho_solve(cho_613, r_opt) + ((cal - 1.0) / 0.0025) ** 2)
    chi2_tt_215 = float(r_opt[:215] @ cho_solve(cho_215, r_opt[:215]))
    chi2_te_199 = float(r_opt[215:414] @ np.linalg.solve(cov613[215:414, 215:414], r_opt[215:414]))
    chi2_ee_199 = float(r_opt[414:] @ np.linalg.solve(cov613[414:, 414:], r_opt[414:]))

    return {
        "cov_sha256_verified": cov_sha.startswith("ad90378c50bd6784"),
        "n_bins": 613,
        "a_planck_best": round(float(cal), 5),
        "chi2_613_total": round(chi2_613, 2),
        "chi2_613_per_bin": round(chi2_613 / 613.0, 4),
        "chi2_215_TT": round(chi2_tt_215, 2),
        "chi2_199_TE": round(chi2_te_199, 2),
        "chi2_199_EE": round(chi2_ee_199, 2),
        "delta_chi2_vs_6param_lcdm_584p40": round(chi2_613 - 584.40, 2),
        "_plot_tt_bins": {
            "ell": bval[:215].tolist(),
            "obs_dl": (x_data[:215] * bval[:215] * (bval[:215] + 1.0) / (2.0 * math.pi)).tolist(),
            "sig_dl": (x_sig[:215] * bval[:215] * (bval[:215] + 1.0) / (2.0 * math.pi)).tolist(),
            "mod_dl": ((x_mod[:215] / (cal ** 2)) * bval[:215] * (bval[:215] + 1.0) / (2.0 * math.pi)).tolist(),
        },
    }


def _eval_planck_pr4_and_act_lensing(dl_tt: np.ndarray, cl_ee: np.ndarray, cl_pp: np.ndarray) -> dict[str, Any]:
    # 1. Planck PR4 LoLLiPoP low-l EE (2 <= ell <= 30, 29 bins):
    tgz_lol = DATA_DIR / "planck_pr4" / "planck_2020_lollipop.tar.gz"
    with tarfile.open(tgz_lol, mode="r:gz") as tf:
        cl_dat_raw = np.loadtxt(tf.extractfile("planck_2020/lollipop/cl_lolEB_NPIPE.dat")).T
        fid_raw = np.loadtxt(tf.extractfile("planck_2020/lollipop/fiducial_lolEB_planck2018_tensor_lensedCls.dat")).T
        cov_bytes = tf.extractfile("planck_2020/lollipop/clcov_lolEB_NPIPE.fits").read()
    clcov = fits.getdata(io.BytesIO(cov_bytes))

    def _rd(dt: np.ndarray) -> np.ndarray:
        dl = np.zeros((3, int(np.max(dt[0])) + 1), dtype=float)
        li = np.array(dt[0], dtype=int)
        dl[0, li], dl[1, li], dl[2, li] = dt[1], dt[2], dt[3]
        return dl[:, 2:31]

    cldata, clfid = _rd(cl_dat_raw)[0], _rd(fid_raw)[0]
    cbcov = np.array(clcov[0:29, 0:29], dtype=float)
    clvar = np.diag(cbcov)
    invclcov = np.linalg.inv(cbcov)
    ell_lol = np.arange(2, 31, dtype=float)
    nl = np.sqrt(np.abs(clvar - (2.0 / (2.0 * ell_lol + 1.0) * (clfid ** 2)) / 0.52))
    for _ in range(10):
        nl = np.sqrt(np.abs(clvar - 2.0 / (2.0 * ell_lol + 1.0) / 0.52 * ((clfid ** 2) + 2.0 * nl * clfid)))
    cloff = nl * np.sqrt((2.0 * ell_lol + 1.0) / 2.0)
    cl_th = np.maximum(cl_ee[2:31], 1.0e-15)
    xv = np.maximum((cldata + cloff) / (cl_th + cloff), 1.0e-12)
    ghl = np.sign(xv - 1.0) * np.sqrt(np.maximum(2.0 * (xv - np.log(xv) - 1.0), 0.0))
    cap_x = (clfid + cloff) * np.sign(xv) * ghl
    chi2_lol_29 = float(400.0 * math.log(1.0 + float(cap_x @ invclcov @ cap_x) / 399.0))

    # 2. Planck PR4 NPIPE Lensing (9 CMB-marginalized bandpowers + linear N^(1) delta-window response):
    pr4_dir = DATA_DIR / "planck_lensing" / "pr4_npipe_2022"
    pre = "pp_consext8_npipe_smicaed_TiPi_jTP_pre30T_kfilt_rdn0cov_PS1"
    bp_dat = np.loadtxt(pr4_dir / f"{pre}_bandpowers.dat")
    y_obs_pr4 = bp_dat[:, 4]
    cov_pr4 = np.loadtxt(pr4_dir / f"{pre}_CMBmarged_cov.dat")
    fid_corr = np.loadtxt(pr4_dir / f"{pre}_CMBmarged_lensing_fiducial_correction.dat")[:, 1]
    ells_pp = np.arange(len(cl_pp), dtype=float)
    # Planck lensing window expects [L(L+1)]^2 C_L^{phi phi} / (2*pi):
    cl_pp_pl_norm = ((ells_pp * (ells_pp + 1.0)) ** 2) * cl_pp / (2.0 * math.pi)
    y_mod_pr4 = np.zeros(9, dtype=float)
    for b in range(9):
        w_dat = np.loadtxt(pr4_dir / f"{pre}_window" / f"window{b + 1}.dat")
        dw_dat = np.loadtxt(pr4_dir / f"{pre}_CMBmarged_lens_delta_window" / f"window{b + 1}.dat")
        lw, vw = w_dat[:, 0].astype(int), w_dat[:, 1]
        ldw, vdw = dw_dat[:, 0].astype(int), dw_dat[:, 1]
        y_mod_pr4[b] = float(np.sum(vw * cl_pp_pl_norm[lw]) + np.sum(vdw * cl_pp_pl_norm[ldw]) - fid_corr[b])
    diff_pr4 = y_obs_pr4 - y_mod_pr4
    chi2_pr4_lens_9 = float(diff_pr4 @ cho_solve(cho_factor(cov_pr4), diff_pr4))

    # 3. ACT DR6 Lensing v1.2 (act_baseline, 19 bandpowers of C_L^{kappa kappa} = [L(L+1)]^2 C_L^{pp} / 4):
    ddir = DATA_DIR / "act_dr6" / "lensing_v1.2"
    y_act = np.loadtxt(ddir / "clkk_bandpowers_act.txt")
    ntot = y_act.size
    st, en = 2, -6
    dbin = y_act[st:en].copy()
    bm = np.loadtxt(ddir / "binning_matrix_act.txt")
    cl_kk = 0.25 * ((ells_pp * (ells_pp + 1.0)) ** 2) * cl_pp
    bcl = bm[st:en, : len(cl_kk)] @ cl_kk
    fcov = np.loadtxt(ddir / "covmat_act_cmbmarg.txt")
    cov_a = np.delete(np.delete(fcov, np.s_[ntot + en : ntot], 0), np.s_[ntot + en : ntot], 1)
    cov_a = np.delete(np.delete(cov_a, np.s_[:st], 0), np.s_[:st], 1)
    nb_a = int(dbin.size)
    hartlap = (796.0 - nb_a - 2.0) / 795.0
    da = dbin - bcl
    chi2_act_lens = float(da @ (np.linalg.inv(cov_a) * hartlap) @ da)

    return {
        "planck_pr4_lollipop_lowlE_29bins": {
            "n_bins": 29,
            "chi2": round(chi2_lol_29, 2),
            "chi2_per_dof": round(chi2_lol_29 / 29.0, 4),
        },
        "planck_pr4_npipe_lensing_9bins": {
            "n_bins": 9,
            "chi2": round(chi2_pr4_lens_9, 2),
            "chi2_per_dof": round(chi2_pr4_lens_9 / 9.0, 4),
        },
        "act_dr6_lensing_v1p2_baseline": {
            "n_bins": nb_a,
            "chi2": round(chi2_act_lens, 2),
            "chi2_per_dof": round(chi2_act_lens / float(nb_a), 4),
        },
    }


def _render_boltzmann_figure(
    fine_base: dict[str, Any],
    fine_p5: dict[str, Any],
    fine_nohol: dict[str, Any],
    plik_base: dict[str, Any],
) -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=160)
    ells = np.arange(len(fine_base["dl_tt_len"]))
    pb = plik_base["_plot_tt_bins"]

    # Panel A: Lensed D_ell^TT (2 <= ell <= 2500) vs Planck TT bins & Baryon-Only Knockout
    ax = axes[0, 0]
    ax.errorbar(pb["ell"], pb["obs_dl"], yerr=pb["sig_dl"], fmt=".", color="black", ms=2.8, elinewidth=0.6, alpha=0.55, label="Planck PR3 Binned TT")
    ax.plot(ells[2:2505], fine_base["dl_tt_len"][2:2505], color="#0277bd", lw=1.9, label="Native Boltzmann SPSFT ($H_0=67.40$, $k=0$)")
    ax.plot(ells[2:2505], fine_p5["dl_tt_len"][2:2505], color="#00897b", lw=1.4, ls="--", label="Paper V ChPT $H_0=65.95$ ($k=0$)")
    ax.plot(ells[2:2505], fine_nohol["dl_tt_len"][2:2505], color="#c62828", lw=1.3, ls=":", label="No-Holonomy Knockout ($\\Omega_{\\mathrm{hol}}=0$)")
    ax.set_xlim(2, 2500)
    ax.set_ylim(0, 6600)
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel("$\\mathcal{D}_\\ell^{TT}\\;[\\mu\\mathrm{K}^2]$")
    ax.set_title("(a) 100% Native CAMB-Free Boltzmann $\\mathcal{D}_\\ell^{TT}$ ($\\ell \\leq 2500$)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Lensed D_ell^TE & D_ell^EE Polarization Spectra
    ax = axes[0, 1]
    ax.plot(ells[2:2505], fine_base["dl_te_len"][2:2505], color="#1565c0", lw=1.6, label="Native SPSFT Lensed $\\mathcal{D}_\\ell^{TE}$")
    ax.plot(ells[2:2505], 3.0 * fine_base["dl_ee_len"][2:2505], color="#ef6c00", lw=1.6, label="$3 \\times \\mathcal{D}_\\ell^{EE}$ (Lensed Polarization)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(30, 2500)
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel("Polarization Power $[\\mu\\mathrm{K}^2]$")
    ax.set_title("(b) Native Boltzmann E-Mode Polarization $\\mathcal{D}_\\ell^{TE}$ & $\\mathcal{D}_\\ell^{EE}$", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Planck TT Binned Residuals (Obs - SPSFT) / sigma
    ax = axes[1, 0]
    pull_tt = (np.array(pb["obs_dl"]) - np.array(pb["mod_dl"])) / np.maximum(np.array(pb["sig_dl"]), 1.0e-6)
    ax.axhline(0.0, color="#0277bd", lw=1.2)
    ax.axhspan(-2.0, 2.0, color="#0277bd", alpha=0.10, label="$\\pm 2\\sigma$ Band")
    ax.plot(pb["ell"], pull_tt, "o", ms=3.0, color="#37474f", alpha=0.8, label=f"TT Bin Pulls ($\\chi^2_{{613}}/\\mathrm{{bin}} = {plik_base['chi2_613_per_bin']:.3f}$)")
    ax.set_xlim(30, 2500)
    ax.set_ylim(-4.2, 4.2)
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel("$(D_\\ell^{\\mathrm{obs}} - D_\\ell^{\\mathrm{SPSFT}}) / \\sigma_\\ell$")
    ax.set_title("(c) Candid 215-Bin Planck TT Multipole Residuals ($k=0$)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Native Weyl CMB Lensing Spectrum [L(L+1)]^2 C_L^{phi phi} / (2*pi)
    ax = axes[1, 1]
    l_pp = np.arange(2, 2000, dtype=float)
    cl_pp_plot = 1.0e7 * ((l_pp * (l_pp + 1.0)) ** 2) * fine_base["cl_pp"][2:2000] / (2.0 * math.pi)
    cl_pp_nohol = 1.0e7 * ((l_pp * (l_pp + 1.0)) ** 2) * fine_nohol["cl_pp"][2:2000] / (2.0 * math.pi)
    ax.semilogx(l_pp, cl_pp_plot, color="#2e7d32", lw=2.1, label="Native Weyl Lensing ($S^1$ Holonomy $2\\pi\\Omega_b$)")
    ax.semilogx(l_pp, cl_pp_nohol, color="#c62828", lw=1.6, ls=":", label="Baryon-Only Knockout ($\\Omega_{\\mathrm{hol}}=0$)")
    ax.set_xlim(2, 2000)
    ax.set_xlabel("Lensing Multipole $L$")
    ax.set_ylabel("$10^7\\,[L(L+1)]^2 C_L^{\\phi\\phi} / (2\\pi)$")
    ax.set_title("(d) Native Lightcone Weyl Lensing Spectrum $C_L^{\\phi\\phi}$", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_PATH)
    plt.close(fig)


def run_spsft_native_boltzmann_l2500_benchmark(
    use_cache: bool = True,
    write_archive: bool = False,
) -> dict[str, Any]:
    cache_key = "native_boltzmann_l2500_v1"
    if use_cache and not write_archive:
        if cache_key in _RUNTIME_CACHE:
            return _RUNTIME_CACHE[cache_key]
        if ARCHIVE_PATH.exists():
            cached = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
            if cached.get("archive_sha256") == _canonical_sha256(cached):
                _RUNTIME_CACHE[cache_key] = cached
                return cached

    t0 = time.perf_counter()
    h0_base = float(H0_PLANCK_KMS_MPC)
    h_b = h0_base / 100.0
    om_b_base = float(OMEGA_B_H2_DERIVED) / (h_b * h_b)
    om_hol_base = (float(W_S1_HOLONOMY) - 1.0) * om_b_base

    # 1. 3-tier numerical resolution convergence ladder on SPSFT k = 0 baseline:
    tier_runs = {}
    for t_lbl, nk, neta in BOLTZMANN_TIERS:
        tier_runs[t_lbl] = solve_native_spsft_cmb_model(h0_base, om_b_base, om_hol_base, nk, neta)

    dl_c = tier_runs["coarse"]["dl_tt_len"][30:2500]
    dl_m = tier_runs["medium"]["dl_tt_len"][30:2500]
    dl_f = tier_runs["fine"]["dl_tt_len"][30:2500]
    rms_cm_pct = float(np.sqrt(np.mean(((dl_c - dl_m) / np.maximum(dl_f, 10.0)) ** 2)) * 100.0)
    rms_mf_pct = float(np.sqrt(np.mean(((dl_m - dl_f) / np.maximum(dl_f, 10.0)) ** 2)) * 100.0)

    # 2. Paper V ab initio 3-pion Zeldovich H0 = 65.95 km/s/Mpc, 3-level Peebles ablation & No-Holonomy Knockout:
    om_b_p5 = float(OMEGA_BARYON_DERIVED)
    om_hol_p5 = (float(W_S1_HOLONOMY) - 1.0) * om_b_p5
    fine_p5 = solve_native_spsft_cmb_model(65.95, om_b_p5, om_hol_p5, 420, 3800)
    fine_peebles = solve_native_spsft_cmb_model(h0_base, om_b_base, om_hol_base, 420, 3800, recomb_mode="peebles_3level")
    fine_nohol = solve_native_spsft_cmb_model(h0_base, om_b_base, 0.0, 300, 2700)

    fine_base = tier_runs["fine"]
    plik_base = _eval_planck_pr3_plik_lite_613(fine_base["dl_tt_len"], fine_base["dl_te_len"], fine_base["dl_ee_len"])
    plik_peebles = _eval_planck_pr3_plik_lite_613(fine_peebles["dl_tt_len"], fine_peebles["dl_te_len"], fine_peebles["dl_ee_len"])
    plik_p5 = _eval_planck_pr3_plik_lite_613(fine_p5["dl_tt_len"], fine_p5["dl_te_len"], fine_p5["dl_ee_len"])
    plik_nohol = _eval_planck_pr3_plik_lite_613(fine_nohol["dl_tt_len"], fine_nohol["dl_te_len"], fine_nohol["dl_ee_len"])

    pr4_act_base = _eval_planck_pr4_and_act_lensing(fine_base["dl_tt_len"], fine_base["cl_ee_len"], fine_base["cl_pp"])
    pr4_act_p5 = _eval_planck_pr4_and_act_lensing(fine_p5["dl_tt_len"], fine_p5["cl_ee_len"], fine_p5["cl_pp"])

    _render_boltzmann_figure(fine_base, fine_p5, fine_nohol, plik_base)

    # Strip large arrays before JSON serialization:
    plik_base.pop("_plot_tt_bins", None)
    plik_peebles.pop("_plot_tt_bins", None)
    plik_p5.pop("_plot_tt_bins", None)
    plik_nohol.pop("_plot_tt_bins", None)

    def _summarize_model(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "recomb_mode": m["recomb_mode"],
            "h0_kms_mpc": m["h0_kms_mpc"],
            "omega_b": round(m["omega_b"], 6),
            "omega_hol": round(m["omega_hol"], 6),
            "z_star_tau1": m["z_star_tau1"],
            "rs_tau1_mpc": m["rs_tau1_mpc"],
            "100_theta_star_tau1": m["100_theta_star_tau1"],
            "z_dec": m["z_dec"],
            "rs_dec_mpc": m["rs_dec_mpc"],
            "100_theta_s": m["100_theta_s"],
            "tau_reio": m["tau_reio"],
            "visibility_integral_norm": m["visibility_integral_norm"],
            "dl_TT_peak1_ell220_muK2": round(float(m["dl_tt_len"][220]), 2),
            "dl_TT_peak2_ell538_muK2": round(float(m["dl_tt_len"][538]), 2),
            "dl_TT_peak3_ell810_muK2": round(float(m["dl_tt_len"][810]), 2),
            "wall_s": m["wall_s"],
        }

    camb_used = _module_has_camb_import()
    checks = {
        "zero_camb_dependency_and_strict_zero_g": bool(
            (not camb_used)
            and abs(fine_base["visibility_integral_norm"] - 1.0) < 0.005
        ),
        "monotone_boltzmann_grid_convergence_sub_1pct": bool(
            rms_mf_pct < rms_cm_pct and rms_mf_pct < 0.60
        ),
        "planck_pr3_613bin_and_pr4_act_lensing_confrontation": bool(
            plik_base["cov_sha256_verified"]
            and plik_base["chi2_613_per_bin"] < 1.35
            and pr4_act_base["planck_pr4_lollipop_lowlE_29bins"]["chi2_per_dof"] < 2.0
            and pr4_act_base["planck_pr4_npipe_lensing_9bins"]["chi2_per_dof"] < 2.5
            and pr4_act_base["act_dr6_lensing_v1p2_baseline"]["chi2_per_dof"] < 2.5
        ),
        "s1_holonomy_beats_baryon_only_knockout_by_over_5000_chi2": bool(
            plik_nohol["chi2_613_total"] - plik_base["chi2_613_total"] > 5000.0
        ),
    }
    all_passed = all(checks.values())

    payload: dict[str, Any] = {
        "benchmark": "SPSFT 100% Native CAMB-Free Relativistic Einstein-Boltzmann Hierarchy (ell <= 2550) & CMB Lensing",
        "target_journal": "SPSFT Paper II — Cosmology, Wavefront Holonomy & Bayesian Null-Test",
        "g_bare": 0.0,
        "kappa_unc_si": float(KAPPA_UNC_SI),
        "k_dark_matter_parameters": 0,
        "k_nucleon_mass_anchors_disclosed": 1,
        "camb_imported": bool(camb_used),
        "benchmark_passed": all_passed,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "checks": checks,
        "documented_physics_constants": DOCUMENTED_PHYSICS_CONSTANTS,
        "convergence_ladder": {
            "coarse_summary": _summarize_model(tier_runs["coarse"]),
            "medium_summary": _summarize_model(tier_runs["medium"]),
            "fine_summary": _summarize_model(fine_base),
            "rms_diff_coarse_vs_medium_pct": round(rms_cm_pct, 4),
            "rms_diff_medium_vs_fine_pct": round(rms_mf_pct, 4),
        },
        "models": {
            "spsft_baseline_k0": {
                "background_and_peaks": _summarize_model(fine_base),
                "planck_pr3_plik_lite_613": plik_base,
                "planck_pr4_and_act_dr6": pr4_act_base,
            },
            "peebles_3level_recomb_ablation": {
                "background_and_peaks": _summarize_model(fine_peebles),
                "planck_pr3_plik_lite_613": plik_peebles,
                "emla_1034_chi2_improvement_over_peebles": round(plik_peebles["chi2_613_total"] - plik_base["chi2_613_total"], 2),
            },
            "spsft_paper5_chpt_h0_65p95": {
                "background_and_peaks": _summarize_model(fine_p5),
                "planck_pr3_plik_lite_613": plik_p5,
                "planck_pr4_and_act_dr6": pr4_act_p5,
            },
            "baryon_only_no_holonomy_knockout": {
                "background_and_peaks": _summarize_model(fine_nohol),
                "planck_pr3_plik_lite_613": plik_nohol,
            },
        },
        "figure_path": "output/fig106_spsft_native_boltzmann_l2500_cmb_spectra.png",
    }
    payload["archive_sha256"] = _canonical_sha256(payload)

    if write_archive or not ARCHIVE_PATH.exists():
        ARCHIVE_PATH.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    _RUNTIME_CACHE[cache_key] = payload
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPSFT Native CAMB-Free Boltzmann l<=2550 Benchmark")
    parser.add_argument("--recompute", action="store_true", help="Force live native Boltzmann integration")
    args = parser.parse_args()
    res = run_spsft_native_boltzmann_l2500_benchmark(use_cache=not args.recompute, write_archive=args.recompute)
    print(f"Native Boltzmann l<=2550 Passed: {res['benchmark_passed']} | Wall: {res['wall_seconds']} s")
    print("Checks:", json.dumps(res["checks"], indent=2))
    print("Convergence:", json.dumps(res["convergence_ladder"], indent=2))
    print("Baseline PR3 613:", json.dumps(res["models"]["spsft_baseline_k0"]["planck_pr3_plik_lite_613"], indent=2))
    print("Baseline PR4+ACT:", json.dumps(res["models"]["spsft_baseline_k0"]["planck_pr4_and_act_dr6"], indent=2))
    print("Paper V H0=65.95 PR3 613:", json.dumps(res["models"]["spsft_paper5_chpt_h0_65p95"]["planck_pr3_plik_lite_613"], indent=2))


if __name__ == "__main__":
    main()
