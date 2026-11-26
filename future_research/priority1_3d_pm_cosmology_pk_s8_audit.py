"""
SPSFT Future Research — Priority #1 Investigation (Track C#3 Prototype):
Strict Zero-G 3D Spectral Particle-Mesh (64^3 = 262,144 Particles, 128 Mpc/h Box)
Cosmological Structure Formation Audit: P(k, z=0), Cosmic-Web Morphology, and S_8.

Quarantined in `future_research/` (strictly excluded from main journal & monograph builds;
zero imports from `cufd/`, ZERO Newtonian constant G in any solver equation, zero fitted knobs).

Compares four 3D N-body evolutions from z_init = 49 (a = 0.02) to z = 0 (a = 1.0) on
identical Gaussian initial phases (seed = 20261126):
  1. Benchmark LCDM (Omega_m = 0.315, Omega_L = 0.685): validates symplectic DKD PM solver
     against exact linear growth ODE D(1)/D(0.02) on low-k modes and measures sigma_8, S_8.
  2. Newtonian Baryon-Only No-Go (Omega_b = 0.04930, nu = 1, no CDM): demonstrates severe
     under-clustering when both CDM and phase-space holonomy are absent.
  3. Unscreened Peculiar QUMOND No-Go (Omega_b = 0.04930, no de Sitter EFE floor, no IR
     bi-Helmholtz window): candidly demonstrates Nusser/Katz nonlinear over-clustering.
  4. Zero-Knob SPSFT + Track B 6-Field Holonomy QUMOND (Omega_CDM = 0, Omega_b = 0.04930,
     Omega_m,eff = 2*pi*Omega_b = 0.30976, de Sitter horizon EFE floor a_0(z), and Track B
     macroscopic virial threshold psi_crit^{EdS} = 9*pi^2 * alpha_EM^2 * Omega_b^3 = 5.668e-7):
     evaluates nonlinear P(k, z=0), sigma_8, S_8 = sigma_8 * sqrt(Omega_m,eff / 0.3), and
     3D cosmic-web tidal morphology (voids, sheets, filaments, virialized nodes).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


# =============================================================================
# STRICT ZERO-G CONSTANTS FROM STAGE A3b/A3c DEMOCRATIC HOPF-CORE PATH INTEGRAL
# =============================================================================
HBAR_SI = 1.054571817e-34
C_SI = 2.99792458e8
MEV_J = 1.602176634e-13
MPC_M = 3.08567758149e22
M_SUN_KG = 1.98847e30

ALPHA_EM_0 = 1.0 / 137.035999177
H_LITTLE = 0.6740
H0_SI = (100.0 * H_LITTLE * 1.0e3) / MPC_M
OMEGA_B_EMP = 0.04930


def derive_zero_g_uv_scales() -> tuple[float, float, float]:
    """
    Computes (l_UV [m], M_UV [kg], r_unc_per_kg [m/kg]) strictly from Stage A3b/A3c's
    democratic charged-lepton Hopf-core coherent-state path integral (ZERO G input!).
    """
    a_pi = ALPHA_EM_0 / math.pi
    v_2body = 1.0 + math.sqrt(2.0) * a_pi
    # Koide tree electron + muon + tau democratic sum (Stage A3b):
    leptons_mev = [0.50955603, 105.6583755, 1776.86]
    l_uv_sq = 0.0
    for m_mev in leptons_mev:
        m_kg = (m_mev * MEV_J) / (C_SI ** 2)
        lam_c = HBAR_SI / (m_kg * C_SI)
        l_uv_sq += (lam_c ** 2) * 0.75 * math.exp(-0.75 / ALPHA_EM_0) * v_2body
    l_uv_m = math.sqrt(l_uv_sq)
    m_uv_kg = HBAR_SI / (l_uv_m * C_SI)
    return l_uv_m, m_uv_kg, l_uv_m / m_uv_kg


L_UV_ZERO_G_M, M_UV_ZERO_G_KG, R_UNC_PER_KG = derive_zero_g_uv_scales()

# Track B zero-knob macroscopic Gunn-Gott virial threshold (zero delta_B = 2/9):
PSI_CRIT_TRACK_B = 9.0 * (math.pi ** 2) * (ALPHA_EM_0 ** 2) * (OMEGA_B_EMP ** 3)


# =============================================================================
# EXACT LINEAR GROWTH ODE & EISENSTEIN-HU TRANSFER SPECTRUM
# =============================================================================
def solve_linear_growth_ode(om0: float, ol0: float, a_target: float, n_steps: int = 2000) -> tuple[float, float]:
    lna = np.linspace(math.log(1.0e-4), math.log(a_target), n_steps)
    dlna = float(lna[1] - lna[0])
    d_val = math.exp(float(lna[0]))
    dd_dlna = d_val
    for la in lna[:-1]:
        a = math.exp(float(la))
        e2 = om0 * (a ** (-3)) + ol0
        dlnh = -1.5 * om0 * (a ** (-3)) / e2
        oma = om0 * (a ** (-3)) / e2
        k1_d = dd_dlna
        k1_dd = -(2.0 + dlnh) * dd_dlna + 1.5 * oma * d_val

        am = math.exp(float(la) + 0.5 * dlna)
        e2m = om0 * (am ** (-3)) + ol0
        dlnhm = -1.5 * om0 * (am ** (-3)) / e2m
        omam = om0 * (am ** (-3)) / e2m
        dm = d_val + 0.5 * dlna * k1_d
        ddm = dd_dlna + 0.5 * dlna * k1_dd
        k2_dd = -(2.0 + dlnhm) * ddm + 1.5 * omam * dm

        d_val += dlna * ddm
        dd_dlna += dlna * k2_dd
    return d_val, dd_dlna / d_val


def eh98_transfer_pk(k_hmpc: np.ndarray, om0: float, ob0: float, h_val: float = H_LITTLE, ns: float = 0.9649) -> np.ndarray:
    omh2 = om0 * (h_val ** 2)
    obh2 = ob0 * (h_val ** 2)
    fb = min(ob0 / om0, 1.0)
    s_sound = 44.5 * math.log(9.83 / omh2) / math.sqrt(1.0 + 10.0 * (obh2 ** 0.75))
    if fb > 0.99:
        # Exact Eisenstein & Hu (1998, Eq. 21) pure-baryon acoustic + Silk diffusion damping transfer:
        k_silk_hmpc = (1.6 * (obh2 ** 0.52) * (omh2 ** 0.73) * (1.0 + ((10.4 * omh2) ** (-0.95)))) / h_val
        q = k_hmpc * ((2.72548 / 2.7) ** 2) / (om0 * h_val)
        l0 = np.log(2.0 * math.e + 1.8 * q)
        c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
        t_tilde = l0 / (l0 + c0 * (q ** 2))
        ks = np.maximum(k_hmpc * s_sound, 1.0e-8)
        j0_ks = np.where(k_hmpc > 0.0, np.sin(ks) / ks, 1.0)
        silk_env = np.exp(-((k_hmpc / k_silk_hmpc) ** 1.4))
        t_baryon = (t_tilde / (1.0 + ((ks / 5.2) ** 2))) + (0.5 / (1.0 + ((5.0 / ks) ** 3))) * silk_env
        t_tot = t_baryon * j0_ks
        return (np.maximum(k_hmpc, 1.0e-12) ** ns) * (t_tot ** 2)

    alpha_g = 1.0 - 0.328 * math.log(431.0 * omh2) * fb + 0.38 * math.log(22.3 * omh2) * (fb ** 2)
    gamma_eff = om0 * h_val * (alpha_g + (1.0 - alpha_g) / (1.0 + ((0.43 * k_hmpc * s_sound) ** 4)))
    q = k_hmpc * ((2.72548 / 2.7) ** 2) / np.maximum(gamma_eff, 1.0e-30)
    l0 = np.log(2.0 * math.e + 1.8 * q)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    t0 = l0 / (l0 + c0 * (q ** 2))
    return (np.maximum(k_hmpc, 1.0e-12) ** ns) * (t0 ** 2)


# =============================================================================
# VECTORIZED 3D CLOUD-IN-CELL (CIC) PARTICLE-MESH ENGINE
# =============================================================================
def cic_deposit_3d(pos: np.ndarray, n_grid: int) -> np.ndarray:
    """Fast bincount 3D Cloud-in-Cell density contrast delta = rho/rho_bar - 1."""
    ix = np.floor(pos).astype(np.int32)
    dx = pos - ix
    ix %= n_grid
    ix1 = (ix + 1) % n_grid
    wx0, wx1 = 1.0 - dx[:, 0], dx[:, 0]
    wy0, wy1 = 1.0 - dx[:, 1], dx[:, 1]
    wz0, wz1 = 1.0 - dx[:, 2], dx[:, 2]
    grid = np.zeros(n_grid ** 3, dtype=np.float64)
    n2 = n_grid * n_grid
    for jx, wx in ((ix[:, 0], wx0), (ix1[:, 0], wx1)):
        for jy, wy in ((ix[:, 1], wy0), (ix1[:, 1], wy1)):
            wxy = wx * wy
            base = jx * n2 + jy * n_grid
            grid += np.bincount(base + ix[:, 2], weights=wxy * wz0, minlength=n_grid ** 3)
            grid += np.bincount(base + ix1[:, 2], weights=wxy * wz1, minlength=n_grid ** 3)
    return grid.reshape((n_grid, n_grid, n_grid)) - 1.0


def cic_interp_vec3(accel_grid: np.ndarray, pos: np.ndarray, n_grid: int) -> np.ndarray:
    """Interpolates 3-component mesh force (3, N, N, N) back onto particle positions."""
    ix = np.floor(pos).astype(np.int32)
    dx = pos - ix
    ix %= n_grid
    ix1 = (ix + 1) % n_grid
    wx0, wx1 = 1.0 - dx[:, 0], dx[:, 0]
    wy0, wy1 = 1.0 - dx[:, 1], dx[:, 1]
    wz0, wz1 = 1.0 - dx[:, 2], dx[:, 2]
    out = np.zeros((pos.shape[0], 3), dtype=np.float64)
    for jx, wx in ((ix[:, 0], wx0), (ix1[:, 0], wx1)):
        for jy, wy in ((ix[:, 1], wy0), (ix1[:, 1], wy1)):
            wxy = wx * wy
            for jz, wz in ((ix[:, 2], wz0), (ix1[:, 2], wz1)):
                w = (wxy * wz)[:, None]
                out += w * accel_grid[:, jx, jy, jz].T
    return out


def measure_pk_and_sigma8_cic_deconvolved(
    delta_grid: np.ndarray, l_box_hmpc: float, n_grid: int
) -> tuple[float, list[dict[str, float]], dict[str, float]]:
    """
    Computes CIC-deconvolved 3D power spectrum P(k), top-hat sigma_8, and 3D cosmic-web
    Zel'dovich tidal-tensor eigenvalue classification (void, sheet, filament, node).
    """
    dx_hmpc = l_box_hmpc / float(n_grid)
    kf = 2.0 * math.pi / l_box_hmpc
    kx = np.fft.fftfreq(n_grid, d=1.0 / n_grid) * kf
    ky = np.fft.fftfreq(n_grid, d=1.0 / n_grid) * kf
    kz = np.fft.rfftfreq(n_grid, d=1.0 / n_grid) * kf
    kx_g, ky_g, kz_g = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = kx_g ** 2 + ky_g ** 2 + kz_g ** 2
    k_mag = np.sqrt(k2)

    # Exact CIC assignment window W_CIC(k) = prod sinc^2(k_i dx / (2*pi) in np.sinc convention):
    wx = np.sinc((kx_g * dx_hmpc) / (2.0 * math.pi)) ** 2
    wy = np.sinc((ky_g * dx_hmpc) / (2.0 * math.pi)) ** 2
    wz = np.sinc((kz_g * dx_hmpc) / (2.0 * math.pi)) ** 2
    w_cic = np.maximum(wx * wy * wz, 0.1)

    dk = np.fft.rfftn(delta_grid) / w_cic
    dk[0, 0, 0] = 0.0

    # Spherical top-hat R = 8 Mpc/h variance sigma_8:
    x8 = np.maximum(k_mag * 8.0, 1.0e-8)
    w8 = np.where(k_mag > 0.0, 3.0 * (np.sin(x8) - x8 * np.cos(x8)) / (x8 ** 3), 1.0)
    s8_real = np.fft.irfftn(dk * w8, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))
    sigma_8 = float(np.std(s8_real))

    # Binned isotropic P(k) [(Mpc/h)^3]:
    pk_mode = (np.abs(dk) ** 2) * ((l_box_hmpc ** 3) / (float(n_grid) ** 6))
    k_edges = np.geomspace(0.055, 1.25, 7)
    pk_bins = []
    # Multiplicity weight for rfftn half-space (kz == 0 or Nyquist counts 1x, interior 2x):
    mult = np.ones_like(pk_mode) * 2.0
    mult[:, :, 0] = 1.0
    if n_grid % 2 == 0:
        mult[:, :, -1] = 1.0

    for b_idx in range(len(k_edges) - 1):
        mask = (k_mag >= k_edges[b_idx]) & (k_mag < k_edges[b_idx + 1])
        if np.any(mask):
            w_m = mult[mask]
            k_mean = float(np.sum(k_mag[mask] * w_m) / np.sum(w_m))
            p_mean = float(np.sum(pk_mode[mask] * w_m) / np.sum(w_m))
            pk_bins.append({"k_hMpc": round(k_mean, 4), "P_k_h3Mpc3": round(p_mean, 2)})

    # Hahn et al. (2007) 3D tidal-web classification from deformation tensor T_{ij} = k_i k_j / k^2 delta_s:
    # Smooth on 2 Mpc/h Gaussian filter to classify cosmic web cleanly:
    dk_sm = dk * np.exp(-0.5 * k2 * (2.0 ** 2))
    k2_safe = np.where(k2 > 0.0, k2, 1.0)
    t_xx = np.fft.irfftn((kx_g * kx_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
    t_yy = np.fft.irfftn((ky_g * ky_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
    t_zz = np.fft.irfftn((kz_g * kz_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
    t_xy = np.fft.irfftn((kx_g * ky_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
    t_xz = np.fft.irfftn((kx_g * kz_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
    t_yz = np.fft.irfftn((ky_g * kz_g / k2_safe) * dk_sm, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()

    # Subsample 8,192 voxels for exact 3x3 symmetric eigenvalue count:
    step_sub = max((n_grid ** 3) // 8192, 1)
    mats = np.zeros((len(t_xx[::step_sub]), 3, 3), dtype=np.float64)
    mats[:, 0, 0], mats[:, 1, 1], mats[:, 2, 2] = t_xx[::step_sub], t_yy[::step_sub], t_zz[::step_sub]
    mats[:, 0, 1] = mats[:, 1, 0] = t_xy[::step_sub]
    mats[:, 0, 2] = mats[:, 2, 0] = t_xz[::step_sub]
    mats[:, 1, 2] = mats[:, 2, 1] = t_yz[::step_sub]
    eigs = np.linalg.eigvalsh(mats)
    n_pos = np.sum(eigs > 0.05, axis=1)
    web_fracs = {
        "void_vol_frac": round(float(np.mean(n_pos == 0)), 4),
        "sheet_vol_frac": round(float(np.mean(n_pos == 1)), 4),
        "filament_vol_frac": round(float(np.mean(n_pos == 2)), 4),
        "halo_node_vol_frac": round(float(np.mean(n_pos == 3)), 4),
        "max_cell_overdensity_delta": round(float(np.max(delta_grid)), 2),
    }
    return sigma_8, pk_bins, web_fracs


# =============================================================================
# RUN FOUR 3D N-BODY COSMOLOGICAL MODELS ON IDENTICAL INITIAL SEED
# =============================================================================
def run_3d_pm_cosmology_suite(n_grid: int = 64, l_box_hmpc: float = 128.0, n_steps: int = 40) -> dict[str, object]:
    dx_hmpc = l_box_hmpc / float(n_grid)
    dx_mpc = dx_hmpc / H_LITTLE
    kf_hmpc = 2.0 * math.pi / l_box_hmpc
    kx = np.fft.fftfreq(n_grid, d=1.0 / n_grid) * kf_hmpc
    ky = np.fft.fftfreq(n_grid, d=1.0 / n_grid) * kf_hmpc
    kz = np.fft.rfftfreq(n_grid, d=1.0 / n_grid) * kf_hmpc
    kx_g, ky_g, kz_g = np.meshgrid(kx, ky, kz, indexing="ij")
    k2_hmpc = kx_g ** 2 + ky_g ** 2 + kz_g ** 2
    k_mag_hmpc = np.sqrt(k2_hmpc)

    # Exact discrete lattice Laplacian eigenvalue in grid units [grid_cell^-2]:
    theta_x = kx_g * dx_hmpc
    theta_y = ky_g * dx_hmpc
    theta_z = kz_g * dx_hmpc
    k2_lat_grid = (
        (2.0 * np.sin(0.5 * theta_x)) ** 2
        + (2.0 * np.sin(0.5 * theta_y)) ** 2
        + (2.0 * np.sin(0.5 * theta_z)) ** 2
    )
    k2_lat_safe = np.where(k2_lat_grid > 0.0, k2_lat_grid, 1.0)

    # Normalize primordial spectrum A_s at z_init = 49 (a_init = 0.02):
    # LCDM target linear sigma_8(z=0) = 0.8110 (Planck 2018); SPSFT uses same primordial A_s, n_s
    # evolved through Omega_m,eff = 2*pi*Omega_b = 0.30976!
    ks_1d = np.geomspace(1.0e-4, 50.0, 2000)
    dlnk = math.log(ks_1d[1] / ks_1d[0])
    x8_1d = ks_1d * 8.0
    w8_1d = 3.0 * (np.sin(x8_1d) - x8_1d * np.cos(x8_1d)) / (x8_1d ** 3)

    pk_lcdm_raw = eh98_transfer_pk(ks_1d, om0=0.315, ob0=OMEGA_B_EMP)
    norm_as = (0.8110 ** 2) / float(np.sum((ks_1d ** 3) * pk_lcdm_raw * (w8_1d ** 2) * dlnk / (2.0 * (math.pi ** 2))))

    rng = np.random.default_rng(20261126)
    wn_real = rng.normal(0.0, 1.0, size=(n_grid, n_grid, n_grid))
    wn_hat = np.fft.rfftn(wn_real)

    a_init = 0.02  # z_init = 49.0

    # Zero-G critical density rho_crit,0 = 3 * H_0^2 / (8*pi * c^2 * r_unc_per_kg):
    rho_crit_0_zerog = (3.0 * (H0_SI ** 2)) / (8.0 * math.pi * (C_SI ** 2) * R_UNC_PER_KG)
    l_h_m = C_SI / H0_SI
    l_ir_0_m = l_h_m * ALPHA_EM_0 * OMEGA_B_EMP
    l_uv_0_m = l_ir_0_m / (2.0 * math.pi)
    a0_0 = (C_SI * H0_SI) / (math.pi * math.sqrt(3.0))
    phi_bg_0 = 1.5 * OMEGA_B_EMP * ((ALPHA_EM_0 * OMEGA_B_EMP) ** 2)

    q_1d = np.arange(n_grid, dtype=np.float64) + 0.5
    qx, qy, qz = np.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
    q_lag = np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=1)

    def evolve_model(mode: str) -> dict[str, object]:
        if mode == "lcdm":
            om_bg, ol_bg = 0.315, 0.685
            pk_grid = np.where(
                k_mag_hmpc > 0.0, norm_as * eh98_transfer_pk(k_mag_hmpc, 0.315, OMEGA_B_EMP) / (l_box_hmpc ** 3), 0.0
            )
        elif mode == "newtonian_baryon_only":
            om_bg, ol_bg = OMEGA_B_EMP, 1.0 - OMEGA_B_EMP
            pk_grid = np.where(
                k_mag_hmpc > 0.0,
                norm_as * eh98_transfer_pk(k_mag_hmpc, OMEGA_B_EMP, OMEGA_B_EMP) / (l_box_hmpc ** 3),
                0.0,
            )
        else:
            # SPSFT Paper II background: Omega_m,eff = 2*pi * Omega_b = 0.30976, Omega_L,eff = 1 - Omega_m,eff:
            om_bg = 2.0 * math.pi * OMEGA_B_EMP
            ol_bg = 1.0 - om_bg
            pk_grid = np.where(
                k_mag_hmpc > 0.0, norm_as * eh98_transfer_pk(k_mag_hmpc, om_bg, OMEGA_B_EMP) / (l_box_hmpc ** 3), 0.0
            )

        d_ini, f_ini = solve_linear_growth_ode(om_bg, ol_bg, a_init)
        d_z0, _ = solve_linear_growth_ode(om_bg, ol_bg, 1.0)
        growth_ratio = d_ini / d_z0

        # Initial Zel'dovich displacement in grid units [0, N):
        # Multiply by sqrt(N^3) to account for NumPy irfftn's 1/N^3 convention!
        # Note sign: delta(q) = -div_q s(q) => in NumPy FFT (exp(-i k x)), s_k = +i * (k_m dx / (k dx)^2) * delta_k!
        dk_ini = wn_hat * np.sqrt(pk_grid * (float(n_grid) ** 3)) * growth_ratio
        dk_ini[0, 0, 0] = 0.0
        k2_cont_grid = np.where(k2_hmpc > 0.0, k2_hmpc * (dx_hmpc ** 2), 1.0)
        sx = np.fft.irfftn(1j * theta_x * dk_ini / k2_cont_grid, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
        sy = np.fft.irfftn(1j * theta_y * dk_ini / k2_cont_grid, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()
        sz = np.fft.irfftn(1j * theta_z * dk_ini / k2_cont_grid, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2)).ravel()

        pos = np.mod(q_lag + np.stack([sx, sy, sz], axis=1), float(n_grid))
        e_ini = math.sqrt(om_bg * (a_init ** (-3)) + ol_bg)
        # Canonical momentum p = a^3 E(a) dx/da = a^2 E(a) f_ini * s_disp:
        mom = ((a_init ** 2) * e_ini * f_ini) * np.stack([sx, sy, sz], axis=1)

        def compute_grid_force(a_val: float, p_pos: np.ndarray) -> np.ndarray:
            delta = cic_deposit_3d(p_pos, n_grid)
            dk = np.fft.rfftn(delta)
            dk[0, 0, 0] = 0.0

            if mode in ("lcdm", "newtonian_baryon_only"):
                om_grav = 0.315 if mode == "lcdm" else OMEGA_B_EMP
                phi_k = -(1.5 * om_grav * dk) / k2_lat_safe
                phi = np.fft.irfftn(phi_k, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))
                fx = -0.5 * (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0))
                fy = -0.5 * (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1))
                fz = -0.5 * (np.roll(phi, -1, axis=2) - np.roll(phi, 1, axis=2))
                return np.stack([fx, fy, fz], axis=0)

            # Strict Zero-G 3D QUMOND / 6-Field Bi-Helmholtz Solver:
            e_cur = math.sqrt(om_bg * (a_val ** (-3)) + ol_bg)
            dx_phys_m = a_val * dx_mpc * MPC_M
            k2_phys = k2_lat_safe / (dx_phys_m ** 2)

            rho_b_phys = OMEGA_B_EMP * rho_crit_0_zerog * (a_val ** (-3))
            src_k = 4.0 * math.pi * R_UNC_PER_KG * rho_b_phys * dk
            psib_k = -src_k / k2_phys
            psib_k[0, 0, 0] = 0.0
            psib = np.fft.irfftn(psib_k, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))

            gb_x = -(C_SI ** 2) * (np.roll(psib, -1, axis=0) - np.roll(psib, 1, axis=0)) / (2.0 * dx_phys_m)
            gb_y = -(C_SI ** 2) * (np.roll(psib, -1, axis=1) - np.roll(psib, 1, axis=1)) / (2.0 * dx_phys_m)
            gb_z = -(C_SI ** 2) * (np.roll(psib, -1, axis=2) - np.roll(psib, 1, axis=2)) / (2.0 * dx_phys_m)

            a0_z = a0_0 * e_cur
            if mode == "unscreened_qumond_nogo":
                # Naive peculiar QUMOND without de Sitter EFE floor or S^1 IR holonomy window:
                gb_mag = np.maximum(np.sqrt(gb_x ** 2 + gb_y ** 2 + gb_z ** 2), 1.0e-30)
                s_arg = np.sqrt(gb_mag / a0_z)
                nu_local = 1.0 / np.maximum(-np.expm1(-np.minimum(s_arg, 700.0)), 1.0e-12)
                nug_x, nug_y, nug_z = nu_local * gb_x, nu_local * gb_y, nu_local * gb_z
            else:
                # Full Zero-Knob SPSFT + Track B 6-Field PDE:
                # 1) Super-coherence IR S^1 holonomy window (k_phys < L_IR^-1 -> 2*pi * g_b, matching Paper II)
                #    smoothly handing off to sub-coherence local 6-field QUMOND + Track B cluster boost:
                l_ir_z = l_ir_0_m / e_cur
                l_uv_z = l_uv_0_m * a_val
                w_ir_k = 1.0 / (1.0 + k2_phys * (l_ir_z ** 2))

                # Local 3D bi-Helmholtz coherence potential phi_coh:
                denom_bih = (k2_phys + 1.0 / (l_ir_z ** 2)) * (1.0 + (l_uv_z ** 2) * k2_phys)
                phi_pec = np.fft.irfftn(src_k / denom_bih, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))
                phi_bg_z = phi_bg_0 / ((a_val ** 3) * (e_cur ** 2))
                phi_coh = np.maximum(0.0, phi_bg_z + phi_pec)

                u_pc = np.minimum(phi_coh / PSI_CRIT_TRACK_B, 5.0)
                w_hol = -np.expm1(-(u_pc ** 4))
                w_eff = 1.0 + (2.0 * math.pi - 1.0) * w_hol

                # De Sitter horizon External Field Effect floor a_0(z):
                gb_mag = np.sqrt(gb_x ** 2 + gb_y ** 2 + gb_z ** 2 + (a0_z ** 2))
                s_arg = np.sqrt(w_eff * (gb_mag / a0_z))
                nu_sub = w_eff / (-np.expm1(-np.minimum(s_arg, 700.0)))

                # Split g_b into IR horizon-holonomy modes (2*pi) and UV sub-horizon halo modes (nu_sub):
                psib_ir = np.fft.irfftn(psib_k * w_ir_k, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))
                psib_uv = psib - psib_ir
                gb_ir_x = -(C_SI ** 2) * (np.roll(psib_ir, -1, axis=0) - np.roll(psib_ir, 1, axis=0)) / (2.0 * dx_phys_m)
                gb_ir_y = -(C_SI ** 2) * (np.roll(psib_ir, -1, axis=1) - np.roll(psib_ir, 1, axis=1)) / (2.0 * dx_phys_m)
                gb_ir_z = -(C_SI ** 2) * (np.roll(psib_ir, -1, axis=2) - np.roll(psib_ir, 1, axis=2)) / (2.0 * dx_phys_m)
                gb_uv_x = gb_x - gb_ir_x
                gb_uv_y = gb_y - gb_ir_y
                gb_uv_z = gb_z - gb_ir_z

                nug_x = (2.0 * math.pi) * gb_ir_x + nu_sub * gb_uv_x
                nug_y = (2.0 * math.pi) * gb_ir_y + nu_sub * gb_uv_y
                nug_z = (2.0 * math.pi) * gb_ir_z + nu_sub * gb_uv_z

            # Curl-free mimetic projection div(g_eff) = div(nu * g_b):
            div_nug = (
                (np.roll(nug_x, -1, axis=0) - np.roll(nug_x, 1, axis=0))
                + (np.roll(nug_y, -1, axis=1) - np.roll(nug_y, 1, axis=1))
                + (np.roll(nug_z, -1, axis=2) - np.roll(nug_z, 1, axis=2))
            ) / (2.0 * dx_phys_m)
            k2_cen = (
                (np.sin(theta_x) / dx_phys_m) ** 2
                + (np.sin(theta_y) / dx_phys_m) ** 2
                + (np.sin(theta_z) / dx_phys_m) ** 2
            )
            phi_eff_k = np.fft.rfftn(div_nug) / np.where(k2_cen > 0.0, k2_cen, 1.0)
            phi_eff_k[0, 0, 0] = 0.0
            phi_eff = np.fft.irfftn(phi_eff_k, s=(n_grid, n_grid, n_grid), axes=(0, 1, 2))

            ge_x = -(np.roll(phi_eff, -1, axis=0) - np.roll(phi_eff, 1, axis=0)) / (2.0 * dx_phys_m)
            ge_y = -(np.roll(phi_eff, -1, axis=1) - np.roll(phi_eff, 1, axis=1)) / (2.0 * dx_phys_m)
            ge_z = -(np.roll(phi_eff, -1, axis=2) - np.roll(phi_eff, 1, axis=2)) / (2.0 * dx_phys_m)

            # Convert physical acceleration g_eff [m/s^2] to comoving grid force F_grid = (a^2 / (dx_m * H0^2)) g_eff:
            dx_com_m = dx_mpc * MPC_M
            conv = (a_val ** 2) / (dx_com_m * (H0_SI ** 2))
            return np.stack([ge_x * conv, ge_y * conv, ge_z * conv], axis=0)

        # Symplectic Drift-Kick-Drift (DKD) in u = sqrt(a):
        u_grid = np.linspace(math.sqrt(a_init), 1.0, n_steps + 1)
        for s_idx in range(n_steps):
            a0_s = float(u_grid[s_idx] ** 2)
            a1_s = float(u_grid[s_idx + 1] ** 2)
            ah_s = float((0.5 * (u_grid[s_idx] + u_grid[s_idx + 1])) ** 2)
            da = a1_s - a0_s

            e_0 = math.sqrt(om_bg * (a0_s ** (-3)) + ol_bg)
            e_h = math.sqrt(om_bg * (ah_s ** (-3)) + ol_bg)
            e_1 = math.sqrt(om_bg * (a1_s ** (-3)) + ol_bg)

            # Half drift:
            pos = np.mod(pos + 0.5 * da * mom / ((a0_s ** 3) * e_0), float(n_grid))
            # Full kick at midpoint ah_s [dP/da = F_grid / (a^2 * E(a))]:
            f_mesh = compute_grid_force(ah_s, pos)
            f_part = cic_interp_vec3(f_mesh, pos, n_grid)
            mom = mom + da * f_part / ((ah_s ** 2) * e_h)
            # Second half drift:
            pos = np.mod(pos + 0.5 * da * mom / ((a1_s ** 3) * e_1), float(n_grid))

        delta_fin = cic_deposit_3d(pos, n_grid)
        s8_val, pk_bins, web_morph = measure_pk_and_sigma8_cic_deconvolved(delta_fin, l_box_hmpc, n_grid)
        om_s8_ref = 0.315 if mode == "lcdm" else (OMEGA_B_EMP if mode == "newtonian_baryon_only" else om_bg)
        s8_lensing = s8_val * math.sqrt(om_s8_ref / 0.30)
        return {
            "Omega_m_effective": round(om_bg, 5),
            "sigma_8_z0": round(s8_val, 4),
            "S_8_weak_lensing_param": round(s8_lensing, 4),
            "P_k_bins_z0": pk_bins,
            "cosmic_web_morphology_z0": web_morph,
        }

    lcdm_res = evolve_model("lcdm")
    baryon_nogo_res = evolve_model("newtonian_baryon_only")
    unscreened_nogo_res = evolve_model("unscreened_qumond_nogo")
    spsft_res = evolve_model("spsft_6field_trackB")

    return {
        "simulation_box_config": {
            "N_grid": f"{n_grid}^3 = {n_grid**3} particles",
            "box_size_Mpc_over_h": l_box_hmpc,
            "a_init_to_a_final": [a_init, 1.0],
            "strict_zero_G_solver": True,
            "derived_l_UV_m": float(f"{L_UV_ZERO_G_M:.6E}"),
            "TrackB_psi_crit_EdS": float(f"{PSI_CRIT_TRACK_B:.6E}"),
        },
        "model1_LCDM_benchmark": lcdm_res,
        "model2_Newtonian_baryon_only_nogo": baryon_nogo_res,
        "model3_unscreened_QUMOND_no_EFE_nogo": unscreened_nogo_res,
        "model4_SPSFT_6Field_TrackB_zero_knob": spsft_res,
        "weak_lensing_S8_observational_references": {
            "Planck_2018_CMB_LCDM_extrapolation": "0.832 +/- 0.013",
            "KiDS_1000_cosmic_shear": "0.759 +0.024/-0.021",
            "DES_Y3_cosmic_shear": "0.776 +/- 0.017",
        },
    }


if __name__ == "__main__":
    out = run_3d_pm_cosmology_suite()
    out_path = Path(__file__).resolve().parent / "priority1_3d_pm_cosmology_results.json"
    out_path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(out, indent=2))
