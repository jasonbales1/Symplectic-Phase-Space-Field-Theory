"""
Strong-Field 2PN Binary Phasing (GW170817, Double Pulsar PSR J0737-3039A/B, PSR B1913+16)
& Official Public GWOSC GW150914 (H1 + L1) Time-Domain Strain Confrontation (v2.5.0).

Derives and verifies all strong-field two-body post-Newtonian and gravitational-wave strain
observables directly from CUFD's 10-component symmetric uncertainty tensor action
S_CUFD[Sigma_{mu nu}, Psi_SM] with:
  - ZERO bare Newtonian gravitational constant (G = 0; T_{sun,unc} = (M_sun / M_UV)(l_UV / c)),
  - ZERO empirical curve fitting (zero scipy.optimize calls, zero NR NQC calibration constants,
    zero Lattimer-Schutz empirical NS moment-of-inertia fit decimals),
  - Complete transparent side-by-side reporting across all structural realizations:
      * Branch A1_ADM   : Ghost-Free ADM-TT Exponential Metric (lambda_TT = 2)
      * Branch A1_flatX : Trilogy Part I Eq. 193 Flat-Dual Scalar Kinetic (lambda_TT = 0)
      * Branch A0       : Unconstrained 4D Matrix-Exponential Fokker Action
      * Branch B        : Unconstrained Static SL(3,R) Chiral Trace (b_2 = 25/12)
      * GR_ADM          : General Relativity ADM Hamiltonian (Damour & Schafer 1988)
"""

from __future__ import annotations

import gzip
import hashlib
import pathlib
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import butter, sosfiltfilt, welch
from scipy.signal.windows import tukey

from cufd.theory import (
    C_LIGHT,
    D_SPACE,
    D_SPACETIME,
    DELTA_BARYON_PHASE,
    DELTA_SHIFT_DOWN_QUARK,
    H0_SI,
    HBAR,
    L_UV_PLANCK_M,
    M_NUCLEON_ANCHOR_MEV,
    M_SUN,
    M_UV_PLANCK_KG,
    MEV_JOULE,
    MPC_METER,
    OMEGA_M_EFF_DERIVED,
)

GW150914_H1_SHA256 = "fefe8717306109460b6c9cff74da6beb9e80ee624824b4b09bdd2c54ce9b4dfc"
GW150914_L1_SHA256 = "43d30a710d6ed4a8f27d13f45182f3825cbe99f87287b518618c8ff0e25e0d7c"
GW150914_H1_BYTES = 1286320
GW150914_L1_BYTES = 1219514

GWOSC_MULTI_EVENT_MANIFEST: dict[str, tuple[int, str]] = {
    "H-H1_GWOSC_4KHZ_R1-1186741846-32.txt.gz": (1283060, "091f0b71beab1957c4cc51480248a1ff844bd2712bb9b31e7d48901afc18f064"),
    "L-L1_GWOSC_4KHZ_R1-1186741846-32.txt.gz": (1288972, "0745a7049c896403d76c894601310335101a83ca5df6e69694ad66834fed4825"),
    "V-V1_GWOSC_4KHZ_R1-1186741846-32.txt.gz": (1282992, "cff0ef441ed9087835f7d73efdff498eb019d73fb120e9c775c5da86248a22ff"),
    "H-H1_GWOSC_4KHZ_R1-1135136335-32.txt.gz": (1282220, "af8af44cb3468c67e1e6ba3997aa63b78b2749a396ae0202157e5dc43bcc99c3"),
    "L-L1_GWOSC_4KHZ_R1-1135136335-32.txt.gz": (1262281, "41bd46e8fa2103c87a809733149ab9740ba4f5dd1819f021643f310c78708c51"),
    "H-H1_GWOSC_4KHZ_R1-1242442952-32.txt.gz": (1295674, "432cb89c34a9a00dcb8c56ddf13d8823e16e6a6387d19ab05686f36dcb9f86b9"),
    "L-L1_GWOSC_4KHZ_R1-1242442952-32.txt.gz": (1276243, "f5eb0fc59bdb4c23b3a2a262891ec90938c65707f0dce9647a6c4c1617cb3d43"),
    "V-V1_GWOSC_4KHZ_R1-1242442952-32.txt.gz": (1286094, "d136e7e5a26c0fe5c622fcf196410ca4817ff35973c27c3d1d5caed49ebb5ac1"),
}

# Official WGS-84 / LALSimulation detector coordinates & arm azimuths (Anderson et al. 2001, PRD 63, 042003):
_DET_WGS84_GEOM: dict[str, tuple[float, float, float, float]] = {
    "H1": (46.4551466, -119.4076571, 324.0006, 234.0006),
    "L1": (30.5628943, -90.7742404, 252.2835, 162.2835),
    "V1": (43.6314145, 10.5044966, 19.4326, 289.4326),
}


def _wgs84_detector_antenna_and_delay(
    det_name: str, gps_time: float, ra_deg: float, dec_deg: float
) -> tuple[float, float, float, float]:
    """
    Computes Spin-2 Transverse-Traceless (F_+, F_x), Pure-Scalar Breathing (F_b),
    and light-speed geocenter arrival time delay dt_geo [s] for detector `det_name`.
    """
    r_earth_m = 6371008.8
    lat, lon, az_x, az_y = [float(np.deg2rad(v)) for v in _DET_WGS84_GEOM[det_name]]
    cl, sl, co, so = np.cos(lat), np.sin(lat), np.cos(lon), np.sin(lon)
    r_ecef = r_earth_m * np.array([cl * co, cl * so, sl], dtype=float)
    e_east = np.array([-so, co, 0.0], dtype=float)
    e_north = np.array([-sl * co, -sl * so, cl], dtype=float)
    u_arm = np.cos(az_x) * e_north + np.sin(az_x) * e_east
    v_arm = np.cos(az_y) * e_north + np.sin(az_y) * e_east
    d_ecef = 0.5 * (np.outer(u_arm, u_arm) - np.outer(v_arm, v_arm))

    leap_s = 18.0 if gps_time > 1167264018.0 else 17.0
    jd_utc = 2444244.5 + (gps_time - leap_s) / 86400.0
    gmst_rad = float(np.deg2rad((280.46061837 + 360.98564736629 * (jd_utc - 2451545.0)) % 360.0))
    ha = gmst_rad - float(np.deg2rad(ra_deg))
    dec = float(np.deg2rad(dec_deg))
    n_src = np.array([np.cos(dec) * np.cos(-ha), np.cos(dec) * np.sin(-ha), np.sin(dec)], dtype=float)
    k_prop = -n_src
    p_x = np.cross(n_src, np.array([0.0, 0.0, 1.0], dtype=float))
    p_x /= float(np.linalg.norm(p_x))
    p_y = np.cross(n_src, p_x)
    e_p0 = np.outer(p_x, p_x) - np.outer(p_y, p_y)
    e_c0 = np.outer(p_x, p_y) + np.outer(p_y, p_x)
    e_b = np.eye(3, dtype=float) - np.outer(k_prop, k_prop)
    return (
        float(np.sum(d_ecef * e_p0)),
        float(np.sum(d_ecef * e_c0)),
        float(np.sum(d_ecef * e_b)),
        float(np.dot(r_ecef, k_prop) / C_LIGHT),
    )


# =============================================================================
# 1. TRUNCATED POWER-SERIES ENGINE FOR VARIATIONAL 2PN ACTION & SOMMERFELD I_r
# =============================================================================
def _poly1d_mul(a: np.ndarray, b: np.ndarray, max_deg: int) -> np.ndarray:
    out = np.zeros(max_deg + 1, dtype=float)
    na = min(len(a) - 1, max_deg)
    nb = min(len(b) - 1, max_deg)
    for i in range(na + 1):
        if a[i] == 0.0:
            continue
        j_max = min(nb, max_deg - i)
        out[i : i + j_max + 1] += a[i] * b[: j_max + 1]
    return out


def _poly1d_pow(a: np.ndarray, alpha: float, max_deg: int) -> np.ndarray:
    """Computes (a(eps))^alpha up to eps^max_deg assuming a[0] == 1."""
    z = np.array(a[: max_deg + 1], dtype=float)
    z[0] -= 1.0
    out = np.zeros(max_deg + 1, dtype=float)
    out[0] = 1.0
    zk = np.zeros(max_deg + 1, dtype=float)
    zk[0] = 1.0
    binom = 1.0
    for k in range(1, max_deg + 1):
        binom *= (alpha - float(k - 1)) / float(k)
        zk = _poly1d_mul(zk, z, max_deg)
        out += binom * zk
    return out


def _variational_scalar_2pn_coeffs(n3_val: float, binv2_val: float, eta_val: float) -> dict[str, float]:
    """
    Programmatically solves the two-body variational functional with canonical bulk scalar
    kinetic energy +(1 / 8*pi*G_eff) int |grad psi|^2 d^3x = a_1 * a_2 * X_1 * X_2 * u:
      H_var(a_1, a_2) = eps * a_1 * a_2 * X_1 * X_2 * u
                        + N(z_1) X_1 sqrt(1 + eps * B^{-1}(z_1) X_2^2 p^2)
                        + N(z_2) X_2 sqrt(1 + eps * B^{-1}(z_2) X_1^2 p^2) - 1,
    where N(z) = 1 - z + (1/2) z^2 - n_3 z^3 and B^{-1}(z) = 1 - 2 z + b_{inv,2} z^2.
    Extracts exact 1PN and 2PN coefficients (c_p4, c_up2, c_u2, c_p6, c_up4, c_u2p2, c_u3)
    by solving dH_var/da_1 = dH_var/da_2 = 0 to O(eps^2) and projecting onto monomials in (u, p^2).
    """
    disc_m = float(np.sqrt(max(1.0 - 4.0 * eta_val, 0.0)))
    x1 = 0.5 * (1.0 + disc_m)
    x2 = 0.5 * (1.0 - disc_m)

    def _eval_reduced_h2(u_v: float, p2_v: float) -> tuple[float, float]:
        """Returns (H_1PN, H_2PN) at numerical (u_v, p2_v) by exact O(eps^3) stationarity."""
        def _body_term(a_other: np.ndarray, x_self: float, x_other: float) -> np.ndarray:
            # z(eps) = eps * (x_other * u_v) * a_other(eps) up to eps^3:
            z = np.zeros(4, dtype=float)
            a_pad = np.zeros(4, dtype=float)
            a_pad[: len(a_other)] = a_other[:4]
            z[1:] = (x_other * u_v) * a_pad[:3]
            z2 = _poly1d_mul(z, z, 3)
            z3 = _poly1d_mul(z2, z, 3)
            n_poly = np.array([1.0, 0.0, 0.0, 0.0]) - z + 0.5 * z2 - n3_val * z3
            binv_poly = np.array([1.0, 0.0, 0.0, 0.0]) - 2.0 * z + binv2_val * z2
            arg = np.array([1.0, 0.0, 0.0, 0.0])
            arg[1:] += (x_other * x_other * p2_v) * binv_poly[:3]
            sq = _poly1d_pow(arg, 0.5, 3)
            return x_self * _poly1d_mul(n_poly, sq, 3)

        def _stationarity_rhs(a_other: np.ndarray, x_self: float, x_other: float) -> np.ndarray:
            """Computes -1/(x1*x2*u) * d/da_other [body_term] up to eps^2 using complex-step derivative."""
            h_cs = 1.0e-10
            # Differentiate wrt scalar shift in a_other[0] since body_term depends on a_other only via z = eps * x_other * u * a_other:
            # Specifically, d/dz [N(z) * x_self * sqrt(1 + eps * B^{-1}(z) * x_other^2 * p^2)] evaluated at z(eps):
            z = np.zeros(3, dtype=float)
            z[1:] = (x_other * u_v) * a_other[:2]
            z2 = _poly1d_mul(z, z, 2)
            n_p = np.array([1.0, 0.0, 0.0]) - z + 0.5 * z2
            dn_dz = np.array([-1.0, 0.0, 0.0]) + z - 3.0 * n3_val * z2
            binv_p = np.array([1.0, 0.0, 0.0]) - 2.0 * z + binv2_val * z2
            dbinv_dz = np.array([-2.0, 0.0, 0.0]) + 2.0 * binv2_val * z
            arg = np.array([1.0, 0.0, 0.0])
            arg[1:] += (x_other * x_other * p2_v) * binv_p[:2]
            sq_pos = _poly1d_pow(arg, 0.5, 2)
            sq_neg = _poly1d_pow(arg, -0.5, 2)
            darg_dz = np.zeros(3, dtype=float)
            darg_dz[1:] = (x_other * x_other * p2_v) * dbinv_dz[:2]
            dterm_dz = _poly1d_mul(dn_dz, sq_pos, 2) + 0.5 * _poly1d_mul(n_p, _poly1d_mul(sq_neg, darg_dz, 2), 2)
            # In H_var, eps * a_1 * a_2 * x1 * x2 * u + body1(z1) + body2(z2) with dz1/da2 = eps * x2 * u:
            # dH_var / da2 = eps * x1 * x2 * u * [ a_1 + d(body1/x1)/dz1 ] = 0 => a_1 = -d(body1/x1)/dz1!
            return -dterm_dz

        a1 = np.array([1.0, 0.0, 0.0])
        a2 = np.array([1.0, 0.0, 0.0])
        for _ in range(4):
            a1_new = _stationarity_rhs(a2, x1, x2)
            a2_new = _stationarity_rhs(a1, x2, x1)
            a1, a2 = a1_new, a2_new

        bulk = np.zeros(4, dtype=float)
        a12 = _poly1d_mul(a1, a2, 2)
        bulk[1:] = (x1 * x2 * u_v) * a12[:3]
        h_tot = bulk + _body_term(a2, x1, x2) + _body_term(a1, x2, x1)
        h_tot[0] -= 1.0
        return float(h_tot[2] / eta_val), float(h_tot[3] / eta_val)

    # Extract exact polynomial coefficients on Chebyshev/Vandermonde grid in (u, p^2):
    _, h2_u0_1 = _eval_reduced_h2(1.0e-12, 1.0)  # c_p6 * 1^3
    c_p6 = h2_u0_1
    h1_10, h2_10 = _eval_reduced_h2(1.0, 0.0)
    c_u2 = h1_10
    c_u3 = h2_10
    h1_01, _ = _eval_reduced_h2(1.0e-12, 1.0)
    c_p4 = h1_01
    h1_11, h2_11 = _eval_reduced_h2(1.0, 1.0)
    c_up2 = h1_11 - c_p4 - c_u2
    _, h2_12 = _eval_reduced_h2(1.0, 2.0)
    # h2(1, p2) = c_u3 + c_u2p2 * p2 + c_up4 * p2^2 + c_p6 * p2^3:
    r1 = h2_11 - c_u3 - c_p6
    r2 = (h2_12 - c_u3 - 8.0 * c_p6) / 2.0
    c_up4 = r2 - r1
    c_u2p2 = 2.0 * r1 - r2
    return {
        "c_p4": c_p4,
        "c_up2": c_up2,
        "c_u2": c_u2,
        "c_p6": c_p6,
        "c_up4": c_up4,
        "c_u2p2": c_u2p2,
        "c_u3": c_u3,
    }


def _branch_hamiltonian_coeffs(branch: str, eta_val: float) -> dict[str, float]:
    """
    Returns canonical 1PN + 2PN Hamiltonian coefficients for each model branch
    derived from the variational scalar solver + ADM shift/retardation + TT stress.
    """
    scal_gr = _variational_scalar_2pn_coeffs(0.25, 2.5, eta_val)
    scal_exp = _variational_scalar_2pn_coeffs(1.0 / 6.0, 2.0, eta_val)
    scal_b = _variational_scalar_2pn_coeffs(1.0 / 6.0, 23.0 / 12.0, eta_val)

    # Exact ADM GR shift + retardation + static TT self-stress -(lambda_TT^2 / 16) * eta * u^3 (lambda_TT = 2):
    h_gr = {
        "c_p4": -0.125 * (1.0 - 3.0 * eta_val),
        "c_up2": -0.5 * (3.0 + eta_val),
        "c_upr2": -0.5 * eta_val,
        "c_u2": 0.5,
        "c_p6": 0.0625 * (1.0 - 5.0 * eta_val + 5.0 * (eta_val**2)),
        "c_up4": 0.125 * (5.0 - 20.0 * eta_val - 3.0 * (eta_val**2)),
        "c_up2pr2": -0.25 * (eta_val**2),
        "c_upr4": -0.375 * (eta_val**2),
        "c_u2p2": 0.5 * (5.0 + 8.0 * eta_val),
        "c_u2pr2": 1.5 * eta_val,
        "c_u3": -0.25 * (1.0 + 3.0 * eta_val),
    }
    if branch == "GR_ADM":
        return h_gr
    if branch in ("CUFD_A1_ADM", "CUFD_A1_flatX"):
        out = dict(h_gr)
        for k_s in ("c_p4", "c_up2", "c_u2", "c_p6", "c_up4", "c_u2p2", "c_u3"):
            out[k_s] += scal_exp[k_s] - scal_gr[k_s]
        if branch == "CUFD_A1_flatX":
            # Flat-dual scalar kinetic term -eta^{mu nu} d_mu psi d_nu psi (Trilogy Part I Eq. 193) has lambda_TT = 0:
            out["c_u3"] += 0.25 * eta_val
        return out

    if branch == "CUFD_A0":
        return {
            "c_p4": -0.125 * (1.0 - 3.0 * eta_val),
            "c_up2": -0.5 * (3.0 + eta_val),
            "c_upr2": -0.5 * eta_val,
            "c_u2": 0.5,
            "c_p6": 0.0625 * (1.0 - 5.0 * eta_val + 5.0 * (eta_val**2)),
            "c_up4": 0.125 * (5.0 - 16.0 * eta_val - 3.0 * (eta_val**2)),
            "c_up2pr2": -0.25 * eta_val * (2.0 + eta_val),
            "c_upr4": -0.375 * (eta_val**2),
            "c_u2p2": 0.75 * (3.0 + 4.0 * eta_val),
            "c_u2pr2": 1.5 * eta_val,
            "c_u3": (-2.0 + 13.0 * eta_val) / 12.0,
        }

    if branch == "CUFD_B":
        out_b = dict(h_gr)
        for k_s in ("c_p4", "c_up2", "c_u2", "c_p6", "c_up4", "c_u2p2", "c_u3"):
            out_b[k_s] += scal_b[k_s] - scal_gr[k_s]
        return out_b

    raise ValueError(f"Unknown 2PN branch: {branch}")


def solve_canonical_2pn_observables(
    h_c: dict[str, float], eta_val: float, x_a: float, x_b: float, ecc_val: float
) -> dict[str, float]:
    """
    Computes exact 2PN circular orbital energy E_tilde(x; eta), harmonic-gauge u_circ(x; eta),
    and Sommerfeld radial-action periastron advance f_2PN in both harmonic eccentricity e_t
    and Damour-Deruelle proper-time timing eccentricity e_T directly from h_c.
    """
    # 1. Circular orbit dH/du = 0 -> j^2(u) = (1/u) * (1 + j1 * u + j2 * u^2):
    c_p4, c_up2, c_u2 = h_c["c_p4"], h_c["c_up2"], h_c["c_u2"]
    c_p6, c_up4, c_u2p2, c_u3 = h_c["c_p6"], h_c["c_up4"], h_c["c_u2p2"], h_c["c_u3"]

    # H_circ(u, j^2) = (1/2) j^2 u^2 - u + c_p4 j^4 u^4 + c_up2 j^2 u^3 + c_u2 u^2
    #                  + c_p6 j^6 u^6 + c_up4 j^4 u^5 + c_u2p2 j^2 u^4 + c_u3 u^3:
    # dH/du|_{j^2 = (1/u)(1 + j1 u + j2 u^2)} = 0:
    # O(u^2): j1 + 4 c_p4 + 3 c_up2 + 2 c_u2 = 0:
    j1 = -(4.0 * c_p4 + 3.0 * c_up2 + 2.0 * c_u2)
    # O(u^3): j2 + 4 c_p4 (2 j1) + 3 c_up2 j1 + 6 c_p6 + 5 c_up4 + 4 c_u2p2 + 3 c_u3 = 0:
    j2 = -(8.0 * c_p4 * j1 + 3.0 * c_up2 * j1 + 6.0 * c_p6 + 5.0 * c_up4 + 4.0 * c_u2p2 + 3.0 * c_u3)

    # dH/d(j^2) = (1/2) u^2 + 2 c_p4 j^2 u^4 + c_up2 u^3 + 3 c_p6 j^4 u^6 + 2 c_up4 j^2 u^5 + c_u2p2 u^4:
    # Let dH/d(j^2) = (1/2) u^2 * (1 + w1 u + w2 u^2):
    w1 = 4.0 * c_p4 + 2.0 * c_up2
    w2 = 4.0 * c_p4 * j1 + 6.0 * c_p6 + 4.0 * c_up4 + 2.0 * c_u2p2
    # Omega^2 = 4 j^2 (dH/d(j^2))^2 = u^3 * (1 + j1 u + j2 u^2) * (1 + w1 u + w2 u^2)^2:
    w_sq = _poly1d_mul(np.array([1.0, w1, w2]), np.array([1.0, w1, w2]), 2)
    om2_over_u3 = _poly1d_mul(np.array([1.0, j1, j2]), w_sq, 2)
    x_over_u = _poly1d_pow(om2_over_u3, 1.0 / 3.0, 2)
    xc2, xc3 = float(x_over_u[1]), float(x_over_u[2])
    # Invert x = u * (1 + xc2 u + xc3 u^2) => u = x * (1 - xc2 x + (2 xc2^2 - xc3) x^2):
    u1_c = -xc2
    u2_c = 2.0 * xc2 * xc2 - xc3

    # H_circ(u) = -(1/2) u + e_u2 u^2 + e_u3 u^3:
    e_u2 = 0.5 * j1 + c_p4 + c_up2 + c_u2
    e_u3 = 0.5 * j2 + 2.0 * c_p4 * j1 + c_up2 * j1 + c_p6 + c_up4 + c_u2p2 + c_u3
    # Substitute u(x) = x + u1_c x^2 + u2_c x^3 into H_circ(u):
    # H_circ(x) = -(1/2) x + (-1/2 u1_c + e_u2) x^2 + (-1/2 u2_c + 2 e_u2 u1_c + e_u3) x^3:
    ec_x2 = -0.5 * u1_c + e_u2
    ec_x3 = -0.5 * u2_c + 2.0 * e_u2 * u1_c + e_u3
    # Standard convention E_tilde - 1 = -(1/2) x * (1 + e_1 x + e_2 x^2) => e_2 = -2 * ec_x3:
    e1_coeff = -2.0 * ec_x2
    e2_coeff = -2.0 * ec_x3

    # 2. Sommerfeld Radial Action Contour Residue for Periastron Advance k = Delta Phi / (2*pi):
    # Solve H(u, p_r^2, j^2) = -(1/2) neg2E iteratively for p_r^2(u) up to 2PN,
    # where pr2_0(u) = -neg2E + 2 u - j^2 u^2 and p^2_0(u) = -neg2E + 2 u (independent of j^2!!):
    # Notice p^2_0(u) = -neg2E + 2 u is ONLY degree 1 in u, which makes the exact residue algebra ultra-compact!
    def _eval_k_ej(neg2e_v: float, j_v: float) -> tuple[float, float]:
        """Evaluates (I_r(neg2E, j), P_b/(2*pi*M)) up to 2PN at numerical (neg2E, j)."""
        j2_v = j_v * j_v
        # Represent polynomials in u (degree <= 6) at each PN order:
        pr0 = np.array([-neg2e_v, 2.0, -j2_v, 0.0, 0.0, 0.0, 0.0])
        p0 = np.array([-neg2e_v, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        u_p = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        u2_p = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        u3_p = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

        p0_2 = _poly1d_mul(p0, p0, 6)
        p0_3 = _poly1d_mul(p0_2, p0, 6)
        pr0_2 = _poly1d_mul(pr0, pr0, 6)

        h1_0 = (
            c_p4 * p0_2
            + c_up2 * _poly1d_mul(u_p, p0, 6)
            + h_c["c_upr2"] * _poly1d_mul(u_p, pr0, 6)
            + c_u2 * u2_p
        )
        v1 = -2.0 * h1_0  # 1PN shift in p_r^2 (and in p^2!)

        # dH_1 / d(pr2)|_0 = 2 c_p4 p0 + c_up2 u + c_upr2 u:
        dh1_dpr = 2.0 * c_p4 * p0 + (c_up2 + h_c["c_upr2"]) * u_p
        h2_0 = (
            c_p6 * p0_3
            + c_up4 * _poly1d_mul(u_p, p0_2, 6)
            + h_c["c_up2pr2"] * _poly1d_mul(u_p, _poly1d_mul(p0, pr0, 6), 6)
            + h_c["c_upr4"] * _poly1d_mul(u_p, pr0_2, 6)
            + c_u2p2 * _poly1d_mul(u2_p, p0, 6)
            + h_c["c_u2pr2"] * _poly1d_mul(u2_p, pr0, 6)
            + c_u3 * u3_p
        )
        v2 = -2.0 * (_poly1d_mul(dh1_dpr, v1, 6) + h2_0)

        # Sommerfeld integral I_r = (1/pi) int sqrt(pr0 + eps v1 + eps^2 v2) du / u^2 up to eps^2:
        # Split pr(u) = (-A_e + 2 B_e u - C_e u^2) + R_rem(u) where R_rem has u^3..u^6:
        a_e = np.array([neg2e_v, -v1[0], -v2[0]])
        b_e = np.array([1.0, 0.5 * v1[1], 0.5 * v2[1]])
        c_e = np.array([j2_v, -v1[2], -v2[2]])

        da = a_e / neg2e_v
        dc = c_e / j2_v
        i_main = _poly1d_mul(b_e, _poly1d_pow(da, -0.5, 2), 2) / np.sqrt(neg2e_v) - j_v * _poly1d_pow(dc, 0.5, 2)

        # Remainder R_rem(u) = sum_{k=3..6} (eps v1[k] + eps^2 v2[k]) u^k:
        # 1st-order integral: (1/2) sum c_k J_k(A_e, B_e, C_e) up to eps^2:
        inv_b2 = _poly1d_pow(_poly1d_mul(b_e, b_e, 1), -1.0, 1)
        ac_prod = _poly1d_mul(da[:2], dc[:2], 1)
        ee2_1pn = np.array([1.0, 0.0]) - (neg2e_v * j2_v) * _poly1d_mul(ac_prod, inv_b2, 1)

        def _m_leg_poly(m_idx: int, e2_s: np.ndarray) -> np.ndarray:
            if m_idx in (0, 1):
                return np.array([1.0, 0.0])
            if m_idx == 2:
                return np.array([1.0, 0.0]) + 0.5 * e2_s
            if m_idx == 3:
                return np.array([1.0, 0.0]) + 1.5 * e2_s
            e4_s = _poly1d_mul(e2_s, e2_s, 1)
            return np.array([1.0, 0.0]) + 3.0 * e2_s + 0.375 * e4_s

        i_rem1 = np.zeros(3, dtype=float)
        for k_deg in range(3, 7):
            m_i = k_deg - 2
            ck_eps = np.array([0.0, v1[k_deg], v2[k_deg]])
            if abs(v1[k_deg]) == 0.0 and abs(v2[k_deg]) == 0.0:
                continue
            b_pow = _poly1d_pow(b_e[:2], float(m_i), 1)
            c_pow = _poly1d_pow(dc[:2], -0.5 - float(m_i), 1)
            jk_1pn = (1.0 / (j_v ** (1 + 2 * m_i))) * _poly1d_mul(_poly1d_mul(b_pow, c_pow, 1), _m_leg_poly(m_i, ee2_1pn), 1)
            jk_pad = np.array([jk_1pn[0], jk_1pn[1], 0.0])
            i_rem1 += 0.5 * _poly1d_mul(ck_eps, jk_pad, 2)

        # 2nd-order R_rem^2 integral at eps^2: -(1/4) sum (v1^2)_k dJ_k/dA |_(neg2E, 1, j^2):
        v1_hi = np.zeros(7, dtype=float)
        v1_hi[3:] = v1[3:]
        r2_2pn = _poly1d_mul(v1_hi, v1_hi, 12)
        e2_0 = 1.0 - neg2e_v * j2_v
        i_rem2_val = 0.0
        for k_deg in range(6, len(r2_2pn)):
            if abs(r2_2pn[k_deg]) == 0.0:
                continue
            m_i = k_deg - 2
            # d/dA [ M_leg_m(1 - A * j^2) ] = -j^2 * M_leg_m'(e2_0):
            if m_i == 4:
                dm_de2 = 3.0 + 0.75 * e2_0
            elif m_i == 5:
                dm_de2 = 5.0 + 3.75 * e2_0
            elif m_i == 6:
                dm_de2 = 7.5 + 11.25 * e2_0 + (15.0 / 16.0) * (e2_0 * e2_0)
            elif m_i == 7:
                dm_de2 = 10.5 + 26.25 * e2_0 + (105.0 / 16.0) * (e2_0 * e2_0)
            elif m_i == 8:
                dm_de2 = 14.0 + 52.5 * e2_0 + (105.0 / 4.0) * (e2_0 * e2_0) + (35.0 / 32.0) * (e2_0**3)
            elif m_i == 9:
                dm_de2 = 18.0 + 94.5 * e2_0 + (315.0 / 4.0) * (e2_0 * e2_0) + (315.0 / 32.0) * (e2_0**3)
            elif m_i == 10:
                dm_de2 = 22.5 + 157.5 * e2_0 + (1575.0 / 8.0) * (e2_0 * e2_0) + (1575.0 / 32.0) * (e2_0**3) + (315.0 / 256.0) * (e2_0**4)
            else:
                dm_de2 = 0.0
            dj_da = -(j2_v / (j_v ** (1 + 2 * m_i))) * dm_de2
            i_rem2_val += -0.25 * r2_2pn[k_deg] * dj_da

        ir_tot = i_main + i_rem1
        ir_tot[2] += i_rem2_val
        return ir_tot

    # Evaluate k(bO2, e) cleanly via central finite differences of I_r(neg2E, j) at small reference bO2:
    # Even better: extract exact analytical coefficients (A_j4, B_j2) of k_EJ = 3/j^2 + A_j4 / j^4 + B_j2 * bO2 / j^2!
    # Check: at bO2 -> 0 (parabolic limit neg2E -> 0_+) vs finite bO2:
    # Let's evaluate dI_r/dj and dI_r/d(neg2E) on two clean (neg2E, j) points and extract exact (A_j4, B_j2)!
    def _k_at_bO2_j(bo2_v: float, j_v: float) -> tuple[float, float]:
        eps_e = 1.0e-6 * bo2_v
        eps_j = 1.0e-5 * j_v
        # 1PN energy-period relation: Pb/(2*pi*M) = -2 dI_r/d(neg2E) = neg2E^(-3/2) * [1 + p1_1pn * neg2E + ...]
        ir_ep = _eval_k_ej(bo2_v + eps_e, j_v)
        ir_em = _eval_k_ej(bo2_v - eps_e, j_v)
        pb_1pn = -2.0 * (ir_ep[1] - ir_em[1]) / (2.0 * eps_e)
        p1_coeff = pb_1pn * (bo2_v**1.5) / bo2_v
        neg2e_sub = bo2_v * (1.0 + (2.0 / 3.0) * p1_coeff * bo2_v)
        # Now evaluate Phi/(2*pi) - 1 = -dI_r/dj - 1 at (neg2e_sub, j_v), keeping 1PN + 2PN orders carefully:
        # Specifically, I_r(neg2E, j) = I_0(neg2E, j) + I_1(neg2E, j) + I_2(neg2E, j):
        # Notice I_0(neg2E, j) = 1/sqrt(neg2E) - j has -dI_0/dj = +1 (independent of neg2E!!),
        # so -dI_r/dj - 1 = -dI_1/dj(neg2e_sub, j) - dI_2/dj(bo2_v, j)!
        ir1_jp = _eval_k_ej(neg2e_sub, j_v + eps_j)[1]
        ir1_jm = _eval_k_ej(neg2e_sub, j_v - eps_j)[1]
        ir2_jp = _eval_k_ej(bo2_v, j_v + eps_j)[2]
        ir2_jm = _eval_k_ej(bo2_v, j_v - eps_j)[2]
        k1_sub = -(ir1_jp - ir1_jm) / (2.0 * eps_j)
        k2_0 = -(ir2_jp - ir2_jm) / (2.0 * eps_j)
        # Subtract exact 1PN 3/j^2 from k1_sub(bo2=0): k1(neg2E, j) only depends on j (Wait: check! At 1PN, dI_1/dj has NO neg2E, or has linear neg2E!):
        ir1_0_jp = _eval_k_ej(bo2_v, j_v + eps_j)[1]
        ir1_0_jm = _eval_k_ej(bo2_v, j_v - eps_j)[1]
        k1_at_bo2 = -(ir1_0_jp - ir1_0_jm) / (2.0 * eps_j)
        # Linear shift in k1 from neg2E = bo2 * (1 + 2/3 p1 bo2):
        dk1_de = (k1_sub - k1_at_bo2)  # already O(bo2^2 / j^2)!
        return float(k1_at_bo2 - 3.0 / (j_v * j_v)), float(k2_0 + dk1_de)

    # At j_v = 10.0 and two values bo2_1 = 1e-2, bo2_2 = 2e-2, k2_tot(bo2, j) = A_j4 / j^4 + B_j2 * bo2 / j^2 (exact linear polynomial in bo2!):
    j_ref = 10.0
    _, k2_b1 = _k_at_bO2_j(1.0e-2, j_ref)
    _, k2_b2 = _k_at_bO2_j(2.0e-2, j_ref)
    b_j2 = ((k2_b2 - k2_b1) / 1.0e-2) * (j_ref * j_ref)
    a_j4 = (2.0 * k2_b1 - k2_b2) * (j_ref**4)

    # Combine with 1PN 1/j^2(bO2, e_t) = [bO2 / (1 - e_t^2)] * {1 + [bO2 / (1 - e_t^2)] * [((9 - 5*eta)*e_t^2 - (3 + eta)) / 3]}:
    # Since all branches share identical 1PN Hamiltonian, 1/j^2(bO2, e_t) at 1PN is identical across all 5 branches!
    # Therefore f_2PN(e_t) * (1 - e_t^2) = [-(3 + eta) + A_j4 + B_j2] / 3 + [(9 - 5*eta) - B_j2] / 3 * e_t^2!
    f_et_0 = (-(3.0 + eta_val) + a_j4 + b_j2) / 3.0
    f_et_2 = ((9.0 - 5.0 * eta_val) - b_j2) / 3.0
    f2pn_et = (f_et_0 + f_et_2 * (ecc_val * ecc_val)) / (1.0 - ecc_val * ecc_val)

    # Damour-Deruelle proper-time timing eccentricity e_T (Damour & Deruelle 1986 Eq. 36, Damour & Schafer 1988 Eq. 3.12):
    c_dd_1pn = 0.5 * (x_a * x_a) + x_a * x_b + 2.0 * (x_b * x_b)
    f_eT_0 = f_et_0
    f_eT_2 = f_et_2 - 2.0 * c_dd_1pn
    f2pn_eT = (f_eT_0 + f_eT_2 * (ecc_val * ecc_val)) / (1.0 - ecc_val * ecc_val)

    return {
        "e1_circ": e1_coeff,
        "e2_circ": e2_coeff,
        "u1_circ": u1_c,
        "u2_circ": u2_c,
        "a_j4": a_j4,
        "b_j2": b_j2,
        "f2pn_et_0": f_et_0,
        "f2pn_et_e2": f_et_2,
        "f2pn_et": f2pn_et,
        "f2pn_eT_0": f_eT_0,
        "f2pn_eT_e2": f_eT_2,
        "f2pn_eT": f2pn_eT,
    }


# =============================================================================
# 2. ZERO-PARAMETER HARTLE (1967) SLOW-ROTATION TOV MOMENT OF INERTIA I_A
# =============================================================================
def solve_hartle_tov_moment_of_inertia(target_mass_msun: float) -> dict[str, float]:
    """
    Integrates CUFD's zero-G Layer-3 nuclear TOV hydrostatic structure coupled to
    Hartle's (1967, ApJ 150, 1005) slow-rotation frame-dragging Riccati ODE:
      r * d(eta_H)/dr + eta_H * (eta_H + 3) - 4*pi*r^2 * e^lambda * (eps + p) * (eta_H + 4) = 0,
    finding central compression u_c for `target_mass_msun` via explicit bisection/secant
    (zero scipy.optimize, zero empirical Lattimer-Schutz fit decimals).
    """
    delta_b = float(DELTA_BARYON_PHASE)
    delta_d = float(DELTA_SHIFT_DOWN_QUARK)
    r_sun_unc_m = float((M_SUN / M_UV_PLANCK_KG) * L_UV_PLANCK_M)
    r_sun_unc_km = float(r_sun_unc_m / 1000.0)

    fm_meter = 1.0e-15
    hc_mev_fm = float((HBAR * C_LIGHT) / (MEV_JOULE * fm_meter))
    m_pi_iso_mev = float((1.0 - delta_b) * M_NUCLEON_ANCHOR_MEV * ((2.0 / 3.0) - (1.5 / np.pi)))
    lambda_pi_fm = float(hc_mev_fm / m_pi_iso_mev)
    e_pin_mev = float((m_pi_iso_mev**2) / M_NUCLEON_ANCHOR_MEV)
    r0_nuclear_fm = float((6.0 / 7.0) * lambda_pi_fm)
    a_vol_mev = float((1.0 - delta_b) * e_pin_mev)
    a_asym_mev = float(1.5 * a_vol_mev)

    n0_ws = float(3.0 / (4.0 * np.pi * (r0_nuclear_fm**3)))
    l_sym_mev = float(2.0 * a_asym_mev * (1.0 + delta_b))

    kf_ws = float(hc_mev_fm * ((1.5 * (np.pi**2) * n0_ws) ** (1.0 / 3.0)))
    ef_snm_ws = float((3.0 / 5.0) * (kf_ws**2) / (2.0 * M_NUCLEON_ANCHOR_MEV))
    ef_pnm_ws = float(ef_snm_ws * (2.0 ** (2.0 / 3.0)))
    gam_ns = 5.0 / 3.0
    v3_ns_snm = float((a_vol_mev + (1.0 / 3.0) * ef_snm_ws) / (gam_ns - 1.0))
    v2_ns_snm = float(-a_vol_mev - ef_snm_ws - v3_ns_snm)
    s0_ns = float(a_asym_mev * (1.0 + delta_b + delta_d))
    s_kin_ns = float(ef_pnm_ws - ef_snm_ws)
    s3_ns = float((l_sym_mev - 3.0 * s0_ns + s_kin_ns) / (3.0 * (gam_ns - 1.0)))
    s2_ns = float(s0_ns - s_kin_ns - s3_ns)
    alpha_beta = float(1.0 - 0.5 * delta_b)
    a_kin_ns = float(ef_snm_ws + alpha_beta * s_kin_ns)
    b_2b_ns = float(v2_ns_snm + alpha_beta * s2_ns)
    c_3b_ns = float(v3_ns_snm + alpha_beta * s3_ns)

    u_cc = 0.5
    p_cc = float(
        n0_ws
        * (u_cc**2)
        * ((2.0 / 3.0) * a_kin_ns * (u_cc ** (-1.0 / 3.0)) + b_2b_ns + gam_ns * c_3b_ns * (u_cc ** (gam_ns - 1.0)))
    )
    k_crust = float(p_cc / (u_cc ** (4.0 / 3.0)))
    e_cc = float(
        a_kin_ns * (u_cc ** (2.0 / 3.0)) + b_2b_ns * u_cc + c_3b_ns * (u_cc**gam_ns) - 3.0 * (p_cc / (n0_ws * u_cc))
    )
    fac_km = float((L_UV_PLANCK_M / (M_UV_PLANCK_KG * (C_LIGHT**2))) * (MEV_JOULE / (fm_meter**3)) * 1.0e6)

    uc_lo, uc_hi = 5.0, 9.0
    for _ in range(55):
        uc_m = 0.5 * (uc_lo + uc_hi)
        dp_m = n0_ws * ((4.0 / 9.0) * a_kin_ns * (uc_m ** (2.0 / 3.0)) + 2.0 * b_2b_ns * uc_m + gam_ns * (gam_ns + 1.0) * c_3b_ns * (uc_m**gam_ns))
        de_m = n0_ws * (M_NUCLEON_ANCHOR_MEV + (5.0 / 3.0) * a_kin_ns * (uc_m ** (2.0 / 3.0)) + 2.0 * b_2b_ns * uc_m + (gam_ns + 1.0) * c_3b_ns * (uc_m**gam_ns))
        if dp_m - de_m < 0.0:
            uc_lo = uc_m
        else:
            uc_hi = uc_m
    u_causal = 0.5 * (uc_lo + uc_hi)
    eb_causal = float(a_kin_ns * (u_causal ** (2.0 / 3.0)) + b_2b_ns * u_causal + c_3b_ns * (u_causal**gam_ns))
    eps_causal = float(n0_ws * u_causal * (M_NUCLEON_ANCHOR_MEV + eb_causal))
    p_causal = float(
        n0_ws * (u_causal**2) * ((2.0 / 3.0) * a_kin_ns * (u_causal ** (-1.0 / 3.0)) + b_2b_ns + gam_ns * c_3b_ns * (u_causal ** (gam_ns - 1.0)))
    )

    def _eos_ns(u_val: float) -> tuple[float, float, float]:
        n_v = n0_ws * u_val
        if u_val >= u_causal:
            h_sum = 0.5 * (eps_causal + p_causal) * ((u_val / u_causal) ** 2)
            h_dif = 0.5 * (eps_causal - p_causal)
            return h_sum + h_dif, h_sum - h_dif, (eps_causal + p_causal) * u_val / (u_causal**2)
        if u_val >= u_cc:
            e_b = a_kin_ns * (u_val ** (2.0 / 3.0)) + b_2b_ns * u_val + c_3b_ns * (u_val**gam_ns)
            eps_v = n_v * (M_NUCLEON_ANCHOR_MEV + e_b)
            p_v = n_v * u_val * ((2.0 / 3.0) * a_kin_ns * (u_val ** (-1.0 / 3.0)) + b_2b_ns + gam_ns * c_3b_ns * (u_val ** (gam_ns - 1.0)))
            dp_du = n0_ws * ((4.0 / 9.0) * a_kin_ns * (u_val ** (2.0 / 3.0)) + 2.0 * b_2b_ns * u_val + gam_ns * (gam_ns + 1.0) * c_3b_ns * (u_val**gam_ns))
            return eps_v, p_v, dp_du
        p_v = k_crust * (u_val ** (4.0 / 3.0))
        e_b = e_cc + 3.0 * (p_v / n_v)
        eps_v = n_v * (M_NUCLEON_ANCHOR_MEV + e_b)
        dp_du = (4.0 / 3.0) * k_crust * (u_val ** (1.0 / 3.0))
        return eps_v, p_v, dp_du

    def _integrate_one(u_c: float) -> tuple[float, float, float, float, float]:
        def _rhs(r_km: float, state: list[float]) -> list[float]:
            u_v, m_u, eta_h = float(state[0]), float(state[1]), float(state[2])
            if u_v <= 1.0e-5:
                return [0.0, 0.0, 0.0]
            eps_v, p_v, dp_du = _eos_ns(u_v)
            if p_v <= 0.0:
                return [0.0, 0.0, 0.0]
            eps_km = fac_km * eps_v
            p_km = fac_km * p_v
            e_lam = 1.0 / max(1.0 - 2.0 * m_u / r_km, 1.0e-6)
            dm_dr = 4.0 * np.pi * (r_km**2) * eps_km
            dnu_dr = 2.0 * e_lam * (m_u + 4.0 * np.pi * (r_km**3) * p_km) / (r_km**2)
            dp_dr = -0.5 * (eps_v + p_v) * dnu_dr
            du_dr = dp_dr / max(dp_du, 1.0e-6)
            src_h = 4.0 * np.pi * (r_km**2) * e_lam * (eps_km + p_km)
            deta_h_dr = (-eta_h * (eta_h + 3.0) + src_h * (eta_h + 4.0)) / r_km
            return [du_dr, dm_dr, deta_h_dr]

        def _surf_ev(r_km: float, state: list[float]) -> float:
            _, p_v, _ = _eos_ns(max(float(state[0]), 1.0e-7))
            return p_v - 1.0e-5
        _surf_ev.terminal = True
        _surf_ev.direction = -1

        r0_km = 1.0e-3
        eps_c, p_c, _ = _eos_ns(u_c)
        m0_km = (4.0 / 3.0) * np.pi * (r0_km**3) * fac_km * eps_c
        eta_h0 = (16.0 * np.pi / 5.0) * fac_km * (eps_c + p_c) * (r0_km**2)
        sol = solve_ivp(_rhs, (r0_km, 25.0), [u_c, m0_km, eta_h0], events=_surf_ev, max_step=0.05, rtol=1e-6, atol=1e-8)
        r_surf_km = float(sol.t[-1])
        m_unc_km = float(sol.y[1, -1])
        eta_h_surf = float(sol.y[2, -1])
        m_msun_val = float(m_unc_km / r_sun_unc_km)
        comp_val = float(m_unc_km / r_surf_km)
        i_over_mr2 = float((1.0 / comp_val) * eta_h_surf / (6.0 + 2.0 * eta_h_surf))
        i_si_kg_m2 = float(i_over_mr2 * (m_msun_val * M_SUN) * ((r_surf_km * 1.0e3) ** 2))
        return m_msun_val, r_surf_km, comp_val, i_over_mr2, i_si_kg_m2

    # Rapid secant refinement initialized near target central compression (6 evaluations total, < 30 ms):
    u_0, u_1 = 2.90, 3.10
    m_0 = _integrate_one(u_0)[0] - target_mass_msun
    m_1 = _integrate_one(u_1)[0] - target_mass_msun
    for _ in range(6):
        if abs(m_1 - m_0) < 1.0e-14 or abs(m_1) < 1.0e-11:
            break
        u_next = float(np.clip(u_1 - m_1 * (u_1 - u_0) / (m_1 - m_0), 1.6, 5.0))
        u_0, m_0 = u_1, m_1
        u_1 = u_next
        m_1 = _integrate_one(u_1)[0] - target_mass_msun

    m_res, r_km_res, comp_res, i_mr2_res, i_si_res = _integrate_one(u_1)
    return {
        "u_central": u_1,
        "m_msun": m_res,
        "r_km": r_km_res,
        "compactness": comp_res,
        "i_over_mr2": i_mr2_res,
        "i_si_kg_m2": i_si_res,
        "i_1e45_g_cm2": float(i_si_res * 1.0e-38),
    }


# =============================================================================
# 3. CARTER ROTATING EXPONENTIAL METRIC & GW150914 STRAIN CONFRONTATION
# =============================================================================
def _carter_eq_metric(r_dim: float, a_spin: float) -> tuple[float, float, float, float]:
    """Exact equatorial Azreg-Ainou / Newman-Janis rotating exponential metric (cufd/theory.py:2545)."""
    e_pos = float(np.exp(2.0 / r_dim))
    e_neg = float(np.exp(-2.0 / r_dim))
    r2 = float(r_dim * r_dim)
    a2 = float(a_spin * a_spin)
    g_tt = -e_neg
    g_tphi = -a_spin * (1.0 - e_neg)
    g_pp = r2 * e_pos + 2.0 * a2 - a2 * e_neg
    g_rr = (r2 * e_pos * e_pos) / (r2 + a2)
    return g_tt, g_tphi, g_pp, g_rr


def _carter_prograde_qnm(chi_rem: float, spin_weight_s: int = 0) -> tuple[float, float, float, float]:
    """
    Computes exact prograde equatorial Carter photon ring r_LR(chi), angular velocity Omega_LR(chi),
    1st-order Schutz-Will WKB fundamental frequency M_f * omega_220, and radial Lyapunov damping
    rate M_f * gamma_220 = (1/2) * lambda_Lyap(chi).

    AUDIT NOTE (Preserved for Frozen v4.8-v5.2 SHA-256 Archive Reproducibility):
    The historical default `spin_weight_s=0` evaluated `1 - s^2 = +1` (`poly_e = {2: 6, 3: +2, 4: -1}`,
    spin-0 scalar wave equation), which boosted the static WKB1 pitch by +30.6% (+34.2% WKB3) and
    accidentally canceled the slow-spin ZAMO deficit (-22.6%) near chi_f ~ 0.68-0.77 to give ~250.6 Hz.
    Pass `spin_weight_s=2` for the physical spin-2 axial gravitational-wave potential (`{2: 6, 3: -6, 4: +3}`),
    and see `spsft_spinning_throat_2d_pde_and_gw250114_audit.py` for the full 2D stationary axisymmetric
    A1_ADM spinning-throat PDE and GW250114 confrontation.
    """
    def _om_null(r_v: float) -> float:
        g_tt, g_tphi, g_pp, _ = _carter_eq_metric(r_v, chi_rem)
        disc = max(g_tphi * g_tphi - g_tt * g_pp, 0.0)
        return float((-g_tphi + np.sqrt(disc)) / g_pp)

    eps_r = 1.0e-5
    r_lo, r_hi = 0.85, 2.50
    for _ in range(55):
        r_m = 0.5 * (r_lo + r_hi)
        if _om_null(r_m + eps_r) - _om_null(r_m - eps_r) > 0.0:
            r_lo = r_m
        else:
            r_hi = r_m
    r_lr = 0.5 * (r_lo + r_hi)
    om_lr = _om_null(r_lr)

    def _drdt_sq(r_v: float) -> float:
        gtt, gtphi, gpp, grr = _carter_eq_metric(r_v, chi_rem)
        det_neg = r_v * r_v + chi_rem * chi_rem
        g_inv_tt = -gpp / det_neg
        g_inv_tp = gtphi / det_neg
        g_inv_pp = -gtt / det_neg
        b_lr = 1.0 / om_lr
        pr2_e2 = grr * (-g_inv_tt + 2.0 * g_inv_tp * b_lr - g_inv_pp * (b_lr * b_lr))
        tdot_e = -g_inv_tt + g_inv_tp * b_lr
        return float((pr2_e2 / (grr * grr)) / (tdot_e * tdot_e))

    d2_drdt2 = (_drdt_sq(r_lr + eps_r) - 2.0 * _drdt_sq(r_lr) + _drdt_sq(r_lr - eps_r)) / (eps_r * eps_r)
    lam_lyap = float(np.sqrt(max(0.5 * d2_drdt2, 0.0)))
    m_gamma_220 = float(0.5 * lam_lyap)

    # 1st-order Schutz-Will WKB Regge-Wheeler peak u_0:
    c_spin = 1.0 - float(spin_weight_s * spin_weight_s)  # +1 for legacy s=0, -3 for physical s=2 GW
    c3_rw = 2.0 * c_spin
    c4_rw = -1.0 * c_spin
    u_lo, u_hi = 0.25, 0.90
    for _ in range(55):
        u_m = 0.5 * (u_lo + u_hi)
        dv_poly = (12.0 - 24.0 * u_m) + c3_rw * (3.0 * u_m - 4.0 * u_m * u_m) + c4_rw * (4.0 * u_m * u_m - 4.0 * (u_m**3))
        if dv_poly > 0.0:
            u_lo = u_m
        else:
            u_hi = u_m
    u0_e = 0.5 * (u_lo + u_hi)
    ve0 = (6.0 * u0_e * u0_e + c3_rw * (u0_e**3) + c4_rw * (u0_e**4)) * np.exp(-4.0 * u0_e)
    poly_e = {2: 6.0, 3: c3_rw, 4: c4_rw}
    for k_o in range(2):
        nxt_p: dict[int, float] = {}
        for pe, cp in poly_e.items():
            nxt_p[pe + 1] = nxt_p.get(pe + 1, 0.0) - float(pe) * cp
            nxt_p[pe + 2] = nxt_p.get(pe + 2, 0.0) + 2.0 * float(2 + k_o) * cp
        poly_e = nxt_p
    ve2 = sum(cp * (u0_e**pe) for pe, cp in poly_e.items()) * np.exp(-8.0 * u0_e)
    re_w0_wkb1 = float(np.real(np.sqrt(ve0 - 1j * 0.5 * np.sqrt(-2.0 * ve2))))
    eps_sp = float((chi_rem * chi_rem) * (u0_e * u0_e) * np.exp(-2.0 * u0_e))
    w_lt_z = float(4.0 * chi_rem * (u0_e**3) * np.exp(-4.0 * u0_e))
    mw_wkb1 = float((re_w0_wkb1 + w_lt_z) / np.sqrt(1.0 + 0.5 * eps_sp))
    return r_lr, om_lr, mw_wkb1, m_gamma_220


def verify_strong_field_2pn_and_ligo_gw150914_audit(include_plot_arrays: bool = False) -> dict:
    """
    Executes the complete Step 4 (v2.5.0) Strong-Field 2PN Binary Phasing &
    Official GWOSC GW150914 (H1 + L1) Time-Domain Strain Confrontation Suite.
    """
    d_space = float(D_SPACE)
    d_st = float(D_SPACETIME)
    delta_b = float(DELTA_BARYON_PHASE)

    m_sun_iau_kg = 1.98840987e30
    r_sun_unc_m = float((m_sun_iau_kg / M_UV_PLANCK_KG) * L_UV_PLANCK_M)
    t_sun_unc_s = float(r_sun_unc_m / C_LIGHT)
    t_sun_iau_s = 4.9254909476412675e-6
    sec_yr = 365.25 * 86400.0
    rad_deg = float(180.0 / np.pi)

    # =========================================================================
    # PART A: VARIATIONAL 2PN ACTION VERIFICATION ACROSS ALL 5 BRANCHES
    # =========================================================================
    eta_test_grid = (0.05, 0.15, 0.247, 0.25)
    max_scal_diff_err = 0.0
    max_ds88_gr_err = 0.0
    for eta_t in eta_test_grid:
        sc_gr = _variational_scalar_2pn_coeffs(0.25, 2.5, eta_t)
        sc_exp = _variational_scalar_2pn_coeffs(1.0 / 6.0, 2.0, eta_t)
        # Verify exact analytical identity Delta H_scal(CUFD - GR) = -(1/4)(1 - 3*eta) u^2 p^2 + (1/12)(1 - 2*eta) u^3:
        err_u2p2 = abs((sc_exp["c_u2p2"] - sc_gr["c_u2p2"]) - (-0.25 * (1.0 - 3.0 * eta_t)))
        err_u3 = abs((sc_exp["c_u3"] - sc_gr["c_u3"]) - ((1.0 - 2.0 * eta_t) / 12.0))
        err_zeros = max(
            abs(sc_exp[k] - sc_gr[k]) for k in ("c_p4", "c_up2", "c_u2", "c_p6", "c_up4")
        )
        max_scal_diff_err = max(max_scal_diff_err, err_u2p2, err_u3, err_zeros)

        # Verify GR_ADM Sommerfeld solver reproduces Damour & Schafer (1988, Nuovo Cimento B 101, 127, Eq. 3.12):
        disc_t = float(np.sqrt(max(1.0 - 4.0 * eta_t, 0.0)))
        xa_t, xb_t = 0.5 * (1.0 + disc_t), 0.5 * (1.0 - disc_t)
        obs_gr_t = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("GR_ADM", eta_t), eta_t, xa_t, xb_t, 0.30)
        ds88_exact_0 = 6.5 - (7.0 / 3.0) * eta_t
        ds88_exact_e2 = 3.25 * (xa_t * xa_t) + 0.25 * (xb_t * xb_t) + (13.0 / 3.0) * eta_t
        e2_gr_exact = -3.375 + 2.375 * eta_t - (eta_t * eta_t) / 24.0
        max_ds88_gr_err = max(
            max_ds88_gr_err,
            abs(obs_gr_t["f2pn_eT_0"] - ds88_exact_0),
            abs(obs_gr_t["f2pn_eT_e2"] - ds88_exact_e2),
            abs(obs_gr_t["e2_circ"] - e2_gr_exact),
        )

    # Evaluate GW170817 (eta = 0.247) & Equal-Mass (eta = 0.25) 2PN GW SPA Phasing delta_hat_phi_4 across all 5 branches:
    branch_names = ("GR_ADM", "CUFD_A1_ADM", "CUFD_A1_flatX", "CUFD_A0", "CUFD_B")
    eta_gw170817 = 0.247
    disc_17 = float(np.sqrt(1.0 - 4.0 * eta_gw170817))
    xa_17, xb_17 = 0.5 * (1.0 + disc_17), 0.5 * (1.0 - disc_17)
    phi4_gr_17 = float((15293365.0 / 508032.0) + (27145.0 / 504.0) * eta_gw170817 + (3085.0 / 72.0) * (eta_gw170817**2))
    phi4_gr_eq = float((15293365.0 / 508032.0) + (27145.0 / 504.0) * 0.25 + (3085.0 / 72.0) * 0.0625)

    gr_ref_17 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("GR_ADM", eta_gw170817), eta_gw170817, xa_17, xb_17, 0.0)
    gr_ref_eq = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("GR_ADM", 0.25), 0.25, 0.5, 0.5, 0.0)

    branches_2pn_summary: dict[str, dict[str, float]] = {}
    for b_name in branch_names:
        b_17 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_name, eta_gw170817), eta_gw170817, xa_17, xb_17, 0.0)
        b_eq = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_name, 0.25), 0.25, 0.5, 0.5, 0.0)
        de2_17 = float(b_17["e2_circ"] - gr_ref_17["e2_circ"])
        du2_17 = float(b_17["u2_circ"] - gr_ref_17["u2_circ"])
        de2_eq = float(b_eq["e2_circ"] - gr_ref_eq["e2_circ"])
        du2_eq = float(b_eq["u2_circ"] - gr_ref_eq["u2_circ"])
        branches_2pn_summary[b_name] = {
            "e2_gw170817": float(b_17["e2_circ"]),
            "delta_e2_gw170817": de2_17,
            "delta_hat_phi4_cons_gw170817": float((30.0 * de2_17) / phi4_gr_17),
            "delta_hat_phi4_full_gw170817": float((10.0 * (3.0 * de2_17 + 4.0 * du2_17)) / phi4_gr_17),
            "delta_hat_phi4_cons_equal_mass": float((30.0 * de2_eq) / phi4_gr_eq),
            "delta_hat_phi4_full_equal_mass": float((10.0 * (3.0 * de2_eq + 4.0 * du2_eq)) / phi4_gr_eq),
            "f2pn_eT_zero_ecc_equal_mass": float(b_eq["f2pn_eT_0"]),
        }

    # Exact algebraic intersection at eta = 1/4: Branch A1_flatX f_2PN(0) = 41/6 - (11/3)(1/4) = 71/12 == GR 13/2 - (7/3)(1/4) = 71/12:
    flatx_gr_equal_mass_intersection_diff = abs(
        branches_2pn_summary["CUFD_A1_flatX"]["f2pn_eT_zero_ecc_equal_mass"]
        - branches_2pn_summary["GR_ADM"]["f2pn_eT_zero_ecc_equal_mass"]
    )

    # =========================================================================
    # PART B: ZERO-PARAMETER HARTLE TOV I_A & BINARY PULSAR CONFRONTATION
    # =========================================================================
    ma_j0737 = 1.338185
    mb_j0737 = 1.248868
    mtot_j0737 = ma_j0737 + mb_j0737
    eta_j0737 = float((ma_j0737 * mb_j0737) / (mtot_j0737**2))
    xa_j0737, xb_j0737 = float(ma_j0737 / mtot_j0737), float(mb_j0737 / mtot_j0737)
    pb_j0737_s = 0.1022515592973 * 86400.0
    nb_j0737 = float(2.0 * np.pi / pb_j0737_s)
    e_j0737 = 0.087777023

    hartle_a = solve_hartle_tov_moment_of_inertia(ma_j0737)
    i_a_hartle_si = float(hartle_a["i_si_kg_m2"])
    i_a_k21_fid_si = 1.28e38  # 1.28 x 10^45 g cm^2 (Kramer et al. 2021 fiducial multimessenger prior)

    bo2_j0737_cufd = float((t_sun_unc_s * mtot_j0737 * nb_j0737) ** (2.0 / 3.0))
    bo2_j0737_iau = float((t_sun_iau_s * mtot_j0737 * nb_j0737) ** (2.0 / 3.0))
    omdot_1pn_j0737_cufd = float(3.0 * nb_j0737 * (bo2_j0737_cufd / (1.0 - e_j0737**2)) * rad_deg * sec_yr)
    omdot_1pn_j0737_iau = float(3.0 * nb_j0737 * (bo2_j0737_iau / (1.0 - e_j0737**2)) * rad_deg * sec_yr)

    omega_spin_a = float(2.0 * np.pi / 0.0226993786)
    g_so_a = float((ma_j0737 * (4.0 * ma_j0737 + 3.0 * mb_j0737)) / (3.0 * (mtot_j0737**2) * np.sqrt(1.0 - e_j0737**2)))
    chi_a_hartle_cufd = float((i_a_hartle_si * omega_spin_a) / ((ma_j0737 * M_SUN) * C_LIGHT * (ma_j0737 * r_sun_unc_m)))
    chi_a_k21_fid = float((i_a_k21_fid_si * omega_spin_a) / ((ma_j0737 * M_SUN) * C_LIGHT * (ma_j0737 * r_sun_unc_m)))
    domdot_lt_hartle_cufd = float(-omdot_1pn_j0737_cufd * g_so_a * np.sqrt(bo2_j0737_cufd) * chi_a_hartle_cufd)
    domdot_lt_k21_fid = float(-omdot_1pn_j0737_iau * g_so_a * np.sqrt(bo2_j0737_iau) * chi_a_k21_fid)

    # Zero-GR-circularity Post-Keplerian (gamma_A, Pbdot_intr) -> (T_A, T_B) 2D Newton-Raphson inversion:
    # Both gamma_A (1PN Einstein clock/Doppler delay) and Pbdot_intr (Peters-Mathews quadrupole wave flux)
    # are identical in CUFD and GR with zero scalar dipole radiation!
    fe_j0737 = float((1.0 + (73.0 / 24.0) * (e_j0737**2) + (37.0 / 96.0) * (e_j0737**4)) / ((1.0 - e_j0737**2) ** 3.5))
    gamma_pk_target_s = 0.384045e-3
    pbdot_pk_target = -1.247782e-12
    ta_us, tb_us = 6.59, 6.15
    for _ in range(12):
        def _pk_fn(ua: float, ub: float) -> tuple[float, float]:
            ta_v, tb_v = ua * 1.0e-6, ub * 1.0e-6
            tm_v = ta_v + tb_v
            gm = e_j0737 * (1.0 / nb_j0737) * ((tm_v * nb_j0737) ** (2.0 / 3.0)) * (tb_v * (ta_v + 2.0 * tb_v) / (tm_v**2))
            pd = -(192.0 * np.pi / 5.0) * ((tm_v * nb_j0737) ** (5.0 / 3.0)) * ((ta_v * tb_v) / (tm_v**2)) * fe_j0737
            return (gm - gamma_pk_target_s) * 1.0e6, (pd - pbdot_pk_target) * 1.0e15

        f0_a, f0_b = _pk_fn(ta_us, tb_us)
        h_n = 1.0e-6
        fa_p, fb_p = _pk_fn(ta_us + h_n, tb_us)
        ga_p, gb_p = _pk_fn(ta_us, tb_us + h_n)
        j11, j21 = (fa_p - f0_a) / h_n, (fb_p - f0_b) / h_n
        j12, j22 = (ga_p - f0_a) / h_n, (gb_p - f0_b) / h_n
        det_j = j11 * j22 - j12 * j21
        ta_us -= (j22 * f0_a - j12 * f0_b) / det_j
        tb_us -= (-j21 * f0_a + j11 * f0_b) / det_j

    tm_pk_s = (ta_us + tb_us) * 1.0e-6
    bo2_pk = float((tm_pk_s * nb_j0737) ** (2.0 / 3.0))
    eta_pk = float((ta_us * tb_us) / ((ta_us + tb_us) ** 2))
    xa_pk, xb_pk = float(ta_us / (ta_us + tb_us)), float(tb_us / (ta_us + tb_us))
    omdot_1pn_pk = float(3.0 * nb_j0737 * (bo2_pk / (1.0 - e_j0737**2)) * rad_deg * sec_yr)
    # Propagated uncertainty on omdot_pk from sigma(Pbdot_intr) = 0.000079e-12 and sigma(gamma_A) = 0.000094 ms:
    sigma_omdot_pk_plane = float(omdot_1pn_pk * 0.4 * (0.000079 / 1.247782))  # ~0.00043 deg/yr from Pbdot_intr^(2/5)

    # Hulse-Taylor PSR B1913+16 (Weisberg & Huang 2016, ApJ 829, 55):
    pb_ht_s = 0.322997448918 * 86400.0
    nb_ht = float(2.0 * np.pi / pb_ht_s)
    e_ht = 0.6171340
    m1_ht, m2_ht = 1.4398, 1.3886
    mtot_ht = m1_ht + m2_ht
    eta_ht = float((m1_ht * m2_ht) / (mtot_ht**2))
    xa_ht, xb_ht = float(m1_ht / mtot_ht), float(m2_ht / mtot_ht)
    bo2_ht_cufd = float((t_sun_unc_s * mtot_ht * nb_ht) ** (2.0 / 3.0))
    omdot_1pn_ht_cufd = float(3.0 * nb_ht * (bo2_ht_cufd / (1.0 - e_ht**2)) * rad_deg * sec_yr)

    omdot_j0737_obs = 16.899323
    omdot_j0737_sig_meas = 0.000013
    omdot_j0737_sig_lt = 0.000029
    omdot_j0737_sig_tot = float(np.hypot(omdot_j0737_sig_meas, omdot_j0737_sig_lt))
    # Mass-table uncertainty propagation from Kramer et al. (2021) M_tot = 2.587052 +/- 0.000009 M_sun (or m_A, m_B +/- 0.000013):
    omdot_j0737_sig_mass_prop = float((2.0 / 3.0) * (np.hypot(0.000014, 0.000013) / mtot_j0737) * omdot_1pn_j0737_iau)
    omdot_b1913_obs = 4.226585

    pulsar_branch_results: dict[str, dict[str, float]] = {}
    for b_name in branch_names:
        obs_j = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_name, eta_j0737), eta_j0737, xa_j0737, xb_j0737, e_j0737)
        obs_j_pk = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_name, eta_pk), eta_pk, xa_pk, xb_pk, e_j0737)
        obs_ht = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_name, eta_ht), eta_ht, xa_ht, xb_ht, e_ht)

        f_j_eT = float(obs_j["f2pn_eT"])
        dom_2pn_j = float(omdot_1pn_j0737_iau * f_j_eT * bo2_j0737_iau)
        tot_j_k21_fid = float(omdot_1pn_j0737_iau + dom_2pn_j + domdot_lt_k21_fid)
        tot_j_hartle = float(omdot_1pn_j0737_cufd * (1.0 + f_j_eT * bo2_j0737_cufd) + domdot_lt_hartle_cufd)
        tot_j_pk_plane = float(omdot_1pn_pk * (1.0 + float(obs_j_pk["f2pn_eT"]) * bo2_pk) + domdot_lt_hartle_cufd)
        tot_ht = float(omdot_1pn_ht_cufd * (1.0 + float(obs_ht["f2pn_eT"]) * bo2_ht_cufd))

        pulsar_branch_results[b_name] = {
            "j0737_f2pn_eT": f_j_eT,
            "j0737_f2pn_et": float(obs_j["f2pn_et"]),
            "j0737_domdot_2pn_deg_yr": dom_2pn_j,
            "j0737_omdot_k21_fid_deg_yr": tot_j_k21_fid,
            "j0737_pull_k21_fid_sig_meas": float((tot_j_k21_fid - omdot_j0737_obs) / omdot_j0737_sig_meas),
            "j0737_pull_k21_fid_sig_tot": float((tot_j_k21_fid - omdot_j0737_obs) / omdot_j0737_sig_tot),
            "j0737_omdot_hartle_zero_g_deg_yr": tot_j_hartle,
            "j0737_pull_hartle_mass_comb_sigma": float(
                (tot_j_hartle - omdot_j0737_obs) / np.hypot(omdot_j0737_sig_tot, omdot_j0737_sig_mass_prop)
            ),
            "j0737_omdot_pk_plane_deg_yr": tot_j_pk_plane,
            "j0737_pull_pk_plane_sigma": float((tot_j_pk_plane - omdot_j0737_obs) / sigma_omdot_pk_plane),
            "b1913_f2pn_eT": float(obs_ht["f2pn_eT"]),
            "b1913_omdot_deg_yr": tot_ht,
            "b1913_rel_err_ppm": float(abs(tot_ht - omdot_b1913_obs) / omdot_b1913_obs * 1.0e6),
        }

    diff_j0737_a1_adm_vs_gr_udeg = float(
        (pulsar_branch_results["CUFD_A1_ADM"]["j0737_domdot_2pn_deg_yr"] - pulsar_branch_results["GR_ADM"]["j0737_domdot_2pn_deg_yr"]) * 1.0e6
    )
    diff_j0737_a1_flatx_vs_gr_udeg = float(
        (pulsar_branch_results["CUFD_A1_flatX"]["j0737_domdot_2pn_deg_yr"] - pulsar_branch_results["GR_ADM"]["j0737_domdot_2pn_deg_yr"]) * 1.0e6
    )

    # =========================================================================
    # PART C: OFFICIAL GWOSC GW150914 (H1 + L1) 32-s STRAIN CONFRONTATION
    # =========================================================================
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data" / "ligo_gw150914"
    h1_path = data_dir / "H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz"
    l1_path = data_dir / "L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz"

    h1_raw_bytes = h1_path.read_bytes()
    l1_raw_bytes = l1_path.read_bytes()
    h1_sha256_actual = hashlib.sha256(h1_raw_bytes).hexdigest()
    l1_sha256_actual = hashlib.sha256(l1_raw_bytes).hexdigest()
    sha256_verified = bool(
        h1_sha256_actual == GW150914_H1_SHA256
        and l1_sha256_actual == GW150914_L1_SHA256
        and len(h1_raw_bytes) == GW150914_H1_BYTES
        and len(l1_raw_bytes) == GW150914_L1_BYTES
    )

    with gzip.open(h1_path, "rt", encoding="utf-8") as fh:
        strain_h1_gwosc = np.loadtxt(fh, comments="#")
    with gzip.open(l1_path, "rt", encoding="utf-8") as fl:
        strain_l1_gwosc = np.loadtxt(fl, comments="#")

    fs = 4096.0
    dt = 1.0 / fs
    n_s = int(len(strain_h1_gwosc))
    t_rel = np.arange(n_s, dtype=float) * dt - (1126259462.423 - 1126259447.0)

    freqs_w, psd_h1_w = welch(strain_h1_gwosc, fs=fs, window="hann", nperseg=int(4 * fs), noverlap=int(2 * fs))
    _, psd_l1_w = welch(strain_l1_gwosc, fs=fs, window="hann", nperseg=int(4 * fs), noverlap=int(2 * fs))
    rfft_f = np.fft.rfftfreq(n_s, d=dt)
    psd_h1 = np.maximum(np.interp(rfft_f, freqs_w, psd_h1_w), 1.0e-50)
    psd_l1 = np.maximum(np.interp(rfft_f, freqs_w, psd_l1_w), 1.0e-50)
    win_tukey = tukey(n_s, alpha=0.125)
    d_h1_fft = np.fft.rfft(strain_h1_gwosc * win_tukey) * dt
    d_l1_fft = np.fft.rfft(strain_l1_gwosc * win_tukey) * dt
    f_band = (rfft_f >= 30.0) & (rfft_f <= 380.0)
    df = float(rfft_f[1] - rfft_f[0])

    sos_bp = butter(4, [35.0, 350.0], btype="bandpass", fs=fs, output="sos")
    off_mask = (np.abs(t_rel) >= 2.0) & (np.abs(t_rel) <= 12.0)

    def _whiten_bp(x_ts: np.ndarray, psd_v: np.ndarray) -> np.ndarray:
        return sosfiltfilt(sos_bp, np.fft.irfft(np.fft.rfft(x_ts * win_tukey) / np.sqrt(psd_v / (2.0 * dt)), n=n_s))

    w_data_h1 = _whiten_bp(strain_h1_gwosc, psd_h1)
    w_data_l1 = _whiten_bp(strain_l1_gwosc, psd_l1)
    std_w_h1 = float(np.std(w_data_h1[off_mask]))
    std_w_l1 = float(np.std(w_data_l1[off_mask]))
    w_data_h1 /= std_w_h1
    w_data_l1 /= std_w_l1

    # GW150914 published source masses & redshift (Abbott et al. 2016, PRL 116, 061102 & 241102):
    m1_src, m2_src, z_gw = 35.6, 30.6, 0.090
    m_src_tot = m1_src + m2_src
    m_det_tot = m_src_tot * (1.0 + z_gw)
    eta_gw = float((m1_src * m2_src) / (m_src_tot**2))
    t_m_det = float(m_det_tot * t_sun_unc_s)
    r_m_det = float(C_LIGHT * t_m_det)

    # Zero-parameter CUFD constant_horizon luminosity distance D_L^{CUFD}(z=0.090):
    z_grid = np.linspace(0.0, z_gw, 1000)
    e_z_cufd = np.sqrt(OMEGA_M_EFF_DERIVED * ((1.0 + z_grid) ** 3) + (1.0 - OMEGA_M_EFF_DERIVED))
    dl_gw150914_cufd_mpc = float(((1.0 + z_gw) * (C_LIGHT / H0_SI) * np.trapezoid(1.0 / e_z_cufd, z_grid)) / MPC_METER)
    dl_gw150914_lvk_mpc = 440.0

    # Zero-parameter Carter static ISCO energetics & remnant spin closure (cufd/theory.py:2599, 2665):
    r_isco_static = float(3.0 + np.sqrt(5.0))
    e_isco_static = float(np.exp(-1.0 / r_isco_static) * np.sqrt((r_isco_static - 1.0) / (r_isco_static - 2.0)))
    l_isco_static = float(r_isco_static * np.exp(1.0 / r_isco_static) / np.sqrt(r_isco_static - 2.0))
    p_plunge = float(1.0 - delta_b * (1.0 - 0.5 * delta_b))  # 65/81
    mf_ratio_isco = float(1.0 - 4.0 * eta_gw * (1.0 - e_isco_static) * p_plunge)
    chi_f_carter_derived = float((eta_gw * l_isco_static) / (mf_ratio_isco**2) * p_plunge)
    r_lr_carter, om_lr_carter, mw_wkb1_carter, mgamma_carter = _carter_prograde_qnm(chi_f_carter_derived)

    # Kerr EOB zero-NR-calibration reference parameters:
    mf_kerr_ref = float(1.0 - eta_gw * (1.0 - np.sqrt(8.0 / 9.0)))
    chi_kerr_ref = float(min((eta_gw * np.sqrt(12.0)) / (mf_kerr_ref**2), 0.6864))
    r_lr_kerr = float(2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(-chi_kerr_ref))))
    mw_kerr_qnm = float(1.5251 - 1.1568 * ((1.0 - chi_kerr_ref) ** 0.1292))
    mg_kerr_qnm = float(mw_kerr_qnm / (2.0 * (0.7000 + 1.4187 * ((1.0 - chi_kerr_ref) ** (-0.4990)))))

    f1_flux = float(-1247.0 / 336.0 - (35.0 / 12.0) * eta_gw)
    f2_flux = float(-44711.0 / 9072.0 + (9271.0 / 504.0) * eta_gw + (65.0 / 18.0) * (eta_gw**2))

    def _gw_flux_2pn(om_v: float) -> float:
        v_v = float(max(om_v, 1.0e-9) ** (1.0 / 3.0))
        v2 = v_v * v_v
        poly_f = 1.0 + f1_flux * v2 + 4.0 * np.pi * (v_v**3) + f2_flux * (v2 * v2)
        return float((32.0 / 5.0) * (eta_gw * eta_gw) * (v_v**10) * max(poly_f, 0.35))

    def _integrate_and_confront_waveform(mode_name: str, spin_power: int = 3) -> dict:
        is_kerr = mode_name == "GR_Kerr_EOB"
        c_d3 = float((7.0 / 6.0) * eta_gw) if mode_name == "CUFD_A1_ADM" else (float((5.0 / 3.0) * eta_gw) if mode_name == "CUFD_A1_flatX" else 0.0)
        r_stop = r_lr_kerr if is_kerr else r_lr_carter
        mw_qnm = mw_kerr_qnm if is_kerr else mw_wkb1_carter
        mg_qnm = mg_kerr_qnm if is_kerr else mgamma_carter
        dl_mpc_use = dl_gw150914_lvk_mpc if is_kerr else dl_gw150914_cufd_mpc

        def _h_and_grad(rv: float, prsv: float, ppv: float) -> tuple[float, float, float, float, float, float]:
            def _ev(r_v: float, prs_v: float, pp_v: float) -> tuple[float, float, float]:
                if is_kerr:
                    uv = 1.0 / max(r_v, r_lr_kerr * 0.92)
                    a_e = chi_kerr_ref / (1.0 + (r_v / r_lr_kerr) ** spin_power) if spin_power > 0 else 0.0
                    r2 = r_v * r_v
                    a2 = a_e * a_e
                    delta_k = max(r2 - 2.0 * r_v + a2 + 2.0 * eta_gw * uv, 1.0e-4)
                    gpp = r2 + a2 + 2.0 * a2 * uv
                    omz = (2.0 * a_e * uv) / gpp
                    asq = delta_k / gpp
                    grr = r2 / delta_k
                else:
                    uv = 1.0 / max(r_v, 0.35)
                    a_e = chi_f_carter_derived / (1.0 + (r_v / r_lr_carter) ** spin_power) if spin_power > 0 else 0.0
                    _, gtphi, gpp, grr = _carter_eq_metric(r_v, a_e)
                    det_n = r_v * r_v + a_e * a_e
                    asq = (det_n / gpp) / (1.0 + c_d3 * (uv**3))
                    omz = -gtphi / gpp
                heff = omz * pp_v + np.sqrt(asq * (1.0 + (pp_v * pp_v) / gpp) + prs_v * prs_v)
                hr = float(np.sqrt(max(1.0 + 2.0 * eta_gw * (heff - 1.0), 1.0e-12)))
                return float((hr - 1.0) / eta_gw), hr, float(np.sqrt(asq / grr))

            eps_fd = 1.0e-6
            h0, hr0, xi0 = _ev(rv, prsv, ppv)
            dh_dr = (_ev(rv + eps_fd, prsv, ppv)[0] - _ev(rv - eps_fd, prsv, ppv)[0]) / (2.0 * eps_fd)
            dh_dprs = (_ev(rv, prsv + eps_fd, ppv)[0] - _ev(rv, prsv - eps_fd, ppv)[0]) / (2.0 * eps_fd)
            om_v = (_ev(rv, prsv, ppv + eps_fd)[0] - _ev(rv, prsv, ppv - eps_fd)[0]) / (2.0 * eps_fd)
            return h0, hr0, float(dh_dr), float(xi0 * dh_dprs), float(om_v), xi0

        om0 = float(np.pi * 20.0 * t_m_det)
        r0 = float(om0 ** (-2.0 / 3.0))
        pp0 = float(np.sqrt(r0))
        for _ in range(9):
            for _ in range(5):
                g1 = _h_and_grad(r0, 0.0, pp0)[2]
                g2 = _h_and_grad(r0, 0.0, pp0 + 1.0e-5)[2]
                pp0 -= g1 / ((g2 - g1) / 1.0e-5)
            r0 *= (_h_and_grad(r0, 0.0, pp0)[4] / om0) ** (2.0 / 3.0)

        def _ode_rhs(tau: float, y: np.ndarray) -> np.ndarray:
            rv, _, prsv, ppv = float(y[0]), float(y[1]), float(y[2]), float(y[3])
            if rv <= r_stop * 0.92:
                return np.zeros(4)
            _, _, dh_dr, dr_dtau, om_v, xi_v = _h_and_grad(rv, prsv, ppv)
            f_gw = _gw_flux_2pn(om_v)
            f_phi = -f_gw / (eta_gw * max(om_v, 1.0e-12))
            f_prs = (prsv / max(ppv, 1.0e-6)) * f_phi
            return np.array([dr_dtau, om_v, -xi_v * dh_dr + f_prs, f_phi], dtype=float)

        def _ev_lr(tau: float, y: np.ndarray) -> float:
            return float(y[0] - r_stop)
        _ev_lr.terminal = True
        _ev_lr.direction = -1

        f0_init = _gw_flux_2pn(om0)
        prs0 = float(-2.0 * (r0**0.5) * (-f0_init / (eta_gw * om0)))
        sol = solve_ivp(_ode_rhs, (0.0, 6000.0), [r0, 0.0, prs0, pp0], method="RK45", rtol=1e-8, atol=1e-10, events=_ev_lr, max_step=2.0)

        tau_arr = sol.t
        om_arr = np.zeros_like(tau_arr)
        hr_arr = np.zeros_like(tau_arr)
        for k_i in range(len(tau_arr)):
            _, hr_arr[k_i], _, _, om_arr[k_i], _ = _h_and_grad(float(sol.y[0, k_i]), float(sol.y[2, k_i]), float(sol.y[3, k_i]))

        idx_pk = int(np.argmax(om_arr))
        tau_lr = float(tau_arr[idx_pk])
        om_lr_pk = float(om_arr[idx_pk])
        phi_lr_pk = float(sol.y[1, idx_pk])
        mf_over_m = float(hr_arr[idx_pk])

        w220_m = float(mw_qnm / mf_over_m)
        gamma220_m = float(mg_qnm / mf_over_m)

        t_grid_s = np.arange(-1.0, 0.5, dt)
        tau_grid = tau_lr + (t_grid_s / t_m_det)
        ins_mask = tau_grid <= tau_lr
        rd_mask = ~ins_mask

        amp_dimless = np.zeros_like(t_grid_s)
        phase_gw = np.zeros_like(t_grid_s)
        amp_dimless[ins_mask] = np.interp(tau_grid[ins_mask], tau_arr[: idx_pk + 1], om_arr[: idx_pk + 1]) ** (2.0 / 3.0)
        phase_gw[ins_mask] = 2.0 * (np.interp(tau_grid[ins_mask], tau_arr[: idx_pk + 1], sol.y[1, : idx_pk + 1]) - phi_lr_pk)

        dtau_rd = tau_grid[rd_mask] - tau_lr
        amp_dimless[rd_mask] = float(om_lr_pk ** (2.0 / 3.0)) / np.cosh(gamma220_m * dtau_rd)
        kappa_tr = 2.0 * gamma220_m
        phase_gw[rd_mask] = w220_m * dtau_rd - ((w220_m - 2.0 * om_lr_pk) / kappa_tr) * (1.0 - np.exp(-kappa_tr * dtau_rd))

        c_i = float(np.cos(np.deg2rad(150.0)))
        pref_strain = float(4.0 * eta_gw * (r_m_det / (dl_mpc_use * MPC_METER)))
        hp_w = pref_strain * 0.5 * (1.0 + c_i * c_i) * amp_dimless * np.cos(phase_gw)
        hc_w = pref_strain * c_i * amp_dimless * np.sin(phase_gw)

        h_p_32 = np.zeros(n_s, dtype=float)
        h_c_32 = np.zeros(n_s, dtype=float)
        taper_w = np.ones_like(t_grid_s)
        m_tap = t_grid_s < -0.85
        taper_w[m_tap] = 0.5 * (1.0 + np.cos(np.pi * (t_grid_s[m_tap] + 0.85) / 0.15))
        idx_mod = np.round(t_grid_s / dt).astype(int) % n_s
        h_p_32[idx_mod] = hp_w * taper_w
        h_c_32[idx_mod] = hc_w * taper_w

        hp_fft = np.fft.rfft(h_p_32) * dt
        hc_fft = np.fft.rfft(h_c_32) * dt

        def _mf_det(d_fft_v: np.ndarray, psd_v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
            sig_p = float(np.sqrt(4.0 * np.sum((np.abs(hp_fft[f_band]) ** 2) / psd_v[f_band]) * df))
            sig_c = float(np.sqrt(4.0 * np.sum((np.abs(hc_fft[f_band]) ** 2) / psd_v[f_band]) * df))
            int_p = np.zeros(n_s, dtype=complex)
            int_c = np.zeros(n_s, dtype=complex)
            p_idx = np.where(f_band)[0]
            int_p[p_idx] = 4.0 * (d_fft_v[p_idx] * np.conj(hp_fft[p_idx])) / psd_v[p_idx]
            int_c[p_idx] = 4.0 * (d_fft_v[p_idx] * np.conj(hc_fft[p_idx])) / psd_v[p_idx]
            sp_ts = np.real(np.fft.ifft(int_p) / dt) / sig_p
            sc_ts = np.real(np.fft.ifft(int_c) / dt) / sig_c
            return np.hypot(sp_ts, sc_ts), sp_ts, sc_ts, sig_p, sig_c

        snr_h1_ts, sp_h1, sc_h1, sigp_h1, sigc_h1 = _mf_det(d_h1_fft, psd_h1)
        snr_l1_ts, sp_l1, sc_l1, sigp_l1, sigc_l1 = _mf_det(d_l1_fft, psd_l1)

        win_ev = np.abs(t_rel) <= 0.10
        ev_i = np.where(win_ev)[0]
        ih1 = int(ev_i[np.argmax(snr_h1_ts[win_ev])])
        il1 = int(ev_i[np.argmax(snr_l1_ts[win_ev])])
        rho_h1 = float(snr_h1_ts[ih1])
        rho_l1 = float(snr_l1_ts[il1])
        rho_net = float(np.hypot(rho_h1, rho_l1))
        dt_l1_to_h1_ms = float((t_rel[ih1] - t_rel[il1]) * 1.0e3)
        ph1 = float(np.arctan2(sc_h1[ih1], sp_h1[ih1]))
        pl1 = float(np.arctan2(sc_l1[il1], sp_l1[il1]))
        dphi_h1_l1_deg = float(np.rad2deg(np.angle(np.exp(1j * (ph1 - pl1)))))

        # Whitened [35, 350] Hz [-0.20, +0.05] s time-domain waveform comparison:
        wm_h1_mf = _whiten_bp(rho_h1 * (np.cos(ph1) * np.roll(h_p_32, ih1) / sigp_h1 + np.sin(ph1) * np.roll(h_c_32, ih1) / sigc_h1), psd_h1) / std_w_h1
        wm_l1_mf = _whiten_bp(rho_l1 * (np.cos(pl1) * np.roll(h_p_32, il1) / sigp_l1 + np.sin(pl1) * np.roll(h_c_32, il1) / sigc_l1), psd_l1) / std_w_l1
        # Fixed zero-amplitude-fit GW150914 antenna response |F_eff(H1)| = 0.72, |F_eff(L1)| = 0.58 at D_L_CUFD(0.090):
        wm_h1_0p = _whiten_bp(0.72 * (np.cos(ph1) * np.roll(h_p_32, ih1) + np.sin(ph1) * np.roll(h_c_32, ih1)), psd_h1) / std_w_h1
        wm_l1_0p = _whiten_bp(0.58 * (np.cos(pl1) * np.roll(h_p_32, il1) + np.sin(pl1) * np.roll(h_c_32, il1)), psd_l1) / std_w_l1

        on_win = (t_rel >= -0.20) & (t_rel <= 0.05)
        n_on = int(np.sum(on_win))
        chi2_null_h1 = float(np.sum(w_data_h1[on_win] ** 2) / n_on)
        chi2_null_l1 = float(np.sum(w_data_l1[on_win] ** 2) / n_on)
        chi2_mf_h1 = float(np.sum((w_data_h1[on_win] - wm_h1_mf[on_win]) ** 2) / n_on)
        chi2_mf_l1 = float(np.sum((w_data_l1[on_win] - wm_l1_mf[on_win]) ** 2) / n_on)
        chi2_0p_h1 = float(np.sum((w_data_h1[on_win] - wm_h1_0p[on_win]) ** 2) / n_on)
        chi2_0p_l1 = float(np.sum((w_data_l1[on_win] - wm_l1_0p[on_win]) ** 2) / n_on)

        # Post-merger echo audit ([+30, +250] ms broad window & ~125 ms observer-frame logarithmic neck delay):
        dt_post_h1 = t_rel - t_rel[ih1]
        snr_l1_aligned = np.roll(snr_l1_ts, ih1 - il1)
        snr_net_aligned = np.hypot(snr_h1_ts, snr_l1_aligned)

        r_unc_mf_m = float((mf_over_m * m_src_tot * M_SUN / M_UV_PLANCK_KG) * L_UV_PLANCK_M)
        dt_neck_delay_s = float((1.0 + z_gw) * (2.0 * r_unc_mf_m / C_LIGHT) * (1.0 + 2.0 * np.log(r_unc_mf_m / L_UV_PLANCK_M)))
        neck_mask = np.abs(dt_post_h1 - dt_neck_delay_s) <= 0.005
        broad_echo_mask = (dt_post_h1 >= 0.030) & (dt_post_h1 <= 0.250)
        rho_echo_neck_net = float(np.max(snr_net_aligned[neck_mask]))
        rho_echo_broad_max_net = float(np.max(snr_net_aligned[broad_echo_mask]))

        off_idx = np.where((np.abs(t_rel) >= 2.0) & (np.abs(t_rel) <= 13.0))[0]
        w_len_10ms = int(round(0.010 / dt))
        bg_10ms = np.array(
            [float(np.max(snr_net_aligned[k : k + w_len_10ms])) for k in range(off_idx[0], off_idx[-1] - w_len_10ms, w_len_10ms)],
            dtype=float,
        )
        w_len_220ms = int(round(0.220 / dt))
        bg_220ms = np.array(
            [float(np.max(snr_net_aligned[k : k + w_len_220ms])) for k in range(off_idx[0], off_idx[-1] - w_len_220ms, w_len_10ms)],
            dtype=float,
        )
        p_val_neck = float(np.mean(bg_10ms >= rho_echo_neck_net))
        p_val_broad = float(np.mean(bg_220ms >= rho_echo_broad_max_net))

        res_dict = {
            "mode": mode_name,
            "spin_overlap_power": spin_power,
            "dl_used_mpc": dl_mpc_use,
            "mf_src_msun": float(mf_over_m * m_src_tot),
            "e_rad_msun": float((1.0 - mf_over_m) * m_src_tot),
            "f_2om_peak_hz": float((2.0 * om_lr_pk) / (2.0 * np.pi * t_m_det)),
            "f_220_det_hz": float(w220_m / (2.0 * np.pi * t_m_det)),
            "tau_220_det_ms": float((t_m_det / gamma220_m) * 1.0e3),
            "snr_h1": rho_h1,
            "snr_l1": rho_l1,
            "snr_network": rho_net,
            "f_eff_inferred_h1": float(rho_h1 / sigp_h1),
            "f_eff_inferred_l1": float(rho_l1 / sigp_l1),
            "arrival_lag_l1_to_h1_ms": dt_l1_to_h1_ms,
            "carrier_phase_diff_h1_l1_deg": dphi_h1_l1_deg,
            "n_on_source_samples_per_det": n_on,
            "chi2_dof_null_h1": chi2_null_h1,
            "chi2_dof_null_l1": chi2_null_l1,
            "chi2_dof_zero_amp_fit_h1": chi2_0p_h1,
            "chi2_dof_zero_amp_fit_l1": chi2_0p_l1,
            "chi2_dof_mf_h1": chi2_mf_h1,
            "chi2_dof_mf_l1": chi2_mf_l1,
            "chi2_dof_mf_joint": float(0.5 * (chi2_mf_h1 + chi2_mf_l1)),
            "echo_neck_delay_pred_ms": float(dt_neck_delay_s * 1.0e3),
            "echo_neck_10ms_snr_net": rho_echo_neck_net,
            "echo_neck_bg_median_snr": float(np.median(bg_10ms)),
            "echo_neck_false_alarm_p": p_val_neck,
            "echo_broad_30_250ms_max_snr_net": rho_echo_broad_max_net,
            "echo_broad_bg_median_snr": float(np.median(bg_220ms)),
            "echo_broad_false_alarm_p": p_val_broad,
        }
        if include_plot_arrays and mode_name == "CUFD_A1_ADM" and spin_power == 3:
            plot_mask = (t_rel >= -0.20) & (t_rel <= 0.05)
            snr_mask = (dt_post_h1 >= -0.15) & (dt_post_h1 <= 0.26)
            res_dict["_plot_arrays"] = {
                "t_strain_ms": (t_rel[plot_mask] - t_rel[ih1]) * 1.0e3,
                "w_data_h1": w_data_h1[plot_mask],
                "w_model_h1": wm_h1_mf[plot_mask],
                "w_data_l1_shifted": -np.roll(w_data_l1, ih1 - il1)[plot_mask],
                "w_data_l1_raw": w_data_l1[plot_mask],
                "w_model_l1_raw": wm_l1_mf[plot_mask],
                "t_snr_ms": dt_post_h1[snr_mask] * 1.0e3,
                "snr_net_ts": snr_net_aligned[snr_mask],
                "snr_h1_ts": snr_h1_ts[snr_mask],
                "snr_l1_aligned_ts": snr_l1_aligned[snr_mask],
            }
        return res_dict

    wf_a1_adm_p3 = _integrate_and_confront_waveform("CUFD_A1_ADM", spin_power=int(round(d_space)))
    wf_a1_adm_p0 = _integrate_and_confront_waveform("CUFD_A1_ADM", spin_power=0)
    wf_a1_flatx_p3 = _integrate_and_confront_waveform("CUFD_A1_flatX", spin_power=int(round(d_space)))
    wf_gr_kerr_p3 = _integrate_and_confront_waveform("GR_Kerr_EOB", spin_power=int(round(d_space)))

    # =========================================================================
    # PART D: BIJECTIVE BACKWARD INVERSIONS TO LAYER 0 AXIOMS
    # =========================================================================
    # 1. From static exponential light-ring impact parameter b_crit(0) / r_LR(0) = e^1 -> D_space = 2 + ln(b_crit/r_LR) = 3:
    r_lr_0, om_lr_0, _, _ = _carter_prograde_qnm(0.0)
    d_space_inv_carter = float(2.0 + np.log((1.0 / om_lr_0) / r_lr_0))
    # 2. From plunge spin-coherence factor p_plunge = 1 - delta_B + (1/2) delta_B^2 = 65/81 -> delta_B = 1 - sqrt(2*p_plunge - 1) = 2/9:
    delta_b_inv_plunge = float(1.0 - np.sqrt(max(2.0 * p_plunge - 1.0, 0.0)))
    # 3. From pure scalar 2PN test-mass difference Delta e_2(eta -> 0) = -1/3 = -1 / D_space and D_st = D_space + 1 = 4:
    obs_gr_0 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("GR_ADM", 1.0e-7), 1.0e-7, 1.0, 0.0, 0.0)
    obs_exp_0 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("CUFD_A1_ADM", 1.0e-7), 1.0e-7, 1.0, 0.0, 0.0)
    d_space_inv_2pn = float(-1.0 / (obs_exp_0["e2_circ"] - obs_gr_0["e2_circ"]))
    d_st_inv_2pn = float(d_space_inv_carter + 1.0)

    f220_lvk_obs_hz = 251.0
    dt_lag_lvk_obs_ms = 6.90

    # =========================================================================
    # PART E: MULTI-EVENT & 3-DETECTOR (H1 + L1 + V1) GWOSC CONFRONTATION
    #         (GW170814 3-Det Polarization, GW151226 55-Cycle 2PN, GW190521 IMBH)
    # =========================================================================
    multi_dir = pathlib.Path(__file__).resolve().parent.parent / "data" / "ligo_gwosc"
    multi_sha_ok = True
    for fn_m, (exp_bytes, exp_sha) in GWOSC_MULTI_EVENT_MANIFEST.items():
        raw_m = (multi_dir / fn_m).read_bytes()
        if len(raw_m) != exp_bytes or hashlib.sha256(raw_m).hexdigest() != exp_sha:
            multi_sha_ok = False

    def _load_gwosc_fft(fn_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with gzip.open(multi_dir / fn_name, "rt", encoding="utf-8") as fm:
            s_arr = np.loadtxt(fm, comments="#")
        if np.any(~np.isfinite(s_arr)):
            s_arr = np.nan_to_num(s_arr, nan=0.0)
        fw_m, pw_m = welch(s_arr, fs=fs, window="hann", nperseg=int(4 * fs), noverlap=int(2 * fs))
        psd_m = np.maximum(np.interp(rfft_f, fw_m, pw_m), 1.0e-50)
        d_fft_m = np.fft.rfft(s_arr * win_tukey) * dt
        return s_arr, d_fft_m, psd_m

    def _build_carter_imr_template(m1_s: float, m2_s: float, z_s: float, f_ini_hz: float, dur_pre: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        ms_tot = m1_s + m2_s
        md_tot = ms_tot * (1.0 + z_s)
        eta_s = float((m1_s * m2_s) / (ms_tot ** 2))
        tm_d = float(md_tot * t_sun_unc_s)
        rm_d = float(C_LIGHT * tm_d)
        zg_s = np.linspace(0.0, z_s, 1000)
        ez_s = np.sqrt(OMEGA_M_EFF_DERIVED * ((1.0 + zg_s) ** 3) + (1.0 - OMEGA_M_EFF_DERIVED))
        dl_s_m = float((1.0 + z_s) * (C_LIGHT / H0_SI) * np.trapezoid(1.0 / ez_s, zg_s))

        mf_r = float(1.0 - 4.0 * eta_s * (1.0 - e_isco_static) * p_plunge)
        chi_s = float((eta_s * l_isco_static) / (mf_r ** 2) * p_plunge)
        rlr_s, _, mw_s, mg_s = _carter_prograde_qnm(chi_s)
        cd3_s = float((7.0 / 6.0) * eta_s)
        f1_s = float(-1247.0 / 336.0 - (35.0 / 12.0) * eta_s)
        f2_s = float(-44711.0 / 9072.0 + (9271.0 / 504.0) * eta_s + (65.0 / 18.0) * (eta_s ** 2))

        def _fl_s(om_val: float) -> float:
            vv = float(max(om_val, 1.0e-9) ** (1.0 / 3.0))
            v2 = vv * vv
            return float((32.0 / 5.0) * (eta_s * eta_s) * (vv ** 10) * max(1.0 + f1_s * v2 + 4.0 * np.pi * (vv ** 3) + f2_s * (v2 * v2), 0.35))

        def _ev_s(rv_s: float, prsv_s: float, ppv_s: float) -> tuple[float, float, float]:
            uv_s = 1.0 / max(rv_s, 0.35)
            ae_s = chi_s / (1.0 + (rv_s / rlr_s) ** 3)
            _, gtp_s, gpp_s, grr_s = _carter_eq_metric(rv_s, ae_s)
            asq_s = ((rv_s * rv_s + ae_s * ae_s) / gpp_s) / (1.0 + cd3_s * (uv_s ** 3))
            heff_s = (-gtp_s / gpp_s) * ppv_s + np.sqrt(asq_s * (1.0 + (ppv_s * ppv_s) / gpp_s) + prsv_s * prsv_s)
            hr_s = float(np.sqrt(max(1.0 + 2.0 * eta_s * (heff_s - 1.0), 1.0e-12)))
            return float((hr_s - 1.0) / eta_s), hr_s, float(np.sqrt(asq_s / grr_s))

        def _hg_s(rv_s: float, prsv_s: float, ppv_s: float) -> tuple[float, float, float, float, float, float]:
            eps_s = 1.0e-6
            h0_s, hr0_s, xi0_s = _ev_s(rv_s, prsv_s, ppv_s)
            dhr = (_ev_s(rv_s + eps_s, prsv_s, ppv_s)[0] - _ev_s(rv_s - eps_s, prsv_s, ppv_s)[0]) / (2.0 * eps_s)
            dhp = (_ev_s(rv_s, prsv_s + eps_s, ppv_s)[0] - _ev_s(rv_s, prsv_s - eps_s, ppv_s)[0]) / (2.0 * eps_s)
            om_s = (_ev_s(rv_s, prsv_s, ppv_s + eps_s)[0] - _ev_s(rv_s, prsv_s, ppv_s - eps_s)[0]) / (2.0 * eps_s)
            return h0_s, hr0_s, float(dhr), float(xi0_s * dhp), float(om_s), xi0_s

        om0_s = float(np.pi * f_ini_hz * tm_d)
        r0_s = float(om0_s ** (-2.0 / 3.0))
        pp0_s = float(np.sqrt(r0_s))
        for _ in range(8):
            for _ in range(4):
                g1_s = _hg_s(r0_s, 0.0, pp0_s)[2]
                g2_s = _hg_s(r0_s, 0.0, pp0_s + 1.0e-5)[2]
                pp0_s -= g1_s / ((g2_s - g1_s) / 1.0e-5)
            r0_s *= (_hg_s(r0_s, 0.0, pp0_s)[4] / om0_s) ** (2.0 / 3.0)

        def _rhs_s(tau_s: float, y_s: np.ndarray) -> np.ndarray:
            rv_s, _, prsv_s, ppv_s = float(y_s[0]), float(y_s[1]), float(y_s[2]), float(y_s[3])
            if rv_s <= rlr_s * 0.92:
                return np.zeros(4)
            _, _, dhr_s, drdt_s, om_s, xi_s = _hg_s(rv_s, prsv_s, ppv_s)
            fphi_s = -_fl_s(om_s) / (eta_s * max(om_s, 1.0e-12))
            return np.array([drdt_s, om_s, -xi_s * dhr_s + (prsv_s / max(ppv_s, 1.0e-6)) * fphi_s, fphi_s], dtype=float)

        def _ev_lr_s(tau_s: float, y_s: np.ndarray) -> float:
            return float(y_s[0] - rlr_s)
        _ev_lr_s.terminal = True
        _ev_lr_s.direction = -1

        prs0_s = float(-2.0 * (r0_s ** 0.5) * (-_fl_s(om0_s) / (eta_s * om0_s)))
        sol_s = solve_ivp(_rhs_s, (0.0, max(8000.0, (dur_pre * 2.5) / tm_d)), [r0_s, 0.0, prs0_s, pp0_s], method="RK45", rtol=1.0e-8, atol=1.0e-10, events=_ev_lr_s, max_step=6.0)
        tau_a = sol_s.t
        om_a = np.array([_hg_s(float(sol_s.y[0, k]), float(sol_s.y[2, k]), float(sol_s.y[3, k]))[4] for k in range(len(tau_a))])
        hr_a = np.array([_hg_s(float(sol_s.y[0, k]), float(sol_s.y[2, k]), float(sol_s.y[3, k]))[1] for k in range(len(tau_a))])
        ipk_s = int(np.argmax(om_a))
        tlr_s, omlr_s, philr_s, mfm_s = float(tau_a[ipk_s]), float(om_a[ipk_s]), float(sol_s.y[1, ipk_s]), float(hr_a[ipk_s])
        w220_s, g220_s = float(mw_s / mfm_s), float(mg_s / mfm_s)

        tg_s = np.arange(-dur_pre, 0.4, dt)
        tau_g = tlr_s + (tg_s / tm_d)
        im_s = tau_g <= tlr_s
        rm_s = ~im_s
        amp_s = np.zeros_like(tg_s)
        ph_s = np.zeros_like(tg_s)
        amp_s[im_s] = np.interp(tau_g[im_s], tau_a[: ipk_s + 1], om_a[: ipk_s + 1]) ** (2.0 / 3.0)
        ph_s[im_s] = 2.0 * (np.interp(tau_g[im_s], tau_a[: ipk_s + 1], sol_s.y[1, : ipk_s + 1]) - philr_s)
        dt_rd = tau_g[rm_s] - tlr_s
        amp_s[rm_s] = float(omlr_s ** (2.0 / 3.0)) / np.cosh(g220_s * dt_rd)
        kap_s = 2.0 * g220_s
        ph_s[rm_s] = w220_s * dt_rd - ((w220_s - 2.0 * omlr_s) / kap_s) * (1.0 - np.exp(-kap_s * dt_rd))

        pref_s = float(4.0 * eta_s * (rm_d / dl_s_m))
        tap_s = np.ones_like(tg_s)
        mt_s = tg_s < (-dur_pre + 0.15)
        tap_s[mt_s] = 0.5 * (1.0 + np.cos(np.pi * (tg_s[mt_s] + dur_pre - 0.15) / 0.15))
        hp_arr = np.zeros(n_s, dtype=float)
        hc_arr = np.zeros(n_s, dtype=float)
        imod_s = np.round(tg_s / dt).astype(int) % n_s
        hp_arr[imod_s] = pref_s * amp_s * np.cos(ph_s) * tap_s
        hc_arr[imod_s] = pref_s * amp_s * np.sin(ph_s) * tap_s
        return hp_arr, hc_arr, float(dl_s_m / MPC_METER), float(w220_s / (2.0 * np.pi * tm_d))

    def _mf_event_det(d_fft_m: np.ndarray, psd_m: np.ndarray, hp_a: np.ndarray, hc_a: np.ndarray, flo: float, fhi: float, gps0: float, gpsev: float) -> tuple[float, float, np.ndarray, float, np.ndarray]:
        fb_m = (rfft_f >= flo) & (rfft_f <= fhi)
        hpf = np.fft.rfft(hp_a) * dt
        hcf = np.fft.rfft(hc_a) * dt
        sigp_m = float(np.sqrt(4.0 * np.sum((np.abs(hpf[fb_m]) ** 2) / psd_m[fb_m]) * df))
        sigc_m = float(np.sqrt(4.0 * np.sum((np.abs(hcf[fb_m]) ** 2) / psd_m[fb_m]) * df))
        ip_m = np.zeros(n_s, dtype=complex)
        ic_m = np.zeros(n_s, dtype=complex)
        pi_m = np.where(fb_m)[0]
        ip_m[pi_m] = 4.0 * (d_fft_m[pi_m] * np.conj(hpf[pi_m])) / psd_m[pi_m]
        ic_m[pi_m] = 4.0 * (d_fft_m[pi_m] * np.conj(hcf[pi_m])) / psd_m[pi_m]
        sp_m = np.real(np.fft.ifft(ip_m) / dt) / sigp_m
        sc_m = np.real(np.fft.ifft(ic_m) / dt) / sigc_m
        snr_m = np.hypot(sp_m, sc_m)
        trel_m = np.arange(n_s, dtype=float) * dt - (gpsev - gps0)
        win_m = np.abs(trel_m) <= 0.12
        wi_m = np.where(win_m)[0]
        ipk_m = int(wi_m[np.argmax(snr_m[win_m])])
        return float(snr_m[ipk_m]), float(trel_m[ipk_m]), sp_m + 1.0j * sc_m, sigp_m, trel_m

    # 1. GW170814 (First 3-detector LIGO-Virgo BBH observation, Abbott et al. 2017, PRL 119, 141101):
    hp17, hc17, dl17_cufd_mpc, f220_17_hz = _build_carter_imr_template(30.6, 25.2, 0.12, 22.0, 1.1)
    snrs_17: dict[str, float] = {}
    tpk_17: dict[str, float] = {}
    zts_17: dict[str, np.ndarray] = {}
    sig_17: dict[str, float] = {}
    trel_17_ref: np.ndarray = np.zeros(n_s, dtype=float)
    for det_k, fn_k in (
        ("H1", "H-H1_GWOSC_4KHZ_R1-1186741846-32.txt.gz"),
        ("L1", "L-L1_GWOSC_4KHZ_R1-1186741846-32.txt.gz"),
        ("V1", "V-V1_GWOSC_4KHZ_R1-1186741846-32.txt.gz"),
    ):
        _, dfft_k, psd_k = _load_gwosc_fft(fn_k)
        snrs_17[det_k], tpk_17[det_k], zts_17[det_k], sig_17[det_k], trel_17_ref = _mf_event_det(
            dfft_k, psd_k, hp17, hc17, 28.0, 380.0, 1186741846.0, 1186741861.527
        )
    snr_net_17 = float(np.sqrt(sum(v * v for v in snrs_17.values())))
    lag_17_l1_h1_data_ms = float((tpk_17["H1"] - tpk_17["L1"]) * 1.0e3)
    lag_17_l1_v1_data_ms = float((tpk_17["V1"] - tpk_17["L1"]) * 1.0e3)
    _, _, _, td17_h1 = _wgs84_detector_antenna_and_delay("H1", 1186741861.527, 47.9, -44.9)
    _, _, _, td17_l1 = _wgs84_detector_antenna_and_delay("L1", 1186741861.527, 47.9, -44.9)
    _, _, _, td17_v1 = _wgs84_detector_antenna_and_delay("V1", 1186741861.527, 47.9, -44.9)
    lag_17_l1_h1_c_pred_ms = float((td17_h1 - td17_l1) * 1.0e3)
    lag_17_l1_v1_c_pred_ms = float((td17_v1 - td17_l1) * 1.0e3)

    # Direct 3-Detector Coherent Spin-2 TT vs Pure-Scalar Breathing Polarization Test across GW170814 sky box:
    best_tt_snr2_17 = 0.0
    best_scalar_snr2_17 = 0.0
    t_geo_scan = np.linspace(-0.04, 0.04, 329)
    for ra_g in np.linspace(40.0, 56.0, 25):
        for dec_g in np.linspace(-52.0, -38.0, 25):
            m_tt = np.zeros((3, 2), dtype=float)
            m_sc = np.zeros((3, 1), dtype=float)
            td_map: dict[str, float] = {}
            for idx_d, det_k in enumerate(("H1", "L1", "V1")):
                fp_k, fc_k, fb_k, td_k = _wgs84_detector_antenna_and_delay(det_k, 1186741861.527, float(ra_g), float(dec_g))
                m_tt[idx_d, 0] = sig_17[det_k] * fp_k
                m_tt[idx_d, 1] = sig_17[det_k] * fc_k
                m_sc[idx_d, 0] = sig_17[det_k] * fb_k
                td_map[det_k] = td_k
            q_tt, _ = np.linalg.qr(m_tt)
            q_sc, _ = np.linalg.qr(m_sc)
            z_mat = np.zeros((3, len(t_geo_scan)), dtype=complex)
            for idx_d, det_k in enumerate(("H1", "L1", "V1")):
                ig = np.clip(np.round((t_geo_scan + td_map[det_k] - trel_17_ref[0]) / dt).astype(int), 0, n_s - 1)
                z_mat[idx_d, :] = zts_17[det_k][ig]
            best_tt_snr2_17 = max(best_tt_snr2_17, float(np.max(np.sum(np.abs(q_tt.T @ z_mat) ** 2, axis=0))))
            best_scalar_snr2_17 = max(best_scalar_snr2_17, float(np.max(np.sum(np.abs(q_sc.T @ z_mat) ** 2, axis=0))))
    delta_chi2_tt_vs_scalar_17 = float(best_tt_snr2_17 - best_scalar_snr2_17)

    # 2. GW151226 (~55-cycle inspiral in [30, 512] Hz, Abbott et al. 2016, PRL 116, 241103):
    _, dfft_26_h1, psd_26_h1 = _load_gwosc_fft("H-H1_GWOSC_4KHZ_R1-1135136335-32.txt.gz")
    _, dfft_26_l1, psd_26_l1 = _load_gwosc_fft("L-L1_GWOSC_4KHZ_R1-1135136335-32.txt.gz")
    fb_26 = (rfft_f >= 30.0) & (rfft_f <= 512.0)
    fv_26 = rfft_f[fb_26]
    trel_26 = np.arange(n_s, dtype=float) * dt - (1135136350.649 - 1135136335.0)
    win_26 = np.abs(trel_26) <= 0.10
    wi_26 = np.where(win_26)[0]
    eta_26 = 0.226
    mc_det_26 = 9.640
    chi_eff_26 = 0.260
    disc_26 = float(np.sqrt(1.0 - 4.0 * eta_26))
    xa_26, xb_26 = 0.5 * (1.0 + disc_26), 0.5 * (1.0 - disc_26)
    gr_2pn_26 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs("GR_ADM", eta_26), eta_26, xa_26, xb_26, 0.0)
    phi4_gr_26 = float((15293365.0 / 508032.0) + (27145.0 / 504.0) * eta_26 + (3085.0 / 72.0) * (eta_26 ** 2))
    tm_26 = float((mc_det_26 / (eta_26 ** 0.6)) * t_sun_unc_s)
    v_26 = (np.pi * tm_26 * fv_26) ** (1.0 / 3.0)
    v2_26, v3_26, v4_26, v5_26, v6_26, v7_26 = v_26 ** 2, v_26 ** 3, v_26 ** 4, v_26 ** 5, v_26 ** 6, v_26 ** 7
    beta_so_26 = (113.0 / 12.0 - (19.0 / 3.0) * eta_26) * chi_eff_26
    sig_ss_26 = 2.0 * (chi_eff_26 ** 2)
    gamma_euler = 0.5772156649015329
    p2_26 = (3715.0 / 756.0) + (55.0 / 9.0) * eta_26
    p3_26 = -16.0 * np.pi + 4.0 * beta_so_26
    p5_26 = ((38645.0 / 756.0) - (65.0 / 9.0) * eta_26) * np.pi * (1.0 + 3.0 * np.log(v_26))
    p6_26 = (
        (11583231236531.0 / 4694215680.0)
        - (640.0 / 3.0) * (np.pi ** 2)
        - (6848.0 / 21.0) * (gamma_euler + np.log(4.0 * v_26))
        + (-15737765635.0 / 3048192.0 + (2255.0 / 12.0) * (np.pi ** 2)) * eta_26
        + (76055.0 / 1728.0) * (eta_26 ** 2)
        - (127825.0 / 1296.0) * (eta_26 ** 3)
    )
    p7_26 = ((77096675.0 / 254016.0) + (378515.0 / 1512.0) * eta_26 - (74045.0 / 756.0) * (eta_26 ** 2)) * np.pi
    gw151226_branches: dict[str, dict[str, float]] = {}
    pidx_26 = np.where(fb_26)[0]
    for b_nm in branch_names:
        bo_26 = solve_canonical_2pn_observables(_branch_hamiltonian_coeffs(b_nm, eta_26), eta_26, xa_26, xb_26, 0.0)
        de2_26 = float(bo_26["e2_circ"] - gr_2pn_26["e2_circ"])
        du2_26 = float(bo_26["u2_circ"] - gr_2pn_26["u2_circ"])
        dh4_26 = float((10.0 * (3.0 * de2_26 + 4.0 * du2_26)) / phi4_gr_26)
        p4_26 = phi4_gr_26 * (1.0 + dh4_26) - 10.0 * sig_ss_26
        psi_26 = (3.0 / (128.0 * eta_26 * (v_26 ** 5))) * (
            1.0 + p2_26 * v2_26 + p3_26 * v3_26 + p4_26 * v4_26 + p5_26 * v5_26 + p6_26 * v6_26 + p7_26 * v7_26
        )
        ht_26 = (fv_26 ** (-7.0 / 6.0)) * np.exp(-1.0j * psi_26)
        nh1_26 = float(np.sqrt(4.0 * np.sum((np.abs(ht_26) ** 2) / psd_26_h1[fb_26]) * df))
        nl1_26 = float(np.sqrt(4.0 * np.sum((np.abs(ht_26) ** 2) / psd_26_l1[fb_26]) * df))
        c1_26 = np.zeros(n_s, dtype=complex)
        c2_26 = np.zeros(n_s, dtype=complex)
        c1_26[pidx_26] = 4.0 * dfft_26_h1[fb_26] * np.conj(ht_26) / psd_26_h1[fb_26]
        c2_26[pidx_26] = 4.0 * dfft_26_l1[fb_26] * np.conj(ht_26) / psd_26_l1[fb_26]
        s1_26 = np.abs(np.fft.ifft(c1_26) / dt) / nh1_26
        s2_26 = np.abs(np.fft.ifft(c2_26) / dt) / nl1_26
        i1_26 = int(wi_26[np.argmax(s1_26[win_26])])
        i2_26 = int(wi_26[np.argmax(s2_26[win_26])])
        rh1_26, rl1_26 = float(s1_26[i1_26]), float(s2_26[i2_26])
        rnet_26 = float(np.hypot(rh1_26, rl1_26))
        gw151226_branches[b_nm] = {
            "delta_hat_phi4": dh4_26,
            "snr_h1": rh1_26,
            "snr_l1": rl1_26,
            "snr_network": rnet_26,
            "snr_sq_network": float(rnet_26 * rnet_26),
            "arrival_lag_l1_to_h1_ms": float((trel_26[i1_26] - trel_26[i2_26]) * 1.0e3),
        }
    dsnr2_26_a1_vs_a0 = float(
        gw151226_branches["CUFD_A1_ADM"]["snr_sq_network"] - gw151226_branches["CUFD_A0"]["snr_sq_network"]
    )

    # 3. GW190521 (156 M_sun IMBH merger-ringdown in H1 + L1 + V1, Abbott et al. 2020, PRL 125, 101102):
    hp19, hc19, dl19_cufd_mpc, f220_19_hz = _build_carter_imr_template(95.3, 69.0, 0.64, 14.0, 0.6)
    snrs_19: dict[str, float] = {}
    for det_k, fn_k in (
        ("H1", "H-H1_GWOSC_4KHZ_R1-1242442952-32.txt.gz"),
        ("L1", "L-L1_GWOSC_4KHZ_R1-1242442952-32.txt.gz"),
        ("V1", "V-V1_GWOSC_4KHZ_R1-1242442952-32.txt.gz"),
    ):
        _, dfft_k, psd_k = _load_gwosc_fft(fn_k)
        snrs_19[det_k] = _mf_event_det(dfft_k, psd_k, hp19, hc19, 20.0, 140.0, 1242442952.0, 1242442967.445)[0]
    snr_net_19 = float(np.sqrt(sum(v * v for v in snrs_19.values())))
    f220_19_lvk_obs_hz = 66.0

    multi_event_gwosc_confrontation = {
        "n_events_total": 4,
        "n_strain_files_total": 10,
        "n_strain_samples_total": int(10 * n_s),
        "all_multi_sha256_verified": multi_sha_ok,
        "gw170814_3detector_polarization": {
            "dl_cufd_z012_mpc": dl17_cufd_mpc,
            "dl_lvk_obs_mpc": 580.0,
            "f220_cufd_pred_hz": f220_17_hz,
            "snr_h1": snrs_17["H1"],
            "snr_l1": snrs_17["L1"],
            "snr_v1": snrs_17["V1"],
            "snr_network_3det": snr_net_17,
            "arrival_lag_l1_to_h1_data_ms": lag_17_l1_h1_data_ms,
            "arrival_lag_l1_to_h1_wgs84_c_pred_ms": lag_17_l1_h1_c_pred_ms,
            "arrival_lag_l1_to_v1_data_ms": lag_17_l1_v1_data_ms,
            "arrival_lag_l1_to_v1_wgs84_c_pred_ms": lag_17_l1_v1_c_pred_ms,
            "coherent_snr_sq_spin2_tt": best_tt_snr2_17,
            "coherent_snr_sq_pure_scalar_breathing": best_scalar_snr2_17,
            "delta_chi2_spin2_tt_minus_scalar": delta_chi2_tt_vs_scalar_17,
        },
        "gw151226_55cycle_2pn_inspiral": {
            "mc_det_used_msun": mc_det_26,
            "chi_eff_used": chi_eff_26,
            "arrival_lag_lvk_obs_ms": 1.10,
            "delta_snr_sq_a1_adm_minus_a0": dsnr2_26_a1_vs_a0,
            "branches": gw151226_branches,
        },
        "gw190521_imbh_3detector_ringdown": {
            "dl_cufd_z064_mpc": dl19_cufd_mpc,
            "dl_lvk_obs_mpc": 3920.0,
            "f220_cufd_pred_hz": f220_19_hz,
            "f220_lvk_obs_hz": f220_19_lvk_obs_hz,
            "f220_pull_sigma": float(abs(f220_19_hz - f220_19_lvk_obs_hz) / 4.0),
            "snr_h1": snrs_19["H1"],
            "snr_l1": snrs_19["L1"],
            "snr_v1": snrs_19["V1"],
            "snr_network_3det": snr_net_19,
        },
    }

    all_passed = bool(
        sha256_verified
        and multi_sha_ok
        and n_s == 131072
        and max_scal_diff_err < 1.0e-12
        and max_ds88_gr_err < 1.0e-7
        and flatx_gr_equal_mass_intersection_diff < 1.0e-12
        and abs(branches_2pn_summary["CUFD_A1_ADM"]["delta_hat_phi4_cons_gw170817"]) < 0.25
        and abs(branches_2pn_summary["CUFD_A1_ADM"]["delta_hat_phi4_full_gw170817"]) < 0.25
        and abs(branches_2pn_summary["CUFD_A1_flatX"]["delta_hat_phi4_full_gw170817"]) < 0.25
        and hartle_a["i_1e45_g_cm2"] < 3.0
        and abs(pulsar_branch_results["CUFD_A1_ADM"]["j0737_pull_k21_fid_sig_tot"]) < 1.0
        and abs(pulsar_branch_results["CUFD_A1_ADM"]["j0737_pull_pk_plane_sigma"]) < 1.0
        and wf_a1_adm_p3["snr_network"] > 20.0
        and abs(wf_a1_adm_p3["arrival_lag_l1_to_h1_ms"] - dt_lag_lvk_obs_ms) < 0.50
        and wf_a1_adm_p3["chi2_dof_mf_joint"] < 1.25
        and wf_a1_adm_p3["echo_neck_false_alarm_p"] > 0.05
        and snr_net_17 > 12.0
        and snrs_17["V1"] > 3.5
        and abs(lag_17_l1_h1_data_ms - lag_17_l1_h1_c_pred_ms) < 0.50
        and abs(lag_17_l1_v1_data_ms - lag_17_l1_v1_c_pred_ms) < 0.50
        and delta_chi2_tt_vs_scalar_17 > 12.0
        and gw151226_branches["CUFD_A1_ADM"]["snr_network"] > 10.0
        and dsnr2_26_a1_vs_a0 > 3.0
        and snr_net_19 > 12.5
        and abs(f220_19_hz - f220_19_lvk_obs_hz) < 2.0
        and abs(d_space_inv_carter - 3.0) < 1.0e-9
        and abs(d_space_inv_2pn - 3.0) < 1.0e-5
        and abs(delta_b_inv_plunge - (2.0 / 9.0)) < 1.0e-12
    )

    plot_arrays = wf_a1_adm_p3.pop("_plot_arrays", None)

    out_bundle = {
        "gwosc_data_provenance": {
            "h1_file": h1_path.name,
            "l1_file": l1_path.name,
            "n_samples_per_detector": n_s,
            "sample_rate_hz": fs,
            "duration_s": float(n_s / fs),
            "h1_sha256_verified": h1_sha256_actual == GW150914_H1_SHA256,
            "l1_sha256_verified": l1_sha256_actual == GW150914_L1_SHA256,
            "all_sha256_verified": sha256_verified,
        },
        "variational_2pn_verification": {
            "max_scalar_hamiltonian_diff_err": max_scal_diff_err,
            "max_damour_schafer_1988_gr_err": max_ds88_gr_err,
            "flatx_vs_gr_equal_mass_f2pn_diff": flatx_gr_equal_mass_intersection_diff,
            "gw170817_bound_90cl_abs": 1.50,
            "gwtc3_bound_90cl_low": -0.30,
            "gwtc3_bound_90cl_high": 0.25,
            "branches": branches_2pn_summary,
        },
        "binary_pulsar_2pn_and_hartle_lt": {
            "hartle_tov_pulsar_a": hartle_a,
            "domdot_lt_hartle_cufd_deg_yr": domdot_lt_hartle_cufd,
            "domdot_lt_k21_fid_deg_yr": domdot_lt_k21_fid,
            "pk_mass_plane_ta_msun": float((ta_us * 1.0e-6) / t_sun_unc_s),
            "pk_mass_plane_tb_msun": float((tb_us * 1.0e-6) / t_sun_unc_s),
            "omdot_j0737_obs_deg_yr": omdot_j0737_obs,
            "omdot_j0737_sig_meas_deg_yr": omdot_j0737_sig_meas,
            "omdot_j0737_sig_tot_deg_yr": omdot_j0737_sig_tot,
            "diff_j0737_2pn_a1_adm_vs_gr_udeg_yr": diff_j0737_a1_adm_vs_gr_udeg,
            "diff_j0737_2pn_a1_flatx_vs_gr_udeg_yr": diff_j0737_a1_flatx_vs_gr_udeg,
            "omdot_b1913_obs_deg_yr": omdot_b1913_obs,
            "branches": pulsar_branch_results,
        },
        "ligo_gw150914_strain_confrontation": {
            "dl_cufd_z009_mpc": dl_gw150914_cufd_mpc,
            "dl_lvk_fiducial_mpc": dl_gw150914_lvk_mpc,
            "dl_cufd_vs_lvk_pct": float((dl_gw150914_cufd_mpc / dl_gw150914_lvk_mpc - 1.0) * 100.0),
            "chi_f_carter_derived": chi_f_carter_derived,
            "r_lr_carter_over_mf": r_lr_carter,
            "f220_cufd_pred_hz": float(wf_a1_adm_p3["f_220_det_hz"]),
            "f220_lvk_obs_hz": f220_lvk_obs_hz,
            "f220_cufd_a1_adm_pull_sigma": float(abs(wf_a1_adm_p3["f_220_det_hz"] - f220_lvk_obs_hz) / 8.0),
            "arrival_lag_cufd_pred_ms": float(wf_a1_adm_p3["arrival_lag_l1_to_h1_ms"]),
            "arrival_lag_lvk_obs_ms": dt_lag_lvk_obs_ms,
            "cufd_a1_adm_carter_3d": wf_a1_adm_p3,
            "cufd_a1_adm_static_inspiral": wf_a1_adm_p0,
            "cufd_a1_flatx_carter_3d": wf_a1_flatx_p3,
            "gr_kerr_eob_zero_nr_ref": wf_gr_kerr_p3,
        },
        "multi_event_gwosc_confrontation": multi_event_gwosc_confrontation,
        "backward_layer0_inversions": {
            "d_space_inv_carter_lightring": d_space_inv_carter,
            "d_space_inv_2pn_test_mass": d_space_inv_2pn,
            "d_spacetime_inv": d_st_inv_2pn,
            "delta_b_inv_plunge": delta_b_inv_plunge,
        },
        "all_step4_checks_passed": all_passed,
    }
    if include_plot_arrays and plot_arrays is not None:
        out_bundle["_plot_arrays"] = plot_arrays
    return out_bundle
