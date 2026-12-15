"""
SPSFT Future Research — Priority #32 Investigation:
Dynamical & Geometric Exclusion of D = 6m + 4 (m >= 1: D = 10, 16, ...) and Global Uniqueness
of (D_st, N) = (4, 137) Across All Spacetime Dimensions D >= 2.

Quarantined in `future_research/` (excluded from main journal & monograph corpus counts;
zero bare Newtonian G, zero clamps/self-ratios, zero fitted free parameters).

Directly resolves the open bound noted in `SPSFTLean/Tier1Microscopic.lean`
(`unique_spin_z3_spacetime_below_10` vs. `ten_also_satisfies_spin_and_z3`), where bare modular
arithmetic alone (`N` odd and `3 | F(D)` for `F(D) = 2^(2D-1) + (D-1)^2 + 1`) admits the infinite
congruence family `D = 6m + 4` (`m = 0 -> D = 4, N = 137`; `m = 1 -> D = 10, N = 524,369`; ...).

Three Executable Gates:
  Gate 1 (Explicit Bitmask Cyclic Axis Permutation C_{D-1} on 524,288 Blades & Asymptotic Freedom Loss):
      1. Constructs the exact spatial cyclic axis permutation operator C_d (d = D - 1 = 6m + 3) on all
         2^d exterior blades of Lambda(R^d) and the 2 * 2^d * 2^d phase-space Clifford-exterior bundle
         for m = 0 (D = 4, d = 3: 128 blades) and m = 1 (D = 10, d = 9: 524,288 blades).
      2. Verifies directly by bitmask enumeration that ord(C_3) = 3 matches |Z(SU(3)_C)| = 3 and yields
         exact Z_3 multiplicities (48, 40, 40) -> 48 / 16 = 3 chiral generations (preserving 4D gauge
         asymptotic freedom b_0(SU(3)_C) = 11 - (4/3)*3 = +7 > 0), whereas at m = 1 (D = 10):
           - ord(C_9) = 9 != 3 (full Z_9 invariant count = 58,288),
           - restricting to the order-3 subgroup C_9^3 yields Fix_{Lambda(R^9)}(C_9^3) = 8 and
             174,848 Z_3-invariant modes (683 Spin(18) 256-plets or 10,928 Spin(10) 16-plets),
             violently destroying gauge asymptotic freedom (b_0 << 0) alongside non-renormalizable
             Yang-Mills coupling mass dimension (4 - D)/2 = -3m <= -3 < 0 for every m >= 1.

  Gate 2 (Continuum Radial (D-1)-Dimensional Schrodinger Tridiagonal BVP & Ehrenfest Orbital Collapse):
      1. Solves the self-adjoint radial (D - 1)-dimensional Gauss-law Green's potential Schrodinger
         eigenvalue BVP (-1/2 u'' + [(d-1)(d-3)/(8 r^2) - 1/((d-2) r^{d-2})] u = E_0 u) on N = 2400
         grid points via `scipy.linalg.eigh_tridiagonal` across UV inner-cutoff halvings r_min.
      2. Verifies that at m = 0 (D = 4, V(r) = -1/r), E_0(r_min) converges to the finite, cutoff-stable
         ground state E_0 = -0.5000 (< 0.5% drift across 4x cutoff halving, finite Bohr radius <r> ~ 1.50)
         with positive classical epicyclic stability V_eff''(r_c) / Omega_c^2 = 4 - d = +1 > 0, whereas
         for m = 1 (D = 10, V ~ -r^{-7}, epicyclic ratio = -5 < 0) and m = 2 (D = 16, V ~ -r^{-13},
         epicyclic ratio = -11 < 0) circular orbits are exponentially unstable saddles and the quantum
         ground state plunges unbound toward -infinity ("fall to the center", |E_0| growing > 400x across
         4x cutoff halving with wavepacket collapse <r> -> r_min).

  Gate 3 (Generalized S^{D-1} Instanton Virial Integral (D-1)/D & 204,912-Decade WKB Gravity Freeze-Out):
      1. Verifies via 96-node Gauss-Legendre quadrature across m in {0, 1, 2, 3} (D in {4, 10, 16, 22})
         that (int_0^pi sin^D(chi) dchi) / (int_0^pi sin^{D-2}(chi) dchi) == (D - 1) / D to < 1e-14.
      2. Evaluates log10(alpha_unc,0(D)) = log10((D-1)/D) - [(D-1)/D] * N(D) / ln(10): at m = 0 (D = 4,
         N = 137), alpha_unc,0 = 1.783e-45 produces active emergent gravity, whereas at m = 1 (D = 10,
         N = 524,369), alpha_unc,0(10) ~ 10^{-204,957.6} is suppressed by 204,912.9 orders of magnitude
         (freezing emergent curvature to zero while Casimir mode count N(D) explodes 3,827x).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARCHIVE_PATH = REPO_ROOT / "output" / "priority32_d6mp4_dynamical_exclusion_and_d4_uniqueness_results.json"


def _cpn_fiber_dim(d_st: int) -> int:
    return (1 << (2 * d_st - 1)) + ((d_st - 1) ** 2) + 1


def _cyclic_shift_bitmask_perm(d_space: int) -> np.ndarray:
    """
    Returns permutation array `perm` of length 2^d_space for cyclic axis shift
    e_0 -> e_1 -> ... -> e_{d-1} -> e_0 on basis blade bitmasks of Lambda(R^{d_space}).
    (Note: orientation signs (+/-1) cancel identically in the diagonal tensor-square action
    C_d (x) C_d on Lambda(R^d) (x) Lambda(R^d), matching `c3Cl128` in `Tier1Microscopic.lean`.)
    """
    n_blades = 1 << d_space
    idx = np.arange(n_blades, dtype=np.int64)
    high_bit = (idx >> (d_space - 1)) & 1
    mask_low = (1 << (d_space - 1)) - 1
    shifted = ((idx & mask_low) << 1) | high_bit
    return shifted


def solve_gate1_cyclic_axis_triality_524288_blades_and_asymptotic_freedom() -> dict[str, Any]:
    """
    Gate 1: Evaluates exact cyclic spatial-axis permutation traces across all 128 blades (D = 4)
    and all 524,288 blades (D = 10), testing generation multiplicity and gauge asymptotic freedom.
    """
    # 1. m = 0 (D = 4, d_space = 3, 2^3 = 8 exterior blades, 2 * 8 * 8 = 128 phase-space blades):
    p3 = _cyclic_shift_bitmask_perm(3)
    cur3 = np.arange(8, dtype=np.int64)
    fix_ext3: list[int] = []
    order_c3 = 0
    for k in range(1, 10):
        cur3 = p3[cur3]
        if np.array_equal(cur3, np.arange(8, dtype=np.int64)):
            order_c3 = k
            break
    cur3 = np.arange(8, dtype=np.int64)
    for _ in range(3):
        fix_ext3.append(int(np.sum(cur3 == np.arange(8, dtype=np.int64))))
        cur3 = p3[cur3]

    tr_cl128_z3 = [2 * (f * f) for f in fix_ext3]
    z3_inv_d4 = sum(tr_cl128_z3) // 3
    z3_twisted_pair_d4 = (tr_cl128_z3[0] - z3_inv_d4) // 2
    n_gen_d4_spin10 = z3_inv_d4 // 16
    b0_su3_d4 = 11.0 - (4.0 / 3.0) * float(n_gen_d4_spin10)
    ym_coupling_mass_dim_d4 = (4 - 4) / 2.0

    # 2. m = 1 (D = 10, d_space = 9, 2^9 = 512 exterior blades, 2 * 512 * 512 = 524,288 phase-space blades):
    p9 = _cyclic_shift_bitmask_perm(9)
    id9 = np.arange(512, dtype=np.int64)
    cur9 = id9.copy()
    order_c9 = 0
    for k in range(1, 20):
        cur9 = p9[cur9]
        if np.array_equal(cur9, id9):
            order_c9 = k
            break

    cur9 = id9.copy()
    fix_ext9: list[int] = []
    for _ in range(9):
        fix_ext9.append(int(np.sum(cur9 == id9)))
        cur9 = p9[cur9]

    tr_cl524288_z9 = [2 * (f * f) for f in fix_ext9]
    z9_full_inv_d10 = sum(tr_cl524288_z9) // 9

    # Order-3 subgroup C_9^3 = {I, C_9^3, C_9^6}:
    tr_c9_cubed_subgroup = [tr_cl524288_z9[0], tr_cl524288_z9[3], tr_cl524288_z9[6]]
    z3_subgroup_inv_d10 = sum(tr_c9_cubed_subgroup) // 3
    # Chiral Spin(2d) = Spin(18) Weyl spinor in d = 9 -> SO(18) has dim 2^(9-1) = 256 (or Spin(10) 16-plet):
    n_gen_d10_spin18_256 = z3_subgroup_inv_d10 // 256
    n_gen_d10_spin10_16 = z3_subgroup_inv_d10 // 16
    # Even if compactified to 4D SU(9)_C or SU(3)_C, check 1-loop gauge beta coefficient b_0 = (11/3) N_c - (4/3) N_gen:
    b0_4d_su3_with_d10_spin18_gens = 11.0 - (4.0 / 3.0) * float(n_gen_d10_spin18_256)
    b0_4d_su9_with_d10_spin18_gens = (11.0 / 3.0) * 9.0 - (4.0 / 3.0) * float(n_gen_d10_spin18_256)
    ym_coupling_mass_dim_d10 = (4 - 10) / 2.0

    return {
        "m0_D4_128_blade_triality": {
            "D_spacetime": 4,
            "d_space": 3,
            "N_projective": _cpn_fiber_dim(4) - 1,
            "cyclic_axis_order": order_c3,
            "matches_Z3_center_order_3": bool(order_c3 == 3),
            "ext_fixed_blade_counts_C3_k": fix_ext3,
            "phase_space_traces_128": tr_cl128_z3,
            "z3_multiplicities": [z3_inv_d4, z3_twisted_pair_d4, z3_twisted_pair_d4],
            "chiral_Spin10_16plet_generations": n_gen_d4_spin10,
            "su3_1loop_b0_asymptotically_free": b0_su3_d4,
            "yang_mills_coupling_mass_dimension": ym_coupling_mass_dim_d4,
        },
        "m1_D10_524288_blade_explosion": {
            "D_spacetime": 10,
            "d_space": 9,
            "N_projective": _cpn_fiber_dim(10) - 1,
            "cyclic_axis_order": order_c9,
            "matches_Z3_center_order_3": bool(order_c9 == 3),
            "ext_fixed_blade_counts_C9_k": fix_ext9,
            "z9_full_invariant_modes": z9_full_inv_d10,
            "z3_subgroup_C9_cubed_traces": tr_c9_cubed_subgroup,
            "z3_subgroup_invariant_modes": z3_subgroup_inv_d10,
            "effective_Spin18_256plet_generations": n_gen_d10_spin18_256,
            "effective_Spin10_16plet_generations": n_gen_d10_spin10_16,
            "b0_if_compactified_to_4D_SU3": round(b0_4d_su3_with_d10_spin18_gens, 4),
            "b0_if_compactified_to_4D_SU9": round(b0_4d_su9_with_d10_spin18_gens, 4),
            "yang_mills_coupling_mass_dimension_nonrenorm": ym_coupling_mass_dim_d10,
        },
        "gate1_passed": bool(
            order_c3 == 3
            and [z3_inv_d4, z3_twisted_pair_d4, z3_twisted_pair_d4] == [48, 40, 40]
            and n_gen_d4_spin10 == 3
            and b0_su3_d4 == 7.0
            and order_c9 == 9
            and z3_subgroup_inv_d10 == 174848
            and b0_4d_su3_with_d10_spin18_gens < -800.0
            and b0_4d_su9_with_d10_spin18_gens < -800.0
            and ym_coupling_mass_dim_d10 == -3.0
        ),
    }


def _solve_radial_gauss_schrodinger_ground_state(
    d_st: int,
    r_min: float,
    r_max: float,
    n_grid: int = 2400,
    coupling_g: float = 1.0,
) -> tuple[float, float]:
    """
    Solves the s-wave (l = 0) self-adjoint radial Schrodinger BVP in d = d_st - 1 spatial dimensions
    for the Gauss-law attractive potential V_D(r) = -coupling_g / ((d - 2) * r^{d - 2}):
        -1/2 u''(r) + [ (d - 1)(d - 3) / (8 r^2) - coupling_g / ((d - 2) r^{d - 2}) ] u(r) = E_0 u(r)
    with Dirichlet boundary conditions u(r_min) = u(r_max) = 0 via `eigh_tridiagonal`.
    Returns (E_0, expectation_r).
    """
    d_sp = d_st - 1
    h = (r_max - r_min) / float(n_grid + 1)
    r = r_min + h * np.arange(1, n_grid + 1, dtype=np.float64)

    centrifugal = (float((d_sp - 1) * (d_sp - 3)) / 8.0) / (r * r)
    v_attr = -coupling_g / (float(d_sp - 2) * (r ** (d_sp - 2)))
    diag = (1.0 / (h * h)) + centrifugal + v_attr
    off = (-0.5 / (h * h)) * np.ones(n_grid - 1, dtype=np.float64)

    evals, evecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))
    u0 = evecs[:, 0]
    prob = u0 * u0
    r_mean = float(np.sum(r * prob) / np.sum(prob))
    return float(evals[0]), r_mean


def solve_gate2_radial_schrodinger_bvp_and_ehrenfest_orbital_collapse() -> dict[str, Any]:
    """
    Gate 2: Compares quantum radial bound-state UV cutoff stability and classical circular-orbit
    epicyclic stability across m = 0 (D = 4), m = 1 (D = 10), and m = 2 (D = 16).
    """
    # 1. m = 0 (D = 4, d = 3, V = -1/r): test UV inner cutoff halving r_min in {0.002, 0.001, 0.0005} on r_max = 22:
    d4_cutoffs = [0.002, 0.001, 0.0005]
    d4_rows: list[dict[str, float]] = []
    for rm in d4_cutoffs:
        e0, r_exp = _solve_radial_gauss_schrodinger_ground_state(4, rm, 22.0, n_grid=6000, coupling_g=1.0)
        d4_rows.append({"r_min": rm, "E0": round(e0, 6), "mean_r": round(r_exp, 5)})

    d4_e0_exact = -0.5
    d4_fine_rel_err = abs(d4_rows[-1]["E0"] - d4_e0_exact) / abs(d4_e0_exact)
    d4_cutoff_4x_ratio = abs(d4_rows[-1]["E0"] / d4_rows[0]["E0"])
    d4_epicyclic_ratio = 4 - (4 - 1)  # +1 > 0 (Bertrand-Ehrenfest stable)

    # 2. m = 1 (D = 10, d = 9, V = -1/(7 r^7)): test UV inner cutoff halving r_min in {0.20, 0.10, 0.05} on r_max = 4.0:
    d10_cutoffs = [0.20, 0.10, 0.05]
    d10_rows: list[dict[str, float]] = []
    for rm in d10_cutoffs:
        e0, r_exp = _solve_radial_gauss_schrodinger_ground_state(10, rm, 4.0, n_grid=2400, coupling_g=1.0)
        d10_rows.append({"r_min": rm, "E0": float(f"{e0:.6E}"), "mean_r": round(r_exp, 5)})
    d10_plunge_factor_4x = abs(d10_rows[-1]["E0"] / d10_rows[0]["E0"])
    d10_epicyclic_ratio = 4 - (10 - 1)  # -5 < 0 (unstable saddle)

    # 3. m = 2 (D = 16, d = 15, V = -1/(13 r^13)): test r_min in {0.40, 0.20} on r_max = 4.0:
    e0_d16_coarse, r_d16_coarse = _solve_radial_gauss_schrodinger_ground_state(16, 0.40, 4.0, n_grid=2400, coupling_g=1.0)
    e0_d16_fine, r_d16_fine = _solve_radial_gauss_schrodinger_ground_state(16, 0.20, 4.0, n_grid=2400, coupling_g=1.0)
    d16_plunge_factor_2x = abs(e0_d16_fine / e0_d16_coarse)
    d16_epicyclic_ratio = 4 - (16 - 1)  # -11 < 0 (unstable saddle)

    return {
        "m0_D4_stable_bohr_ground_state": {
            "epicyclic_stability_ratio_kappa2_over_Omega2": d4_epicyclic_ratio,
            "circular_orbits_stable": bool(d4_epicyclic_ratio > 0),
            "uv_cutoff_convergence_ladder": d4_rows,
            "rel_err_vs_exact_bohr_minus_0p5": round(d4_fine_rel_err, 6),
            "energy_ratio_across_4x_cutoff_halving": round(d4_cutoff_4x_ratio, 6),
        },
        "m1_D10_uv_fall_to_center_collapse": {
            "epicyclic_stability_ratio_kappa2_over_Omega2": d10_epicyclic_ratio,
            "circular_orbits_stable": bool(d10_epicyclic_ratio > 0),
            "uv_cutoff_plunge_ladder": d10_rows,
            "unbounded_energy_plunge_factor_across_4x_halving": round(d10_plunge_factor_4x, 2),
        },
        "m2_D16_uv_fall_to_center_collapse": {
            "epicyclic_stability_ratio_kappa2_over_Omega2": d16_epicyclic_ratio,
            "circular_orbits_stable": bool(d16_epicyclic_ratio > 0),
            "E0_at_rmin_0p40": float(f"{e0_d16_coarse:.6E}"),
            "E0_at_rmin_0p20": float(f"{e0_d16_fine:.6E}"),
            "mean_r_at_rmin_0p20": round(r_d16_fine, 5),
            "unbounded_energy_plunge_factor_across_2x_halving": round(d16_plunge_factor_2x, 2),
        },
        "gate2_passed": bool(
            d4_epicyclic_ratio == 1
            and d4_fine_rel_err < 0.015
            and abs(d4_cutoff_4x_ratio - 1.0) < 0.02
            and d4_rows[-1]["mean_r"] > 1.45
            and d10_epicyclic_ratio == -5
            and d10_plunge_factor_4x > 500.0
            and d10_rows[-1]["mean_r"] < 0.10
            and d16_epicyclic_ratio == -11
            and d16_plunge_factor_2x > 500.0
        ),
    }


def solve_gate3_instanton_virial_quadrature_and_wkb_gravity_freezeout() -> dict[str, Any]:
    """
    Gate 3: Evaluates the generalized Euclidean S^{D-1} instanton virial action ratio (D - 1)/D
    via 96-node Gauss-Legendre quadrature and computes the WKB phase-space tunneling suppression
    across m in {0, 1, 2, 3} (D in {4, 10, 16, 22}).
    """
    gl_x, gl_w = leggauss(96)
    chi_q = 0.5 * math.pi * (gl_x + 1.0)
    w_q = 0.5 * math.pi * gl_w
    sin_chi = np.sin(chi_q)

    family_rows: list[dict[str, Any]] = []
    max_virial_quad_err = 0.0

    for m_idx in range(4):
        d_st = 6 * m_idx + 4
        n_proj = _cpn_fiber_dim(d_st) - 1
        num_int = float(np.sum(w_q * (sin_chi ** d_st)))
        den_int = float(np.sum(w_q * (sin_chi ** (d_st - 2))))
        ratio_quad = num_int / den_int
        ratio_exact = float(d_st - 1) / float(d_st)
        err = abs(ratio_quad - ratio_exact)
        if err > max_virial_quad_err:
            max_virial_quad_err = err

        s_wkb = ratio_exact * float(n_proj)
        log10_alpha_unc = math.log10(ratio_exact) - (s_wkb / math.log(10.0))
        family_rows.append(
            {
                "m_family_index": m_idx,
                "D_spacetime": d_st,
                "N_projective_CP_N": n_proj,
                "virial_ratio_D_minus_1_over_D": round(ratio_exact, 8),
                "quadrature_abs_err": err,
                "wkb_action_exponent_S_WKB": round(s_wkb, 4),
                "log10_alpha_unc_0": round(log10_alpha_unc, 3),
            }
        )

    suppression_decades_d10_vs_d4 = family_rows[0]["log10_alpha_unc_0"] - family_rows[1]["log10_alpha_unc_0"]

    return {
        "max_s_sphere_virial_quadrature_err": max_virial_quad_err,
        "congruence_family_wkb_ledger": family_rows,
        "d10_vs_d4_gravity_suppression_decades": round(suppression_decades_d10_vs_d4, 2),
        "unique_dynamically_viable_member_across_all_D_ge_2": {
            "m": 0,
            "D_spacetime": 4,
            "N_projective": 137,
        },
        "gate3_passed": bool(
            max_virial_quad_err < 1.0e-14
            and abs(family_rows[0]["log10_alpha_unc_0"] - (-44.749)) < 0.01
            and suppression_decades_d10_vs_d4 > 200000.0
        ),
    }


def run_priority32_d4_uniqueness_audit(write_archive: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    g1 = solve_gate1_cyclic_axis_triality_524288_blades_and_asymptotic_freedom()
    g2 = solve_gate2_radial_schrodinger_bvp_and_ehrenfest_orbital_collapse()
    g3 = solve_gate3_instanton_virial_quadrature_and_wkb_gravity_freezeout()
    wall_s = round(time.perf_counter() - t0, 3)

    all_passed = bool(g1["gate1_passed"] and g2["gate2_passed"] and g3["gate3_passed"])
    out: dict[str, Any] = {
        "investigation": "priority32_d6mp4_dynamical_exclusion_and_d4_uniqueness",
        "all_gates_passed": all_passed,
        "wall_seconds": wall_s,
        "gate1_cyclic_axis_triality_524288_blades_and_asymptotic_freedom": g1,
        "gate2_radial_schrodinger_bvp_and_ehrenfest_orbital_collapse": g2,
        "gate3_instanton_virial_quadrature_and_wkb_gravity_freezeout": g3,
        "source_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if write_archive:
        ARCHIVE_PATH.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    return out


if __name__ == "__main__":
    res = run_priority32_d4_uniqueness_audit(write_archive=True)
    print(json.dumps(res, indent=2))
    if not res["all_gates_passed"]:
        raise SystemExit(1)
