# SPSFT Paper VI (`HiggsSPSFT`) — Lean 4 Formalization (`paper6_lean/`)

Standalone zero-`sorry`, zero-`axiom` **Lean 4 (`v4.16.0` Core)** formalization verifying the ten discrete matrix, Lie-bracket, 4th-derivative tensor, general Cauchy bivariate polynomial product, `3x3` Kähler determinant, and `5x5` custodial `SO(5)` EWSB matrix-action theorems of **SPSFT Paper VI**.

## Epistemic Scope
- Every theorem in [`Paper6HiggsTheorems.lean`](Paper6HiggsTheorems.lean) verifies a concrete matrix, tensor, or general polynomial multiplication identity (zero arithmetic tautologies, zero hardcoded output struct zeros, zero hardcoded unit vectors).
- Continuum 2-loop RGEs, 3D Euclidean `O(3)` bounces, 5-species Boltzmann transport BVPs, and 50,000-event 4-vector collider recasts are verified numerically in [`spsft/paper6/`](../spsft/paper6/) and [`tests/test_paper6_higgs_spsft.py`](../tests/test_paper6_higgs_spsft.py).

## Theorem List (`10` Theorems, `0 sorry`)
1. `spin5_lie_bracket_closure_all_100` — Exact `sp(2)` Lie-bracket closure across all `10 x 10 = 100` commutators `-i [S_a, S_b]` (Hermiticity, tracelessness, and `J_sp C + C^T J_sp = 0`).
2. `clifford5_euclidean_anticomm` — All `25` Euclidean Clifford anticommutators `{Gamma_A, Gamma_B} = 2 delta_{AB} I_4`.
3. `spin5_sp2_symplectic_pseudoreality` — Symplectic form `J_sp^2 = -I_4`, `J_sp^T = -J_sp`, and `J_sp S_a + S_a^T J_sp = 0` for all `10` generators.
4. `sp2_triangle_anomaly_vanishes_all_1000` — Exact vanishing of all `1,000` symmetrized cubic anomaly traces `Tr(S_a {S_b, S_c}) = 0`.
5. `spin5_quadratic_casimir_and_trace_norm` — `sum_{a=1}^{10} S_a^2 = 40 I_4` and `Tr(S_a^2) = 16` (`C_2(4) = 5/4`).
6. `lorentz_spacetime_clash_vs_internal_commutation` — `[S_{14}, 4 Sigma_{01}] != 0` inside `Cl_{1,3}(C)` vs. `[4 Sigma_{munu}, I_4] = 0` on the internal `10_H` fiber.
7. `so5_octant_4th_derivative_tadpole_isotropy` — Exact `O(5)` 4th-derivative tensor contraction `sum_{b=0}^4 T_{aabb} = 56` and `T_sigma - T_phi = 0` across all `5` components.
8. `patisalam_mediator_zero_portal_shift` — General `9x9` Cauchy bivariate polynomial product `mulPolySigP` proving `(g_X M_R P + lambda_X sigma P)^2` has `c20 = 0` (`Delta lambda_s = 0`) and `c21 = 0` (`Delta lambda_{hs} = 0`) for all `gMr, lx : Int`.
9. `kahler_3x3_cofactor_16_over_41` — Universally quantified `3x3` `(48, 45, 45)` Kähler minor cofactor `16/41` and `det(41 Y) = -16 (41 u)^2`.
10. `custodial_so5_5x5_ewsb_goldstone_and_photon_kernel` — Explicit `5x5` `so(5)` matrix-vector multiplication on `vev5` and `sig5` proving `3` orthogonal Goldstone modes, `(T^3_L + Y) vev5 = 0`, and `SO(4)` gauge neutrality of `sigma`.

## Verification Command
```powershell
lean paper6_lean/Paper6HiggsTheorems.lean
```
