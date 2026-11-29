# SPSFT Lean 4 + Mathlib4 Formalization Suite (`SPSFTLean`)

This directory contains the machine-checked **Lean 4 + Mathlib4 (`v4.16.0`)** formalization of **`34` core theorems** (algebraic, group-theoretic, Lie-algebraic, differential, matrix-hyperbolicity, and real-analytic calculus identities) of **Symplectic Phase-Space Field Theory (`SPSFT v1.0.0`, Papers I–V)**, verified inside Lean's trusted kernel with **`0` `sorry`s** and **`0` custom axioms** (depending solely on standard Lean/Mathlib foundational axioms `[propext, Classical.choice, Quot.sound]`, with pure constructive `decide` proofs depending on `[]` or `[propext]`).

## Build & Verification

```powershell
cd lean
lake build
```

*(Note: `.lake/` holds ~2 GB of local compiled `Mathlib4` `.olean` caches and is excluded from Git via `.gitignore`.)*

## Formalized Theorem Modules (`34` Machine-Checked Theorems)

1. **[`SPSFTLean/Tier1Microscopic.lean`](SPSFTLean/Tier1Microscopic.lean) (`14` Theorems — `Papers IV & V`: Microscopic Orbifold, `Spin(10)`, Kähler, Bogomol'nyi & Koide):**
   - `cpnFiberDim_four`, `cpnProjectiveN_four` & `cp137_vs_separable_product_real_rank`: Homogeneous $\mathbb{C}\mathbb{P}^{137}$ Fisher–Bures real rank `274` vs. separable $\mathbb{C}\mathbb{P}^{127}\times\mathbb{C}\mathbb{P}^9$ rank `272`.
   - `unique_spin_z3_spacetime_below_10` & `cpnFiberDim_six_mul_add_four_mod_six`: Exact proof that $(D_{\mathrm{st}}, N) = (4, 137)$ is the **unique** Spin-$\mathbb{Z}_3$ solution across $2 \le D < 10$, and $6 \mid F(6m + 4)$ for all $m \in \mathbb{N}$ (`Priority #9`).
   - `c3Ext8_cubed_eq_id`, `c3Cl128_cubed_eq_id`, `c3Cl128_fixed_iff` & `c3Cl128_z3_multiplicities_48_40_40`: Explicit `128`-blade canonical $C_3$ axis permutation on $\mathrm{Cl}_{1,3}(\mathbb{R})\otimes\Lambda(\mathbb{R}^3)$ yielding `48 = 3 × 16` invariant modes and `(48, 40, 40)` multiplicities (`Stage A1`, zero axioms).
   - `flat_ilk_chiral_difference_never_three`: Flat 4D Ivanenko–Landau–Kähler even-parity taste-doubling no-go theorem (`Stage A1`).
   - `sm_chiral_generation_all_anomalies_cancel`: Cancellation of all `6` Standard Model gauge, gravitational, and $SU(2)_L$ Witten anomalies.
   - `spin10_uv_weak_mixing_angle_three_eighths`: Exact $\mathrm{Spin}(10)$ UV $\sin^2\theta_W(M_{\mathrm{GUT}}) = 3/8$ on both $\mathbf{16}$ and $\mathbf{16}\oplus\mathbf{10}$ (`Stage A1b`).
   - `higgs_bidoublet_photon_tree_decoupling`: Exact $Q_{\mathrm{EM}}(H^0) = 0$ on the $(\mathbf{1}, \mathbf{2}, \mathbf{2})_{\mathrm{PS}}$ Hosotani bidoublet ($m_\gamma = 0$, $g_{H\gamma\gamma}^{\mathrm{tree}} = 0$).
   - `kahler_fixed_locus_yukawa_weight_16_over_41`: Canonical `(48, 45, 45)` Fubini–Study kinetic renormalization $y_0 = 3/8 \mapsto y_{\mathrm{K}} = 16/41$ (`Priority #10`).
   - `hopfKillingFactor_endpoints_and_strict_bracket`: Continuous Berger-squashed $S^{275}_\lambda$ Weinberg Killing-norm bracket $(1/139, 1/138)$ (`Priorities #8 & #9`).
   - `bogomolnyi8D_nonneg` & `bogomolnyi8D_eq_zero_iff`: Unique global minimum $(\frac{2}{9}, \frac{2}{27}, \frac{2}{243})$ of the 8D Yang–Mills–Bogomol'nyi functional over $\mathbb{R}^3$ (`Gate 96`).
   - `koide_sum_rule_two_thirds_forall_phase`: Universal real-trigonometric proof of $Q(\delta) = \frac{2}{3}$ for **every** phase angle $\delta \in \mathbb{R}$ at $\kappa = \sqrt{2}$ (`Stage A4`).

2. **[`SPSFTLean/Tier2GravityCosmology.lean`](SPSFTLean/Tier2GravityCosmology.lean) (`20` Theorems — `Papers I–III`: Nonlinear Throat BVP, Two-Potential Trichotomy, Local Darboux `C = +2` Closure, Friedrichs Hyperbolicity, 2.5PN/2PN & Real-Analytic QUMOND/Debye Calculus):**
   - `unimodular_spatial_det_eq_one` & `nonlinear_throat_volume_inverse_cancels_psi`: Exact all-orders cancellation $\sqrt{-g_{\mathrm{eff}}}\,g_{\mathrm{eff}}^{rr} = r^2 e^{2\sigma}$ independent of $\psi$ (`Benchmark [132]`).
   - `unimodular_shear_ode_derivative` & `exact_throat_profile_solves_nonlinear_euler_lagrange`: Real-analytic `HasDerivAt` proofs of $(r^3 e^{3\sigma})' = 3r^2$ and $\psi(r) = m/r$.
   - `deformed_throat_solution_and_llr_beta_bound`: Exact `HasDerivAt` verification of $\psi_{c_M}(r) = -\frac{1}{c_M}\ln(1 - c_M m / r)$ and Lunar Laser Ranging bound $\lvert\beta_{\mathrm{PPN}} - 1\rvert < 8\times 10^{-5} \implies \lvert c_M\rvert < 1.6\times 10^{-4}$.
   - `two_potential_diagonalization_identity` & `two_potential_euclidean_arctan_softness_hasDerivAt`: Exact Cassini $\gamma_{\mathrm{PPN}} = 1$ diagonalization $-2(\psi_0')^2 + C(\psi_0' - \psi_s')^2$ and `HasDerivAt` proof that every ghost-free Euclidean $C < 0$ branch satisfies $0 < \psi_0'(u) = (1 + u^2/(2\lvert C\rvert))^{-1} \le 1$ (`Benchmark [134]`).
   - `local_darboux_c2_isotropic_schwarzschild_hasDerivAt` & `local_darboux_vs_global_chart_optical_2pn`: Real-analytic `HasDerivAt` proof on $(-2, 2)$ that Lovelock's $C = +2$ ($1 - \sqrt{C/2} = 0$) satisfies $\psi_0'(u) = \frac{4}{4 - u^2} = e^{+\Delta(u)}$, radial Hamiltonian conservation $H_u \equiv -2$, and exact 2PN optical refractive identity $\frac{(1+u/2)^3}{1-u/2} = 1 + 2u + \frac{7}{4}u^2 + \frac{u^3}{1 - u/2}$ ($a_2^{\mathrm{Darboux}} = 7/4$ vs. global flat-chart ablation $a_2^{\mathrm{global}} = 2$).
   - `friedrichsS5_symmetric`, `friedrichsS5_pos_def`, `friedrichs_flux_symmetrized` & `friedrichs_transverse_eigenmode`: Universally quantified $5\times 5$ Lindblom–Scheel Friedrichs symmetric-hyperbolicity proof over $\mathbb{R}^5$ (`Benchmark [131]`).
   - `nuBE_gt_one_of_pos`, `qumond_potential_hasDerivAt_nuBE` & `debye_3d_polylog_hasDerivAt`: Real-analytic `HasDerivAt` proofs of $Q_{\mathrm{BE}}'(Y) = \nu_{\mathrm{BE}}(\sqrt{Y}) = (1 - e^{-\sqrt{Y}})^{-1}$ and $I_{\mathrm{Debye}}'(s) = s^3 \nu_{\mathrm{BE}}(s)$.
   - `a0_3d_projection_identity` & `gunn_gott_cluster_threshold_cancels_G_H0_c`: Exact 3D acceleration projection $a_{0,\mathrm{3D}} = \frac{c H_0}{\pi\sqrt{3}}$ and exact $(G, H_0, c)$ cancellation in $\psi_{\mathrm{crit}}^{\mathrm{EdS}} = 9\pi^2\alpha_{\mathrm{EM}}^2\Omega_b^3$ (`Track B`).
   - `quadrupole_tt_angular_average_one_fifth`, `optical_2pn_coefficient_and_solar_limb_excess` & `epoch_invariant_baryon_to_matter_ratio`: Exact 2.5PN $\mathcal{C}_{\mathrm{rad}} = 1/5$, global flat-chart 2PN ablation $a_2^{\mathrm{global}} = 2$ (`+1/15` limb excess), and epoch-invariant $\Omega_b/\Omega_m^{\mathrm{eff}} = 1/(2\pi)$.
