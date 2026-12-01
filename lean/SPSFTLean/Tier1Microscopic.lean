/-
Symplectic Phase-Space Field Theory (SPSFT v1.0.0) — Lean 4 + Mathlib4 Formalization
Module: SPSFTLean.Tier1Microscopic (Papers IV & V)

Machine-checked (`0` `sorry`, `0` custom axioms) formal proofs of the discrete,
group-theoretic, Lie-algebraic, Kähler, Bogomol'nyi, and real-trigonometric
foundations of SPSFT Papers IV and V:
  1. Projective Hilbert ray-space rank `274` vs. separable `CP^127 x CP^9` rank `272`,
     exact arithmetic congruence `2^(2D-1) + (D-1)^2 + 1 ≡ 0 (mod 6)` for all `D = 6m + 4`,
     and unique Spin-`Z_3` lock `(D_st, N) = (4, 137)` across `2 ≤ D < 10` (`Priority #9`).
  2. Explicit 128-element canonical `C_3` axis-permutation action on `Cl_{1,3}(R) ⊗ Λ(R^3)`
     giving exact `Z_3` eigenspace multiplicities `(48, 40, 40)` (`48 = 3 × 16` chiral modes),
     plus the flat Ivanenko-Landau-Kähler (ILK) even-parity no-go theorem (`Stage A1`).
  3. Cancellation of all 6 Standard Model gauge, gravitational, and `SU(2)_L` Witten
     anomalies, exact `Spin(10)` UV weak mixing angle `sin^2 θ_W(M_GUT) = 3/8` on both
     `16` and `16 ⊕ 10`, and exact tree-level Higgs-photon decoupling `Q_EM(H^0) = 0` (`Stages A1b, A7`).
  4. Canonical `(48, 45, 45)` Fubini-Study Kähler kinetic renormalization `3/8 ↦ 16/41`
     (`Priority #10`), Berger-squashed `S^275_λ` Hopf Killing-norm bracket `[1/139, 1/138]`
     (`Priorities #8 & #9`), unique 8D Bogomol'nyi global minimum `(2/9, 2/27, 2/243)` over `R^3`
     (`Gate 96`), and the universal trigonometric Koide sum rule `Q(δ) = 2/3` over all `δ ∈ R` (`Stage A4`).
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

noncomputable section

namespace SPSFTLean.Tier1

/-! ## 1. Projective Ray-Space Rank & Arithmetic `(D_st, N) = (4, 137)` Uniqueness (`Priority #9`) -/

/-- Postulated total complex state-space dimension `F(D) = N + 1 = 2^(2D - 1) + (D - 1)^2 + 1`
combining `2^(2D-1)` phase-space spinor states, `(D - 1)^2` spatial/color bilinear channels
(identifying `N_c = D - 1` at `D = 4`), and `+ 1` reference vacuum ray.
*(Epistemic scope note: Lean verifies the integer congruence arithmetic of this postulated
dimension formula `F(D)`; it does not derive from geometry why spinor, matrix, and vacuum sectors
must combine into a single Kaluza-Klein projective manifold `CP^N`.)* -/
def cpnFiberDim (D : ℕ) : ℕ :=
  2 ^ (2 * D - 1) + (D - 1) ^ 2 + 1

/-- Projective dimension `N = F(D) - 1` of `CP^N = P(H_tot)`. -/
def cpnProjectiveN (D : ℕ) : ℕ :=
  cpnFiberDim D - 1

theorem cpnFiberDim_four : cpnFiberDim 4 = 138 := by decide

theorem cpnProjectiveN_four : cpnProjectiveN 4 = 137 := by decide

/-- Homogeneous `CP^137` has real Kähler/Fisher-Bures rank `274`, exceeding the separable
product `CP^127 × CP^9` (`rank = 272`) by the 2 cross-sector quantum superposition modes. -/
theorem cp137_vs_separable_product_real_rank :
    2 * cpnProjectiveN 4 = 274 ∧ 2 * 127 + 2 * 9 = 272 ∧ 2 * cpnProjectiveN 4 - (2 * 127 + 2 * 9) = 2 := by
  decide

/-- Spin structure on `CP^N` requires `w_2(T CP^N) = (N + 1) mod 2 = 0` (`N` odd), and balanced
3-generation `Z_3` orbifold divisibility requires `3 ∣ (N + 1)`, i.e. `6 ∣ F(D)`. -/
def ValidSpinZ3Below10 (D : ℕ) : Prop :=
  2 ≤ D ∧ D < 10 ∧ cpnProjectiveN D % 2 = 1 ∧ cpnFiberDim D % 3 = 0

/-- **Priority #9 Uniqueness Theorem (Subject to Explicit `D < 10` Bound):** Across low spacetime
dimensions `2 ≤ D < 10`, `(D, N) = (4, 137)` is the unique solution of the postulated state-space
formula `F(D) = 2^(2D-1) + (D-1)^2 + 1` admitting both odd `N` (`Spin` on `CP^N`) and `3 ∣ F(D)`.
*(Epistemic scope note: `D = 4` is the minimal `m = 0` member of the infinite congruence family
`D = 6m + 4` proven below; `D = 10` (`m = 1`, `N = 524,369`) and all higher `6m + 4` also satisfy
both modular conditions, so `(4, 137)` uniqueness holds strictly because of the `D < 10` bound.)* -/
theorem unique_spin_z3_spacetime_below_10 (D : ℕ) :
    ValidSpinZ3Below10 D ↔ D = 4 := by
  constructor
  · intro ⟨h2, h10, hodd, hdiv3⟩
    have hcases : D = 2 ∨ D = 3 ∨ D = 4 ∨ D = 5 ∨ D = 6 ∨ D = 7 ∨ D = 8 ∨ D = 9 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      revert hodd hdiv3 <;> decide
  · rintro rfl
    exact ⟨by decide, by decide, by decide, by decide⟩

/-- **Explicit `D = 10` Next-Family Witness (`m = 1`):** Confirms directly in the Lean kernel that
removing `D < 10` admits `D = 10` (`N = 524,369`), which likewise satisfies odd `N` and `3 ∣ F(10)`. -/
theorem ten_also_satisfies_spin_and_z3 :
    cpnProjectiveN 10 = 524369 ∧ cpnProjectiveN 10 % 2 = 1 ∧ cpnFiberDim 10 % 3 = 0 := by
  decide

lemma pow_two_12m_plus_7_mod_six (m : ℕ) : (2 ^ (12 * m + 7)) % 6 = 2 := by
  induction m with
  | zero => decide
  | succ k ih =>
    have hpow : 2 ^ (12 * (k + 1) + 7) = (2 ^ 12) * (2 ^ (12 * k + 7)) := by
      rw [← pow_add]
      congr 1
      omega
    rw [hpow, Nat.mul_mod, ih]
    decide

/-- **Infinite-Family Congruence Theorem (`Priority #9`):** Every `D = 6m + 4` (`D ≡ 4 mod 6`)
satisfies `cpnFiberDim (6m + 4) ≡ 0 (mod 6)`. -/
theorem cpnFiberDim_six_mul_add_four_mod_six (m : ℕ) :
    cpnFiberDim (6 * m + 4) % 6 = 0 := by
  unfold cpnFiberDim
  have hexp : 2 * (6 * m + 4) - 1 = 12 * m + 7 := by omega
  have hsub : 6 * m + 4 - 1 = 6 * m + 3 := by omega
  rw [hexp, hsub]
  have hsq : ((6 * m + 3) ^ 2 + 1) % 6 = 4 := by
    have hexpand : (6 * m + 3) ^ 2 + 1 = 6 * (6 * m ^ 2 + 6 * m + 1) + 4 := by ring
    omega
  have h2 := pow_two_12m_plus_7_mod_six m
  omega

/-! ## 2. Explicit 128-Element `C_3` Clifford-Exterior Action & ILK No-Go (`Stage A1`) -/

/-- Canonical spatial axis cyclic permutation `C_3 : (x ↦ y ↦ z ↦ x)` on the 8 basis blades
`{1, e_1, e_2, e_3, e_23, e_31, e_12, e_123}` of `Λ(R^3)`. -/
def c3Ext8 (i : Fin 8) : Fin 8 :=
  match i.val with
  | 0 => ⟨0, by decide⟩
  | 1 => ⟨2, by decide⟩
  | 2 => ⟨3, by decide⟩
  | 3 => ⟨1, by decide⟩
  | 4 => ⟨5, by decide⟩
  | 5 => ⟨6, by decide⟩
  | 6 => ⟨4, by decide⟩
  | _ => ⟨7, by decide⟩

theorem c3Ext8_cubed_eq_id : ∀ i : Fin 8, c3Ext8 (c3Ext8 (c3Ext8 i)) = i := by
  decide

/-- Induced `C_3` basis action on the `2 × 8 × 8 = 128` basis blades of `Cl_{1,3}(R) ⊗ Λ(R^3)`. -/
def c3Cl128 (x : Fin 2 × Fin 8 × Fin 8) : Fin 2 × Fin 8 × Fin 8 :=
  (x.1, c3Ext8 x.2.1, c3Ext8 x.2.2)

theorem c3Cl128_cubed_eq_id (x : Fin 2 × Fin 8 × Fin 8) :
    c3Cl128 (c3Cl128 (c3Cl128 x)) = x := by
  rcases x with ⟨a, b, c⟩
  simp [c3Cl128, c3Ext8_cubed_eq_id]

/-- Count of basis blades of `Λ(R^3)` (`8` total) fixed by `C_3^0`, `C_3^1`, and `C_3^2`. -/
def traceExt8_pow0 : ℕ :=
  (List.finRange 8).countP (fun i => i == i)

def traceExt8_pow1 : ℕ :=
  (List.finRange 8).countP (fun i => c3Ext8 i == i)

def traceExt8_pow2 : ℕ :=
  (List.finRange 8).countP (fun i => c3Ext8 (c3Ext8 i) == i)

/-- Fixed-point characterization on `Cl_{1,3}(R) ⊗ Λ(R^3) ≅ Fin 2 × Fin 8 × Fin 8`: a basis blade
`(a, b, c)` is fixed by `c3Cl128` iff both `Λ(R^3)` factors `b` and `c` are fixed by `c3Ext8`. -/
theorem c3Cl128_fixed_iff (x : Fin 2 × Fin 8 × Fin 8) :
    c3Cl128 x = x ↔ c3Ext8 x.2.1 = x.2.1 ∧ c3Ext8 x.2.2 = x.2.2 := by
  rcases x with ⟨a, b, c⟩
  simp [c3Cl128]

/-- Tensor-product trace of `I_2 ⊗ C_3 ⊗ C_3` on `Cl_{1,3}(R) ⊗ Λ(R^3)` (`2 × 8 × 8 = 128`). -/
def traceC3Cl128_pow0 : ℕ := 2 * traceExt8_pow0 * traceExt8_pow0
def traceC3Cl128_pow1 : ℕ := 2 * traceExt8_pow1 * traceExt8_pow1
def traceC3Cl128_pow2 : ℕ := 2 * traceExt8_pow2 * traceExt8_pow2

/-- **Stage A1 `48 = 3 × 16` Theorem:** Exact fixed-blade counts `traceExt8 = (8, 2, 2)` give
`Tr_{128}(I, C_3, C_3^2) = (128, 8, 8)`, so character projection `(128 + 8 + 8) / 3 = 48 = 3 × 16`
and `(128 - 48) / 2 = 40`, establishing `(m_0, m_1, m_2) = (48, 40, 40)`. -/
theorem c3Cl128_z3_multiplicities_48_40_40 :
    traceExt8_pow0 = 8 ∧
    traceExt8_pow1 = 2 ∧
    traceExt8_pow2 = 2 ∧
    traceC3Cl128_pow0 = 128 ∧
    traceC3Cl128_pow1 = 8 ∧
    traceC3Cl128_pow2 = 8 ∧
    (traceC3Cl128_pow0 + traceC3Cl128_pow1 + traceC3Cl128_pow2) / 3 = 48 ∧
    (traceC3Cl128_pow0 - 48) / 2 = 40 := by
  decide

/-- **Flat Ivanenko-Landau-Kähler (ILK) Even-Parity No-Go (`Stage A1`):** For any 4D taste
representation `(t_0, t_1, t_2)` (`t_0 + t_1 + t_2 = 4`), tensoring with `Λ(R^3) = (4, 2, 2)`
produces chiral Weyl differences `2 (t_2 - t_0)` that are strictly even and never equal `±3`. -/
theorem flat_ilk_chiral_difference_never_three (t0 t1 t2 : ℤ) (_hsum : t0 + t1 + t2 = 4) :
    (8 + 2 * t2) - (8 + 2 * t0) ≠ 3 ∧ (8 + 2 * t2) - (8 + 2 * t0) ≠ -3 := by
  omega

/-! ## 3. Anomaly Cancellation, `Spin(10)` `sin^2 θ_W = 3/8` & Higgs-Photon Decoupling -/

/-- Exact chiral gauge & gravitational anomaly traces per Standard Model generation
`(Q_L[6, 1/6], u_R^c[3, -2/3], d_R^c[3, 1/3], L_L[2, -1/2], e_R^c[1, 1], ν_R^c[1, 0])`. -/
theorem sm_chiral_generation_all_anomalies_cancel :
    -- 1. Total Weyl states in 3 generations = 3 × 16 = 48:
    3 * (6 + 3 + 3 + 2 + 1 + 1 : ℕ) = 48 ∧
    -- 2. Mixed gravitational-hypercharge Tr(Y) = 0:
    (6 : ℚ) * (1 / 6) + 3 * (-2 / 3) + 3 * (1 / 3) + 2 * (-1 / 2) + 1 * 1 + 1 * 0 = 0 ∧
    -- 3. Cubic U(1)_Y^3 anomaly Tr(Y^3) = 0:
    (6 : ℚ) * (1 / 6) ^ 3 + 3 * (-2 / 3) ^ 3 + 3 * (1 / 3) ^ 3 + 2 * (-1 / 2) ^ 3 + 1 * 1 ^ 3 + 1 * 0 ^ 3 = 0 ∧
    -- 4. Mixed SU(3)_C^2 × U(1)_Y anomaly = 0:
    (2 : ℚ) * (1 / 6) + 1 * (-2 / 3) + 1 * (1 / 3) = 0 ∧
    -- 5. Mixed SU(2)_L^2 × U(1)_Y anomaly = 0:
    (3 : ℚ) * (1 / 6) + 1 * (-1 / 2) = 0 ∧
    -- 6. Global SU(2)_L Witten doublet parity (3 × 4 = 12 doublets is even):
    (3 * (3 + 1)) % 2 = 0 := by
  refine ⟨by decide, by norm_num, by norm_num, by norm_num, by norm_num, by decide⟩

/-- **Stage A1b Theorem:** Both the chiral `16` spinor generation (`Tr(T_3L^2) = 2`,
`Tr(Q_EM^2) = 16/3`) and the combined `16 ⊕ 10` representation (`Tr(T_3L^2) = 3`,
`Tr(Q_EM^2) = 8`) lock the UV `Spin(10)` weak mixing angle to `sin^2 θ_W(M_GUT) = 3 / 8`. -/
theorem spin10_uv_weak_mixing_angle_three_eighths :
    let trT3Sq_16 : ℚ := 3 * ((1 / 2) ^ 2 + (-1 / 2) ^ 2) + ((1 / 2) ^ 2 + (-1 / 2) ^ 2)
    let trQemSq_16 : ℚ := 3 * ((2 / 3) ^ 2 + (-1 / 3) ^ 2 + (-2 / 3) ^ 2 + (1 / 3) ^ 2) + ((-1) ^ 2 + 1 ^ 2)
    let trT3Sq_10 : ℚ := 2 * ((1 / 2) ^ 2 + (-1 / 2) ^ 2)
    let trQemSq_10 : ℚ := 3 * ((1 / 3) ^ 2 + (-1 / 3) ^ 2) + (1 ^ 2 + (-1) ^ 2)
    trT3Sq_16 = 2 ∧
    trQemSq_16 = 16 / 3 ∧
    trT3Sq_16 / trQemSq_16 = 3 / 8 ∧
    (trT3Sq_16 + trT3Sq_10) / (trQemSq_16 + trQemSq_10) = 3 / 8 := by
  norm_num

/-- **Tree-Level Higgs-Photon Decoupling Theorem:** On the neutral vacuum component `H^0` of the
Pati-Salam `(1, 2, 2)_PS ⊂ 10_{SO(10)}` Hosotani bidoublet (`T_3L = -1/2`, `T_3R = +1/2`, `B - L = 0`),
the unbroken Gell-Mann-Nishijima electric charge `Q_EM = T_3L + T_3R + (B - L)/2` vanishes
identically, forcing `m_γ = 0` and zero tree-level `H γ γ` coupling. -/
theorem higgs_bidoublet_photon_tree_decoupling :
    let t3L_H0 : ℚ := -1 / 2
    let t3R_H0 : ℚ := 1 / 2
    let bMinusL_H0 : ℚ := 0
    let y_H0 : ℚ := t3R_H0 + bMinusL_H0 / 2
    let qEM_H0 : ℚ := t3L_H0 + y_H0
    y_H0 = 1 / 2 ∧ qEM_H0 = 0 ∧ qEM_H0 ^ 2 = 0 := by
  norm_num

/-! ## 4. Kähler `16/41` Normalization, Hopf Bracket, 8D Bogomol'nyi & Koide `Q = 2/3` -/

/-- **Priority #10 Kähler Fixed-Locus Theorem:** On `CP^47_fix ⊔ CP^44_ω ⊔ CP^44_{ω^2}`
(`m = (45, 45, 48)`, `Z_a = 1/m_a`), canonical wavefunction renormalization `Z_2 / Z_3 = 48/45 = 16/15`
maps holomorphic UV weight `y_0 = 3/8 = 48/128` onto `y_K = 16/41`. -/
theorem kahler_fixed_locus_yukawa_weight_16_over_41 :
    let m1 : ℚ := 45
    let m2 : ℚ := 45
    let m3 : ℚ := 48
    let z2 : ℚ := 1 / m2
    let z3 : ℚ := 1 / m3
    let y0 : ℚ := 3 / 8
    let ratioZ : ℚ := z2 / z3
    let yK : ℚ := (y0 * ratioZ) / ((1 - y0) + y0 * ratioZ)
    m1 + m2 + m3 = 138 ∧ ratioZ = 16 / 15 ∧ yK = 16 / 41 := by
  norm_num

/-- **Priorities #8 & #9 Berger-Squashed `S^275_λ` Killing-Norm Bracket:** The continuous
Weinberg Killing-norm factor `k(λ) = (138 + λ^2) / (138 × 139)` equals `1/139` at `λ = 0`
(`CP^137` base), `1/138` at `λ = 1` (round Einstein `S^275`), and lies strictly inside
`(1/139, 1/138)` for every squashing `0 < λ < 1`. -/
def hopfKillingFactor (lam : ℝ) : ℝ :=
  (138 + lam ^ 2) / (138 * 139)

theorem hopfKillingFactor_endpoints_and_strict_bracket (lam : ℝ) (h0 : 0 < lam) (h1 : lam < 1) :
    hopfKillingFactor 0 = 1 / 139 ∧
    hopfKillingFactor 1 = 1 / 138 ∧
    (1 : ℝ) / 139 < hopfKillingFactor lam ∧
    hopfKillingFactor lam < 1 / 138 := by
  unfold hopfKillingFactor
  have hsq_pos : 0 < lam ^ 2 := sq_pos_of_pos h0
  have hsq_lt_one : lam ^ 2 < 1 := by nlinarith
  refine ⟨by norm_num, by norm_num, ?_, ?_⟩
  · linarith
  · linarith

/-- **Gate 96 Algebraic Completed-Square Ansatz Root Check (`(2/9, 2/27, 2/243)`):**
Verifies over `R^3` that the postulated completed-square polynomial
`((9 θ_B - 2)^2 + (3 θ_d - θ_B)^2 + (9 θ_u - θ_d)^2) / 2` is globally nonnegative and vanishes
if and only if `(θ_B, θ_d, θ_u) = (2/9, 2/27, 2/243)`.
*(Epistemic scope note: the linear flux combinations `9 θ_B - 2`, `3 θ_d - θ_B`, `9 θ_u - θ_d`
are inserted by definition into this polynomial; Lean verifies algebraic nonnegativity and root
uniqueness of the ansatz rather than deriving those coefficients from a 1-loop gauge determinant.)* -/
def bogomolnyiPotential8D (thB thD thU : ℝ) : ℝ :=
  ((9 * thB - 2) ^ 2 + (3 * thD - thB) ^ 2 + (9 * thU - thD) ^ 2) / 2

theorem bogomolnyi8D_nonneg (thB thD thU : ℝ) :
    0 ≤ bogomolnyiPotential8D thB thD thU := by
  unfold bogomolnyiPotential8D
  nlinarith [sq_nonneg (9 * thB - 2), sq_nonneg (3 * thD - thB), sq_nonneg (9 * thU - thD)]

theorem bogomolnyi8D_eq_zero_iff (thB thD thU : ℝ) :
    bogomolnyiPotential8D thB thD thU = 0 ↔
      thB = 2 / 9 ∧ thD = 2 / 27 ∧ thU = 2 / 243 := by
  unfold bogomolnyiPotential8D
  constructor
  · intro h
    have h1 : (9 * thB - 2) ^ 2 = 0 := by
      nlinarith [sq_nonneg (9 * thB - 2), sq_nonneg (3 * thD - thB), sq_nonneg (9 * thU - thD)]
    have h2 : (3 * thD - thB) ^ 2 = 0 := by
      nlinarith [sq_nonneg (9 * thB - 2), sq_nonneg (3 * thD - thB), sq_nonneg (9 * thU - thD)]
    have h3 : (9 * thU - thD) ^ 2 = 0 := by
      nlinarith [sq_nonneg (9 * thB - 2), sq_nonneg (3 * thD - thB), sq_nonneg (9 * thU - thD)]
    have e1 : 9 * thB - 2 = 0 := sq_eq_zero_iff.mp h1
    have e2 : 3 * thD - thB = 0 := sq_eq_zero_iff.mp h2
    have e3 : 9 * thU - thD = 0 := sq_eq_zero_iff.mp h3
    refine ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl⟩
    norm_num

lemma cos_two_pi_div_three_eq : Real.cos (2 * Real.pi / 3) = -1 / 2 := by
  have h : 2 * Real.pi / 3 = Real.pi - Real.pi / 3 := by ring
  rw [h, Real.cos_pi_sub, Real.cos_pi_div_three]
  ring

lemma sin_two_pi_div_three_eq : Real.sin (2 * Real.pi / 3) = Real.sqrt 3 / 2 := by
  have h : 2 * Real.pi / 3 = Real.pi - Real.pi / 3 := by ring
  rw [h, Real.sin_pi_sub, Real.sin_pi_div_three]

lemma cos_four_pi_div_three_eq : Real.cos (4 * Real.pi / 3) = -1 / 2 := by
  have h : 4 * Real.pi / 3 = Real.pi / 3 + Real.pi := by ring
  rw [h, Real.cos_add_pi, Real.cos_pi_div_three]
  ring

lemma sin_four_pi_div_three_eq : Real.sin (4 * Real.pi / 3) = -(Real.sqrt 3 / 2) := by
  have h : 4 * Real.pi / 3 = Real.pi / 3 + Real.pi := by ring
  rw [h, Real.sin_add_pi, Real.sin_pi_div_three]

/-- **Stage A4 & Gate 96 Exact Trigonometric Koide Theorem:** For *every* real phase angle `δ ∈ R`,
the `Z_3`-symmetric Fubini-Study overlap amplitudes `z_k(δ) = 1 + √2 cos(δ + 2πk/3)` (`κ = √2`)
satisfy `z_0 + z_1 + z_2 = 3`, `z_0^2 + z_1^2 + z_2^2 = 6`, and exact Koide ratio `Q(δ) = 2 / 3`. -/
theorem koide_sum_rule_two_thirds_forall_phase (delta : ℝ) :
    let z0 := 1 + Real.sqrt 2 * Real.cos delta
    let z1 := 1 + Real.sqrt 2 * Real.cos (delta + 2 * Real.pi / 3)
    let z2 := 1 + Real.sqrt 2 * Real.cos (delta + 4 * Real.pi / 3)
    z0 + z1 + z2 = 3 ∧
    z0 ^ 2 + z1 ^ 2 + z2 ^ 2 = 6 ∧
    (z0 ^ 2 + z1 ^ 2 + z2 ^ 2) / (z0 + z1 + z2) ^ 2 = 2 / 3 := by
  intro z0 z1 z2
  have hc1 : Real.cos (delta + 2 * Real.pi / 3) =
      -(1 / 2) * Real.cos delta - (Real.sqrt 3 / 2) * Real.sin delta := by
    rw [Real.cos_add, cos_two_pi_div_three_eq, sin_two_pi_div_three_eq]
    ring
  have hc2 : Real.cos (delta + 4 * Real.pi / 3) =
      -(1 / 2) * Real.cos delta + (Real.sqrt 3 / 2) * Real.sin delta := by
    rw [Real.cos_add, cos_four_pi_div_three_eq, sin_four_pi_div_three_eq]
    ring
  have hsum : z0 + z1 + z2 = 3 := by
    dsimp [z0, z1, z2]
    rw [hc1, hc2]
    ring
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hsq3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have htrig : Real.cos delta ^ 2 + Real.sin delta ^ 2 = 1 := Real.cos_sq_add_sin_sq delta
  have hsum_sq : z0 ^ 2 + z1 ^ 2 + z2 ^ 2 = 6 := by
    dsimp [z0, z1, z2]
    rw [hc1, hc2]
    calc
      (1 + Real.sqrt 2 * Real.cos delta) ^ 2 +
          (1 + Real.sqrt 2 * (-(1 / 2) * Real.cos delta - Real.sqrt 3 / 2 * Real.sin delta)) ^ 2 +
          (1 + Real.sqrt 2 * (-(1 / 2) * Real.cos delta + Real.sqrt 3 / 2 * Real.sin delta)) ^ 2
        = 3 + (Real.sqrt 2 ^ 2) * ((3 / 2) * Real.cos delta ^ 2 + (1 / 2) * (Real.sqrt 3 ^ 2) * Real.sin delta ^ 2) := by
          ring
      _ = 3 + 2 * ((3 / 2) * (Real.cos delta ^ 2 + Real.sin delta ^ 2)) := by
          rw [hsq2, hsq3]
          ring
      _ = 6 := by
          rw [htrig]
          norm_num
  refine ⟨hsum, hsum_sq, ?_⟩
  rw [hsum, hsum_sq]
  norm_num

end SPSFTLean.Tier1
