/-
Symplectic Phase-Space Field Theory (SPSFT v1.0.0) — Lean 4 + Mathlib4 Formalization
Module: SPSFTLean.Tier3ContinuumMatrices (Papers I–V Continuum & Matrix Upgrade)

Machine-checked (`0` `sorry`, `0` custom axioms) continuum Lebesgue interval-integral
(`intervalIntegral` via Fundamental Theorem of Calculus), periodic trigonometric Hosotani
potential + 3×3 Hessian, explicit 4×4 Clifford / 8×8 symplectic matrix, and continuum
RGE / cosmological Noether ODE theorems:
  1. Genuine continuum Lebesgue definite integrals (`Mathlib.MeasureTheory.Integral.FundThmCalculus`):
     `∫ χ in 0..π, sin^2 χ = π/2`, `∫ χ in 0..π, sin^4 χ = 3π/8`, exact 4D Euclidean `S^3`
     instanton action ratio `(∫_0^π sin^4 χ dχ) / (∫_0^π sin^2 χ dχ) = 3/4` (`Factor F0`),
     and `Priority #10` Fubini-Study Kähler simplex normalization integral
     `∫ u in 0..1, (m - 1)(1 - u)^{m - 2} u = 1 / m` (`m ≥ 2`), deriving `Z_tw / Z_fix = 16/15`
     and `y_K = 16/41` directly from continuum integration rather than rational `let` bindings.
  2. Periodic trigonometric Hosotani Wilson-loop potential on `T^3` (`Real.cos`, `Real.sin`, `HasDerivAt`):
     `V_Hos(θ_B, θ_d, θ_u) = ∑_a w_a [1 - cos(2π Φ_a(θ))]`, global nonnegativity on `R^3`,
     unique root `(2/9, 2/27, 2/243)` on the fundamental cell `|Φ_a| < 1`, `HasDerivAt`
     critical-point stationarity `∇V_Hos(2/9, 2/27, 2/243) = 0`, and strict positive-definiteness
     `v^T H_Hos v > 0` of the 3×3 Hessian over all nonzero `v ∈ R^3`.
  3. Explicit 4×4 real Majorana Clifford matrices `γ^μ ∈ Matrix (Fin 4) (Fin 4) R` satisfying
     `γ^μ γ^ν + γ^ν γ^μ = 2 η^{μν} I_4` and `{γ_5, γ^μ} = 0`, plus the 8×8 canonical cotangent
     symplectic matrix `Ω_8 ∈ Matrix (Fin 8) (Fin 8) R` (`Ω_8^T = -Ω_8`, `Ω_8^2 = -I_8`) proving
     that opposite-sign phase-space scaling `diag(e^{+ψ} I_4, e^{-ψ} I_4)` preserves `M^T Ω_8 M = Ω_8`
     for all `ψ ∈ R` whereas equal-sign scaling `e^{+ψ} I_8` violates symplecticity for every `ψ ≠ 0`.
  4. Continuum `HasDerivAt` 1-loop Georgi-Quinn-Weinberg RGE ODE solutions, continuous two-stage
     Pati-Salam → SM threshold matching with `sin^2 θ_W(t_GUT) = 3/8`, and FLRW shift-symmetric
     condensate Noether conservation `d/da (a^3 ρ_cond(a)) = 0` locking `w_cond = 0`.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Matrix.Basic
import Mathlib.MeasureTheory.Integral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

noncomputable section

open MeasureTheory intervalIntegral
open scoped Matrix

namespace SPSFTLean.Tier3

/-! ## 1. Continuum Lebesgue Definite Integrals on `S^3` and `CP^{m-1}` (`Papers IV & V`) -/

/-- Exact antiderivative `(χ/2 - sin(2χ)/4)' = sin^2 χ` over all `χ ∈ R`. -/
theorem hasDerivAt_sin_sq_antideriv (chi : ℝ) :
    HasDerivAt (fun x : ℝ => x / 2 - Real.sin (2 * x) / 4) (Real.sin chi ^ 2) chi := by
  have h1 : HasDerivAt (fun x : ℝ => x / 2) (1 / 2) chi := by
    simpa using (hasDerivAt_id chi).div_const 2
  have h2x : HasDerivAt (fun x : ℝ => 2 * x) 2 chi := by
    simpa using (hasDerivAt_id chi).const_mul 2
  have hsin2 : HasDerivAt (fun x : ℝ => Real.sin (2 * x) / 4) (Real.cos (2 * chi) * 2 / 4) chi :=
    ((Real.hasDerivAt_sin (2 * chi)).comp chi h2x).div_const 4
  convert h1.sub hsin2 using 1
  have hcos2 : Real.cos (2 * chi) = 1 - 2 * Real.sin chi ^ 2 := by
    rw [Real.cos_two_mul, Real.cos_sq']
    ring
  rw [hcos2]
  ring

/-- **Continuum `S^3` Denominator Integral:** `∫ χ in 0..π, sin^2 χ = π / 2`. -/
theorem integral_sin_sq_zero_to_pi :
    (∫ chi in (0 : ℝ)..Real.pi, Real.sin chi ^ 2) = Real.pi / 2 := by
  have hderiv : ∀ chi ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => x / 2 - Real.sin (2 * x) / 4) (Real.sin chi ^ 2) chi :=
    fun chi _ => hasDerivAt_sin_sq_antideriv chi
  have hint : IntervalIntegrable (fun chi : ℝ => Real.sin chi ^ 2) volume 0 Real.pi :=
    (Real.continuous_sin.pow 2).intervalIntegrable 0 Real.pi
  rw [integral_eq_sub_of_hasDerivAt hderiv hint]
  simp [Real.sin_two_pi]

/-- Exact antiderivative `(3χ/8 - sin(2χ)/4 + sin(4χ)/32)' = sin^4 χ` over all `χ ∈ R`. -/
theorem hasDerivAt_sin_pow_four_antideriv (chi : ℝ) :
    HasDerivAt
      (fun x : ℝ => 3 * x / 8 - Real.sin (2 * x) / 4 + Real.sin (4 * x) / 32)
      (Real.sin chi ^ 4) chi := by
  have h1 : HasDerivAt (fun x : ℝ => 3 * x / 8) (3 / 8) chi := by
    simpa [mul_div_assoc] using ((hasDerivAt_id chi).const_mul 3).div_const 8
  have h2x : HasDerivAt (fun x : ℝ => 2 * x) 2 chi := by
    simpa using (hasDerivAt_id chi).const_mul 2
  have h4x : HasDerivAt (fun x : ℝ => 4 * x) 4 chi := by
    simpa using (hasDerivAt_id chi).const_mul 4
  have hsin2 : HasDerivAt (fun x : ℝ => Real.sin (2 * x) / 4) (Real.cos (2 * chi) * 2 / 4) chi :=
    ((Real.hasDerivAt_sin (2 * chi)).comp chi h2x).div_const 4
  have hsin4 : HasDerivAt (fun x : ℝ => Real.sin (4 * x) / 32) (Real.cos (4 * chi) * 4 / 32) chi :=
    ((Real.hasDerivAt_sin (4 * chi)).comp chi h4x).div_const 32
  convert (h1.sub hsin2).add hsin4 using 1
  have hcos2 : Real.cos (2 * chi) = 1 - 2 * Real.sin chi ^ 2 := by
    rw [Real.cos_two_mul, Real.cos_sq']
    ring
  have hcos4 : Real.cos (4 * chi) = 2 * Real.cos (2 * chi) ^ 2 - 1 := by
    have h4 : 4 * chi = 2 * (2 * chi) := by ring
    rw [h4, Real.cos_two_mul]
  rw [hcos4, hcos2]
  ring

/-- **Continuum `S^3` Numerator Integral:** `∫ χ in 0..π, sin^4 χ = 3 π / 8`. -/
theorem integral_sin_pow_four_zero_to_pi :
    (∫ chi in (0 : ℝ)..Real.pi, Real.sin chi ^ 4) = 3 * Real.pi / 8 := by
  have hderiv : ∀ chi ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt
        (fun x : ℝ => 3 * x / 8 - Real.sin (2 * x) / 4 + Real.sin (4 * x) / 32)
        (Real.sin chi ^ 4) chi :=
    fun chi _ => hasDerivAt_sin_pow_four_antideriv chi
  have hint : IntervalIntegrable (fun chi : ℝ => Real.sin chi ^ 4) volume 0 Real.pi :=
    (Real.continuous_sin.pow 4).intervalIntegrable 0 Real.pi
  rw [integral_eq_sub_of_hasDerivAt hderiv hint]
  have hsin4pi : Real.sin (4 * Real.pi) = 0 := by
    have h4 : 4 * Real.pi = 2 * Real.pi + 2 * Real.pi := by ring
    rw [h4, Real.sin_add_two_pi, Real.sin_two_pi]
  simp [Real.sin_two_pi, hsin4pi]

/-- **Factor F0 Continuum `S^3` Virial Ratio Theorem:** Evaluates the genuine Lebesgue definite
integrals on `[0, π]` to prove `(∫_0^π sin^4 χ dχ) / (∫_0^π sin^2 χ dχ) = 3 / 4`. -/
theorem instanton_s3_virial_action_ratio_three_quarters :
    (∫ chi in (0 : ℝ)..Real.pi, Real.sin chi ^ 4) /
      (∫ chi in (0 : ℝ)..Real.pi, Real.sin chi ^ 2) = 3 / 4 := by
  rw [integral_sin_pow_four_zero_to_pi, integral_sin_sq_zero_to_pi]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hpi]
  ring

/-- **Priority #10 Continuum Fubini-Study Simplex Normalization Integral:** For every complex
fiber dimension `m ≥ 2`, the radial Fubini-Study holomorphic section norm integral over `[0, 1]`
equals `∫ u in 0..1, (m - 1)(1 - u)^{m - 2} u = 1 / m`. -/
theorem kahler_fubini_study_simplex_normalization_integral (m : ℕ) (hm : 2 ≤ m) :
    (∫ u in (0 : ℝ)..1, ((m : ℝ) - 1) * (1 - u) ^ (m - 2) * u) = 1 / (m : ℝ) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hm
  have hsub2 : 2 + k - 2 = k := by omega
  rw [hsub2]
  have hk2_pos : (0 : ℝ) < ((2 + k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < 2 + k)
  have hk2_ne : ((2 + k : ℕ) : ℝ) ≠ 0 := hk2_pos.ne'
  set c1 : ℝ := ((2 + k : ℕ) : ℝ) - 1
  set c2 : ℝ := ((2 + k : ℕ) : ℝ)
  let G : ℝ → ℝ := fun u => -((1 - u) ^ (k + 1) * (c1 * u + 1)) / c2
  have hderiv : ∀ u ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt G (c1 * (1 - u) ^ k * u) u := by
    intro u _
    have h1mu : HasDerivAt (fun x : ℝ => 1 - x) (-1) u := by
      simpa using (hasDerivAt_const u (1 : ℝ)).sub (hasDerivAt_id u)
    have hpow : HasDerivAt (fun x : ℝ => (1 - x) ^ (k + 1))
        (((k + 1 : ℕ) : ℝ) * (1 - u) ^ k * (-1)) u :=
      h1mu.pow (k + 1)
    have hlin : HasDerivAt (fun x : ℝ => c1 * x + 1) c1 u := by
      simpa using ((hasDerivAt_id u).const_mul c1).add (hasDerivAt_const u (1 : ℝ))
    have hprod := ((hpow.mul hlin).neg).div_const c2
    convert hprod using 1
    have hc1 : c1 = (k : ℝ) + 1 := by
      dsimp [c1]
      push_cast
      ring
    have hc2 : c2 = (k : ℝ) + 2 := by
      dsimp [c2]
      push_cast
      ring
    push_cast
    rw [hc1, hc2]
    have hden : (k : ℝ) + 2 ≠ 0 := by linarith
    field_simp [hden]
    ring
  have hcont : Continuous (fun u : ℝ => c1 * (1 - u) ^ k * u) :=
    (continuous_const.mul ((continuous_const.sub continuous_id).pow k)).mul continuous_id
  have hint : IntervalIntegrable (fun u : ℝ => c1 * (1 - u) ^ k * u) volume 0 1 :=
    hcont.intervalIntegrable 0 1
  rw [integral_eq_sub_of_hasDerivAt hderiv hint]
  dsimp [G, c2]
  simp [zero_pow (Nat.succ_ne_zero k)]
  ring

/-- **Priority #10 Continuum Kähler `16/41` Theorem:** Evaluates the genuine Lebesgue integrals
`Z_tw = ∫_0^1 44 (1 - u)^43 u = 1/45` (`CP^44_ω`) and `Z_fix = ∫_0^1 47 (1 - u)^46 u = 1/48`
(`CP^47_fix`) to derive `Z_tw / Z_fix = 16/15` and `y_K = 16/41` directly from continuum calculus. -/
theorem kahler_yukawa_16_over_41_from_continuum_integrals :
    let zTw := ∫ u in (0 : ℝ)..1, (44 : ℝ) * (1 - u) ^ 43 * u
    let zFix := ∫ u in (0 : ℝ)..1, (47 : ℝ) * (1 - u) ^ 46 * u
    let y0 : ℝ := 3 / 8
    zTw = 1 / 45 ∧
    zFix = 1 / 48 ∧
    zTw / zFix = 16 / 15 ∧
    (y0 * (zTw / zFix)) / ((1 - y0) + y0 * (zTw / zFix)) = 16 / 41 := by
  intro zTw zFix y0
  have h45 := kahler_fubini_study_simplex_normalization_integral 45 (by decide)
  have h48 := kahler_fubini_study_simplex_normalization_integral 48 (by decide)
  norm_num at h45 h48
  have hzTw : zTw = 1 / 45 := h45
  have hzFix : zFix = 1 / 48 := h48
  refine ⟨hzTw, hzFix, ?_, ?_⟩
  · rw [hzTw, hzFix]; norm_num
  · rw [hzTw, hzFix]; dsimp [y0]; norm_num

/-! ## 2. Periodic Trigonometric Hosotani Potential & 3×3 Positive-Definite Hessian (`Gate 96`) -/

/-- Postulated periodic trigonometric Wilson-loop ansatz on `T^3` with positive weights `w_a > 0`
centered on the flux combinations `(9 θ_B - 2, 3 θ_d - θ_B, 9 θ_u - θ_d)`.
*(Epistemic scope note: Lean proves global nonnegativity, fundamental-domain root uniqueness,
gradient stationarity, and strict Hessian positive-definiteness of this trigonometric ansatz;
it does not derive the flux shifts `(9 θ_B - 2, 3 θ_d - θ_B, 9 θ_u - θ_d)` from an ab initio
1-loop gauge functional determinant.)* -/
def hosotaniCosinePotential (w1 w2 w3 thB thD thU : ℝ) : ℝ :=
  w1 * (1 - Real.cos (2 * Real.pi * (9 * thB - 2))) +
  w2 * (1 - Real.cos (2 * Real.pi * (3 * thD - thB))) +
  w3 * (1 - Real.cos (2 * Real.pi * (9 * thU - thD)))

/-- Global nonnegativity of `V_Hos` over all `(θ_B, θ_d, θ_u) ∈ R^3` for `w_1, w_2, w_3 ≥ 0`. -/
theorem hosotaniCosine_nonneg (w1 w2 w3 thB thD thU : ℝ)
    (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2) (hw3 : 0 ≤ w3) :
    0 ≤ hosotaniCosinePotential w1 w2 w3 thB thD thU := by
  unfold hosotaniCosinePotential
  have hc1 : 0 ≤ 1 - Real.cos (2 * Real.pi * (9 * thB - 2)) := by
    linarith [Real.cos_le_one (2 * Real.pi * (9 * thB - 2))]
  have hc2 : 0 ≤ 1 - Real.cos (2 * Real.pi * (3 * thD - thB)) := by
    linarith [Real.cos_le_one (2 * Real.pi * (3 * thD - thB))]
  have hc3 : 0 ≤ 1 - Real.cos (2 * Real.pi * (9 * thU - thD)) := by
    linarith [Real.cos_le_one (2 * Real.pi * (9 * thU - thD))]
  nlinarith

/-- **Periodic Torus Root Uniqueness:** On the fundamental Wilson-flux domain
`|9 θ_B - 2| < 1 ∧ |3 θ_d - θ_B| < 1 ∧ |9 θ_u - θ_d| < 1` with `w_1, w_2, w_3 > 0`,
`V_Hos(θ_B, θ_d, θ_u) = 0` if and only if `(θ_B, θ_d, θ_u) = (2/9, 2/27, 2/243)`. -/
theorem hosotaniCosine_eq_zero_iff_fundamental_domain (w1 w2 w3 thB thD thU : ℝ)
    (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3)
    (hb1 : |9 * thB - 2| < 1) (hb2 : |3 * thD - thB| < 1) (hb3 : |9 * thU - thD| < 1) :
    hosotaniCosinePotential w1 w2 w3 thB thD thU = 0 ↔
      thB = 2 / 9 ∧ thD = 2 / 27 ∧ thU = 2 / 243 := by
  unfold hosotaniCosinePotential
  constructor
  · intro hzero
    have hc1 : 0 ≤ 1 - Real.cos (2 * Real.pi * (9 * thB - 2)) := by
      linarith [Real.cos_le_one (2 * Real.pi * (9 * thB - 2))]
    have hc2 : 0 ≤ 1 - Real.cos (2 * Real.pi * (3 * thD - thB)) := by
      linarith [Real.cos_le_one (2 * Real.pi * (3 * thD - thB))]
    have hc3 : 0 ≤ 1 - Real.cos (2 * Real.pi * (9 * thU - thD)) := by
      linarith [Real.cos_le_one (2 * Real.pi * (9 * thU - thD))]
    have ht1 : w1 * (1 - Real.cos (2 * Real.pi * (9 * thB - 2))) = 0 := by
      nlinarith [mul_nonneg hw1.le hc1, mul_nonneg hw2.le hc2, mul_nonneg hw3.le hc3]
    have ht2 : w2 * (1 - Real.cos (2 * Real.pi * (3 * thD - thB))) = 0 := by
      nlinarith [mul_nonneg hw1.le hc1, mul_nonneg hw2.le hc2, mul_nonneg hw3.le hc3]
    have ht3 : w3 * (1 - Real.cos (2 * Real.pi * (9 * thU - thD))) = 0 := by
      nlinarith [mul_nonneg hw1.le hc1, mul_nonneg hw2.le hc2, mul_nonneg hw3.le hc3]
    have hcos1 : Real.cos (2 * Real.pi * (9 * thB - 2)) = 1 := by
      rcases mul_eq_zero.mp ht1 with hw | hc
      · linarith
      · linarith
    have hcos2 : Real.cos (2 * Real.pi * (3 * thD - thB)) = 1 := by
      rcases mul_eq_zero.mp ht2 with hw | hc
      · linarith
      · linarith
    have hcos3 : Real.cos (2 * Real.pi * (9 * thU - thD)) = 1 := by
      rcases mul_eq_zero.mp ht3 with hw | hc
      · linarith
      · linarith
    have h2pi : 0 < 2 * Real.pi := Real.two_pi_pos
    rw [abs_lt] at hb1 hb2 hb3
    have hx1 : 2 * Real.pi * (9 * thB - 2) = 0 :=
      (Real.cos_eq_one_iff_of_lt_of_lt (by nlinarith) (by nlinarith)).mp hcos1
    have hx2 : 2 * Real.pi * (3 * thD - thB) = 0 :=
      (Real.cos_eq_one_iff_of_lt_of_lt (by nlinarith) (by nlinarith)).mp hcos2
    have hx3 : 2 * Real.pi * (9 * thU - thD) = 0 :=
      (Real.cos_eq_one_iff_of_lt_of_lt (by nlinarith) (by nlinarith)).mp hcos3
    have hp1 : 9 * thB - 2 = 0 := (mul_eq_zero.mp hx1).resolve_left h2pi.ne'
    have hp2 : 3 * thD - thB = 0 := (mul_eq_zero.mp hx2).resolve_left h2pi.ne'
    have hp3 : 9 * thU - thD = 0 := (mul_eq_zero.mp hx3).resolve_left h2pi.ne'
    refine ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl⟩
    norm_num

/-- **Exact `HasDerivAt` Gradient Stationarity of `V_Hos` at `(2/9, 2/27, 2/243)`:**
All three partial derivatives `∂V_Hos/∂θ_B`, `∂V_Hos/∂θ_d`, `∂V_Hos/∂θ_u` exist and vanish at `(2/9, 2/27, 2/243)`. -/
theorem hosotaniCosine_stationary_at_saddle (w1 w2 w3 : ℝ) :
    HasDerivAt (fun x => hosotaniCosinePotential w1 w2 w3 x (2 / 27) (2 / 243)) 0 (2 / 9) ∧
    HasDerivAt (fun y => hosotaniCosinePotential w1 w2 w3 (2 / 9) y (2 / 243)) 0 (2 / 27) ∧
    HasDerivAt (fun z => hosotaniCosinePotential w1 w2 w3 (2 / 9) (2 / 27) z) 0 (2 / 243) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold hosotaniCosinePotential
    have ha1 : HasDerivAt (fun x : ℝ => 2 * Real.pi * (9 * x - 2)) (18 * Real.pi) (2 / 9) := by
      have hlin := ((hasDerivAt_id (2 / 9 : ℝ)).const_mul 9).sub (hasDerivAt_const _ 2)
      convert hlin.const_mul (2 * Real.pi) using 1; ring
    have ha2 : HasDerivAt (fun x : ℝ => 2 * Real.pi * (3 * (2 / 27 : ℝ) - x)) (-2 * Real.pi) (2 / 9) := by
      have hlin := (hasDerivAt_const (2 / 9 : ℝ) (3 * (2 / 27 : ℝ))).sub (hasDerivAt_id _)
      convert hlin.const_mul (2 * Real.pi) using 1; ring
    have hc1 := ((hasDerivAt_const _ (1 : ℝ)).sub ((Real.hasDerivAt_cos _).comp (2 / 9) ha1)).const_mul w1
    have hc2 := ((hasDerivAt_const _ (1 : ℝ)).sub ((Real.hasDerivAt_cos _).comp (2 / 9) ha2)).const_mul w2
    have hc3 := hasDerivAt_const (2 / 9 : ℝ) (w3 * (1 - Real.cos (2 * Real.pi * (9 * (2 / 243) - 2 / 27))))
    convert (hc1.add hc2).add hc3 using 1
    have hz1 : 2 * Real.pi * (9 * (2 / 9 : ℝ) - 2) = 0 := by ring
    have hz2 : 2 * Real.pi * (3 * (2 / 27 : ℝ) - 2 / 9) = 0 := by ring
    rw [hz1, hz2, Real.sin_zero]
    ring
  · unfold hosotaniCosinePotential
    have hc1 := hasDerivAt_const (2 / 27 : ℝ) (w1 * (1 - Real.cos (2 * Real.pi * (9 * (2 / 9) - 2))))
    have ha2 : HasDerivAt (fun y : ℝ => 2 * Real.pi * (3 * y - 2 / 9)) (6 * Real.pi) (2 / 27) := by
      have hlin := ((hasDerivAt_id (2 / 27 : ℝ)).const_mul 3).sub (hasDerivAt_const _ (2 / 9))
      convert hlin.const_mul (2 * Real.pi) using 1; ring
    have ha3 : HasDerivAt (fun y : ℝ => 2 * Real.pi * (9 * (2 / 243 : ℝ) - y)) (-2 * Real.pi) (2 / 27) := by
      have hlin := (hasDerivAt_const (2 / 27 : ℝ) (9 * (2 / 243 : ℝ))).sub (hasDerivAt_id _)
      convert hlin.const_mul (2 * Real.pi) using 1; ring
    have hc2 := ((hasDerivAt_const _ (1 : ℝ)).sub ((Real.hasDerivAt_cos _).comp (2 / 27) ha2)).const_mul w2
    have hc3 := ((hasDerivAt_const _ (1 : ℝ)).sub ((Real.hasDerivAt_cos _).comp (2 / 27) ha3)).const_mul w3
    convert (hc1.add hc2).add hc3 using 1
    have hz2 : 2 * Real.pi * (3 * (2 / 27 : ℝ) - 2 / 9) = 0 := by ring
    have hz3 : 2 * Real.pi * (9 * (2 / 243 : ℝ) - 2 / 27) = 0 := by ring
    rw [hz2, hz3, Real.sin_zero]
    ring
  · unfold hosotaniCosinePotential
    have hc12 := hasDerivAt_const (2 / 243 : ℝ)
      (w1 * (1 - Real.cos (2 * Real.pi * (9 * (2 / 9) - 2))) +
       w2 * (1 - Real.cos (2 * Real.pi * (3 * (2 / 27) - 2 / 9))))
    have ha3 : HasDerivAt (fun z : ℝ => 2 * Real.pi * (9 * z - 2 / 27)) (18 * Real.pi) (2 / 243) := by
      have hlin := ((hasDerivAt_id (2 / 243 : ℝ)).const_mul 9).sub (hasDerivAt_const _ (2 / 27))
      convert hlin.const_mul (2 * Real.pi) using 1; ring
    have hc3 := ((hasDerivAt_const _ (1 : ℝ)).sub ((Real.hasDerivAt_cos _).comp (2 / 243) ha3)).const_mul w3
    convert hc12.add hc3 using 1
    have hz3 : 2 * Real.pi * (9 * (2 / 243 : ℝ) - 2 / 27) = 0 := by ring
    rw [hz3, Real.sin_zero]
    ring

/-- Explicit 3×3 Hessian matrix `H_Hos = ∂^2 V_Hos / ∂θ_i ∂θ_j` at `(2/9, 2/27, 2/243)`. -/
def hosotaniHessian3 (w1 w2 w3 : ℝ) : Matrix (Fin 3) (Fin 3) ℝ
  | 0, 0 => (2 * Real.pi) ^ 2 * (81 * w1 + w2)
  | 0, 1 => (2 * Real.pi) ^ 2 * (-3 * w2)
  | 1, 0 => (2 * Real.pi) ^ 2 * (-3 * w2)
  | 1, 1 => (2 * Real.pi) ^ 2 * (9 * w2 + w3)
  | 1, 2 => (2 * Real.pi) ^ 2 * (-9 * w3)
  | 2, 1 => (2 * Real.pi) ^ 2 * (-9 * w3)
  | 2, 2 => (2 * Real.pi) ^ 2 * (81 * w3)
  | _, _ => 0

/-- **Strict Positive-Definiteness of the 3×3 Hosotani Hessian:** `H_Hos` is symmetric and satisfies
`∑_{i,j} v_i H_{ij} v_j > 0` for every nonzero perturbation `v ∈ R^3` whenever `w_1, w_2, w_3 > 0`. -/
theorem hosotaniHessian3_symmetric_and_pos_def (w1 w2 w3 : ℝ)
    (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) :
    (hosotaniHessian3 w1 w2 w3)ᵀ = hosotaniHessian3 w1 w2 w3 ∧
    ∀ v : Fin 3 → ℝ, (v 0 ≠ 0 ∨ v 1 ≠ 0 ∨ v 2 ≠ 0) →
      0 < ∑ i : Fin 3, ∑ j : Fin 3, v i * hosotaniHessian3 w1 w2 w3 i j * v j := by
  refine ⟨?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [hosotaniHessian3]
  · intro v hv
    have hsos : (∑ i : Fin 3, ∑ j : Fin 3, v i * hosotaniHessian3 w1 w2 w3 i j * v j) =
        (2 * Real.pi) ^ 2 *
          (w1 * (9 * v 0) ^ 2 + w2 * (3 * v 1 - v 0) ^ 2 + w3 * (9 * v 2 - v 1) ^ 2) := by
      simp [Fin.sum_univ_three, hosotaniHessian3]
      ring
    rw [hsos]
    have h2pi_sq : 0 < (2 * Real.pi) ^ 2 := sq_pos_of_pos Real.two_pi_pos
    apply mul_pos h2pi_sq
    by_contra hle
    push_neg at hle
    have t1 : 0 ≤ w1 * (9 * v 0) ^ 2 := mul_nonneg hw1.le (sq_nonneg _)
    have t2 : 0 ≤ w2 * (3 * v 1 - v 0) ^ 2 := mul_nonneg hw2.le (sq_nonneg _)
    have t3 : 0 ≤ w3 * (9 * v 2 - v 1) ^ 2 := mul_nonneg hw3.le (sq_nonneg _)
    have z1 : (9 * v 0) ^ 2 = 0 := by nlinarith
    have z2 : (3 * v 1 - v 0) ^ 2 = 0 := by nlinarith
    have z3 : (9 * v 2 - v 1) ^ 2 = 0 := by nlinarith
    have e1 : 9 * v 0 = 0 := sq_eq_zero_iff.mp z1
    have e2 : 3 * v 1 - v 0 = 0 := sq_eq_zero_iff.mp z2
    have e3 : 9 * v 2 - v 1 = 0 := sq_eq_zero_iff.mp z3
    have hv0 : v 0 = 0 := by linarith
    have hv1 : v 1 = 0 := by linarith
    have hv2 : v 2 = 0 := by linarith
    rcases hv with h0 | h1 | h2
    · exact h0 hv0
    · exact h1 hv1
    · exact h2 hv2

/-! ## 3. Explicit 4×4 Clifford `Cl_{1,3}(R)` & 8×8 Symplectic Cotangent Matrices (`Papers I, IV & V`) -/

/-- Four spacetime indices `{t, x, y, z}` for explicit 4×4 `Matrix Dir4 Dir4 R` operators. -/
inductive Dir4 where
  | t | x | y | z
  deriving DecidableEq

instance : Fintype Dir4 where
  elems := {.t, .x, .y, .z}
  complete := by intro a; cases a <;> simp

lemma sum_dir4 (f : Dir4 → ℝ) :
    (∑ k : Dir4, f k) = f .t + f .x + f .y + f .z := by
  change (Finset.sum {.t, .x, .y, .z} f) = _
  simp [Finset.sum_insert]
  ring

/-- Minkowski metric `η^{μν} = diag(-1, +1, +1, +1)` in mostly-plus signature `(-, +, +, +)`. -/
def etaMinkowski : Dir4 → Dir4 → ℝ
  | .t, .t => -1
  | .x, .x => 1
  | .y, .y => 1
  | .z, .z => 1
  | _, _ => 0

/-- Explicit 4×4 real Majorana representation of `Cl_{1,3}(R)` over `Matrix Dir4 Dir4 R`:
`γ^0 = ε ⊗ I_2`, `γ^1 = σ_1 ⊗ I_2`, `γ^2 = σ_3 ⊗ σ_1`, `γ^3 = σ_3 ⊗ σ_3`. -/
def gammaMajorana : Dir4 → Matrix Dir4 Dir4 ℝ
  | .t, .t, .y => 1
  | .t, .x, .z => 1
  | .t, .y, .t => -1
  | .t, .z, .x => -1
  | .x, .t, .y => 1
  | .x, .x, .z => 1
  | .x, .y, .t => 1
  | .x, .z, .x => 1
  | .y, .t, .x => 1
  | .y, .x, .t => 1
  | .y, .y, .z => -1
  | .y, .z, .y => -1
  | .z, .t, .t => 1
  | .z, .x, .x => -1
  | .z, .y, .y => -1
  | .z, .z, .z => 1
  | _, _, _ => 0

/-- Chiral pseudoscalar matrix `γ_5 = γ^0 γ^1 γ^2 γ^3` in the real Majorana basis. -/
def gammaFiveMajorana : Matrix Dir4 Dir4 ℝ :=
  gammaMajorana .t * gammaMajorana .x * gammaMajorana .y * gammaMajorana .z

/-- Sparse explicit form `σ_3 ⊗ (-ε)` of `γ_5` over `Matrix Dir4 Dir4 R`. -/
def gammaFiveExplicit : Matrix Dir4 Dir4 ℝ
  | .t, .x => -1
  | .x, .t => 1
  | .y, .z => 1
  | .z, .y => -1
  | _, _ => 0

lemma gammaFiveMajorana_eq_explicit : gammaFiveMajorana = gammaFiveExplicit := by
  unfold gammaFiveMajorana
  have hassoc : gammaMajorana .t * gammaMajorana .x * gammaMajorana .y * gammaMajorana .z =
      (gammaMajorana .t * gammaMajorana .x) * (gammaMajorana .y * gammaMajorana .z) := by
    simp [Matrix.mul_assoc]
  rw [hassoc]
  let m01 : Matrix Dir4 Dir4 ℝ
    | .t, .t => 1
    | .x, .x => 1
    | .y, .y => -1
    | .z, .z => -1
    | _, _ => 0
  let m23 : Matrix Dir4 Dir4 ℝ
    | .t, .x => -1
    | .x, .t => 1
    | .y, .z => -1
    | .z, .y => 1
    | _, _ => 0
  have e01 : gammaMajorana .t * gammaMajorana .x = m01 := by
    ext i j
    dsimp [Matrix.mul_apply]; rw [sum_dir4]
    cases i <;> cases j <;> dsimp [gammaMajorana, m01] <;> norm_num
  have e23 : gammaMajorana .y * gammaMajorana .z = m23 := by
    ext i j
    dsimp [Matrix.mul_apply]; rw [sum_dir4]
    cases i <;> cases j <;> dsimp [gammaMajorana, m23] <;> norm_num
  rw [e01, e23]
  ext i j
  dsimp [Matrix.mul_apply]; rw [sum_dir4]
  cases i <;> cases j <;> dsimp [m01, m23, gammaFiveExplicit] <;> norm_num

/-- **Explicit 4×4 `Cl_{1,3}(R)` Clifford Algebra Theorem:** Verifies over `Matrix Dir4 Dir4 R`
that `γ^μ γ^ν + γ^ν γ^μ = 2 η^{μν} I_4` for all `μ, ν ∈ Dir4`, `γ_5^2 = -I_4`, and `{γ_5, γ^μ} = 0`. -/
theorem clifford_1_3_majorana_anticommutator_and_chirality :
    (∀ mu nu : Dir4,
      gammaMajorana mu * gammaMajorana nu + gammaMajorana nu * gammaMajorana mu =
        (2 * etaMinkowski mu nu) • (1 : Matrix Dir4 Dir4 ℝ)) ∧
    gammaFiveMajorana * gammaFiveMajorana = -(1 : Matrix Dir4 Dir4 ℝ) ∧
    (∀ mu : Dir4, gammaFiveMajorana * gammaMajorana mu + gammaMajorana mu * gammaFiveMajorana = 0) := by
  rw [gammaFiveMajorana_eq_explicit]
  refine ⟨?_, ?_, ?_⟩
  · intro mu nu
    ext i j
    dsimp [Matrix.add_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.one_apply]
    rw [sum_dir4, sum_dir4]
    cases mu <;> cases nu <;> cases i <;> cases j <;>
      dsimp [gammaMajorana, etaMinkowski] <;> norm_num
  · ext i j
    dsimp [Matrix.neg_apply, Matrix.mul_apply, Matrix.one_apply]
    rw [sum_dir4]
    cases i <;> cases j <;> dsimp [gammaFiveExplicit] <;> norm_num
  · intro mu
    ext i j
    dsimp [Matrix.add_apply, Matrix.mul_apply]
    rw [sum_dir4, sum_dir4]
    cases mu <;> cases i <;> cases j <;>
      dsimp [gammaFiveExplicit, gammaMajorana] <;> norm_num

/-- Eight canonical phase-space coordinates `(q^t, q^x, q^y, q^z, p_t, p_x, p_y, p_z)` on `T* M_4`. -/
inductive Phase8 where
  | qt | qx | qy | qz | pt | px | py | pz
  deriving DecidableEq

instance : Fintype Phase8 where
  elems := {.qt, .qx, .qy, .qz, .pt, .px, .py, .pz}
  complete := by intro a; cases a <;> simp

lemma sum_phase8 (f : Phase8 → ℝ) :
    (∑ k : Phase8, f k) =
      f .qt + f .qx + f .qy + f .qz + f .pt + f .px + f .py + f .pz := by
  change (Finset.sum {.qt, .qx, .qy, .qz, .pt, .px, .py, .pz} f) = _
  simp [Finset.sum_insert]
  ring

/-- Canonical 8×8 cotangent symplectic form `Ω_8 = [[0, I_4], [-I_4, 0]]` on `T* M_4 ≅ R^4_q ⊕ R^4_p`. -/
def omegaSymp8 : Matrix Phase8 Phase8 ℝ
  | .qt, .pt => 1
  | .qx, .px => 1
  | .qy, .py => 1
  | .qz, .pz => 1
  | .pt, .qt => -1
  | .px, .qx => -1
  | .py, .qy => -1
  | .pz, .qz => -1
  | _, _ => 0

/-- **Canonical Cotangent Symplectic Structure Theorem:** `Ω_8^T = -Ω_8` and `Ω_8^2 = -I_8`. -/
theorem omegaSymp8_skew_and_complex_structure :
    omegaSymp8ᵀ = -omegaSymp8 ∧
    omegaSymp8 * omegaSymp8 = -(1 : Matrix Phase8 Phase8 ℝ) := by
  refine ⟨?_, ?_⟩
  · ext i j
    dsimp [Matrix.transpose_apply, Matrix.neg_apply]
    cases i <;> cases j <;> dsimp [omegaSymp8] <;> norm_num
  · ext i j
    dsimp [Matrix.neg_apply, Matrix.mul_apply, Matrix.one_apply]
    rw [sum_phase8]
    cases i <;> cases j <;> dsimp [omegaSymp8] <;> norm_num

/-- Opposite-sign anisotropic cotangent scaling `M(ψ, s_1, s_2, s_3)` implementing
`q ↦ diag(e^ψ, e^{ψ+s_1}, e^{ψ+s_2}, e^{ψ+s_3}) q`, `p ↦ diag(e^{-ψ}, e^{-ψ-s_1}, e^{-ψ-s_2}, e^{-ψ-s_3}) p`. -/
def phaseSpaceOppositeScale8 (psi s1 s2 s3 : ℝ) : Matrix Phase8 Phase8 ℝ :=
  Matrix.diagonal fun k : Phase8 =>
    match k with
    | .qt => Real.exp psi
    | .qx => Real.exp (psi + s1)
    | .qy => Real.exp (psi + s2)
    | .qz => Real.exp (psi + s3)
    | .pt => Real.exp (-psi)
    | .px => Real.exp (-(psi + s1))
    | .py => Real.exp (-(psi + s2))
    | .pz => Real.exp (-(psi + s3))

/-- Equal-sign conformal phase-space scaling `e^{+ψ} I_8` (`q ↦ e^{+ψ} q`, `p ↦ e^{+ψ} p`). -/
def phaseSpaceEqualScale8 (psi : ℝ) : Matrix Phase8 Phase8 ℝ :=
  Real.exp psi • (1 : Matrix Phase8 Phase8 ℝ)

/-- **Cotangent Conjugate `(q^μ, p_μ)` Symplectic Scaling Theorem (`Paper I`):**
1. Opposite-sign position-vs-momentum scaling `phaseSpaceOppositeScale8 ψ s_1 s_2 s_3`
   (`q^μ ↦ λ_μ q^μ, p_μ ↦ λ_μ^{-1} p_μ`) lies in `Sp(8, R)` (`M^T Ω_8 M = Ω_8`) identically.
2. Equal-sign scaling `e^{+ψ} I_8` (`q ↦ e^{+ψ} q, p ↦ e^{+ψ} p`) preserves `Ω_8` iff `ψ = 0`.
*(Epistemic scope note: this proves opposite scaling between configuration coordinates `q^μ` and
conjugate momenta `p_μ` on `T^*M_4` for any signature; opposite signs between temporal `g_{00} dt^2`
and spatial `g_{ij} dx^i dx^j` metric perturbations on `TM_4` follow separately from the 4D spin-2
Lovelock `C = +2` / Fierz-Pauli action `h_{μν} ∝ T_{μν} - (1/2) η_{μν} T`, yielding `γ_PPN = +1`.)* -/
theorem phase_space_opposite_vs_equal_sign_symplecticity (psi s1 s2 s3 : ℝ) :
    (phaseSpaceOppositeScale8 psi s1 s2 s3)ᵀ * omegaSymp8 *
        (phaseSpaceOppositeScale8 psi s1 s2 s3) = omegaSymp8 ∧
    ((phaseSpaceEqualScale8 psi)ᵀ * omegaSymp8 * (phaseSpaceEqualScale8 psi) = omegaSymp8 ↔
      psi = 0) := by
  have hexp0 : Real.exp psi * Real.exp (-psi) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp0' : Real.exp (-psi) * Real.exp psi = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp1 : Real.exp (psi + s1) * Real.exp (-(psi + s1)) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp1' : Real.exp (-(psi + s1)) * Real.exp (psi + s1) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp2 : Real.exp (psi + s2) * Real.exp (-(psi + s2)) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp2' : Real.exp (-(psi + s2)) * Real.exp (psi + s2) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp3 : Real.exp (psi + s3) * Real.exp (-(psi + s3)) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  have hexp3' : Real.exp (-(psi + s3)) * Real.exp (psi + s3) = 1 := by
    rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
  refine ⟨?_, ?_⟩
  · have hleft : (phaseSpaceOppositeScale8 psi s1 s2 s3)ᵀ * omegaSymp8 =
        fun i j => (match i with
          | .qt => Real.exp psi
          | .qx => Real.exp (psi + s1)
          | .qy => Real.exp (psi + s2)
          | .qz => Real.exp (psi + s3)
          | .pt => Real.exp (-psi)
          | .px => Real.exp (-(psi + s1))
          | .py => Real.exp (-(psi + s2))
          | .pz => Real.exp (-(psi + s3))) * omegaSymp8 i j := by
      ext i j
      dsimp [phaseSpaceOppositeScale8]
      rw [Matrix.diagonal_transpose, Matrix.diagonal_mul]
    rw [hleft]
    ext i j
    dsimp [phaseSpaceOppositeScale8]
    rw [Matrix.mul_diagonal]
    cases i <;> cases j <;>
      dsimp [omegaSymp8] <;>
      simp only [mul_zero, zero_mul, mul_one, one_mul, neg_mul, mul_neg,
        hexp0, hexp0', hexp1, hexp1', hexp2, hexp2', hexp3, hexp3']
  · constructor
    · intro heq
      have h04 := congrArg (fun M => M .qt .pt) heq
      simp [phaseSpaceEqualScale8, omegaSymp8] at h04
      have h2psi : Real.exp (2 * psi) = 1 := by
        have hmul : Real.exp psi * Real.exp psi = Real.exp (2 * psi) := by
          rw [← Real.exp_add]; ring_nf
        linarith
      have hzero : 2 * psi = 0 := Real.exp_injective (h2psi.trans Real.exp_zero.symm)
      linarith
    · rintro rfl
      simp [phaseSpaceEqualScale8]

/-! ## 4. Continuum RGE ODEs & Cosmological Noether Conservation (`Papers II, IV & V`) -/

/-- **Continuum 1-Loop Gauge RGE ODE Theorem (`HasDerivAt`):**
`α_i^{-1}(t) = α_GUT^{-1} - (b_i / 2π)(t - t_GUT)` solves `d(α_i^{-1})/dt = -b_i / (2π)` with
exact UV boundary condition `α_i^{-1}(t_GUT) = α_GUT^{-1}`. -/
theorem one_loop_rge_solution_hasDerivAt (alphaGUTInv b tGUT t : ℝ) :
    let alphaInv := fun x : ℝ => alphaGUTInv - (b / (2 * Real.pi)) * (x - tGUT)
    alphaInv tGUT = alphaGUTInv ∧
    HasDerivAt alphaInv (-b / (2 * Real.pi)) t := by
  intro alphaInv
  refine ⟨by dsimp [alphaInv]; ring, ?_⟩
  dsimp [alphaInv]
  have hlin := (hasDerivAt_id t).sub (hasDerivAt_const t tGUT)
  have hmul := hlin.const_mul (b / (2 * Real.pi))
  convert (hasDerivAt_const t alphaGUTInv).sub hmul using 1
  ring

/-- **Two-Stage Pati-Salam → SM Continuous Threshold Matching & UV `sin^2 θ_W = 3/8`:**
Verifies continuity across `t_R = ln(M_R / μ_0)` and exact `sin^2 θ_W(t_GUT) = 3 / 8` from
canonical `Spin(10)` normalization `α_Y^{-1} = (5/3) α_1^{-1}` for every `α_GUT^{-1} > 0`. -/
theorem twostage_patisalam_sm_rge_matching_and_uv_sin2 (alphaGUTInv bPS bSM tGUT tR : ℝ)
    (hpos : 0 < alphaGUTInv) :
    let stageUV := fun x : ℝ => alphaGUTInv - (bPS / (2 * Real.pi)) * (x - tGUT)
    let alphaRInv := stageUV tR
    let stageIR := fun x : ℝ => alphaRInv - (bSM / (2 * Real.pi)) * (x - tR)
    let sin2UV := alphaGUTInv / (alphaGUTInv + (5 / 3 : ℝ) * alphaGUTInv)
    stageIR tR = stageUV tR ∧
    (∀ t : ℝ, HasDerivAt stageIR (-bSM / (2 * Real.pi)) t) ∧
    sin2UV = 3 / 8 := by
  intro stageUV alphaRInv stageIR sin2UV
  refine ⟨by dsimp [stageIR, alphaRInv]; ring, ?_, ?_⟩
  · intro t
    dsimp [stageIR]
    have hlin := (hasDerivAt_id t).sub (hasDerivAt_const t tR)
    convert (hasDerivAt_const t alphaRInv).sub (hlin.const_mul (bSM / (2 * Real.pi))) using 1
    ring
  · dsimp [sin2UV]
    have hne : alphaGUTInv ≠ 0 := hpos.ne'
    field_simp [hne]
    ring

/-- **FLRW Shift-Symmetric Condensate Noether Conservation (`HasDerivAt`, `Paper II`):**
For `ρ_cond(a) = ρ_0 / a^3` (`a > 0`, `ρ_0 ≠ 0`), proves `(ρ_0 / a^3)' = -3 ρ_0 / a^4`,
comoving conservation `d/da (a^3 (ρ_0 / a^3)) = 0`, and that the FLRW continuity equation
`a ρ_cond'(a) + 3 (1 + w) ρ_cond(a) = 0` holds if and only if `w = 0` (pressureless dust). -/
theorem flrw_shift_symmetric_condensate_noether_conservation_hasDerivAt
    (rho0 a w : ℝ) (ha : 0 < a) (hrho : rho0 ≠ 0) :
    HasDerivAt (fun x : ℝ => rho0 / x ^ 3) (-3 * rho0 / a ^ 4) a ∧
    HasDerivAt (fun x : ℝ => x ^ 3 * (rho0 / x ^ 3)) 0 a ∧
    (a * (-3 * rho0 / a ^ 4) + 3 * (1 + w) * (rho0 / a ^ 3) = 0 ↔ w = 0) := by
  have ha_ne : a ≠ 0 := ha.ne'
  have ha3_ne : a ^ 3 ≠ 0 := pow_ne_zero 3 ha_ne
  have ha4_ne : a ^ 4 ≠ 0 := pow_ne_zero 4 ha_ne
  have hpow3 : HasDerivAt (fun x : ℝ => x ^ 3) (3 * a ^ 2) a := by
    simpa using hasDerivAt_pow 3 a
  have hinv3 := hpow3.inv ha3_ne
  have hrho_deriv : HasDerivAt (fun x : ℝ => rho0 / x ^ 3) (-3 * rho0 / a ^ 4) a := by
    simpa [div_eq_mul_inv] using (hinv3.const_mul rho0).congr_deriv (by field_simp [ha_ne]; ring)
  have hconst : HasDerivAt (fun _ : ℝ => rho0) 0 a := hasDerivAt_const a rho0
  have hcomov : HasDerivAt (fun x : ℝ => x ^ 3 * (rho0 / x ^ 3)) 0 a := by
    refine hconst.congr_of_eventuallyEq ?_
    filter_upwards [eventually_ne_nhds ha_ne] with x hx
    field_simp [hx]
  refine ⟨hrho_deriv, hcomov, ?_⟩
  have hlhs : a * (-3 * rho0 / a ^ 4) + 3 * (1 + w) * (rho0 / a ^ 3) =
      3 * w * (rho0 / a ^ 3) := by
    field_simp [ha_ne]
    ring
  rw [hlhs]
  have hfac_ne : 3 * (rho0 / a ^ 3) ≠ 0 :=
    mul_ne_zero (by norm_num) (div_ne_zero hrho ha3_ne)
  constructor
  · intro hz
    have hmul : 3 * (rho0 / a ^ 3) * w = 0 := by linarith
    exact (mul_eq_zero.mp hmul).resolve_left hfac_ne
  · rintro rfl
    ring

end SPSFTLean.Tier3
