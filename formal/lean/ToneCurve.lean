/-
The HDR highlight curve of `tone_ratio` in shared/shaders.wgsl, over the real numbers (not the GPU's floats).

`h` is the headroom (peak / SDR white, at least 1), `s` the strength times the adaptive easing (both in [0, 1], so their product is
too), `y` the linear luma after shadow gamma. The exponents are any non-negative `p` and `q` (the shader uses 2.8 and 12).
-/
import Mathlib

namespace ToneCurve

noncomputable section

/-- The weight of the mid-range term. -/
def a₁ (h : ℝ) : ℝ := min 2.3 (h - 1)

def boost (h p q y : ℝ) : ℝ := a₁ h * y ^ p + (h - 1 - a₁ h) * y ^ q

/-- Output luma. The shader floors the base of the powers at 1e-6. -/
def curve (h s p q y : ℝ) : ℝ := y * (1 + s * boost h p q (max y 1e-6))

variable {h s p q x y : ℝ}

lemma a₁_nonneg (hh : 1 ≤ h) : 0 ≤ a₁ h := le_min (by norm_num) (by linarith)

lemma rest_nonneg (h : ℝ) : 0 ≤ h - 1 - a₁ h := sub_nonneg.mpr (min_le_right _ _)

lemma boost_nonneg (hh : 1 ≤ h) (hy : 0 ≤ y) : 0 ≤ boost h p q y :=
  add_nonneg (mul_nonneg (a₁_nonneg hh) (Real.rpow_nonneg hy _)) (mul_nonneg (rest_nonneg h) (Real.rpow_nonneg hy _))

lemma boost_mono (hh : 1 ≤ h) (hp : 0 ≤ p) (hq : 0 ≤ q) (hx : 0 ≤ x) (hxy : x ≤ y) : boost h p q x ≤ boost h p q y :=
  add_le_add (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hx hxy hp) (a₁_nonneg hh))
    (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hx hxy hq) (rest_nonneg h))

/-- The curve never rises slower than its input, so it cannot flatten or dip. -/
theorem expands (hh : 1 ≤ h) (hs : 0 ≤ s) (hp : 0 ≤ p) (hq : 0 ≤ q) (hx : 0 ≤ x) (hxy : x ≤ y) :
    y - x ≤ curve h s p q y - curve h s p q x := by
  have floor_nonneg : ∀ z : ℝ, 0 ≤ max z 1e-6 := fun z => le_trans (by norm_num) (le_max_right z 1e-6)
  have hB : boost h p q (max x 1e-6) ≤ boost h p q (max y 1e-6) :=
    boost_mono hh hp hq (floor_nonneg x) (max_le_max hxy le_rfl)
  have hmul : x * boost h p q (max x 1e-6) ≤ y * boost h p q (max y 1e-6) :=
    mul_le_mul hxy hB (boost_nonneg hh (floor_nonneg x)) (le_trans hx hxy)
  have := mul_le_mul_of_nonneg_left hmul hs
  unfold curve
  linarith

theorem strictly_increasing (hh : 1 ≤ h) (hs : 0 ≤ s) (hp : 0 ≤ p) (hq : 0 ≤ q) (hx : 0 ≤ x) (hxy : x < y) :
    curve h s p q x < curve h s p q y := by
  have := expands hh hs hp hq hx hxy.le
  linarith

/-- Black stays black. -/
theorem curve_zero : curve h s p q 0 = 0 := by simp [curve]

/-- At full strength SDR white reaches the display peak. -/
theorem curve_one : curve h 1 p q 1 = h := by
  have hfloor : max (1 : ℝ) 1e-6 = 1 := max_eq_left (by norm_num)
  simp only [curve, boost, hfloor, Real.one_rpow]
  ring

/-- Strength 0 is the identity. -/
theorem curve_off : curve h 0 p q y = y := by simp [curve]

end

end ToneCurve
