import Umgebung.Algebra.ScalarField

/-!
# Umgebung.Mainstream.AlcubierreGR

Formal specification and **100% `sorry`-free** algebraic proofs for the Pillar 1
textbook General Relativity `FieldGrid2D` baseline **`Mainstream::AlcubierreGR`**
(`include/umgebung/models/mainstream/AlcubierreGRSolver.hpp` and
`src/models/mainstream/AlcubierreGRSolver.cu`), implementing Miguel Alcubierre's
exact 3+1 ADM warp-drive metric (*Class. Quantum Grav.* 11 (1994) L73–L77):

## Proven Theorem Catalog (`sorry`-Free)
1. `alcubierre_core_shaping_unity`:
   At the bubble center `r_s = 0` where `tanh(σ(0 + R)) = T` and `tanh(σ(0 - R)) = -T`,
   the top-hat shaping function `(T - (-T)) / (2 * T) = 1` identically for `T ≠ 0`.
2. `alcubierre_exterior_minkowski`:
   Outside the warp bubble (`f = 0`), `g_00 = -1` identically (asymptotically flat
   Minkowski spacetime).
3. `alcubierre_center_g00_exact`:
   At the bubble center (`f = 1`), `g_00 = β_s² - 1` identically (yielding superluminal
   `g_00 > 0` whenever `β_s² > 1`).
4. `alcubierre_distortion_exact`:
   The metric distortion observable `1 + g_00` equals `(β_s * f)²` identically,
   directly matching `|1 + g_00(x, y)|` on the `FieldGrid2D` comparison grid.
5. `alcubierre_york_antisymmetry`:
   The York extrinsic curvature expansion scalar `θ(dx, r_s, df/dr, β_s)` is strictly
   antisymmetric under `dx ↦ -dx`: `θ(-dx) = -θ(dx)` (volume contraction ahead of
   the bubble equals volume expansion behind it).
6. `alcubierre_axis_energy_zero`:
   Along the longitudinal symmetry axis (`y = 0`), the Eulerian WEC energy density
   `ρ_E = T_{μν} n^μ n^ν` vanishes identically (`ρ_E = 0`).
7. `alcubierre_unit_lapse_zero_adm_accel`:
   Because Alcubierre's metric fixes constant unit lapse `α ≡ 1` everywhere
   (`ln α_R = ln α_L = 0`), the discrete central-difference ADM Eulerian proper
   acceleration `a_adm = c² * ((ln α_R - ln α_L) / (2 * dx))` vanishes identically
   (`a_adm = 0`), proving free-fall inside the bubble in direct contrast with
   modulated-lapse metrics.
-/

namespace Umgebung.Mainstream

open Umgebung.Algebra

section AlcubierreMetric

variable {α : Type u} [F : ScalarField α]

/--
Alcubierre (1994, Eq. 8) 3+1 ADM time-time metric component
`g_00(f, β_s) = -(1 - (β_s * f)²)` with unit lapse `α = 1`, matching
`ComputeAlcubierreMetricG00` in `AlcubierreGRSolver.hpp`.
-/
def alcubierreG00 (shapingF betaS : α) : α :=
  F.neg (F.sub F.one (F.mul (F.mul betaS shapingF) (F.mul betaS shapingF)))

/--
Alcubierre (1994, Eq. 12) York extrinsic curvature expansion scalar
`θ(dx, r_s, dfDr, β_s) = β_s * (dx / r_s) * dfDr`, matching
`ComputeAlcubierreYorkExpansion` in `AlcubierreGRSolver.hpp`.
-/
def alcubierreYorkExpansion (dx rs dfDr betaS : α) : α :=
  F.mul (F.mul betaS (F.div dx rs)) dfDr

/--
Alcubierre (1994, Eq. 19) Eulerian energy density
`ρ_E = -prefactor * (1/4) * β_s² * (y / r_s)² * (dfDr)²`, matching
`ComputeAlcubierreEnergyDensitySI` in `AlcubierreGRSolver.hpp`.
-/
def alcubierreEnergyDensity (prefactor y rs dfDr betaS : α) : α :=
  F.neg (F.mul prefactor
    (F.mul (F.mul (F.mul (F.div F.one F.four) (F.mul betaS betaS))
                  (F.mul (F.div y rs) (F.div y rs)))
           (F.mul dfDr dfDr)))

/--
Discrete 1D central-difference ADM lapse-gradient proper acceleration
`a_adm = c² * ((lnAlphaRight - lnAlphaLeft) / (2 * dx))`.
-/
def admCentralDiffProperAccel (c lnAlphaRight lnAlphaLeft dx : α) : α :=
  F.mul (F.mul c c) (F.div (F.sub lnAlphaRight lnAlphaLeft) (F.mul F.two dx))

/--
**Theorem (`alcubierre_core_shaping_unity`, Alcubierre 1994 Eq. 8).**
At the bubble center `r_s = 0` where `tanh(σ R) = T ≠ 0` and `tanh(-σ R) = -T`,
the Alcubierre top-hat shaping function evaluates identically to `1`:
`(T - (-T)) / (2 * T) = 1`.
-/
theorem alcubierre_core_shaping_unity (T : α) (hT : T ≠ F.zero) :
    F.div (F.sub T (F.neg T)) (F.mul F.two T) = F.one := by
  have hNum : F.sub T (F.neg T) = F.mul F.two T := by
    rw [F.sub_eq_add_neg, F.neg_neg, F.two_def, F.right_distrib, F.one_mul]
  have hDenNe : F.mul F.two T ≠ F.zero := F.mul_ne_zero F.two T F.two_ne_zero hT
  rw [hNum, div_self_eq_one _ hDenNe]

/--
**Theorem (`alcubierre_exterior_minkowski`).**
Outside the warp bubble (`f = 0`), the Alcubierre metric reduces identically
to flat Minkowski spacetime `g_00 = -1`.
-/
theorem alcubierre_exterior_minkowski (betaS : α) :
    alcubierreG00 F.zero betaS = F.neg F.one := by
  unfold alcubierreG00
  rw [F.mul_zero, F.zero_mul, F.sub_eq_add_neg, F.neg_zero, F.add_zero]

/--
**Theorem (`alcubierre_center_g00_exact`).**
At the center of the Alcubierre warp bubble (`f = 1`), `g_00 = β_s² - 1`
identically.
-/
theorem alcubierre_center_g00_exact (betaS : α) :
    alcubierreG00 F.one betaS = F.sub (F.mul betaS betaS) F.one := by
  unfold alcubierreG00
  rw [F.mul_one, neg_sub_eq]

/--
**Theorem (`alcubierre_distortion_exact`).**
Everywhere on the 2D equatorial slice, `1 + g_00(f, β_s) = (β_s * f)²`,
verifying exact alignment between the signed ADM metric `g_00` and the
non-negative `FieldGrid2D` distortion observable `|1 + g_00|`.
-/
theorem alcubierre_distortion_exact (shapingF betaS : α) :
    F.add F.one (alcubierreG00 shapingF betaS) =
      F.mul (F.mul betaS shapingF) (F.mul betaS shapingF) := by
  unfold alcubierreG00
  rw [neg_sub_eq, F.sub_eq_add_neg, F.add_comm F.one,
      F.add_assoc, F.neg_add_cancel, F.add_zero]

/--
**Theorem (`alcubierre_york_antisymmetry`, Alcubierre 1994 Eq. 12).**
The York extrinsic curvature volume expansion scalar is strictly antisymmetric
across the bubble center (`dx ↦ -dx`): volume contraction ahead of the bubble
exactly mirrors volume expansion behind it.
-/
theorem alcubierre_york_antisymmetry (dx rs dfDr betaS : α) (hrs : rs ≠ F.zero) :
    alcubierreYorkExpansion (F.neg dx) rs dfDr betaS =
      F.neg (alcubierreYorkExpansion dx rs dfDr betaS) := by
  unfold alcubierreYorkExpansion
  have hDivNeg : F.div (F.neg dx) rs = F.neg (F.div dx rs) := by
    apply (F.div_eq_iff (F.neg dx) rs (F.neg (F.div dx rs)) hrs).2
    rw [F.neg_mul, F.div_mul_cancel dx rs hrs]
  rw [hDivNeg, F.mul_neg, F.neg_mul]

/--
**Theorem (`alcubierre_axis_energy_zero`, Alcubierre 1994 Eq. 19).**
Along the longitudinal axis of motion (`y = 0`), the Eulerian WEC energy
density vanishes identically (`ρ_E = 0`) for any `r_s ≠ 0`.
-/
theorem alcubierre_axis_energy_zero (prefactor rs dfDr betaS : α) (hrs : rs ≠ F.zero) :
    alcubierreEnergyDensity prefactor F.zero rs dfDr betaS = F.zero := by
  unfold alcubierreEnergyDensity
  have hZeroDiv : F.div F.zero rs = F.zero := by
    apply (F.div_eq_iff F.zero rs F.zero hrs).2
    rw [F.zero_mul]
  rw [hZeroDiv, F.zero_mul, F.mul_zero, F.zero_mul, F.mul_zero, F.neg_zero]

/--
**Theorem (`alcubierre_unit_lapse_zero_adm_accel`).**
Because Alcubierre's metric fixes constant unit lapse `α ≡ 1` (`ln α = 0` at
all grid points), the central-difference ADM Eulerian proper acceleration
`a_adm = c² * ((0 - 0) / (2 * dx))` vanishes identically for any `dx ≠ 0`.
-/
theorem alcubierre_unit_lapse_zero_adm_accel (c dx : α) (hdx : dx ≠ F.zero) :
    admCentralDiffProperAccel c F.zero F.zero dx = F.zero := by
  unfold admCentralDiffProperAccel
  have hDenNe : F.mul F.two dx ≠ F.zero := F.mul_ne_zero F.two dx F.two_ne_zero hdx
  have hZeroDiv : F.div F.zero (F.mul F.two dx) = F.zero := by
    apply (F.div_eq_iff F.zero (F.mul F.two dx) F.zero hDenNe).2
    rw [F.zero_mul]
  rw [sub_self_eq_zero, hZeroDiv, F.mul_zero]

end AlcubierreMetric

end Umgebung.Mainstream
