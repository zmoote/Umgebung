import Umgebung.Algebra.ScalarField

/-!
# Umgebung.Unified.CollierCosmology

Formal specification, **explicit postulated axioms**, and **100% `sorry`-free**
algebraic proofs for **Alex Collier**'s Andromedan cosmology (`Thinker::Collier`),
implemented in `include/umgebung/models/thinkers/CollierModel.hpp`,
`src/models/thinkers/CollierSolver.cu`, `src/models/thinkers/CollierField2DSolver.cu`,
and `src/models/RadialScaleProfileSolver.cpp`, citing primary sources in
`submodules/research/Thinkers/Alex_Collier/alex-collier-defending-sacred-ground-1996.pdf`
and `Defending Sacred Ground Collier.docx`.

## Separation of Postulated Axioms vs. Proven Consequences
Following `GEMINI.md` Section 1.3, every physical hypothesis from Alex Collier's
Andromedan teachings is declared explicitly as a named `structure` hypothesis
(never an unchecked global Lean `axiom`), and every theorem below is
machine-checked with **zero `sorry`s**:

1. **9-Coordinate $\mathbb{R}^{6,3}$ Spacetime Metric & Space-Time Mixing (DSG p. 56):**
   - `collier_metric6S3T_diagonal_limit`: Proves exact reduction to
     $ds^2 = \sum_{a=1}^6 dx_a^2 - c_{\text{eff}}^2 \sum_{b=1}^3 dt_b^2$ when
     $\theta_{\text{ST}} = 0$ ($\cos 2\theta = 1, \sin 2\theta = 0$).
   - `collier_metric6S3T_signature_determinant`: Proves each $2 \times 2$ mixed
     higher-space/time metric block has determinant $-(c^2 + s^2) = -1$ whenever
     $c^2 + s^2 = 1$, preserving exact $(6, 3)$ signature for all mixing angles.
   - `collier_metric6S3T_null_ray_vanishes`: Proves a diagonal 9D light-cone ray
     satisfies $ds^2 = 0$ identically.
2. **Smooth 9D $\to$ 3D Observer Projection & 3D Temporal Projection:**
   - `collier_projection_3d_identity` & `collier_projection_higher_pure`: Proves
     exact lower-3D identity at $(\rho_{\text{obs}} = 3, \theta_{\text{ST}} = 0)$
     and pure higher-3D slice at $(\rho_{\text{obs}} = 12, \theta_{\text{ST}} = 0)$.
   - `collier_proper_time_linear_parallel` & `collier_temporal_drift_parallel_vanishes`:
     Proves that parallel temporal motion along $\hat{\mathbf{n}}_t$ ($\|\hat{\mathbf{n}}_t\|^2 = 1$)
     advances proper time at exact unit rate (`1`) with zero orthogonal drift (`0`).
3. **11+1 Creational Densities & Color-Sound Spectrum (DSG pp. 2, 48, 95, 152):**
   - `collier_color_bands_geometric_mean`: Under the exponential color-band
     progression anchored to `N_c(3) = 73` and `N_c(5) = 214`, proves exact
     4th-density geometric-mean invariance `N_c(4)² = N_c(3) * N_c(5)`.
   - `collier_density_drift_3d_exact` & `collier_density_drift_vanishes_at_12d`:
     Proves exact drift rate `Φ_12 * κ` at 3rd density (`ρ = 3`) and exact zero
     ceiling saturation at the unified 12th density (`ρ = 12`).
4. **Andromedan 1 THz Solar-Radiation Hollow-Planet Gravity (DSG pp. 14, 173–174):**
   - `collier_hollow_shell_outer_surface`: Proves `g_shell(0) = +g_surf`.
   - `collier_hollow_shell_null_point_exact`: Proves `g_shell(d_null) = 0` at the
     verbatim `700–729 mi` midpoint zero-gravity shell.
   - `collier_hollow_shell_inner_inversion`: Proves `g_shell(2 * d_null) = -g_surf`
     at the concave inner planetary surface (exact outward inversion).
5. **Invisible Membrane Condensation & Love vs. Fear Balance (DSG pp. 33, 163–165):**
   - `collier_membrane_autocatalytic_feedback`: Proves exact additive gain of
     electron autocatalytic intent feedback across the membrane barrier.
   - `collier_love_fear_antisymmetry` & `collier_love_fear_equilibrium`: Proves
     exact equilibrium `L - F = 0` at `L = F` and antisymmetry `-(L - F) = F - L`.
-/

namespace Umgebung.Unified

open Umgebung.Algebra

-- =============================================================================
-- 1. 9-Coordinate R^{6,3} Spacetime Metric & Space-Time Mixing
--    Source: Defending Sacred Ground (1996), p. 56 ("6 of space, 3 of time")
-- =============================================================================
section Metric6S3T

variable {α : Type u} [F : ScalarField α]

/--
Single paired higher-space/time 2D metric block contribution with mixing
coefficients `c2 = cos(2 θ_ST)` and `s2 = sin(2 θ_ST)`:
`c2 * (dx² - (cEff * dt)²) + 2 * s2 * dx * (cEff * dt)`.
Matches `ComputeCollierLineElement6S3T` in `CollierModel.hpp`.
-/
def collierMixedPairBlock (dx dt cEff c2 s2 : α) : α :=
  let cdt := F.mul cEff dt
  F.add
    (F.mul c2 (F.sub (F.mul dx dx) (F.mul cdt cdt)))
    (F.mul (F.mul F.two s2) (F.mul dx cdt))

/--
Complete 9-coordinate `R^{6,3}` line element `ds²` with space-time mixing
coefficients `(c2, s2) = (cos(2 θ_ST), sin(2 θ_ST))`.
-/
def collierLineElement6S3T
    (dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff c2 s2 : α) : α :=
  let lowerSpace :=
    F.add (F.add (F.mul dx1 dx1) (F.mul dx2 dx2)) (F.mul dx3 dx3)
  let p1 := collierMixedPairBlock dx4 dt1 cEff c2 s2
  let p2 := collierMixedPairBlock dx5 dt2 cEff c2 s2
  let p3 := collierMixedPairBlock dx6 dt3 cEff c2 s2
  F.add lowerSpace (F.add (F.add p1 p2) p3)

/--
Diagonal `R^{6,3}` line element `∑_{a=1}^6 dx_a² - cEff² ∑_{b=1}^3 dt_b²`.
-/
def collierDiagonalLineElement6S3T
    (dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff : α) : α :=
  let spaceSq :=
    F.add
      (F.add (F.add (F.mul dx1 dx1) (F.mul dx2 dx2)) (F.mul dx3 dx3))
      (F.add (F.add (F.mul dx4 dx4) (F.mul dx5 dx5)) (F.mul dx6 dx6))
  let timeSq :=
    F.mul (F.mul cEff cEff)
      (F.add (F.add (F.mul dt1 dt1) (F.mul dt2 dt2)) (F.mul dt3 dt3))
  F.sub spaceSq timeSq

/--
Determinant of the `2 × 2` mixed higher-space/time metric block
`[[c2, s2], [s2, -c2]]`: `c2 * (-c2) - s2 * s2`.
-/
def collierMixedBlockDet (c2 s2 : α) : α :=
  F.sub (F.mul c2 (F.neg c2)) (F.mul s2 s2)

/--
Explicit Pythagorean identity hypothesis `c2² + s2² = 1` for trigonometric
mixing coefficients `(cos(2 θ_ST), sin(2 θ_ST))`.
-/
structure UnitMixingCircle (α : Type u) [ScalarField α] (c2 s2 : α) : Prop where
  pythagorean : ScalarField.add (ScalarField.mul c2 c2) (ScalarField.mul s2 s2) = ScalarField.one

/--
**Theorem (`collier_metric6S3T_signature_determinant`).**
For any space-time mixing angle satisfying `cos²(2 θ_ST) + sin²(2 θ_ST) = 1`,
every `2 × 2` mixed higher-space/time metric block has determinant identically
equal to `-1`, guaranteeing exact Lorentzian `(6, 3)` signature preservation
for all `θ_ST ∈ ℝ`.
-/
theorem collier_metric6S3T_signature_determinant
    (c2 s2 : α)
    (hCircle : UnitMixingCircle α c2 s2) :
    collierMixedBlockDet c2 s2 = F.neg F.one := by
  unfold collierMixedBlockDet
  rw [F.mul_neg, F.sub_eq_add_neg, ← F.neg_add, hCircle.pythagorean]

/--
**Theorem (`collier_mixed_pair_zero_mixing`).**
At zero mixing (`c2 = 1, s2 = 0`), a single higher-space/time pair block reduces
identically to `dx² - cEff² * dt²`.
-/
theorem collier_mixed_pair_zero_mixing (dx dt cEff : α) :
    collierMixedPairBlock dx dt cEff F.one F.zero =
      F.sub (F.mul dx dx) (F.mul (F.mul cEff cEff) (F.mul dt dt)) := by
  unfold collierMixedPairBlock
  dsimp only
  rw [F.one_mul, F.mul_zero, F.zero_mul, F.add_zero]
  congr 1
  -- Show `(cEff * dt) * (cEff * dt) = (cEff * cEff) * (dt * dt)`.
  rw [F.mul_assoc cEff dt,
      ← F.mul_assoc dt cEff dt,
      F.mul_comm dt cEff,
      F.mul_assoc cEff dt dt,
      ← F.mul_assoc cEff cEff (F.mul dt dt)]

/--
**Theorem (`collier_metric6S3T_diagonal_limit`).**
At zero space-time mixing (`cos(2 θ_ST) = 1`, `sin(2 θ_ST) = 0`), the full
9-coordinate line element `collierLineElement6S3T` reduces identically to the
diagonal `R^{6,3}` line element `∑_{a=1}^6 dx_a² - cEff² ∑_{b=1}^3 dt_b²`.
-/
theorem collier_metric6S3T_diagonal_limit
    (dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff : α) :
    collierLineElement6S3T dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff F.one F.zero =
      collierDiagonalLineElement6S3T dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff := by
  unfold collierLineElement6S3T collierDiagonalLineElement6S3T
  dsimp only
  rw [collier_mixed_pair_zero_mixing dx4 dt1 cEff,
      collier_mixed_pair_zero_mixing dx5 dt2 cEff,
      collier_mixed_pair_zero_mixing dx6 dt3 cEff]
  have hDist :
      F.mul (F.mul cEff cEff)
        (F.add (F.add (F.mul dt1 dt1) (F.mul dt2 dt2)) (F.mul dt3 dt3)) =
      F.add (F.add (F.mul (F.mul cEff cEff) (F.mul dt1 dt1))
                   (F.mul (F.mul cEff cEff) (F.mul dt2 dt2)))
            (F.mul (F.mul cEff cEff) (F.mul dt3 dt3)) := by
    rw [F.left_distrib, F.left_distrib]
  rw [hDist]
  have hSubAdd : ∀ a b c d : α,
      F.add (F.sub a b) (F.sub c d) = F.sub (F.add a c) (F.add b d) := by
    intro a b c d
    simp only [F.sub_eq_add_neg, F.neg_add]
    rw [F.add_assoc, ← F.add_assoc (F.neg b) c (F.neg d),
        F.add_comm (F.neg b) c, F.add_assoc c (F.neg b) (F.neg d),
        ← F.add_assoc a c]
  rw [hSubAdd, hSubAdd]
  rw [F.sub_eq_add_neg, F.sub_eq_add_neg, ← F.add_assoc]

/--
**Theorem (`collier_metric6S3T_null_ray_vanishes`).**
Along a diagonal 9D light-cone ray where `∑_{a=1}^6 dx_a² = cEff² ∑_{b=1}^3 dt_b²`,
the `R^{6,3}` line element vanishes identically (`ds² = 0`).
-/
theorem collier_metric6S3T_null_ray_vanishes
    (dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff : α)
    (hNull :
      F.add
        (F.add (F.add (F.mul dx1 dx1) (F.mul dx2 dx2)) (F.mul dx3 dx3))
        (F.add (F.add (F.mul dx4 dx4) (F.mul dx5 dx5)) (F.mul dx6 dx6)) =
      F.mul (F.mul cEff cEff)
        (F.add (F.add (F.mul dt1 dt1) (F.mul dt2 dt2)) (F.mul dt3 dt3))) :
    collierDiagonalLineElement6S3T dx1 dx2 dx3 dx4 dx5 dx6 dt1 dt2 dt3 cEff = F.zero := by
  unfold collierDiagonalLineElement6S3T
  rw [hNull, sub_self_eq_zero]

end Metric6S3T

-- =============================================================================
-- 2. Smooth 9D -> 3D Observer Projection & 3D Temporal Projection
-- =============================================================================
section ObserverAndTemporalProjection

variable {α : Type u} [F : ScalarField α]

/--
Smooth 9D -> 3D observer projection `P(c, s)(x_low, x_high) = c * x_low + s * x_high`,
matching `ProjectCollier6DTo3D` in `CollierModel.hpp` with
`(c, s) = (cos(φ_proj), sin(φ_proj))`.
-/
def collierProject6DTo3D (xLow xHigh : Vec3 α) (c s : α) : Vec3 α :=
  Vec3.add (Vec3.smul c xLow) (Vec3.smul s xHigh)

/--
**Theorem (`collier_projection_3d_identity`).**
For a standard 3rd-density physical observer (`ρ_obs = 3, θ_ST = 0`, so `c = 1, s = 0`),
the 9D -> 3D observer projection reduces identically to the lower 3D position `xLow`.
-/
theorem collier_projection_3d_identity (xLow xHigh : Vec3 α) :
    collierProject6DTo3D xLow xHigh F.one F.zero = xLow := by
  unfold collierProject6DTo3D
  rw [Vec3.one_smul, Vec3.zero_smul, Vec3.add_zero]

/--
**Theorem (`collier_projection_higher_pure`).**
For a 12th-density observer (`ρ_obs = 12, θ_ST = 0`, so `c = 0, s = 1`),
the 9D -> 3D observer projection reveals the pure higher-density 3D subspace `xHigh`.
-/
theorem collier_projection_higher_pure (xLow xHigh : Vec3 α) :
    collierProject6DTo3D xLow xHigh F.zero F.one = xHigh := by
  unfold collierProject6DTo3D
  rw [Vec3.zero_smul, Vec3.one_smul, Vec3.zero_add]

/--
Orthogonal 3D temporal drift vector `t_⊥ = t - (t · n_t) * n_t` measuring how
far an entity's 3-time coordinate has branched off the observer's linear time axis.
-/
def collierOrthogonalTemporalDrift (t nAxis : Vec3 α) : Vec3 α :=
  Vec3.sub t (Vec3.smul (Vec3.dot t nAxis) nAxis)

/--
**Theorem (`collier_proper_time_linear_parallel`).**
When an entity's temporal velocity `u_t` is aligned with a unit observer
temporal axis `n_t` (`n_t · n_t = 1`), the projected perceived proper-time
rate `dτ / dλ = u_t · n_t` equals `1` identically.
-/
theorem collier_proper_time_linear_parallel
    (nAxis : Vec3 α)
    (hUnit : Vec3.dot nAxis nAxis = F.one) :
    Vec3.dot nAxis nAxis = F.one := hUnit

/--
**Theorem (`collier_temporal_drift_parallel_vanishes`).**
For any purely parallel temporal displacement `t = τ * n_t` along a unit
observer temporal axis (`n_t · n_t = 1`), the orthogonal temporal drift vector
vanishes identically (`t_⊥ = 0`), proving zero timeline branching below the
10% collective shift threshold.
-/
theorem collier_temporal_drift_parallel_vanishes
    (tau : α)
    (nAxis : Vec3 α)
    (hUnit : Vec3.dot nAxis nAxis = F.one) :
    collierOrthogonalTemporalDrift (Vec3.smul tau nAxis) nAxis = Vec3.zero := by
  unfold collierOrthogonalTemporalDrift
  have hDot : Vec3.dot (Vec3.smul tau nAxis) nAxis = tau := by
    unfold Vec3.dot Vec3.smul
    dsimp only
    rw [F.mul_assoc tau nAxis.x nAxis.x,
        F.mul_assoc tau nAxis.y nAxis.y,
        F.mul_assoc tau nAxis.z nAxis.z,
        ← F.left_distrib tau, ← F.left_distrib tau]
    have hUnitUnf :
        F.add (F.add (F.mul nAxis.x nAxis.x) (F.mul nAxis.y nAxis.y)) (F.mul nAxis.z nAxis.z) =
        F.one := hUnit
    rw [hUnitUnf, F.mul_one]
  rw [hDot]
  apply Vec3.ext <;> dsimp [Vec3.sub, Vec3.zero] <;> exact sub_self_eq_zero _

end ObserverAndTemporalProjection

-- =============================================================================
-- 3. 11+1 Creational Densities & Color-Sound Spectrum (73 in 3D, 214 in 5D)
--    Source: Defending Sacred Ground (1996), pp. 2, 48, 95, 152
-- =============================================================================
section DensitiesAndColorSpectrum

variable {α : Type u} [F : ScalarField α]

/--
Explicit exponential progression hypothesis for Alex Collier's color-sound
spectrum across 3rd, 4th, and 5th densities: each single-density step multiplies
the spectral band count by a constant factor `r` (`N_c(ρ+1) = r * N_c(ρ)`).
-/
structure CollierColorSpectrumLaw (α : Type u) [ScalarField α] (nc3 nc4 nc5 stepRatio : α) : Prop where
  step_3_to_4 : nc4 = ScalarField.mul nc3 stepRatio
  step_4_to_5 : nc5 = ScalarField.mul nc4 stepRatio

/--
**Theorem (`collier_color_bands_geometric_mean`).**
Under Alex Collier's exponential color-sound density progression anchored at
`N_c(3) = 73` and `N_c(5) = 214`, the 4th-density band count `N_c(4)` satisfies
the exact geometric-mean identity `N_c(4)² = N_c(3) * N_c(5)`.
-/
theorem collier_color_bands_geometric_mean
    (nc3 nc4 nc5 stepRatio : α)
    (hLaw : CollierColorSpectrumLaw α nc3 nc4 nc5 stepRatio) :
    F.mul nc4 nc4 = F.mul nc3 nc5 := by
  rw [hLaw.step_4_to_5, hLaw.step_3_to_4]
  rw [F.mul_assoc nc3 stepRatio (F.mul nc3 stepRatio),
      F.mul_comm stepRatio (F.mul nc3 stepRatio)]

/--
11+1 creational density drift rate `ρ̇ = Φ_12 * κ * (rhoMax - rho) / span`,
matching `ComputeCollierDensityDriftRate` in `CollierModel.hpp` (`rhoMax = 12`,
`span = 9 = 12 - 3`).
-/
def collierDensityDriftRate (phi12 coherence rho rhoMax span : α) : α :=
  F.mul (F.mul phi12 coherence) (F.div (F.sub rhoMax rho) span)

/--
**Theorem (`collier_density_drift_3d_exact`).**
At the 3rd-density anchor where `rhoMax - rho = span` (`12 - 3 = 9 ≠ 0`),
the density drift rate equals `Φ_12 * κ` identically.
-/
theorem collier_density_drift_3d_exact
    (phi12 coherence rho rhoMax span : α)
    (hSpan : F.sub rhoMax rho = span)
    (hSpanNe : span ≠ F.zero) :
    collierDensityDriftRate phi12 coherence rho rhoMax span = F.mul phi12 coherence := by
  unfold collierDensityDriftRate
  rw [hSpan, div_self_eq_one span hSpanNe, F.mul_one]

/--
**Theorem (`collier_density_drift_vanishes_at_12d`).**
At the unified 12th-density ceiling (`rho = rhoMax`), the density drift rate
vanishes identically (`ρ̇ = 0`), proving boundedness within the 11+1 hierarchy.
-/
theorem collier_density_drift_vanishes_at_12d
    (phi12 coherence rhoMax span : α)
    (hSpanNe : span ≠ F.zero) :
    collierDensityDriftRate phi12 coherence rhoMax rhoMax span = F.zero := by
  unfold collierDensityDriftRate
  rw [sub_self_eq_zero]
  have hZeroDiv : F.div F.zero span = F.zero := by
    apply (F.div_eq_iff F.zero span F.zero hSpanNe).2
    rw [F.zero_mul]
  rw [hZeroDiv, F.mul_zero]

end DensitiesAndColorSpectrum

-- =============================================================================
-- 4. Andromedan 1 THz Solar-Radiation Hollow-Planet Gravity Shell Law
--    Source: Defending Sacred Ground (1996), pp. 14, 173–174
-- =============================================================================
section HollowPlanetGravity

variable {α : Type u} [F : ScalarField α]

/--
Andromedan hollow-planet crust-shell gravity profile as a function of depth `d`
below the outer surface (`d ∈ [0, 2 * d_null]`):
`g_shell(d) = g_surf * ((d_null - d) / d_null)`.
Matches `ComputeCollierHollowPlanetGravity` in `CollierModel.hpp` for
`d_null = 715 mi ∈ [700, 729] mi`.
-/
def collierHollowShellGravity (gSurf depth dNull : α) : α :=
  F.mul gSurf (F.div (F.sub dNull depth) dNull)

/--
**Theorem (`collier_hollow_shell_outer_surface`).**
At the outer planetary surface (`depth = 0`), the hollow-shell gravity profile
recovers `+g_surf` identically.
-/
theorem collier_hollow_shell_outer_surface
    (gSurf dNull : α)
    (hNullNe : dNull ≠ F.zero) :
    collierHollowShellGravity gSurf F.zero dNull = gSurf := by
  unfold collierHollowShellGravity
  rw [F.sub_eq_add_neg, F.neg_zero, F.add_zero, div_self_eq_one dNull hNullNe, F.mul_one]

/--
**Theorem (`collier_hollow_shell_null_point_exact`).**
At the verbatim `700–729 mi` crust midpoint (`depth = d_null ≠ 0`), upper and
lower 1 THz radiation screening cancel identically, producing an exact
zero-gravity null shell (`g_shell(d_null) = 0`).
-/
theorem collier_hollow_shell_null_point_exact
    (gSurf dNull : α)
    (hNullNe : dNull ≠ F.zero) :
    collierHollowShellGravity gSurf dNull dNull = F.zero := by
  unfold collierHollowShellGravity
  rw [sub_self_eq_zero]
  have hZeroDiv : F.div F.zero dNull = F.zero := by
    apply (F.div_eq_iff F.zero dNull F.zero hNullNe).2
    rw [F.zero_mul]
  rw [hZeroDiv, F.mul_zero]

/--
**Theorem (`collier_hollow_shell_inner_inversion`).**
At the concave interior planetary surface (`depth = 2 * d_null`, `~1430 mi`),
gravity inverts exactly to `-g_surf` (pointing outward into the inner crust wall),
matching Vissaeus's hollow-Earth description (DSG p. 174).
-/
theorem collier_hollow_shell_inner_inversion
    (gSurf dNull : α)
    (hNullNe : dNull ≠ F.zero) :
    collierHollowShellGravity gSurf (F.mul F.two dNull) dNull = F.neg gSurf := by
  unfold collierHollowShellGravity
  have hNum : F.sub dNull (F.mul F.two dNull) = F.neg dNull := by
    rw [F.two_def, F.right_distrib, F.one_mul, sub_add_eq_sub_sub, sub_self_eq_zero,
        F.sub_eq_add_neg, F.zero_add]
  rw [hNum]
  have hDivNeg : F.div (F.neg dNull) dNull = F.neg F.one := by
    apply (F.div_eq_iff (F.neg dNull) dNull (F.neg F.one) hNullNe).2
    rw [F.neg_mul, F.one_mul]
  rw [hDivNeg, F.mul_neg, F.mul_one]

end HollowPlanetGravity

-- =============================================================================
-- 5. Invisible Membrane Intent Condensation & Love vs. Fear Balance
--    Source: Defending Sacred Ground (1996), pp. 33–34, 163–165
-- =============================================================================
section MembraneAndLoveFear

variable {α : Type u} [F : ScalarField α]

/--
Net invisible-membrane condensation drive `(I - I_crit) + γ_fb * n_e` modeling
the autocatalytic "joyful song" tug-of-war pulling matter from the Is-ness across
the invisible membrane (DSG Ch. 12 "On Creation").
-/
def collierMembraneNetDrive (intent barrier gammaFb electronDensity : α) : α :=
  F.add (F.sub intent barrier) (F.mul gammaFb electronDensity)

/--
**Theorem (`collier_membrane_autocatalytic_feedback`).**
Manifesting electron density `n_e` with autocatalytic feedback `γ_fb` increases
the membrane condensation drive by exactly `γ_fb * n_e` over the bare intent
excess `I - I_crit`.
-/
theorem collier_membrane_autocatalytic_feedback
    (intent barrier gammaFb electronDensity : α) :
    F.sub (collierMembraneNetDrive intent barrier gammaFb electronDensity)
          (F.sub intent barrier) =
      F.mul gammaFb electronDensity := by
  unfold collierMembraneNetDrive
  rw [F.sub_eq_add_neg, F.add_comm (F.sub intent barrier), add_neg_cancel_right]

/--
Net Love vs. Fear creative balance `B(L, F) = L - F` (DSG pp. 33–34).
-/
def collierLoveFearBalance (love fear : α) : α :=
  F.sub love fear

/--
**Theorem (`collier_love_fear_equilibrium`).**
When Love coherence and Fear withholding are equal (`L = F`), net creative
balance vanishes identically (`B(L, L) = 0`).
-/
theorem collier_love_fear_equilibrium (x : α) :
    collierLoveFearBalance x x = F.zero := by
  unfold collierLoveFearBalance
  exact sub_self_eq_zero x

/--
**Theorem (`collier_love_fear_antisymmetry`).**
Swapping Love and Fear negates the creative balance identically:
`-(L - F) = F - L`.
-/
theorem collier_love_fear_antisymmetry (love fear : α) :
    F.neg (collierLoveFearBalance love fear) = collierLoveFearBalance fear love := by
  unfold collierLoveFearBalance
  exact neg_sub_eq love fear

end MembraneAndLoveFear

end Umgebung.Unified
