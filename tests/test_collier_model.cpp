/**
 * @file test_collier_model.cpp
 * @brief Comprehensive automated CTest verification suite for `Thinker::Collier`
 *        (**Alex Collier**'s *Defending Sacred Ground* (1996) Andromedan cosmology)
 *        across ALL THREE explicit `SimulationDomain`s (`NBodyDynamics`,
 *        `FieldGrid2D`, and `RadialAndScaleProfile`):
 *   1. Pure analytical $\mathbb{R}^{6,3}$ metric, space-time mixing, variable $c_{\text{eff}}$,
 *      and Speed-of-Thought ($10^9\,\text{ly/s}$) vs. 3D Light-Speed ($300{,}000\,\text{km/s}$) checks.
 *   2. Exact color-sound spectrum benchmarks: $N_c(3) = 73$, $N_c(5) = 214$, and
 *      geometric-mean 4th-density invariant $N_c(4)^2 = 73 \times 214$.
 *   3. Verbatim 1 THz solar-radiation gravity `29.3 mi` diameter gate, hollow-Earth
 *      zero-gravity null shell (`700–729 mi`), inverted inner concave surface (`-1.0`),
 *      and `10 -> 100 mi` shadowless diffuse interior luminosity.
 *   4. Invisible membrane autocatalytic electron condensation & Love vs. Fear balance.
 *   5. Proper-time projection along $\hat{\mathbf{n}}_t$ & smooth 9D $\to$ 3D observer projection.
 *   6. GPU `FieldGrid2D` verification for BOTH modes (`BlackHole12DPhaseGrid` 10% cascade
 *      + fear weight gain + membrane condensation, and `HollowPlanetGravitySlice` zero-G ring).
 *   7. `RadialAndScaleProfile` verification for BOTH sweeps (`CollierHollowGravity` vs
 *      solid-sphere baseline, and `CollierDensitySpectrum` vs constant 3D baseline).
 *   8. GPU `NBodyDynamics` 10% collective threshold gating & dynamic crossing on
 *      `collier_6s3t_density_shift.umgebung` with dual-stream A/B overlay vs `Mainstream::Newtonian`.
 */

#include "umgebung/compute/CUDAContext.hpp"
#include "umgebung/core/SystemProfiler.hpp"
#include "umgebung/models/ModelRegistry.hpp"
#include "umgebung/models/thinkers/CollierModel.hpp"
#include "umgebung/scene/UniverseScene.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

    int gFailedAssertions = 0;

    void ExpectTrue(bool condition, const char* exprText, const char* testName) {
        if (!condition) {
            std::cerr << "[FAIL] " << testName << ": assertion failed -> " << exprText << std::endl;
            ++gFailedAssertions;
        }
    }

    /**
     * @brief Verifies R^{6,3} metric evaluation, space-time mixing, variable c_eff, and thought speed.
     */
    void TestMetricAndLightVsThoughtSpeed() {
        const char* testName = "TestMetricAndLightVsThoughtSpeed";
        using namespace umgebung::models::thinkers;

        // 1. Variable c_eff(rho, kappa) and Speed of Thought (10^9 ly/s vs 300,000 km/s).
        const double c0 = collier_constants::kLightSpeed3DMPerS;
        ExpectTrue(std::abs(c0 - 3.0e8) < 1.0, "3D speed of light is 300,000 km/s (3e8 m/s)", testName);
        ExpectTrue(ComputeCollierThoughtToLightSpeedRatio() > 3.0e16,
                   "Speed of thought (10^9 ly/s) exceeds 3e16 * c_3D", testName);

        const double cAt3D = ComputeCollierEffectiveLightSpeed(c0, 0.2, 3.0, 0.9);
        ExpectTrue(std::abs(cAt3D - c0) < 1.0e-6, "c_eff(3.0, kappa) == c0 exactly", testName);

        const double cZeroCoh = ComputeCollierEffectiveLightSpeed(c0, 0.2, 7.0, 0.0);
        ExpectTrue(std::abs(cZeroCoh - c0) < 1.0e-6, "c_eff(rho, 0) == c0 exactly", testName);

        const double cAt5D = ComputeCollierEffectiveLightSpeed(100.0, 0.25, 5.0, 0.8);
        const double expectedC5D = 100.0 * std::exp(0.25 * 0.8 * (5.0 - 3.0));
        ExpectTrue(std::abs(cAt5D - expectedC5D) < 1.0e-12, "c_eff(5.0, 0.8) matches analytic exp formula", testName);

        // 2. Diagonal R^{6,3} line element at theta_ST = 0.
        const double cEff = 2.0;
        const double ds2Diag = ComputeCollierLineElement6S3T(
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            0.5, 1.0, 1.5,
            cEff, 0.0
        );
        const double expectedSpaceSq = 1.0 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0;
        const double expectedTimeSq = (cEff * cEff) * (0.25 + 1.0 + 2.25);
        ExpectTrue(std::abs(ds2Diag - (expectedSpaceSq - expectedTimeSq)) < 1.0e-12,
                   "R^{6,3} diagonal line element matches sum(dx^2) - c_eff^2 * sum(dt^2)", testName);

        const double ds2Timelike = ComputeCollierLineElement6S3T(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 1.0, 1.0,
            cEff, 0.0
        );
        ExpectTrue(std::abs(ds2Timelike - (-12.0)) < 1.0e-12, "Pure 3T interval yields ds^2 = -3 * c_eff^2", testName);

        const double ds2Null = ComputeCollierLineElement6S3T(
            2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            2.0, 0.0
        );
        ExpectTrue(std::abs(ds2Null) < 1.0e-12, "Null ray yields ds^2 == 0", testName);

        const double halfPiOver2 = 0.25 * constants::kPi;
        const double ds2Mixed = ComputeCollierLineElement6S3T(
            0.0, 0.0, 0.0, 3.0, 0.0, 0.0,
            2.0, 0.0, 0.0,
            1.5, halfPiOver2
        );
        ExpectTrue(std::abs(ds2Mixed - 18.0) < 1.0e-12,
                   "Space-time mixing theta_ST = pi/4 activates exact cross term", testName);
    }

    /**
     * @brief Verifies exact color-sound spectrum benchmarks N_c(3)=73, N_c(5)=214, and 4D geometric mean.
     */
    void TestColorSoundSpectrumAndMembrane() {
        const char* testName = "TestColorSoundSpectrumAndMembrane";
        using namespace umgebung::models::thinkers;

        const double nc3 = ComputeCollierColorBandCount(3.0);
        const double nc4 = ComputeCollierColorBandCount(4.0);
        const double nc5 = ComputeCollierColorBandCount(5.0);
        const double nc1 = ComputeCollierColorBandCount(1.0);
        const double nc12 = ComputeCollierColorBandCount(12.0);

        ExpectTrue(std::abs(nc3 - 73.0) < 1.0e-12, "N_c(3.0) == 73.0 exactly", testName);
        ExpectTrue(std::abs(nc5 - 214.0) < 1.0e-12, "N_c(5.0) == 214.0 exactly", testName);
        ExpectTrue(std::abs((nc4 * nc4) - (nc3 * nc5)) < 1.0e-10,
                   "Exact 4th-density geometric-mean identity N_c(4)^2 == 73 * 214 (matches Lean 4)", testName);
        ExpectTrue(nc1 > 0.0 && nc1 < nc3 && nc4 > nc3 && nc4 < nc5 && nc12 > nc5,
                   "Color-sound spectrum strictly monotonic across 11+1 densities", testName);

        // Density drift matches Lean 4 boundary theorems (exact Phi*kappa at 3D, zero at 12D).
        ExpectTrue(std::abs(ComputeCollierDensityDriftRate(0.5, 0.8, 3.0) - 0.4) < 1.0e-14,
                   "Density drift equals Phi_12 * kappa identically at 3rd density", testName);
        ExpectTrue(std::abs(ComputeCollierDensityDriftRate(0.5, 0.8, 12.0)) < 1.0e-15,
                   "Density drift vanishes identically at 12th-density ceiling", testName);

        // Invisible membrane autocatalytic electron condensation & Love vs Fear balance.
        ExpectTrue(ComputeCollierMembraneElectronRate(0.2, 0.35, 0.0, 0.25) == 0.0,
                   "Sub-threshold bare intent yields zero membrane condensation", testName);
        const double bareRate = ComputeCollierMembraneElectronRate(0.6, 0.35, 0.0, 0.25);
        const double boostedRate = ComputeCollierMembraneElectronRate(0.6, 0.35, 2.0, 0.25);
        ExpectTrue(std::abs((boostedRate - bareRate) - 0.5) < 1.0e-14,
                   "Autocatalytic electron feedback adds exact gamma_fb * n_e to membrane drive", testName);
        ExpectTrue(std::abs(ComputeCollierLoveFearBalance(0.7, 0.7)) < 1.0e-15,
                   "Love-Fear equilibrium vanishes at L == F", testName);
        ExpectTrue(ComputeCollierFearWeightRate(0.1, 1.0, 0.5) > 0.0 &&
                   ComputeCollierFearWeightRate(0.8, 1.0, 0.5) == 0.0,
                   "Fear pockets (coh < 0.5) gain resistance weight while Love regions (coh >= 0.5) do not", testName);
    }

    /**
     * @brief Verifies verbatim Andromedan 1 THz solar-radiation gravity (29.3 mi gate & hollow shell null).
     */
    void TestHollowPlanet1THzGravityLaw() {
        const char* testName = "TestHollowPlanet1THzGravityLaw";
        using namespace umgebung::models::thinkers;

        // 29.3-mile minimum diameter gate.
        ExpectTrue(ComputeCollierGravityBodyGate(29.2) == 0.0, "Body < 29.3 mi has zero Collier gravity gate", testName);
        ExpectTrue(ComputeCollierGravityBodyGate(29.3) == 1.0, "Body >= 29.3 mi activates Collier gravity gate", testName);
        ExpectTrue(ComputeCollierHollowPlanetGravity(10.0, 10.0, 2.0, 20.0) == 0.0,
                   "Small asteroid (D = 20 mi < 29.3 mi) exerts zero Collier gravity", testName);

        // Hollow Earth (R_outer = 3959 mi, d_null = 715 mi in [700, 729], R_inner = 2529 mi).
        const double outerR = collier_constants::kHollowEarthOuterRadiusMiles;
        const double dNull = collier_constants::kHollowShellNullDepthNominalMiles;
        const double innerR = outerR - (2.0 * dNull);

        ExpectTrue(std::abs(ComputeCollierHollowPlanetGravity(outerR, outerR, dNull) - 1.0) < 1.0e-14,
                   "Hollow Earth outer surface gravity == +1.0", testName);
        ExpectTrue(ComputeCollierHollowPlanetGravity(outerR - 5.0, outerR, dNull) < 1.0,
                   "Gravity drops below 1.0 at verbatim 5-mile depth", testName);
        ExpectTrue(std::abs(ComputeCollierHollowPlanetGravity(outerR - dNull, outerR, dNull)) < 1.0e-14,
                   "Hollow Earth shell null point at d=715 mi has exact ZERO gravity (matches Lean 4)", testName);
        ExpectTrue(std::abs(ComputeCollierHollowPlanetGravity(innerR, outerR, dNull) - (-1.0)) < 1.0e-14,
                   "Hollow Earth concave inner surface at d=1430 mi inverts to -1.0 (matches Lean 4)", testName);
        ExpectTrue(std::abs(ComputeCollierHollowPlanetGravity(0.0, outerR, dNull)) < 1.0e-14,
                   "Gravity vanishes at central inner sun r = 0", testName);
        ExpectTrue(std::abs(ComputeCollierHollowPlanetGravity(2.0 * outerR, outerR, dNull) - 0.25) < 1.0e-14,
                   "Exterior gravity obeys 1/r^2 (0.25 at 2 * R_outer)", testName);

        // Interior diffuse luminosity (10 mi onset -> 100 mi shadowless).
        ExpectTrue(ComputeCollierHollowInteriorLuminosity(5.0) == 0.0, "Zero interior glow above 10 mi depth", testName);
        ExpectTrue(std::abs(ComputeCollierHollowInteriorLuminosity(55.0) - 0.5) < 1.0e-14,
                   "Half interior glow at 55 mi midpoint between 10 and 100 mi", testName);
        ExpectTrue(ComputeCollierHollowInteriorLuminosity(100.0) == 1.0,
                   "Full shadowless diffuse light reached at 100 mi depth", testName);
    }

    /**
     * @brief Verifies proper-time projection along n_t and smooth 9D -> 3D observer projection.
     */
    void TestProperTimeAndObserverProjection() {
        const char* testName = "TestProperTimeAndObserverProjection";
        using namespace umgebung::models::thinkers;

        const double dTau1 = ComputeCollierProperTimeIncrement(0.5, 0.25, -0.75, 1.0, 0.0, 0.0);
        ExpectTrue(std::abs(dTau1 - 0.5) < 1.0e-15, "dTau along (1,0,0) equals dt1", testName);

        const double dTauTilted = ComputeCollierProperTimeIncrement(1.0, 2.0, 5.0, 3.0, 4.0, 0.0);
        ExpectTrue(std::abs(dTauTilted - 2.2) < 1.0e-14,
                   "dTau normalizes tilted temporal axis (3,4,0) cleanly", testName);

        const auto p3D = ProjectCollier6DTo3D(1.5, -2.5, 3.5, 10.0, 20.0, 30.0, 3.0, 0.0);
        ExpectTrue(std::abs(p3D.x - 1.5) < 1.0e-14 &&
                   std::abs(p3D.y - (-2.5)) < 1.0e-14 &&
                   std::abs(p3D.z - 3.5) < 1.0e-14,
                   "Projection at (rho_obs=3, theta_ST=0) is exact identity on (x1,x2,x3)", testName);

        const auto p12D = ProjectCollier6DTo3D(1.5, -2.5, 3.5, 10.0, 20.0, 30.0, 12.0, 0.0);
        ExpectTrue(std::abs(p12D.x - 10.0) < 1.0e-12 &&
                   std::abs(p12D.y - 20.0) < 1.0e-12 &&
                   std::abs(p12D.z - 30.0) < 1.0e-12,
                   "Projection at (rho_obs=12, theta_ST=0) reveals pure (x4,x5,x6)", testName);
    }

    /**
     * @brief Verifies GPU FieldGrid2D CollierField2DSolver in BOTH modes:
     *        (1) 12D Black-Hole Aquamarine Phase Grid (10% cascade, fear weight, membrane condensation),
     *        (2) Hollow-Planet 1 THz Solar Gravity Slice (zero-G null ring).
     */
    void TestCollierFieldGrid2DGpu(
        umgebung::compute::CUDAContext& ctx,
        const std::filesystem::path& scenesDir
    ) {
        const char* testName = "TestCollierFieldGrid2DGpu";
        using namespace umgebung::models;
        using namespace umgebung::scene;

        // 1. Flagship 12D Black-Hole Aquamarine Phase Field scenario.
        UniverseScene phaseScene{};
        std::string err;
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "collier_12d_phase_field.scenario.umgebung", phaseScene, err),
            "Load collier_12d_phase_field.scenario.umgebung", testName
        );
        ExpectTrue(phaseScene.domain == SimulationDomain::FieldGrid2D, "Phase field scene is FieldGrid2D", testName);

        auto sPhase = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::FieldGrid2D, 0U);
        ExpectTrue(sPhase != nullptr && sPhase->Initialize(ctx, phaseScene), "Init CollierField2DSolver (PhaseGrid)", testName);

        SolverDiagnostics dInit{};
        ExpectTrue(sPhase->ComputeSolverDiagnostics(dInit), "Initial 2D phase diagnostics", testName);
        ExpectTrue(dInit.collierCoherentFraction < 0.10, "2D grid starts below 10% coherent area", testName);
        ExpectTrue(!dInit.collierCollectiveThresholdActive, "2D 10% lock initially OFF", testName);

        ExpectTrue(sPhase->StepMultiple(180ULL, 0.05), "Step CollierField2DSolver 180 steps", testName);

        SolverDiagnostics dFinal{};
        FieldGrid2DSnapshot snap{};
        ExpectTrue(sPhase->ComputeSolverDiagnostics(dFinal), "Final 2D phase diagnostics", testName);
        ExpectTrue(sPhase->FetchFieldGrid2DSnapshot(snap), "Fetch 2D phase snapshot", testName);

        std::cout << "[Collier Field2D PhaseGrid] f_coh: " << (dInit.collierCoherentFraction * 100.0) << "% -> "
                  << (dFinal.collierCoherentFraction * 100.0) << "% | <rho>: " << dInit.collierMeanDensity
                  << " -> " << dFinal.collierMeanDensity << " | FearW=" << dFinal.collierMeanFearWeight
                  << " | eMembrane=" << dFinal.collierMeanMembraneElectrons
                  << " | Drift_t=" << dFinal.collierTemporalDriftNorm << std::endl;

        ExpectTrue(dFinal.collierCoherentFraction >= 0.10, "2D grid dynamically crossed >= 10% collective threshold", testName);
        ExpectTrue(dFinal.collierCollectiveThresholdActive, "2D global resonant phase-lock activated", testName);
        ExpectTrue(dFinal.collierMeanDensity > dInit.collierMeanDensity + 0.1, "2D mean density rose under 12D emanation", testName);
        ExpectTrue(dFinal.collierMeanMembraneElectrons > 0.01, "Membrane autocatalytic electrons condensed", testName);
        ExpectTrue(dFinal.collierMeanFearWeight > 0.0, "Fear-resistance pockets retained measurable weight", testName);
        ExpectTrue(dFinal.collierTemporalDriftNorm > 0.05, "2D collective lock rotated global 3D temporal stream", testName);
        ExpectTrue(snap.width == 128U && snap.height == 128U && std::isfinite(snap.l2Norm), "2D snapshot valid and finite", testName);
        sPhase->Shutdown();

        // 2. Hollow-Planet 1 THz Solar Gravity Slice mode on FieldGrid2D.
        UniverseScene hollowSlice = phaseScene;
        hollowSlice.physicsProfile.unifiedField.collier.fieldMode = "HollowPlanetGravitySlice";
        hollowSlice.physicsProfile.fieldGrid2D.domainHalfExtent = 1.5; // 1.5 * R_outer
        auto sHollow2D = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(sHollow2D != nullptr && sHollow2D->Initialize(ctx, hollowSlice), "Init CollierField2DSolver (HollowGravity)", testName);
        ExpectTrue(sHollow2D->StepMultiple(5ULL, 0.01), "Step HollowPlanetGravitySlice", testName);
        FieldGrid2DSnapshot hollowSnap{};
        ExpectTrue(sHollow2D->FetchFieldGrid2DSnapshot(hollowSnap), "Fetch hollow 2D snapshot", testName);
        ExpectTrue(hollowSnap.minVal < 0.05 && hollowSnap.maxVal > 0.95 && hollowSnap.maxVal <= 1.0001,
                   "Hollow-planet 2D slice shows zero-G null ring (~0) and surface peak (~1)", testName);
        sHollow2D->Shutdown();
    }

    /**
     * @brief Verifies RadialAndScaleProfile analytical sweeps for CollierHollowGravity and CollierDensitySpectrum.
     */
    void TestCollierRadialAndScaleProfiles(
        umgebung::compute::CUDAContext& ctx,
        const std::filesystem::path& scenesDir
    ) {
        const char* testName = "TestCollierRadialAndScaleProfiles";
        using namespace umgebung::models;
        using namespace umgebung::scene;

        // 1. Hollow-Earth 1 THz gravity sweep vs Mainstream solid-sphere baseline.
        UniverseScene hollowScene{};
        std::string err;
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "collier_hollow_gravity_profile.scenario.umgebung", hollowScene, err),
            "Load collier_hollow_gravity_profile.scenario.umgebung", testName
        );
        auto sHollow = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::RadialAndScaleProfile, 0U);
        auto sSolid = ModelRegistry::CreateSolver(ModelId::MainstreamSchwarzschildGR, SimulationDomain::RadialAndScaleProfile, 1U);
        ExpectTrue(sHollow != nullptr && sHollow->Initialize(ctx, hollowScene), "Init Collier HollowGravity profile", testName);
        ExpectTrue(sSolid != nullptr && sSolid->Initialize(ctx, hollowScene), "Init Mainstream SolidSphere profile", testName);

        RadialProfileSnapshot snapHollow{}, snapSolid{};
        ExpectTrue(sHollow->FetchRadialProfileSnapshot(snapHollow), "Fetch Collier hollow gravity curve", testName);
        ExpectTrue(sSolid->FetchRadialProfileSnapshot(snapSolid), "Fetch Mainstream solid-sphere curve", testName);
        ExpectTrue(snapHollow.xValues.size() == 256U, "256 radial samples", testName);

        // Verify Collier curve crosses negative (inverted inner surface gravity) while solid sphere stays >= 0!
        double minCollierG = 1.0e9, minSolidG = 1.0e9;
        for (std::size_t k = 0U; k < snapHollow.primaryYValues.size(); ++k) {
            minCollierG = std::min(minCollierG, snapHollow.primaryYValues[k]);
            minSolidG = std::min(minSolidG, snapSolid.primaryYValues[k]);
        }
        ExpectTrue(minCollierG < -0.95 && minSolidG >= 0.0,
                   "Collier hollow gravity inverts to ~ -1.0 at inner surface while solid-sphere stays >= 0", testName);

        // 2. 11+1 Density & Color-Sound Spectrum sweep.
        UniverseScene densScene{};
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "collier_density_spectrum.scenario.umgebung", densScene, err),
            "Load collier_density_spectrum.scenario.umgebung", testName
        );
        auto sDens = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::RadialAndScaleProfile, 0U);
        ExpectTrue(sDens != nullptr && sDens->Initialize(ctx, densScene), "Init Collier DensitySpectrum profile", testName);
        RadialProfileSnapshot snapDens{};
        ExpectTrue(sDens->FetchRadialProfileSnapshot(snapDens), "Fetch Collier density spectrum curve", testName);
        ExpectTrue(snapDens.primaryYValues.back() > 214.0 && snapDens.primaryYValues.front() < 73.0,
                   "Density spectrum spans smoothly from below 73 (1D) past 214 (5D) to 12D", testName);
    }

    /**
     * @brief Builds a controlled 12-body N-body test scene with `coherentCount` entities above threshold.
     */
    umgebung::scene::UniverseScene MakeThresholdTestScene(std::size_t coherentCount) {
        using namespace umgebung::scene;
        UniverseScene sc{};
        sc.scope = SimulationScope::Scenario;
        sc.domain = SimulationDomain::NBodyDynamics;
        sc.universeId = "collier_threshold_unit";
        sc.name = "Collier Threshold Test";
        sc.physicsProfile.type = PhysicsProfileType::Custom;
        sc.physicsProfile.defaultModel = ModelId::ThinkerCollier;
        sc.physicsProfile.integrator = IntegratorType::VelocityVerlet;
        sc.physicsProfile.timestep = 0.01;
        sc.physicsProfile.mainstreamGravity.gravitationalConstant = 1.0;
        sc.physicsProfile.mainstreamGravity.softeningLength = 0.05;
        sc.physicsProfile.unifiedField.referenceLightSpeed = 100.0;
        sc.physicsProfile.unifiedField.collier.observerDensity = 3.0;
        sc.physicsProfile.unifiedField.collier.temporalAxis = {0.6, 0.8, 0.0};
        sc.physicsProfile.unifiedField.collier.spaceTimeMixingAngle = 0.0;
        sc.physicsProfile.unifiedField.collier.blackHoleEmanationStrength = 0.0;
        sc.physicsProfile.unifiedField.collier.collectiveIntentThreshold = 0.10;
        sc.physicsProfile.unifiedField.collier.intentCoherenceThreshold = 0.75;
        sc.physicsProfile.unifiedField.collier.phaseLockAngularRate = 0.60;
        sc.physicsProfile.unifiedField.collier.coherenceGrowthRate = 0.0;

        constexpr std::size_t kTotalBodies = 12U;
        for (std::size_t i = 0U; i < kTotalBodies; ++i) {
            BodyEntity b{};
            b.id = "entity_" + std::to_string(i);
            b.name = "Entity " + std::to_string(i);
            b.category = (i == 0U) ? "BlackHole" : "Planet";
            b.mass = (i == 0U) ? 1.0 : 1.0e-4;
            b.radius = 0.05;
            if (i == 0U) {
                b.position = {0.0, 0.0, 0.0};
                b.velocity = {0.0, 0.0, 0.0};
            } else {
                const double angle = (2.0 * 3.14159265358979323846 * static_cast<double>(i)) /
                                     static_cast<double>(kTotalBodies - 1U);
                const double r = 1.5 + 0.15 * static_cast<double>(i);
                const double v = std::sqrt(1.0 / r);
                b.position = {r * std::cos(angle), r * std::sin(angle), 0.0};
                b.velocity = {-v * std::sin(angle), v * std::cos(angle), 0.0};
            }
            b.vibrationalDensity = 3.5;
            b.consciousnessCoherence = (i < coherentCount) ? 0.90 : 0.20;
            sc.bodies.push_back(std::move(b));
        }
        return sc;
    }

    /**
     * @brief Verifies 10% collective coherence threshold gating on GPU NBodyDynamics.
     */
    void TestGpuCollectiveThresholdActivation(umgebung::compute::CUDAContext& ctx) {
        const char* testName = "TestGpuCollectiveThresholdActivation";
        using namespace umgebung::models;
        using namespace umgebung::scene;

        const UniverseScene sceneBelow = MakeThresholdTestScene(1U);
        const UniverseScene sceneAbove = MakeThresholdTestScene(2U);

        auto solverBelow = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::NBodyDynamics, 0U);
        auto solverAbove = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::NBodyDynamics, 1U);
        ExpectTrue(solverBelow != nullptr && solverBelow->Initialize(ctx, sceneBelow), "Init Collier below 10%", testName);
        ExpectTrue(solverAbove != nullptr && solverAbove->Initialize(ctx, sceneAbove), "Init Collier above 10%", testName);

        ExpectTrue(solverBelow->StepMultiple(100ULL, 0.01), "Step Collier below 10%", testName);
        ExpectTrue(solverAbove->StepMultiple(100ULL, 0.01), "Step Collier above 10%", testName);

        SolverDiagnostics dBelow{}, dAbove{};
        ExpectTrue(solverBelow->ComputeSolverDiagnostics(dBelow), "Diagnostics below 10%", testName);
        ExpectTrue(solverAbove->ComputeSolverDiagnostics(dAbove), "Diagnostics above 10%", testName);

        ExpectTrue(!dBelow.collierCollectiveThresholdActive, "1/12 (8.33%) does NOT activate 10% lock", testName);
        ExpectTrue(dAbove.collierCollectiveThresholdActive, "2/12 (16.67%) DOES activate 10% lock", testName);
        ExpectTrue(dBelow.collierTemporalDriftNorm < 1.0e-12, "Below 10% threshold has zero orthogonal temporal drift", testName);
        ExpectTrue(dAbove.collierTemporalDriftNorm > 0.05, "Above 10% threshold rotates u_t and creates positive temporal drift", testName);

        std::vector<double> tauBelow, tauAbove;
        ExpectTrue(solverBelow->GetLocalProperTimes(tauBelow), "GetLocalProperTimes below 10%", testName);
        ExpectTrue(solverAbove->GetLocalProperTimes(tauAbove), "GetLocalProperTimes above 10%", testName);
        ExpectTrue(std::abs(tauBelow[0] - 1.0) < 1.0e-12, "Unrotated u_t along n_t integrates exact tau == lambda", testName);
        ExpectTrue(tauAbove[0] < tauBelow[0] - 1.0e-3, "Rotated u_t reduces projection onto baseline n_t", testName);

        solverBelow->Shutdown();
        solverAbove->Shutdown();
    }

    /**
     * @brief Verifies bundled 6S+3T N-body scenario & dual-stream A/B overlay vs Mainstream::Newtonian.
     */
    void TestBundledNBodyCollierScenario(
        umgebung::compute::CUDAContext& ctx,
        const std::filesystem::path& scenesDir
    ) {
        const char* testName = "TestBundledNBodyCollierScenario";
        using namespace umgebung::models;
        using namespace umgebung::scene;

        UniverseScene scenario{};
        std::string err;
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "collier_6s3t_density_shift.umgebung", scenario, err),
            "Load collier_6s3t_density_shift.umgebung", testName
        );

        auto sCollier = ModelRegistry::CreateSolver(ModelId::ThinkerCollier, SimulationDomain::NBodyDynamics, 0U);
        auto sNewton = ModelRegistry::CreateSolver(ModelId::MainstreamNewtonian, SimulationDomain::NBodyDynamics, 1U);
        ExpectTrue(sCollier != nullptr && sCollier->Initialize(ctx, scenario), "Init CollierSolver", testName);
        ExpectTrue(sNewton != nullptr && sNewton->Initialize(ctx, scenario), "Init NewtonianNBodySolver", testName);

        SolverDiagnostics dInit{};
        ExpectTrue(sCollier->ComputeSolverDiagnostics(dInit), "Initial N-body Collier diagnostics", testName);
        ExpectTrue(!dInit.collierCollectiveThresholdActive, "N-body scenario starts below 10%", testName);

        ExpectTrue(sCollier->StepMultiple(scenario.physicsProfile.defaultSteps, scenario.physicsProfile.timestep), "Step CollierSolver", testName);
        ExpectTrue(sNewton->StepMultiple(scenario.physicsProfile.defaultSteps, scenario.physicsProfile.timestep), "Step NewtonianNBodySolver", testName);

        SolverDiagnostics dFinal{};
        ExpectTrue(sCollier->ComputeSolverDiagnostics(dFinal), "Final N-body Collier diagnostics", testName);
        ExpectTrue(dFinal.collierCollectiveThresholdActive, "N-body scenario dynamically crossed 10% threshold", testName);
        ExpectTrue(dFinal.collierMeanDensity > dInit.collierMeanDensity + 0.05, "Upward density drift verified", testName);

        std::vector<BodyEntity> liveCollier = scenario.bodies;
        ExpectTrue(sCollier->SyncToHost(liveCollier), "Collier SyncToHost succeeds", testName);
        bool allFinite = true;
        for (const auto& b : liveCollier) {
            if (!std::isfinite(b.position.x) || !std::isfinite(b.position.y) || !std::isfinite(b.position.z) ||
                !std::isfinite(b.velocity.x) || !std::isfinite(b.velocity.y) || !std::isfinite(b.velocity.z) ||
                !std::isfinite(b.vibrationalDensity) || !std::isfinite(b.consciousnessCoherence)) {
                allFinite = false;
            }
        }
        ExpectTrue(allFinite, "All synced N-body Collier fields are finite (NaN-free)", testName);
        ExpectTrue(liveCollier[1].vibrationalDensity > scenario.bodies[1].vibrationalDensity,
                   "SyncToHost writes back evolved density", testName);
        ExpectTrue(liveCollier[1].consciousnessCoherence > scenario.bodies[1].consciousnessCoherence,
                   "SyncToHost writes back evolved coherence", testName);

        sCollier->Shutdown();
        sNewton->Shutdown();
    }

} // anonymous namespace

int main(int argc, char** argv) {
    const std::filesystem::path scenesDir =
        (argc > 1 && argv != nullptr && argv[1] != nullptr)
            ? std::filesystem::path(argv[1])
            : std::filesystem::path("scenes");

    TestMetricAndLightVsThoughtSpeed();
    TestColorSoundSpectrumAndMembrane();
    TestHollowPlanet1THzGravityLaw();
    TestProperTimeAndObserverProjection();

    const auto caps = umgebung::core::SystemProfiler::ProfileSystem();
    const auto plan = umgebung::core::SystemProfiler::BuildAdaptationPlan(
        caps,
        umgebung::core::HardwareAdaptationConfig{.guiActive = false}
    );

    umgebung::compute::CUDAContext ctx;
    if (!ctx.Initialize(caps, plan)) {
        std::cerr << "[FATAL] Failed to initialize CUDAContext for test_collier_model." << std::endl;
        return 1;
    }

    TestCollierFieldGrid2DGpu(ctx, scenesDir);
    TestCollierRadialAndScaleProfiles(ctx, scenesDir);
    TestGpuCollectiveThresholdActivation(ctx);
    TestBundledNBodyCollierScenario(ctx, scenesDir);

    ctx.Shutdown();

    if (gFailedAssertions > 0) {
        std::cerr << "test_collier_model failed with " << gFailedAssertions << " error(s)." << std::endl;
        return 1;
    }

    std::cout << "All test_collier_model checks passed." << std::endl;
    return 0;
}
