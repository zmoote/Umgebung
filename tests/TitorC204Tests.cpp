/**
 * @file TitorC204Tests.cpp
 * @brief Automated CTest verification suite for the **GE Army Model C204 Gravity
 *        Distortion Time Displacement Unit** (`Thinker::TitorC204`), its decoupled
 *        `TitorC204FlightController`, its FP64 CUDA 2D ADM lapse-gradient diagnostic,
 *        and the textbook `Mainstream::AlcubierreGR` 2D equatorial slice baseline:
 *          1. Verbatim `C204_Operators_Manual.pdf` (`TMIM-200S/4005`) tables
 *             (50/75/100% power, Coulombs, penetration rates, $v_t$, VGL).
 *          2. Foundational General Relativity invariants (van Stockum/Tipler
 *             $FL + M^2 = r^2$, CTL onset, supercritical $aR > 0.5$ CTCs,
 *             Kerr-Newman horizons & photon orbits, Van Den Broeck screening,
 *             $170^\circ$ aft X-ray venting cone, Borda 3-computer voting,
 *             and ADM lapse-gradient proper acceleration helpers).
 *          3. Standalone CPU verification of the decoupled `TitorC204FlightController`
 *             (`Standby -> VglBaselineLock -> RampUp [UV Burst] -> TemporalTransit
 *             [Blackout] -> VglPulseCheck [240 s] -> ArrivalCooldown`, degraded
 *             2-computer Borda operation, O2 depletion / carbon alert, and
 *             Automatic Origin Return failsafes).
 *          4. Textbook `Mainstream::AlcubierreGR` (1994) analytical invariants
 *             ($f(0) = 1$, $df/dr_s$ finite-difference match, York expansion
 *             antisymmetry, WEC energy density $\rho_E \le 0$).
 *          5. FP64 CUDA `TitorC204Solver` end-to-end operational lifecycle,
 *             concentric Negative / Null / Positive Time Event Horizons, calibrated
 *             `1.5–2.0 G` lore cabin acceleration vs. GPU 2D finite-difference
 *             ADM lapse-gradient acceleration $a_{\text{adm}} = c^2 |\nabla \ln \alpha|$
 *             and residual/ratio transparency, `100–120 F` hull temperature, and
 *             Automatic Origin Return failsafes.
 *          6. Simultaneous 2D GPU A/B comparisons (`Thinker::TitorC204` vs
 *             `Mainstream::AlcubierreGR` and `Thinker::Essonne` on `FieldGrid2D`
 *             128x128 grid; `Thinker::TitorC204` vs `Mainstream::SchwarzschildGR`
 *             on `RadialAndScaleProfile`).
 */

#include "umgebung/compute/CUDAContext.hpp"
#include "umgebung/core/SystemProfiler.hpp"
#include "umgebung/models/ModelRegistry.hpp"
#include "umgebung/models/mainstream/AlcubierreGRSolver.hpp"
#include "umgebung/models/thinkers/TitorC204FlightController.hpp"
#include "umgebung/models/thinkers/TitorC204Model.hpp"
#include "umgebung/scene/UniverseScene.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

    int gFailedAssertions = 0;

    /**
     * @brief Records a failed verification assertion without aborting remaining checks.
     */
    void ExpectTrue(bool condition, const char* exprText, const char* testName) {
        if (!condition) {
            std::cerr << "[FAIL] " << testName << ": assertion failed -> " << exprText << std::endl;
            ++gFailedAssertions;
        }
    }

    /**
     * @brief Verifies verbatim C204 Operator's Manual calibration tables,
     *        exact foundational relativity identities (matching `TitorC204.lean`),
     *        and ADM lapse-gradient proper acceleration helpers.
     */
    void TestVerbatimManualAndRelativityMath() {
        const char* testName = "TestVerbatimManualAndRelativityMath";
        using namespace umgebung::models::thinkers;

        // 1. Verbatim manual electrical charge & wave penetration rate tables.
        ExpectTrue(std::abs(ComputeC204ChargeForPower(50.0) - 126000.0) < 1e-9, "50% power == 126,000 C", testName);
        ExpectTrue(std::abs(ComputeC204ChargeForPower(75.0) - 201600.0) < 1e-9, "75% power == 201,600 C", testName);
        ExpectTrue(std::abs(ComputeC204ChargeForPower(100.0) - 288000.0) < 1e-9, "100% power == 288,000 C", testName);
        ExpectTrue(ComputeC204DirectionalCharge(100.0, true) < ComputeC204DirectionalCharge(100.0, false),
                   "Forward time travel requires strictly less electrical charge than backward CTC travel", testName);
        ExpectTrue(std::abs(ComputeC204DirectionalCharge(100.0, true) - 216000.0) < 1e-9,
                   "100% power forward travel charge == 216,000 C (-25%)", testName);

        ExpectTrue(std::abs(ComputeC204PenetrationRateYrsPerHr(50.0) - 3.4) < 1e-12, "50% rate == 3.4 yrs/hr", testName);
        ExpectTrue(std::abs(ComputeC204PenetrationRateYrsPerHr(75.0) - 6.2) < 1e-12, "75% rate == 6.2 yrs/hr", testName);
        ExpectTrue(std::abs(ComputeC204PenetrationRateYrsPerHr(100.0) - 10.0) < 1e-12, "100% rate == 10.0 yrs/hr", testName);

        const double vt100 = ComputeC204CoordinateTimeVelocity(10.0);
        ExpectTrue(std::abs(vt100 - 87660.0) < 1e-6, "100% coordinate time velocity == 87,660 s/s", testName);
        ExpectTrue(std::abs(ComputeC204PowerLawTimeVelocity(288000.0) - 87660.0) < 1e-6, "Power-law v_t(288k C) == 87,660 s/s", testName);

        // 2. Van Stockum / Tipler (1974) interior determinant FL + M^2 = r^2 & CTL onset.
        const double aCyl = 0.8;
        const double rCyl = 0.9;
        const double L = ComputeVanStockumInteriorL(rCyl, aCyl);
        const double M = aCyl * rCyl * rCyl;
        ExpectTrue(std::abs((1.0 * L + M * M) - (rCyl * rCyl)) < 1e-14, "van Stockum FL + M^2 == r^2", testName);
        ExpectTrue(std::abs(ComputeVanStockumInteriorL(1.0 / aCyl, aCyl)) < 1e-14, "CTL boundary L(1/a) == 0", testName);
        ExpectTrue(ComputeVanStockumInteriorL(1.5 / aCyl, aCyl) < 0.0, "Interior L(r) < 0 for r > 1/a (CTLs)", testName);

        // Supercritical exterior (aR = 0.75 > 0.5) oscillates negative for large r/R.
        bool foundNegativeExteriorL = false;
        for (int k = 1; k <= 50; ++k) {
            const double rProbe = 1.0 + 0.5 * static_cast<double>(k);
            if (ComputeTiplerSupercriticalExteriorL(rProbe, 1.0, 0.75) < 0.0) {
                foundNegativeExteriorL = true;
                break;
            }
        }
        ExpectTrue(foundNegativeExteriorL, "Supercritical Tipler exterior (aR=0.75 > 0.5) develops L(r) < 0 CTC zone", testName);

        // 3. Kerr-Newman horizon discriminant, super-extremality, and equatorial photon orbits.
        ExpectTrue(std::abs(ComputeKerrNewmanDelta(2.0, 1.0, 0.0, 0.0)) < 1e-15, "Schwarzschild limit Delta(2M) == 0", testName);
        ExpectTrue(std::abs(ComputeKerrNewmanDelta(1.0, 1.0, 0.6, 0.8)) < 1e-15, "Extremal double root Delta(M) == 0 for a^2+Q^2=M^2", testName);
        ExpectTrue(IsKerrNewmanSuperExtremal(1.0, 0.92, 0.45), "C204 (a/M=0.92, Q/M=0.45) is super-extremal naked singularity", testName);

        const double r1Zero = ComputeKerrProgradePhotonRadius(1.0, 0.0);
        const double r2Zero = ComputeKerrRetrogradePhotonRadius(1.0, 0.0);
        ExpectTrue(std::abs(r1Zero - 3.0) < 1e-12 && std::abs(r2Zero - 3.0) < 1e-12, "Kerr photon orbits collapse to 3M at a=0", testName);

        const double r1Spin = ComputeKerrProgradePhotonRadius(1.0, 0.92);
        const double r2Spin = ComputeKerrRetrogradePhotonRadius(1.0, 0.92);
        ExpectTrue(r1Spin >= 1.0 && r1Spin < 3.0 && r2Spin > 3.0 && r2Spin <= 4.0, "Kerr photon orbits satisfy M <= r1 < 3M < r2 <= 4M", testName);

        // 4. Van Den Broeck ellipsoidal shaping, exact derivative, & true 3D solid 170-deg aft X-ray venting cone.
        ExpectTrue(std::abs(ComputeVanDenBroeckShapingFactor(0.0, 4.0) - 1.0) < 1e-14, "Van Den Broeck f(0) == 1.0", testName);
        ExpectTrue(ComputeVanDenBroeckShapingFactor(2.0, 4.0) < 1.0e-3, "Van Den Broeck exterior screened (f(2) < 1e-3)", testName);
        {
            const double rProbe = 0.85;
            const double eps = 1.0e-6;
            const double dfNum = (ComputeVanDenBroeckShapingFactor(rProbe + eps, 4.0) -
                                  ComputeVanDenBroeckShapingFactor(rProbe - eps, 4.0)) / (2.0 * eps);
            const double dfAna = ComputeVanDenBroeckShapingDerivative(rProbe, 4.0);
            ExpectTrue(dfAna < 0.0 && std::abs(dfAna - dfNum) < 1.0e-9,
                       "Van Den Broeck analytical df/dr_ell matches numerical central difference", testName);
        }
        ExpectTrue(IsPointInC204XRayVentCone(-5.0, 0.0, 0.0, 0.0, 170.0), "Aft point (-5, 0, 0) inside 3D 170 deg X-ray cone", testName);
        ExpectTrue(IsPointInC204XRayVentCone(-5.0, 0.0, 3.0, 0.0, 170.0), "Aft off-plane point (-5, 0, 3) inside 3D solid X-ray cone", testName);
        ExpectTrue(!IsPointInC204XRayVentCone(-0.1, 0.0, 5.0, 0.0, 170.0), "Nearly vertical point (-0.1, 0, 5) outside 3D 170 deg solid X-ray cone", testName);
        ExpectTrue(!IsPointInC204XRayVentCone(+1.8, 0.0, 0.0, 0.0, 170.0), "Forward pilot cabin (+1.8, 0, 0) safely outside aft X-ray cone", testName);

        // 5. Triple-computer Borda error-correcting consensus voting.
        double consensus = 0.0;
        double spread = 0.0;
        ExpectTrue(EvaluateC204BordaConsensus(1.0, 1.0, 1.0, true, true, true, consensus, spread), "Borda 3-computer unanimous succeeds", testName);
        ExpectTrue(std::abs(consensus - 1.0) < 1e-15 && spread < 1e-15, "Borda 3-computer unanimous == 1.0", testName);

        // Single faulty sensor glitch (+5.0) is rejected cleanly by Borda consensus!
        ExpectTrue(EvaluateC204BordaConsensus(1.0, 1.001, 6.0, true, true, true, consensus, spread), "Borda rejects single outlier channel", testName);
        ExpectTrue(std::abs(consensus - 1.0005) < 1e-9 && spread < 0.002, "Borda outlier channel excluded from consensus", testName);

        // Degraded 2-computer mode (1 disabled per manual) still operates cleanly.
        ExpectTrue(EvaluateC204BordaConsensus(1.0, 1.0, 99.0, true, true, false, consensus, spread), "Borda operates with 1 computer disabled", testName);
        ExpectTrue(std::abs(consensus - 1.0) < 1e-15, "2-computer degraded consensus == 1.0", testName);
        ExpectTrue(!EvaluateC204BordaConsensus(1.0, 1.0, 1.0, true, false, false, consensus, spread), "Fails safely with < 2 active computers", testName);

        // 6. Weak-field log1p ADM lapse-gradient helpers & ADM Hamiltonian WEC constraint parity with AlcubierreGR.
        ExpectTrue(std::abs(ComputeSafeLogAbsLapse(1.0)) < 1e-15, "ln|alpha=1| == 0", testName);
        ExpectTrue(std::isfinite(ComputeSafeLogAbsLapse(0.0)), "Safe log-lapse remains finite at alpha=0", testName);
        ExpectTrue(ComputeSafeLog1pLapsePerturbation(0.0) == 0.0, "log1p(delta=0) == 0", testName);
        {
            const double tinyDelta = -5.115209e-16;
            const double log1pVal = ComputeSafeLog1pLapsePerturbation(tinyDelta);
            ExpectTrue(std::abs(log1pVal - tinyDelta) / std::abs(tinyDelta) < 1.0e-12,
                       "ComputeSafeLog1pLapsePerturbation avoids IEEE-754 FP64 cancellation at ~5e-16", testName);
        }
        ExpectTrue(ComputeAdmProperAccelFromGradLnAlphaG(0.0) == 0.0, "Zero lapse gradient yields 0 G", testName);
        const double expected1GGrad = c204::kStandardGravitySI / (constants::kSpeedOfLightSI * constants::kSpeedOfLightSI);
        ExpectTrue(std::abs(ComputeAdmProperAccelFromGradLnAlphaG(expected1GGrad) - 1.0) < 1e-12,
                   "grad ln|alpha| = g_0/c^2 yields exactly 1.0 G", testName);
        ExpectTrue(std::abs(ComputeAdmCabinAccelDiscrepancyG(10.0, 1.85) - 8.15) < 1e-12,
                   "ADM-cabin residual == |a_adm - a_cabin|", testName);
        ExpectTrue(std::abs(ComputeAdmCabinAccelRatio(3.7, 1.85) - 2.0) < 1e-12,
                   "ADM-cabin ratio == a_adm / a_cabin", testName);

        // Verify ADM Hamiltonian constraint helper matches AlcubierreGR Eq. 19 identically!
        {
            using namespace umgebung::models::mainstream;
            const double R = 6.0;
            const double sigma = 1.0;
            const double betaS = 1.25;
            const double xTest = 2.0;
            const double yTest = 5.5;
            const double rs = std::hypot(xTest, yTest);
            const double dfDr = ComputeAlcubierreShapingDerivative(rs, R, sigma);
            const double kxx = -betaS * (xTest / rs) * dfDr;
            const double kxy = -0.5 * betaS * (yTest / rs) * dfDr;
            const double rhoAdm = ComputeAdmHamiltonianEnergyDensitySI(kxx, 0.0, 0.0, kxy, 0.0, 0.0, 0.0);
            const double rhoAlc = ComputeAlcubierreEnergyDensitySI(yTest, rs, dfDr, betaS);
            ExpectTrue(rhoAdm < 0.0 && std::abs(rhoAdm - rhoAlc) / std::abs(rhoAlc) < 1.0e-12,
                       "ADM Hamiltonian rho_E matches textbook AlcubierreGR Eq. 19 to machine precision", testName);
        }

        // Verify 3D orthogonal dual-singularity shift vector produces genuine out-of-plane beta_z != 0
        // and exact 1.85 G weak-field cabin potential calibration.
        {
            const C204MetricPointSample ptCabin = EvaluateC204EffectiveMetricPoint(
                1.8, 0.0, 0.0, 0.0, 1.0, 1.0,
                1.5, 11.0, 3.0, 3.0, 0.48, 1.8, 3.84, 6.5, 4.0, 170.0, 0.75, false, 0.0, 90.0
            );
            ExpectTrue(std::abs(ptCabin.properAccelG - 1.85) < 1.0e-12,
                       "Weak-field screened cabin potential calibrates exactly to 1.85 G at (1.8, 0, 0)", testName);
            ExpectTrue(ptCabin.lapsePerturbationDelta < -1.0e-16 && ptCabin.lapsePerturbationDelta > -1.0e-14,
                       "Weak-field lapse perturbation delta_alpha is O(10^-16) at cabin", testName);
            ExpectTrue(std::abs(ptCabin.shiftBetaZ) > 0.25,
                       "Orthogonal Steering Singularity spin generates genuine 3D out-of-plane shift beta_z", testName);
        }
    }

    /**
     * @brief Verifies the decoupled CPU `TitorC204FlightController` across its complete
     *        operational checklist (`Standby -> VglBaselineLock -> RampUp -> TemporalTransit
     *        -> VglPulseCheck -> ArrivalCooldown`), degraded Borda voting, O2/carbon alerts,
     *        and Automatic Origin Return failsafes (zero CUDA dependency).
     */
    void TestDecoupledFlightControllerLifecycleAndFailsafes() {
        const char* testName = "TestDecoupledFlightControllerLifecycleAndFailsafes";
        using namespace umgebung::models::thinkers;
        using namespace umgebung::scene;

        // 1. Full checklist progression starting explicitly in Standby with a short 0.9 yr jump
        //    so TemporalTransit reaches VglPulseCheck at 240 s and finishes in ArrivalCooldown.
        TitorC204Params shortMission{};
        shortMission.powerLevelPercent = 100.0;
        shortMission.injectedChargeCoulombs = 288000.0;
        shortMission.targetDisplacementYears = -0.9; // At 10 yrs/hr -> ~324 s of transit (> 240 s VGL pulse!)
        shortMission.departureYear = 2036.0;
        shortMission.payloadMassKg = 1850.0;
        shortMission.rampUpDurationSec = 10.0;
        shortMission.vglCheckIntervalSec = 240.0;

        TitorC204FlightController ctrl;
        ctrl.Reset(shortMission, C204OperationalState::Standby);
        ExpectTrue(ctrl.GetState() == C204OperationalState::Standby, "Controller starts in Standby when requested", testName);
        ExpectTrue(ctrl.GetRampFraction() == 0.0, "Standby ramp fraction == 0", testName);

        double t = 0.0;
        auto advanceSteps = [&](std::uint64_t n, double dt) {
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                ctrl.Step(dt, t);
                t += dt;
            }
        };

        // Standby (1.0 s) -> VglBaselineLock.
        advanceSteps(2ULL, 0.5);
        ExpectTrue(ctrl.GetState() == C204OperationalState::VglBaselineLock, "Standby transitions to VglBaselineLock at 1.0 s", testName);

        // VglBaselineLock (2.0 s) -> RampUp.
        advanceSteps(4ULL, 0.5);
        ExpectTrue(ctrl.GetState() == C204OperationalState::RampUp, "VglBaselineLock transitions to RampUp after 2.0 s", testName);

        // Step 9.5 s into the 10.0 s RampUp -> final 1.0 s triggers UV burst before optical blackout.
        advanceSteps(19ULL, 0.5);
        auto telUv = ctrl.GetTelemetry();
        ExpectTrue(telUv.state == C204OperationalState::RampUp, "Still in RampUp at 9.5 s of 10 s", testName);
        ExpectTrue(telUv.uvBurstActive && !telUv.opticalBlackoutActive, "1-second UV burst active prior to blackout", testName);

        // Complete RampUp -> TemporalTransit under optical blackout.
        advanceSteps(2ULL, 0.5);
        auto telTransit = ctrl.GetTelemetry();
        ExpectTrue(telTransit.state == C204OperationalState::TemporalTransit, "RampUp transitions to TemporalTransit", testName);
        ExpectTrue(telTransit.opticalBlackoutActive && !telTransit.uvBurstActive, "Optical blackout active in transit", testName);
        ExpectTrue(telTransit.exteriorTempF >= 119.0 && telTransit.exteriorTempF <= 120.5, "100% power hull temp reaches 120 F", testName);

        // Step across the 240 s VGL pulse check and capture VglPulseCheck state!
        bool sawVglPulseState = false;
        bool sawPositiveVglEnvelope = false;
        for (int s = 0; s < 250; ++s) {
            ctrl.Step(1.0, t);
            t += 1.0;
            if (ctrl.GetState() == C204OperationalState::VglPulseCheck) {
                sawVglPulseState = true;
                if (ctrl.GetVglPulseEnvelope() > 0.1) {
                    sawPositiveVglEnvelope = true;
                }
            }
        }
        ExpectTrue(sawVglPulseState, "Controller enters VglPulseCheck at 240 s interval", testName);
        ExpectTrue(sawPositiveVglEnvelope, "VglPulseCheck generates smooth positive bell-curve pulse envelope", testName);
        ExpectTrue(ctrl.GetState() == C204OperationalState::TemporalTransit, "VglPulseCheck returns cleanly to TemporalTransit after 2 s", testName);
        ExpectTrue(ctrl.GetTelemetry().vglCheckCount >= 1ULL, "VGL check counter incremented", testName);

        // Finish remaining ~80 s of transit to reach target (-0.9 yrs) -> ArrivalCooldown!
        advanceSteps(100ULL, 1.0);
        auto telArrival = ctrl.GetTelemetry();
        ExpectTrue(telArrival.state == C204OperationalState::ArrivalCooldown, "Reaching target displacement enters ArrivalCooldown", testName);
        ExpectTrue(std::abs(telArrival.elapsedDisplacedYears - (-0.9)) < 1e-6, "Elapsed displacement locks cleanly at target -0.9 yr", testName);

        // Step 6 s through cooldown -> ramp returns to 0, blackout opens!
        advanceSteps(6ULL, 1.0);
        auto telDone = ctrl.GetTelemetry();
        ExpectTrue(telDone.rampFraction < 1e-9 && !telDone.opticalBlackoutActive, "ArrivalCooldown collapses field & opens optical horizon", testName);

        // 2. Degraded 2-computer Borda redundancy (1 computer disabled): must continue operating without abort!
        TitorC204Params degradedParams = shortMission;
        degradedParams.simulateSingleComputerFailure = true;
        ctrl.Reset(degradedParams);
        for (int s = 0; s < 30; ++s) {
            ctrl.Step(1.0, static_cast<double>(s));
        }
        ExpectTrue(!ctrl.IsOriginReturnTriggered() && ctrl.GetState() == C204OperationalState::TemporalTransit,
                   "Degraded 2-computer Borda voting keeps mission operating nominally", testName);

        // 3. Enforce verbatim 54,000 C VGL charge budget (10 pulses / 40 min of transit -> warning & OriginReturnAbort)!
        {
            TitorC204Params vglBudgetMission = shortMission;
            vglBudgetMission.targetDisplacementYears = -61.0;
            vglBudgetMission.enforceVglBudgetAbort = true;
            ctrl.Reset(vglBudgetMission);
            double tVgl = 0.0;
            // Clear 2 s VGL baseline + 10 s RampUp -> enter TemporalTransit.
            for (int s = 0; s < 15; ++s) { ctrl.Step(1.0, tVgl); tVgl += 1.0; }
            ExpectTrue(ctrl.GetState() == C204OperationalState::TemporalTransit, "VGL budget test in TemporalTransit", testName);

            // Step through 8 VGL pulses (8 * 240 s + 8 * 2 s pulse checks = 1,936 s -> 43,200 C used, 10,800 C = 20% left).
            for (int s = 0; s < 1950; ++s) { ctrl.Step(1.0, tVgl); tVgl += 1.0; }
            auto telWarn = ctrl.GetTelemetry();
            ExpectTrue(telWarn.vglCheckCount == 8ULL, "8 VGL pulses executed after ~32 min transit", testName);
            ExpectTrue(telWarn.vglBudgetWarning && !telWarn.vglBudgetExhausted,
                       "VGL charge budget warning activates at <= 20% remaining (10,800 C)", testName);
            ExpectTrue(!telWarn.originReturnTriggered, "Mission continues nominally prior to 10th VGL pulse", testName);

            // Step through the 9th and 10th VGL pulses (+500 s -> 54,000 C fully exhausted -> OriginReturnAbort!).
            for (int s = 0; s < 520; ++s) { ctrl.Step(1.0, tVgl); tVgl += 1.0; }
            auto telExhausted = ctrl.GetTelemetry();
            ExpectTrue(telExhausted.vglCheckCount >= 10ULL, "10th VGL pulse reached at 40 min transit", testName);
            ExpectTrue(telExhausted.vglBudgetExhausted && telExhausted.vglRemainingChargeCoulombs <= 1.0e-6,
                       "54,000 C VGL charge budget fully exhausted after 10 pulses", testName);
            ExpectTrue(telExhausted.originReturnTriggered &&
                       telExhausted.state == C204OperationalState::OriginReturnAbort,
                       "Exhausting 54,000 C VGL budget automatically triggers OriginReturnAbort", testName);
        }

        // 4. Physical geodesic ray-tracing optical telemetry override verification.
        {
            ctrl.Reset(shortMission);
            C204GeodesicOpticalSummary geoUv{};
            geoUv.valid = true;
            geoUv.totalRays = 64U;
            geoUv.escapedRays = 48U;
            geoUv.trappedRays = 16U;
            geoUv.escapeFraction = 0.75;
            geoUv.maxBlueshiftFactor = 3.4;
            geoUv.minRedshiftFactor = 0.65;
            ctrl.ApplyGeodesicOpticalTelemetry(geoUv);
            auto telGeoUv = ctrl.GetTelemetry();
            ExpectTrue(telGeoUv.uvBurstActive && !telGeoUv.opticalBlackoutActive,
                       "Geodesic blueshift >= 2.2 with escaping rays physically activates UV burst", testName);

            C204GeodesicOpticalSummary geoBlack{};
            geoBlack.valid = true;
            geoBlack.totalRays = 64U;
            geoBlack.escapedRays = 0U;
            geoBlack.trappedRays = 64U;
            geoBlack.escapeFraction = 0.0;
            geoBlack.maxBlueshiftFactor = 0.0;
            ctrl.ApplyGeodesicOpticalTelemetry(geoBlack);
            auto telGeoBlack = ctrl.GetTelemetry();
            ExpectTrue(telGeoBlack.opticalBlackoutActive && !telGeoBlack.uvBurstActive,
                       "All outward geodesics trapped at Null Horizon physically activates optical blackout", testName);
        }

        // 5. Long transit trapped air-pocket O2 depletion -> triggers carbon sensor alert (< 25% O2).
        //    Uses `enforceVglBudgetAbort = false` (auxiliary capacitor endurance mode) while verifying
        //    that VGL exhaustion flags are still cleanly raised.
        TitorC204Params longMission = shortMission;
        longMission.targetDisplacementYears = -61.0;
        longMission.enforceVglBudgetAbort = false;
        ctrl.Reset(longMission);
        double tLong = 0.0;
        // 12 s ramp + 6.5 hours (23,400 s) drains ~81.25% O2 -> ~18.75% remaining (< 25% alert threshold!).
        for (int s = 0; s < 15; ++s) { ctrl.Step(1.0, tLong); tLong += 1.0; }
        for (int s = 0; s < 234; ++s) { ctrl.Step(100.0, tLong); tLong += 100.0; }
        auto telO2 = ctrl.GetTelemetry();
        ExpectTrue(telO2.cabinOxygenPct < 25.0 && telO2.carbonSensorAlert,
                   "Trapped cabin air-pocket depletion triggers carbon sensor alert below 25% O2", testName);
        ExpectTrue(telO2.vglBudgetExhausted,
                   "VGL budget exhaustion alert remains active during auxiliary endurance run", testName);

        // 6. Manual OriginReturnAbort rewinds displaced years back to origin departureYear!
        ExpectTrue(telO2.elapsedDisplacedYears < -10.0, "Substantial displacement accumulated before manual abort", testName);
        ctrl.TriggerOriginReturnAbort("Unit test manual pilot abort");
        ExpectTrue(ctrl.IsOriginReturnTriggered() && ctrl.GetState() == C204OperationalState::OriginReturnAbort,
                   "Manual TriggerOriginReturnAbort engages OriginReturnAbort", testName);
        for (int s = 0; s < 300; ++s) { ctrl.Step(100.0, tLong); tLong += 100.0; }
        auto telRewound = ctrl.GetTelemetry();
        ExpectTrue(std::abs(telRewound.elapsedDisplacedYears) < 1e-9 &&
                   std::abs(telRewound.currentWorldlineYear - longMission.departureYear) < 1e-9,
                   "OriginReturnAbort rewinds displaced years cleanly back to departureYear", testName);

        // 5. Pre-flight payload overload (> 2500 kg) and VGL anomaly failsafes.
        TitorC204Params overloadParams = shortMission;
        overloadParams.payloadMassKg = 2600.0;
        ctrl.Reset(overloadParams);
        ExpectTrue(ctrl.IsOriginReturnTriggered() && ctrl.GetState() == C204OperationalState::OriginReturnAbort,
                   "Payload > 2500 kg immediately triggers OriginReturnAbort on Reset", testName);

        TitorC204Params vglFaultParams = shortMission;
        vglFaultParams.simulatedVglAnomaly = 0.25;
        ctrl.Reset(vglFaultParams);
        ctrl.Step(1.0, 0.0);
        ExpectTrue(ctrl.IsOriginReturnTriggered() && ctrl.GetState() == C204OperationalState::OriginReturnAbort,
                   "VGL anomaly > fault threshold triggers OriginReturnAbort on Step", testName);
    }

    /**
     * @brief Verifies textbook Miguel Alcubierre (1994, CQG 11 L73-L77) analytical
     *        identities used by `Mainstream::AlcubierreGR`.
     */
    void TestMainstreamAlcubierreGRMath() {
        const char* testName = "TestMainstreamAlcubierreGRMath";
        using namespace umgebung::models::mainstream;

        const double R = 6.0;
        const double sigma = 1.0;
        const double betaS = 1.25;

        // 1. Shaping function boundary identities: f(0) == 1, f(r >> R) -> 0.
        ExpectTrue(std::abs(ComputeAlcubierreShapingFunction(0.0, R, sigma) - 1.0) < 1e-14,
                   "Alcubierre f(0) == 1.0 identically", testName);
        ExpectTrue(ComputeAlcubierreShapingFunction(2.5 * R, R, sigma) < 1e-6,
                   "Alcubierre f(2.5 R) asymptotically flat (< 1e-6)", testName);

        // 2. Analytical derivative df/dr_s matches numerical central difference to < 1e-9.
        ExpectTrue(std::abs(ComputeAlcubierreShapingDerivative(0.0, R, sigma)) < 1e-15,
                   "Alcubierre df/dr(0) == 0", testName);
        const double rTest = R;
        const double eps = 1.0e-6;
        const double dfNum =
            (ComputeAlcubierreShapingFunction(rTest + eps, R, sigma) -
             ComputeAlcubierreShapingFunction(rTest - eps, R, sigma)) / (2.0 * eps);
        const double dfAna = ComputeAlcubierreShapingDerivative(rTest, R, sigma);
        ExpectTrue(dfAna < 0.0 && std::abs(dfAna - dfNum) < 1e-9,
                   "Alcubierre analytical df/dr matches numerical derivative to < 1e-9", testName);

        // 3. ADM g_00(center) = beta_s^2 - 1 (> 0 for superluminal beta_s = 1.25) and g_00(exterior) = -1.
        const double g00Center = ComputeAlcubierreMetricG00(1.0, betaS);
        ExpectTrue(std::abs(g00Center - ((betaS * betaS) - 1.0)) < 1e-14,
                   "Alcubierre g_00(0) == beta_s^2 - 1", testName);
        ExpectTrue(std::abs(ComputeAlcubierreMetricG00(0.0, betaS) - (-1.0)) < 1e-14,
                   "Alcubierre exterior g_00 == -1 (flat Minkowski)", testName);

        // 4. York expansion scalar antisymmetry: contraction ahead (x > 0 -> theta < 0), expansion behind (x < 0 -> theta > 0).
        const double thetaFront = ComputeAlcubierreYorkExpansion(+R, R, dfAna, betaS);
        const double thetaBack = ComputeAlcubierreYorkExpansion(-R, R, dfAna, betaS);
        ExpectTrue(thetaFront < 0.0 && thetaBack > 0.0 && std::abs(thetaFront + thetaBack) < 1e-14,
                   "Alcubierre York expansion contracts ahead (theta < 0) and expands symmetrically behind (theta > 0)", testName);

        // 5. Eulerian energy density WEC violation: strictly negative on bubble wall off-axis, zero on y = 0 axis.
        const double rhoAxis = ComputeAlcubierreEnergyDensitySI(0.0, R, dfAna, betaS);
        const double rhoWall = ComputeAlcubierreEnergyDensitySI(R, R, dfAna, betaS);
        ExpectTrue(rhoAxis == 0.0 && rhoWall < -1.0e30,
                   "Alcubierre WEC energy density is 0 on axis and strictly negative in bubble wall", testName);
    }

    /**
     * @brief Verifies the FP64 CUDA `TitorC204Solver` mission lifecycle, concentric
     *        metric horizons, calibrated 1.5-2.0 G cabin gradient vs. GPU 2D
     *        finite-difference ADM lapse-gradient proper acceleration $a_{\text{adm}}$,
     *        hull temp, VGL checks, failsafes, and simultaneous 2D GPU A/B comparison
     *        against `Mainstream::AlcubierreGR` and `Thinker::Essonne`.
     */
    void TestC204GpuLifecycleAndFailsafes(
        umgebung::compute::CUDAContext& ctx,
        const std::filesystem::path& scenesDir
    ) {
        const char* testName = "TestC204GpuLifecycleAndFailsafes";
        using namespace umgebung::models;
        using namespace umgebung::models::thinkers;
        using namespace umgebung::scene;

        UniverseScene c204Scene{};
        std::string err;
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "titor_c204_unit.scenario.umgebung", c204Scene, err),
            "Load titor_c204_unit.scenario.umgebung",
            testName
        );
        ExpectTrue(c204Scene.domain == SimulationDomain::FieldGrid2D, "C204 unit scenario uses FieldGrid2D", testName);
        ExpectTrue(c204Scene.physicsProfile.defaultModel == ModelId::ThinkerTitorC204, "Default model is Thinker::TitorC204", testName);
        ExpectTrue(c204Scene.physicsProfile.recommendedCompareModel == "Mainstream::AlcubierreGR",
                   "Recommended compare model for C204 unit scenario is Mainstream::AlcubierreGR", testName);

        // 1. Run primary mission through VGL Lock -> RampUp (Rainbow/UV) -> Transit (Blackout) -> VGL Pulse!
        auto solver = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::FieldGrid2D, 0U);
        ExpectTrue(solver != nullptr && solver->Initialize(ctx, c204Scene), "Initialize TitorC204Solver on GPU", testName);

        // 1a. Verify t = 0 pre-ramp flat Minkowski ADM lapse, zero ADM constraints, and 100% ray escape.
        SolverDiagnostics dInit{};
        ExpectTrue(solver->ComputeSolverDiagnostics(dInit), "Compute initial t=0 diagnostics", testName);
        ExpectTrue(std::abs(dInit.c204AdmLapseAtCabin - 1.0) < 1e-14, "t=0 ADM lapse alpha == 1.0", testName);
        ExpectTrue(dInit.c204AdmLapsePerturbationAtCabin == 0.0, "t=0 weak-field lapse perturbation == 0", testName);
        ExpectTrue(dInit.c204AdmGradLnAlphaAtCabin == 0.0 && dInit.c204AdmProperAccelG == 0.0 &&
                   dInit.c204AdmPeakProperAccelG == 0.0 && dInit.c204AdmCabinAccelResidualG == 0.0,
                   "t=0 flat lapse produces zero ADM gradient, zero a_adm, and zero residual", testName);
        ExpectTrue(dInit.c204AdmMinEnergyDensitySI == 0.0 && dInit.c204AdmMaxMomentumConstraintInvM2 == 0.0,
                   "t=0 flat metric produces identically zero ADM Hamiltonian & Momentum constraints", testName);
        ExpectTrue(dInit.c204RayTracingActive && dInit.c204RayTotalCount == 64U &&
                   dInit.c204RayEscapedCount == 64U && std::abs(dInit.c204RayEscapeFraction - 1.0) < 1e-12 &&
                   std::abs(dInit.c204RayMaxBlueshiftFactor - 1.0) < 1e-6,
                   "t=0 flat Minkowski passes all 64 3D null geodesics unshifted (g_shift == 1.0)", testName);

        // Step into final second of Ramp-Up (t = 11.5 s: 2s VGL lock + 9.5s of 10s ramp-up).
        // Pass 4 GPU null-geodesic ray-tracing physically triggers UV blueshift while rays still escape!
        ExpectTrue(solver->StepMultiple(23ULL, 0.5), "Step into UV burst ramp-up window", testName);
        SolverDiagnostics dUv{};
        ExpectTrue(solver->ComputeSolverDiagnostics(dUv), "Compute diagnostics during UV burst", testName);
        std::cout << "[TitorC204 GPU Geodesic Ramp-Up] esc=" << dUv.c204RayEscapedCount << "/" << dUv.c204RayTotalCount
                  << " | maxBlue=" << dUv.c204RayMaxBlueshiftFactor << "x"
                  << " | minRed=" << dUv.c204RayMinRedshiftFactor << "x"
                  << " | meanDefl=" << dUv.c204RayMeanDeflectionRad << " rad"
                  << " | maxE_err=" << dUv.c204RayMaxEnergyError << std::endl;
        ExpectTrue(dUv.hasC204Telemetry, "Diagnostics report hasC204Telemetry == true", testName);
        ExpectTrue(dUv.c204RayTracingActive && dUv.c204RayEscapedCount > 0U && dUv.c204RayEscapeFraction > 0.05,
                   "During final second of ramp-up, outward 3D null geodesics still escape to exterior", testName);
        ExpectTrue(dUv.c204RayMaxBlueshiftFactor >= c204::kGeodesicUvBlueshiftThreshold &&
                   dUv.c204RayMinRedshiftFactor > 0.0 && dUv.c204RayMinRedshiftFactor < 1.0,
                   "Escaping 3D null geodesics exhibit physical rainbow redshift/blueshift & UV peak (>= 2.2x)", testName);
        ExpectTrue(dUv.c204RayMeanDeflectionRad > 0.01 && std::isfinite(dUv.c204RayMaxEnergyError),
                   "Escaping 3D null geodesics experience measurable gravitational lensing deflection", testName);
        ExpectTrue(dUv.c204UvBurstActive, "Geodesic UV burst flag physically active during steep ramp-up", testName);
        ExpectTrue(!dUv.c204OpticalBlackoutActive, "Optical blackout not yet closed prior to full transit", testName);

        // Step past ramp-up and across 240s VGL check into deep TemporalTransit (t = 299.5 s).
        ExpectTrue(solver->StepMultiple(288ULL, 1.0), "Step 288 s through blackout transit & first 240 s VGL pulse", testName);
        SolverDiagnostics dTransit{};
        ExpectTrue(solver->ComputeSolverDiagnostics(dTransit), "Compute diagnostics during transit", testName);

        std::cout << "[TitorC204 GPU 3D Transit] state=" << dTransit.c204OperationalState
                  << " | year=" << dTransit.c204CurrentWorldlineYear
                  << " | cabinG=" << dTransit.c204CabinGForce
                  << " | a_adm=" << dTransit.c204AdmProperAccelG << " G"
                  << " | |dA|=" << dTransit.c204AdmCabinAccelResidualG << " G"
                  << " | ratio=" << dTransit.c204AdmCabinAccelRatio << "x"
                  << " | minRhoE=" << dTransit.c204AdmMinEnergyDensitySI << " J/m^3"
                  << " | E_exotic=" << dTransit.c204AdmExoticEnergyTotalJ << " J"
                  << " | rays=" << dTransit.c204RayEscapedCount << "/" << dTransit.c204RayTotalCount
                  << " | Gnd(-F/-R/+C)=" << dTransit.c204GroundFrontNegativeLobeCells << "/"
                  << dTransit.c204GroundRearNegativeLobeCells << "/"
                  << dTransit.c204GroundCenterPositiveLobeCells << std::endl;

        ExpectTrue(dTransit.c204OpticalBlackoutActive && !dTransit.c204UvBurstActive,
                   "Total optical blackout physically active during transit (UV burst off)", testName);
        ExpectTrue(dTransit.c204RayTracingActive && dTransit.c204RayTrappedCount == 64U &&
                   dTransit.c204RayEscapeFraction == 0.0,
                   "All 64 outward 3D null geodesics trap inside Null Time Event Horizon (g_00 >= 0) during transit", testName);
        ExpectTrue(!dTransit.c204OriginReturnTriggered, "No abort on nominal 299.5 s mission", testName);
        ExpectTrue(dTransit.c204VglCheckCount >= 1ULL &&
                   dTransit.c204VglExpendedChargeCoulombs >= 5399.0 &&
                   dTransit.c204VglRemainingChargeCoulombs <= 48601.0,
                   "VGL 240s check executed and deducted 5,400 C from 54,000 C budget", testName);
        ExpectTrue(dTransit.c204ElapsedDisplacedYears < -0.5, "Worldline displacing backward from 2036 toward 1975", testName);
        ExpectTrue(dTransit.c204CurrentWorldlineYear < 2035.5, "Current calendar year decreased below 2035.5", testName);
        ExpectTrue(dTransit.c204CabinGForce >= 1.5 && dTransit.c204CabinGForce <= 2.0,
                   "Cabin G-force strictly within verbatim 1.5-2.0 G range", testName);
        ExpectTrue(dTransit.c204ExteriorTempF >= 100.0 && dTransit.c204ExteriorTempF <= 120.0,
                   "Exterior hull temperature strictly within verbatim 100-120 F range", testName);
        ExpectTrue(dTransit.c204MetricGradG00AtCabin > 2.5e-16 && dTransit.c204MetricGradG00AtCabin < 5.0e-16,
                   "Cabin weak-field gradient |grad g_00| = 2a/c^2 matches Turn 9 constraint (~3.3-4.3e-16 m^-1)", testName);
        ExpectTrue(dTransit.c204NegativeHorizonCells > 0ULL &&
                   dTransit.c204NullHorizonCells > 0ULL &&
                   dTransit.c204PositiveHorizonCells > 0ULL,
                   "Backward CTC GPU slice exhibits Negative, Null, and Positive Time Horizons", testName);
        ExpectTrue(!dTransit.c204IsForwardTravel, "Backward mission reports c204IsForwardTravel == false", testName);

        // 1b. UPGRADE 1 VERIFICATION: Reconciled weak-field log1p(Phi_cabin / c^2) ADM lapse gradient!
        //     GPU 3D central differences must naturally recover a_adm ~ 1.85 G with near-zero residual!
        ExpectTrue(std::isfinite(dTransit.c204AdmGradLnAlphaAtCabin) && dTransit.c204AdmGradLnAlphaAtCabin > 1.0e-16,
                   "GPU 3D finite-difference |grad log1p(Phi_cabin/c^2)| at cabin is finite and physical O(10^-16 m^-1)", testName);
        const double expectedAdmG = ComputeAdmProperAccelFromGradLnAlphaG(dTransit.c204AdmGradLnAlphaAtCabin);
        const double relAdmConsistency =
            std::abs(dTransit.c204AdmProperAccelG - expectedAdmG) / std::max(1.0, expectedAdmG);
        ExpectTrue(relAdmConsistency < 1.0e-12,
                   "GPU a_adm/g_0 matches (c^2/g_0)*|grad ln|alpha|| to machine precision", testName);
        ExpectTrue(dTransit.c204AdmProperAccelG >= 1.80 && dTransit.c204AdmProperAccelG <= 1.90,
                   "UPGRADE 1: GPU log1p ADM lapse-gradient naturally recovers ~1.85 G at cabin", testName);
        ExpectTrue(dTransit.c204AdmCabinAccelResidualG < 0.02,
                   "UPGRADE 1: Reconciled |a_adm - a_cabin| residual < 0.02 G (10^10x gap eliminated!)", testName);
        ExpectTrue(dTransit.c204AdmCabinAccelRatio > 0.98 && dTransit.c204AdmCabinAccelRatio < 1.02,
                   "UPGRADE 1: ADM-vs-cabin acceleration ratio is ~1.00x (within 2%)", testName);

        // Cross-check GPU 3D finite-difference log1p gradient at the cabin against an independent
        // host FP64 3D finite-difference stencil on the exact same 128x128x17 grid!
        const auto& tp = c204Scene.physicsProfile.unifiedField.titorC204;
        const double L = c204Scene.physicsProfile.fieldGrid2D.domainHalfExtent;
        const std::uint32_t W = c204Scene.physicsProfile.fieldGrid2D.gridWidth;
        const std::uint32_t H = c204Scene.physicsProfile.fieldGrid2D.gridHeight;
        const std::uint32_t D = tp.gridDepthZ;
        const double Lz = tp.gridHalfExtentZM;
        const double dxGrid = (2.0 * L) / static_cast<double>(W - 1U);
        const double dyGrid = (2.0 * L) / static_cast<double>(H - 1U);
        const double dzGrid = (2.0 * Lz) / static_cast<double>(D - 1U);
        auto evalDeltaAtVoxel = [&](std::uint32_t ix, std::uint32_t iy, std::uint32_t iz) {
            const double px = -L + static_cast<double>(ix) * dxGrid;
            const double py = -L + static_cast<double>(iy) * dyGrid;
            const double pz = -Lz + static_cast<double>(iz) * dzGrid;
            return EvaluateC204EffectiveMetricPoint(
                px, py, pz, dTransit.simulationTime, 1.0, 1.0,
                tp.envelopeOffsetXM, tp.envelopeHalfLengthA, tp.envelopeHalfWidthB, tp.envelopeHalfHeightC,
                tp.singularitySpacingM, tp.cabinProbeDistanceM, tp.tiplerWavelengthM, tp.dampingScaleM,
                tp.wallSteepnessSigma, tp.xrayVentConeDeg, tp.tiplerCylinderParamAR, false, 0.0,
                tp.steeringSpinAzimuthDeg
            ).lapsePerturbationDelta;
        };
        const std::uint32_t zMid = D / 2U; // Exact z = 0.0 plane on 17-layer volume.
        auto evalHostGradX = [&](std::uint32_t ix, std::uint32_t iy) {
            return (ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix + 1U, iy, zMid)) -
                    ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix - 1U, iy, zMid))) / (2.0 * dxGrid);
        };
        auto evalHostGradY = [&](std::uint32_t ix, std::uint32_t iy) {
            return (ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix, iy + 1U, zMid)) -
                    ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix, iy - 1U, zMid))) / (2.0 * dyGrid);
        };
        auto evalHostGradZ = [&](std::uint32_t ix, std::uint32_t iy) {
            return (ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix, iy, zMid + 1U)) -
                    ComputeSafeLog1pLapsePerturbation(evalDeltaAtVoxel(ix, iy, zMid - 1U))) / (2.0 * dzGrid);
        };
        const double fx = ((tp.cabinProbeDistanceM + L) / (2.0 * L)) * static_cast<double>(W - 1U);
        const double fy = ((0.0 + L) / (2.0 * L)) * static_cast<double>(H - 1U);
        const std::uint32_t x0 = static_cast<std::uint32_t>(std::floor(fx));
        const std::uint32_t y0 = static_cast<std::uint32_t>(std::floor(fy));
        const double tx = fx - static_cast<double>(x0);
        const double ty = fy - static_cast<double>(y0);
        auto bilerp4 = [&](double v00, double v10, double v01, double v11) {
            return (v00 + tx * (v10 - v00)) + ty * ((v01 + tx * (v11 - v01)) - (v00 + tx * (v10 - v00)));
        };
        const double hostGx = bilerp4(
            evalHostGradX(x0, y0), evalHostGradX(x0 + 1U, y0),
            evalHostGradX(x0, y0 + 1U), evalHostGradX(x0 + 1U, y0 + 1U)
        );
        const double hostGy = bilerp4(
            evalHostGradY(x0, y0), evalHostGradY(x0 + 1U, y0),
            evalHostGradY(x0, y0 + 1U), evalHostGradY(x0 + 1U, y0 + 1U)
        );
        const double hostGz = bilerp4(
            evalHostGradZ(x0, y0), evalHostGradZ(x0 + 1U, y0),
            evalHostGradZ(x0, y0 + 1U), evalHostGradZ(x0 + 1U, y0 + 1U)
        );
        const double hostGradMag = std::sqrt((hostGx * hostGx) + (hostGy * hostGy) + (hostGz * hostGz));
        const double relHostGpuDiff =
            std::abs(dTransit.c204AdmGradLnAlphaAtCabin - hostGradMag) / std::max(1.0e-24, hostGradMag);
        ExpectTrue(std::abs(hostGy) < 1.0e-26 && std::abs(hostGz) < 1.0e-26,
                   "3D vector-component trilinear sampling preserves exact y=0 and z=0 mirror symmetry", testName);
        ExpectTrue(relHostGpuDiff < 1.0e-11,
                   "GPU 3D log1p finite-difference |grad ln|alpha|| matches host FP64 3D stencil to < 1e-11", testName);
        ExpectTrue(dTransit.c204AdmPeakProperAccelG >= dTransit.c204AdmProperAccelG,
                   "Volume-wide peak a_adm >= cabin probe a_adm", testName);

        // 1c. UPGRADE 2 VERIFICATION: True 3D Vector Shift, FieldGrid3DSnapshot, & Ground-Plane Ergosphere Slice!
        ExpectTrue(dTransit.c204GridDepthZ == 17U, "3D CUDA volume depth N_z == 17", testName);
        ExpectTrue(std::abs(dTransit.c204ShiftBetaAtCabin.z) > 0.25,
                   "UPGRADE 2: Cabin shift vector has genuine 3D out-of-plane beta_z component", testName);
        ExpectTrue(dTransit.c204GroundFrontNegativeLobeCells > 0ULL &&
                   dTransit.c204GroundRearNegativeLobeCells > 0ULL &&
                   dTransit.c204GroundCenterPositiveLobeCells > 0ULL &&
                   dTransit.c204GroundNegativeFootprintAreaM2 > 0.5,
                   "UPGRADE 2: Ground-plane slice (z=-0.85m) reproduces front/rear negative lobes & central positive lobe", testName);

        FieldGrid3DSnapshot snap3D{};
        ExpectTrue(solver->FetchFieldGrid3DSnapshot(snap3D), "Fetch full 3D volumetric FieldGrid3DSnapshot", testName);
        ExpectTrue(snap3D.width == 128U && snap3D.height == 128U && snap3D.depth == 17U &&
                   snap3D.metricG00Field.size() == 128U * 128U * 17U &&
                   snap3D.shiftBetaZ.size() == 128U * 128U * 17U,
                   "FieldGrid3DSnapshot dimensions and 3D shift/metric buffers match 128x128x17", testName);
        {
            const std::size_t planeSize = 128U * 128U;
            const std::size_t centerXY = 64U * 128U + 72U;
            const double g00Eq = snap3D.metricG00Field[8U * planeSize + centerXY];
            const double g00Top = snap3D.metricG00Field[14U * planeSize + centerXY];
            ExpectTrue(std::abs(g00Eq - g00Top) > 0.1,
                       "3D volumetric metric varies genuinely across vertical z-planes", testName);
        }

        // Verify configurable `sliceZM = -0.85` directly alters the 2D visualization slice!
        {
            UniverseScene groundSliceScene = c204Scene;
            groundSliceScene.physicsProfile.unifiedField.titorC204.sliceZM = -0.85;
            auto gndSolver = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::FieldGrid2D, 1U);
            ExpectTrue(gndSolver != nullptr && gndSolver->Initialize(ctx, groundSliceScene), "Init ground-plane sliceZ=-0.85m solver", testName);
            ExpectTrue(gndSolver->StepMultiple(20ULL, 1.0), "Step ground-plane slice solver into transit", testName);
            FieldGrid2DSnapshot snapEq{}, snapGnd{};
            ExpectTrue(solver->FetchFieldGrid2DSnapshot(snapEq) && gndSolver->FetchFieldGrid2DSnapshot(snapGnd),
                       "Fetch equatorial and ground-plane 2D snapshots", testName);
            double l2SliceDiff = 0.0;
            for (std::size_t i = 0U; i < snapEq.scalarField.size(); ++i) {
                const double d = snapEq.scalarField[i] - snapGnd.scalarField[i];
                l2SliceDiff += d * d;
            }
            l2SliceDiff = std::sqrt(l2SliceDiff / static_cast<double>(snapEq.scalarField.size()));
            ExpectTrue(l2SliceDiff > 0.02,
                       "UPGRADE 2: Ground-plane slice (z=-0.85m) is physically distinct from equatorial slice (z=0m)", testName);
            gndSolver->Shutdown();
        }

        // 1d. UPGRADE 3 VERIFICATION: 3+1 ADM Extrinsic Curvature, Hamiltonian rho_E (WEC), & Momentum Constraints!
        ExpectTrue(std::isfinite(dTransit.c204AdmMaxYorkExpansion) && dTransit.c204AdmMaxYorkExpansion > 0.05,
                   "UPGRADE 3: Pass 3 computes finite non-zero 3D York expansion |theta|", testName);
        ExpectTrue(std::isfinite(dTransit.c204AdmMinEnergyDensitySI) && dTransit.c204AdmMinEnergyDensitySI < -1.0e30,
                   "UPGRADE 3: ADM Hamiltonian constraint reveals negative Eulerian energy density rho_E < 0 (WEC violation)", testName);
        ExpectTrue(std::isfinite(dTransit.c204AdmExoticEnergyTotalJ) && dTransit.c204AdmExoticEnergyTotalJ < -1.0e30,
                   "UPGRADE 3: Total integrated 3D exotic energy requirement is finite and negative", testName);
        ExpectTrue(dTransit.c204AdmWecViolationCells > 100ULL,
                   "UPGRADE 3: WEC violation cells mapped cleanly across active 3D ergosphere volume", testName);
        ExpectTrue(std::isfinite(dTransit.c204AdmMaxMomentumConstraintInvM2) && dTransit.c204AdmMaxMomentumConstraintInvM2 > 0.01 &&
                   std::isfinite(dTransit.c204AdmL2MomentumConstraintInvM2) && dTransit.c204AdmL2MomentumConstraintInvM2 > 0.0 &&
                   std::isfinite(dTransit.c204AdmMaxMomentumDensitySI) && dTransit.c204AdmMaxMomentumDensitySI > 1.0e30,
                   "UPGRADE 3: 3D ADM Momentum constraint M_i and momentum flux density j_i are finite and active", testName);

        // 1e. Verify Forward-in-Time mission (+2.0 yrs): less energy, ZERO Negative CTC cells,
        //     active Positive Time Field cells > 0, Null cancellation shell > 0, and reconciled ADM G-force!
        UniverseScene forwardScene = c204Scene;
        forwardScene.physicsProfile.unifiedField.titorC204.targetDisplacementYears = +2.0;
        auto fwdSolver = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(fwdSolver != nullptr && fwdSolver->Initialize(ctx, forwardScene), "Init Forward (+2.0 yr) TitorC204Solver", testName);
        ExpectTrue(fwdSolver->StepMultiple(300ULL, 1.0), "Step Forward (+2.0 yr) solver 300 s", testName);
        SolverDiagnostics dFwd{};
        ExpectTrue(fwdSolver->ComputeSolverDiagnostics(dFwd), "Forward (+2.0 yr) diagnostics", testName);
        ExpectTrue(dFwd.c204IsForwardTravel, "Forward mission reports c204IsForwardTravel == true", testName);
        ExpectTrue(dFwd.c204CurrentWorldlineYear > 2036.5, "Forward mission advances calendar year into future", testName);
        ExpectTrue(dFwd.c204InjectedChargeCoulombs < dTransit.c204InjectedChargeCoulombs,
                   "Forward mission uses strictly lower active Coulomb charge than backward mission", testName);
        ExpectTrue(dFwd.c204ExpendedChargeCoulombs < dTransit.c204ExpendedChargeCoulombs,
                   "Forward mission expends strictly less total charge than backward mission", testName);
        ExpectTrue(dFwd.c204NegativeHorizonCells == 0ULL,
                   "Forward (+2.0 yr) mode produces ZERO Negative Time CTC cells", testName);
        ExpectTrue(dFwd.c204NullHorizonCells > 0ULL && dFwd.c204PositiveHorizonCells > 0ULL,
                   "Forward (+2.0 yr) mode exhibits active Null cancellation shell and Positive Time Field cells", testName);
        ExpectTrue(dFwd.c204CabinGForce >= 1.5 && dFwd.c204CabinGForce <= 2.0,
                   "Forward cabin G-force remains within 1.5-2.0 G window", testName);
        ExpectTrue(dFwd.c204AdmCabinAccelResidualG < 0.02,
                   "Forward mode ADM lapse-gradient matches cabin G-force to < 0.02 G", testName);
        fwdSolver->Shutdown();

        // Verify outer corner of 30m x 30m grid is screened flat Minkowski (|1 + g_00| < 1e-3)!
        FieldGrid2DSnapshot snap{};
        ExpectTrue(solver->FetchFieldGrid2DSnapshot(snap), "Fetch C204 2D GPU snapshot", testName);
        ExpectTrue(snap.width == 128U && snap.height == 128U, "128x128 C204 GPU grid", testName);
        ExpectTrue(snap.scalarField.front() < 1.0e-3 && snap.scalarField.back() < 1.0e-3,
                   "Van Den Broeck exterior corners are flat Minkowski (|1 + g_00| < 1e-3)", testName);

        // 2. Test Automatic Origin Return on VGL Gravity Anomaly Injection!
        UniverseScene vglFaultScene = c204Scene;
        vglFaultScene.physicsProfile.unifiedField.titorC204.simulatedVglAnomaly = 0.25; // Exceeds 0.15 threshold
        auto faultSolver = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(faultSolver != nullptr && faultSolver->Initialize(ctx, vglFaultScene), "Init VGL fault test solver", testName);
        ExpectTrue(faultSolver->StepMultiple(5ULL, 1.0), "Step VGL fault test solver", testName);
        SolverDiagnostics dFault{};
        ExpectTrue(faultSolver->ComputeSolverDiagnostics(dFault), "Diagnostics on VGL fault", testName);
        ExpectTrue(dFault.c204OriginReturnTriggered, "VGL gravity anomaly triggers Automatic Origin Return", testName);
        faultSolver->Shutdown();

        // 3. Test Automatic Origin Return on Pre-Flight Payload Overload (> 2500 kg)!
        UniverseScene overloadScene = c204Scene;
        overloadScene.physicsProfile.unifiedField.titorC204.payloadMassKg = 2750.0;
        auto overloadSolver = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(overloadSolver != nullptr && overloadSolver->Initialize(ctx, overloadScene), "Init payload overload solver", testName);
        SolverDiagnostics dOverload{};
        ExpectTrue(overloadSolver->ComputeSolverDiagnostics(dOverload), "Diagnostics on payload overload", testName);
        ExpectTrue(dOverload.c204OriginReturnTriggered, "Payload > 2500 kg triggers Automatic Origin Return / abort", testName);
        overloadSolver->Shutdown();

        // 4. Simultaneous 2D GPU A/B Comparison on FieldGrid2D (Thinker::TitorC204 vs Mainstream::AlcubierreGR)
        //    on the exact same 128x128 grid!
        auto sAlcubierre = ModelRegistry::CreateSolver(ModelId::MainstreamAlcubierreGR, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(sAlcubierre != nullptr && sAlcubierre->Initialize(ctx, c204Scene),
                   "Init Mainstream::AlcubierreGR 2D baseline on C204 128x128 grid", testName);
        ExpectTrue(sAlcubierre->StepMultiple(5ULL, 1.0), "Step Mainstream::AlcubierreGR overlay", testName);

        SolverDiagnostics dAlc{};
        FieldGrid2DSnapshot snapAlc{};
        ExpectTrue(sAlcubierre->ComputeSolverDiagnostics(dAlc), "Compute AlcubierreGR diagnostics", testName);
        ExpectTrue(sAlcubierre->FetchFieldGrid2DSnapshot(snapAlc), "Fetch AlcubierreGR 2D GPU snapshot", testName);
        ExpectTrue(snapAlc.width == 128U && snapAlc.height == 128U, "AlcubierreGR matches 128x128 C204 grid", testName);
        ExpectTrue(snapAlc.scalarField.front() < 1.0e-3 && snapAlc.scalarField.back() < 1.0e-3,
                   "AlcubierreGR exterior corners are asymptotically flat Minkowski (< 1e-3)", testName);
        ExpectTrue(dAlc.hasAlcubierreTelemetry && !dAlc.hasUnifiedTelemetry,
                   "AlcubierreGR reports Mainstream Alcubierre telemetry cleanly", testName);
        ExpectTrue(dAlc.alcubierreAdmProperAccelG == 0.0,
                   "AlcubierreGR Eulerian proper acceleration is identically 0 G (alpha == 1)", testName);
        ExpectTrue(dAlc.alcubierreMaxYorkExpansion > 0.0 && dAlc.alcubierreMinEnergyDensitySI < 0.0,
                   "AlcubierreGR reports nonzero York expansion and WEC-violating negative energy density", testName);

        double l2DiffAlc = 0.0;
        double peakDiffAlc = 0.0;
        for (std::size_t i = 0U; i < snap.scalarField.size(); ++i) {
            const double d = std::abs(snap.scalarField[i] - snapAlc.scalarField[i]);
            l2DiffAlc += d * d;
            peakDiffAlc = std::max(peakDiffAlc, d);
        }
        l2DiffAlc = std::sqrt(l2DiffAlc / static_cast<double>(snap.scalarField.size()));
        std::cout << "[2D GPU A/B: TitorC204 vs Mainstream::AlcubierreGR] L2Residual=" << l2DiffAlc
                  << " | PeakResidual=" << peakDiffAlc
                  << " | C204 a_adm=" << dTransit.c204AdmProperAccelG << " G vs Alcubierre a_adm="
                  << dAlc.alcubierreAdmProperAccelG << " G" << std::endl;
        ExpectTrue(std::isfinite(l2DiffAlc) && l2DiffAlc > 0.05 && std::isfinite(peakDiffAlc) && peakDiffAlc > 0.1,
                   "Simultaneous C204 vs Mainstream::AlcubierreGR 128x128 GPU A/B residual is finite and physically distinct", testName);
        sAlcubierre->Shutdown();

        // 5. Simultaneous GPU A/B Comparison on FieldGrid2D (TitorC204 vs Thinker::Essonne).
        auto sEssonne = ModelRegistry::CreateSolver(ModelId::ThinkerEssonne, SimulationDomain::FieldGrid2D, 1U);
        ExpectTrue(sEssonne != nullptr && sEssonne->Initialize(ctx, c204Scene), "Init Essonne overlay on C204 grid", testName);
        ExpectTrue(sEssonne->StepMultiple(5ULL, 1.0), "Step Essonne overlay", testName);
        FieldGrid2DSnapshot snapEss{};
        ExpectTrue(sEssonne->FetchFieldGrid2DSnapshot(snapEss), "Fetch Essonne overlay snapshot", testName);
        double l2Diff = 0.0;
        for (std::size_t i = 0U; i < snap.scalarField.size(); ++i) {
            const double d = snap.scalarField[i] - snapEss.scalarField[i];
            l2Diff += d * d;
        }
        l2Diff = std::sqrt(l2Diff / static_cast<double>(snap.scalarField.size()));
        ExpectTrue(std::isfinite(l2Diff) && l2Diff > 0.1, "Simultaneous C204 vs Essonne FieldGrid2D A/B residual is finite and distinct", testName);
        sEssonne->Shutdown();
        solver->Shutdown();

        // 6. RadialAndScaleProfile A/B Comparison (Thinker::TitorC204 vs Mainstream::SchwarzschildGR).
        UniverseScene profileScene{};
        ExpectTrue(
            UniverseScene::LoadFromFile(scenesDir / "scenarios" / "titor_c204_metric_profile.scenario.umgebung", profileScene, err),
            "Load titor_c204_metric_profile.scenario.umgebung",
            testName
        );
        auto sProfC204 = ModelRegistry::CreateSolver(ModelId::ThinkerTitorC204, SimulationDomain::RadialAndScaleProfile, 0U);
        auto sProfGR = ModelRegistry::CreateSolver(ModelId::MainstreamSchwarzschildGR, SimulationDomain::RadialAndScaleProfile, 1U);
        ExpectTrue(sProfC204 != nullptr && sProfC204->Initialize(ctx, profileScene), "Init C204 RadialScaleProfile", testName);
        ExpectTrue(sProfGR != nullptr && sProfGR->Initialize(ctx, profileScene), "Init SchwarzschildGR RadialScaleProfile", testName);

        RadialProfileSnapshot pC204{}, pGR{};
        ExpectTrue(sProfC204->FetchRadialProfileSnapshot(pC204), "Fetch C204 1D profile", testName);
        ExpectTrue(sProfGR->FetchRadialProfileSnapshot(pGR), "Fetch GR 1D profile", testName);
        ExpectTrue(pC204.xValues.size() == 256U && pGR.xValues.size() == 256U, "256 radial profile samples", testName);
        // Inner core has Negative Time g_00 > 0, outer edge at 15 m is flat Minkowski g_00 ~ -1.0 and accel < 0.05 G!
        ExpectTrue(pC204.primaryYValues.front() > 0.0, "C204 1D profile exhibits Negative Time core (g_00 > 0) near r -> 0", testName);
        ExpectTrue(std::abs(pC204.primaryYValues.back() - (-1.0)) < 0.05, "C204 1D profile screens to flat Minkowski g_00 ~ -1 at 15 m", testName);
        ExpectTrue(pC204.secondaryYValues.back() < 0.05, "C204 Van Den Broeck bubble screens exterior gravity to < 0.05 G at 15 m", testName);
        sProfC204->Shutdown();
        sProfGR->Shutdown();
    }

} // anonymous namespace

int main(int argc, char** argv) {
    const std::filesystem::path scenesDir =
        (argc > 1 && argv != nullptr && argv[1] != nullptr)
            ? std::filesystem::path(argv[1])
            : std::filesystem::path("scenes");

    TestVerbatimManualAndRelativityMath();
    TestDecoupledFlightControllerLifecycleAndFailsafes();
    TestMainstreamAlcubierreGRMath();

    const auto caps = umgebung::core::SystemProfiler::ProfileSystem();
    const auto plan = umgebung::core::SystemProfiler::BuildAdaptationPlan(
        caps,
        umgebung::core::HardwareAdaptationConfig{.guiActive = false}
    );

    umgebung::compute::CUDAContext ctx;
    if (!ctx.Initialize(caps, plan)) {
        std::cerr << "[FATAL] Failed to initialize CUDAContext for TitorC204Tests." << std::endl;
        return 1;
    }

    TestC204GpuLifecycleAndFailsafes(ctx, scenesDir);

    ctx.Shutdown();

    if (gFailedAssertions > 0) {
        std::cerr << "TitorC204Tests failed with " << gFailedAssertions << " error(s)." << std::endl;
        return 1;
    }

    std::cout << "All TitorC204Tests passed." << std::endl;
    return 0;
}
