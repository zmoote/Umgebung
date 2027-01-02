/**
 * @file RadialScaleProfileSolver.cpp
 * @brief Implementation of `umgebung::models::RadialScaleProfileSolver` for
 *        `SimulationDomain::RadialAndScaleProfile` analytical & multi-scale sweeps.
 */

#include "umgebung/models/RadialScaleProfileSolver.hpp"
#include "umgebung/models/thinkers/CollierModel.hpp"
#include "umgebung/models/thinkers/EssonneModel.hpp"
#include "umgebung/models/thinkers/HarameinModel.hpp"
#include "umgebung/models/thinkers/TitorC204Model.hpp"

#include <algorithm>
#include <cmath>

#include <spdlog/spdlog.h>

namespace umgebung::models {

    RadialScaleProfileSolver::RadialScaleProfileSolver(scene::ModelId modelId)
        : m_modelId(modelId) {
        switch (m_modelId) {
            case scene::ModelId::MainstreamSchwarzschildGR:
                m_profileType = scene::PhysicsProfileType::Mainstream;
                m_solverName = "Mainstream::SchwarzschildGR (Classical GR Metric & Horizon Profile)";
                break;
            case scene::ModelId::ThinkerHaramein:
                m_profileType = scene::PhysicsProfileType::Custom;
                m_solverName = "Thinker::Haramein (PSU Holographic Mass Multi-Scale Sweep)";
                break;
            case scene::ModelId::ThinkerEssonne:
                m_profileType = scene::PhysicsProfileType::Custom;
                m_solverName = "Thinker::Essonne (Vacuum Pressure P/P0 & 2*Rs Horizon Profile)";
                break;
            case scene::ModelId::ThinkerTitorC204:
                m_profileType = scene::PhysicsProfileType::Custom;
                m_solverName = "Thinker::TitorC204 (C204 Phenomenological Metric g_00^eff & Cabin G-Force Profile)";
                break;
            case scene::ModelId::ThinkerCollier:
                m_profileType = scene::PhysicsProfileType::Custom;
                m_solverName = "Thinker::Collier (11+1 Density Color-Sound Spectrum & Hollow-Planet 1 THz Gravity)";
                break;
            default:
                m_profileType = scene::PhysicsProfileType::Mainstream;
                m_solverName = "Radial & Scale Analytical Profile Solver";
                break;
        }
    }

    bool RadialScaleProfileSolver::Initialize(
        compute::CUDAContext& context,
        const scene::UniverseScene& scene
    ) {
        (void)context;
        Shutdown();

        std::string err;
        if (!scene.Validate(err)) {
            spdlog::error("RadialScaleProfileSolver::Initialize failed: {}", err);
            return false;
        }

        m_config = scene.physicsProfile.radialScale;
        m_c204Params = scene.physicsProfile.unifiedField.titorC204;
        m_collierParams = scene.physicsProfile.unifiedField.collier;
        m_refLightSpeed = scene.physicsProfile.unifiedField.referenceLightSpeed;
        if (m_config.sampleCount < 8U || m_config.rangeMax <= m_config.rangeMin) {
            spdlog::error("RadialScaleProfileSolver::Initialize failed: invalid radial_scale bounds.");
            return false;
        }
        if (m_config.logarithmicScale && m_config.rangeMin <= 0.0) {
            spdlog::error("RadialScaleProfileSolver::Initialize failed: logarithmic_scale requires rangeMin > 0.");
            return false;
        }

        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
        EvaluateProfile();
        m_initialized = true;

        spdlog::info(
            "RadialScaleProfileSolver initialized [model={}, sweep={}, samples={}, range=[{:.3g}, {:.3g}], log={}].",
            scene::ModelIdToString(m_modelId),
            m_config.sweepKind,
            m_config.sampleCount,
            m_config.rangeMin,
            m_config.rangeMax,
            m_config.logarithmicScale ? "ON" : "OFF"
        );
        return true;
    }

    void RadialScaleProfileSolver::Shutdown() noexcept {
        m_initialized = false;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
        m_snapshot = RadialProfileSnapshot{};
    }

    void RadialScaleProfileSolver::EvaluateProfile() {
        using namespace thinkers;

        const std::size_t n = static_cast<std::size_t>(m_config.sampleCount);
        m_snapshot = RadialProfileSnapshot{};
        m_snapshot.xValues.resize(n);
        m_snapshot.primaryYValues.resize(n);
        m_snapshot.secondaryYValues.resize(n);
        m_snapshot.xLabel = m_config.xAxisLabel;
        m_snapshot.logarithmicX = m_config.logarithmicScale;

        const bool isMassScale = (m_config.sweepKind == "HolographicMassScale");
        const bool isC204Metric = (m_config.sweepKind == "C204MetricProfile");
        const bool isCollierDensity = (m_config.sweepKind == "CollierDensitySpectrum");
        const bool isCollierHollow = (m_config.sweepKind == "CollierHollowGravity");
        m_snapshot.logarithmicY = isMassScale;

        const double logMin = m_config.logarithmicScale ? std::log10(m_config.rangeMin) : 0.0;
        const double logMax = m_config.logarithmicScale ? std::log10(m_config.rangeMax) : 0.0;

        double sumP = 0.0;
        double sumC = 0.0;
        double sumPhi = 0.0;

        for (std::size_t k = 0U; k < n; ++k) {
            const double frac = (n > 1U) ? (static_cast<double>(k) / static_cast<double>(n - 1U)) : 0.0;
            const double x = m_config.logarithmicScale
                ? std::pow(10.0, logMin + (frac * (logMax - logMin)))
                : (m_config.rangeMin + (frac * (m_config.rangeMax - m_config.rangeMin)));
            m_snapshot.xValues[k] = x;

            if (isMassScale) {
                // Multi-scale sweep: radius r in meters -> mass in kg.
                sumPhi += ComputeHolographicRatioPhi(x);
                if (m_modelId == scene::ModelId::ThinkerHaramein) {
                    // Haramein (2013) Eq. 9-13 (m_h) & Eq. 24-27 (m_p' = 2*phi*m_l).
                    m_snapshot.primaryYValues[k] = ComputeHolographicSchwarzschildMass(x);
                    m_snapshot.secondaryYValues[k] = ComputeHolographicProtonMass(x);
                    m_snapshot.primaryYLabel = "Haramein m_h(r) [kg]";
                    m_snapshot.secondaryYLabel = "Haramein m_p'(r) = 2 phi m_l [kg]";
                } else {
                    // Mainstream classical Schwarzschild mass M_s(r) = c^2 r / (2G) & constant CODATA proton mass.
                    const double c = constants::kSpeedOfLightSI;
                    const double G = constants::kGravitationalConstantSI;
                    m_snapshot.primaryYValues[k] = (c * c * x) / (2.0 * G);
                    m_snapshot.secondaryYValues[k] = constants::kCodataProtonMassSI;
                    m_snapshot.primaryYLabel = "GR Schwarzschild M_s(r) [kg]";
                    m_snapshot.secondaryYLabel = "CODATA Proton Mass m_p [kg]";
                }
            } else if (isC204Metric || m_modelId == scene::ModelId::ThinkerTitorC204) {
                // 1D longitudinal/radial profile along the C204 forward cabin axis (r in meters):
                // compares C204 screened 3+1 ADM effective phenomenological metric g_00^eff(r) &
                // cabin G-force a(r)/g_0 directly against unscreened Schwarzschild GR (-g_tt) &
                // Newtonian unscreened 1/r^2 point-mass gravity (showing the Van Den Broeck screening!).
                if (m_modelId == scene::ModelId::ThinkerTitorC204) {
                    const double pFrac = std::clamp(m_c204Params.powerLevelPercent / 100.0, 0.0, 1.0);
                    const C204MetricPointSample sample = EvaluateC204EffectiveMetricPoint(
                        x, 0.0, 0.0,
                        0.0, // Steady-state peak transit snapshot (u_ramp = 1.0).
                        pFrac,
                        1.0,
                        m_c204Params.envelopeOffsetXM,
                        m_c204Params.envelopeHalfLengthA,
                        m_c204Params.envelopeHalfWidthB,
                        m_c204Params.envelopeHalfHeightC,
                        m_c204Params.singularitySpacingM,
                        m_c204Params.cabinProbeDistanceM,
                        m_c204Params.tiplerWavelengthM,
                        m_c204Params.dampingScaleM,
                        m_c204Params.wallSteepnessSigma,
                        m_c204Params.xrayVentConeDeg,
                        m_c204Params.tiplerCylinderParamAR,
                        (m_c204Params.targetDisplacementYears > 0.0),
                        0.0,
                        m_c204Params.steeringSpinAzimuthDeg
                    );
                    m_snapshot.primaryYValues[k] = sample.metricG00;
                    m_snapshot.secondaryYValues[k] = sample.properAccelG;
                    m_snapshot.primaryYLabel = "C204 Effective Metric g_00^eff(x) [Neg>0, Null=0, Pos<0]";
                    m_snapshot.secondaryYLabel = "C204 Proper Cabin Accel a(x)/g_0 [G]";
                    sumP += std::max(0.0, -sample.metricG00);
                    sumC += sample.properAccelG;
                } else {
                    // Mainstream Schwarzschild GR baseline on the same radial coordinate (Rs from config):
                    // g_00 = -(1 - R_s / r) and unscreened 1/r^2 gravitational acceleration normalized to
                    // 1.85 G at r = 1.8 m (highlighting why unscreened point masses fail outside 11 m!).
                    const double Rs = m_config.referenceSchwarzschildRadius;
                    const double rSafe = std::max(x, 0.25);
                    const double g00GR = (rSafe > Rs) ? -(1.0 - (Rs / rSafe)) : 0.0;
                    const double unscreenedG = 1.85 * ((1.8 * 1.8) / (rSafe * rSafe));
                    m_snapshot.primaryYValues[k] = g00GR;
                    m_snapshot.secondaryYValues[k] = std::min(unscreenedG, 10.0);
                    m_snapshot.primaryYLabel = "GR Schwarzschild Metric g_00 = -(1 - R_s/r)";
                    m_snapshot.secondaryYLabel = "Unscreened 1/r^2 Gravity (1.85 G @ 1.8m) [G]";
                    sumP += std::max(0.0, -g00GR);
                    sumC += std::min(unscreenedG, 10.0);
                }
            } else if (isCollierDensity || (m_modelId == scene::ModelId::ThinkerCollier && !isCollierHollow)) {
                // Verbatim Alex Collier 11+1 creational density sweep (x = rho in [1, 12]):
                // Primary: Color-sound band count N_c(rho) = 73 * (214/73)^((rho-3)/2)
                // Secondary: Variable effective light speed ratio c_eff(rho) / c_0 (at kappa = 1).
                if (m_modelId == scene::ModelId::ThinkerCollier) {
                    const double nc = ComputeCollierColorBandCount(x);
                    const double cRatio = ComputeCollierEffectiveLightSpeed(
                        1.0, m_collierParams.cScalingAlpha, x, 1.0
                    );
                    m_snapshot.primaryYValues[k] = nc;
                    m_snapshot.secondaryYValues[k] = cRatio;
                    m_snapshot.primaryYLabel = "Collier Color-Sound Bands N_c(rho) [3D=73, 5D=214]";
                    m_snapshot.secondaryYLabel = "Collier c_eff(rho)/c_0";
                    sumP += ComputeCollierDensityResistance(x);
                    sumC += cRatio;
                } else {
                    // Classical 3D mainstream constant baseline (73 visible bands, c = c_0 constant).
                    m_snapshot.primaryYValues[k] = collier_constants::kColorBandsAt3D;
                    m_snapshot.secondaryYValues[k] = 1.0;
                    m_snapshot.primaryYLabel = "Mainstream Constant 3D Spectrum (73)";
                    m_snapshot.secondaryYLabel = "Mainstream Constant Light Speed (c/c_0 = 1)";
                    sumP += 1.0;
                    sumC += 1.0;
                }
            } else if (isCollierHollow) {
                // Verbatim Alex Collier hollow-planet 1 THz solar-radiation gravity sweep
                // (x = radial coordinate r in miles from 0 [Inner Sun] through R_outer [3959 mi] to exterior):
                // Directly compares Collier's zero-G shell null at depth 700-729 mi & inverted inner
                // surface gravity against classical uniform-density solid-sphere gravity!
                const double outerR = m_collierParams.hollowOuterRadiusMiles;
                const double nullD = m_collierParams.hollowShellNullDepthMiles;
                const double diam = (m_collierParams.bodyDiameterMiles > 0.0)
                    ? m_collierParams.bodyDiameterMiles
                    : (2.0 * outerR);
                if (m_modelId == scene::ModelId::ThinkerCollier) {
                    const double gSigned = ComputeCollierHollowPlanetGravity(x, outerR, nullD, diam);
                    const double depth = outerR - x;
                    const double lum = (depth > 0.0) ? ComputeCollierHollowInteriorLuminosity(depth) : 0.0;
                    m_snapshot.primaryYValues[k] = gSigned;
                    m_snapshot.secondaryYValues[k] = lum;
                    m_snapshot.primaryYLabel = "Collier Hollow 1 THz Gravity g(r)/g_surf [Null @ d=715mi]";
                    m_snapshot.secondaryYLabel = "Interior Diffuse Luminosity L(d) [10->100mi]";
                    sumP += std::abs(gSigned);
                    sumC += lum;
                } else {
                    // Classical solid-sphere Newtonian/weak-GR radial gravity:
                    // linear g(r) = r/R inside (vanishing only at r=0), (R/r)^2 outside!
                    const double gSolid = (x < outerR)
                        ? (x / outerR)
                        : ((outerR / std::max(x, 1.0e-9)) * (outerR / std::max(x, 1.0e-9)));
                    m_snapshot.primaryYValues[k] = gSolid;
                    m_snapshot.secondaryYValues[k] = 0.0;
                    m_snapshot.primaryYLabel = "Mainstream Solid-Sphere Gravity g(r)/g_surf";
                    m_snapshot.secondaryYLabel = "Mainstream Interior Luminosity (0)";
                    sumP += gSolid;
                    sumC += 0.0;
                }
            } else {
                // Radial horizon sweep: x = r / R_s (or physical r with referenceSchwarzschildRadius).
                const double Rs = m_config.referenceSchwarzschildRadius;
                const double Rbody = m_config.referenceBodyRadius;

                if (m_modelId == scene::ModelId::ThinkerEssonne) {
                    // Verbatim Chris Essonne 8052.pdf Eq. (21), (27), (35), (39), (43):
                    // Interior pressure vanishes at r=0 when R = 1.5*Rs; c'(r) meets v_L(r) at r = 2*Rs!
                    const double pRatio = (x <= Rbody)
                        ? ComputeEssonneInteriorPressureRatio(x, Rbody, Rs)
                        : ComputeEssonneVacuumPressureRatio(x, Rs);
                    const double cRatio = (pRatio > 0.0) ? std::sqrt(pRatio) : 0.0;
                    m_snapshot.primaryYValues[k] = pRatio;
                    m_snapshot.secondaryYValues[k] = cRatio;
                    m_snapshot.primaryYLabel = "Essonne P(r)/P_0 (Interior+Exterior)";
                    m_snapshot.secondaryYLabel = "Essonne c'(r)/c = sqrt(P/P_0)";
                    sumP += std::max(0.0, pRatio);
                    sumC += cRatio;
                } else {
                    // Mainstream Schwarzschild GR: g_tt = 1 - R_s / r outside R_s, clamped to 0 inside horizon r <= R_s,
                    // and classical escape velocity ratio v_esc / c = sqrt(R_s / r) (clamped at 1.0 at r = R_s).
                    const double gtt = (x > Rs) ? (1.0 - (Rs / x)) : 0.0;
                    const double vEscRatio = (x > Rs) ? std::sqrt(Rs / x) : 1.0;
                    m_snapshot.primaryYValues[k] = gtt;
                    m_snapshot.secondaryYValues[k] = vEscRatio;
                    m_snapshot.primaryYLabel = "GR Metric g_tt = 1 - R_s/r";
                    m_snapshot.secondaryYLabel = "Escape Speed v_esc(r)/c";
                    sumP += gtt;
                    sumC += (gtt > 0.0) ? std::sqrt(gtt) : 0.0;
                }
            }
        }

        const double invN = (n > 0U) ? (1.0 / static_cast<double>(n)) : 0.0;
        m_meanPressureRatio = isMassScale ? 1.0 : (sumP * invN);
        m_meanLightSpeedRatio = isMassScale ? 1.0 : (sumC * invN);
        m_meanHolographicPhi = sumPhi * invN;
    }

    bool RadialScaleProfileSolver::Step(double dt) {
        if (!m_initialized || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }
        ++m_stepCount;
        m_simulationTime += dt;
        return true;
    }

    bool RadialScaleProfileSolver::StepMultiple(std::uint64_t stepCount, double dt) {
        if (!m_initialized || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }
        m_stepCount += stepCount;
        m_simulationTime += static_cast<double>(stepCount) * dt;
        return true;
    }

    bool RadialScaleProfileSolver::SyncToHost(std::vector<scene::BodyEntity>& outBodies) {
        outBodies.clear();
        return m_initialized;
    }

    bool RadialScaleProfileSolver::FetchRadialProfileSnapshot(RadialProfileSnapshot& outSnapshot) {
        if (!m_initialized) {
            return false;
        }
        outSnapshot = m_snapshot;
        return true;
    }

    bool RadialScaleProfileSolver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        if (!m_initialized) {
            return false;
        }
        outDiagnostics = SolverDiagnostics{};
        outDiagnostics.modelId = m_modelId;
        outDiagnostics.domain = scene::SimulationDomain::RadialAndScaleProfile;
        outDiagnostics.stepCount = m_stepCount;
        outDiagnostics.simulationTime = m_simulationTime;
        outDiagnostics.hasUnifiedTelemetry = (m_modelId != scene::ModelId::MainstreamSchwarzschildGR);
        outDiagnostics.meanVacuumPressureRatio = m_meanPressureRatio;
        outDiagnostics.meanLocalLightSpeedRatio = m_meanLightSpeedRatio;
        outDiagnostics.meanHolographicPhi = m_meanHolographicPhi;
        if (m_modelId == scene::ModelId::ThinkerCollier) {
            const double diam = (m_collierParams.bodyDiameterMiles > 0.0)
                ? m_collierParams.bodyDiameterMiles
                : (2.0 * m_collierParams.hollowOuterRadiusMiles);
            outDiagnostics.hasCollierTelemetry = true;
            outDiagnostics.collierMeanDensity = m_collierParams.observerDensity;
            outDiagnostics.collierActiveColorBandCount =
                thinkers::ComputeCollierColorBandCount(m_collierParams.observerDensity);
            outDiagnostics.collierMeanEffectiveLightSpeed = m_refLightSpeed * m_meanLightSpeedRatio;
            outDiagnostics.collierGravityGateActive =
                (thinkers::ComputeCollierGravityBodyGate(diam) > 0.0);
        }
        outDiagnostics.solverSummary = m_solverName;
        return true;
    }

} // namespace umgebung::models
