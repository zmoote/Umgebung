/**
 * @file CollierField2DSolver.cu
 * @brief FP64 CUDA implementation of `umgebung::models::thinkers::CollierField2DSolver`
 *        for `SimulationDomain::FieldGrid2D` supporting both:
 *          - Mode 0 (`"BlackHole12DPhaseGrid"`): 12th-density aquamarine black-hole
 *            emanation + 4th-density telepathic Laplacian diffusion + fear-resistance
 *            "weight gain" pockets + invisible-membrane autocatalytic electron
 *            condensation + 10% collective resonant phase-locking across the 2D grid.
 *          - Mode 1 (`"HollowPlanetGravitySlice"`): 2D equatorial cross-section of
 *            a hollow planet irradiated by 1 THz ($10^{12}\,\text{Hz}$) solar gravity
 *            radiation with verbatim 29.3-mile minimum diameter gate, 700–729 mile
 *            zero-gravity null shell, inverted concave inner surface, and central inner sun.
 */

#include "umgebung/models/thinkers/CollierField2DSolver.hpp"
#include "umgebung/compute/CudaUtils.hpp"
#include "umgebung/models/thinkers/CollierModel.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <spdlog/spdlog.h>

namespace umgebung::models::thinkers {

    namespace {

        /**
         * @brief Counts 2D grid cells meeting or exceeding `intentThreshold` via `atomicAdd`.
         */
        __global__ void CountCoherentGridCellsKernel(
            const double* __restrict__ coherence,
            std::size_t cellCount,
            double intentThreshold,
            unsigned int* __restrict__ coherentCount
        ) {
            const std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);
            if (idx >= cellCount) {
                return;
            }
            if (coherence[idx] >= intentThreshold) {
                atomicAdd(coherentCount, 1U);
            }
        }

        /**
         * @brief Evaluates the 2D equatorial hollow-planet 1 THz solar-radiation gravity
         *        slice across $[-L, +L] \times [-L, +L]$ (scaled to planetary miles).
         *
         * @details
         * Stores `|g_Collier(x,y) / g_surf|` in `visualScalar` (clearly revealing the
         * dark zero-gravity shell null ring at $d_{\text{null}} = 715\,\text{mi}$
         * between the bright outer surface and bright inverted inner concave surface)
         * and stores interior isotropic luminosity in `electronMembrane` for diagnostics.
         */
        __global__ void EvaluateCollierHollowGravity2DKernel(
            double* __restrict__ visualScalar,
            double* __restrict__ signedGravityOut,
            double* __restrict__ luminosityOut,
            std::uint32_t width,
            std::uint32_t height,
            double halfExtentMiles,
            double outerRadiusMiles,
            double shellNullDepthMiles,
            double bodyDiameterMiles
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= width || iy >= height) {
                return;
            }

            const double dxCell = (2.0 * halfExtentMiles) / static_cast<double>(width - 1U);
            const double dyCell = (2.0 * halfExtentMiles) / static_cast<double>(height - 1U);
            const double x = -halfExtentMiles + static_cast<double>(ix) * dxCell;
            const double y = -halfExtentMiles + static_cast<double>(iy) * dyCell;
            const double r = sqrt((x * x) + (y * y));

            const double gSigned = ComputeCollierHollowPlanetGravity(
                r, outerRadiusMiles, shellNullDepthMiles, bodyDiameterMiles
            );
            const double depth = outerRadiusMiles - r;
            const double lum = (depth > 0.0) ? ComputeCollierHollowInteriorLuminosity(depth) : 0.0;

            const std::size_t idx = static_cast<std::size_t>(iy) * width + ix;
            signedGravityOut[idx] = gSigned;
            luminosityOut[idx] = lum;
            // Visualize |g/g_surf| so the 700-729 mi zero-G shell appears as a crisp dark null ring
            // separating outer surface gravity (+1) from inverted inner concave surface gravity (-1).
            visualScalar[idx] = fabs(gSigned);
        }

        /**
         * @brief Advances the 2D 12th-density aquamarine black-hole emanation &
         *        collective consciousness phase-transition lattice by affine step `dt`.
         *
         * @details
         * Implements verbatim *Defending Sacred Ground* dynamics on a $N_x \times N_y$ grid:
         *   - Central 12D black-hole portal emits $\Phi_{12}(r, \lambda)$ outward,
         *   - 5-point Laplacian diffusion couples neighboring cells (4th-density
         *     telepathic group-mind / Law of Consistency),
         *   - Fear-bound regions ($\kappa < 0.5$) resist the frequency rise and
         *     "gain weight" ($w_{\text{fear}}$), damping local upward density drift,
         *   - Once grid-wide $f_{\text{coh}} \ge \eta_{\text{crit}}$ (`10%`), global
         *     resonant phase-locking activates across the entire lattice, boosting
         *     upward frequency coherence (`10x` accelerated evolution),
         *   - Conscious intent exceeding the invisible membrane barrier condenses
         *     electrons autocatalytically ($n_e(x,y)$).
         */
        __global__ void StepCollier12DPhaseGridKernel(
            const double* __restrict__ rhoIn,
            double* __restrict__ rhoOut,
            const double* __restrict__ cohIn,
            double* __restrict__ cohOut,
            double* __restrict__ fearWeight,
            double* __restrict__ electronMembrane,
            double* __restrict__ visualScalar,
            const unsigned int* __restrict__ coherentCount,
            std::uint32_t width,
            std::uint32_t height,
            double halfExtent,
            double dt,
            double affineLambda,
            double emanationStrength,
            double collectiveThreshold,
            double coherenceGrowthRate,
            double fearWeightCoupling,
            double membraneBarrier,
            double membraneFeedback
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= width || iy >= height) {
                return;
            }

            const std::size_t cellCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            const std::size_t idx = static_cast<std::size_t>(iy) * width + ix;

            const double dxCell = (2.0 * halfExtent) / static_cast<double>(width - 1U);
            const double dyCell = (2.0 * halfExtent) / static_cast<double>(height - 1U);
            const double x = -halfExtent + static_cast<double>(ix) * dxCell;
            const double y = -halfExtent + static_cast<double>(iy) * dyCell;
            const double r = sqrt((x * x) + (y * y));

            // Neighbor indices (clamped Neumann zero-flux boundary conditions).
            const std::uint32_t ixL = (ix > 0U) ? (ix - 1U) : 0U;
            const std::uint32_t ixR = (ix + 1U < width) ? (ix + 1U) : (width - 1U);
            const std::uint32_t iyD = (iy > 0U) ? (iy - 1U) : 0U;
            const std::uint32_t iyU = (iy + 1U < height) ? (iy + 1U) : (height - 1U);

            const double rhoC = rhoIn[idx];
            const double cohC = cohIn[idx];
            const double lapRho =
                (rhoIn[static_cast<std::size_t>(iy) * width + ixL] +
                 rhoIn[static_cast<std::size_t>(iy) * width + ixR] +
                 rhoIn[static_cast<std::size_t>(iyD) * width + ix] +
                 rhoIn[static_cast<std::size_t>(iyU) * width + ix] - 4.0 * rhoC);
            const double lapCoh =
                (cohIn[static_cast<std::size_t>(iy) * width + ixL] +
                 cohIn[static_cast<std::size_t>(iy) * width + ixR] +
                 cohIn[static_cast<std::size_t>(iyD) * width + ix] +
                 cohIn[static_cast<std::size_t>(iyU) * width + ix] - 4.0 * cohC);

            const double fCoh = (cellCount > 0U)
                ? (static_cast<double>(*coherentCount) / static_cast<double>(cellCount))
                : 0.0;
            const bool thresholdActive = (fCoh >= collectiveThreshold);

            // Central 12th-density black-hole aquamarine emanation portal at (0, 0).
            const double phi12 = ComputeCollierBlackHoleEmanation(
                emanationStrength, 1.0, r, affineLambda, 0.35
            );

            // Fear-bound pockets (coh < 0.5) resist the upward shift and "gain weight" (DSG pp. 2, 71).
            double locFearW = fearWeight[idx];
            const double dFear = ComputeCollierFearWeightRate(cohC, phi12, fearWeightCoupling) * dt;
            // When collective 10% resonant phase-lock activates, coherent waves gradually dissolve resistance.
            const double fearDissolve = thresholdActive ? (0.20 * fCoh * cohC * locFearW * dt) : 0.0;
            locFearW = locFearW + dFear - fearDissolve;
            if (locFearW < 0.0) { locFearW = 0.0; }
            if (locFearW > 10.0) { locFearW = 10.0; }
            fearWeight[idx] = locFearW;

            // Keep diffusion strictly CFL-stable (`alphaDiff <= 0.15 < 0.25` for 2D explicit 5-point stencil).
            const double diffRate = (0.08 * fabs(dt) < 0.15) ? (0.08 * fabs(dt)) : 0.15;

            // Global 10% collective shift activates resonant phase-locking cascade (up to 10x evolution rate!).
            const double lockBoost = thresholdActive
                ? (1.0 + (collier_constants::kEvolutionSpeedupFactor - 1.0) * (fCoh - collectiveThreshold + 0.1))
                : 1.0;

            // Love/Intent coherence evolution: emanation + telepathic Laplacian + collective cascade - fear drag.
            const double weightDamping = 1.0 / (1.0 + 0.5 * locFearW);
            const double dCoh = (coherenceGrowthRate * lockBoost * weightDamping * phi12 * (1.0 - cohC) * dt) +
                                (diffRate * lapCoh);
            const double nextCoh = ClampCollierCoherence(cohC + dCoh);

            // Upward vibrational density drift driven by 12D aquamarine emanation & damped by resistance weight.
            const double dRho = (ComputeCollierDensityDriftRate(phi12, nextCoh, rhoC) * weightDamping *
                                 (thresholdActive ? 1.5 : 1.0) * dt) +
                                (0.5 * diffRate * lapRho);
            const double nextRho = (r <= 0.18 * halfExtent * 0.5)
                ? collier_constants::kMaxDensity
                : ClampCollierDensity(rhoC + dRho);

            // Autocatalytic electron/matter condensation across the invisible membrane (DSG Ch. 12).
            double locNe = electronMembrane[idx];
            const double condRate = ComputeCollierMembraneElectronRate(
                nextCoh, membraneBarrier, locNe, membraneFeedback
            );
            locNe += condRate * 0.25 * dt * (1.0 - locNe / 5.0);
            if (locNe < 0.0) { locNe = 0.0; }
            if (locNe > 5.0) { locNe = 5.0; }
            electronMembrane[idx] = locNe;

            rhoOut[idx] = nextRho;
            cohOut[idx] = nextCoh;
            // Heatmap visualizes vibrational density rho(x,y) in [1, 12] (with fear resistance wells visibly darker).
            visualScalar[idx] = nextRho;
        }

    } // anonymous namespace

    CollierField2DSolver::~CollierField2DSolver() {
        Shutdown();
    }

    bool CollierField2DSolver::Initialize(
        compute::CUDAContext& context,
        const scene::UniverseScene& scene
    ) {
        Shutdown();

        std::string err;
        if (!context.IsInitialized() || !scene.Validate(err)) {
            spdlog::error("CollierField2DSolver::Initialize failed: {}", err);
            return false;
        }

        m_context = &context;
        m_stream = context.GetStream(m_streamIndex);
        m_gridConfig = scene.physicsProfile.fieldGrid2D;
        m_collierParams = scene.physicsProfile.unifiedField.collier;
        m_integrator = scene.physicsProfile.integrator;
        m_refLightSpeed = scene.physicsProfile.unifiedField.referenceLightSpeed;
        m_stationaryAnchors = scene.bodies;

        m_isHollowGravityMode = (m_collierParams.fieldMode == "HollowPlanetGravitySlice");
        m_solverName = m_isHollowGravityMode
            ? "Thinker::Collier (2D Hollow-Planet 1 THz Solar Gravity Slice, FP64 CUDA)"
            : "Thinker::Collier (2D 12D Black-Hole Aquamarine Phase Field, FP64 CUDA)";

        m_width = std::max(16U, m_gridConfig.gridWidth);
        m_height = std::max(16U, m_gridConfig.gridHeight);
        m_cellCount = static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height);
        m_dx = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_width - 1U);

        NormalizeCollierTemporalAxis(
            m_collierParams.temporalAxis[0],
            m_collierParams.temporalAxis[1],
            m_collierParams.temporalAxis[2],
            m_normTemporalAxis[0],
            m_normTemporalAxis[1],
            m_normTemporalAxis[2]
        );
        ComputeCollierProbableRealityStreamAxis(
            m_normTemporalAxis[0],
            m_normTemporalAxis[1],
            m_normTemporalAxis[2],
            m_collierParams.spaceTimeMixingAngle,
            m_targetStreamAxis[0],
            m_targetStreamAxis[1],
            m_targetStreamAxis[2]
        );
        m_globalTemporalPos = {0.0, 0.0, 0.0};
        m_globalTemporalVel = m_normTemporalAxis;
        m_globalProperTime = 0.0;

        if (!m_densityA.Allocate(context, m_cellCount) ||
            !m_densityB.Allocate(context, m_cellCount) ||
            !m_coherenceA.Allocate(context, m_cellCount) ||
            !m_coherenceB.Allocate(context, m_cellCount) ||
            !m_fearWeight.Allocate(context, m_cellCount) ||
            !m_electronMembrane.Allocate(context, m_cellCount) ||
            !m_visualScalar.Allocate(context, m_cellCount) ||
            !m_coherentCellCount.Allocate(context, 1U)) {
            spdlog::error("CollierField2DSolver: Failed allocating FP64 2D GPU field buffers.");
            Shutdown();
            return false;
        }

        m_hostVisual.assign(m_cellCount, 0.0);
        m_hostDensity.assign(m_cellCount, collier_constants::kReferenceDensity);
        m_hostCoherence.assign(m_cellCount, 0.25);
        m_hostFearWeight.assign(m_cellCount, 0.0);
        m_hostElectronMembrane.assign(m_cellCount, 0.0);

        m_stepCount = 0ULL;
        m_simulationTime = 0.0;

        if (m_isHollowGravityMode) {
            if (!LaunchHollowGravityGridKernel() || !Synchronize()) {
                Shutdown();
                return false;
            }
        } else {
            // Seed the 2D consciousness/density lattice:
            //   - Central 12th-density black-hole aquamarine portal core (small radius < 10% area),
            //   - Ring of near-threshold resonant seeds around the portal,
            //   - Two fear-resistance "sacks" (low coherence, initial weight > 0) in outer quadrants
            //     so the heatmap visibly contrasts Love ascension vs Fear resistance weight gain!
            const double halfL = m_gridConfig.domainHalfExtent;
            const double dxCell = (2.0 * halfL) / static_cast<double>(m_width - 1U);
            const double dyCell = (2.0 * halfL) / static_cast<double>(m_height - 1U);

            for (std::uint32_t iy = 0U; iy < m_height; ++iy) {
                const double y = -halfL + static_cast<double>(iy) * dyCell;
                for (std::uint32_t ix = 0U; ix < m_width; ++ix) {
                    const double x = -halfL + static_cast<double>(ix) * dxCell;
                    const double r = std::sqrt((x * x) + (y * y));
                    const std::size_t idx = static_cast<std::size_t>(iy) * m_width + ix;

                    double rho = 3.0;
                    double coh = 0.30;
                    double fearW = 0.0;

                    if (r <= 0.14 * halfL) {
                        // Central 12th-density black-hole portal (~1.5% of grid area => initial f_coh < 10%).
                        rho = 12.0;
                        coh = 1.0;
                    } else if (r <= 0.48 * halfL) {
                        // Inner resonant halo just below intent threshold so emanation pushes it over 10%.
                        const double t = (r - 0.14 * halfL) / (0.34 * halfL);
                        rho = 3.0 + (1.2 * (1.0 - t));
                        coh = 0.71 - (0.18 * t);
                    } else {
                        // Outer 3rd-density baseline with two fear-resistance pockets ("gaining weight").
                        const double dFear1 = std::hypot(x - 0.55 * halfL, y - 0.45 * halfL);
                        const double dFear2 = std::hypot(x + 0.55 * halfL, y + 0.45 * halfL);
                        if (dFear1 < 0.25 * halfL || dFear2 < 0.25 * halfL) {
                            rho = 2.6;
                            coh = 0.12;
                            fearW = 0.85;
                        } else {
                            rho = 3.0;
                            coh = 0.35;
                        }
                    }

                    m_hostDensity[idx] = rho;
                    m_hostCoherence[idx] = coh;
                    m_hostFearWeight[idx] = fearW;
                    m_hostVisual[idx] = rho;
                }
            }

            if (!m_densityA.CopyFromHost(m_hostDensity, m_stream) ||
                !m_densityB.CopyFromHost(m_hostDensity, m_stream) ||
                !m_coherenceA.CopyFromHost(m_hostCoherence, m_stream) ||
                !m_coherenceB.CopyFromHost(m_hostCoherence, m_stream) ||
                !m_fearWeight.CopyFromHost(m_hostFearWeight, m_stream) ||
                !m_electronMembrane.ZeroFill(m_stream) ||
                !m_visualScalar.CopyFromHost(m_hostVisual, m_stream) ||
                !LaunchCountCoherentGridKernel() ||
                !Synchronize()) {
                Shutdown();
                return false;
            }
        }

        m_initialized = true;
        spdlog::info(
            "CollierField2DSolver initialized [mode={}, grid={}x{}, halfExtent={:.2f}].",
            m_collierParams.fieldMode, m_width, m_height, m_gridConfig.domainHalfExtent
        );
        return true;
    }

    void CollierField2DSolver::Shutdown() noexcept {
        if (m_initialized && m_context != nullptr && m_context->IsInitialized()) {
            (void)Synchronize();
        }
        m_densityA.Release();
        m_densityB.Release();
        m_coherenceA.Release();
        m_coherenceB.Release();
        m_fearWeight.Release();
        m_electronMembrane.Release();
        m_visualScalar.Release();
        m_coherentCellCount.Release();
        m_context = nullptr;
        m_stream = nullptr;
        m_initialized = false;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
    }

    bool CollierField2DSolver::LaunchCountCoherentGridKernel() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }
        if (!m_coherentCellCount.ZeroFill(m_stream)) {
            return false;
        }
        const int blockSize = m_context->GetRecommendedBlockSize();
        const unsigned int gridSize = compute::ComputeGridSize1D(m_cellCount, blockSize);
        if (gridSize == 0U) {
            return true;
        }
        CountCoherentGridCellsKernel<<<gridSize, blockSize, 0, m_stream>>>(
            m_coherenceA.Data(),
            m_cellCount,
            m_collierParams.intentCoherenceThreshold,
            m_coherentCellCount.Data()
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool CollierField2DSolver::LaunchHollowGravityGridKernel() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }
        const dim3 block(16U, 16U);
        const dim3 grid(
            (m_width + block.x - 1U) / block.x,
            (m_height + block.y - 1U) / block.y
        );
        const double outerR = m_collierParams.hollowOuterRadiusMiles;
        const double nullD = m_collierParams.hollowShellNullDepthMiles;
        const double diam = (m_collierParams.bodyDiameterMiles > 0.0)
            ? m_collierParams.bodyDiameterMiles
            : (2.0 * outerR);
        // Scale grid half-extent cleanly in miles (if scene halfExtent <= 50, treat as normalized
        // multiples of outerRadiusMiles; otherwise interpret directly as miles!).
        const double halfExtentMiles = (m_gridConfig.domainHalfExtent <= 50.0)
            ? (m_gridConfig.domainHalfExtent * outerR)
            : m_gridConfig.domainHalfExtent;

        EvaluateCollierHollowGravity2DKernel<<<grid, block, 0, m_stream>>>(
            m_visualScalar.Data(),
            m_densityA.Data(),         // Stores signed g_Collier(x,y) / g_surf
            m_electronMembrane.Data(), // Stores interior isotropic luminosity L_int(d)
            m_width,
            m_height,
            halfExtentMiles,
            outerR,
            nullD,
            diam
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool CollierField2DSolver::LaunchPhaseGridStepKernel(double dt) {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }
        if (!LaunchCountCoherentGridKernel()) {
            return false;
        }

        const dim3 block(16U, 16U);
        const dim3 grid(
            (m_width + block.x - 1U) / block.x,
            (m_height + block.y - 1U) / block.y
        );

        StepCollier12DPhaseGridKernel<<<grid, block, 0, m_stream>>>(
            m_densityA.Data(),
            m_densityB.Data(),
            m_coherenceA.Data(),
            m_coherenceB.Data(),
            m_fearWeight.Data(),
            m_electronMembrane.Data(),
            m_visualScalar.Data(),
            m_coherentCellCount.Data(),
            m_width,
            m_height,
            m_gridConfig.domainHalfExtent,
            dt,
            m_simulationTime,
            m_collierParams.blackHoleEmanationStrength,
            m_collierParams.collectiveIntentThreshold,
            m_collierParams.coherenceGrowthRate,
            m_collierParams.fearWeightCoupling,
            m_collierParams.membraneIntentBarrier,
            m_collierParams.membraneAutocatalyticFeedback
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        std::swap(m_densityA, m_densityB);
        std::swap(m_coherenceA, m_coherenceB);
        return true;
    }

    bool CollierField2DSolver::Step(double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }

        if (m_isHollowGravityMode) {
            ++m_stepCount;
            m_simulationTime += dt;
            m_globalProperTime += dt;
            return LaunchHollowGravityGridKernel();
        }

        if (!LaunchPhaseGridStepKernel(dt)) {
            return false;
        }

        // Advance the lattice's global 3D temporal manifold synchronously when coherent fraction
        // is tracked on host during diagnostics or via smooth collective drift.
        ++m_stepCount;
        m_simulationTime += dt;

        // Read coherent count asynchronously only when needed; for fast step-by-step global
        // temporal tracking, download the 4-byte counter and rotate m_globalTemporalVel if >= 10%.
        unsigned int hostCoherent = 0U;
        if (m_coherentCellCount.CopyToHost(&hostCoherent, 1U, m_stream) && Synchronize()) {
            const double fCoh = (m_cellCount > 0U)
                ? (static_cast<double>(hostCoherent) / static_cast<double>(m_cellCount))
                : 0.0;
            if (fCoh >= m_collierParams.collectiveIntentThreshold &&
                m_collierParams.phaseLockAngularRate > 0.0) {
                const double rotAngle = m_collierParams.phaseLockAngularRate *
                                        (1.0 + fCoh - m_collierParams.collectiveIntentThreshold) *
                                        std::abs(dt);
                RotateCollierTemporalVelocityTowardStream(
                    m_globalTemporalVel[0],
                    m_globalTemporalVel[1],
                    m_globalTemporalVel[2],
                    m_targetStreamAxis[0],
                    m_targetStreamAxis[1],
                    m_targetStreamAxis[2],
                    rotAngle
                );
            }
        }
        const double dt1 = m_globalTemporalVel[0] * dt;
        const double dt2 = m_globalTemporalVel[1] * dt;
        const double dt3 = m_globalTemporalVel[2] * dt;
        m_globalTemporalPos[0] += dt1;
        m_globalTemporalPos[1] += dt2;
        m_globalTemporalPos[2] += dt3;
        m_globalProperTime += ComputeCollierProperTimeIncrement(
            dt1, dt2, dt3,
            m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2]
        );
        return true;
    }

    bool CollierField2DSolver::StepMultiple(std::uint64_t stepCount, double dt) {
        for (std::uint64_t s = 0ULL; s < stepCount; ++s) {
            if (!Step(dt)) {
                return false;
            }
        }
        return Synchronize();
    }

    bool CollierField2DSolver::Synchronize() const noexcept {
        return (m_context != nullptr && m_context->IsInitialized()) &&
               m_context->SynchronizeStream(m_streamIndex);
    }

    bool CollierField2DSolver::SyncToHost(std::vector<scene::BodyEntity>& outBodies) {
        outBodies = m_stationaryAnchors;
        return m_initialized;
    }

    bool CollierField2DSolver::DownloadFieldBuffers() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_visualScalar.CopyToHost(m_hostVisual, m_stream) ||
            !m_densityA.CopyToHost(m_hostDensity, m_stream) ||
            !m_coherenceA.CopyToHost(m_hostCoherence, m_stream) ||
            !m_fearWeight.CopyToHost(m_hostFearWeight, m_stream) ||
            !m_electronMembrane.CopyToHost(m_hostElectronMembrane, m_stream)) {
            return false;
        }
        return Synchronize();
    }

    bool CollierField2DSolver::FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) {
        if (!DownloadFieldBuffers()) {
            return false;
        }

        double minV = m_hostVisual.empty() ? 0.0 : m_hostVisual[0];
        double maxV = minV;
        double sumSq = 0.0;
        double peakAbs = 0.0;
        for (double v : m_hostVisual) {
            minV = std::min(minV, v);
            maxV = std::max(maxV, v);
            sumSq += (v * v);
            peakAbs = std::max(peakAbs, std::abs(v));
        }

        // Sample probe at mid-radius (halfway between center portal and outer boundary).
        const std::uint32_t probeX = m_width / 2U + m_width / 6U;
        const std::uint32_t probeY = m_height / 2U;
        const std::size_t probeIdx = static_cast<std::size_t>(probeY) * m_width + probeX;
        const double probeVal = (probeIdx < m_hostVisual.size()) ? m_hostVisual[probeIdx] : 0.0;

        outSnapshot = FieldGrid2DSnapshot{};
        outSnapshot.width = m_width;
        outSnapshot.height = m_height;
        outSnapshot.domainHalfExtent = m_gridConfig.domainHalfExtent;
        outSnapshot.scalarField = m_hostVisual;
        outSnapshot.minVal = minV;
        outSnapshot.maxVal = maxV;
        outSnapshot.l2Norm = (m_cellCount > 0U) ? std::sqrt(sumSq / static_cast<double>(m_cellCount)) : 0.0;
        outSnapshot.peakAbsVal = peakAbs;
        outSnapshot.probeSampleValue = probeVal;
        outSnapshot.fieldLabel = m_isHollowGravityMode
            ? "Collier 1 THz Hollow-Planet Gravity |g(x,y) / g_surf|"
            : "Collier 12D Aquamarine Density Field rho(x,y) [1..12D]";
        return true;
    }

    bool CollierField2DSolver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        FieldGrid2DSnapshot snap{};
        if (!FetchFieldGrid2DSnapshot(snap)) {
            return false;
        }

        const double cellArea = m_dx * m_dx;
        const double invN = (m_cellCount > 0U) ? (1.0 / static_cast<double>(m_cellCount)) : 0.0;

        double fieldEnergy = 0.0;
        double sumDensity = 0.0;
        double sumFearWeight = 0.0;
        double sumElectron = 0.0;
        double sumCEff = 0.0;
        std::size_t coherentCells = 0U;

        for (std::size_t i = 0U; i < m_cellCount; ++i) {
            const double v = m_hostVisual[i];
            fieldEnergy += 0.5 * (v * v) * cellArea;
            if (!m_isHollowGravityMode) {
                sumDensity += m_hostDensity[i];
                sumFearWeight += m_hostFearWeight[i];
                sumElectron += m_hostElectronMembrane[i];
                sumCEff += ComputeCollierEffectiveLightSpeed(
                    m_refLightSpeed,
                    m_collierParams.cScalingAlpha,
                    m_hostDensity[i],
                    m_hostCoherence[i]
                );
                if (m_hostCoherence[i] >= m_collierParams.intentCoherenceThreshold) {
                    ++coherentCells;
                }
            }
        }

        const double meanDensity = m_isHollowGravityMode
            ? m_collierParams.observerDensity
            : (sumDensity * invN);
        const double fCoh = m_isHollowGravityMode ? 0.0 : (static_cast<double>(coherentCells) * invN);
        const bool thresholdActive = !m_isHollowGravityMode &&
                                     (fCoh >= m_collierParams.collectiveIntentThreshold);
        const double driftNorm = ComputeCollierTemporalDriftNorm(
            m_globalTemporalPos[0], m_globalTemporalPos[1], m_globalTemporalPos[2],
            m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2]
        );
        const double diam = (m_collierParams.bodyDiameterMiles > 0.0)
            ? m_collierParams.bodyDiameterMiles
            : (2.0 * m_collierParams.hollowOuterRadiusMiles);

        outDiagnostics = SolverDiagnostics{};
        outDiagnostics.modelId = scene::ModelId::ThinkerCollier;
        outDiagnostics.domain = scene::SimulationDomain::FieldGrid2D;
        outDiagnostics.stepCount = m_stepCount;
        outDiagnostics.simulationTime = m_simulationTime;
        outDiagnostics.totalEnergy = fieldEnergy;
        outDiagnostics.fieldEnergy = fieldEnergy;
        outDiagnostics.fieldL2Norm = snap.l2Norm;
        outDiagnostics.fieldPeakValue = snap.peakAbsVal;
        outDiagnostics.fieldProbeValue = snap.probeSampleValue;
        outDiagnostics.effectiveCflNumber = m_isHollowGravityMode ? 0.0 : 0.08;

        outDiagnostics.hasUnifiedTelemetry = true;
        outDiagnostics.meanLocalProperTime = m_globalProperTime;
        outDiagnostics.meanLocalTimeRate = ComputeCollierProperTimeIncrement(
            m_globalTemporalVel[0], m_globalTemporalVel[1], m_globalTemporalVel[2],
            m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2]
        );

        outDiagnostics.hasCollierTelemetry = true;
        outDiagnostics.collierMeanDensity = meanDensity;
        outDiagnostics.collierCoherentFraction = fCoh;
        outDiagnostics.collierCollectiveThresholdActive = thresholdActive;
        outDiagnostics.collierActiveColorBandCount = ComputeCollierColorBandCount(meanDensity);
        outDiagnostics.collierTemporalDriftNorm = driftNorm;
        outDiagnostics.collierMeanEffectiveLightSpeed = m_isHollowGravityMode
            ? m_refLightSpeed
            : (sumCEff * invN);
        outDiagnostics.collierMeanFearWeight = m_isHollowGravityMode ? 0.0 : (sumFearWeight * invN);
        outDiagnostics.collierMeanMembraneElectrons = m_isHollowGravityMode ? 0.0 : (sumElectron * invN);
        outDiagnostics.collierGravityGateActive = (ComputeCollierGravityBodyGate(diam) > 0.0);

        outDiagnostics.solverSummary = m_solverName;
        return true;
    }

} // namespace umgebung::models::thinkers
