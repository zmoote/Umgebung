/**
 * @file AlcubierreGRSolver.cu
 * @brief FP64 CUDA implementation of `umgebung::models::mainstream::AlcubierreGRSolver`
 *        evaluating Miguel Alcubierre's exact 3+1 ADM warp-drive metric
 *        (*Class. Quantum Grav.* 11 (1994) L73–L77) across a 2D equatorial
 *        spatial slice (`SimulationDomain::FieldGrid2D`).
 *
 * @details
 * Evaluates in IEEE-754 double precision across an $N_x \times N_y$ Cartesian
 * grid spanning $[-L, +L] \times [-L, +L]$ meters:
 *   - Alcubierre shaping function $f(r_s)$ (Eq. 8) and analytical radial derivative $df/dr_s$,
 *   - 3+1 ADM time-time metric component $g_{00}(x,y) = -(1 - \beta_s^2 f(r_s)^2)$ with
 *     unit lapse $\alpha \equiv 1$ (implying identically zero Eulerian proper acceleration
 *     $a_{\text{adm}} = c^2 |\nabla \ln \alpha| \equiv 0$),
 *   - Metric distortion observable $|1 + g_{00}(x,y)| = \beta_s^2 f(r_s)^2$ on the exact
 *     same dimensionless scale as `Thinker::TitorC204` for apples-to-apples GPU A/B
 *     residual heatmaps,
 *   - York extrinsic curvature volume expansion scalar $\theta(x,y)$ (Eq. 12),
 *   - Eulerian energy density $\rho_E(x,y) = T_{\mu\nu} n^\mu n^\nu \le 0$ (Eq. 19)
 *     quantifying Weak Energy Condition (WEC) violation in the bubble wall.
 */

#include "umgebung/models/mainstream/AlcubierreGRSolver.hpp"
#include "umgebung/compute/CudaUtils.hpp"

#include <algorithm>
#include <cmath>

#include <spdlog/spdlog.h>

namespace umgebung::models::mainstream {

    namespace {

        /**
         * @struct AlcubierreKernelParams
         * @brief Flat POD parameter block passed by value in CUDA constant memory
         *        to `ComputeAlcubierreMetricGrid2DKernel`.
         */
        struct AlcubierreKernelParams {
            std::uint32_t width;
            std::uint32_t height;
            double halfExtent;
            double bubbleCenterX;
            double bubbleRadiusR;
            double wallSteepnessSigma;
            double warpVelocityBeta;
        };

        /**
         * @brief FP64 CUDA kernel evaluating Miguel Alcubierre's (1994) 3+1 ADM
         *        warp-drive metric across every cell $(i_x, i_y)$ of the 2D equatorial
         *        slice $z = 0$ spanning $[-L, +L] \times [-L, +L]$ meters.
         *
         * @details
         * Thread layout: 2D blocks of `16 x 16 = 256` threads with coalesced row-major
         * writes (`idx = iy * width + ix`).
         *
         * @param visualDistortion Output $|1 + g_{00}(x,y)| = \beta_s^2 f(r_s)^2$ for heatmap & A/B comparison.
         * @param g00Out Output signed ADM metric component $g_{00}(x,y) = -(1 - \beta_s^2 f(r_s)^2)$.
         * @param yorkExpansionOut Output York expansion scalar $\theta(x,y)$ ($\text{m}^{-1}$, Eq. 12).
         * @param energyDensityOut Output Eulerian energy density $\rho_E(x,y) \le 0$ ($\text{J/m}^3$, Eq. 19).
         * @param kp Constant-memory bubble configuration block.
         */
        __global__ void ComputeAlcubierreMetricGrid2DKernel(
            double* __restrict__ visualDistortion,
            double* __restrict__ g00Out,
            double* __restrict__ yorkExpansionOut,
            double* __restrict__ energyDensityOut,
            AlcubierreKernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= kp.width || iy >= kp.height) {
                return;
            }

            const double dxCell = (2.0 * kp.halfExtent) / static_cast<double>(kp.width - 1U);
            const double dyCell = (2.0 * kp.halfExtent) / static_cast<double>(kp.height - 1U);
            const double x = -kp.halfExtent + static_cast<double>(ix) * dxCell;
            const double y = -kp.halfExtent + static_cast<double>(iy) * dyCell;

            const double relX = x - kp.bubbleCenterX;
            const double rs = sqrt((relX * relX) + (y * y));

            const double fVal = ComputeAlcubierreShapingFunction(rs, kp.bubbleRadiusR, kp.wallSteepnessSigma);
            const double dfDr = ComputeAlcubierreShapingDerivative(rs, kp.bubbleRadiusR, kp.wallSteepnessSigma);
            const double g00 = ComputeAlcubierreMetricG00(fVal, kp.warpVelocityBeta);
            const double theta = ComputeAlcubierreYorkExpansion(relX, rs, dfDr, kp.warpVelocityBeta);
            const double rhoE = ComputeAlcubierreEnergyDensitySI(y, rs, dfDr, kp.warpVelocityBeta);

            const std::size_t idx = static_cast<std::size_t>(iy) * kp.width + ix;
            visualDistortion[idx] = fabs(1.0 + g00);
            g00Out[idx] = g00;
            yorkExpansionOut[idx] = theta;
            energyDensityOut[idx] = rhoE;
        }

    } // anonymous namespace

    AlcubierreGRSolver::~AlcubierreGRSolver() {
        Shutdown();
    }

    double AlcubierreGRSolver::ComputeActiveBubbleCenterX() const noexcept {
        if (!m_params.propagateBubble) {
            return m_params.centerOffsetXM;
        }
        // Optional periodic kinematic sweep across the 2D window when propagation is enabled.
        const double span = 2.0 * m_gridConfig.domainHalfExtent;
        if (span <= 0.0) {
            return m_params.centerOffsetXM;
        }
        const double raw = m_params.centerOffsetXM + (m_params.warpVelocityBeta * m_simulationTime);
        const double wrapped = std::fmod(raw + m_gridConfig.domainHalfExtent, span);
        return ((wrapped < 0.0) ? (wrapped + span) : wrapped) - m_gridConfig.domainHalfExtent;
    }

    bool AlcubierreGRSolver::Initialize(
        compute::CUDAContext& context,
        const scene::UniverseScene& scene
    ) {
        Shutdown();

        std::string err;
        if (!context.IsInitialized() || !scene.Validate(err)) {
            spdlog::error("AlcubierreGRSolver::Initialize failed: {}", err);
            return false;
        }

        m_context = &context;
        m_stream = context.GetStream(m_streamIndex);
        m_gridConfig = scene.physicsProfile.fieldGrid2D;
        m_params = scene.physicsProfile.alcubierreGR;
        m_integrator = scene.physicsProfile.integrator;
        m_stationaryAnchors = scene.bodies;

        m_width = std::max(16U, m_gridConfig.gridWidth);
        m_height = std::max(16U, m_gridConfig.gridHeight);
        m_cellCount = static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height);
        m_dx = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_width - 1U);

        // Auto-fit bubble radius to 40% of domain half-extent when `bubbleRadiusR <= 0`
        // (e.g., 6.0 m on the 15.0 m C204 grid, cleanly matching the 6 m C204 width/height).
        m_resolvedBubbleRadiusR = (m_params.bubbleRadiusR > 0.0)
            ? m_params.bubbleRadiusR
            : (0.4 * m_gridConfig.domainHalfExtent);
        m_resolvedWallSigma = (m_params.wallSteepnessSigma > 0.0)
            ? m_params.wallSteepnessSigma
            : (4.0 / std::max(1.0e-6, m_resolvedBubbleRadiusR));

        if (!m_visualDistortion.Allocate(context, m_cellCount) ||
            !m_g00Grid.Allocate(context, m_cellCount) ||
            !m_yorkExpansionGrid.Allocate(context, m_cellCount) ||
            !m_energyDensityGrid.Allocate(context, m_cellCount)) {
            spdlog::error("AlcubierreGRSolver: Failed allocating FP64 2D ADM metric GPU buffers.");
            Shutdown();
            return false;
        }

        m_hostVisual.assign(m_cellCount, 0.0);
        m_hostG00.assign(m_cellCount, -1.0);
        m_hostYorkExpansion.assign(m_cellCount, 0.0);
        m_hostEnergyDensity.assign(m_cellCount, 0.0);

        m_stepCount = 0ULL;
        m_simulationTime = 0.0;

        if (!LaunchMetricGridKernel() || !Synchronize()) {
            Shutdown();
            return false;
        }

        m_initialized = true;
        spdlog::info(
            "AlcubierreGRSolver initialized [grid={}x{}, L={:.1f}m, R={:.2f}m, sigma={:.3f} m^-1, beta_s={:.3f}].",
            m_width, m_height, m_gridConfig.domainHalfExtent,
            m_resolvedBubbleRadiusR, m_resolvedWallSigma, m_params.warpVelocityBeta
        );
        return true;
    }

    void AlcubierreGRSolver::Shutdown() noexcept {
        if (m_initialized && m_context != nullptr && m_context->IsInitialized()) {
            (void)Synchronize();
        }
        m_visualDistortion.Release();
        m_g00Grid.Release();
        m_yorkExpansionGrid.Release();
        m_energyDensityGrid.Release();
        m_context = nullptr;
        m_stream = nullptr;
        m_initialized = false;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
    }

    bool AlcubierreGRSolver::LaunchMetricGridKernel() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }

        const AlcubierreKernelParams kp{
            m_width,
            m_height,
            m_gridConfig.domainHalfExtent,
            ComputeActiveBubbleCenterX(),
            m_resolvedBubbleRadiusR,
            m_resolvedWallSigma,
            m_params.warpVelocityBeta
        };

        const dim3 block(16U, 16U);
        const dim3 grid(
            (m_width + block.x - 1U) / block.x,
            (m_height + block.y - 1U) / block.y
        );

        ComputeAlcubierreMetricGrid2DKernel<<<grid, block, 0, m_stream>>>(
            m_visualDistortion.Data(),
            m_g00Grid.Data(),
            m_yorkExpansionGrid.Data(),
            m_energyDensityGrid.Data(),
            kp
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool AlcubierreGRSolver::Step(double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }

        ++m_stepCount;
        m_simulationTime += dt;
        return LaunchMetricGridKernel();
    }

    bool AlcubierreGRSolver::StepMultiple(std::uint64_t stepCount, double dt) {
        for (std::uint64_t s = 0ULL; s < stepCount; ++s) {
            if (!Step(dt)) {
                return false;
            }
        }
        return Synchronize();
    }

    bool AlcubierreGRSolver::Synchronize() const noexcept {
        return (m_context != nullptr && m_context->IsInitialized()) &&
               m_context->SynchronizeStream(m_streamIndex);
    }

    bool AlcubierreGRSolver::SyncToHost(std::vector<scene::BodyEntity>& outBodies) {
        outBodies = m_stationaryAnchors;
        return m_initialized;
    }

    bool AlcubierreGRSolver::DownloadGridBuffers() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_visualDistortion.CopyToHost(m_hostVisual, m_stream) ||
            !m_g00Grid.CopyToHost(m_hostG00, m_stream) ||
            !m_yorkExpansionGrid.CopyToHost(m_hostYorkExpansion, m_stream) ||
            !m_energyDensityGrid.CopyToHost(m_hostEnergyDensity, m_stream)) {
            return false;
        }
        return Synchronize();
    }

    bool AlcubierreGRSolver::FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) {
        if (!DownloadGridBuffers()) {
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

        // Exact bubble center g_00(x_s, 0) = -(1 - beta_s^2) since f(0) = 1.
        const double centerG00 = ComputeAlcubierreMetricG00(1.0, m_params.warpVelocityBeta);

        outSnapshot = FieldGrid2DSnapshot{};
        outSnapshot.width = m_width;
        outSnapshot.height = m_height;
        outSnapshot.domainHalfExtent = m_gridConfig.domainHalfExtent;
        outSnapshot.scalarField = m_hostVisual;
        outSnapshot.minVal = minV;
        outSnapshot.maxVal = maxV;
        outSnapshot.l2Norm = (m_cellCount > 0U) ? std::sqrt(sumSq / static_cast<double>(m_cellCount)) : 0.0;
        outSnapshot.peakAbsVal = peakAbs;
        outSnapshot.probeSampleValue = centerG00;
        outSnapshot.fieldLabel = "Alcubierre GR Metric Distortion |1 + g_00(x,y)|";
        return true;
    }

    bool AlcubierreGRSolver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        FieldGrid2DSnapshot snap{};
        if (!FetchFieldGrid2DSnapshot(snap)) {
            return false;
        }

        double fieldEnergy = 0.0;
        double maxAbsYork = 0.0;
        double minEnergyDensity = 0.0;
        const double cellArea = m_dx * m_dx;

        for (std::size_t i = 0U; i < m_cellCount; ++i) {
            const double d = m_hostVisual[i];
            fieldEnergy += 0.5 * (d * d) * cellArea;
            maxAbsYork = std::max(maxAbsYork, std::abs(m_hostYorkExpansion[i]));
            minEnergyDensity = std::min(minEnergyDensity, m_hostEnergyDensity[i]);
        }

        const double centerG00 = ComputeAlcubierreMetricG00(1.0, m_params.warpVelocityBeta);

        outDiagnostics = SolverDiagnostics{};
        outDiagnostics.modelId = scene::ModelId::MainstreamAlcubierreGR;
        outDiagnostics.domain = scene::SimulationDomain::FieldGrid2D;
        outDiagnostics.stepCount = m_stepCount;
        outDiagnostics.simulationTime = m_simulationTime;
        outDiagnostics.totalEnergy = fieldEnergy;
        outDiagnostics.fieldEnergy = fieldEnergy;
        outDiagnostics.fieldL2Norm = snap.l2Norm;
        outDiagnostics.fieldPeakValue = snap.peakAbsVal;
        outDiagnostics.fieldProbeValue = centerG00;
        outDiagnostics.effectiveCflNumber = 0.0; // Exact analytical 3+1 ADM slice (unconditionally stable).

        outDiagnostics.hasUnifiedTelemetry = false;
        outDiagnostics.hasC204Telemetry = false;
        outDiagnostics.hasAlcubierreTelemetry = true;
        outDiagnostics.alcubierreCenterG00 = centerG00;
        outDiagnostics.alcubierreMaxYorkExpansion = maxAbsYork;
        outDiagnostics.alcubierreMinEnergyDensitySI = minEnergyDensity;
        // Identically zero because Alcubierre's metric fixes lapse alpha(x,y,t) == 1 everywhere!
        outDiagnostics.alcubierreAdmProperAccelG = 0.0;

        outDiagnostics.solverSummary = GetSolverName();
        return true;
    }

} // namespace umgebung::models::mainstream
