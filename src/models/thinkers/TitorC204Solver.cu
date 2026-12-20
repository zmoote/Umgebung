/**
 * @file TitorC204Solver.cu
 * @brief Lean FP64 CUDA implementation of `umgebung::models::thinkers::TitorC204Solver`
 *        for the **GE Army Model C204 Gravity Distortion Time Displacement Unit**
 *        (`SimulationDomain::FieldGrid2D`).
 *
 * @details
 * Executes a two-pass IEEE-754 double-precision CUDA pipeline across the 2D
 * equatorial spatial slice ($z = 0$, spanning $[-L, +L] \times [-L, +L]$ meters):
 *   1. **Pass 1 (`ComputeTitorC204MetricGrid2DKernel`):**
 *      Evaluates the calibrated 3+1 ADM Effective Phenomenological Metric
 *      $g_{\mu\nu}^{\text{eff}}(t, x, y, 0)$ cell-by-cell (`EvaluateC204EffectiveMetricPoint`),
 *      writing distortion $|1 + g_{00}^{\text{eff}}|$, signed $g_{00}^{\text{eff}}$,
 *      ADM lapse $\alpha(x, y, t)$, calibrated phenomenological cabin acceleration
 *      $a_{\text{cabin}}(x, y, t)/g_0$, and horizon zone classification (`-1 / 0 / +1 / +2`).
 *   2. **Pass 2 (`ComputeTitorC204AdmLapseGradientKernel`):**
 *      Applies 2D finite differences to $\ln|\alpha(x, y, t)|$ on the GPU
 *      (2nd-order central differences in the interior, 1st-order one-sided differences
 *      along boundaries) to derive the exact 3+1 ADM Eulerian proper acceleration
 *      $a_{\text{adm}}(x, y, t) = c^2 |\nabla \ln |\alpha(x, y, t)||$ in Earth G's.
 *      Both $a_{\text{adm}}$ and the verbatim-lore phenomenological cabin pull
 *      ($1.5\text{--}2.0\,g_0$ at $r = 1.8\,\text{m}$) — along with their residual
 *      and dimensionless ratio — are reported in `SolverDiagnostics` for strict
 *      epistemological transparency.
 *
 * All discrete flight-computer state transitions, triple-computer Borda voting,
 * cabin O2 depletion, hull temperature, and UV/blackout optical timers are
 * cleanly delegated to `TitorC204FlightController`.
 */

#include "umgebung/models/thinkers/TitorC204Solver.hpp"
#include "umgebung/compute/CudaUtils.hpp"

#include <algorithm>
#include <cmath>

#include <spdlog/spdlog.h>

namespace umgebung::models::thinkers {

    namespace {

        /**
         * @struct C204KernelParams
         * @brief Flat POD parameter block passed by value in CUDA constant memory
         *        to `ComputeTitorC204MetricGrid2DKernel` for zero-overhead GPU evaluation.
         */
        struct C204KernelParams {
            std::uint32_t width;
            std::uint32_t height;
            double halfExtent;
            double simTime;
            double powerFraction;
            double rampFraction;
            double offsetXM;
            double semiAxisA;
            double semiAxisB;
            double semiAxisC;
            double singularitySpacingM;
            double cabinProbeDistM;
            double tiplerWavelengthM;
            double dampingScaleM;
            double wallSteepness;
            double xrayVentConeDeg;
            double tiplerAR;
            bool isForwardTravel;
            double vglPulseEnvelope;
        };

        /**
         * @brief Pass 1 FP64 CUDA kernel evaluating the C204 **Effective Phenomenological
         *        3+1 ADM Metric** across every cell $(i_x, i_y)$ of the 2D equatorial
         *        slice $z = 0$ spanning $[-L, +L] \times [-L, +L]$ meters.
         *
         * @details
         * Each GPU thread maps one grid cell $(i_x, i_y)$ to physical Cartesian
         * coordinates $(x, y, 0)$ relative to the dual-singularity center and
         * evaluates `EvaluateC204EffectiveMetricPoint(...)` in IEEE-754 double precision:
         *   - `visualDistortion[idx]` receives $|1 + g_{00}^{\text{eff}}(x, y, t)|$,
         *   - `g00Out[idx]` receives the signed ADM metric component $g_{00}^{\text{eff}}$,
         *   - `lapseAlphaOut[idx]` receives the 3+1 ADM lapse $\alpha(x, y, t)$ consumed
         *     by Pass 2 (`ComputeTitorC204AdmLapseGradientKernel`),
         *   - `accelGOut[idx]` receives the calibrated phenomenological cabin acceleration in G's,
         *   - `horizonZoneOut[idx]` receives `-1` (Negative), `0` (Null), `+1` (Positive), or `+2` (Exterior).
         *
         * Thread layout: 2D blocks of `16 x 16 = 256` threads with coalesced row-major
         * global memory writes (`idx = iy * width + ix`).
         */
        __global__ void ComputeTitorC204MetricGrid2DKernel(
            double* __restrict__ visualDistortion,
            double* __restrict__ g00Out,
            double* __restrict__ lapseAlphaOut,
            double* __restrict__ accelGOut,
            int* __restrict__ horizonZoneOut,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= kp.width || iy >= kp.height) {
                return;
            }

            const double dx = (2.0 * kp.halfExtent) / static_cast<double>(kp.width - 1U);
            const double dy = (2.0 * kp.halfExtent) / static_cast<double>(kp.height - 1U);
            const double x = -kp.halfExtent + static_cast<double>(ix) * dx;
            const double y = -kp.halfExtent + static_cast<double>(iy) * dy;

            const C204MetricPointSample sample = EvaluateC204EffectiveMetricPoint(
                x, y, 0.0,
                kp.simTime,
                kp.powerFraction,
                kp.rampFraction,
                kp.offsetXM,
                kp.semiAxisA,
                kp.semiAxisB,
                kp.semiAxisC,
                kp.singularitySpacingM,
                kp.cabinProbeDistM,
                kp.tiplerWavelengthM,
                kp.dampingScaleM,
                kp.wallSteepness,
                kp.xrayVentConeDeg,
                kp.tiplerAR,
                kp.isForwardTravel,
                kp.vglPulseEnvelope
            );

            const std::size_t idx = static_cast<std::size_t>(iy) * kp.width + ix;
            visualDistortion[idx] = sample.distortionMagnitude;
            g00Out[idx] = sample.metricG00;
            lapseAlphaOut[idx] = sample.lapseAlpha;
            accelGOut[idx] = sample.properAccelG;
            horizonZoneOut[idx] = sample.horizonZone;
        }

        /**
         * @brief Pass 2 FP64 CUDA post-pass kernel computing the 2D spatial gradient
         *        $|\nabla \ln |\alpha(x, y, t)||$ via finite differences and the exact
         *        3+1 ADM Eulerian proper acceleration $a_{\text{adm}} = c^2 |\nabla \ln |\alpha||$.
         *
         * @details
         * Uses 2nd-order central differences across all interior cells
         * ($0 < i_x < N_x - 1$, $0 < i_y < N_y - 1$):
         *   $$\partial_x \ln|\alpha|_{i,j} = \frac{\ln|\alpha|_{i+1,j} - \ln|\alpha|_{i-1,j}}{2\,\Delta x}, \qquad
         *     \partial_y \ln|\alpha|_{i,j} = \frac{\ln|\alpha|_{i,j+1} - \ln|\alpha|_{i,j-1}}{2\,\Delta y}$$
         * and 1st-order one-sided differences along domain borders. Evaluates
         * $\ln(\max(|\alpha|, \epsilon_\alpha))$ via `ComputeSafeLogAbsLapse` to
         * remain strictly finite in IEEE-754 FP64 everywhere on the slice.
         *
         * Enqueued on the same CUDA stream directly after Pass 1, guaranteeing
         * hardware-ordered visibility of `lapseAlpha` with zero host synchronization.
         *
         * @param lapseAlpha Read-only FP64 device grid of 3+1 ADM lapse $\alpha(x, y, t)$.
         * @param admGradLnAlphaXOut Output FP64 grid of signed $\partial_x \ln |\alpha|$ in $\text{m}^{-1}$.
         * @param admGradLnAlphaYOut Output FP64 grid of signed $\partial_y \ln |\alpha|$ in $\text{m}^{-1}$.
         * @param admAccelGOut Output FP64 grid of $a_{\text{adm}} / g_0$ in Earth G's.
         * @param width Grid width $N_x$.
         * @param height Grid height $N_y$.
         * @param dx Physical X cell spacing $\Delta x$ (m).
         * @param dy Physical Y cell spacing $\Delta y$ (m).
         */
        __global__ void ComputeTitorC204AdmLapseGradientKernel(
            const double* __restrict__ lapseAlpha,
            double* __restrict__ admGradLnAlphaXOut,
            double* __restrict__ admGradLnAlphaYOut,
            double* __restrict__ admAccelGOut,
            std::uint32_t width,
            std::uint32_t height,
            double dx,
            double dy
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= width || iy >= height) {
                return;
            }

            const std::size_t w = static_cast<std::size_t>(width);
            const std::size_t idx = static_cast<std::size_t>(iy) * w + ix;

            // Compute d(ln|alpha|)/dx using 2nd-order central differences in the interior
            // and 1st-order one-sided differences at x-boundaries.
            double dLnAlphaDx = 0.0;
            if (ix > 0U && ix + 1U < width) {
                const double lnRight = ComputeSafeLogAbsLapse(lapseAlpha[idx + 1U]);
                const double lnLeft = ComputeSafeLogAbsLapse(lapseAlpha[idx - 1U]);
                dLnAlphaDx = (lnRight - lnLeft) / (2.0 * dx);
            } else if (ix == 0U && width > 1U) {
                const double lnRight = ComputeSafeLogAbsLapse(lapseAlpha[idx + 1U]);
                const double lnHere = ComputeSafeLogAbsLapse(lapseAlpha[idx]);
                dLnAlphaDx = (lnRight - lnHere) / dx;
            } else if (width > 1U) {
                const double lnHere = ComputeSafeLogAbsLapse(lapseAlpha[idx]);
                const double lnLeft = ComputeSafeLogAbsLapse(lapseAlpha[idx - 1U]);
                dLnAlphaDx = (lnHere - lnLeft) / dx;
            }

            // Compute d(ln|alpha|)/dy using 2nd-order central differences in the interior
            // and 1st-order one-sided differences at y-boundaries.
            double dLnAlphaDy = 0.0;
            if (iy > 0U && iy + 1U < height) {
                const double lnUp = ComputeSafeLogAbsLapse(lapseAlpha[idx + w]);
                const double lnDown = ComputeSafeLogAbsLapse(lapseAlpha[idx - w]);
                dLnAlphaDy = (lnUp - lnDown) / (2.0 * dy);
            } else if (iy == 0U && height > 1U) {
                const double lnUp = ComputeSafeLogAbsLapse(lapseAlpha[idx + w]);
                const double lnHere = ComputeSafeLogAbsLapse(lapseAlpha[idx]);
                dLnAlphaDy = (lnUp - lnHere) / dy;
            } else if (height > 1U) {
                const double lnHere = ComputeSafeLogAbsLapse(lapseAlpha[idx]);
                const double lnDown = ComputeSafeLogAbsLapse(lapseAlpha[idx - w]);
                dLnAlphaDy = (lnHere - lnDown) / dy;
            }

            const double gradMag = sqrt((dLnAlphaDx * dLnAlphaDx) + (dLnAlphaDy * dLnAlphaDy));
            admGradLnAlphaXOut[idx] = dLnAlphaDx;
            admGradLnAlphaYOut[idx] = dLnAlphaDy;
            admAccelGOut[idx] = ComputeAdmProperAccelFromGradLnAlphaG(gradMag);
        }

    } // anonymous namespace

    TitorC204Solver::TitorC204Solver() = default;

    TitorC204Solver::~TitorC204Solver() {
        Shutdown();
    }

    bool TitorC204Solver::Initialize(
        compute::CUDAContext& context,
        const scene::UniverseScene& scene
    ) {
        Shutdown();

        std::string err;
        if (!context.IsInitialized() || !scene.Validate(err)) {
            spdlog::error("TitorC204Solver::Initialize failed: {}", err);
            return false;
        }

        m_context = &context;
        m_stream = context.GetStream(m_streamIndex);
        m_gridConfig = scene.physicsProfile.fieldGrid2D;
        m_params = scene.physicsProfile.unifiedField.titorC204;
        m_integrator = scene.physicsProfile.integrator;
        m_stationaryAnchors = scene.bodies;

        m_width = std::max(16U, m_gridConfig.gridWidth);
        m_height = std::max(16U, m_gridConfig.gridHeight);
        m_cellCount = static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height);
        m_dx = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_width - 1U);

        // Allocate FP64 GPU buffers for the 2D spatial metric & ADM lapse-gradient slices.
        if (!m_visualDistortion.Allocate(context, m_cellCount) ||
            !m_g00Grid.Allocate(context, m_cellCount) ||
            !m_lapseAlphaGrid.Allocate(context, m_cellCount) ||
            !m_accelGGrid.Allocate(context, m_cellCount) ||
            !m_admGradLnAlphaXGrid.Allocate(context, m_cellCount) ||
            !m_admGradLnAlphaYGrid.Allocate(context, m_cellCount) ||
            !m_admAccelGGrid.Allocate(context, m_cellCount) ||
            !m_horizonZoneGrid.Allocate(context, m_cellCount)) {
            spdlog::error("TitorC204Solver: Failed allocating FP64 2D metric & ADM gradient GPU buffers.");
            Shutdown();
            return false;
        }

        m_hostVisual.assign(m_cellCount, 0.0);
        m_hostG00.assign(m_cellCount, -1.0);
        m_hostLapseAlpha.assign(m_cellCount, 1.0);
        m_hostAccelG.assign(m_cellCount, 0.0);
        m_hostAdmGradLnAlphaX.assign(m_cellCount, 0.0);
        m_hostAdmGradLnAlphaY.assign(m_cellCount, 0.0);
        m_hostAdmAccelG.assign(m_cellCount, 0.0);
        m_hostHorizonZone.assign(m_cellCount, 2);

        m_stepCount = 0ULL;
        m_simulationTime = 0.0;

        // Reset decoupled onboard flight-computer state machine & pre-flight checks.
        m_flightController.Reset(m_params, C204OperationalState::VglBaselineLock);

        if (!LaunchMetricGridKernels() || !Synchronize()) {
            Shutdown();
            return false;
        }

        m_initialized = true;
        spdlog::info(
            "TitorC204Solver initialized [grid={}x{}, L={:.1f}m, power={:.0f}%, Q={:.0f} C, rate={:.2f} yrs/hr, target={:+.1f} yr].",
            m_width, m_height, m_gridConfig.domainHalfExtent,
            std::clamp(m_params.powerLevelPercent, 0.0, 100.0),
            m_flightController.GetEffectiveChargeCoulombs(),
            m_flightController.GetPenetrationRateYrsPerHr(),
            m_params.targetDisplacementYears
        );
        return true;
    }

    void TitorC204Solver::Shutdown() noexcept {
        if (m_initialized && m_context != nullptr && m_context->IsInitialized()) {
            (void)Synchronize();
        }
        m_visualDistortion.Release();
        m_g00Grid.Release();
        m_lapseAlphaGrid.Release();
        m_accelGGrid.Release();
        m_admGradLnAlphaXGrid.Release();
        m_admGradLnAlphaYGrid.Release();
        m_admAccelGGrid.Release();
        m_horizonZoneGrid.Release();
        m_context = nullptr;
        m_stream = nullptr;
        m_initialized = false;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
    }

    bool TitorC204Solver::LaunchMetricGridKernels() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }

        const C204KernelParams kp{
            m_width,
            m_height,
            m_gridConfig.domainHalfExtent,
            m_simulationTime,
            m_flightController.GetPowerFraction(),
            m_flightController.GetRampFraction(),
            m_params.envelopeOffsetXM,
            m_params.envelopeHalfLengthA,
            m_params.envelopeHalfWidthB,
            m_params.envelopeHalfHeightC,
            m_params.singularitySpacingM,
            m_params.cabinProbeDistanceM,
            m_params.tiplerWavelengthM,
            m_params.dampingScaleM,
            m_params.wallSteepnessSigma,
            m_params.xrayVentConeDeg,
            m_params.tiplerCylinderParamAR,
            m_flightController.IsForwardTravel(),
            m_flightController.GetVglPulseEnvelope()
        };

        const dim3 block(16U, 16U);
        const dim3 grid(
            (m_width + block.x - 1U) / block.x,
            (m_height + block.y - 1U) / block.y
        );

        // Pass 1: Evaluate 3+1 ADM Effective Phenomenological Metric & lapse alpha(x, y, t).
        ComputeTitorC204MetricGrid2DKernel<<<grid, block, 0, m_stream>>>(
            m_visualDistortion.Data(),
            m_g00Grid.Data(),
            m_lapseAlphaGrid.Data(),
            m_accelGGrid.Data(),
            m_horizonZoneGrid.Data(),
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 2: Compute 2D finite-difference (d/dx, d/dy) ln|alpha| and a_adm = c^2 |grad ln|alpha||.
        const double dy = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_height - 1U);
        ComputeTitorC204AdmLapseGradientKernel<<<grid, block, 0, m_stream>>>(
            m_lapseAlphaGrid.Data(),
            m_admGradLnAlphaXGrid.Data(),
            m_admGradLnAlphaYGrid.Data(),
            m_admAccelGGrid.Data(),
            m_width,
            m_height,
            m_dx,
            dy
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool TitorC204Solver::Step(double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }

        m_flightController.Step(dt, m_simulationTime);
        ++m_stepCount;
        m_simulationTime += dt;

        return LaunchMetricGridKernels();
    }

    bool TitorC204Solver::StepMultiple(std::uint64_t stepCount, double dt) {
        for (std::uint64_t s = 0ULL; s < stepCount; ++s) {
            if (!Step(dt)) {
                return false;
            }
        }
        return Synchronize();
    }

    bool TitorC204Solver::Synchronize() const noexcept {
        return (m_context != nullptr && m_context->IsInitialized()) &&
               m_context->SynchronizeStream(m_streamIndex);
    }

    bool TitorC204Solver::SyncToHost(std::vector<scene::BodyEntity>& outBodies) {
        outBodies = m_stationaryAnchors;
        return m_initialized;
    }

    bool TitorC204Solver::DownloadGridBuffers() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_visualDistortion.CopyToHost(m_hostVisual, m_stream) ||
            !m_g00Grid.CopyToHost(m_hostG00, m_stream) ||
            !m_lapseAlphaGrid.CopyToHost(m_hostLapseAlpha, m_stream) ||
            !m_accelGGrid.CopyToHost(m_hostAccelG, m_stream) ||
            !m_admGradLnAlphaXGrid.CopyToHost(m_hostAdmGradLnAlphaX, m_stream) ||
            !m_admGradLnAlphaYGrid.CopyToHost(m_hostAdmGradLnAlphaY, m_stream) ||
            !m_admAccelGGrid.CopyToHost(m_hostAdmAccelG, m_stream) ||
            !m_horizonZoneGrid.CopyToHost(m_hostHorizonZone, m_stream)) {
            return false;
        }
        return Synchronize();
    }

    double TitorC204Solver::SampleGridBilinear(
        const std::vector<double>& grid,
        double x,
        double y
    ) const noexcept {
        if (grid.size() < m_cellCount || m_width < 2U || m_height < 2U) {
            return 0.0;
        }

        const double L = m_gridConfig.domainHalfExtent;
        if (L <= 0.0) {
            return 0.0;
        }

        // Map physical coordinates (x, y) in [-L, +L]^2 into continuous grid indices.
        const double fx = std::clamp(
            ((x + L) / (2.0 * L)) * static_cast<double>(m_width - 1U),
            0.0,
            static_cast<double>(m_width - 1U)
        );
        const double fy = std::clamp(
            ((y + L) / (2.0 * L)) * static_cast<double>(m_height - 1U),
            0.0,
            static_cast<double>(m_height - 1U)
        );

        const std::uint32_t x0 = static_cast<std::uint32_t>(std::floor(fx));
        const std::uint32_t y0 = static_cast<std::uint32_t>(std::floor(fy));
        const std::uint32_t x1 = std::min(x0 + 1U, m_width - 1U);
        const std::uint32_t y1 = std::min(y0 + 1U, m_height - 1U);

        const double tx = fx - static_cast<double>(x0);
        const double ty = fy - static_cast<double>(y0);

        const std::size_t w = static_cast<std::size_t>(m_width);
        const double v00 = grid[static_cast<std::size_t>(y0) * w + x0];
        const double v10 = grid[static_cast<std::size_t>(y0) * w + x1];
        const double v01 = grid[static_cast<std::size_t>(y1) * w + x0];
        const double v11 = grid[static_cast<std::size_t>(y1) * w + x1];

        const double v0 = v00 + tx * (v10 - v00);
        const double v1 = v01 + tx * (v11 - v01);
        return v0 + ty * (v1 - v0);
    }

    bool TitorC204Solver::FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) {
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

        // Evaluate exact cabin probe sample at (x = cabinProbeDistanceM, y = 0, z = 0) for live strip-chart.
        const C204MetricPointSample cabinSample = EvaluateC204EffectiveMetricPoint(
            m_params.cabinProbeDistanceM, 0.0, 0.0,
            m_simulationTime,
            m_flightController.GetPowerFraction(),
            m_flightController.GetRampFraction(),
            m_params.envelopeOffsetXM,
            m_params.envelopeHalfLengthA,
            m_params.envelopeHalfWidthB,
            m_params.envelopeHalfHeightC,
            m_params.singularitySpacingM,
            m_params.cabinProbeDistanceM,
            m_params.tiplerWavelengthM,
            m_params.dampingScaleM,
            m_params.wallSteepnessSigma,
            m_params.xrayVentConeDeg,
            m_params.tiplerCylinderParamAR,
            m_flightController.IsForwardTravel(),
            m_flightController.GetVglPulseEnvelope()
        );

        outSnapshot = FieldGrid2DSnapshot{};
        outSnapshot.width = m_width;
        outSnapshot.height = m_height;
        outSnapshot.domainHalfExtent = m_gridConfig.domainHalfExtent;
        outSnapshot.scalarField = m_hostVisual;
        outSnapshot.minVal = minV;
        outSnapshot.maxVal = maxV;
        outSnapshot.l2Norm = (m_cellCount > 0U) ? std::sqrt(sumSq / static_cast<double>(m_cellCount)) : 0.0;
        outSnapshot.peakAbsVal = peakAbs;
        outSnapshot.probeSampleValue = cabinSample.metricG00;
        outSnapshot.fieldLabel = "C204 Effective Metric Distortion |1 + g_00^eff(x,y)|";
        return true;
    }

    bool TitorC204Solver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        FieldGrid2DSnapshot snap{};
        if (!FetchFieldGrid2DSnapshot(snap)) {
            return false;
        }

        // Integrate distortion field energy, track peak GPU ADM acceleration,
        // and classify active horizon cell populations (including discrete 4-neighbor
        // sign crossings of g_00 so the Null Time Event Horizon contour is never missed).
        double fieldEnergy = 0.0;
        double peakAdmAccelG = 0.0;
        std::uint64_t negHorizonCount = 0ULL;
        std::uint64_t nullHorizonCount = 0ULL;
        std::uint64_t posHorizonCount = 0ULL;
        const double cellArea = m_dx * m_dx;

        for (std::uint32_t iy = 0U; iy < m_height; ++iy) {
            for (std::uint32_t ix = 0U; ix < m_width; ++ix) {
                const std::size_t idx = static_cast<std::size_t>(iy) * m_width + ix;
                const double d = m_hostVisual[idx];
                fieldEnergy += 0.5 * (d * d) * cellArea;
                peakAdmAccelG = std::max(peakAdmAccelG, m_hostAdmAccelG[idx]);

                const int zone = m_hostHorizonZone[idx];
                const double gHere = m_hostG00[idx];
                bool crossesZero = false;
                if (zone != 0 && zone != 2) {
                    if (ix + 1U < m_width && (gHere * m_hostG00[idx + 1U] < 0.0)) { crossesZero = true; }
                    if (iy + 1U < m_height && (gHere * m_hostG00[idx + m_width] < 0.0)) { crossesZero = true; }
                }

                if (zone == 0 || crossesZero) {
                    ++nullHorizonCount;
                } else if (zone < 0) {
                    ++negHorizonCount;
                } else if (zone == 1) {
                    ++posHorizonCount;
                }
            }
        }

        // Evaluate exact phenomenological point sample at the pilot cabin (x = cabinProbeDistanceM, y = 0).
        const C204MetricPointSample cabinSample = EvaluateC204EffectiveMetricPoint(
            m_params.cabinProbeDistanceM, 0.0, 0.0,
            m_simulationTime,
            m_flightController.GetPowerFraction(),
            m_flightController.GetRampFraction(),
            m_params.envelopeOffsetXM,
            m_params.envelopeHalfLengthA,
            m_params.envelopeHalfWidthB,
            m_params.envelopeHalfHeightC,
            m_params.singularitySpacingM,
            m_params.cabinProbeDistanceM,
            m_params.tiplerWavelengthM,
            m_params.dampingScaleM,
            m_params.wallSteepnessSigma,
            m_params.xrayVentConeDeg,
            m_params.tiplerCylinderParamAR,
            m_flightController.IsForwardTravel(),
            m_flightController.GetVglPulseEnvelope()
        );

        // Sample the GPU-derived signed 2D finite-difference gradient vector (d/dx, d/dy) ln|alpha|
        // at the exact pilot cabin coordinates (x = cabinProbeDistanceM, y = 0) before taking its
        // Euclidean norm so mirror symmetry across y = 0 is preserved on even-dimensioned grids.
        const double admGradXCabin = SampleGridBilinear(
            m_hostAdmGradLnAlphaX, m_params.cabinProbeDistanceM, 0.0
        );
        const double admGradYCabin = SampleGridBilinear(
            m_hostAdmGradLnAlphaY, m_params.cabinProbeDistanceM, 0.0
        );
        const double admGradLnAlphaCabin = std::hypot(admGradXCabin, admGradYCabin);
        const double admAccelGCabin = ComputeAdmProperAccelFromGradLnAlphaG(admGradLnAlphaCabin);
        const double admCabinResidualG = ComputeAdmCabinAccelDiscrepancyG(
            admAccelGCabin, cabinSample.properAccelG
        );
        const double admCabinRatio = ComputeAdmCabinAccelRatio(
            admAccelGCabin, cabinSample.properAccelG
        );

        outDiagnostics = SolverDiagnostics{};
        outDiagnostics.modelId = scene::ModelId::ThinkerTitorC204;
        outDiagnostics.domain = scene::SimulationDomain::FieldGrid2D;
        outDiagnostics.stepCount = m_stepCount;
        outDiagnostics.simulationTime = m_simulationTime;
        outDiagnostics.totalEnergy = fieldEnergy;
        outDiagnostics.fieldEnergy = fieldEnergy;
        outDiagnostics.fieldL2Norm = snap.l2Norm;
        outDiagnostics.fieldPeakValue = snap.peakAbsVal;
        outDiagnostics.fieldProbeValue = cabinSample.metricG00;
        outDiagnostics.effectiveCflNumber = 0.0; // Analytical/kinematic metric evaluation (unconditionally stable).

        // Populate all flight-computer, Borda/VGL, environmental, and optical fields via decoupled controller.
        m_flightController.PopulateDiagnostics(outDiagnostics);

        // Populate GPU spatial metric, calibrated lore cabin acceleration, and metric-consistent ADM lapse gradient.
        outDiagnostics.c204CabinGForce = cabinSample.properAccelG;
        outDiagnostics.c204MetricG00AtCabin = cabinSample.metricG00;
        outDiagnostics.c204MetricGradG00AtCabin = cabinSample.metricGradientInvM;
        outDiagnostics.c204AdmLapseAtCabin = cabinSample.lapseAlpha;
        outDiagnostics.c204AdmGradLnAlphaAtCabin = admGradLnAlphaCabin;
        outDiagnostics.c204AdmProperAccelG = admAccelGCabin;
        outDiagnostics.c204AdmCabinAccelResidualG = admCabinResidualG;
        outDiagnostics.c204AdmCabinAccelRatio = admCabinRatio;
        outDiagnostics.c204AdmPeakProperAccelG = peakAdmAccelG;

        outDiagnostics.c204NegativeHorizonCells = negHorizonCount;
        outDiagnostics.c204NullHorizonCells = nullHorizonCount;
        outDiagnostics.c204PositiveHorizonCells = posHorizonCount;
        outDiagnostics.c204KerrProgradePhotonR = ComputeKerrProgradePhotonRadius(1.0, m_params.kerrSpinParam);
        outDiagnostics.c204KerrRetrogradePhotonR = ComputeKerrRetrogradePhotonRadius(1.0, m_params.kerrSpinParam);

        outDiagnostics.solverSummary = GetSolverName();
        return true;
    }

} // namespace umgebung::models::thinkers
