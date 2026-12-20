/**
 * @file TitorC204Solver.hpp
 * @brief Tier 2 Standalone Thinker Module (`Thinker::TitorC204`): Lean FP64 CUDA
 *        `SimulationDomain::FieldGrid2D` solver evaluating the 3+1 ADM Effective
 *        Phenomenological Metric and 2D finite-difference ADM lapse-gradient
 *        proper acceleration for the **GE Army Model C204 Gravity Distortion
 *        Time Displacement Unit** (`C204_Operators_Manual.pdf`, `CompleteTitor.pdf`,
 *        Pohlman `US 2006/0073976 A1`, & Tipler 1974).
 *
 * @details
 * Architectural separation of concerns (matching `PaisSolver` and `EssonneSolver`):
 *   - **FP64 CUDA Metric & Lapse-Gradient Evaluation (`TitorC204Solver`):**
 *     Manages GPU `DeviceBuffer<double>` allocations and launches a two-pass
 *     FP64 CUDA pipeline on every simulation step:
 *       1. *Pass 1 (`ComputeTitorC204MetricGrid2DKernel`):* Evaluates the
 *          ellipsoidal Van Den Broeck / Tipler 3+1 ADM lapse $\alpha(x,y,t)$,
 *          Lense-Thirring shift $\|\boldsymbol{\beta}(x,y,t)\|$, time-time metric
 *          $g_{00}^{\text{eff}} = -(\alpha^2 - \|\boldsymbol{\beta}\|^2)$,
 *          distortion $|1 + g_{00}^{\text{eff}}|$, horizon classification, and
 *          calibrated phenomenological cabin acceleration ($1.5\text{--}2.0\,g_0$).
 *       2. *Pass 2 (`ComputeTitorC204AdmLapseGradientKernel`):* Differentiates
 *          $\ln |\alpha(x,y,t)|$ directly across the GPU grid via 2D finite
 *          differences (2nd-order central interior, 1st-order one-sided borders)
 *          to obtain the metric-consistent Eulerian proper acceleration
 *          $a_{\text{adm}} = c^2 |\nabla \ln |\alpha||$. Both $a_{\text{adm}}$ and
 *          the calibrated lore cabin acceleration—together with their residual
 *          and ratio—are exposed in `SolverDiagnostics` for strict epistemological
 *          transparency.
 *   - **Decoupled Flight-Computer Telemetry (`TitorC204FlightController`):**
 *     Delegates the discrete operational checklist (`Standby` $\to$ `VglBaselineLock`
 *     $\to$ `RampUp` $\to$ `TemporalTransit` $\leftrightarrow$ `VglPulseCheck`
 *     $\to$ `ArrivalCooldown` / `OriginReturnAbort`), 3-computer Borda voting,
 *     cabin O2 depletion, hull temperature, and timer-based optical flags to the
 *     standalone `TitorC204FlightController` member.
 *
 * @note Zero GUI dependencies; compiles identically in Desktop GUI and Headless HPC modes.
 */

#pragma once

#include "umgebung/compute/CUDAContext.hpp"
#include "umgebung/compute/DeviceBuffer.hpp"
#include "umgebung/models/IPhysicsSolver.hpp"
#include "umgebung/models/thinkers/TitorC204FlightController.hpp"
#include "umgebung/models/thinkers/TitorC204Model.hpp"
#include "umgebung/scene/UniverseScene.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace umgebung::models::thinkers {

    /**
     * @class TitorC204Solver
     * @brief Lean FP64 CUDA `FieldGrid2D` metric & ADM lapse-gradient solver for
     *        `ModelId::ThinkerTitorC204`.
     */
    class TitorC204Solver final : public IPhysicsSolver {
    public:
        TitorC204Solver();
        ~TitorC204Solver() override;

        TitorC204Solver(const TitorC204Solver&) = delete;
        TitorC204Solver& operator=(const TitorC204Solver&) = delete;
        TitorC204Solver(TitorC204Solver&&) = delete;
        TitorC204Solver& operator=(TitorC204Solver&&) = delete;

        /** @brief Binds this solver instance to CUDA stream `streamIndex` (`0` = Primary, `1` = Overlay). */
        void SetStreamIndex(std::size_t streamIndex) noexcept override { m_streamIndex = streamIndex; }

        /**
         * @brief Allocates FP64 2D metric & ADM lapse-gradient GPU buffers, resets
         *        the embedded `TitorC204FlightController`, and evaluates the `t = 0` slice.
         *
         * @param context Active initialized `CUDAContext`.
         * @param scene Validated `UniverseScene` carrying `fieldGrid2D` and `titorC204` config.
         * @return `true` on successful GPU initialization.
         */
        [[nodiscard]] bool Initialize(
            compute::CUDAContext& context,
            const scene::UniverseScene& scene
        ) override;

        /** @brief Synchronizes the CUDA stream and releases all allocated device buffers. */
        void Shutdown() noexcept override;

        /**
         * @brief Advances `TitorC204FlightController` by `dt` pilot proper seconds
         *        and launches the two-pass FP64 CUDA metric + ADM lapse-gradient pipeline.
         *
         * @param dt Proper time step $\Delta \tau \neq 0$ in seconds.
         * @return `true` if both CUDA kernel launches succeeded.
         */
        [[nodiscard]] bool Step(double dt) override;

        /** @brief Executes `stepCount` consecutive steps and synchronizes the CUDA stream. */
        [[nodiscard]] bool StepMultiple(std::uint64_t stepCount, double dt) override;

        /** @brief Synchronizes the solver's CUDA stream. */
        [[nodiscard]] bool Synchronize() const noexcept override;

        /** @brief Copies stationary C204 hardware anchors (singularities, cabin, VGL) to `outBodies`. */
        [[nodiscard]] bool SyncToHost(std::vector<scene::BodyEntity>& outBodies) override;

        /** @brief Downloads GPU metric & ADM gradient grids and populates complete C204 diagnostics. */
        [[nodiscard]] bool ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) override;

        /** @brief Downloads the 2D spatial spacetime distortion heatmap $|1 + g_{00}^{\text{eff}}(x,y,t)|$. */
        [[nodiscard]] bool FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) override;

        /** @brief Provides read-only access to the decoupled onboard `TitorC204FlightController`. */
        [[nodiscard]] const TitorC204FlightController& GetFlightController() const noexcept {
            return m_flightController;
        }

        /** @brief Returns `SimulationDomain::FieldGrid2D`. */
        [[nodiscard]] scene::SimulationDomain GetDomain() const noexcept override {
            return scene::SimulationDomain::FieldGrid2D;
        }

        [[nodiscard]] bool IsInitialized() const noexcept override { return m_initialized; }

        [[nodiscard]] scene::ModelId GetModelId() const noexcept override {
            return scene::ModelId::ThinkerTitorC204;
        }

        [[nodiscard]] const char* GetSolverName() const noexcept override {
            return "Thinker::TitorC204 (GE C204 Gravity Distortion Time Displacement Unit, FP64 CUDA)";
        }

        [[nodiscard]] scene::PhysicsProfileType GetProfileType() const noexcept override {
            return scene::PhysicsProfileType::Custom;
        }

        [[nodiscard]] scene::IntegratorType GetIntegratorType() const noexcept override {
            return m_integrator;
        }

        [[nodiscard]] std::size_t GetBodyCount() const noexcept override { return m_stationaryAnchors.size(); }
        [[nodiscard]] std::uint64_t GetStepCount() const noexcept override { return m_stepCount; }
        [[nodiscard]] double GetSimulationTime() const noexcept override { return m_simulationTime; }

    private:
        [[nodiscard]] bool LaunchMetricGridKernels();
        [[nodiscard]] bool DownloadGridBuffers();
        [[nodiscard]] double SampleGridBilinear(const std::vector<double>& grid, double x, double y) const noexcept;

        compute::CUDAContext* m_context{nullptr};
        std::size_t m_streamIndex{0U};
        cudaStream_t m_stream{nullptr};
        bool m_initialized{false};

        scene::FieldGrid2DConfig m_gridConfig{};
        scene::TitorC204Params m_params{};
        scene::IntegratorType m_integrator{scene::IntegratorType::VelocityVerlet};
        std::vector<scene::BodyEntity> m_stationaryAnchors;

        std::uint32_t m_width{128U};
        std::uint32_t m_height{128U};
        std::size_t m_cellCount{0U};
        double m_dx{0.25};

        // Decoupled onboard flight-computer state machine & telemetry controller.
        TitorC204FlightController m_flightController;

        std::uint64_t m_stepCount{0ULL};
        double m_simulationTime{0.0};

        // FP64 CUDA 2D spatial metric & ADM lapse-gradient buffers.
        compute::DeviceBuffer<double> m_visualDistortion;
        compute::DeviceBuffer<double> m_g00Grid;
        compute::DeviceBuffer<double> m_lapseAlphaGrid;
        compute::DeviceBuffer<double> m_accelGGrid;
        compute::DeviceBuffer<double> m_admGradLnAlphaXGrid;
        compute::DeviceBuffer<double> m_admGradLnAlphaYGrid;
        compute::DeviceBuffer<double> m_admAccelGGrid;
        compute::DeviceBuffer<int> m_horizonZoneGrid;

        // Reusable host staging buffers.
        std::vector<double> m_hostVisual;
        std::vector<double> m_hostG00;
        std::vector<double> m_hostLapseAlpha;
        std::vector<double> m_hostAccelG;
        std::vector<double> m_hostAdmGradLnAlphaX;
        std::vector<double> m_hostAdmGradLnAlphaY;
        std::vector<double> m_hostAdmAccelG;
        std::vector<int> m_hostHorizonZone;
    };

} // namespace umgebung::models::thinkers
