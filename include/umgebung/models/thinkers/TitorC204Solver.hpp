/**
 * @file TitorC204Solver.hpp
 * @brief Tier 2 Standalone Thinker Module (`Thinker::TitorC204`): 4-Pass FP64 3D
 *        CUDA solver evaluating the weak-field screened 3+1 ADM metric, 3D
 *        orthogonal dual-singularity spin shift $\boldsymbol{\beta}(x,y,z,t)$,
 *        cancellation-free `log1p` ADM lapse gradient, 3+1 ADM extrinsic
 *        curvature & Hamiltonian/Momentum constraints ($\rho_E$, $\mathcal{M}_i$),
 *        configurable vertical/ground-plane slices (`sliceZM`, `groundPlaneZM`),
 *        and 3D null-geodesic RK4 ray-tracing optics for the **GE Army Model C204
 *        Gravity Distortion Time Displacement Unit**.
 *
 * @details
 * Executes a four-pass IEEE-754 double-precision 3D CUDA pipeline on every step:
 *   1. **Pass 1 (`ComputeTitorC204MetricGrid3DKernel` + `ComputeTitorC204Slice2DKernel`):**
 *      Evaluates the 3D metric across the $N_x \times N_y \times N_z$ volume
 *      ($[-L, +L]^2 \times [-L_z, +L_z]$) with weak-field lapse perturbation
 *      $\delta_\alpha = \Phi_{\text{cabin}} / c^2$ and 3D orthogonal spin shift
 *      $\boldsymbol{\beta} = \omega_{\text{drive}} f_{\text{env}}^2 (\hat{\mathbf{z}}\times\mathbf{r}_1)
 *      + \omega_{\text{steer}} f_{\text{env}}^2 (\hat{\mathbf{n}}_{\text{horiz}}\times\mathbf{r}_2)$,
 *      plus exact 2D slices at `sliceZM` (visualization) and `groundPlaneZM` (`-0.85 m`).
 *   2. **Pass 2 (`ComputeTitorC204AdmLapseGradient3DKernel`):**
 *      Differentiates `log1p(delta_alpha)` across the 3D volume via 2nd-order
 *      central differences to recover $a_{\text{adm}} = c^2 |\nabla \ln\alpha| \approx 1.85\,\text{G}$
 *      at the cabin probe without IEEE-754 double-precision cancellation.
 *   3. **Pass 3 (`ComputeTitorC204ExtrinsicCurvatureAndHamiltonian3DKernel` +
 *      `ComputeTitorC204AdmMomentumConstraint3DKernel`):**
 *      Computes symmetric $K_{ij} = \frac{1}{2\alpha}(\partial_i \beta_j + \partial_j \beta_i)$,
 *      York expansion $\theta = -K$, ADM Hamiltonian Eulerian energy density
 *      $\rho_E = \frac{c^4}{16\pi G}(K^2 - K_{ij} K^{ij})$ (mapping WEC violations $\rho_E < 0$
 *      and total 3D exotic energy), and ADM Momentum constraint $\mathcal{M}_i = \partial_j(K^j_i - \delta^j_i K)$.
 *   4. **Pass 4 (`TraceTitorC204NullGeodesicsKernel`):**
 *      Integrates 64 outward 3D null geodesics from the cabin probe $(x_{\text{cabin}}, 0, 0)$
 *      via RK4 on the GPU metric grid to trigger rainbow lensing / UV blueshift and
 *      total optical blackout dynamically when null rays blueshift or trap at $g_{00} = 0$.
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
     * @brief 4-Pass FP64 3D CUDA metric, ADM constraint, and null-geodesic ray-tracing
     *        solver for `ModelId::ThinkerTitorC204` (compatible with `FieldGrid2D`
     *        slices and full 3D volumetric snapshots via `FetchFieldGrid3DSnapshot`).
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
         * @brief Allocates FP64 3D metric, ADM constraint, 2D slice, and ray-tracing GPU
         *        buffers, resets `TitorC204FlightController`, and evaluates the `t = 0` volume.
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
         * @brief Advances `TitorC204FlightController` by `dt` pilot proper seconds,
         *        executes the 4-pass FP64 3D CUDA pipeline, and updates physical geodesic optics.
         *
         * @param dt Proper time step $\Delta \tau \neq 0$ in seconds.
         * @return `true` if all CUDA kernel launches succeeded.
         */
        [[nodiscard]] bool Step(double dt) override;

        /** @brief Executes `stepCount` consecutive steps and synchronizes the CUDA stream. */
        [[nodiscard]] bool StepMultiple(std::uint64_t stepCount, double dt) override;

        /** @brief Synchronizes the solver's CUDA stream. */
        [[nodiscard]] bool Synchronize() const noexcept override;

        /** @brief Copies stationary C204 hardware anchors (singularities, cabin, VGL) to `outBodies`. */
        [[nodiscard]] bool SyncToHost(std::vector<scene::BodyEntity>& outBodies) override;

        /** @brief Downloads 3D ADM, ground-plane, and geodesic ray-tracing diagnostics. */
        [[nodiscard]] bool ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) override;

        /** @brief Downloads the 2D spatial distortion heatmap $|1 + g_{00}^{\text{eff}}(x, y, z_{\text{slice}})|$. */
        [[nodiscard]] bool FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) override;

        /** @brief Downloads the full 3D volumetric metric, 3D shift vector, and ADM $\rho_E$ snapshot. */
        [[nodiscard]] bool FetchFieldGrid3DSnapshot(FieldGrid3DSnapshot& outSnapshot) override;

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
            return "Thinker::TitorC204 (GE C204 3D ADM Metric, Stress-Energy & Null-Geodesic Ray-Tracer, FP64 CUDA)";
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
        [[nodiscard]] bool LaunchMetricGridKernels(bool syncGeodesicOptics);
        [[nodiscard]] bool DownloadSliceBuffers();
        [[nodiscard]] bool DownloadVolumeDiagnosticBuffers();
        [[nodiscard]] double SampleGrid3DTrilinear(
            const std::vector<double>& grid3D,
            double x,
            double y,
            double z
        ) const noexcept;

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
        std::uint32_t m_depth{17U};
        std::size_t m_sliceCellCount{0U};
        std::size_t m_voxelCount{0U};
        double m_dx{0.25};
        double m_dy{0.25};
        double m_dz{0.5};
        double m_zHalfExtent{4.0};

        // Decoupled onboard flight-computer state machine & telemetry controller.
        TitorC204FlightController m_flightController;

        std::uint64_t m_stepCount{0ULL};
        double m_simulationTime{0.0};

        // Pass 1b: Configurable 2D visualization slice (`z = sliceZM`) & ground-plane slice (`z = groundPlaneZM`).
        compute::DeviceBuffer<double> m_sliceVisualDistortion;
        compute::DeviceBuffer<double> m_sliceG00;
        compute::DeviceBuffer<int> m_sliceHorizonZone;
        compute::DeviceBuffer<double> m_groundG00;

        // Pass 1a: Full 3D volumetric FP64 metric & 3D orthogonal spin shift buffers (`W * H * D`).
        compute::DeviceBuffer<double> m_g00Grid3D;
        compute::DeviceBuffer<double> m_lapseAlphaGrid3D;
        compute::DeviceBuffer<double> m_lapsePerturbationGrid3D;
        compute::DeviceBuffer<double> m_betaXGrid3D;
        compute::DeviceBuffer<double> m_betaYGrid3D;
        compute::DeviceBuffer<double> m_betaZGrid3D;
        compute::DeviceBuffer<double> m_accelGGrid3D;
        compute::DeviceBuffer<int> m_horizonZoneGrid3D;

        // Pass 2: 3D cancellation-free `log1p(delta_alpha)` ADM lapse-gradient buffers.
        compute::DeviceBuffer<double> m_admGradLnAlphaXGrid3D;
        compute::DeviceBuffer<double> m_admGradLnAlphaYGrid3D;
        compute::DeviceBuffer<double> m_admGradLnAlphaZGrid3D;
        compute::DeviceBuffer<double> m_admAccelGGrid3D;

        // Pass 3a & 3b: 3D extrinsic curvature K_ij, York expansion theta, ADM Hamiltonian rho_E & Momentum M_i.
        compute::DeviceBuffer<double> m_kxxGrid3D;
        compute::DeviceBuffer<double> m_kyyGrid3D;
        compute::DeviceBuffer<double> m_kzzGrid3D;
        compute::DeviceBuffer<double> m_kxyGrid3D;
        compute::DeviceBuffer<double> m_kxzGrid3D;
        compute::DeviceBuffer<double> m_kyzGrid3D;
        compute::DeviceBuffer<double> m_yorkExpansionGrid3D;
        compute::DeviceBuffer<double> m_admEnergyDensityGrid3D;
        compute::DeviceBuffer<double> m_admMomentumNormGrid3D;

        // Pass 4: Compact 1-element device summary from 3D null-geodesic RK4 ray-tracing kernel.
        compute::DeviceBuffer<C204GeodesicOpticalSummary> m_raySummaryDevice;
        std::vector<C204GeodesicOpticalSummary> m_hostRaySummaryBuf;

        // Reusable host staging buffers (2D slice + ground plane).
        std::vector<double> m_hostSliceVisual;
        std::vector<double> m_hostSliceG00;
        std::vector<int> m_hostSliceHorizonZone;
        std::vector<double> m_hostGroundG00;

        // Reusable host staging buffers (3D volume diagnostics & snapshots).
        std::vector<double> m_hostG003D;
        std::vector<double> m_hostBetaX3D;
        std::vector<double> m_hostBetaY3D;
        std::vector<double> m_hostBetaZ3D;
        std::vector<double> m_hostAdmGradLnAlphaX3D;
        std::vector<double> m_hostAdmGradLnAlphaY3D;
        std::vector<double> m_hostAdmGradLnAlphaZ3D;
        std::vector<double> m_hostAdmAccelG3D;
        std::vector<double> m_hostYorkExpansion3D;
        std::vector<double> m_hostAdmEnergyDensity3D;
        std::vector<double> m_hostAdmMomentumNorm3D;
        std::vector<int> m_hostHorizonZone3D;
    };

} // namespace umgebung::models::thinkers
