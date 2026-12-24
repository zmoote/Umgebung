/**
 * @file CollierField2DSolver.hpp
 * @brief Tier 2 Standalone Thinker Module (`Thinker::Collier`, `SimulationDomain::FieldGrid2D`):
 *        GPU-accelerated FP64 CUDA 2D field solver faithfully implementing Alex Collier's
 *        *Defending Sacred Ground* (1996) cosmological and gravitational mechanics without
 *        forcing them into orbital point masses.
 *
 * @details
 * Supports two selectable 2D GPU simulation modes via `CollierParams::fieldMode`:
 *   1. **`"BlackHole12DPhaseGrid"` (Mode 0, Default):**
 *      Simulates a 2D spatial/consciousness lattice surrounding a central **12th-density
 *      black-hole portal** radiating the March 23, 1994 single-polarity **aquamarine**
 *      color-sound frequency $\Phi_{12}(r, \lambda)$ at `10x` accelerated evolution:
 *        - Each cell carries local vibrational density $\rho(x,y) \in [1, 12]$,
 *          Love/Intent coherence $\kappa(x,y) \in [0, 1]$, Fear resistance "weight"
 *          $w_{\text{fear}}(x,y) \ge 0$ (pockets of resistance "gaining weight" into
 *          compressed sacks), and membrane electron condensation density $n_e(x,y)$
 *          (autocatalytic intent across the invisible membrane).
 *        - 5-point Laplacian diffusion models **4th-density telepathic group-mind /
 *          Law of Consistency** coherence coupling between neighboring regions.
 *        - A lock-free GPU `atomicAdd` reduction tracks the grid-wide coherent
 *          fraction $f_{\text{coh}} \in [0, 1]$; crossing **$f_{\text{coh}} \ge 0.10$
 *          (10% collective threshold)** engages global resonant phase-locking across
 *          the entire 2D grid and rotates the 3D temporal velocity vector $\mathbf{u}_t$
 *          into the new probable reality stream!
 *   2. **`"HollowPlanetGravitySlice"` (Mode 1):**
 *      Simulates a 2D equatorial cross-section of a **hollow planet** ($R_{\text{outer}}
 *      = 3959\,\text{mi}$, zero-gravity shell null ring at $d_{\text{null}} = 715\,\text{mi}
 *      \in [700, 729]\,\text{mi}$, inner concave surface at $R_{\text{inner}} = 2529\,\text{mi}$,
 *      central inner sun) irradiated by **1 THz ($10^{12}\,\text{Hz}$) solar gravity
 *      radiation** (gated by the verbatim $D \ge 29.3\,\text{mi}$ diameter threshold).
 *
 * @note Zero GUI dependencies; compiles identically in Desktop GUI and Headless HPC modes.
 */

#pragma once

#include "umgebung/compute/CUDAContext.hpp"
#include "umgebung/compute/DeviceBuffer.hpp"
#include "umgebung/models/IPhysicsSolver.hpp"
#include "umgebung/scene/UniverseScene.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace umgebung::models::thinkers {

    /**
     * @class CollierField2DSolver
     * @brief Standalone FP64 CUDA `SimulationDomain::FieldGrid2D` solver for `ModelId::ThinkerCollier`.
     */
    class CollierField2DSolver final : public IPhysicsSolver {
    public:
        CollierField2DSolver() = default;
        ~CollierField2DSolver() override;

        CollierField2DSolver(const CollierField2DSolver&) = delete;
        CollierField2DSolver& operator=(const CollierField2DSolver&) = delete;
        CollierField2DSolver(CollierField2DSolver&&) = delete;
        CollierField2DSolver& operator=(CollierField2DSolver&&) = delete;

        /** @brief Binds this solver to CUDA stream `streamIndex` (`0` = Primary, `1` = Overlay). */
        void SetStreamIndex(std::size_t streamIndex) noexcept override { m_streamIndex = streamIndex; }

        /**
         * @brief Allocates FP64 2D GPU buffers, initializes the chosen Collier 2D field
         *        mode (`BlackHole12DPhaseGrid` or `HollowPlanetGravitySlice`), and
         *        evaluates the initial $t = 0$ slice.
         */
        [[nodiscard]] bool Initialize(
            compute::CUDAContext& context,
            const scene::UniverseScene& scene
        ) override;

        /** @brief Synchronizes the CUDA stream and releases all GPU buffers. */
        void Shutdown() noexcept override;

        /** @brief Advances the 2D Collier field by affine step `dt` on the GPU. */
        [[nodiscard]] bool Step(double dt) override;

        /** @brief Executes `stepCount` consecutive steps and synchronizes the stream. */
        [[nodiscard]] bool StepMultiple(std::uint64_t stepCount, double dt) override;

        /** @brief Synchronizes the solver's CUDA stream with the host. */
        [[nodiscard]] bool Synchronize() const noexcept override;

        /** @brief Copies stationary scene anchors (e.g. black-hole portal, fear pockets, inner sun) to `outBodies`. */
        [[nodiscard]] bool SyncToHost(std::vector<scene::BodyEntity>& outBodies) override;

        /** @brief Computes full `FieldGrid2D` + Alex Collier cosmological/gravitational diagnostics. */
        [[nodiscard]] bool ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) override;

        /** @brief Downloads the 2D visual scalar heatmap (`rho(x,y)` or `|g_Collier(x,y)|`). */
        [[nodiscard]] bool FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) override;

        /** @brief Returns `SimulationDomain::FieldGrid2D`. */
        [[nodiscard]] scene::SimulationDomain GetDomain() const noexcept override {
            return scene::SimulationDomain::FieldGrid2D;
        }

        [[nodiscard]] bool IsInitialized() const noexcept override { return m_initialized; }

        [[nodiscard]] scene::ModelId GetModelId() const noexcept override {
            return scene::ModelId::ThinkerCollier;
        }

        [[nodiscard]] const char* GetSolverName() const noexcept override {
            return m_solverName.c_str();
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
        [[nodiscard]] bool LaunchCountCoherentGridKernel();
        [[nodiscard]] bool LaunchHollowGravityGridKernel();
        [[nodiscard]] bool LaunchPhaseGridStepKernel(double dt);
        [[nodiscard]] bool DownloadFieldBuffers();

        compute::CUDAContext* m_context{nullptr};
        std::size_t m_streamIndex{0U};
        cudaStream_t m_stream{nullptr};
        bool m_initialized{false};

        scene::FieldGrid2DConfig m_gridConfig{};
        scene::CollierParams m_collierParams{};
        scene::IntegratorType m_integrator{scene::IntegratorType::VelocityVerlet};
        double m_refLightSpeed{3.0e8};
        bool m_isHollowGravityMode{false};
        std::string m_solverName{"Thinker::Collier (2D 12D Black-Hole Aquamarine Phase Field, FP64 CUDA)"};
        std::vector<scene::BodyEntity> m_stationaryAnchors;

        std::uint32_t m_width{128U};
        std::uint32_t m_height{128U};
        std::size_t m_cellCount{0U};
        double m_dx{0.03125};

        std::uint64_t m_stepCount{0ULL};
        double m_simulationTime{0.0};

        // Global 3D temporal manifold state for collective phase-lock tracking on the 2D lattice.
        std::array<double, 3> m_normTemporalAxis{1.0, 0.0, 0.0};
        std::array<double, 3> m_targetStreamAxis{0.5, 0.86602540378443864676, 0.0};
        std::array<double, 3> m_globalTemporalPos{0.0, 0.0, 0.0};
        std::array<double, 3> m_globalTemporalVel{1.0, 0.0, 0.0};
        double m_globalProperTime{0.0};

        // FP64 CUDA 2D Field Buffers (double-buffered density & coherence for 5-point Laplacian stencil).
        compute::DeviceBuffer<double> m_densityA;
        compute::DeviceBuffer<double> m_densityB;
        compute::DeviceBuffer<double> m_coherenceA;
        compute::DeviceBuffer<double> m_coherenceB;
        compute::DeviceBuffer<double> m_fearWeight;
        compute::DeviceBuffer<double> m_electronMembrane;
        compute::DeviceBuffer<double> m_visualScalar;
        compute::DeviceBuffer<unsigned int> m_coherentCellCount;

        // Reusable Host Staging Buffers
        std::vector<double> m_hostVisual;
        std::vector<double> m_hostDensity;
        std::vector<double> m_hostCoherence;
        std::vector<double> m_hostFearWeight;
        std::vector<double> m_hostElectronMembrane;
    };

} // namespace umgebung::models::thinkers
