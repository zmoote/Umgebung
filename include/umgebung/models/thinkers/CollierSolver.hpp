/**
 * @file CollierSolver.hpp
 * @brief Tier 2 Standalone Thinker Module (`Thinker::Collier`): FP64 CUDA
 *        `SimulationDomain::NBodyDynamics` solver implementing **Alex Collier**'s
 *        Andromedan cosmology with 6S+3T ($\mathbb{R}^{6,3}$) affine evolution,
 *        variable $c_{\text{eff}}(\rho, \kappa)$, 11+1 creational densities,
 *        color-sound spectral bands ($N_c(3)=73, N_c(5)=214$), 12th-density
 *        black-hole emanation, 10% collective intent phase-locking, and smooth
 *        9D $\to$ 3D observer projection.
 *
 * @details
 * Follows the exact architectural conventions of `DanaanSolver` (`DanaanModel.hpp`,
 * `DanaanSolver.hpp`, `DanaanSolver.cu`):
 *   - Implements `umgebung::models::IPhysicsSolver` under
 *     `SimulationDomain::NBodyDynamics` with zero GUI dependencies.
 *   - Supports dual-stream GPU execution (`SetStreamIndex(0)` vs `1`) for live
 *     simultaneous A/B overlay comparisons against `Mainstream::Newtonian` or
 *     other N-body Thinker models.
 *   - Owns private IEEE-754 double-precision Structure-of-Arrays (SoA) GPU
 *     buffers via `compute::DeviceBuffer<double>` for all 6 spatial coordinates
 *     (`m_x1..m_x6`), 6 velocities (`m_v1..m_v6`), 6 accelerations (`m_a1..m_a6`),
 *     3 temporal coordinates (`m_t1..m_t3`), 3 temporal velocities (`m_ut1..m_ut3`),
 *     mass, vibrational density, consciousness coherence, perceived proper time,
 *     and effective speed of light $c_{\text{eff}}$.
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
#include <vector>

namespace umgebung::models::thinkers {

    /**
     * @class CollierSolver
     * @brief Standalone FP64 CUDA 6S+3T N-body solver for `ModelId::ThinkerCollier`.
     */
    class CollierSolver final : public IPhysicsSolver {
    public:
        /** @brief Shared-memory tile dimension (threads per block) for 6D pairwise interactions. */
        static constexpr int kTileSize = 256;

        /** @brief Constructs an uninitialized `CollierSolver`; call `Initialize()` before stepping. */
        CollierSolver() = default;

        /** @brief Destructor; synchronizes the stream and releases all GPU buffers via RAII. */
        ~CollierSolver() override;

        CollierSolver(const CollierSolver&) = delete;
        CollierSolver& operator=(const CollierSolver&) = delete;
        CollierSolver(CollierSolver&&) = delete;
        CollierSolver& operator=(CollierSolver&&) = delete;

        /** @brief Binds this solver instance to CUDA stream `streamIndex` (`0` = Primary, `1` = Overlay). */
        void SetStreamIndex(std::size_t streamIndex) noexcept override { m_streamIndex = streamIndex; }

        /**
         * @brief Allocates FP64 6S+3T SoA GPU buffers under `context`'s VRAM budget,
         *        uploads initial 3D positions/velocities into `x1..x3` / `v1..v3`,
         *        seeds higher spatial coordinates `x4..x6` from `CollierParams`,
         *        entity density, and coherence, and evaluates initial 6D accelerations.
         *
         * @param context Active initialized `compute::CUDAContext`.
         * @param scene Validated `scene::UniverseScene` carrying bodies and `collier` config.
         * @return `true` on successful initialization; `false` otherwise.
         */
        [[nodiscard]] bool Initialize(
            compute::CUDAContext& context,
            const scene::UniverseScene& scene
        ) override;

        /** @brief Synchronizes the CUDA stream and releases all owned GPU buffers. */
        void Shutdown() noexcept override;

        /**
         * @brief Advances the 6S+3T system by one affine parameter increment
         *        $d\lambda = \text{dt}$ on the assigned CUDA stream.
         *
         * @param dt Affine evolution step $d\lambda$ (finite and non-zero).
         * @return `true` if all CUDA kernel launches succeeded.
         */
        [[nodiscard]] bool Step(double dt) override;

        /**
         * @brief Enqueues `stepCount` consecutive affine steps of size `dt` and
         *        synchronizes the CUDA stream once upon completion.
         *
         * @param stepCount Number of affine steps to execute.
         * @param dt Affine step size $d\lambda$ per step.
         * @return `true` on success.
         */
        [[nodiscard]] bool StepMultiple(std::uint64_t stepCount, double dt) override;

        /** @brief Synchronizes this solver's CUDA stream with the host thread. */
        [[nodiscard]] bool Synchronize() const noexcept override;

        /**
         * @brief Downloads 6S+3T state from GPU, applies the smooth 9D $\to$ 3D
         *        observer projection $P(\rho_{\text{obs}}, \theta_{\text{ST}})$
         *        to populate `position` and `velocity`, and writes back live
         *        `vibrationalDensity` and `consciousnessCoherence` into `outBodies`.
         *
         * @param[in,out] outBodies Vector updated in place (or resized) with projected 3D state.
         * @return `true` on success.
         */
        [[nodiscard]] bool SyncToHost(std::vector<scene::BodyEntity>& outBodies) override;

        /**
         * @brief Downloads live 6S+3T state and populates `SolverDiagnostics`
         *        including 6D energy/momentum invariants and Alex Collier telemetry
         *        (mean density, coherent fraction, active color-band count,
         *        orthogonal temporal drift norm, and mean $c_{\text{eff}}$).
         *
         * @param[out] outDiagnostics Populated diagnostic telemetry snapshot.
         * @return `true` on success.
         */
        [[nodiscard]] bool ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) override;

        /**
         * @brief Downloads per-entity perceived 3rd-density proper times $\tau_i$
         *        integrated along the observer temporal axis $\hat{\mathbf{n}}_t$.
         *
         * @param[out] outProperTimes Vector populated with `m_bodyCount` proper times.
         * @return `true` on success.
         */
        [[nodiscard]] bool GetLocalProperTimes(std::vector<double>& outProperTimes) override;

        /** @brief Returns `SimulationDomain::NBodyDynamics`. */
        [[nodiscard]] scene::SimulationDomain GetDomain() const noexcept override {
            return scene::SimulationDomain::NBodyDynamics;
        }

        [[nodiscard]] bool IsInitialized() const noexcept override { return m_initialized; }

        [[nodiscard]] scene::ModelId GetModelId() const noexcept override {
            return scene::ModelId::ThinkerCollier;
        }

        [[nodiscard]] const char* GetSolverName() const noexcept override {
            return "Thinker::Collier (Andromedan 6S+3T Cosmology & 11+1 Densities, FP64 CUDA)";
        }

        [[nodiscard]] scene::PhysicsProfileType GetProfileType() const noexcept override {
            return scene::PhysicsProfileType::Custom;
        }

        [[nodiscard]] scene::IntegratorType GetIntegratorType() const noexcept override {
            return m_integrator;
        }

        [[nodiscard]] std::size_t GetBodyCount() const noexcept override { return m_bodyCount; }
        [[nodiscard]] std::uint64_t GetStepCount() const noexcept override { return m_stepCount; }
        [[nodiscard]] double GetSimulationTime() const noexcept override { return m_simulationTime; }

    private:
        [[nodiscard]] bool LaunchCountCoherentKernel();
        [[nodiscard]] bool LaunchCollierFieldKernel();
        [[nodiscard]] bool DownloadStateToStaging();

        compute::CUDAContext* m_context{nullptr};
        std::size_t m_streamIndex{0U};
        cudaStream_t m_stream{nullptr};

        bool m_initialized{false};
        std::size_t m_bodyCount{0U};
        scene::IntegratorType m_integrator{scene::IntegratorType::VelocityVerlet};
        double m_gravitationalConstant{1.0};
        double m_softeningLength{0.0};
        double m_refLightSpeed{299792458.0};
        scene::CollierParams m_collierParams{};

        // Pre-normalized observer temporal axis n_t and alternate probable-reality stream axis.
        std::array<double, 3> m_normTemporalAxis{1.0, 0.0, 0.0};
        std::array<double, 3> m_targetStreamAxis{0.5, 0.86602540378443864676, 0.0};

        std::uint64_t m_stepCount{0ULL};
        double m_simulationTime{0.0};
        double m_initialTotalEnergy{0.0};

        // ---------------------------------------------------------------------
        // GPU Private FP64 Structure-of-Arrays (SoA) 6S+3T State Buffers
        // ---------------------------------------------------------------------
        compute::DeviceBuffer<double> m_x1, m_x2, m_x3, m_x4, m_x5, m_x6;
        compute::DeviceBuffer<double> m_v1, m_v2, m_v3, m_v4, m_v5, m_v6;
        compute::DeviceBuffer<double> m_a1, m_a2, m_a3, m_a4, m_a5, m_a6;
        compute::DeviceBuffer<double> m_t1, m_t2, m_t3;
        compute::DeviceBuffer<double> m_ut1, m_ut2, m_ut3;

        compute::DeviceBuffer<double> m_mass;
        compute::DeviceBuffer<double> m_density;
        compute::DeviceBuffer<double> m_coherence;
        compute::DeviceBuffer<double> m_properTime;
        compute::DeviceBuffer<double> m_cEff;
        compute::DeviceBuffer<double> m_emanationField;
        compute::DeviceBuffer<std::uint8_t> m_isEmanationSource;
        compute::DeviceBuffer<unsigned int> m_coherentCount;

        // ---------------------------------------------------------------------
        // Reusable Host Staging Buffers (Zero Per-Step Heap Reallocations)
        // ---------------------------------------------------------------------
        std::vector<double> m_hostX1, m_hostX2, m_hostX3, m_hostX4, m_hostX5, m_hostX6;
        std::vector<double> m_hostV1, m_hostV2, m_hostV3, m_hostV4, m_hostV5, m_hostV6;
        std::vector<double> m_hostT1, m_hostT2, m_hostT3;
        std::vector<double> m_hostUt1, m_hostUt2, m_hostUt3;
        std::vector<double> m_hostMass;
        std::vector<double> m_hostDensity;
        std::vector<double> m_hostCoherence;
        std::vector<double> m_hostProperTime;
        std::vector<double> m_hostCEff;
        std::vector<std::uint8_t> m_hostIsEmanationSource;
    };

} // namespace umgebung::models::thinkers
