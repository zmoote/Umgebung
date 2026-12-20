/**
 * @file AlcubierreGRSolver.hpp
 * @brief Pillar 1 (Mainstream General Relativity Baseline): Double-precision (FP64)
 *        CUDA `SimulationDomain::FieldGrid2D` solver implementing Miguel Alcubierre's
 *        exact 3+1 ADM warp-drive metric (*Class. Quantum Grav.* 11 (1994) L73–L77)
 *        on a 2D equatorial spatial slice ($z = 0$).
 *
 * @details
 * Provides a verified textbook General Relativity `FieldGrid2D` baseline directly
 * commensurable with `Thinker::TitorC204` on the same $N_x \times N_y$ Cartesian
 * grid ($[-L, +L] \times [-L, +L]$) for live simultaneous GPU A/B residual heatmaps
 * (`--compare-model Mainstream::AlcubierreGR` and Dear ImGui Overlay B).
 *
 * ### Exact Textbook Governing Equations (Alcubierre 1994, CQG 11 L73–L77)
 *   - **3+1 ADM Line Element (Eq. 8):**
 *     $$ds^2 = -c^2 dt^2 + \bigl(dx - v_s f(r_s)\,c\,dt\bigr)^2 + dy^2 + dz^2$$
 *     with identically unit lapse $\alpha(x, y, t) \equiv 1$, flat spatial metric
 *     $\gamma_{ij} = \delta_{ij}$, and longitudinal shift vector
 *     $\boldsymbol{\beta}(x, y, t) = (-\beta_s f(r_s), 0, 0)$ where $\beta_s = v_s / c$
 *     and $r_s = \sqrt{(x - x_s(t))^2 + y^2}$.
 *   - **Top-Hat Shaping Function (Eq. 8):**
 *     $$f(r_s) = \frac{\tanh(\sigma(r_s + R)) - \tanh(\sigma(r_s - R))}{2 \tanh(\sigma R)}$$
 *     satisfying $f(0) = 1$ identically and decaying exponentially to $0$ outside
 *     radius $R$ ($r_s \gg R$).
 *   - **Exact Radial Derivative $df/dr_s$:**
 *     $$\frac{df}{dr_s} = \frac{\sigma \bigl[\operatorname{sech}^2(\sigma(r_s + R)) - \operatorname{sech}^2(\sigma(r_s - R))\bigr]}{2 \tanh(\sigma R)}$$
 *   - **ADM Time-Time Metric Component & Distortion Observable:**
 *     $$g_{00}(x, y) = -\bigl(\alpha^2 - \|\boldsymbol{\beta}\|^2\bigr) = -\bigl(1 - \beta_s^2 f(r_s)^2\bigr), \qquad
 *       |1 + g_{00}(x, y)| = \beta_s^2 f(r_s)^2$$
 *     reporting the exact same dimensionless metric distortion scalar $|1 + g_{00}|$
 *     as `Thinker::TitorC204` so GPU A/B heatmaps are strictly apples-to-apples.
 *   - **Zero Eulerian Proper Acceleration:**
 *     Because $\alpha \equiv 1$ everywhere, $\nabla \ln \alpha \equiv 0 \implies
 *     a_{\text{adm}} = c^2 |\nabla \ln \alpha| \equiv 0$, proving free-fall
 *     inside the warp bubble without crushing lapse-gradient G-forces (directly
 *     contrasting with `Thinker::TitorC204`'s modulated lapse $\alpha(x,y,t)$).
 *   - **York Extrinsic Curvature Expansion Scalar (Eq. 12):**
 *     $$\theta(x, y) = \beta_s \frac{x - x_s}{r_s} \frac{df}{dr_s}$$
 *     showing spatial contraction ($\theta < 0$) ahead of the bubble and expansion
 *     ($\theta > 0$) behind it.
 *   - **Eulerian Energy Density & Weak Energy Condition Violation (Eq. 19):**
 *     $$\rho_E(x, y) = T_{\mu\nu} n^\mu n^\nu = -\frac{c^4}{8\pi G} \frac{\beta_s^2 y^2}{4 r_s^2} \left(\frac{df}{dr_s}\right)^2 \le 0$$
 *
 * @note Zero GUI dependencies; compiles identically in Desktop GUI and Headless HPC modes.
 */

#pragma once

#include "umgebung/compute/CUDAContext.hpp"
#include "umgebung/compute/DeviceBuffer.hpp"
#include "umgebung/models/IPhysicsSolver.hpp"
#include "umgebung/scene/UniverseScene.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
    #define UMGEBUNG_ALCUBIERRE_HD __host__ __device__
#else
    #define UMGEBUNG_ALCUBIERRE_HD
#endif

namespace umgebung::models::mainstream {

    /** @brief Mathematical constant $\pi$ in IEEE-754 double precision. */
    inline constexpr double kAlcubierrePi = 3.141592653589793238462643383279502884;

    /** @brief Exact SI speed of light $c = 299{,}792{,}458\,\text{m/s}$. */
    inline constexpr double kAlcubierreSpeedOfLightSI = 299792458.0;

    /** @brief CODATA Newtonian gravitational constant $G = 6.67430 \times 10^{-11}\,\text{m}^3\text{kg}^{-1}\text{s}^{-2}$. */
    inline constexpr double kAlcubierreGravitationalConstantSI = 6.67430e-11;

    /**
     * @brief Evaluates Miguel Alcubierre's (1994, Eq. 8) smooth top-hat warp bubble
     *        shaping function $f(r_s) \in [0, 1]$:
     *        $$f(r_s) = \frac{\tanh(\sigma (r_s + R)) - \tanh(\sigma (r_s - R))}{2 \tanh(\sigma R)}$$
     *
     * @details
     * Satisfies $f(0) = 1$ identically for all $R > 0, \sigma > 0$, transitions
     * smoothly across the wall $r_s = R$ with thickness $\sim 1/\sigma$, and
     * vanishes exponentially for $r_s \gg R$.
     *
     * @param rs Radial distance $r_s = \sqrt{(x - x_s)^2 + y^2} \ge 0$ from bubble center (m).
     * @param bubbleRadiusR Warp bubble radius $R > 0$ (m).
     * @param wallSteepnessSigma Wall steepness $\sigma > 0$ ($\text{m}^{-1}$).
     * @return Dimensionless shaping factor $f(r_s) \in [0, 1]$.
     */
    UMGEBUNG_ALCUBIERRE_HD [[nodiscard]] inline double ComputeAlcubierreShapingFunction(
        double rs,
        double bubbleRadiusR,
        double wallSteepnessSigma
    ) noexcept {
        if (bubbleRadiusR <= 0.0) {
            return 0.0;
        }
        if (wallSteepnessSigma <= 0.0) {
            return (rs <= bubbleRadiusR) ? 1.0 : 0.0;
        }
        const double denom = 2.0 * tanh(wallSteepnessSigma * bubbleRadiusR);
        if (fabs(denom) < 1.0e-15) {
            return 0.0;
        }
        const double num =
            tanh(wallSteepnessSigma * (rs + bubbleRadiusR)) -
            tanh(wallSteepnessSigma * (rs - bubbleRadiusR));
        const double val = num / denom;
        return (val < 0.0) ? 0.0 : ((val > 1.0) ? 1.0 : val);
    }

    /**
     * @brief Evaluates the exact analytical radial derivative $df/dr_s$ ($\text{m}^{-1}$)
     *        of Alcubierre's (1994, Eq. 8) shaping function:
     *        $$\frac{df}{dr_s} = \frac{\sigma \left[\operatorname{sech}^2(\sigma(r_s + R)) - \operatorname{sech}^2(\sigma(r_s - R))\right]}{2 \tanh(\sigma R)}$$
     *
     * @details
     * Computes $\operatorname{sech}^2(u) = 1 - \tanh^2(u)$ cleanly in IEEE-754 FP64
     * to avoid overflow of $\cosh(u)$ for large $\sigma(r_s \pm R)$.
     * Satisfies $df/dr_s(0) = 0$ identically and $df/dr_s \le 0$ for all $r_s \ge 0$.
     *
     * @param rs Radial distance $r_s \ge 0$ from bubble center (m).
     * @param bubbleRadiusR Warp bubble radius $R > 0$ (m).
     * @param wallSteepnessSigma Wall steepness $\sigma > 0$ ($\text{m}^{-1}$).
     * @return Radial derivative $df/dr_s \le 0$ in $\text{m}^{-1}$.
     */
    UMGEBUNG_ALCUBIERRE_HD [[nodiscard]] inline double ComputeAlcubierreShapingDerivative(
        double rs,
        double bubbleRadiusR,
        double wallSteepnessSigma
    ) noexcept {
        if (bubbleRadiusR <= 0.0 || wallSteepnessSigma <= 0.0) {
            return 0.0;
        }
        const double denom = 2.0 * tanh(wallSteepnessSigma * bubbleRadiusR);
        if (fabs(denom) < 1.0e-15) {
            return 0.0;
        }
        const double tp = tanh(wallSteepnessSigma * (rs + bubbleRadiusR));
        const double tm = tanh(wallSteepnessSigma * (rs - bubbleRadiusR));
        const double sechSqPlus = 1.0 - (tp * tp);
        const double sechSqMinus = 1.0 - (tm * tm);
        return (wallSteepnessSigma * (sechSqPlus - sechSqMinus)) / denom;
    }

    /**
     * @brief Evaluates the exact 3+1 ADM time-time metric component
     *        $g_{00} = -(\alpha^2 - \|\boldsymbol{\beta}\|^2) = -(1 - \beta_s^2 f(r_s)^2)$
     *        of Alcubierre's warp-drive spacetime ($\alpha \equiv 1$).
     *
     * @param shapingF Value of Alcubierre shaping function $f(r_s) \in [0, 1]$.
     * @param warpVelocityBeta Dimensionless shift velocity $\beta_s = v_s / c$.
     * @return Metric component $g_{00}$ (`-1` exterior, `beta_s^2 - 1` at bubble center).
     */
    UMGEBUNG_ALCUBIERRE_HD [[nodiscard]] inline double ComputeAlcubierreMetricG00(
        double shapingF,
        double warpVelocityBeta
    ) noexcept {
        const double betaMag = warpVelocityBeta * shapingF;
        return -(1.0 - (betaMag * betaMag));
    }

    /**
     * @brief Evaluates the York extrinsic curvature volume expansion scalar
     *        $\theta(x, y) = \beta_s \frac{x - x_s}{r_s} \frac{df}{dr_s}$
     *        (Alcubierre 1994, Eq. 12) in $\text{m}^{-1}$.
     *
     * @details
     * Antisymmetric across $x = x_s$: yields $\theta < 0$ (volume contraction)
     * in front of the bubble ($x > x_s$) and $\theta > 0$ (volume expansion)
     * behind the bubble ($x < x_s$). Smoothly vanishes at $r_s = 0$.
     *
     * @param dx Longitudinal offset $x - x_s$ from bubble center (m).
     * @param rs Radial distance $r_s = \sqrt{(x - x_s)^2 + y^2}$ (m).
     * @param dfDr Exact radial derivative $df/dr_s$ ($\text{m}^{-1}$).
     * @param warpVelocityBeta Dimensionless shift speed $\beta_s = v_s / c$.
     * @return Expansion scalar $\theta$ in $\text{m}^{-1}$.
     */
    UMGEBUNG_ALCUBIERRE_HD [[nodiscard]] inline double ComputeAlcubierreYorkExpansion(
        double dx,
        double rs,
        double dfDr,
        double warpVelocityBeta
    ) noexcept {
        if (rs <= 1.0e-15) {
            return 0.0;
        }
        return warpVelocityBeta * (dx / rs) * dfDr;
    }

    /**
     * @brief Evaluates the exact Eulerian observer energy density
     *        $\rho_E = T_{\mu\nu} n^\mu n^\nu = -\frac{c^4}{8\pi G} \frac{\beta_s^2 y^2}{4 r_s^2} \left(\frac{df}{dr_s}\right)^2 \le 0$
     *        in SI units ($\text{J/m}^3$, Alcubierre 1994, Eq. 19).
     *
     * @details
     * Strictly non-positive everywhere, quantifying the Weak Energy Condition (WEC)
     * negative energy ring required to sustain the Alcubierre bubble wall off the
     * $y = 0$ symmetry axis.
     *
     * @param y Transverse equatorial coordinate $y$ (m).
     * @param rs Radial distance $r_s = \sqrt{(x - x_s)^2 + y^2}$ (m).
     * @param dfDr Exact radial derivative $df/dr_s$ ($\text{m}^{-1}$).
     * @param warpVelocityBeta Dimensionless shift speed $\beta_s = v_s / c$.
     * @return Eulerian energy density $\rho_E \le 0$ in $\text{J/m}^3$.
     */
    UMGEBUNG_ALCUBIERRE_HD [[nodiscard]] inline double ComputeAlcubierreEnergyDensitySI(
        double y,
        double rs,
        double dfDr,
        double warpVelocityBeta
    ) noexcept {
        if (rs <= 1.0e-15) {
            return 0.0;
        }
        const double c2 = kAlcubierreSpeedOfLightSI * kAlcubierreSpeedOfLightSI;
        const double c4 = c2 * c2;
        const double prefactor = c4 / (8.0 * kAlcubierrePi * kAlcubierreGravitationalConstantSI);
        const double yOverR = y / rs;
        const double geomFactor = 0.25 * (warpVelocityBeta * warpVelocityBeta) * (yOverR * yOverR) * (dfDr * dfDr);
        return -prefactor * geomFactor;
    }

    /**
     * @class AlcubierreGRSolver
     * @brief Standalone FP64 CUDA `SimulationDomain::FieldGrid2D` solver for
     *        `ModelId::MainstreamAlcubierreGR` (textbook 2D equatorial slice of
     *        Alcubierre's 1994 3+1 ADM warp-drive spacetime).
     */
    class AlcubierreGRSolver final : public IPhysicsSolver {
    public:
        AlcubierreGRSolver() = default;
        ~AlcubierreGRSolver() override;

        AlcubierreGRSolver(const AlcubierreGRSolver&) = delete;
        AlcubierreGRSolver& operator=(const AlcubierreGRSolver&) = delete;
        AlcubierreGRSolver(AlcubierreGRSolver&&) = delete;
        AlcubierreGRSolver& operator=(AlcubierreGRSolver&&) = delete;

        /** @brief Binds this solver instance to CUDA stream `streamIndex` (`0` = Primary, `1` = Overlay). */
        void SetStreamIndex(std::size_t streamIndex) noexcept override { m_streamIndex = streamIndex; }

        /**
         * @brief Allocates FP64 2D ADM metric GPU buffers, resolves bubble geometry
         *        from `scene`, and computes the initial $t = 0$ equatorial slice.
         *
         * @param context Active initialized `CUDAContext`.
         * @param scene Validated `UniverseScene` carrying `fieldGrid2D` and optional `alcubierreGR` config.
         * @return `true` on successful GPU initialization.
         */
        [[nodiscard]] bool Initialize(
            compute::CUDAContext& context,
            const scene::UniverseScene& scene
        ) override;

        /** @brief Synchronizes the CUDA stream and releases all allocated device buffers. */
        void Shutdown() noexcept override;

        /**
         * @brief Advances simulation time by `dt` and re-evaluates the 2D FP64 CUDA
         *        Alcubierre ADM metric slice.
         *
         * @param dt Coordinate time step $\Delta t \neq 0$.
         * @return `true` if the CUDA kernel launch succeeded.
         */
        [[nodiscard]] bool Step(double dt) override;

        /** @brief Executes `stepCount` consecutive steps and synchronizes the CUDA stream. */
        [[nodiscard]] bool StepMultiple(std::uint64_t stepCount, double dt) override;

        /** @brief Synchronizes the solver's CUDA stream. */
        [[nodiscard]] bool Synchronize() const noexcept override;

        /** @brief Copies stationary scene anchors to `outBodies`. */
        [[nodiscard]] bool SyncToHost(std::vector<scene::BodyEntity>& outBodies) override;

        /** @brief Downloads GPU ADM grids and computes Alcubierre GR field, York expansion, and WEC diagnostics. */
        [[nodiscard]] bool ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) override;

        /** @brief Downloads the 2D spatial metric distortion heatmap $|1 + g_{00}(x,y)| = \beta_s^2 f(r_s)^2$. */
        [[nodiscard]] bool FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) override;

        /** @brief Returns `SimulationDomain::FieldGrid2D`. */
        [[nodiscard]] scene::SimulationDomain GetDomain() const noexcept override {
            return scene::SimulationDomain::FieldGrid2D;
        }

        [[nodiscard]] bool IsInitialized() const noexcept override { return m_initialized; }

        [[nodiscard]] scene::ModelId GetModelId() const noexcept override {
            return scene::ModelId::MainstreamAlcubierreGR;
        }

        [[nodiscard]] const char* GetSolverName() const noexcept override {
            return "Mainstream::AlcubierreGR (Alcubierre 1994 3+1 ADM Warp Metric 2D Slice, FP64 CUDA)";
        }

        [[nodiscard]] scene::PhysicsProfileType GetProfileType() const noexcept override {
            return scene::PhysicsProfileType::Mainstream;
        }

        [[nodiscard]] scene::IntegratorType GetIntegratorType() const noexcept override {
            return m_integrator;
        }

        [[nodiscard]] std::size_t GetBodyCount() const noexcept override { return m_stationaryAnchors.size(); }
        [[nodiscard]] std::uint64_t GetStepCount() const noexcept override { return m_stepCount; }
        [[nodiscard]] double GetSimulationTime() const noexcept override { return m_simulationTime; }

    private:
        [[nodiscard]] bool LaunchMetricGridKernel();
        [[nodiscard]] bool DownloadGridBuffers();
        [[nodiscard]] double ComputeActiveBubbleCenterX() const noexcept;

        compute::CUDAContext* m_context{nullptr};
        std::size_t m_streamIndex{0U};
        cudaStream_t m_stream{nullptr};
        bool m_initialized{false};

        scene::FieldGrid2DConfig m_gridConfig{};
        scene::AlcubierreGRParams m_params{};
        scene::IntegratorType m_integrator{scene::IntegratorType::VelocityVerlet};
        std::vector<scene::BodyEntity> m_stationaryAnchors;

        std::uint32_t m_width{128U};
        std::uint32_t m_height{128U};
        std::size_t m_cellCount{0U};
        double m_dx{0.25};
        double m_resolvedBubbleRadiusR{6.0};
        double m_resolvedWallSigma{1.0};

        std::uint64_t m_stepCount{0ULL};
        double m_simulationTime{0.0};

        // FP64 CUDA 2D spatial ADM metric & curvature buffers.
        compute::DeviceBuffer<double> m_visualDistortion;
        compute::DeviceBuffer<double> m_g00Grid;
        compute::DeviceBuffer<double> m_yorkExpansionGrid;
        compute::DeviceBuffer<double> m_energyDensityGrid;

        // Reusable host staging buffers.
        std::vector<double> m_hostVisual;
        std::vector<double> m_hostG00;
        std::vector<double> m_hostYorkExpansion;
        std::vector<double> m_hostEnergyDensity;
    };

} // namespace umgebung::models::mainstream
