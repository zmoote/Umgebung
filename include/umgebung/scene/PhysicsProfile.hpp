/**
 * @file PhysicsProfile.hpp
 * @brief Declarative simulation scope, physical `SimulationDomain`, multi-scale
 *        tier, composable three-tier Model Registry identifiers, and per-domain /
 *        per-model parameter blocks for `.umgebung` Scenarios, Bubble Universes,
 *        and Flower of Life Multiverses.
 *
 * @details
 * Implements the `SimulationDomain` and three-tier model architecture documented
 * in `GEMINI.md`:
 *   - **Explicit Simulation Domains (`SimulationDomain`):**
 *       - `SimulationDomain::NBodyDynamics`         — Gravitational / orbital SoA dynamics
 *       - `SimulationDomain::FieldGrid2D`           — 2D CUDA spatial EM / Cavity / Torsion / Vacuum field grid
 *       - `SimulationDomain::RadialAndScaleProfile` — 1D radial horizon or logarithmic multi-scale analytical sweep
 *   - **Tier 1 — Mainstream Physics Baselines (`models/mainstream/`):**
 *       - `ModelId::MainstreamNewtonian`     (`"Mainstream::Newtonian"`)
 *       - `ModelId::MainstreamDarkMatterNFW` (`"Mainstream::DarkMatterNFW"`)
 *       - `ModelId::MainstreamMaxwellEM`     (`"Mainstream::MaxwellEM"`)
 *       - `ModelId::MainstreamSchwarzschildGR` (`"Mainstream::SchwarzschildGR"`)
 *       - `ModelId::MainstreamAlcubierreGR`  (`"Mainstream::AlcubierreGR"`)
 *   - **Tier 2 — Standalone Verbatim Thinker Modules (`models/thinkers/`):**
 *       - `ModelId::ThinkerEssonne`          (`"Thinker::Essonne"`)
 *       - `ModelId::ThinkerHaramein`         (`"Thinker::Haramein"`)
 *       - `ModelId::ThinkerPais`             (`"Thinker::Pais"`)
 *       - `ModelId::ThinkerDanaan`           (`"Thinker::Danaan"`)
 *       - `ModelId::ThinkerVogelWillis`      (`"Thinker::VogelWillis"`)
 *       - `ModelId::ThinkerTitorC204`        (`"Thinker::TitorC204"`)
 *       - `ModelId::ThinkerCollier`          (`"Thinker::Collier"`)
 *   - **Tier 3 — Combined Unified Synthesis (`models/unified/`):**
 *       - `ModelId::UnifiedSynthesis`        (`"Unified::Synthesis"`)
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace umgebung::scene {

    /**
     * @enum SimulationScope
     * @brief Explicit topological scope distinguishing standalone Scenarios from
     *        multi-scale Bubble Universes and Elena Danaan's Flower of Life Multiverse.
     */
    enum class SimulationScope : std::uint8_t {
        /** @brief Standalone computational physics experiment, device test, or benchmark. */
        Scenario = 0,
        /** @brief Multi-scale Bubble Universe delegating sub-scales to domain-appropriate sub-simulations. */
        BubbleUniverse = 1,
        /** @brief Elena Danaan / Unified Flower of Life geometric lattice of intersecting Bubble Universes & the Void. */
        FlowerOfLifeMultiverse = 2
    };

    /**
     * @enum SimulationDomain
     * @brief Explicit physical domain governing a Scenario or Bubble Universe
     *        tier so non-orbital problems are never forced into N-body orbits.
     */
    enum class SimulationDomain : std::uint8_t {
        /** @brief Gravitational / orbital particle SoA dynamics $(\mathbf{r}_i, \mathbf{v}_i, m_i)$. */
        NBodyDynamics = 0,
        /** @brief 2D CUDA spatial field grid (Maxwell FDTD EM, Pais HEEMFG cavity, Vogel/Willis 4096 Hz crystal, Essonne vacuum). */
        FieldGrid2D = 1,
        /** @brief 1D radial horizon or logarithmic multi-scale analytical sweep (Schwarzschild GR, Haramein PSU, Essonne horizon). */
        RadialAndScaleProfile = 2
    };

    /** @brief Bitmask type encoding the set of `SimulationDomain`s a model physically supports. */
    using SimulationDomainMask = std::uint32_t;

    /** @brief Bitmask flag for `SimulationDomain::NBodyDynamics`. */
    inline constexpr SimulationDomainMask kDomainNBodyDynamics = (1U << 0U);

    /** @brief Bitmask flag for `SimulationDomain::FieldGrid2D`. */
    inline constexpr SimulationDomainMask kDomainFieldGrid2D = (1U << 1U);

    /** @brief Bitmask flag for `SimulationDomain::RadialAndScaleProfile`. */
    inline constexpr SimulationDomainMask kDomainRadialAndScaleProfile = (1U << 2U);

    /** @brief Converts a `SimulationDomain` enumerator to its single-bit `SimulationDomainMask`. */
    [[nodiscard]] constexpr SimulationDomainMask DomainToMask(SimulationDomain domain) noexcept {
        switch (domain) {
            case SimulationDomain::NBodyDynamics:         return kDomainNBodyDynamics;
            case SimulationDomain::FieldGrid2D:           return kDomainFieldGrid2D;
            case SimulationDomain::RadialAndScaleProfile: return kDomainRadialAndScaleProfile;
        }
        return kDomainNBodyDynamics;
    }

    /** @brief Returns `true` when `mask` includes `domain`. */
    [[nodiscard]] constexpr bool MaskSupportsDomain(
        SimulationDomainMask mask,
        SimulationDomain domain
    ) noexcept {
        return (mask & DomainToMask(domain)) != 0U;
    }

    /**
     * @enum ScaleTier
     * @brief Multi-scale ontological hierarchy level supporting cosmological-to-subatomic zoom.
     */
    enum class ScaleTier : std::uint8_t {
        Multiverse = 0,
        BubbleUniverse = 1,
        Galaxy = 2,
        StarSystem = 3,
        Planet = 4,
        EntityOrDevice = 5,
        Atom = 6,
        SubatomicPSU = 7
    };

    /**
     * @enum PhysicsProfileType
     * @brief Broad theoretical category retained for schema clarity and backwards compatibility.
     */
    enum class PhysicsProfileType : std::uint8_t {
        Mainstream = 0,
        Unified = 1,
        Custom = 2
    };

    /**
     * @enum ModelId
     * @brief Canonical identifier for every concrete solver registered in
     *        `umgebung::models::ModelRegistry`.
     */
    enum class ModelId : std::uint8_t {
        // Tier 1: Mainstream Physics Baselines
        MainstreamNewtonian = 0,
        MainstreamDarkMatterNFW = 1,
        MainstreamMaxwellEM = 8,
        MainstreamSchwarzschildGR = 9,
        MainstreamAlcubierreGR = 11,

        // Tier 2: Standalone Verbatim Thinker Modules
        ThinkerEssonne = 2,
        ThinkerHaramein = 3,
        ThinkerPais = 4,
        ThinkerDanaan = 5,
        ThinkerVogelWillis = 6,
        ThinkerTitorC204 = 10,
        ThinkerCollier = 12,

        // Tier 3: Combined Unified Synthesis
        UnifiedSynthesis = 7
    };

    /**
     * @enum IntegratorType
     * @brief Numerical time-integration scheme selected for dynamical evolution.
     */
    enum class IntegratorType : std::uint8_t {
        /** @brief 2nd-order symplectic, time-reversible Kick-Drift-Kick Velocity Verlet (or leapfrog Yee FDTD). */
        VelocityVerlet = 0,
        /** @brief 1st-order explicit Euler integrator (non-symplectic pedagogical baseline). */
        EulerExplicit = 1
    };

    /**
     * @struct FieldGrid2DConfig
     * @brief Configuration for `SimulationDomain::FieldGrid2D` GPU spatial field
     *        solvers (2D TMz FDTD EM cavities, Pais HEEMFG, Vogel/Willis 4096 Hz
     *        Phryll crystal cavity, and Essonne 2D vacuum pressure fields).
     */
    struct FieldGrid2DConfig {
        /** @brief Number of grid cells along the X axis (default `128`). */
        std::uint32_t gridWidth{128U};

        /** @brief Number of grid cells along the Y axis (default `128`). */
        std::uint32_t gridHeight{128U};

        /** @brief Physical half-extent $L > 0$ so coordinates span $[-L, +L] \times [-L, +L]$. */
        double domainHalfExtent{2.0};

        /** @brief Characteristic wave/propagation speed $c_{\text{grid}} > 0$ in grid units (governs 2D CFL bound). */
        double waveSpeed{1.0};

        /** @brief Normalized cavity excitation frequency $\omega_{\text{drive}} / (2\pi)$ in grid time units. */
        double sourceFrequency{1.5};

        /** @brief Mild boundary sponge / cavity dissipation factor $\gamma \ge 0$. */
        double dampingCoeff{0.002};

        /** @brief Human-readable label describing the visualized primary field quantity. */
        std::string fieldQuantityLabel{"|S| / Field Amplitude"};
    };

    /**
     * @struct RadialScaleConfig
     * @brief Configuration for `SimulationDomain::RadialAndScaleProfile` 1D radial
     *        horizon or logarithmic multi-scale analytical sweeps.
     */
    struct RadialScaleConfig {
        /** @brief Number of evaluated sample points along the sweep axis (default `256`). */
        std::uint32_t sampleCount{256U};

        /** @brief Minimum sweep coordinate (radius $r_{\min}$ in meters or $r/R_s$). */
        double rangeMin{0.05};

        /** @brief Maximum sweep coordinate (radius $r_{\max}$ in meters or $r/R_s$). */
        double rangeMax{5.0};

        /** @brief When `true`, sample points are logarithmically spaced across `[rangeMin, rangeMax]`. */
        bool logarithmicScale{false};

        /** @brief Reference Schwarzschild radius $R_s > 0$ for horizon / vacuum-pressure sweeps. */
        double referenceSchwarzschildRadius{1.0};

        /** @brief Reference homogeneous body radius $R > 0$ (e.g., `1.5 * R_s` for Essonne `8052.pdf` Eq. 39). */
        double referenceBodyRadius{1.5};

        /** @brief Sweep family selector: `"HolographicMassScale"` or `"VacuumHorizon"`. */
        std::string sweepKind{"VacuumHorizon"};

        /** @brief Horizontal axis label for plotter and JSON telemetry. */
        std::string xAxisLabel{"r / R_s"};

        /** @brief Vertical axis label for plotter and JSON telemetry. */
        std::string yAxisLabel{"P(r)/P_0 and c'(r)/c"};
    };

    /**
     * @struct MainstreamGravityParams
     * @brief Governing parameters for textbook Newtonian pairwise N-body gravity.
     */
    struct MainstreamGravityParams {
        double gravitationalConstant{6.67430e-11};
        double softeningLength{0.0};
    };

    /**
     * @struct DarkMatterNFWParams
     * @brief Navarro-Frenk-White (NFW, 1996/1997) spherical dark matter halo baseline parameters.
     */
    struct DarkMatterNFWParams {
        double characteristicDensityRho0{0.0};
        double scaleRadiusRs{2.0};
    };

    /**
     * @struct AlcubierreGRParams
     * @brief Textbook Miguel Alcubierre (Class. Quantum Grav. 11, 1994, L73–L77)
     *        3+1 ADM warp-drive metric parameters for the `Mainstream::AlcubierreGR`
     *        2D equatorial slice (`SimulationDomain::FieldGrid2D`) baseline solver.
     *
     * @details
     * Governs the exact ADM warp bubble metric
     * $ds^2 = -c^2 dt^2 + (dx - v_s f(r_s) c\,dt)^2 + dy^2 + dz^2$ with unit lapse
     * $\alpha \equiv 1$ and shift vector $\beta^x = -v_s f(r_s)$ where
     * $f(r_s) = [\tanh(\sigma(r_s + R)) - \tanh(\sigma(r_s - R))] / [2\tanh(\sigma R)]$.
     */
    struct AlcubierreGRParams {
        /** @brief Warp bubble radius $R$ in meters (`<= 0.0` auto-fits `0.4 * domainHalfExtent`). */
        double bubbleRadiusR{0.0};

        /** @brief Bubble wall steepness parameter $\sigma > 0$ in $\text{m}^{-1}$ (Alcubierre 1994 Eq. 8). */
        double wallSteepnessSigma{1.0};

        /** @brief Dimensionless bubble shift speed $\beta_s = v_s / c$ (`> 1` yields superluminal $g_{00} > 0$ interior). */
        double warpVelocityBeta{1.25};

        /** @brief Initial longitudinal bubble center $x_s(0)$ in meters. */
        double centerOffsetXM{0.0};

        /** @brief If `true`, translates bubble center along $+x$ at speed $\beta_s$ grid-units/s; `false` holds stationary A/B slice. */
        bool propagateBubble{false};
    };

    /**
     * @struct HarameinParams
     * @brief Verbatim parameters for `Thinker::Haramein` (`Haramein342013PRRI3363.pdf` & spacetime torque).
     */
    struct HarameinParams {
        double harmonicVacuumDensity{5.155e96};
        double spacetimeTorqueOmegaZ{0.0};
    };

    /**
     * @struct PaisHeemfgParams
     * @brief Verbatim parameters for `Thinker::Pais` (`US10144532.pdf` Eq. 1–2 HEEMFG cavity).
     */
    struct PaisHeemfgParams {
        double geometricFactor{1.0};
        double surfaceChargeDensity{0.0};
        double rotationRadius{2.0};
        double angularFrequencyRadS{0.0};
        double vibrationAmplitude{0.0};
        double vibrationFrequencyHz{0.0};
        double translationSpeed{0.0};
        double inertialReductionCoupling{0.0};
    };

    /**
     * @struct VogelWillisCrystalParams
     * @brief Verbatim parameters for `Thinker::VogelWillis` (`PhryllGenInstructions.pdf`).
     */
    struct VogelWillisCrystalParams {
        double torsionCoilFrequencyHz{4096.0};
        double driveVoltageV{20.0};
        double baseTerminationAngleDeg{51.84};
        double topTerminationAngleDeg{60.0};
        double saturationThreshold{1000.0};
        double phryllCoupling{0.0};
    };

    /**
     * @struct TitorC204Params
     * @brief Verbatim hardware specifications, operational mission settings, and
     *        calibrated 3+1 ADM Effective Phenomenological Metric parameters for
     *        `Thinker::TitorC204` (`C204_Operators_Manual.pdf` TMIM-200S/4005,
     *        `CompleteTitor.pdf`, Pohlman `US 2006/0073976 A1`, & Tipler 1974).
     */
    struct TitorC204Params {
        /** @brief Electron injection matrix power setting in percent (`50.0`, `75.0`, or `100.0`). */
        double powerLevelPercent{100.0};

        /** @brief Explicit electron injection charge in Coulombs (`0.0` = auto-derive from power level: `126k / 201.6k / 288k C`). */
        double injectedChargeCoulombs{288000.0};

        /** @brief Target temporal displacement in years (negative = past, e.g. `-61.0` for `2036 -> 1975`). */
        double targetDisplacementYears{-61.0};

        /** @brief Departure calendar year on origin worldline (default `2036.0`). */
        double departureYear{2036.0};

        /** @brief Gross loaded mass (vehicle + `225 kg` C204 unit + crew; manual limit `<= 2500.0 kg`). */
        double payloadMassKg{1850.0};

        /** @brief Centered loading envelope longitudinal semi-axis $a$ (`11.0 m` => `22 m` total length). */
        double envelopeHalfLengthA{11.0};

        /** @brief Centered loading envelope lateral semi-axis $b$ (`3.0 m` => `6 m` total width). */
        double envelopeHalfWidthB{3.0};

        /** @brief Centered loading envelope vertical semi-axis $c$ (`3.0 m` => `6 m` vertical safe distance). */
        double envelopeHalfHeightC{3.0};

        /** @brief Asymmetric longitudinal envelope center shift $x_{\text{offset}}$ (`+1.5 m`: `8 m` rear, `11 m` forward). */
        double envelopeOffsetXM{1.5};

        /** @brief Figure 2 Item 7: Mass offset distance forward of the dual singularities (`5.0 m`). */
        double massOffsetM{5.0};

        /** @brief Lateral separation between the Drive and Steering micro-singularities (`0.48 m` chassis width). */
        double singularitySpacingM{0.48};

        /** @brief Pilot cabin distance forward of the C204 singularity housing (`1.8 m`, yielding `1.5–2.0 G`). */
        double cabinProbeDistanceM{1.8};

        /** @brief Calibrated Tipler sinusoid spatial wavelength $\lambda_{\text{Tipler}}$ (m) defining concentric horizons. */
        double tiplerWavelengthM{3.84};

        /** @brief Radial exponential damping scale $\sigma_{\text{damp}}$ (m) for the Tipler lapse oscillation. */
        double dampingScaleM{6.5};

        /** @brief Van Den Broeck / Alcubierre bubble wall transition steepness $\sigma_{\text{wall}}$. */
        double wallSteepnessSigma{4.0};

        /** @brief Figure 2 Item 5: Rearward X-ray radiation venting cone arc (`170.0 deg`). */
        double xrayVentConeDeg{170.0};

        /** @brief Variable Gravity Lock (VGL) baseline gravity sampling interval (`240.0 s`). */
        double vglCheckIntervalSec{240.0};

        /** @brief Variable Gravity Lock (VGL) total electrical charge budget (`54000.0 C`). */
        double vglChargeBudgetCoulombs{54000.0};

        /** @brief Maximum tolerable VGL gravity anomaly before Automatic Origin Return triggers. */
        double vglFaultThreshold{0.15};

        /** @brief Optional injectable gravity gradient anomaly (`0.0` nominal; `> vglFaultThreshold` tests automatic abort). */
        double simulatedVglAnomaly{0.0};

        /** @brief Duration of countdown + field ramp-up phase in pilot proper seconds (includes `1.0 s` rainbow/UV burst). */
        double rampUpDurationSec{10.0};

        /** @brief Dimensionless Kerr-Newman spin parameter $a/M$ of the dual rotating micro-singularities. */
        double kerrSpinParam{0.92};

        /** @brief Dimensionless Kerr-Newman electric charge parameter $Q/M$ ($a^2 + Q^2 > 1$ super-extremal regime). */
        double kerrChargeParam{0.45};

        /** @brief Supercritical Tipler rotating-cylinder causality parameter $aR > 0.5$ (default `0.75`). */
        double tiplerCylinderParamAR{0.75};

        /** @brief Optional fault test flag simulating 1 of 3 navigation computers offline (Borda redundancy test). */
        bool simulateSingleComputerFailure{false};

        /**
         * @brief Vertical grid depth $N_z$ for the true 3D FP64 CUDA metric & ADM volume
         *        (default `17` planes across $[-z_{\text{half}}, +z_{\text{half}}]$ so plane `Nz/2`
         *        lies exactly on the equatorial plane $z = 0$).
         */
        std::uint32_t gridDepthZ{17U};

        /**
         * @brief Vertical physical half-extent $z_{\text{half}}$ (m) of the 3D CUDA volume
         *        (default `4.0 m`, spanning $[-4\,\text{m}, +4\,\text{m}]$ to enclose the full
         *        $6\,\text{m}$ C204 vertical safe envelope with flat exterior margin).
         */
        double gridHalfExtentZM{4.0};

        /**
         * @brief Configurable vertical visualization & ground-plane slice coordinate $z_{\text{slice}}$ (m).
         *        Defaults to `0.0 m` (equatorial cabin plane); set to `-0.85 m` (ground plane under
         *        the truck bed) to directly inspect the ground-plane ergosphere intersection
         *        ($g_{00}^{\text{eff}} = 0$) and front/rear negative vs. central positive scoop lobes.
         */
        double sliceZM{0.0};

        /**
         * @brief Reference ground-plane height $z_{\text{ground}}$ (m) beneath the C204 chassis
         *        evaluated for soil-scoop ergosphere lobe diagnostics (default `-0.85 m`).
         */
        double groundPlaneZM{-0.85};

        /**
         * @brief Horizontal spin-axis azimuth $\psi_{\text{steer}}$ (degrees in the $xy$-plane)
         *        for the Steering Singularity (`HORZ / OVER-UNDER`). Default `90.0 deg` aligns
         *        $\hat{\mathbf{n}}_{\text{horiz}} = \hat{\mathbf{y}}$ perpendicular to both the
         *        vertical Drive spin axis $\hat{\mathbf{z}}$ and forward vehicle axis $\hat{\mathbf{x}}$.
         */
        double steeringSpinAzimuthDeg{90.0};

        /**
         * @brief When `true` (default), exhausting the `54,000 C` VGL electrical charge budget
         *        (10 pulses / 40 minutes of transit) raises a warning and triggers
         *        `C204OperationalState::OriginReturnAbort`. Set `false` only for auxiliary-capacitor
         *        endurance tests (e.g., multi-hour cabin O2 depletion sweeps).
         */
        bool enforceVglBudgetAbort{true};

        /**
         * @brief When `true` (default), executes the Pass 4 CUDA 3D null-geodesic ray-tracing
         *        kernel from the cabin probe $(x_{\text{cabin}}, 0, 0)$ to trigger rainbow/UV
         *        blueshift and optical blackout dynamically from the metric grid.
         */
        bool enableGeodesicRayTracing{true};
    };

    /**
     * @struct CollierParams
     * @brief Configuration parameters for `Thinker::Collier` (**Alex Collier**'s
     *        Andromedan 6S+3T cosmology, 11+1 creational densities, color-sound
     *        spectrum, 12th-density black-hole emanation, and 10% collective
     *        coherence shift threshold).
     */
    struct CollierParams {
        /** @brief Observer vibrational density $\rho_{\text{obs}} \in [1, 12]$ parameterizing 9D $\to$ 3D projection. */
        double observerDensity{3.0};

        /** @brief Observer 3D temporal axis $\mathbf{n}_t = (n_{t1}, n_{t2}, n_{t3})$ (normalized internally). */
        std::array<double, 3> temporalAxis{1.0, 0.0, 0.0};

        /** @brief Space-time mixing angle $\theta_{\text{ST}}$ (radians) coupling higher space $(x_4..x_6)$ and time $(t_1..t_3)$. */
        double spaceTimeMixingAngle{0.0};

        /** @brief 12th-density black-hole emanation forcing strength $S_{12} \ge 0$ driving upward density drift. */
        double blackHoleEmanationStrength{0.25};

        /** @brief Collective coherent-population threshold $\eta_{\text{crit}} \in [0, 1]$ (default `0.10`, i.e. 10%). */
        double collectiveIntentThreshold{0.10};

        /** @brief Exponential coupling $\alpha_c$ in $c_{\text{eff}}(\rho, \kappa) = c_0 \exp(\alpha_c \kappa (\rho - 3))$. */
        double cScalingAlpha{0.15};

        /** @brief Per-entity consciousness coherence threshold $\kappa_{\text{intent}} \in [0, 1]$ for counting toward $f_{\text{coh}}$. */
        double intentCoherenceThreshold{0.75};

        /** @brief Intent-driven modulation strength $\beta_{\text{intent}} \ge 0$ for $\mathbb{R}^6$ gravitational/cohesive acceleration. */
        double intentCohesionCoupling{0.15};

        /** @brief Angular rotation rate (rad / affine unit) steering $\mathbf{u}_t$ toward the new probable reality stream once $f_{\text{coh}} \ge \eta_{\text{crit}}$. */
        double phaseLockAngularRate{0.35};

        /** @brief Rate at which 12th-density emanation entrains entity consciousness coherence $\kappa_i \to 1$. */
        double coherenceGrowthRate{0.12};

        /** @brief Amplitude scale used to deterministically seed higher spatial dimensions $(x_4, x_5, x_6)$ at `Initialize()`. */
        double higherDimSeedScale{0.25};

        /**
         * @brief 2D GPU simulation mode selector for `SimulationDomain::FieldGrid2D`:
         *        `"BlackHole12DPhaseGrid"` (12D aquamarine emanation + fear sacks + 10% phase cascade)
         *        or `"HollowPlanetGravitySlice"` (1 THz solar radiation hollow-planet cross-section).
         */
        std::string fieldMode{"BlackHole12DPhaseGrid"};

        /** @brief Hollow-planet outer radius $R_{\text{outer}}$ in miles (verbatim Earth default `3959.0 mi`). */
        double hollowOuterRadiusMiles{3959.0};

        /** @brief Verbatim zero-gravity shell null depth $d_{\text{null}} \in [700, 729]\,\text{mi}$ (default `715.0 mi`). */
        double hollowShellNullDepthMiles{715.0};

        /** @brief Celestial body diameter in miles for the verbatim `29.3 mi` 1 THz gravity gate (`<= 0` auto-uses `2 * hollowOuterRadiusMiles`). */
        double bodyDiameterMiles{0.0};

        /** @brief Coupling rate at which fear-bound pockets ($\kappa < 0.5$) resist 12D emanation and "gain weight". */
        double fearWeightCoupling{0.45};

        /** @brief Invisible membrane intent threshold $I_{\text{crit}}$ required to condense electrons into physicality. */
        double membraneIntentBarrier{0.35};

        /** @brief Autocatalytic feedback coupling $\gamma_{\text{fb}}$ ("joyful song" tug-of-war pulling denser matter across the membrane). */
        double membraneAutocatalyticFeedback{0.25};
    };

    /**
     * @struct UnifiedFieldParams
     * @brief Composable parameter bag carrying Essonne, Haramein, Pais, Danaan,
     *        Vogel/Willis, John Titor C204, and Alex Collier parameters cleanly within `.umgebung` files.
     */
    struct UnifiedFieldParams {
        double harmonicVacuumDensity{5.155e96};
        HarameinParams haramein{};

        double referenceLightSpeed{299792458.0};
        bool aetherVortexEnabled{false};
        double aetherVortexCriticalRadius{1.0};
        double aetherVortexScaleHeight{1.0};
        double aetherVortexVerticalFieldGz{0.0};

        PaisHeemfgParams pais{};

        double loveBindingCoupling{0.0};
        double phryllFieldAmplitude{0.0};
        double baseVibrationalDensity{3.0};
        bool nonLinearTimeEnabled{false};

        VogelWillisCrystalParams vogelWillis{};
        TitorC204Params titorC204{};
        CollierParams collier{};
    };

    /**
     * @struct PhysicsProfileConfig
     * @brief Complete declarative physics configuration embedded in a Scenario or Bubble Universe.
     */
    struct PhysicsProfileConfig {
        PhysicsProfileType type{PhysicsProfileType::Mainstream};
        ModelId defaultModel{ModelId::MainstreamNewtonian};
        std::string recommendedCompareModel;
        IntegratorType integrator{IntegratorType::VelocityVerlet};
        std::string unitSystem{"Normalized"};
        double timestep{1.0e-3};
        std::uint64_t defaultSteps{1000ULL};

        MainstreamGravityParams mainstreamGravity{};
        DarkMatterNFWParams darkMatterNFW{};
        AlcubierreGRParams alcubierreGR{};
        FieldGrid2DConfig fieldGrid2D{};
        RadialScaleConfig radialScale{};
        UnifiedFieldParams unifiedField{};
    };

    // =========================================================================
    // String <-> Enum Serialization Helpers
    // =========================================================================

    [[nodiscard]] inline const char* SimulationScopeToString(SimulationScope scope) noexcept {
        switch (scope) {
            case SimulationScope::Scenario:               return "Scenario";
            case SimulationScope::BubbleUniverse:         return "BubbleUniverse";
            case SimulationScope::FlowerOfLifeMultiverse: return "FlowerOfLifeMultiverse";
        }
        return "Scenario";
    }

    [[nodiscard]] inline bool SimulationScopeFromString(const std::string& text, SimulationScope& outVal) noexcept {
        if (text == "Scenario" || text == "scenario") { outVal = SimulationScope::Scenario; return true; }
        if (text == "BubbleUniverse" || text == "Universe" || text == "universe" || text == "bubble_universe") {
            outVal = SimulationScope::BubbleUniverse; return true;
        }
        if (text == "FlowerOfLifeMultiverse" || text == "Multiverse" || text == "multiverse") {
            outVal = SimulationScope::FlowerOfLifeMultiverse; return true;
        }
        return false;
    }

    [[nodiscard]] inline const char* SimulationDomainToString(SimulationDomain domain) noexcept {
        switch (domain) {
            case SimulationDomain::NBodyDynamics:         return "NBodyDynamics";
            case SimulationDomain::FieldGrid2D:           return "FieldGrid2D";
            case SimulationDomain::RadialAndScaleProfile: return "RadialAndScaleProfile";
        }
        return "NBodyDynamics";
    }

    [[nodiscard]] inline bool SimulationDomainFromString(const std::string& text, SimulationDomain& outVal) noexcept {
        if (text == "NBodyDynamics" || text == "nbody" || text == "Orbital") {
            outVal = SimulationDomain::NBodyDynamics; return true;
        }
        if (text == "FieldGrid2D" || text == "field_grid_2d" || text == "EMField" || text == "CavityField") {
            outVal = SimulationDomain::FieldGrid2D; return true;
        }
        if (text == "RadialAndScaleProfile" || text == "radial_scale" || text == "ScaleSweep") {
            outVal = SimulationDomain::RadialAndScaleProfile; return true;
        }
        return false;
    }

    [[nodiscard]] inline const char* ScaleTierToString(ScaleTier tier) noexcept {
        switch (tier) {
            case ScaleTier::Multiverse:     return "Multiverse";
            case ScaleTier::BubbleUniverse: return "BubbleUniverse";
            case ScaleTier::Galaxy:         return "Galaxy";
            case ScaleTier::StarSystem:     return "StarSystem";
            case ScaleTier::Planet:         return "Planet";
            case ScaleTier::EntityOrDevice: return "EntityOrDevice";
            case ScaleTier::Atom:           return "Atom";
            case ScaleTier::SubatomicPSU:   return "SubatomicPSU";
        }
        return "StarSystem";
    }

    [[nodiscard]] inline bool ScaleTierFromString(const std::string& text, ScaleTier& outVal) noexcept {
        if (text == "Multiverse")     { outVal = ScaleTier::Multiverse; return true; }
        if (text == "BubbleUniverse") { outVal = ScaleTier::BubbleUniverse; return true; }
        if (text == "Galaxy")         { outVal = ScaleTier::Galaxy; return true; }
        if (text == "StarSystem")     { outVal = ScaleTier::StarSystem; return true; }
        if (text == "Planet")         { outVal = ScaleTier::Planet; return true; }
        if (text == "EntityOrDevice") { outVal = ScaleTier::EntityOrDevice; return true; }
        if (text == "Atom")           { outVal = ScaleTier::Atom; return true; }
        if (text == "SubatomicPSU")   { outVal = ScaleTier::SubatomicPSU; return true; }
        return false;
    }

    [[nodiscard]] inline const char* ModelIdToString(ModelId id) noexcept {
        switch (id) {
            case ModelId::MainstreamNewtonian:       return "Mainstream::Newtonian";
            case ModelId::MainstreamDarkMatterNFW:   return "Mainstream::DarkMatterNFW";
            case ModelId::MainstreamMaxwellEM:       return "Mainstream::MaxwellEM";
            case ModelId::MainstreamSchwarzschildGR: return "Mainstream::SchwarzschildGR";
            case ModelId::MainstreamAlcubierreGR:    return "Mainstream::AlcubierreGR";
            case ModelId::ThinkerEssonne:            return "Thinker::Essonne";
            case ModelId::ThinkerHaramein:           return "Thinker::Haramein";
            case ModelId::ThinkerPais:               return "Thinker::Pais";
            case ModelId::ThinkerDanaan:             return "Thinker::Danaan";
            case ModelId::ThinkerVogelWillis:        return "Thinker::VogelWillis";
            case ModelId::ThinkerTitorC204:          return "Thinker::TitorC204";
            case ModelId::ThinkerCollier:            return "Thinker::Collier";
            case ModelId::UnifiedSynthesis:          return "Unified::Synthesis";
        }
        return "Mainstream::Newtonian";
    }

    [[nodiscard]] inline bool ModelIdFromString(const std::string& text, ModelId& outVal) noexcept {
        if (text == "Mainstream::Newtonian" || text == "newtonian" || text == "Mainstream") {
            outVal = ModelId::MainstreamNewtonian; return true;
        }
        if (text == "Mainstream::DarkMatterNFW" || text == "nfw" || text == "DarkMatterNFW") {
            outVal = ModelId::MainstreamDarkMatterNFW; return true;
        }
        if (text == "Mainstream::MaxwellEM" || text == "MaxwellEM" || text == "maxwell") {
            outVal = ModelId::MainstreamMaxwellEM; return true;
        }
        if (text == "Mainstream::SchwarzschildGR" || text == "SchwarzschildGR" || text == "schwarzschild") {
            outVal = ModelId::MainstreamSchwarzschildGR; return true;
        }
        if (text == "Mainstream::AlcubierreGR" || text == "AlcubierreGR" || text == "alcubierre" ||
            text == "Alcubierre" || text == "alcubierre_gr") {
            outVal = ModelId::MainstreamAlcubierreGR; return true;
        }
        if (text == "Thinker::Essonne" || text == "Essonne" || text == "essonne") {
            outVal = ModelId::ThinkerEssonne; return true;
        }
        if (text == "Thinker::Haramein" || text == "Haramein" || text == "haramein") {
            outVal = ModelId::ThinkerHaramein; return true;
        }
        if (text == "Thinker::Pais" || text == "Pais" || text == "pais") {
            outVal = ModelId::ThinkerPais; return true;
        }
        if (text == "Thinker::Danaan" || text == "Danaan" || text == "danaan") {
            outVal = ModelId::ThinkerDanaan; return true;
        }
        if (text == "Thinker::VogelWillis" || text == "VogelWillis" || text == "vogel_willis" || text == "Phryll") {
            outVal = ModelId::ThinkerVogelWillis; return true;
        }
        if (text == "Thinker::TitorC204" || text == "TitorC204" || text == "Titor" ||
            text == "titor" || text == "C204" || text == "c204" || text == "titor_c204") {
            outVal = ModelId::ThinkerTitorC204; return true;
        }
        if (text == "Thinker::Collier" || text == "Collier" || text == "collier" ||
            text == "AlexCollier" || text == "Andromedan") {
            outVal = ModelId::ThinkerCollier; return true;
        }
        if (text == "Unified::Synthesis" || text == "Unified" || text == "unified") {
            outVal = ModelId::UnifiedSynthesis; return true;
        }
        return false;
    }

    [[nodiscard]] inline const char* PhysicsProfileTypeToString(PhysicsProfileType type) noexcept {
        switch (type) {
            case PhysicsProfileType::Mainstream: return "Mainstream";
            case PhysicsProfileType::Unified:    return "Unified";
            case PhysicsProfileType::Custom:     return "Custom";
        }
        return "Mainstream";
    }

    [[nodiscard]] inline bool PhysicsProfileTypeFromString(
        const std::string& text,
        PhysicsProfileType& outVal
    ) noexcept {
        if (text == "Mainstream" || text == "mainstream") { outVal = PhysicsProfileType::Mainstream; return true; }
        if (text == "Unified" || text == "unified")       { outVal = PhysicsProfileType::Unified; return true; }
        if (text == "Custom" || text == "custom")         { outVal = PhysicsProfileType::Custom; return true; }
        return false;
    }

    [[nodiscard]] inline const char* IntegratorTypeToString(IntegratorType integrator) noexcept {
        switch (integrator) {
            case IntegratorType::VelocityVerlet: return "VelocityVerlet";
            case IntegratorType::EulerExplicit:  return "EulerExplicit";
        }
        return "VelocityVerlet";
    }

    [[nodiscard]] inline bool IntegratorTypeFromString(
        const std::string& text,
        IntegratorType& outVal
    ) noexcept {
        if (text == "VelocityVerlet" || text == "velocity_verlet") { outVal = IntegratorType::VelocityVerlet; return true; }
        if (text == "EulerExplicit" || text == "euler_explicit")   { outVal = IntegratorType::EulerExplicit; return true; }
        return false;
    }

} // namespace umgebung::scene
