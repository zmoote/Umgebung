/**
 * @file TitorC204FlightController.hpp
 * @brief Lightweight, CUDA-independent flight-computer state machine and telemetry
 *        controller decoupled from `TitorC204Solver` for the **GE Army Model C204
 *        Gravity Distortion Time Displacement Unit** (`C204_Operators_Manual.pdf`
 *        TMIM-200S/4005 & `CompleteTitor.pdf`).
 *
 * @details
 * Extracts all discrete operational checklists, sensor consensus voting, and
 * environmental/physiological telemetry out of the GPU metric field solver so
 * `TitorC204Solver` stays focused purely on FP64 CUDA `FieldGrid2D` evaluation,
 * buffer management, and spatial diagnostics (matching `PaisSolver` and
 * `EssonneSolver`):
 *   - **Discrete Operational Checklist:**
 *     `Standby -> VglBaselineLock -> RampUp -> TemporalTransit <-> VglPulseCheck
 *     -> ArrivalCooldown`, plus the failsafe `OriginReturnAbort` rewind state.
 *   - **Triple-Computer Borda Voting:**
 *     Evaluates fault-tolerant 3-channel gravity gradiometer consensus via
 *     `EvaluateC204BordaConsensus`, supporting degraded 2-computer operation
 *     (`simulateSingleComputerFailure`) and automatic abort on bus loss or VGL
 *     anomaly exceeding `vglFaultThreshold`.
 *   - **Environmental & Optical Telemetry:**
 *     Tracks finite trapped-air-pocket cabin oxygen depletion & carbon sensor
 *     alerts, exterior hull temperature (`100–120 F` in transit), 240-second VGL
 *     pulse timers (`54,000 C` budget), cumulative worldline divergence, and
 *     timer-based optical phase flags (`1 s` rainbow lensing + UV burst followed
 *     by total exterior optical blackout).
 *
 * @note Pure C++20 with zero CUDA or GUI dependencies; independently unit-testable
 *       on CPU and embedded cleanly by `TitorC204Solver`.
 */

#pragma once

#include "umgebung/models/IPhysicsSolver.hpp"
#include "umgebung/models/thinkers/TitorC204Model.hpp"
#include "umgebung/scene/PhysicsProfile.hpp"

#include <cstdint>
#include <string>

namespace umgebung::models::thinkers {

    /**
     * @struct C204FlightTelemetry
     * @brief Immutable snapshot of all GE C204 onboard flight-computer state,
     *        Borda/VGL diagnostics, environmental life-support readings, and
     *        optical phase flags produced by `TitorC204FlightController`.
     */
    struct C204FlightTelemetry {
        /** @brief Active discrete phase in the C204 operational checklist. */
        C204OperationalState state{C204OperationalState::Standby};

        /** @brief Smooth field ramp envelope $u_{\text{ramp}} \in [0, 1]$ fed into the GPU metric kernel. */
        double rampFraction{0.0};

        /** @brief Elapsed pilot proper seconds inside the current operational state. */
        double stateTimerSec{0.0};

        /** @brief Elapsed pilot proper seconds since the last 240-second VGL pulse check. */
        double vglTimerSec{0.0};

        /** @brief Seconds remaining until the next scheduled VGL gravity re-lock pulse. */
        double vglNextCheckCountdownSec{c204::kVglIntervalSec};

        /** @brief Smooth bell-curve $[0, 1]$ VGL re-synchronization pulse envelope active strictly during `VglPulseCheck`. */
        double vglPulseEnvelope{0.0};

        /** @brief Cumulative count of completed 240-second VGL gravity pulse checks. */
        std::uint64_t vglCheckCount{0ULL};

        /** @brief Cumulative VGL electrical charge consumed across completed pulses (Coulombs). */
        double vglExpendedChargeCoulombs{0.0};

        /** @brief Remaining VGL electrical charge budget out of `54,000 C` (Coulombs). */
        double vglRemainingChargeCoulombs{c204::kVglTotalCoulombs};

        /** @brief True when remaining VGL budget drops to $\le 20\%$ ($\le 10{,}800\,\text{C}$). */
        bool vglBudgetWarning{false};

        /** @brief True when the `54,000 C` VGL charge budget is fully exhausted ($\ge 10$ pulses / 40 min). */
        bool vglBudgetExhausted{false};

        /** @brief Latest pairwise consensus spread across active Borda navigation computers. */
        double bordaConsensusSpread{0.0};

        /** @brief Active directional electron-injection charge $Q_{\text{eff}}$ in Coulombs (`-25%` when forward). */
        double effectiveChargeCoulombs{c204::kCharge100PctCoulombs};

        /** @brief Cumulative electrical charge expended (drive + VGL pulses) in Coulombs. */
        double expendedChargeCoulombs{0.0};

        /** @brief Active wave penetration rate in external years per pilot proper hour (`3.4 / 6.2 / 10.0`). */
        double penetrationRateYrsPerHr{c204::kRate100PctYrsPerHr};

        /** @brief Dimensionless temporal coordinate velocity $v_t = |dt_{\text{ext}} / d\tau_{\text{pilot}}|$ (`87,660 s/s` at 100%). */
        double timeVelocitySecPerSec{87660.0};

        /** @brief Signed temporal displacement elapsed from departure in years. */
        double elapsedDisplacedYears{0.0};

        /** @brief Current external worldline calendar year (e.g., `2036.0 -> 1975.0`). */
        double currentWorldlineYear{2036.0};

        /** @brief Cumulative estimated worldline divergence percentage (`~1% / 60 yrs` + VGL/Borda drift). */
        double worldlineDivergencePct{0.0};

        /** @brief Trapped air-pocket cabin oxygen remaining percentage (`0..100%`). */
        double cabinOxygenPct{100.0};

        /** @brief Exterior vehicle hull temperature in degrees Fahrenheit (`72 F` ambient, `100–120 F` transit). */
        double exteriorTempF{c204::kAmbientTempF};

        /** @brief True when finite cabin air-pocket depletion triggers the carbon sensor alert (`O2 < 25%`). */
        bool carbonSensorAlert{false};

        /** @brief True during rainbow gravitational lensing & UV blueshift (driven by GPU null geodesics when active). */
        bool uvBurstActive{false};

        /** @brief True once the optical trapping horizon closes into complete exterior optical blackout. */
        bool opticalBlackoutActive{false};

        /** @brief Latest GPU 3D null-geodesic ray-tracing summary driving physical optical phases (`valid == false` in standalone CPU mode). */
        C204GeodesicOpticalSummary geodesicOptics{};

        /** @brief True if the Automatic Origin Return failsafe was triggered. */
        bool originReturnTriggered{false};

        /** @brief True when traveling forward in time (`targetDisplacementYears > 0`). */
        bool isForwardTravel{false};

        /** @brief Diagnostic explanation when `originReturnTriggered == true`. */
        std::string abortReason;

        /** @brief Human-readable optical horizon phase description. */
        std::string opticalPhase{"Normal Exterior Visibility"};
    };

    /**
     * @class TitorC204FlightController
     * @brief Standalone CPU flight-computer state machine for the GE Army Model C204.
     *
     * @details
     * Encapsulates the discrete checklist transitions, triple-computer Borda
     * voting, payload/VGL Automatic Origin Return failsafes, cabin O2 depletion,
     * hull temperature profile, and optical UV-burst/blackout timing cleanly
     * outside `TitorC204Solver`.
     */
    class TitorC204FlightController final {
    public:
        /** @brief Constructs an uninitialized controller in `C204OperationalState::Standby`. */
        TitorC204FlightController() = default;

        /**
         * @brief Resets the flight computer to departure conditions using `params`
         *        and enforces the verbatim pre-flight gross payload check (`<= 2500 kg`).
         *
         * @details
         * If `params.payloadMassKg > c204::kMaxPayloadMassKg`, immediately enters
         * `C204OperationalState::OriginReturnAbort` and sets `originReturnTriggered = true`.
         * Otherwise initializes into `initialState` (default `VglBaselineLock`, or
         * `Standby` when testing the full pre-flight ignition sequence).
         *
         * @param params Validated `scene::TitorC204Params` mission configuration.
         * @param initialState Starting nominal phase when pre-flight checks pass.
         */
        void Reset(
            const scene::TitorC204Params& params,
            C204OperationalState initialState = C204OperationalState::VglBaselineLock
        );

        /**
         * @brief Advances the operational state machine, Borda voting, life-support
         *        O2 depletion, hull temperature, and optical flags by `dt` pilot proper seconds.
         *
         * @param dt Pilot proper time increment $\Delta \tau$ in seconds (magnitude used).
         * @param simTime Current simulation proper time $t$ (s) used for Borda sensor jitter sampling.
         */
        void Step(double dt, double simTime);

        /**
         * @brief Manually triggers the Automatic Origin Return failsafe with `reason`.
         *
         * @param reason Human-readable explanation recorded into telemetry & diagnostics.
         */
        void TriggerOriginReturnAbort(std::string reason);

        /**
         * @brief Updates optical UV-burst and blackout states physically from the Pass 4
         *        GPU 3D null-geodesic ray-tracing summary (`TraceTitorC204NullGeodesicsKernel`),
         *        replacing timer-driven optical triggers whenever `summary.valid == true`.
         *
         * @details
         *   - Triggers **Total Optical Blackout** (`opticalBlackoutActive = true`) dynamically
         *     when escaping outward null geodesics fall to `<= kGeodesicBlackoutEscapeThreshold`
         *     (all rays trapped at/inside the Null Time Event Horizon $g_{00} = 0$).
         *   - Triggers **Rainbow Lensing + UV Blueshift** (`uvBurstActive = true`) dynamically
         *     when rays still escape and peak gravitational/ergospheric blueshift meets or
         *     exceeds `kGeodesicUvBlueshiftThreshold` (`>= 2.2x`).
         *
         * @param summary Ray-tracing summary computed from the cabin probe $(x_{\text{cabin}}, 0, 0)$.
         */
        void ApplyGeodesicOpticalTelemetry(const C204GeodesicOpticalSummary& summary) noexcept;

        /**
         * @brief Returns a complete value snapshot of the current flight-computer telemetry.
         *
         * @return Populated `C204FlightTelemetry` record.
         */
        [[nodiscard]] C204FlightTelemetry GetTelemetry() const;

        /**
         * @brief Populates all C204 flight-computer, Borda/VGL, environmental, and optical
         *        fields on `outDiagnostics` (leaving GPU spatial metric fields to `TitorC204Solver`).
         *
         * @param outDiagnostics Destination `SolverDiagnostics` record to populate.
         */
        void PopulateDiagnostics(SolverDiagnostics& outDiagnostics) const;

        /** @brief Returns the active discrete operational checklist phase. */
        [[nodiscard]] C204OperationalState GetState() const noexcept { return m_state; }

        /** @brief Returns the smooth $[0, 1]$ field ramp envelope for GPU kernel scaling. */
        [[nodiscard]] double GetRampFraction() const noexcept { return m_rampFraction; }

        /** @brief Returns the normalized power fraction $P/100 \in [0, 1]$ for GPU kernel scaling. */
        [[nodiscard]] double GetPowerFraction() const noexcept;

        /** @brief Returns the smooth $[0, 1]$ VGL re-synchronization pulse envelope active during `VglPulseCheck`. */
        [[nodiscard]] double GetVglPulseEnvelope() const noexcept;

        /** @brief Returns `true` when the mission displaces forward in time ($\Delta t > 0$). */
        [[nodiscard]] bool IsForwardTravel() const noexcept { return m_isForwardTravel; }

        /** @brief Returns `true` when Automatic Origin Return has been triggered. */
        [[nodiscard]] bool IsOriginReturnTriggered() const noexcept { return m_originReturnTriggered; }

        /** @brief Returns the active directional electron-injection charge in Coulombs. */
        [[nodiscard]] double GetEffectiveChargeCoulombs() const noexcept { return m_effectiveChargeCoulombs; }

        /** @brief Returns the active wave penetration rate in years/hour. */
        [[nodiscard]] double GetPenetrationRateYrsPerHr() const noexcept { return m_penetrationRateYrsPerHr; }

        /** @brief Returns the exterior hull temperature in degrees Fahrenheit. */
        [[nodiscard]] double GetExteriorTempF() const noexcept { return m_exteriorTempF; }

        /** @brief Returns the human-readable optical horizon phase label. */
        [[nodiscard]] std::string GetOpticalPhase() const;

    private:
        /** @brief Recomputes directional charge, penetration rate, and temporal coordinate velocity from `m_params`. */
        void RefreshCalibratedRates() noexcept;

        scene::TitorC204Params m_params{};

        C204OperationalState m_state{C204OperationalState::Standby};
        double m_rampFraction{0.0};
        double m_stateTimerSec{0.0};
        double m_vglTimerSec{0.0};
        std::uint64_t m_vglCheckCount{0ULL};
        double m_vglExpendedChargeCoulombs{0.0};
        double m_vglRemainingChargeCoulombs{c204::kVglTotalCoulombs};
        bool m_vglBudgetWarning{false};
        bool m_vglBudgetExhausted{false};
        double m_bordaConsensusSpread{0.0};
        double m_effectiveChargeCoulombs{c204::kCharge100PctCoulombs};
        double m_expendedChargeCoulombs{0.0};
        double m_penetrationRateYrsPerHr{c204::kRate100PctYrsPerHr};
        double m_timeVelocitySecPerSec{87660.0};
        double m_elapsedDisplacedYears{0.0};
        double m_currentWorldlineYear{2036.0};
        double m_worldlineDivergencePct{0.0};
        double m_cabinOxygenPct{100.0};
        double m_exteriorTempF{c204::kAmbientTempF};
        bool m_carbonSensorAlert{false};
        bool m_uvBurstActive{false};
        bool m_opticalBlackoutActive{false};
        C204GeodesicOpticalSummary m_geodesicOptics{};
        bool m_originReturnTriggered{false};
        bool m_isForwardTravel{false};
        std::string m_abortReason;
    };

} // namespace umgebung::models::thinkers
