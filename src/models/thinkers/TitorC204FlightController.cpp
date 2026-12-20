/**
 * @file TitorC204FlightController.cpp
 * @brief Implementation of the decoupled CPU flight-computer state machine
 *        `umgebung::models::thinkers::TitorC204FlightController` for the
 *        **GE Army Model C204 Gravity Distortion Time Displacement Unit**
 *        (`C204_Operators_Manual.pdf` TMIM-200S/4005 & `CompleteTitor.pdf`).
 *
 * @details
 * Implements all discrete operational checklist transitions, triple-computer
 * Borda gravity-gradiometer consensus voting, payload/VGL Automatic Origin
 * Return failsafes, trapped air-pocket O2 depletion & carbon sensor alerts,
 * exterior hull temperature dynamics, and timer-based optical flags (1-second
 * rainbow lensing + UV burst followed by total optical blackout), completely
 * decoupled from CUDA device buffers and GPU metric evaluation.
 */

#include "umgebung/models/thinkers/TitorC204FlightController.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <spdlog/spdlog.h>

namespace umgebung::models::thinkers {

    void TitorC204FlightController::RefreshCalibratedRates() noexcept {
        // Clamp active matrix power to [0, 100]% and apply Titor's verbatim
        // directional energy asymmetry (`kForwardTravelEnergyFactor = 0.75`)
        // when displacing forward in time (Delta t > 0).
        const double pPct = std::clamp(m_params.powerLevelPercent, 0.0, 100.0);
        m_isForwardTravel = (m_params.targetDisplacementYears > 0.0);

        const double baseCharge = (m_params.injectedChargeCoulombs > 0.0)
            ? m_params.injectedChargeCoulombs
            : ComputeC204ChargeForPower(pPct);

        m_effectiveChargeCoulombs = m_isForwardTravel
            ? (baseCharge * c204::kForwardTravelEnergyFactor)
            : baseCharge;
        m_penetrationRateYrsPerHr = ComputeC204PenetrationRateYrsPerHr(pPct);
        m_timeVelocitySecPerSec = ComputeC204CoordinateTimeVelocity(m_penetrationRateYrsPerHr);
    }

    void TitorC204FlightController::Reset(
        const scene::TitorC204Params& params,
        C204OperationalState initialState
    ) {
        m_params = params;
        RefreshCalibratedRates();

        // Reset all mission timers, accumulators, life-support, and optical flags.
        m_rampFraction = 0.0;
        m_stateTimerSec = 0.0;
        m_vglTimerSec = 0.0;
        m_vglCheckCount = 0ULL;
        m_bordaConsensusSpread = 0.0;
        m_expendedChargeCoulombs = 0.0;
        m_elapsedDisplacedYears = 0.0;
        m_currentWorldlineYear = m_params.departureYear;
        m_worldlineDivergencePct = 0.0;
        m_cabinOxygenPct = 100.0;
        m_exteriorTempF = c204::kAmbientTempF;
        m_carbonSensorAlert = false;
        m_uvBurstActive = false;
        m_opticalBlackoutActive = false;
        m_originReturnTriggered = false;
        m_abortReason.clear();

        // Enforce verbatim C204 pre-flight structural loading check:
        // Gross vehicle + unit + crew mass must not exceed 2,500 kg (`TMIM-200S/4005`).
        if (m_params.payloadMassKg > c204::kMaxPayloadMassKg) {
            m_state = C204OperationalState::OriginReturnAbort;
            m_originReturnTriggered = true;
            m_abortReason = "Pre-flight mass overload: payload exceeds 2500 kg C204 loading limit.";
            spdlog::warn("TitorC204FlightController: {}", m_abortReason);
        } else {
            m_state = initialState;
        }
    }

    void TitorC204FlightController::TriggerOriginReturnAbort(std::string reason) {
        m_originReturnTriggered = true;
        m_state = C204OperationalState::OriginReturnAbort;
        m_abortReason = reason.empty()
            ? std::string("Manual pilot abort: Automatic Origin Return engaged.")
            : std::move(reason);
        m_stateTimerSec = 0.0;
    }

    void TitorC204FlightController::Step(double dt, double simTime) {
        const double absDt = std::abs(dt);
        if (!std::isfinite(absDt) || absDt <= 0.0) {
            return;
        }

        m_stateTimerSec += absDt;
        RefreshCalibratedRates();

        // 1. Evaluate triple-computer Borda gravity-gradiometer consensus voting
        //    (supporting degraded 2-computer operation when `simulateSingleComputerFailure` is true).
        const double baseGravityReading = 1.0 + m_params.simulatedVglAnomaly;
        const double s0 = baseGravityReading + 0.0004 * std::sin(0.37 * simTime);
        const double s1 = baseGravityReading - 0.0003 * std::cos(0.53 * simTime);
        const double s2 = baseGravityReading + 0.0002 * std::sin(0.71 * simTime);

        double consensusGravity = 1.0;
        double bordaSpread = 0.0;
        const bool computersHealthy = EvaluateC204BordaConsensus(
            s0, s1, s2,
            true,
            true,
            !m_params.simulateSingleComputerFailure,
            consensusGravity,
            bordaSpread
        );
        m_bordaConsensusSpread = bordaSpread;

        // 2. Enforce hard Automatic Origin Return failsafes (`TMIM-200S/4005`).
        if (!m_originReturnTriggered) {
            if (m_params.payloadMassKg > c204::kMaxPayloadMassKg) {
                m_originReturnTriggered = true;
                m_state = C204OperationalState::OriginReturnAbort;
                m_abortReason = "Payload mass exceeds 2500 kg C204 structural loading limit.";
            } else if (!computersHealthy) {
                m_originReturnTriggered = true;
                m_state = C204OperationalState::OriginReturnAbort;
                m_abortReason = "Navigation computer bus redundancy lost (< 2 active computers).";
            } else if (std::abs(consensusGravity - 1.0) > m_params.vglFaultThreshold) {
                m_originReturnTriggered = true;
                m_state = C204OperationalState::OriginReturnAbort;
                m_abortReason = "VGL detected radical terrestrial gravity anomaly; Automatic Origin Return engaged.";
            }
        }

        // 3. Update finite trapped-air-pocket cabin oxygen depletion and carbon sensor alarm
        //    whenever windows are sealed inside the active distortion bubble (`rampFraction > 0.1`).
        //    Nominal sealed vehicle cabin air pocket sustains ~8 hours without auxiliary rebreather.
        if (m_rampFraction > 0.1) {
            const double o2DrainPctPerSec = 100.0 / (8.0 * c204::kSecondsPerHour);
            m_cabinOxygenPct = std::max(0.0, m_cabinOxygenPct - (o2DrainPctPerSec * absDt));
            m_carbonSensorAlert = (m_cabinOxygenPct < 25.0);
        }

        // 4. Advance the discrete operational checklist state machine.
        const double rampDur = std::max(2.0, m_params.rampUpDurationSec);
        const double vglInterval = std::max(10.0, m_params.vglCheckIntervalSec);
        const double targetAbsYears = std::abs(m_params.targetDisplacementYears);
        const double travelSign = (m_params.targetDisplacementYears < 0.0) ? -1.0 : 1.0;

        switch (m_state) {
            case C204OperationalState::Standby:
                // Pre-flight stationary check lasts 1.0 s before initiating VGL baseline snapshot.
                m_rampFraction = 0.0;
                m_uvBurstActive = false;
                m_opticalBlackoutActive = false;
                if (m_stateTimerSec >= 1.0) {
                    m_state = C204OperationalState::VglBaselineLock;
                    m_stateTimerSec = 0.0;
                }
                break;

            case C204OperationalState::VglBaselineLock:
                // Initial Variable Gravity Lock (VGL) baseline snapshot takes 2.0 pilot seconds.
                m_rampFraction = 0.05 * std::clamp(m_stateTimerSec / 2.0, 0.0, 1.0);
                m_uvBurstActive = false;
                m_opticalBlackoutActive = false;
                if (m_stateTimerSec >= 2.0) {
                    m_state = C204OperationalState::RampUp;
                    m_stateTimerSec = 0.0;
                }
                break;

            case C204OperationalState::RampUp: {
                // Smooth cubic Hermite S-curve field expansion across `rampUpDurationSec`;
                // the final 1.0 s triggers rainbow gravitational blueshift & UV radiation burst.
                const double frac = std::clamp(m_stateTimerSec / rampDur, 0.0, 1.0);
                m_rampFraction = 0.05 + 0.95 * (frac * frac * (3.0 - 2.0 * frac));
                const double timeLeft = rampDur - m_stateTimerSec;
                m_uvBurstActive = (timeLeft <= c204::kUvBurstDurationSec && timeLeft > 0.0);
                m_opticalBlackoutActive = false;
                m_expendedChargeCoulombs += (m_effectiveChargeCoulombs / c204::kSecondsPerHour) * m_rampFraction * absDt;
                if (m_stateTimerSec >= rampDur) {
                    m_rampFraction = 1.0;
                    m_uvBurstActive = false;
                    m_opticalBlackoutActive = true;
                    m_state = C204OperationalState::TemporalTransit;
                    m_stateTimerSec = 0.0;
                    m_vglTimerSec = 0.0;
                }
                break;
            }

            case C204OperationalState::TemporalTransit: {
                // Steady full-power temporal displacement under total exterior optical blackout.
                m_rampFraction = 1.0;
                m_uvBurstActive = false;
                m_opticalBlackoutActive = true;

                // Advance displaced external worldline years using exact wave penetration rate.
                const double deltaYearsMag = (m_penetrationRateYrsPerHr / c204::kSecondsPerHour) * absDt;
                const double currentAbs = std::abs(m_elapsedDisplacedYears);
                const double nextAbs = std::min(targetAbsYears, currentAbs + deltaYearsMag);
                m_elapsedDisplacedYears = travelSign * nextAbs;
                m_currentWorldlineYear = m_params.departureYear + m_elapsedDisplacedYears;

                // Integrate directional electrical charge expenditure across transit.
                m_expendedChargeCoulombs += (m_effectiveChargeCoulombs / c204::kSecondsPerHour) * absDt;

                // Advance 240-second Variable Gravity Lock (VGL) baseline polling timer.
                m_vglTimerSec += absDt;
                if (m_vglTimerSec >= vglInterval) {
                    const std::uint64_t pulses = static_cast<std::uint64_t>(m_vglTimerSec / vglInterval);
                    m_vglCheckCount += pulses;
                    m_vglTimerSec = std::fmod(m_vglTimerSec, vglInterval);
                    // Each VGL pulse consumes a portion of the 54,000 C VGL total budget.
                    m_expendedChargeCoulombs += static_cast<double>(pulses) * (m_params.vglChargeBudgetCoulombs / 10.0);
                    m_state = C204OperationalState::VglPulseCheck;
                    m_stateTimerSec = 0.0;
                }

                // Recompute cumulative worldline divergence percentage.
                m_worldlineDivergencePct = ComputeC204WorldlineDivergencePct(
                    m_elapsedDisplacedYears, m_vglCheckCount, m_bordaConsensusSpread
                );

                // Transition to arrival cooldown once target worldline coordinate is reached.
                if (targetAbsYears > 0.0 && nextAbs >= targetAbsYears - 1.0e-9) {
                    m_state = C204OperationalState::ArrivalCooldown;
                    m_stateTimerSec = 0.0;
                }
                break;
            }

            case C204OperationalState::VglPulseCheck: {
                // Brief 2-second pulsed terrestrial gravity re-synchronization check before resuming transit.
                m_rampFraction = 1.0;
                m_uvBurstActive = false;
                m_opticalBlackoutActive = true;
                m_worldlineDivergencePct = ComputeC204WorldlineDivergencePct(
                    m_elapsedDisplacedYears, m_vglCheckCount, m_bordaConsensusSpread
                );
                if (m_stateTimerSec >= 2.0) {
                    m_state = C204OperationalState::TemporalTransit;
                    m_stateTimerSec = 0.0;
                }
                break;
            }

            case C204OperationalState::ArrivalCooldown: {
                // Step down distortion field over 5 seconds; optical horizon opens & daylight returns.
                constexpr double kCooldownDurationSec = 5.0;
                const double frac = std::clamp(m_stateTimerSec / kCooldownDurationSec, 0.0, 1.0);
                m_rampFraction = 1.0 - frac;
                m_uvBurstActive = false;
                m_opticalBlackoutActive = (m_rampFraction > 0.35);
                break;
            }

            case C204OperationalState::OriginReturnAbort: {
                // Failsafe Automatic Origin Return: rewind displaced years back to origin
                // and step down the distortion envelope cleanly to safe standby.
                const double rewindYears = (m_penetrationRateYrsPerHr / c204::kSecondsPerHour) * absDt;
                if (std::abs(m_elapsedDisplacedYears) > rewindYears) {
                    m_elapsedDisplacedYears -= std::copysign(rewindYears, m_elapsedDisplacedYears);
                    m_currentWorldlineYear = m_params.departureYear + m_elapsedDisplacedYears;
                    m_rampFraction = std::max(0.25, m_rampFraction * 0.98);
                } else {
                    m_elapsedDisplacedYears = 0.0;
                    m_currentWorldlineYear = m_params.departureYear;
                    m_rampFraction = std::max(0.0, m_rampFraction - (0.2 * absDt));
                }
                m_uvBurstActive = false;
                m_opticalBlackoutActive = (m_rampFraction > 0.45);
                break;
            }
        }

        // 5. Update exterior vehicle hull temperature (`72 F` ambient -> `100–120 F` transit).
        m_exteriorTempF = ComputeC204ExteriorTempF(m_params.powerLevelPercent, m_rampFraction);
    }

    double TitorC204FlightController::GetPowerFraction() const noexcept {
        return std::clamp(m_params.powerLevelPercent / 100.0, 0.0, 1.0);
    }

    double TitorC204FlightController::GetVglPulseEnvelope() const noexcept {
        if (m_state != C204OperationalState::VglPulseCheck) {
            return 0.0;
        }
        return std::sin(constants::kPi * std::clamp(m_stateTimerSec / 2.0, 0.0, 1.0));
    }

    std::string TitorC204FlightController::GetOpticalPhase() const {
        if (m_opticalBlackoutActive) {
            return "Total Blackout (Optical Trapping Horizon Closed)";
        }
        if (m_uvBurstActive) {
            return "Rainbow Lensing + UV Burst (Eye Protection Required!)";
        }
        if (m_state == C204OperationalState::RampUp) {
            return "Gravitational Lensing Onset (Blueshift Climbing)";
        }
        return "Normal Exterior Visibility";
    }

    C204FlightTelemetry TitorC204FlightController::GetTelemetry() const {
        const double vglInterval = std::max(10.0, m_params.vglCheckIntervalSec);

        C204FlightTelemetry snap{};
        snap.state = m_state;
        snap.rampFraction = m_rampFraction;
        snap.stateTimerSec = m_stateTimerSec;
        snap.vglTimerSec = m_vglTimerSec;
        snap.vglNextCheckCountdownSec = std::max(0.0, vglInterval - m_vglTimerSec);
        snap.vglPulseEnvelope = GetVglPulseEnvelope();
        snap.vglCheckCount = m_vglCheckCount;
        snap.bordaConsensusSpread = m_bordaConsensusSpread;
        snap.effectiveChargeCoulombs = m_effectiveChargeCoulombs;
        snap.expendedChargeCoulombs = m_expendedChargeCoulombs;
        snap.penetrationRateYrsPerHr = m_penetrationRateYrsPerHr;
        snap.timeVelocitySecPerSec = m_timeVelocitySecPerSec;
        snap.elapsedDisplacedYears = m_elapsedDisplacedYears;
        snap.currentWorldlineYear = m_currentWorldlineYear;
        snap.worldlineDivergencePct = m_worldlineDivergencePct;
        snap.cabinOxygenPct = m_cabinOxygenPct;
        snap.exteriorTempF = m_exteriorTempF;
        snap.carbonSensorAlert = m_carbonSensorAlert;
        snap.uvBurstActive = m_uvBurstActive;
        snap.opticalBlackoutActive = m_opticalBlackoutActive;
        snap.originReturnTriggered = m_originReturnTriggered;
        snap.isForwardTravel = m_isForwardTravel;
        snap.abortReason = m_abortReason;
        snap.opticalPhase = GetOpticalPhase();
        return snap;
    }

    void TitorC204FlightController::PopulateDiagnostics(SolverDiagnostics& outDiagnostics) const {
        const double vglInterval = std::max(10.0, m_params.vglCheckIntervalSec);

        outDiagnostics.hasUnifiedTelemetry = true;
        outDiagnostics.hasC204Telemetry = true;
        outDiagnostics.c204OperationalState = C204OperationalStateToString(m_state);
        outDiagnostics.c204PowerLevelPercent = m_params.powerLevelPercent;
        outDiagnostics.c204InjectedChargeCoulombs = m_effectiveChargeCoulombs;
        outDiagnostics.c204ExpendedChargeCoulombs = m_expendedChargeCoulombs;
        outDiagnostics.c204PenetrationRateYrsPerHr = m_penetrationRateYrsPerHr;
        outDiagnostics.c204TimeVelocitySecPerSec = m_timeVelocitySecPerSec;
        outDiagnostics.c204CurrentWorldlineYear = m_currentWorldlineYear;
        outDiagnostics.c204ElapsedDisplacedYears = m_elapsedDisplacedYears;
        outDiagnostics.c204WorldlineDivergencePct = m_worldlineDivergencePct;
        outDiagnostics.c204ExteriorTempF = m_exteriorTempF;
        outDiagnostics.c204OpticalPhase = GetOpticalPhase();
        outDiagnostics.c204VglCheckCount = m_vglCheckCount;
        outDiagnostics.c204VglNextCheckCountdownSec = std::max(0.0, vglInterval - m_vglTimerSec);
        outDiagnostics.c204BordaConsensusSpread = m_bordaConsensusSpread;
        outDiagnostics.c204CabinOxygenPct = m_cabinOxygenPct;
        outDiagnostics.c204CarbonSensorAlert = m_carbonSensorAlert;
        outDiagnostics.c204UvBurstActive = m_uvBurstActive;
        outDiagnostics.c204OpticalBlackoutActive = m_opticalBlackoutActive;
        outDiagnostics.c204OriginReturnTriggered = m_originReturnTriggered;
        outDiagnostics.c204AbortReason = m_abortReason;
        outDiagnostics.c204IsForwardTravel = m_isForwardTravel;
    }

} // namespace umgebung::models::thinkers
