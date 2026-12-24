/**
 * @file CollierSolver.cu
 * @brief FP64 CUDA implementation of the standalone `Thinker::Collier` module
 *        implementing Alex Collier's Andromedan 6S+3T ($\mathbb{R}^{6,3}$)
 *        cosmology, 11+1 creational densities, color-sound spectral bands,
 *        12th-density black-hole emanation, 10% collective intent phase-locking,
 *        and 9D $\to$ 3D observer projection.
 *
 * @details
 * Architecture mirrors `DanaanSolver.cu` with fully asynchronous CUDA stream
 * execution (`m_stream`) supporting concurrent dual-stream A/B overlays:
 *   1. `CountCoherentBodiesKernel`: Counts entities satisfying
 *      $\kappa_i \ge \kappa_{\text{intent}}$ via `atomicAdd` into a device
 *      counter `d_coherentCount` without stalling the CPU.
 *   2. `ComputeCollierFieldKernel<kTileSize>`: Shared-memory tiled $O(N^2)$
 *      kernel computing 6D gravitational + intent-modulated cohesive accelerations
 *      $(a_1, \dots, a_6)$ and accumulating the 12th-density black-hole emanation
 *      field $\Phi_{12}(r_i, \lambda)$ from central/singularity bodies.
 *   3. `CollierKickDriftKernel` / `CollierFinalKickKernel` (or `CollierEulerStepKernel`):
 *      Advances 6D positions and velocities via Kick-Drift-Kick Velocity Verlet
 *      (or Explicit Euler), rotates temporal velocities $\mathbf{u}_{t,i}$ toward
 *      the alternate probable-reality stream once $f_{\text{coh}} \ge \eta_{\text{crit}}$,
 *      advances 3D temporal coordinates $\mathbf{t}_i$ and projected proper time
 *      $\tau_i = \int \hat{\mathbf{n}}_t \cdot d\mathbf{t}_i$, updates density
 *      $\rho_i$ & coherence $\kappa_i$ under $\Phi_{12}$, and refreshes $c_{\text{eff}}$.
 */

#include "umgebung/models/thinkers/CollierSolver.hpp"
#include "umgebung/compute/CudaUtils.hpp"
#include "umgebung/models/thinkers/CollierModel.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include <spdlog/spdlog.h>

namespace umgebung::models::thinkers {

    namespace {

        /**
         * @brief Returns `true` when an entity category designates a 12th-density
         *        central black-hole / singularity emanation source.
         */
        [[nodiscard]] bool IsEmanationCategory(const std::string& category) noexcept {
            return (category == "BlackHole" ||
                    category == "Singularity" ||
                    category == "GalacticCore" ||
                    category == "Source" ||
                    category == "BlackHoleSource");
        }

        /**
         * @brief Counts bodies whose `consciousnessCoherence` meets or exceeds
         *        `intentThreshold` on the GPU without host synchronization.
         *
         * @param coherence Device array of per-body coherence scalars $\kappa_i$.
         * @param bodyCount Total number of simulated bodies $N$.
         * @param intentThreshold Per-body coherence threshold $\kappa_{\text{intent}}$.
         * @param coherentCount Device `unsigned int` counter (zeroed before launch).
         */
        __global__ void CountCoherentBodiesKernel(
            const double* __restrict__ coherence,
            std::size_t bodyCount,
            double intentThreshold,
            unsigned int* __restrict__ coherentCount
        ) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);
            if (i >= bodyCount) {
                return;
            }
            if (coherence[i] >= intentThreshold) {
                atomicAdd(coherentCount, 1U);
            }
        }

        /**
         * @brief Shared-memory tiled FP64 CUDA kernel evaluating pairwise 6D
         *        gravitational + intent-modulated cohesive accelerations and the
         *        12th-density black-hole emanation field $\Phi_{12}(r_i, \lambda)$.
         *
         * @tparam kTileSize Fixed CUDA block / shared-memory tile width (`256`).
         */
        template <int kTileSize>
        __global__ void ComputeCollierFieldKernel(
            const double* __restrict__ x1,
            const double* __restrict__ x2,
            const double* __restrict__ x3,
            const double* __restrict__ x4,
            const double* __restrict__ x5,
            const double* __restrict__ x6,
            const double* __restrict__ mass,
            const double* __restrict__ coherence,
            const std::uint8_t* __restrict__ isSource,
            const unsigned int* __restrict__ coherentCount,
            double* __restrict__ a1,
            double* __restrict__ a2,
            double* __restrict__ a3,
            double* __restrict__ a4,
            double* __restrict__ a5,
            double* __restrict__ a6,
            double* __restrict__ emanationField,
            std::size_t bodyCount,
            double G,
            double softeningLength,
            double emanationStrength,
            double intentCohesionCoupling,
            double collectiveThreshold,
            double affineLambda
        ) {
            __shared__ double sX1[kTileSize];
            __shared__ double sX2[kTileSize];
            __shared__ double sX3[kTileSize];
            __shared__ double sX4[kTileSize];
            __shared__ double sX5[kTileSize];
            __shared__ double sX6[kTileSize];
            __shared__ double sMass[kTileSize];
            __shared__ double sCoh[kTileSize];
            __shared__ std::uint8_t sSrc[kTileSize];

            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);

            const double fCoh = (bodyCount > 0U)
                ? (static_cast<double>(*coherentCount) / static_cast<double>(bodyCount))
                : 0.0;
            const bool thresholdActive = (fCoh >= collectiveThreshold);
            // When the 10% collective threshold is crossed, intent-driven cohesion
            // gains a resonant boost proportional to the collective coherence excess.
            const double resonantGain = thresholdActive ? (1.0 + 2.0 * (fCoh - collectiveThreshold + 0.1)) : 1.0;

            double xi1 = 0.0, xi2 = 0.0, xi3 = 0.0, xi4 = 0.0, xi5 = 0.0, xi6 = 0.0;
            double ci = 0.0;
            if (i < bodyCount) {
                xi1 = x1[i]; xi2 = x2[i]; xi3 = x3[i];
                xi4 = x4[i]; xi5 = x5[i]; xi6 = x6[i];
                ci = coherence[i];
            }

            double acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0, acc6 = 0.0;
            double phi12Sum = 0.0;
            const double softeningSq = softeningLength * softeningLength;

            for (std::size_t tileStart = 0U; tileStart < bodyCount; tileStart += static_cast<std::size_t>(kTileSize)) {
                const std::size_t loadIdx = tileStart + static_cast<std::size_t>(threadIdx.x);
                if (loadIdx < bodyCount) {
                    sX1[threadIdx.x] = x1[loadIdx];
                    sX2[threadIdx.x] = x2[loadIdx];
                    sX3[threadIdx.x] = x3[loadIdx];
                    sX4[threadIdx.x] = x4[loadIdx];
                    sX5[threadIdx.x] = x5[loadIdx];
                    sX6[threadIdx.x] = x6[loadIdx];
                    sMass[threadIdx.x] = mass[loadIdx];
                    sCoh[threadIdx.x] = coherence[loadIdx];
                    sSrc[threadIdx.x] = isSource[loadIdx];
                } else {
                    sX1[threadIdx.x] = 0.0; sX2[threadIdx.x] = 0.0; sX3[threadIdx.x] = 0.0;
                    sX4[threadIdx.x] = 0.0; sX5[threadIdx.x] = 0.0; sX6[threadIdx.x] = 0.0;
                    sMass[threadIdx.x] = 0.0; sCoh[threadIdx.x] = 0.0; sSrc[threadIdx.x] = 0U;
                }
                __syncthreads();

                if (i < bodyCount) {
                    const std::size_t remaining = bodyCount - tileStart;
                    const std::size_t tileLimit =
                        (remaining < static_cast<std::size_t>(kTileSize))
                            ? remaining
                            : static_cast<std::size_t>(kTileSize);

                    for (std::size_t k = 0U; k < tileLimit; ++k) {
                        const std::size_t j = tileStart + k;
                        if (j == i) {
                            continue;
                        }
                        const double dx1 = sX1[k] - xi1;
                        const double dx2 = sX2[k] - xi2;
                        const double dx3 = sX3[k] - xi3;
                        const double dx4 = sX4[k] - xi4;
                        const double dx5 = sX5[k] - xi5;
                        const double dx6 = sX6[k] - xi6;

                        const double rSqRaw =
                            (dx1 * dx1) + (dx2 * dx2) + (dx3 * dx3) +
                            (dx4 * dx4) + (dx5 * dx5) + (dx6 * dx6);
                        const double distSq = rSqRaw + softeningSq;

                        if (distSq > 0.0) {
                            const double dist = sqrt(distSq);
                            const double invDist = 1.0 / dist;
                            const double invDist3 = invDist * invDist * invDist;

                            // Intent-modulated R^6 gravitational & cohesive coupling.
                            const double intentFactor =
                                1.0 + (intentCohesionCoupling * resonantGain * ci * sCoh[k]);
                            const double scale = G * sMass[k] * intentFactor * invDist3;

                            acc1 += dx1 * scale;
                            acc2 += dx2 * scale;
                            acc3 += dx3 * scale;
                            acc4 += dx4 * scale;
                            acc5 += dx5 * scale;
                            acc6 += dx6 * scale;

                            // Accumulate 12th-density black-hole emanation from designated sources.
                            if (sSrc[k] != 0U && emanationStrength > 0.0) {
                                phi12Sum += ComputeCollierBlackHoleEmanation(
                                    emanationStrength,
                                    sMass[k],
                                    sqrt(rSqRaw),
                                    affineLambda,
                                    softeningLength
                                );
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (i < bodyCount) {
                a1[i] = acc1; a2[i] = acc2; a3[i] = acc3;
                a4[i] = acc4; a5[i] = acc5; a6[i] = acc6;
                emanationField[i] = phi12Sum;
            }
        }

        /**
         * @brief Velocity Verlet Kick-Drift step for 6D space + 3D time + density/coherence.
         *
         * @details
         * Performs:
         *   1. Half-kick 6D velocities and full-drift 6D positions by affine step `dt`.
         *   2. If $f_{\text{coh}} \ge \eta_{\text{crit}}$, rotates temporal velocity
         *      $\mathbf{u}_{t,i}$ smoothly toward the alternate probable-reality stream.
         *   3. Advances 3D temporal coordinates $\mathbf{t}_i += \mathbf{u}_{t,i} \, dt$
         *      and perceived 3rd-density proper time $\tau_i += \hat{\mathbf{n}}_t \cdot d\mathbf{t}_i$.
         *   4. Evolves vibrational density $\rho_i$ upward via $\Phi_{12}(r_i, \lambda) \kappa_i$,
         *      grows consciousness coherence $\kappa_i$ smoothly under emanation, and
         *      recomputes $c_{\text{eff}}(\rho_i, \kappa_i)$.
         */
        __global__ void CollierKickDriftKernel(
            double* __restrict__ x1, double* __restrict__ x2, double* __restrict__ x3,
            double* __restrict__ x4, double* __restrict__ x5, double* __restrict__ x6,
            double* __restrict__ v1, double* __restrict__ v2, double* __restrict__ v3,
            double* __restrict__ v4, double* __restrict__ v5, double* __restrict__ v6,
            const double* __restrict__ a1, const double* __restrict__ a2, const double* __restrict__ a3,
            const double* __restrict__ a4, const double* __restrict__ a5, const double* __restrict__ a6,
            double* __restrict__ t1, double* __restrict__ t2, double* __restrict__ t3,
            double* __restrict__ ut1, double* __restrict__ ut2, double* __restrict__ ut3,
            double* __restrict__ density,
            double* __restrict__ coherence,
            double* __restrict__ properTime,
            double* __restrict__ cEff,
            const double* __restrict__ emanationField,
            const std::uint8_t* __restrict__ isSource,
            const unsigned int* __restrict__ coherentCount,
            std::size_t bodyCount,
            double dt,
            double c0,
            double cScalingAlpha,
            double collectiveThreshold,
            double phaseLockRate,
            double coherenceGrowthRate,
            double nt1, double nt2, double nt3,
            double targetT1, double targetT2, double targetT3
        ) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);
            if (i >= bodyCount) {
                return;
            }

            // 1. Kick-Drift 6D spatial phase space.
            const double halfDt = 0.5 * dt;
            const double vh1 = v1[i] + (halfDt * a1[i]);
            const double vh2 = v2[i] + (halfDt * a2[i]);
            const double vh3 = v3[i] + (halfDt * a3[i]);
            const double vh4 = v4[i] + (halfDt * a4[i]);
            const double vh5 = v5[i] + (halfDt * a5[i]);
            const double vh6 = v6[i] + (halfDt * a6[i]);

            v1[i] = vh1; v2[i] = vh2; v3[i] = vh3;
            v4[i] = vh4; v5[i] = vh5; v6[i] = vh6;

            x1[i] += dt * vh1; x2[i] += dt * vh2; x3[i] += dt * vh3;
            x4[i] += dt * vh4; x5[i] += dt * vh5; x6[i] += dt * vh6;

            // 2. Collective 10% threshold phase-locking rotation of u_t in R^3.
            const double fCoh = (bodyCount > 0U)
                ? (static_cast<double>(*coherentCount) / static_cast<double>(bodyCount))
                : 0.0;
            double locUt1 = ut1[i];
            double locUt2 = ut2[i];
            double locUt3 = ut3[i];
            double locCoh = coherence[i];

            if (fCoh >= collectiveThreshold && phaseLockRate > 0.0) {
                const double excessGain = 1.0 + (fCoh - collectiveThreshold);
                const double rotAngle = phaseLockRate * excessGain * (0.25 + 0.75 * locCoh) * fabs(dt);
                RotateCollierTemporalVelocityTowardStream(
                    locUt1, locUt2, locUt3,
                    targetT1, targetT2, targetT3,
                    rotAngle
                );
                ut1[i] = locUt1;
                ut2[i] = locUt2;
                ut3[i] = locUt3;
            }

            // 3. Advance 3D temporal coordinates and project perceived proper time onto n_t.
            const double dt1 = locUt1 * dt;
            const double dt2 = locUt2 * dt;
            const double dt3 = locUt3 * dt;
            t1[i] += dt1;
            t2[i] += dt2;
            t3[i] += dt3;
            properTime[i] += ComputeCollierProperTimeIncrement(dt1, dt2, dt3, nt1, nt2, nt3);

            // 4. Advance vibrational density & consciousness coherence under 12D emanation.
            double locRho = density[i];
            const double phi12 = emanationField[i];
            if (isSource[i] == 0U && phi12 > 0.0) {
                if (coherenceGrowthRate > 0.0) {
                    const double dCoh = coherenceGrowthRate * phi12 * (1.0 - locCoh) * dt;
                    locCoh = ClampCollierCoherence(locCoh + dCoh);
                    coherence[i] = locCoh;
                }
                const double dRho = ComputeCollierDensityDriftRate(phi12, locCoh, locRho) * dt;
                locRho = ClampCollierDensity(locRho + dRho);
                density[i] = locRho;
            }

            // 5. Refresh variable effective light speed c_eff(rho_i, kappa_i).
            cEff[i] = ComputeCollierEffectiveLightSpeed(c0, cScalingAlpha, locRho, locCoh);
        }

        /**
         * @brief Velocity Verlet second half-kick for 6D velocities.
         */
        __global__ void CollierFinalKickKernel(
            double* __restrict__ v1, double* __restrict__ v2, double* __restrict__ v3,
            double* __restrict__ v4, double* __restrict__ v5, double* __restrict__ v6,
            const double* __restrict__ a1, const double* __restrict__ a2, const double* __restrict__ a3,
            const double* __restrict__ a4, const double* __restrict__ a5, const double* __restrict__ a6,
            std::size_t bodyCount,
            double dt
        ) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);
            if (i >= bodyCount) {
                return;
            }
            const double halfDt = 0.5 * dt;
            v1[i] += halfDt * a1[i]; v2[i] += halfDt * a2[i]; v3[i] += halfDt * a3[i];
            v4[i] += halfDt * a4[i]; v5[i] += halfDt * a5[i]; v6[i] += halfDt * a6[i];
        }

        /**
         * @brief First-order Explicit Euler fallback step for 6S+3T state evolution.
         */
        __global__ void CollierEulerStepKernel(
            double* __restrict__ x1, double* __restrict__ x2, double* __restrict__ x3,
            double* __restrict__ x4, double* __restrict__ x5, double* __restrict__ x6,
            double* __restrict__ v1, double* __restrict__ v2, double* __restrict__ v3,
            double* __restrict__ v4, double* __restrict__ v5, double* __restrict__ v6,
            const double* __restrict__ a1, const double* __restrict__ a2, const double* __restrict__ a3,
            const double* __restrict__ a4, const double* __restrict__ a5, const double* __restrict__ a6,
            double* __restrict__ t1, double* __restrict__ t2, double* __restrict__ t3,
            double* __restrict__ ut1, double* __restrict__ ut2, double* __restrict__ ut3,
            double* __restrict__ density,
            double* __restrict__ coherence,
            double* __restrict__ properTime,
            double* __restrict__ cEff,
            const double* __restrict__ emanationField,
            const std::uint8_t* __restrict__ isSource,
            const unsigned int* __restrict__ coherentCount,
            std::size_t bodyCount,
            double dt,
            double c0,
            double cScalingAlpha,
            double collectiveThreshold,
            double phaseLockRate,
            double coherenceGrowthRate,
            double nt1, double nt2, double nt3,
            double targetT1, double targetT2, double targetT3
        ) {
            const std::size_t i =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                static_cast<std::size_t>(threadIdx.x);
            if (i >= bodyCount) {
                return;
            }

            x1[i] += dt * v1[i]; x2[i] += dt * v2[i]; x3[i] += dt * v3[i];
            x4[i] += dt * v4[i]; x5[i] += dt * v5[i]; x6[i] += dt * v6[i];
            v1[i] += dt * a1[i]; v2[i] += dt * a2[i]; v3[i] += dt * a3[i];
            v4[i] += dt * a4[i]; v5[i] += dt * a5[i]; v6[i] += dt * a6[i];

            const double fCoh = (bodyCount > 0U)
                ? (static_cast<double>(*coherentCount) / static_cast<double>(bodyCount))
                : 0.0;
            double locUt1 = ut1[i];
            double locUt2 = ut2[i];
            double locUt3 = ut3[i];
            double locCoh = coherence[i];

            if (fCoh >= collectiveThreshold && phaseLockRate > 0.0) {
                const double excessGain = 1.0 + (fCoh - collectiveThreshold);
                const double rotAngle = phaseLockRate * excessGain * (0.25 + 0.75 * locCoh) * fabs(dt);
                RotateCollierTemporalVelocityTowardStream(
                    locUt1, locUt2, locUt3,
                    targetT1, targetT2, targetT3,
                    rotAngle
                );
                ut1[i] = locUt1; ut2[i] = locUt2; ut3[i] = locUt3;
            }

            const double dt1 = locUt1 * dt;
            const double dt2 = locUt2 * dt;
            const double dt3 = locUt3 * dt;
            t1[i] += dt1; t2[i] += dt2; t3[i] += dt3;
            properTime[i] += ComputeCollierProperTimeIncrement(dt1, dt2, dt3, nt1, nt2, nt3);

            double locRho = density[i];
            const double phi12 = emanationField[i];
            if (isSource[i] == 0U && phi12 > 0.0) {
                if (coherenceGrowthRate > 0.0) {
                    const double dCoh = coherenceGrowthRate * phi12 * (1.0 - locCoh) * dt;
                    locCoh = ClampCollierCoherence(locCoh + dCoh);
                    coherence[i] = locCoh;
                }
                const double dRho = ComputeCollierDensityDriftRate(phi12, locCoh, locRho) * dt;
                locRho = ClampCollierDensity(locRho + dRho);
                density[i] = locRho;
            }

            cEff[i] = ComputeCollierEffectiveLightSpeed(c0, cScalingAlpha, locRho, locCoh);
        }

    } // anonymous namespace

    CollierSolver::~CollierSolver() {
        Shutdown();
    }

    bool CollierSolver::Initialize(compute::CUDAContext& context, const scene::UniverseScene& scene) {
        Shutdown();

        std::string err;
        if (!context.IsInitialized() || !scene.Validate(err) || scene.bodies.empty()) {
            spdlog::error("CollierSolver::Initialize failed: {}", err.empty() ? "invalid context or empty scene" : err);
            return false;
        }

        m_context = &context;
        m_stream = context.GetStream(m_streamIndex);
        m_bodyCount = scene.bodies.size();
        m_integrator = scene.physicsProfile.integrator;
        m_gravitationalConstant = scene.physicsProfile.mainstreamGravity.gravitationalConstant;
        m_softeningLength = scene.physicsProfile.mainstreamGravity.softeningLength;
        m_refLightSpeed = scene.physicsProfile.unifiedField.referenceLightSpeed;
        m_collierParams = scene.physicsProfile.unifiedField.collier;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;

        NormalizeCollierTemporalAxis(
            m_collierParams.temporalAxis[0],
            m_collierParams.temporalAxis[1],
            m_collierParams.temporalAxis[2],
            m_normTemporalAxis[0],
            m_normTemporalAxis[1],
            m_normTemporalAxis[2]
        );
        ComputeCollierProbableRealityStreamAxis(
            m_normTemporalAxis[0],
            m_normTemporalAxis[1],
            m_normTemporalAxis[2],
            m_collierParams.spaceTimeMixingAngle,
            m_targetStreamAxis[0],
            m_targetStreamAxis[1],
            m_targetStreamAxis[2]
        );

        // Allocate FP64 SoA GPU buffers for 6S+3T phase space and Collier scalars.
        if (!m_x1.Allocate(context, m_bodyCount) || !m_x2.Allocate(context, m_bodyCount) ||
            !m_x3.Allocate(context, m_bodyCount) || !m_x4.Allocate(context, m_bodyCount) ||
            !m_x5.Allocate(context, m_bodyCount) || !m_x6.Allocate(context, m_bodyCount) ||
            !m_v1.Allocate(context, m_bodyCount) || !m_v2.Allocate(context, m_bodyCount) ||
            !m_v3.Allocate(context, m_bodyCount) || !m_v4.Allocate(context, m_bodyCount) ||
            !m_v5.Allocate(context, m_bodyCount) || !m_v6.Allocate(context, m_bodyCount) ||
            !m_a1.Allocate(context, m_bodyCount) || !m_a2.Allocate(context, m_bodyCount) ||
            !m_a3.Allocate(context, m_bodyCount) || !m_a4.Allocate(context, m_bodyCount) ||
            !m_a5.Allocate(context, m_bodyCount) || !m_a6.Allocate(context, m_bodyCount) ||
            !m_t1.Allocate(context, m_bodyCount) || !m_t2.Allocate(context, m_bodyCount) ||
            !m_t3.Allocate(context, m_bodyCount) ||
            !m_ut1.Allocate(context, m_bodyCount) || !m_ut2.Allocate(context, m_bodyCount) ||
            !m_ut3.Allocate(context, m_bodyCount) ||
            !m_mass.Allocate(context, m_bodyCount) ||
            !m_density.Allocate(context, m_bodyCount) ||
            !m_coherence.Allocate(context, m_bodyCount) ||
            !m_properTime.Allocate(context, m_bodyCount) ||
            !m_cEff.Allocate(context, m_bodyCount) ||
            !m_emanationField.Allocate(context, m_bodyCount) ||
            !m_isEmanationSource.Allocate(context, m_bodyCount) ||
            !m_coherentCount.Allocate(context, 1U)) {
            spdlog::error("CollierSolver::Initialize failed allocating 6S+3T GPU SoA buffers.");
            Shutdown();
            return false;
        }

        // Size host staging vectors once for reuse.
        m_hostX1.resize(m_bodyCount); m_hostX2.resize(m_bodyCount); m_hostX3.resize(m_bodyCount);
        m_hostX4.resize(m_bodyCount); m_hostX5.resize(m_bodyCount); m_hostX6.resize(m_bodyCount);
        m_hostV1.resize(m_bodyCount); m_hostV2.resize(m_bodyCount); m_hostV3.resize(m_bodyCount);
        m_hostV4.resize(m_bodyCount); m_hostV5.resize(m_bodyCount); m_hostV6.resize(m_bodyCount);
        m_hostT1.assign(m_bodyCount, 0.0);
        m_hostT2.assign(m_bodyCount, 0.0);
        m_hostT3.assign(m_bodyCount, 0.0);
        m_hostUt1.assign(m_bodyCount, m_normTemporalAxis[0]);
        m_hostUt2.assign(m_bodyCount, m_normTemporalAxis[1]);
        m_hostUt3.assign(m_bodyCount, m_normTemporalAxis[2]);
        m_hostMass.resize(m_bodyCount);
        m_hostDensity.resize(m_bodyCount);
        m_hostCoherence.resize(m_bodyCount);
        m_hostProperTime.assign(m_bodyCount, 0.0);
        m_hostCEff.resize(m_bodyCount);
        m_hostIsEmanationSource.assign(m_bodyCount, 0U);

        // Identify explicit 12th-density black-hole / singularity emanation sources.
        bool anyExplicitSource = false;
        std::size_t heaviestIdx = 0U;
        double maxMass = -1.0;
        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            const auto& b = scene.bodies[i];
            if (IsEmanationCategory(b.category)) {
                m_hostIsEmanationSource[i] = 1U;
                anyExplicitSource = true;
            }
            if (b.mass > maxMass) {
                maxMass = b.mass;
                heaviestIdx = i;
            }
        }
        // Fallback: if no explicit BlackHole/Singularity body is tagged and emanation
        // is enabled, designate the heaviest central body as the emanation portal.
        if (!anyExplicitSource && m_collierParams.blackHoleEmanationStrength > 0.0 && m_bodyCount > 0U) {
            m_hostIsEmanationSource[heaviestIdx] = 1U;
        }

        // Seed 6D spatial coordinates, velocities, densities, coherence, and c_eff.
        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            const auto& b = scene.bodies[i];
            const double rho = ClampCollierDensity(b.vibrationalDensity);
            const double coh = ClampCollierCoherence(b.consciousnessCoherence);

            m_hostX1[i] = b.position.x;
            m_hostX2[i] = b.position.y;
            m_hostX3[i] = b.position.z;

            // Deterministically seed higher-density spatial dimensions x4..x6 from
            // CollierParams, entity density excess (rho - 3)/9, and coherence.
            const double densityExcess = (rho - collier_constants::kReferenceDensity) / 9.0;
            const double seedAmp = m_collierParams.higherDimSeedScale;
            const double phase = m_collierParams.spaceTimeMixingAngle + (0.5 * rho);
            m_hostX4[i] = seedAmp * densityExcess * (1.0 + coh);
            m_hostX5[i] = seedAmp * coh * std::sin(phase);
            m_hostX6[i] = seedAmp * densityExcess * std::cos(phase);

            m_hostV1[i] = b.velocity.x;
            m_hostV2[i] = b.velocity.y;
            m_hostV3[i] = b.velocity.z;
            m_hostV4[i] = 0.0;
            m_hostV5[i] = 0.0;
            m_hostV6[i] = 0.0;

            m_hostMass[i] = b.mass;
            m_hostDensity[i] = rho;
            m_hostCoherence[i] = coh;
            m_hostCEff[i] = ComputeCollierEffectiveLightSpeed(
                m_refLightSpeed,
                m_collierParams.cScalingAlpha,
                rho,
                coh
            );
        }

        // Upload all initial SoA arrays asynchronously onto m_stream.
        if (!m_x1.CopyFromHost(m_hostX1, m_stream) || !m_x2.CopyFromHost(m_hostX2, m_stream) ||
            !m_x3.CopyFromHost(m_hostX3, m_stream) || !m_x4.CopyFromHost(m_hostX4, m_stream) ||
            !m_x5.CopyFromHost(m_hostX5, m_stream) || !m_x6.CopyFromHost(m_hostX6, m_stream) ||
            !m_v1.CopyFromHost(m_hostV1, m_stream) || !m_v2.CopyFromHost(m_hostV2, m_stream) ||
            !m_v3.CopyFromHost(m_hostV3, m_stream) || !m_v4.CopyFromHost(m_hostV4, m_stream) ||
            !m_v5.CopyFromHost(m_hostV5, m_stream) || !m_v6.CopyFromHost(m_hostV6, m_stream) ||
            !m_a1.ZeroFill(m_stream) || !m_a2.ZeroFill(m_stream) || !m_a3.ZeroFill(m_stream) ||
            !m_a4.ZeroFill(m_stream) || !m_a5.ZeroFill(m_stream) || !m_a6.ZeroFill(m_stream) ||
            !m_t1.ZeroFill(m_stream) || !m_t2.ZeroFill(m_stream) || !m_t3.ZeroFill(m_stream) ||
            !m_ut1.CopyFromHost(m_hostUt1, m_stream) || !m_ut2.CopyFromHost(m_hostUt2, m_stream) ||
            !m_ut3.CopyFromHost(m_hostUt3, m_stream) ||
            !m_mass.CopyFromHost(m_hostMass, m_stream) ||
            !m_density.CopyFromHost(m_hostDensity, m_stream) ||
            !m_coherence.CopyFromHost(m_hostCoherence, m_stream) ||
            !m_properTime.ZeroFill(m_stream) ||
            !m_cEff.CopyFromHost(m_hostCEff, m_stream) ||
            !m_emanationField.ZeroFill(m_stream) ||
            !m_isEmanationSource.CopyFromHost(m_hostIsEmanationSource, m_stream) ||
            !m_coherentCount.ZeroFill(m_stream)) {
            Shutdown();
            return false;
        }

        if (!LaunchCountCoherentKernel() || !LaunchCollierFieldKernel() || !Synchronize()) {
            Shutdown();
            return false;
        }

        m_initialized = true;
        SolverDiagnostics initDiag{};
        if (!ComputeSolverDiagnostics(initDiag)) {
            Shutdown();
            return false;
        }
        m_initialTotalEnergy = initDiag.totalEnergy;
        return true;
    }

    void CollierSolver::Shutdown() noexcept {
        if (m_initialized && m_context != nullptr && m_context->IsInitialized()) {
            (void)Synchronize();
        }
        m_x1.Release(); m_x2.Release(); m_x3.Release();
        m_x4.Release(); m_x5.Release(); m_x6.Release();
        m_v1.Release(); m_v2.Release(); m_v3.Release();
        m_v4.Release(); m_v5.Release(); m_v6.Release();
        m_a1.Release(); m_a2.Release(); m_a3.Release();
        m_a4.Release(); m_a5.Release(); m_a6.Release();
        m_t1.Release(); m_t2.Release(); m_t3.Release();
        m_ut1.Release(); m_ut2.Release(); m_ut3.Release();
        m_mass.Release();
        m_density.Release();
        m_coherence.Release();
        m_properTime.Release();
        m_cEff.Release();
        m_emanationField.Release();
        m_isEmanationSource.Release();
        m_coherentCount.Release();

        m_context = nullptr;
        m_stream = nullptr;
        m_initialized = false;
        m_bodyCount = 0U;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
        m_initialTotalEnergy = 0.0;
    }

    bool CollierSolver::LaunchCountCoherentKernel() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }
        if (!m_coherentCount.ZeroFill(m_stream)) {
            return false;
        }
        const int blockSize = m_context->GetRecommendedBlockSize();
        const unsigned int gridSize = compute::ComputeGridSize1D(m_bodyCount, blockSize);
        if (gridSize == 0U) {
            return true;
        }
        CountCoherentBodiesKernel<<<gridSize, blockSize, 0, m_stream>>>(
            m_coherence.Data(),
            m_bodyCount,
            m_collierParams.intentCoherenceThreshold,
            m_coherentCount.Data()
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool CollierSolver::LaunchCollierFieldKernel() {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }
        const unsigned int gridSize = compute::ComputeGridSize1D(m_bodyCount, kTileSize);
        if (gridSize == 0U) {
            return true;
        }
        ComputeCollierFieldKernel<kTileSize><<<gridSize, kTileSize, 0, m_stream>>>(
            m_x1.Data(), m_x2.Data(), m_x3.Data(), m_x4.Data(), m_x5.Data(), m_x6.Data(),
            m_mass.Data(), m_coherence.Data(), m_isEmanationSource.Data(),
            m_coherentCount.Data(),
            m_a1.Data(), m_a2.Data(), m_a3.Data(), m_a4.Data(), m_a5.Data(), m_a6.Data(),
            m_emanationField.Data(),
            m_bodyCount,
            m_gravitationalConstant,
            m_softeningLength,
            m_collierParams.blackHoleEmanationStrength,
            m_collierParams.intentCohesionCoupling,
            m_collierParams.collectiveIntentThreshold,
            m_simulationTime
        );
        return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
    }

    bool CollierSolver::Step(double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }
        if (!m_context->MakeCurrent()) {
            return false;
        }

        const int blockSize = m_context->GetRecommendedBlockSize();
        const unsigned int gridSize = compute::ComputeGridSize1D(m_bodyCount, blockSize);
        if (gridSize == 0U) {
            return true;
        }

        if (!LaunchCountCoherentKernel()) {
            return false;
        }

        if (m_integrator == scene::IntegratorType::VelocityVerlet) {
            CollierKickDriftKernel<<<gridSize, blockSize, 0, m_stream>>>(
                m_x1.Data(), m_x2.Data(), m_x3.Data(), m_x4.Data(), m_x5.Data(), m_x6.Data(),
                m_v1.Data(), m_v2.Data(), m_v3.Data(), m_v4.Data(), m_v5.Data(), m_v6.Data(),
                m_a1.Data(), m_a2.Data(), m_a3.Data(), m_a4.Data(), m_a5.Data(), m_a6.Data(),
                m_t1.Data(), m_t2.Data(), m_t3.Data(),
                m_ut1.Data(), m_ut2.Data(), m_ut3.Data(),
                m_density.Data(), m_coherence.Data(), m_properTime.Data(), m_cEff.Data(),
                m_emanationField.Data(), m_isEmanationSource.Data(), m_coherentCount.Data(),
                m_bodyCount, dt, m_refLightSpeed, m_collierParams.cScalingAlpha,
                m_collierParams.collectiveIntentThreshold,
                m_collierParams.phaseLockAngularRate,
                m_collierParams.coherenceGrowthRate,
                m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2],
                m_targetStreamAxis[0], m_targetStreamAxis[1], m_targetStreamAxis[2]
            );
            if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
                return false;
            }

            ++m_stepCount;
            m_simulationTime += dt;

            if (!LaunchCountCoherentKernel() || !LaunchCollierFieldKernel()) {
                return false;
            }

            CollierFinalKickKernel<<<gridSize, blockSize, 0, m_stream>>>(
                m_v1.Data(), m_v2.Data(), m_v3.Data(), m_v4.Data(), m_v5.Data(), m_v6.Data(),
                m_a1.Data(), m_a2.Data(), m_a3.Data(), m_a4.Data(), m_a5.Data(), m_a6.Data(),
                m_bodyCount, dt
            );
            return UMGEBUNG_CUDA_CHECK_LAST_ERROR();
        }

        CollierEulerStepKernel<<<gridSize, blockSize, 0, m_stream>>>(
            m_x1.Data(), m_x2.Data(), m_x3.Data(), m_x4.Data(), m_x5.Data(), m_x6.Data(),
            m_v1.Data(), m_v2.Data(), m_v3.Data(), m_v4.Data(), m_v5.Data(), m_v6.Data(),
            m_a1.Data(), m_a2.Data(), m_a3.Data(), m_a4.Data(), m_a5.Data(), m_a6.Data(),
            m_t1.Data(), m_t2.Data(), m_t3.Data(),
            m_ut1.Data(), m_ut2.Data(), m_ut3.Data(),
            m_density.Data(), m_coherence.Data(), m_properTime.Data(), m_cEff.Data(),
            m_emanationField.Data(), m_isEmanationSource.Data(), m_coherentCount.Data(),
            m_bodyCount, dt, m_refLightSpeed, m_collierParams.cScalingAlpha,
            m_collierParams.collectiveIntentThreshold,
            m_collierParams.phaseLockAngularRate,
            m_collierParams.coherenceGrowthRate,
            m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2],
            m_targetStreamAxis[0], m_targetStreamAxis[1], m_targetStreamAxis[2]
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        ++m_stepCount;
        m_simulationTime += dt;
        return LaunchCountCoherentKernel() && LaunchCollierFieldKernel();
    }

    bool CollierSolver::StepMultiple(std::uint64_t stepCount, double dt) {
        for (std::uint64_t s = 0ULL; s < stepCount; ++s) {
            if (!Step(dt)) {
                return false;
            }
        }
        return Synchronize();
    }

    bool CollierSolver::Synchronize() const noexcept {
        return (m_context != nullptr && m_context->IsInitialized()) &&
               m_context->SynchronizeStream(m_streamIndex);
    }

    bool CollierSolver::DownloadStateToStaging() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_x1.CopyToHost(m_hostX1, m_stream) || !m_x2.CopyToHost(m_hostX2, m_stream) ||
            !m_x3.CopyToHost(m_hostX3, m_stream) || !m_x4.CopyToHost(m_hostX4, m_stream) ||
            !m_x5.CopyToHost(m_hostX5, m_stream) || !m_x6.CopyToHost(m_hostX6, m_stream) ||
            !m_v1.CopyToHost(m_hostV1, m_stream) || !m_v2.CopyToHost(m_hostV2, m_stream) ||
            !m_v3.CopyToHost(m_hostV3, m_stream) || !m_v4.CopyToHost(m_hostV4, m_stream) ||
            !m_v5.CopyToHost(m_hostV5, m_stream) || !m_v6.CopyToHost(m_hostV6, m_stream) ||
            !m_t1.CopyToHost(m_hostT1, m_stream) || !m_t2.CopyToHost(m_hostT2, m_stream) ||
            !m_t3.CopyToHost(m_hostT3, m_stream) ||
            !m_ut1.CopyToHost(m_hostUt1, m_stream) || !m_ut2.CopyToHost(m_hostUt2, m_stream) ||
            !m_ut3.CopyToHost(m_hostUt3, m_stream) ||
            !m_density.CopyToHost(m_hostDensity, m_stream) ||
            !m_coherence.CopyToHost(m_hostCoherence, m_stream) ||
            !m_properTime.CopyToHost(m_hostProperTime, m_stream) ||
            !m_cEff.CopyToHost(m_hostCEff, m_stream)) {
            return false;
        }
        return Synchronize();
    }

    bool CollierSolver::SyncToHost(std::vector<scene::BodyEntity>& outBodies) {
        if (!DownloadStateToStaging()) {
            return false;
        }
        if (outBodies.size() != m_bodyCount) {
            outBodies.resize(m_bodyCount);
        }
        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            outBodies[i].position = ProjectCollier6DTo3D(
                m_hostX1[i], m_hostX2[i], m_hostX3[i],
                m_hostX4[i], m_hostX5[i], m_hostX6[i],
                m_collierParams.observerDensity,
                m_collierParams.spaceTimeMixingAngle
            );
            outBodies[i].velocity = ProjectCollier6DTo3D(
                m_hostV1[i], m_hostV2[i], m_hostV3[i],
                m_hostV4[i], m_hostV5[i], m_hostV6[i],
                m_collierParams.observerDensity,
                m_collierParams.spaceTimeMixingAngle
            );
            outBodies[i].mass = m_hostMass[i];
            outBodies[i].vibrationalDensity = m_hostDensity[i];
            outBodies[i].consciousnessCoherence = m_hostCoherence[i];
        }
        return true;
    }

    bool CollierSolver::GetLocalProperTimes(std::vector<double>& outProperTimes) {
        if (!DownloadStateToStaging()) {
            return false;
        }
        outProperTimes = m_hostProperTime;
        return true;
    }

    bool CollierSolver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        if (!DownloadStateToStaging()) {
            return false;
        }

        double kinetic = 0.0;
        double potential = 0.0;
        double totalMass = 0.0;
        scene::Vec3d linearMomentum{};
        scene::Vec3d angularMomentum{};
        scene::Vec3d weightedPos{};

        double sumDensity = 0.0;
        double sumProperTime = 0.0;
        double sumTimeRate = 0.0;
        double sumDriftNorm = 0.0;
        double sumCEff = 0.0;
        double sumLightRatio = 0.0;
        std::size_t coherentBodyCount = 0U;

        const double softeningSq = m_softeningLength * m_softeningLength;
        const double invC0 = (m_refLightSpeed > 0.0) ? (1.0 / m_refLightSpeed) : 0.0;

        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            if (m_hostCoherence[i] >= m_collierParams.intentCoherenceThreshold) {
                ++coherentBodyCount;
            }
        }
        const double fCoh = (m_bodyCount > 0U)
            ? (static_cast<double>(coherentBodyCount) / static_cast<double>(m_bodyCount))
            : 0.0;
        const bool thresholdActive = (fCoh >= m_collierParams.collectiveIntentThreshold);
        const double resonantGain = thresholdActive
            ? (1.0 + 2.0 * (fCoh - m_collierParams.collectiveIntentThreshold + 0.1))
            : 1.0;

        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            const double mi = m_hostMass[i];
            const double v6Sq =
                (m_hostV1[i] * m_hostV1[i]) + (m_hostV2[i] * m_hostV2[i]) + (m_hostV3[i] * m_hostV3[i]) +
                (m_hostV4[i] * m_hostV4[i]) + (m_hostV5[i] * m_hostV5[i]) + (m_hostV6[i] * m_hostV6[i]);

            totalMass += mi;
            kinetic += 0.5 * mi * v6Sq;

            const scene::Vec3d rProj = ProjectCollier6DTo3D(
                m_hostX1[i], m_hostX2[i], m_hostX3[i],
                m_hostX4[i], m_hostX5[i], m_hostX6[i],
                m_collierParams.observerDensity,
                m_collierParams.spaceTimeMixingAngle
            );
            const scene::Vec3d vProj = ProjectCollier6DTo3D(
                m_hostV1[i], m_hostV2[i], m_hostV3[i],
                m_hostV4[i], m_hostV5[i], m_hostV6[i],
                m_collierParams.observerDensity,
                m_collierParams.spaceTimeMixingAngle
            );
            const scene::Vec3d pProj = vProj * mi;
            linearMomentum = linearMomentum + pProj;
            angularMomentum = angularMomentum + scene::Vec3d::Cross(rProj, pProj);
            weightedPos = weightedPos + (rProj * mi);

            sumDensity += m_hostDensity[i];
            sumProperTime += m_hostProperTime[i];
            sumTimeRate += ComputeCollierProperTimeIncrement(
                m_hostUt1[i], m_hostUt2[i], m_hostUt3[i],
                m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2]
            );
            sumDriftNorm += ComputeCollierTemporalDriftNorm(
                m_hostT1[i], m_hostT2[i], m_hostT3[i],
                m_normTemporalAxis[0], m_normTemporalAxis[1], m_normTemporalAxis[2]
            );
            sumCEff += m_hostCEff[i];
            sumLightRatio += m_hostCEff[i] * invC0;

            for (std::size_t j = i + 1U; j < m_bodyCount; ++j) {
                const double dx1 = m_hostX1[j] - m_hostX1[i];
                const double dx2 = m_hostX2[j] - m_hostX2[i];
                const double dx3 = m_hostX3[j] - m_hostX3[i];
                const double dx4 = m_hostX4[j] - m_hostX4[i];
                const double dx5 = m_hostX5[j] - m_hostX5[i];
                const double dx6 = m_hostX6[j] - m_hostX6[i];
                const double dist = std::sqrt(
                    (dx1 * dx1) + (dx2 * dx2) + (dx3 * dx3) +
                    (dx4 * dx4) + (dx5 * dx5) + (dx6 * dx6) + softeningSq
                );
                if (dist > 0.0) {
                    const double intentFactor =
                        1.0 + (m_collierParams.intentCohesionCoupling * resonantGain *
                               m_hostCoherence[i] * m_hostCoherence[j]);
                    potential -= (m_gravitationalConstant * mi * m_hostMass[j] * intentFactor) / dist;
                }
            }
        }

        const double totalE = kinetic + potential;
        const double baselineE = (m_stepCount == 0ULL && m_initialTotalEnergy == 0.0) ? totalE : m_initialTotalEnergy;
        const double invN = (m_bodyCount > 0U) ? (1.0 / static_cast<double>(m_bodyCount)) : 0.0;
        const double meanDensity = (m_bodyCount > 0U) ? (sumDensity * invN) : collier_constants::kReferenceDensity;

        outDiagnostics = SolverDiagnostics{};
        outDiagnostics.modelId = scene::ModelId::ThinkerCollier;
        outDiagnostics.domain = scene::SimulationDomain::NBodyDynamics;
        outDiagnostics.stepCount = m_stepCount;
        outDiagnostics.simulationTime = m_simulationTime;
        outDiagnostics.kineticEnergy = kinetic;
        outDiagnostics.potentialEnergy = potential;
        outDiagnostics.totalEnergy = totalE;
        outDiagnostics.initialTotalEnergy = baselineE;
        outDiagnostics.relativeEnergyDrift = std::abs(totalE - baselineE) / std::max(std::abs(baselineE), 1.0e-30);
        outDiagnostics.totalLinearMomentum = linearMomentum;
        outDiagnostics.totalAngularMomentum = angularMomentum;
        outDiagnostics.centerOfMass = (totalMass > 0.0) ? (weightedPos * (1.0 / totalMass)) : scene::Vec3d{};

        outDiagnostics.hasUnifiedTelemetry = true;
        outDiagnostics.meanLocalLightSpeedRatio = sumLightRatio * invN;
        outDiagnostics.meanLocalTimeRate = sumTimeRate * invN;
        outDiagnostics.meanLocalProperTime = sumProperTime * invN;

        outDiagnostics.hasCollierTelemetry = true;
        outDiagnostics.collierMeanDensity = meanDensity;
        outDiagnostics.collierCoherentFraction = fCoh;
        outDiagnostics.collierCollectiveThresholdActive = thresholdActive;
        outDiagnostics.collierActiveColorBandCount = ComputeCollierColorBandCount(meanDensity);
        outDiagnostics.collierTemporalDriftNorm = sumDriftNorm * invN;
        outDiagnostics.collierMeanEffectiveLightSpeed = sumCEff * invN;
        double sumFearDeficit = 0.0;
        double sumMembraneRate = 0.0;
        for (std::size_t i = 0U; i < m_bodyCount; ++i) {
            sumFearDeficit += std::max(0.0, 0.5 - m_hostCoherence[i]);
            sumMembraneRate += ComputeCollierMembraneElectronRate(
                m_hostCoherence[i],
                m_collierParams.membraneIntentBarrier,
                0.0,
                m_collierParams.membraneAutocatalyticFeedback
            );
        }
        const double diam = (m_collierParams.bodyDiameterMiles > 0.0)
            ? m_collierParams.bodyDiameterMiles
            : (2.0 * m_collierParams.hollowOuterRadiusMiles);
        outDiagnostics.collierMeanFearWeight = sumFearDeficit * invN;
        outDiagnostics.collierMeanMembraneElectrons = sumMembraneRate * invN;
        outDiagnostics.collierGravityGateActive = (ComputeCollierGravityBodyGate(diam) > 0.0);

        outDiagnostics.solverSummary = GetSolverName();
        return true;
    }

} // namespace umgebung::models::thinkers
