/**
 * @file TitorC204Solver.cu
 * @brief 4-Pass FP64 3D CUDA implementation of `umgebung::models::thinkers::TitorC204Solver`
 *        for the **GE Army Model C204 Gravity Distortion Time Displacement Unit**.
 *
 * @details
 * Implements all four GPU compute stages in IEEE-754 double precision:
 *   - **Pass 1a (`ComputeTitorC204MetricGrid3DKernel`):** Evaluates the 3D weak-field
 *     screened lapse $\alpha = 1 + \Phi_{\text{cabin}}/c^2$ (storing $\delta_\alpha = \Phi_{\text{cabin}}/c^2$
 *     directly for cancellation-free `log1p`), the 3D orthogonal dual-singularity spin shift
 *     $\boldsymbol{\beta}(x, y, z, t)$, $g_{00}^{\text{eff}}$, and horizon zones across $N_x \times N_y \times N_z$.
 *   - **Pass 1b (`ComputeTitorC204Slice2DKernel`):** Evaluates exact 2D horizontal slices at
 *     configurable `sliceZM` (for live visualization / A/B heatmaps) and `groundPlaneZM`
 *     (`-0.85 m` under the truck bed, for ground-plane ergosphere soil-scoop diagnostics).
 *   - **Pass 2 (`ComputeTitorC204AdmLapseGradient3DKernel`):** Applies 3D 2nd-order central
 *     differences to `log1p(delta_alpha)` so $a_{\text{adm}} = c^2 |\nabla \ln\alpha|$
 *     naturally recovers $1.85\,\text{G}$ at the cabin probe ($r = 1.8\,\text{m}$) with near-zero residual.
 *   - **Pass 3a & 3b (`ComputeTitorC204ExtrinsicCurvatureAndHamiltonian3DKernel` &
 *     `ComputeTitorC204AdmMomentumConstraint3DKernel`):** Computes the symmetric 3D extrinsic
 *     curvature $K_{ij} = \frac{1}{2\alpha}(\partial_i \beta_j + \partial_j \beta_i)$, York
 *     expansion $\theta = -K$, ADM Hamiltonian Eulerian energy density $\rho_E = \frac{c^4}{16\pi G}(K^2 - K_{ij} K^{ij})$
 *     (exposing WEC violation $\rho_E < 0$ & total 3D exotic energy), and ADM Momentum constraint
 *     $\mathcal{M}_i = \partial_j(K^j_i - \delta^j_i K)$.
 *   - **Pass 4 (`TraceTitorC204NullGeodesicsKernel`):** Launches 64 outward 3D null geodesics
 *     (Fibonacci sphere) from the cabin probe $(x_{\text{cabin}}, 0, 0)$, integrating the exact
 *     3+1 ADM null geodesic Hamiltonian ODEs via RK4 on the 3D GPU metric grid to trigger
 *     rainbow/UV blueshift and total optical blackout physically.
 */

#include "umgebung/models/thinkers/TitorC204Solver.hpp"
#include "umgebung/compute/CudaUtils.hpp"

#include <algorithm>
#include <cmath>

#include <spdlog/spdlog.h>

namespace umgebung::models::thinkers {

    namespace {

        /** @brief Number of outward 3D Fibonacci-sphere null geodesics traced per GPU step. */
        inline constexpr std::uint32_t kGeodesicRayCount = 64U;

        /** @brief Maximum RK4 integration steps per outward null geodesic ($\Delta\lambda = 0.25\,\text{m} \implies 40\,\text{m}$ range). */
        inline constexpr int kGeodesicMaxSteps = 160;

        /** @brief RK4 affine step size $\Delta\lambda$ in meters. */
        inline constexpr double kGeodesicStepLambda = 0.25;

        /**
         * @struct C204KernelParams
         * @brief Flat POD parameter block passed by value in CUDA constant memory
         *        to all 3D metric, 2D slice, and null-geodesic ray-tracing kernels.
         */
        struct C204KernelParams {
            std::uint32_t width;
            std::uint32_t height;
            std::uint32_t depth;
            double halfExtentXY;
            double halfExtentZ;
            double dx;
            double dy;
            double dz;
            double sliceZM;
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
            double steeringSpinAzimuthDeg;
            bool isForwardTravel;
            double vglPulseEnvelope;
        };

        /** @brief Flat 3D voxel index helper `(iz * H + iy) * W + ix`. */
        __device__ __forceinline__ std::size_t VoxelIndex3D(
            std::uint32_t ix,
            std::uint32_t iy,
            std::uint32_t iz,
            std::uint32_t width,
            std::uint32_t height
        ) noexcept {
            return (static_cast<std::size_t>(iz) * static_cast<std::size_t>(height) +
                    static_cast<std::size_t>(iy)) * static_cast<std::size_t>(width) +
                   static_cast<std::size_t>(ix);
        }

        /** @brief 1D 2nd-order central (interior) / 1st-order one-sided (boundary) finite difference along a strided axis. */
        __device__ __forceinline__ double FiniteDiffAxis3D(
            const double* __restrict__ field,
            std::size_t idx,
            std::uint32_t coord,
            std::uint32_t dimSize,
            std::size_t stride,
            double h
        ) noexcept {
            if (dimSize <= 1U || h <= 0.0) {
                return 0.0;
            }
            if (coord > 0U && coord + 1U < dimSize) {
                return (field[idx + stride] - field[idx - stride]) / (2.0 * h);
            }
            if (coord == 0U) {
                return (field[idx + stride] - field[idx]) / h;
            }
            return (field[idx] - field[idx - stride]) / h;
        }

        /** @brief Trilinearly interpolates a 3D FP64 GPU grid at physical Cartesian point `(x, y, z)`. */
        __device__ __forceinline__ double SampleGrid3DTrilinearDevice(
            const double* __restrict__ grid3D,
            double x,
            double y,
            double z,
            const C204KernelParams& kp,
            double outsideValue
        ) noexcept {
            if (x < -kp.halfExtentXY || x > kp.halfExtentXY ||
                y < -kp.halfExtentXY || y > kp.halfExtentXY ||
                z < -kp.halfExtentZ || z > kp.halfExtentZ) {
                return outsideValue;
            }

            const double fx = ((x + kp.halfExtentXY) / (2.0 * kp.halfExtentXY)) * static_cast<double>(kp.width - 1U);
            const double fy = ((y + kp.halfExtentXY) / (2.0 * kp.halfExtentXY)) * static_cast<double>(kp.height - 1U);
            const double fz = ((z + kp.halfExtentZ) / (2.0 * kp.halfExtentZ)) * static_cast<double>(kp.depth - 1U);

            const std::uint32_t x0 = static_cast<std::uint32_t>(floor(fx));
            const std::uint32_t y0 = static_cast<std::uint32_t>(floor(fy));
            const std::uint32_t z0 = static_cast<std::uint32_t>(floor(fz));
            const std::uint32_t x1 = (x0 + 1U < kp.width) ? (x0 + 1U) : (kp.width - 1U);
            const std::uint32_t y1 = (y0 + 1U < kp.height) ? (y0 + 1U) : (kp.height - 1U);
            const std::uint32_t z1 = (z0 + 1U < kp.depth) ? (z0 + 1U) : (kp.depth - 1U);

            const double tx = fx - static_cast<double>(x0);
            const double ty = fy - static_cast<double>(y0);
            const double tz = fz - static_cast<double>(z0);

            const double c000 = grid3D[VoxelIndex3D(x0, y0, z0, kp.width, kp.height)];
            const double c100 = grid3D[VoxelIndex3D(x1, y0, z0, kp.width, kp.height)];
            const double c010 = grid3D[VoxelIndex3D(x0, y1, z0, kp.width, kp.height)];
            const double c110 = grid3D[VoxelIndex3D(x1, y1, z0, kp.width, kp.height)];
            const double c001 = grid3D[VoxelIndex3D(x0, y0, z1, kp.width, kp.height)];
            const double c101 = grid3D[VoxelIndex3D(x1, y0, z1, kp.width, kp.height)];
            const double c011 = grid3D[VoxelIndex3D(x0, y1, z1, kp.width, kp.height)];
            const double c111 = grid3D[VoxelIndex3D(x1, y1, z1, kp.width, kp.height)];

            const double c00 = c000 + tx * (c100 - c000);
            const double c10 = c010 + tx * (c110 - c010);
            const double c01 = c001 + tx * (c101 - c001);
            const double c11 = c011 + tx * (c111 - c011);

            const double c0 = c00 + ty * (c10 - c00);
            const double c1 = c01 + ty * (c11 - c01);
            return c0 + tz * (c1 - c0);
        }

        /**
         * @brief Pass 1a FP64 CUDA kernel evaluating the 3D C204 ADM metric, weak-field
         *        lapse perturbation $\delta_\alpha = \Phi_{\text{cabin}}/c^2$, and 3D
         *        orthogonal dual-singularity spin shift $\boldsymbol{\beta}(x, y, z, t)$
         *        across all $N_x \times N_y \times N_z$ voxels.
         */
        __global__ void ComputeTitorC204MetricGrid3DKernel(
            double* __restrict__ g00Out,
            double* __restrict__ lapseAlphaOut,
            double* __restrict__ lapsePerturbationOut,
            double* __restrict__ betaXOut,
            double* __restrict__ betaYOut,
            double* __restrict__ betaZOut,
            double* __restrict__ accelGOut,
            int* __restrict__ horizonZoneOut,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            const std::uint32_t iz = blockIdx.z * blockDim.z + threadIdx.z;
            if (ix >= kp.width || iy >= kp.height || iz >= kp.depth) {
                return;
            }

            const double x = -kp.halfExtentXY + static_cast<double>(ix) * kp.dx;
            const double y = -kp.halfExtentXY + static_cast<double>(iy) * kp.dy;
            const double z = -kp.halfExtentZ + static_cast<double>(iz) * kp.dz;

            const C204MetricPointSample sample = EvaluateC204EffectiveMetricPoint(
                x, y, z,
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
                kp.vglPulseEnvelope,
                kp.steeringSpinAzimuthDeg
            );

            const std::size_t idx = VoxelIndex3D(ix, iy, iz, kp.width, kp.height);
            g00Out[idx] = sample.metricG00;
            lapseAlphaOut[idx] = sample.lapseAlpha;
            lapsePerturbationOut[idx] = sample.lapsePerturbationDelta;
            betaXOut[idx] = sample.shiftBetaX;
            betaYOut[idx] = sample.shiftBetaY;
            betaZOut[idx] = sample.shiftBetaZ;
            accelGOut[idx] = sample.properAccelG;
            horizonZoneOut[idx] = sample.horizonZone;
        }

        /**
         * @brief Pass 1b FP64 CUDA kernel evaluating an exact 2D horizontal slice at
         *        configurable vertical coordinate $z = z_{\text{slice}}$ (e.g. equatorial
         *        $z = 0\,\text{m}$ or truck-bed ground plane $z = -0.85\,\text{m}$).
         */
        __global__ void ComputeTitorC204Slice2DKernel(
            double* __restrict__ visualDistortionOut,
            double* __restrict__ g00Out,
            int* __restrict__ horizonZoneOut,
            double targetZ,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= kp.width || iy >= kp.height) {
                return;
            }

            const double x = -kp.halfExtentXY + static_cast<double>(ix) * kp.dx;
            const double y = -kp.halfExtentXY + static_cast<double>(iy) * kp.dy;

            const C204MetricPointSample sample = EvaluateC204EffectiveMetricPoint(
                x, y, targetZ,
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
                kp.vglPulseEnvelope,
                kp.steeringSpinAzimuthDeg
            );

            const std::size_t idx = static_cast<std::size_t>(iy) * kp.width + ix;
            if (visualDistortionOut != nullptr) {
                visualDistortionOut[idx] = sample.distortionMagnitude;
            }
            if (g00Out != nullptr) {
                g00Out[idx] = sample.metricG00;
            }
            if (horizonZoneOut != nullptr) {
                horizonZoneOut[idx] = sample.horizonZone;
            }
        }

        /**
         * @brief Pass 2 FP64 CUDA kernel computing the 3D cancellation-free ADM lapse
         *        gradient $\nabla \ln|\alpha| = \nabla \operatorname{log1p}(\Phi_{\text{cabin}}/c^2)$
         *        via 2nd-order central differences and the exact Eulerian proper acceleration
         *        $a_{\text{adm}} / g_0 = (c^2 / g_0) |\nabla \operatorname{log1p}(\delta_\alpha)|$.
         *
         * @details
         * Reading $\delta_\alpha = \Phi_{\text{cabin}}/c^2$ directly and applying
         * `log1p(delta_alpha)` avoids IEEE-754 double-precision cancellation around
         * $\alpha = 1 + \mathcal{O}(10^{-16})$, allowing the GPU finite-difference pass
         * to naturally recover $a_{\text{adm}} \approx 1.85\,\text{G}$ at the cabin probe!
         */
        __global__ void ComputeTitorC204AdmLapseGradient3DKernel(
            const double* __restrict__ lapsePerturbation,
            double* __restrict__ gradXOut,
            double* __restrict__ gradYOut,
            double* __restrict__ gradZOut,
            double* __restrict__ admAccelGOut,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            const std::uint32_t iz = blockIdx.z * blockDim.z + threadIdx.z;
            if (ix >= kp.width || iy >= kp.height || iz >= kp.depth) {
                return;
            }

            const std::size_t strideY = static_cast<std::size_t>(kp.width);
            const std::size_t strideZ = strideY * static_cast<std::size_t>(kp.height);
            const std::size_t idx = VoxelIndex3D(ix, iy, iz, kp.width, kp.height);

            // X derivative of log1p(delta_alpha)
            double dLnDx = 0.0;
            if (ix > 0U && ix + 1U < kp.width) {
                const double lp = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + 1U]);
                const double lm = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - 1U]);
                dLnDx = (lp - lm) / (2.0 * kp.dx);
            } else if (ix == 0U && kp.width > 1U) {
                dLnDx = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + 1U]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx])) / kp.dx;
            } else if (kp.width > 1U) {
                dLnDx = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - 1U])) / kp.dx;
            }

            // Y derivative of log1p(delta_alpha)
            double dLnDy = 0.0;
            if (iy > 0U && iy + 1U < kp.height) {
                const double lp = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + strideY]);
                const double lm = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - strideY]);
                dLnDy = (lp - lm) / (2.0 * kp.dy);
            } else if (iy == 0U && kp.height > 1U) {
                dLnDy = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + strideY]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx])) / kp.dy;
            } else if (kp.height > 1U) {
                dLnDy = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - strideY])) / kp.dy;
            }

            // Z derivative of log1p(delta_alpha)
            double dLnDz = 0.0;
            if (iz > 0U && iz + 1U < kp.depth) {
                const double lp = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + strideZ]);
                const double lm = ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - strideZ]);
                dLnDz = (lp - lm) / (2.0 * kp.dz);
            } else if (iz == 0U && kp.depth > 1U) {
                dLnDz = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx + strideZ]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx])) / kp.dz;
            } else if (kp.depth > 1U) {
                dLnDz = (ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx]) -
                         ComputeSafeLog1pLapsePerturbation(lapsePerturbation[idx - strideZ])) / kp.dz;
            }

            const double gradMag = sqrt((dLnDx * dLnDx) + (dLnDy * dLnDy) + (dLnDz * dLnDz));
            gradXOut[idx] = dLnDx;
            gradYOut[idx] = dLnDy;
            gradZOut[idx] = dLnDz;
            admAccelGOut[idx] = ComputeAdmProperAccelFromGradLnAlphaG(gradMag);
        }

        /**
         * @brief Pass 3a FP64 CUDA kernel computing the 3D symmetric extrinsic curvature
         *        tensor $K_{ij} = \frac{1}{2\alpha}(\partial_i \beta_j + \partial_j \beta_i)$,
         *        York expansion $\theta = -K$, and ADM Hamiltonian Eulerian energy density
         *        $\rho_E = \frac{c^4}{16\pi G}(K^2 - K_{ij} K^{ij})$ across the 3D volume.
         */
        __global__ void ComputeTitorC204ExtrinsicCurvatureAndHamiltonian3DKernel(
            const double* __restrict__ lapseAlpha,
            const double* __restrict__ betaX,
            const double* __restrict__ betaY,
            const double* __restrict__ betaZ,
            double* __restrict__ kxxOut,
            double* __restrict__ kyyOut,
            double* __restrict__ kzzOut,
            double* __restrict__ kxyOut,
            double* __restrict__ kxzOut,
            double* __restrict__ kyzOut,
            double* __restrict__ yorkExpansionOut,
            double* __restrict__ admEnergyDensityOut,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            const std::uint32_t iz = blockIdx.z * blockDim.z + threadIdx.z;
            if (ix >= kp.width || iy >= kp.height || iz >= kp.depth) {
                return;
            }

            const std::size_t strideY = static_cast<std::size_t>(kp.width);
            const std::size_t strideZ = strideY * static_cast<std::size_t>(kp.height);
            const std::size_t idx = VoxelIndex3D(ix, iy, iz, kp.width, kp.height);

            const double alphaVal = lapseAlpha[idx];
            const double safeAlpha = (fabs(alphaVal) > c204::kAdmLapseLogFloor)
                ? alphaVal
                : c204::kAdmLapseLogFloor;
            const double inv2Alpha = 0.5 / safeAlpha;

            const double dBxDx = FiniteDiffAxis3D(betaX, idx, ix, kp.width, 1U, kp.dx);
            const double dBxDy = FiniteDiffAxis3D(betaX, idx, iy, kp.height, strideY, kp.dy);
            const double dBxDz = FiniteDiffAxis3D(betaX, idx, iz, kp.depth, strideZ, kp.dz);

            const double dByDx = FiniteDiffAxis3D(betaY, idx, ix, kp.width, 1U, kp.dx);
            const double dByDy = FiniteDiffAxis3D(betaY, idx, iy, kp.height, strideY, kp.dy);
            const double dByDz = FiniteDiffAxis3D(betaY, idx, iz, kp.depth, strideZ, kp.dz);

            const double dBzDx = FiniteDiffAxis3D(betaZ, idx, ix, kp.width, 1U, kp.dx);
            const double dBzDy = FiniteDiffAxis3D(betaZ, idx, iy, kp.height, strideY, kp.dy);
            const double dBzDz = FiniteDiffAxis3D(betaZ, idx, iz, kp.depth, strideZ, kp.dz);

            const double kxx = dBxDx / safeAlpha;
            const double kyy = dByDy / safeAlpha;
            const double kzz = dBzDz / safeAlpha;
            const double kxy = inv2Alpha * (dBxDy + dByDx);
            const double kxz = inv2Alpha * (dBxDz + dBzDx);
            const double kyz = inv2Alpha * (dByDz + dBzDy);

            const double traceK = kxx + kyy + kzz;
            const double rhoE = ComputeAdmHamiltonianEnergyDensitySI(kxx, kyy, kzz, kxy, kxz, kyz, 0.0);

            kxxOut[idx] = kxx;
            kyyOut[idx] = kyy;
            kzzOut[idx] = kzz;
            kxyOut[idx] = kxy;
            kxzOut[idx] = kxz;
            kyzOut[idx] = kyz;
            yorkExpansionOut[idx] = -traceK;
            admEnergyDensityOut[idx] = rhoE;
        }

        /**
         * @brief Pass 3b FP64 CUDA kernel evaluating the 3D ADM Momentum constraint
         *        vector $\mathcal{M}_i = \partial_j (K^j_i - \delta^j_i K) = \frac{8\pi G}{c^4} j_i$
         *        via 2nd-order central differences of the extrinsic curvature tensor $K_{ij}$.
         */
        __global__ void ComputeTitorC204AdmMomentumConstraint3DKernel(
            const double* __restrict__ kxx,
            const double* __restrict__ kyy,
            const double* __restrict__ kzz,
            const double* __restrict__ kxy,
            const double* __restrict__ kxz,
            const double* __restrict__ kyz,
            double* __restrict__ momentumNormOut,
            C204KernelParams kp
        ) {
            const std::uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
            const std::uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
            const std::uint32_t iz = blockIdx.z * blockDim.z + threadIdx.z;
            if (ix >= kp.width || iy >= kp.height || iz >= kp.depth) {
                return;
            }

            const std::size_t strideY = static_cast<std::size_t>(kp.width);
            const std::size_t strideZ = strideY * static_cast<std::size_t>(kp.height);
            const std::size_t idx = VoxelIndex3D(ix, iy, iz, kp.width, kp.height);

            // M_x = -d_x(K_yy + K_zz) + d_y(K_xy) + d_z(K_xz)
            const double dKyyDx = FiniteDiffAxis3D(kyy, idx, ix, kp.width, 1U, kp.dx);
            const double dKzzDx = FiniteDiffAxis3D(kzz, idx, ix, kp.width, 1U, kp.dx);
            const double dKxyDy = FiniteDiffAxis3D(kxy, idx, iy, kp.height, strideY, kp.dy);
            const double dKxzDz = FiniteDiffAxis3D(kxz, idx, iz, kp.depth, strideZ, kp.dz);
            const double mx = -(dKyyDx + dKzzDx) + dKxyDy + dKxzDz;

            // M_y = d_x(K_xy) - d_y(K_xx + K_zz) + d_z(K_yz)
            const double dKxyDx = FiniteDiffAxis3D(kxy, idx, ix, kp.width, 1U, kp.dx);
            const double dKxxDy = FiniteDiffAxis3D(kxx, idx, iy, kp.height, strideY, kp.dy);
            const double dKzzDy = FiniteDiffAxis3D(kzz, idx, iy, kp.height, strideY, kp.dy);
            const double dKyzDz = FiniteDiffAxis3D(kyz, idx, iz, kp.depth, strideZ, kp.dz);
            const double my = dKxyDx - (dKxxDy + dKzzDy) + dKyzDz;

            // M_z = d_x(K_xz) + d_y(K_yz) - d_z(K_xx + K_yy)
            const double dKxzDx = FiniteDiffAxis3D(kxz, idx, ix, kp.width, 1U, kp.dx);
            const double dKyzDy = FiniteDiffAxis3D(kyz, idx, iy, kp.height, strideY, kp.dy);
            const double dKxxDz = FiniteDiffAxis3D(kxx, idx, iz, kp.depth, strideZ, kp.dz);
            const double dKyyDz = FiniteDiffAxis3D(kyy, idx, iz, kp.depth, strideZ, kp.dz);
            const double mz = dKxzDx + dKyzDy - (dKxxDz + dKyyDz);

            momentumNormOut[idx] = sqrt((mx * mx) + (my * my) + (mz * mz));
        }

        /**
         * @brief Evaluates the 3+1 ADM null geodesic Hamiltonian ODE RHS at `(x, p)`
         *        directly from the 3D GPU metric grid via trilinear interpolation:
         *        $$\frac{d\mathbf{x}}{d\lambda} = \mathbf{p} - \frac{\|\mathbf{p}\|}{\alpha}\boldsymbol{\beta}, \qquad
         *          \frac{dp_i}{d\lambda} = -\|\mathbf{p}\|^2 (\partial_i \ln\alpha) + \frac{\|\mathbf{p}\|}{\alpha} p_j (\partial_i \beta^j)$$
         */
        __device__ __forceinline__ void EvalAdmNullGeodesicRHS(
            double x, double y, double z,
            double px, double py, double pz,
            const double* __restrict__ lapseAlpha,
            const double* __restrict__ betaX,
            const double* __restrict__ betaY,
            const double* __restrict__ betaZ,
            const double* __restrict__ gradLnAlphaX,
            const double* __restrict__ gradLnAlphaY,
            const double* __restrict__ gradLnAlphaZ,
            const C204KernelParams& kp,
            double& dxOut, double& dyOut, double& dzOut,
            double& dpxOut, double& dpyOut, double& dpzOut
        ) noexcept {
            const double alpha = SampleGrid3DTrilinearDevice(lapseAlpha, x, y, z, kp, 1.0);
            const double safeAlpha = (fabs(alpha) > c204::kAdmLapseLogFloor) ? alpha : c204::kAdmLapseLogFloor;
            const double bx = SampleGrid3DTrilinearDevice(betaX, x, y, z, kp, 0.0);
            const double by = SampleGrid3DTrilinearDevice(betaY, x, y, z, kp, 0.0);
            const double bz = SampleGrid3DTrilinearDevice(betaZ, x, y, z, kp, 0.0);

            const double gLnX = SampleGrid3DTrilinearDevice(gradLnAlphaX, x, y, z, kp, 0.0);
            const double gLnY = SampleGrid3DTrilinearDevice(gradLnAlphaY, x, y, z, kp, 0.0);
            const double gLnZ = SampleGrid3DTrilinearDevice(gradLnAlphaZ, x, y, z, kp, 0.0);

            // Finite-difference shift Jacobian d_i beta^j on the interpolated 3D metric grid.
            const double hx = kp.dx;
            const double hy = kp.dy;
            const double hz = kp.dz;

            const double dBxDx = (SampleGrid3DTrilinearDevice(betaX, x + hx, y, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaX, x - hx, y, z, kp, 0.0)) / (2.0 * hx);
            const double dByDx = (SampleGrid3DTrilinearDevice(betaY, x + hx, y, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaY, x - hx, y, z, kp, 0.0)) / (2.0 * hx);
            const double dBzDx = (SampleGrid3DTrilinearDevice(betaZ, x + hx, y, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaZ, x - hx, y, z, kp, 0.0)) / (2.0 * hx);

            const double dBxDy = (SampleGrid3DTrilinearDevice(betaX, x, y + hy, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaX, x, y - hy, z, kp, 0.0)) / (2.0 * hy);
            const double dByDy = (SampleGrid3DTrilinearDevice(betaY, x, y + hy, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaY, x, y - hy, z, kp, 0.0)) / (2.0 * hy);
            const double dBzDy = (SampleGrid3DTrilinearDevice(betaZ, x, y + hy, z, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaZ, x, y - hy, z, kp, 0.0)) / (2.0 * hy);

            const double dBxDz = (SampleGrid3DTrilinearDevice(betaX, x, y, z + hz, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaX, x, y, z - hz, kp, 0.0)) / (2.0 * hz);
            const double dByDz = (SampleGrid3DTrilinearDevice(betaY, x, y, z + hz, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaY, x, y, z - hz, kp, 0.0)) / (2.0 * hz);
            const double dBzDz = (SampleGrid3DTrilinearDevice(betaZ, x, y, z + hz, kp, 0.0) -
                                  SampleGrid3DTrilinearDevice(betaZ, x, y, z - hz, kp, 0.0)) / (2.0 * hz);

            const double pNormSq = (px * px) + (py * py) + (pz * pz);
            const double pNorm = sqrt(pNormSq);
            const double pOverAlpha = pNorm / safeAlpha;

            dxOut = px - (pOverAlpha * bx);
            dyOut = py - (pOverAlpha * by);
            dzOut = pz - (pOverAlpha * bz);

            dpxOut = (-pNormSq * gLnX) + pOverAlpha * ((px * dBxDx) + (py * dByDx) + (pz * dBzDx));
            dpyOut = (-pNormSq * gLnY) + pOverAlpha * ((px * dBxDy) + (py * dByDy) + (pz * dBzDy));
            dpzOut = (-pNormSq * gLnZ) + pOverAlpha * ((px * dBxDz) + (py * dByDz) + (pz * dBzDz));
        }

        /**
         * @brief Pass 4 FP64 CUDA kernel launching 64 outward 3D null geodesics from the
         *        cabin probe $(x_{\text{cabin}}, 0, 0)$ via 4th-order Runge-Kutta (RK4) on
         *        the 3D GPU metric grid to derive physical rainbow/UV blueshift factors and
         *        Null Time Horizon ($g_{00} = 0$) optical blackout trapping dynamically.
         */
        __global__ void TraceTitorC204NullGeodesicsKernel(
            const double* __restrict__ lapseAlpha,
            const double* __restrict__ betaX,
            const double* __restrict__ betaY,
            const double* __restrict__ betaZ,
            const double* __restrict__ gradLnAlphaX,
            const double* __restrict__ gradLnAlphaY,
            const double* __restrict__ gradLnAlphaZ,
            C204GeodesicOpticalSummary* __restrict__ outSummary,
            C204KernelParams kp
        ) {
            const std::uint32_t tid = threadIdx.x;
            if (tid >= kGeodesicRayCount) {
                return;
            }

            __shared__ int sEscaped[kGeodesicRayCount];
            __shared__ double sFreqShift[kGeodesicRayCount];
            __shared__ double sDeflection[kGeodesicRayCount];
            __shared__ double sEnergyErr[kGeodesicRayCount];

            // Uniform 3D Fibonacci sphere of 64 outward unit directions from cabin probe (x_cabin, 0, 0).
            const double zDir = 1.0 - ((2.0 * static_cast<double>(tid) + 1.0) / static_cast<double>(kGeodesicRayCount));
            const double rXY = sqrt(fmax(0.0, 1.0 - (zDir * zDir)));
            constexpr double kGoldenAngle = 2.399963229728653322231555506633613853;
            const double phi = static_cast<double>(tid) * kGoldenAngle;

            const double d0x = rXY * cos(phi);
            const double d0y = rXY * sin(phi);
            const double d0z = zDir;

            double x = kp.cabinProbeDistM;
            double y = 0.0;
            double z = 0.0;
            double px = d0x;
            double py = d0y;
            double pz = d0z;

            // Evaluate exact local metric at emission point (cabin probe) to check horizon enclosure
            // and record conserved Killing energy E_0 = alpha * ||p_0|| - beta . p_0.
            const double alpha0 = SampleGrid3DTrilinearDevice(lapseAlpha, x, y, z, kp, 1.0);
            const double bx0 = SampleGrid3DTrilinearDevice(betaX, x, y, z, kp, 0.0);
            const double by0 = SampleGrid3DTrilinearDevice(betaY, x, y, z, kp, 0.0);
            const double bz0 = SampleGrid3DTrilinearDevice(betaZ, x, y, z, kp, 0.0);
            const double g00Init = ((bx0 * bx0) + (by0 * by0) + (bz0 * bz0)) - (alpha0 * alpha0);
            const double energy0 = alpha0 - ((bx0 * px) + (by0 * py) + (bz0 * pz));

            int escaped = 0;
            double freqShift = 0.0;
            double deflection = 0.0;
            double energyErr = 0.0;

            // If cabin is already enclosed inside or on the Null Time Event Horizon (g_00 >= 0)
            // or the initial ray has non-positive Killing energy (ergosphere-trapped), it cannot escape.
            if (g00Init < 0.0 && energy0 > 1.0e-6) {
                bool trapped = false;
                for (int step = 0; step < kGeodesicMaxSteps; ++step) {
                    const double h = kGeodesicStepLambda;

                    double k1x, k1y, k1z, k1px, k1py, k1pz;
                    EvalAdmNullGeodesicRHS(
                        x, y, z, px, py, pz,
                        lapseAlpha, betaX, betaY, betaZ, gradLnAlphaX, gradLnAlphaY, gradLnAlphaZ, kp,
                        k1x, k1y, k1z, k1px, k1py, k1pz
                    );

                    double k2x, k2y, k2z, k2px, k2py, k2pz;
                    EvalAdmNullGeodesicRHS(
                        x + 0.5 * h * k1x, y + 0.5 * h * k1y, z + 0.5 * h * k1z,
                        px + 0.5 * h * k1px, py + 0.5 * h * k1py, pz + 0.5 * h * k1pz,
                        lapseAlpha, betaX, betaY, betaZ, gradLnAlphaX, gradLnAlphaY, gradLnAlphaZ, kp,
                        k2x, k2y, k2z, k2px, k2py, k2pz
                    );

                    double k3x, k3y, k3z, k3px, k3py, k3pz;
                    EvalAdmNullGeodesicRHS(
                        x + 0.5 * h * k2x, y + 0.5 * h * k2y, z + 0.5 * h * k2z,
                        px + 0.5 * h * k2px, py + 0.5 * h * k2py, pz + 0.5 * h * k2pz,
                        lapseAlpha, betaX, betaY, betaZ, gradLnAlphaX, gradLnAlphaY, gradLnAlphaZ, kp,
                        k3x, k3y, k3z, k3px, k3py, k3pz
                    );

                    double k4x, k4y, k4z, k4px, k4py, k4pz;
                    EvalAdmNullGeodesicRHS(
                        x + h * k3x, y + h * k3y, z + h * k3z,
                        px + h * k3px, py + h * k3py, pz + h * k3pz,
                        lapseAlpha, betaX, betaY, betaZ, gradLnAlphaX, gradLnAlphaY, gradLnAlphaZ, kp,
                        k4x, k4y, k4z, k4px, k4py, k4pz
                    );

                    x += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
                    y += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
                    z += (h / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
                    px += (h / 6.0) * (k1px + 2.0 * k2px + 2.0 * k3px + k4px);
                    py += (h / 6.0) * (k1py + 2.0 * k2py + 2.0 * k3py + k4py);
                    pz += (h / 6.0) * (k1pz + 2.0 * k2pz + 2.0 * k3pz + k4pz);

                    const double pNorm = sqrt((px * px) + (py * py) + (pz * pz));
                    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(pNorm) || pNorm <= 1.0e-12) {
                        trapped = true;
                        break;
                    }

                    const double aCur = SampleGrid3DTrilinearDevice(lapseAlpha, x, y, z, kp, 1.0);
                    const double bxCur = SampleGrid3DTrilinearDevice(betaX, x, y, z, kp, 0.0);
                    const double byCur = SampleGrid3DTrilinearDevice(betaY, x, y, z, kp, 0.0);
                    const double bzCur = SampleGrid3DTrilinearDevice(betaZ, x, y, z, kp, 0.0);
                    const double g00Cur = ((bxCur * bxCur) + (byCur * byCur) + (bzCur * bzCur)) - (aCur * aCur);
                    const double eCur = (aCur * pNorm) - ((bxCur * px) + (byCur * py) + (bzCur * pz));

                    // Ray encounters the Null Time Event Horizon (g_00 >= 0) or non-positive Killing energy -> TRAPPED.
                    if (g00Cur >= 0.0 || eCur <= 1.0e-6) {
                        trapped = true;
                        break;
                    }

                    // Ray reaches the flat exterior Minkowski boundary outside the 22m x 6m x 6m envelope -> ESCAPED!
                    const double rEllCur = ComputeC204EllipsoidalRadius(
                        x, y, z, kp.offsetXM, kp.semiAxisA, kp.semiAxisB, kp.semiAxisC
                    );
                    const bool exitedBox =
                        (fabs(x) >= kp.halfExtentXY - kp.dx) ||
                        (fabs(y) >= kp.halfExtentXY - kp.dy) ||
                        (fabs(z) >= kp.halfExtentZ - kp.dz);
                    if (rEllCur >= 1.30 || exitedBox) {
                        escaped = 1;
                        // Frequency shift factor experienced by cabin observer: omega_cabin / omega_inf = ||p_0|| / ||p_inf||.
                        freqShift = 1.0 / fmax(pNorm, 1.0e-12);
                        const double cosDefl = fmax(-1.0, fmin(1.0, ((d0x * px) + (d0y * py) + (d0z * pz)) / pNorm));
                        deflection = acos(cosDefl);
                        energyErr = fabs(eCur - energy0) / fmax(fabs(energy0), 1.0e-12);
                        break;
                    }
                }
                if (trapped) {
                    escaped = 0;
                }
            }

            sEscaped[tid] = escaped;
            sFreqShift[tid] = freqShift;
            sDeflection[tid] = deflection;
            sEnergyErr[tid] = energyErr;
            __syncthreads();

            if (tid == 0U) {
                std::uint32_t escapedCount = 0U;
                double maxBlue = 0.0;
                double minRed = 1.0e30;
                double sumDefl = 0.0;
                double maxErr = 0.0;

                for (std::uint32_t k = 0U; k < kGeodesicRayCount; ++k) {
                    if (sEscaped[k] != 0) {
                        ++escapedCount;
                        maxBlue = fmax(maxBlue, sFreqShift[k]);
                        minRed = fmin(minRed, sFreqShift[k]);
                        sumDefl += sDeflection[k];
                        maxErr = fmax(maxErr, sEnergyErr[k]);
                    }
                }

                C204GeodesicOpticalSummary summary{};
                summary.valid = true;
                summary.totalRays = kGeodesicRayCount;
                summary.escapedRays = escapedCount;
                summary.trappedRays = kGeodesicRayCount - escapedCount;
                summary.escapeFraction = static_cast<double>(escapedCount) / static_cast<double>(kGeodesicRayCount);
                summary.maxBlueshiftFactor = (escapedCount > 0U) ? maxBlue : 0.0;
                summary.minRedshiftFactor = (escapedCount > 0U) ? minRed : 0.0;
                summary.meanDeflectionRad = (escapedCount > 0U) ? (sumDefl / static_cast<double>(escapedCount)) : 0.0;
                summary.maxEnergyConservationError = (escapedCount > 0U) ? maxErr : 0.0;
                *outSummary = summary;
            }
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
        m_depth = std::max(3U, m_params.gridDepthZ);
        m_zHalfExtent = std::max(1.0, m_params.gridHalfExtentZM);

        m_sliceCellCount = static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height);
        m_voxelCount = m_sliceCellCount * static_cast<std::size_t>(m_depth);

        m_dx = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_width - 1U);
        m_dy = (2.0 * m_gridConfig.domainHalfExtent) / static_cast<double>(m_height - 1U);
        m_dz = (2.0 * m_zHalfExtent) / static_cast<double>(m_depth - 1U);

        // Allocate FP64 GPU buffers for 2D slice, 3D volume, ADM constraints, and ray-tracing summary.
        if (!m_sliceVisualDistortion.Allocate(context, m_sliceCellCount) ||
            !m_sliceG00.Allocate(context, m_sliceCellCount) ||
            !m_sliceHorizonZone.Allocate(context, m_sliceCellCount) ||
            !m_groundG00.Allocate(context, m_sliceCellCount) ||
            !m_g00Grid3D.Allocate(context, m_voxelCount) ||
            !m_lapseAlphaGrid3D.Allocate(context, m_voxelCount) ||
            !m_lapsePerturbationGrid3D.Allocate(context, m_voxelCount) ||
            !m_betaXGrid3D.Allocate(context, m_voxelCount) ||
            !m_betaYGrid3D.Allocate(context, m_voxelCount) ||
            !m_betaZGrid3D.Allocate(context, m_voxelCount) ||
            !m_accelGGrid3D.Allocate(context, m_voxelCount) ||
            !m_horizonZoneGrid3D.Allocate(context, m_voxelCount) ||
            !m_admGradLnAlphaXGrid3D.Allocate(context, m_voxelCount) ||
            !m_admGradLnAlphaYGrid3D.Allocate(context, m_voxelCount) ||
            !m_admGradLnAlphaZGrid3D.Allocate(context, m_voxelCount) ||
            !m_admAccelGGrid3D.Allocate(context, m_voxelCount) ||
            !m_kxxGrid3D.Allocate(context, m_voxelCount) ||
            !m_kyyGrid3D.Allocate(context, m_voxelCount) ||
            !m_kzzGrid3D.Allocate(context, m_voxelCount) ||
            !m_kxyGrid3D.Allocate(context, m_voxelCount) ||
            !m_kxzGrid3D.Allocate(context, m_voxelCount) ||
            !m_kyzGrid3D.Allocate(context, m_voxelCount) ||
            !m_yorkExpansionGrid3D.Allocate(context, m_voxelCount) ||
            !m_admEnergyDensityGrid3D.Allocate(context, m_voxelCount) ||
            !m_admMomentumNormGrid3D.Allocate(context, m_voxelCount) ||
            !m_raySummaryDevice.Allocate(context, 1U)) {
            spdlog::error("TitorC204Solver: Failed allocating FP64 3D metric, ADM constraint & ray-tracing GPU buffers.");
            Shutdown();
            return false;
        }

        m_hostSliceVisual.assign(m_sliceCellCount, 0.0);
        m_hostSliceG00.assign(m_sliceCellCount, -1.0);
        m_hostSliceHorizonZone.assign(m_sliceCellCount, 2);
        m_hostGroundG00.assign(m_sliceCellCount, -1.0);

        m_hostG003D.assign(m_voxelCount, -1.0);
        m_hostBetaX3D.assign(m_voxelCount, 0.0);
        m_hostBetaY3D.assign(m_voxelCount, 0.0);
        m_hostBetaZ3D.assign(m_voxelCount, 0.0);
        m_hostAdmGradLnAlphaX3D.assign(m_voxelCount, 0.0);
        m_hostAdmGradLnAlphaY3D.assign(m_voxelCount, 0.0);
        m_hostAdmGradLnAlphaZ3D.assign(m_voxelCount, 0.0);
        m_hostAdmAccelG3D.assign(m_voxelCount, 0.0);
        m_hostYorkExpansion3D.assign(m_voxelCount, 0.0);
        m_hostAdmEnergyDensity3D.assign(m_voxelCount, 0.0);
        m_hostAdmMomentumNorm3D.assign(m_voxelCount, 0.0);
        m_hostHorizonZone3D.assign(m_voxelCount, 2);
        m_hostRaySummaryBuf.assign(1U, C204GeodesicOpticalSummary{});

        m_stepCount = 0ULL;
        m_simulationTime = 0.0;

        // Reset decoupled onboard flight-computer state machine & pre-flight checks.
        m_flightController.Reset(m_params, C204OperationalState::VglBaselineLock);

        if (!LaunchMetricGridKernels(m_params.enableGeodesicRayTracing) || !Synchronize()) {
            Shutdown();
            return false;
        }

        m_initialized = true;
        spdlog::info(
            "TitorC204Solver initialized [3D grid={}x{}x{}, Lxy={:.1f}m, Lz={:.1f}m, sliceZ={:+.2f}m, power={:.0f}%, Q={:.0f} C, rayTrace={}].",
            m_width, m_height, m_depth,
            m_gridConfig.domainHalfExtent, m_zHalfExtent, m_params.sliceZM,
            std::clamp(m_params.powerLevelPercent, 0.0, 100.0),
            m_flightController.GetEffectiveChargeCoulombs(),
            m_params.enableGeodesicRayTracing ? "ON" : "OFF"
        );
        return true;
    }

    void TitorC204Solver::Shutdown() noexcept {
        if (m_initialized && m_context != nullptr && m_context->IsInitialized()) {
            (void)Synchronize();
        }
        m_sliceVisualDistortion.Release();
        m_sliceG00.Release();
        m_sliceHorizonZone.Release();
        m_groundG00.Release();

        m_g00Grid3D.Release();
        m_lapseAlphaGrid3D.Release();
        m_lapsePerturbationGrid3D.Release();
        m_betaXGrid3D.Release();
        m_betaYGrid3D.Release();
        m_betaZGrid3D.Release();
        m_accelGGrid3D.Release();
        m_horizonZoneGrid3D.Release();

        m_admGradLnAlphaXGrid3D.Release();
        m_admGradLnAlphaYGrid3D.Release();
        m_admGradLnAlphaZGrid3D.Release();
        m_admAccelGGrid3D.Release();

        m_kxxGrid3D.Release();
        m_kyyGrid3D.Release();
        m_kzzGrid3D.Release();
        m_kxyGrid3D.Release();
        m_kxzGrid3D.Release();
        m_kyzGrid3D.Release();
        m_yorkExpansionGrid3D.Release();
        m_admEnergyDensityGrid3D.Release();
        m_admMomentumNormGrid3D.Release();

        m_raySummaryDevice.Release();

        m_context = nullptr;
        m_stream = nullptr;
        m_initialized = false;
        m_stepCount = 0ULL;
        m_simulationTime = 0.0;
    }

    bool TitorC204Solver::LaunchMetricGridKernels(bool syncGeodesicOptics) {
        if (m_context == nullptr || !m_context->MakeCurrent()) {
            return false;
        }

        const C204KernelParams kp{
            m_width,
            m_height,
            m_depth,
            m_gridConfig.domainHalfExtent,
            m_zHalfExtent,
            m_dx,
            m_dy,
            m_dz,
            m_params.sliceZM,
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
            m_params.steeringSpinAzimuthDeg,
            m_flightController.IsForwardTravel(),
            m_flightController.GetVglPulseEnvelope()
        };

        const dim3 block3D(8U, 8U, 4U);
        const dim3 grid3D(
            (m_width + block3D.x - 1U) / block3D.x,
            (m_height + block3D.y - 1U) / block3D.y,
            (m_depth + block3D.z - 1U) / block3D.z
        );

        const dim3 block2D(16U, 16U);
        const dim3 grid2D(
            (m_width + block2D.x - 1U) / block2D.x,
            (m_height + block2D.y - 1U) / block2D.y
        );

        // Pass 1a: Full 3D FP64 metric, weak-field lapse perturbation delta_alpha, and 3D orthogonal spin shift beta.
        ComputeTitorC204MetricGrid3DKernel<<<grid3D, block3D, 0, m_stream>>>(
            m_g00Grid3D.Data(),
            m_lapseAlphaGrid3D.Data(),
            m_lapsePerturbationGrid3D.Data(),
            m_betaXGrid3D.Data(),
            m_betaYGrid3D.Data(),
            m_betaZGrid3D.Data(),
            m_accelGGrid3D.Data(),
            m_horizonZoneGrid3D.Data(),
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 1b: Exact configurable 2D visualization slice at z = sliceZM (+ ground plane at z = groundPlaneZM).
        ComputeTitorC204Slice2DKernel<<<grid2D, block2D, 0, m_stream>>>(
            m_sliceVisualDistortion.Data(),
            m_sliceG00.Data(),
            m_sliceHorizonZone.Data(),
            m_params.sliceZM,
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        ComputeTitorC204Slice2DKernel<<<grid2D, block2D, 0, m_stream>>>(
            nullptr,
            m_groundG00.Data(),
            nullptr,
            m_params.groundPlaneZM,
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 2: 3D cancellation-free log1p(delta_alpha) finite-difference ADM lapse gradient & a_adm.
        ComputeTitorC204AdmLapseGradient3DKernel<<<grid3D, block3D, 0, m_stream>>>(
            m_lapsePerturbationGrid3D.Data(),
            m_admGradLnAlphaXGrid3D.Data(),
            m_admGradLnAlphaYGrid3D.Data(),
            m_admGradLnAlphaZGrid3D.Data(),
            m_admAccelGGrid3D.Data(),
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 3a: 3D extrinsic curvature K_ij, York expansion theta = -K, and ADM Hamiltonian rho_E (WEC).
        ComputeTitorC204ExtrinsicCurvatureAndHamiltonian3DKernel<<<grid3D, block3D, 0, m_stream>>>(
            m_lapseAlphaGrid3D.Data(),
            m_betaXGrid3D.Data(),
            m_betaYGrid3D.Data(),
            m_betaZGrid3D.Data(),
            m_kxxGrid3D.Data(),
            m_kyyGrid3D.Data(),
            m_kzzGrid3D.Data(),
            m_kxyGrid3D.Data(),
            m_kxzGrid3D.Data(),
            m_kyzGrid3D.Data(),
            m_yorkExpansionGrid3D.Data(),
            m_admEnergyDensityGrid3D.Data(),
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 3b: 3D ADM Momentum constraint M_i = D_j(K^j_i - delta^j_i K).
        ComputeTitorC204AdmMomentumConstraint3DKernel<<<grid3D, block3D, 0, m_stream>>>(
            m_kxxGrid3D.Data(),
            m_kyyGrid3D.Data(),
            m_kzzGrid3D.Data(),
            m_kxyGrid3D.Data(),
            m_kxzGrid3D.Data(),
            m_kyzGrid3D.Data(),
            m_admMomentumNormGrid3D.Data(),
            kp
        );
        if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
            return false;
        }

        // Pass 4: Lightweight 64-ray 3D null-geodesic RK4 ray-tracing from cabin probe (x_cabin, 0, 0).
        if (m_params.enableGeodesicRayTracing) {
            TraceTitorC204NullGeodesicsKernel<<<1U, kGeodesicRayCount, 0, m_stream>>>(
                m_lapseAlphaGrid3D.Data(),
                m_betaXGrid3D.Data(),
                m_betaYGrid3D.Data(),
                m_betaZGrid3D.Data(),
                m_admGradLnAlphaXGrid3D.Data(),
                m_admGradLnAlphaYGrid3D.Data(),
                m_admGradLnAlphaZGrid3D.Data(),
                m_raySummaryDevice.Data(),
                kp
            );
            if (!UMGEBUNG_CUDA_CHECK_LAST_ERROR()) {
                return false;
            }

            if (syncGeodesicOptics) {
                if (!m_raySummaryDevice.CopyToHost(m_hostRaySummaryBuf, m_stream) || !Synchronize()) {
                    return false;
                }
                if (!m_hostRaySummaryBuf.empty()) {
                    m_flightController.ApplyGeodesicOpticalTelemetry(m_hostRaySummaryBuf[0]);
                }
            }
        }

        return true;
    }

    bool TitorC204Solver::Step(double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }

        m_flightController.Step(dt, m_simulationTime);
        ++m_stepCount;
        m_simulationTime += dt;

        return LaunchMetricGridKernels(m_params.enableGeodesicRayTracing);
    }

    bool TitorC204Solver::StepMultiple(std::uint64_t stepCount, double dt) {
        if (!m_initialized || m_context == nullptr || !std::isfinite(dt) || dt == 0.0) {
            return false;
        }
        if (stepCount == 0ULL) {
            return Synchronize();
        }

        // Advance the CPU flight-computer state machine across every discrete step
        // (preserving exact VGL 240 s triggers, Borda consensus, O2 depletion, and
        // worldline displacement), then evaluate the complete 4-pass 3D GPU metric,
        // ADM constraint, and null-geodesic ray-tracing pipeline at the target epoch.
        for (std::uint64_t s = 0ULL; s < stepCount; ++s) {
            m_flightController.Step(dt, m_simulationTime);
            ++m_stepCount;
            m_simulationTime += dt;
        }
        if (!LaunchMetricGridKernels(m_params.enableGeodesicRayTracing)) {
            return false;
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

    bool TitorC204Solver::DownloadSliceBuffers() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_sliceVisualDistortion.CopyToHost(m_hostSliceVisual, m_stream) ||
            !m_sliceG00.CopyToHost(m_hostSliceG00, m_stream) ||
            !m_sliceHorizonZone.CopyToHost(m_hostSliceHorizonZone, m_stream) ||
            !m_groundG00.CopyToHost(m_hostGroundG00, m_stream)) {
            return false;
        }
        return Synchronize();
    }

    bool TitorC204Solver::DownloadVolumeDiagnosticBuffers() {
        if (!m_initialized || m_context == nullptr) {
            return false;
        }
        if (!m_g00Grid3D.CopyToHost(m_hostG003D, m_stream) ||
            !m_betaXGrid3D.CopyToHost(m_hostBetaX3D, m_stream) ||
            !m_betaYGrid3D.CopyToHost(m_hostBetaY3D, m_stream) ||
            !m_betaZGrid3D.CopyToHost(m_hostBetaZ3D, m_stream) ||
            !m_admGradLnAlphaXGrid3D.CopyToHost(m_hostAdmGradLnAlphaX3D, m_stream) ||
            !m_admGradLnAlphaYGrid3D.CopyToHost(m_hostAdmGradLnAlphaY3D, m_stream) ||
            !m_admGradLnAlphaZGrid3D.CopyToHost(m_hostAdmGradLnAlphaZ3D, m_stream) ||
            !m_admAccelGGrid3D.CopyToHost(m_hostAdmAccelG3D, m_stream) ||
            !m_yorkExpansionGrid3D.CopyToHost(m_hostYorkExpansion3D, m_stream) ||
            !m_admEnergyDensityGrid3D.CopyToHost(m_hostAdmEnergyDensity3D, m_stream) ||
            !m_admMomentumNormGrid3D.CopyToHost(m_hostAdmMomentumNorm3D, m_stream) ||
            !m_horizonZoneGrid3D.CopyToHost(m_hostHorizonZone3D, m_stream)) {
            return false;
        }
        if (m_params.enableGeodesicRayTracing) {
            if (!m_raySummaryDevice.CopyToHost(m_hostRaySummaryBuf, m_stream)) {
                return false;
            }
        }
        if (!Synchronize()) {
            return false;
        }
        if (m_params.enableGeodesicRayTracing && !m_hostRaySummaryBuf.empty()) {
            m_flightController.ApplyGeodesicOpticalTelemetry(m_hostRaySummaryBuf[0]);
        }
        return true;
    }

    double TitorC204Solver::SampleGrid3DTrilinear(
        const std::vector<double>& grid3D,
        double x,
        double y,
        double z
    ) const noexcept {
        if (grid3D.size() < m_voxelCount || m_width < 2U || m_height < 2U || m_depth < 2U) {
            return 0.0;
        }

        const double Lxy = m_gridConfig.domainHalfExtent;
        const double Lz = m_zHalfExtent;
        if (Lxy <= 0.0 || Lz <= 0.0) {
            return 0.0;
        }

        const double fx = std::clamp(
            ((x + Lxy) / (2.0 * Lxy)) * static_cast<double>(m_width - 1U),
            0.0,
            static_cast<double>(m_width - 1U)
        );
        const double fy = std::clamp(
            ((y + Lxy) / (2.0 * Lxy)) * static_cast<double>(m_height - 1U),
            0.0,
            static_cast<double>(m_height - 1U)
        );
        const double fz = std::clamp(
            ((z + Lz) / (2.0 * Lz)) * static_cast<double>(m_depth - 1U),
            0.0,
            static_cast<double>(m_depth - 1U)
        );

        const std::uint32_t x0 = static_cast<std::uint32_t>(std::floor(fx));
        const std::uint32_t y0 = static_cast<std::uint32_t>(std::floor(fy));
        const std::uint32_t z0 = static_cast<std::uint32_t>(std::floor(fz));
        const std::uint32_t x1 = std::min(x0 + 1U, m_width - 1U);
        const std::uint32_t y1 = std::min(y0 + 1U, m_height - 1U);
        const std::uint32_t z1 = std::min(z0 + 1U, m_depth - 1U);

        const double tx = fx - static_cast<double>(x0);
        const double ty = fy - static_cast<double>(y0);
        const double tz = fz - static_cast<double>(z0);

        auto at = [&](std::uint32_t ix, std::uint32_t iy, std::uint32_t iz) noexcept -> double {
            const std::size_t idx =
                (static_cast<std::size_t>(iz) * static_cast<std::size_t>(m_height) +
                 static_cast<std::size_t>(iy)) * static_cast<std::size_t>(m_width) +
                static_cast<std::size_t>(ix);
            return grid3D[idx];
        };

        const double c00 = at(x0, y0, z0) + tx * (at(x1, y0, z0) - at(x0, y0, z0));
        const double c10 = at(x0, y1, z0) + tx * (at(x1, y1, z0) - at(x0, y1, z0));
        const double c01 = at(x0, y0, z1) + tx * (at(x1, y0, z1) - at(x0, y0, z1));
        const double c11 = at(x0, y1, z1) + tx * (at(x1, y1, z1) - at(x0, y1, z1));

        const double c0 = c00 + ty * (c10 - c00);
        const double c1 = c01 + ty * (c11 - c01);
        return c0 + tz * (c1 - c0);
    }

    bool TitorC204Solver::FetchFieldGrid2DSnapshot(FieldGrid2DSnapshot& outSnapshot) {
        if (!DownloadSliceBuffers()) {
            return false;
        }

        double minV = m_hostSliceVisual.empty() ? 0.0 : m_hostSliceVisual[0];
        double maxV = minV;
        double sumSq = 0.0;
        double peakAbs = 0.0;

        for (double v : m_hostSliceVisual) {
            minV = std::min(minV, v);
            maxV = std::max(maxV, v);
            sumSq += (v * v);
            peakAbs = std::max(peakAbs, std::abs(v));
        }

        // Exact cabin probe evaluation at (x = cabinProbeDistanceM, y = 0, z = sliceZM) for strip-chart.
        const C204MetricPointSample cabinSample = EvaluateC204EffectiveMetricPoint(
            m_params.cabinProbeDistanceM, 0.0, m_params.sliceZM,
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
            m_flightController.GetVglPulseEnvelope(),
            m_params.steeringSpinAzimuthDeg
        );

        outSnapshot = FieldGrid2DSnapshot{};
        outSnapshot.width = m_width;
        outSnapshot.height = m_height;
        outSnapshot.domainHalfExtent = m_gridConfig.domainHalfExtent;
        outSnapshot.scalarField = m_hostSliceVisual;
        outSnapshot.minVal = minV;
        outSnapshot.maxVal = maxV;
        outSnapshot.l2Norm = (m_sliceCellCount > 0U)
            ? std::sqrt(sumSq / static_cast<double>(m_sliceCellCount))
            : 0.0;
        outSnapshot.peakAbsVal = peakAbs;
        outSnapshot.probeSampleValue = cabinSample.metricG00;
        outSnapshot.fieldLabel = "C204 3D ADM Metric Distortion |1 + g_00^eff(x,y,z_slice)|";
        return true;
    }

    bool TitorC204Solver::FetchFieldGrid3DSnapshot(FieldGrid3DSnapshot& outSnapshot) {
        if (!DownloadVolumeDiagnosticBuffers()) {
            return false;
        }

        outSnapshot = FieldGrid3DSnapshot{};
        outSnapshot.width = m_width;
        outSnapshot.height = m_height;
        outSnapshot.depth = m_depth;
        outSnapshot.domainHalfExtentXY = m_gridConfig.domainHalfExtent;
        outSnapshot.domainHalfExtentZ = m_zHalfExtent;
        outSnapshot.metricG00Field = m_hostG003D;
        outSnapshot.admEnergyDensityFieldSI = m_hostAdmEnergyDensity3D;
        outSnapshot.shiftBetaX = m_hostBetaX3D;
        outSnapshot.shiftBetaY = m_hostBetaY3D;
        outSnapshot.shiftBetaZ = m_hostBetaZ3D;
        outSnapshot.scalarField.resize(m_voxelCount);
        for (std::size_t i = 0U; i < m_voxelCount; ++i) {
            outSnapshot.scalarField[i] = std::abs(1.0 + m_hostG003D[i]);
        }
        outSnapshot.fieldLabel = "C204 3D Volumetric ADM Metric |1 + g_00^eff(x,y,z)| & Shift beta(x,y,z)";
        return true;
    }

    bool TitorC204Solver::ComputeSolverDiagnostics(SolverDiagnostics& outDiagnostics) {
        FieldGrid2DSnapshot snap{};
        if (!FetchFieldGrid2DSnapshot(snap)) {
            return false;
        }
        if (!DownloadVolumeDiagnosticBuffers()) {
            return false;
        }

        // 1. Integrate 2D slice distortion energy & classify active horizon cells on z = sliceZM.
        double fieldEnergy = 0.0;
        std::uint64_t negHorizonCount = 0ULL;
        std::uint64_t nullHorizonCount = 0ULL;
        std::uint64_t posHorizonCount = 0ULL;
        const double cellArea = m_dx * m_dy;

        // Also analyze the ground-plane ergosphere intersection (z = groundPlaneZM, default -0.85 m):
        // front negative lobe (x > 0, g_00 > 0), rear negative lobe (x < 0, g_00 > 0),
        // and central positive lobe (|x| < 1.0 m, |y| < 1.5 m, g_00 < 0).
        std::uint64_t groundFrontNegCells = 0ULL;
        std::uint64_t groundRearNegCells = 0ULL;
        std::uint64_t groundCenterPosCells = 0ULL;

        for (std::uint32_t iy = 0U; iy < m_height; ++iy) {
            const double y = -m_gridConfig.domainHalfExtent + static_cast<double>(iy) * m_dy;
            for (std::uint32_t ix = 0U; ix < m_width; ++ix) {
                const double x = -m_gridConfig.domainHalfExtent + static_cast<double>(ix) * m_dx;
                const std::size_t idx = static_cast<std::size_t>(iy) * m_width + ix;

                const double d = m_hostSliceVisual[idx];
                fieldEnergy += 0.5 * (d * d) * cellArea;

                const int zone = m_hostSliceHorizonZone[idx];
                const double gHere = m_hostSliceG00[idx];
                bool crossesZero = false;
                if (zone != 0 && zone != 2) {
                    if (ix + 1U < m_width && (gHere * m_hostSliceG00[idx + 1U] < 0.0)) { crossesZero = true; }
                    if (iy + 1U < m_height && (gHere * m_hostSliceG00[idx + m_width] < 0.0)) { crossesZero = true; }
                }

                if (zone == 0 || crossesZero) {
                    ++nullHorizonCount;
                } else if (zone < 0) {
                    ++negHorizonCount;
                } else if (zone == 1) {
                    ++posHorizonCount;
                }

                // Ground-plane ergosphere lobe census at z = groundPlaneZM.
                const double gGround = m_hostGroundG00[idx];
                if (gGround > 0.0) {
                    if (x > 0.0) {
                        ++groundFrontNegCells;
                    } else if (x < 0.0) {
                        ++groundRearNegCells;
                    }
                } else if (std::abs(x) <= 1.0 && std::abs(y) <= 1.5 && gGround < -0.10) {
                    ++groundCenterPosCells;
                }
            }
        }

        // 2. Reduce 3D volumetric ADM lapse-gradient, extrinsic curvature, Hamiltonian rho_E (WEC),
        //    exotic energy integral, and ADM Momentum constraint across all N_x * N_y * N_z voxels.
        const double voxelVolume = m_dx * m_dy * m_dz;
        double peakAdmAccelG = 0.0;
        double maxAbsYork = 0.0;
        double minEnergyDensitySI = 0.0;
        double maxEnergyDensitySI = 0.0;
        double totalExoticEnergyJ = 0.0;
        std::uint64_t wecViolationCells = 0ULL;
        double maxMomentumNorm = 0.0;
        double sumMomentumSq = 0.0;

        for (std::size_t i = 0U; i < m_voxelCount; ++i) {
            peakAdmAccelG = std::max(peakAdmAccelG, m_hostAdmAccelG3D[i]);
            maxAbsYork = std::max(maxAbsYork, std::abs(m_hostYorkExpansion3D[i]));

            const double rhoE = m_hostAdmEnergyDensity3D[i];
            minEnergyDensitySI = std::min(minEnergyDensitySI, rhoE);
            maxEnergyDensitySI = std::max(maxEnergyDensitySI, rhoE);
            if (rhoE < 0.0) {
                totalExoticEnergyJ += rhoE * voxelVolume;
                if (m_hostHorizonZone3D[i] != 2) {
                    ++wecViolationCells;
                }
            }

            const double mNorm = m_hostAdmMomentumNorm3D[i];
            maxMomentumNorm = std::max(maxMomentumNorm, mNorm);
            sumMomentumSq += (mNorm * mNorm);
        }

        const double l2MomentumNorm = (m_voxelCount > 0U)
            ? std::sqrt(sumMomentumSq / static_cast<double>(m_voxelCount))
            : 0.0;

        // 3. Evaluate exact phenomenological point sample at the pilot cabin (x_cabin, 0, 0).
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
            m_flightController.GetVglPulseEnvelope(),
            m_params.steeringSpinAzimuthDeg
        );

        // Sample the GPU-derived signed 3D finite-difference gradient vector grad(log1p(delta_alpha))
        // at the exact pilot cabin coordinates (x_cabin, 0, 0) before taking its Euclidean norm so
        // mirror symmetry across y = 0 and z = 0 is preserved to machine precision!
        const double admGradXCabin = SampleGrid3DTrilinear(
            m_hostAdmGradLnAlphaX3D, m_params.cabinProbeDistanceM, 0.0, 0.0
        );
        const double admGradYCabin = SampleGrid3DTrilinear(
            m_hostAdmGradLnAlphaY3D, m_params.cabinProbeDistanceM, 0.0, 0.0
        );
        const double admGradZCabin = SampleGrid3DTrilinear(
            m_hostAdmGradLnAlphaZ3D, m_params.cabinProbeDistanceM, 0.0, 0.0
        );
        const double admGradLnAlphaCabin = std::sqrt(
            (admGradXCabin * admGradXCabin) +
            (admGradYCabin * admGradYCabin) +
            (admGradZCabin * admGradZCabin)
        );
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
        outDiagnostics.effectiveCflNumber = 0.0; // Analytical/kinematic metric + ADM constraint evaluation.

        // Populate all flight-computer, Borda/VGL budget, environmental, and ray-traced optical fields.
        m_flightController.PopulateDiagnostics(outDiagnostics);

        // Populate reconciled weak-field lapse & GPU 3D ADM lapse-gradient acceleration.
        outDiagnostics.c204CabinGForce = cabinSample.properAccelG;
        outDiagnostics.c204MetricG00AtCabin = cabinSample.metricG00;
        outDiagnostics.c204MetricGradG00AtCabin = cabinSample.metricGradientInvM;
        outDiagnostics.c204AdmLapseAtCabin = cabinSample.lapseAlpha;
        outDiagnostics.c204AdmLapsePerturbationAtCabin = cabinSample.lapsePerturbationDelta;
        outDiagnostics.c204ShiftBetaAtCabin = scene::Vec3d{
            cabinSample.shiftBetaX, cabinSample.shiftBetaY, cabinSample.shiftBetaZ
        };
        outDiagnostics.c204AdmGradLnAlphaAtCabin = admGradLnAlphaCabin;
        outDiagnostics.c204AdmProperAccelG = admAccelGCabin;
        outDiagnostics.c204AdmCabinAccelResidualG = admCabinResidualG;
        outDiagnostics.c204AdmCabinAccelRatio = admCabinRatio;
        outDiagnostics.c204AdmPeakProperAccelG = peakAdmAccelG;

        // Populate 2D slice horizon counts, 3D grid depth, and ground-plane ergosphere lobe diagnostics.
        outDiagnostics.c204SliceZM = m_params.sliceZM;
        outDiagnostics.c204GridDepthZ = m_depth;
        outDiagnostics.c204NegativeHorizonCells = negHorizonCount;
        outDiagnostics.c204NullHorizonCells = nullHorizonCount;
        outDiagnostics.c204PositiveHorizonCells = posHorizonCount;
        outDiagnostics.c204GroundFrontNegativeLobeCells = groundFrontNegCells;
        outDiagnostics.c204GroundRearNegativeLobeCells = groundRearNegCells;
        outDiagnostics.c204GroundCenterPositiveLobeCells = groundCenterPosCells;
        outDiagnostics.c204GroundNegativeFootprintAreaM2 =
            static_cast<double>(groundFrontNegCells + groundRearNegCells) * cellArea;

        // Populate Pass 3 3+1 ADM extrinsic curvature, Hamiltonian rho_E (WEC), and Momentum constraint diagnostics.
        outDiagnostics.c204AdmMaxYorkExpansion = maxAbsYork;
        outDiagnostics.c204AdmMinEnergyDensitySI = minEnergyDensitySI;
        outDiagnostics.c204AdmMaxEnergyDensitySI = maxEnergyDensitySI;
        outDiagnostics.c204AdmExoticEnergyTotalJ = totalExoticEnergyJ;
        outDiagnostics.c204AdmWecViolationCells = wecViolationCells;
        outDiagnostics.c204AdmMaxMomentumConstraintInvM2 = maxMomentumNorm;
        outDiagnostics.c204AdmL2MomentumConstraintInvM2 = l2MomentumNorm;
        outDiagnostics.c204AdmMaxMomentumDensitySI =
            ComputeAdmMomentumDensityFromConstraintSI(maxMomentumNorm);

        outDiagnostics.c204KerrProgradePhotonR = ComputeKerrProgradePhotonRadius(1.0, m_params.kerrSpinParam);
        outDiagnostics.c204KerrRetrogradePhotonR = ComputeKerrRetrogradePhotonRadius(1.0, m_params.kerrSpinParam);

        outDiagnostics.solverSummary = GetSolverName();
        return true;
    }

} // namespace umgebung::models::thinkers
