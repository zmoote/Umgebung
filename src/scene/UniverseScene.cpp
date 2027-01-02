/**
 * @file UniverseScene.cpp
 * @brief Implementation of `.umgebung` / `.scenario.umgebung` JSON schema v1
 *        validation, serialization, and filesystem I/O across all three
 *        `SimulationDomain`s (`NBodyDynamics`, `FieldGrid2D`, `RadialAndScaleProfile`)
 *        and multi-scale `ScaleTierSubSimulation` links.
 */

#include "umgebung/scene/UniverseScene.hpp"

#include <cmath>
#include <fstream>
#include <unordered_set>

namespace umgebung::scene {

    namespace {

        [[nodiscard]] bool IsFiniteVec3(const Vec3d& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] nlohmann::json Vec3ToJson(const Vec3d& v) {
            return nlohmann::json::array({v.x, v.y, v.z});
        }

        [[nodiscard]] bool JsonToVec3(
            const nlohmann::json& arr,
            Vec3d& outVec,
            const char* fieldName,
            std::string& outError
        ) {
            if (!arr.is_array() || arr.size() != 3U) {
                outError = std::string("Field '") + fieldName + "' must be a 3-element numeric array [x, y, z].";
                return false;
            }
            if (!arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) {
                outError = std::string("Field '") + fieldName + "' contains non-numeric components.";
                return false;
            }
            outVec.x = arr[0].get<double>();
            outVec.y = arr[1].get<double>();
            outVec.z = arr[2].get<double>();
            return true;
        }

        [[nodiscard]] ModelId InferDefaultModelFromProfileAndDomain(
            PhysicsProfileType type,
            SimulationDomain domain
        ) noexcept {
            if (domain == SimulationDomain::FieldGrid2D) {
                return (type == PhysicsProfileType::Mainstream)
                    ? ModelId::MainstreamMaxwellEM
                    : ModelId::UnifiedSynthesis;
            }
            if (domain == SimulationDomain::RadialAndScaleProfile) {
                return (type == PhysicsProfileType::Mainstream)
                    ? ModelId::MainstreamSchwarzschildGR
                    : ModelId::ThinkerHaramein;
            }
            switch (type) {
                case PhysicsProfileType::Mainstream: return ModelId::MainstreamNewtonian;
                case PhysicsProfileType::Unified:    return ModelId::UnifiedSynthesis;
                case PhysicsProfileType::Custom:     return ModelId::UnifiedSynthesis;
            }
            return ModelId::MainstreamNewtonian;
        }

    } // anonymous namespace

    bool UniverseScene::Validate(std::string& outError) const {
        if (schemaVersion != kCurrentSchemaVersion) {
            outError = "Unsupported .umgebung schema_version " + std::to_string(schemaVersion) +
                       " (expected " + std::to_string(kCurrentSchemaVersion) + ").";
            return false;
        }

        if (universeId.empty()) {
            outError = "Scene requires a non-empty 'universe_id' (or 'scenario_id').";
            return false;
        }

        if (name.empty()) {
            outError = "Scene requires a non-empty 'name'.";
            return false;
        }

        if (!std::isfinite(physicsProfile.timestep) || physicsProfile.timestep <= 0.0) {
            outError = "PhysicsProfile 'timestep' must be finite and strictly positive.";
            return false;
        }

        if (!std::isfinite(physicsProfile.mainstreamGravity.gravitationalConstant) ||
            physicsProfile.mainstreamGravity.gravitationalConstant < 0.0) {
            outError = "Mainstream gravity 'gravitational_constant' must be finite and >= 0.";
            return false;
        }

        if (!std::isfinite(physicsProfile.mainstreamGravity.softeningLength) ||
            physicsProfile.mainstreamGravity.softeningLength < 0.0) {
            outError = "Mainstream gravity 'softening_length' must be finite and >= 0.";
            return false;
        }

        if (!std::isfinite(physicsProfile.darkMatterNFW.characteristicDensityRho0) ||
            physicsProfile.darkMatterNFW.characteristicDensityRho0 < 0.0 ||
            !std::isfinite(physicsProfile.darkMatterNFW.scaleRadiusRs) ||
            physicsProfile.darkMatterNFW.scaleRadiusRs <= 0.0) {
            outError = "DarkMatterNFW requires finite rho0 >= 0 and scale radius r_s > 0.";
            return false;
        }

        // Domain-specific structural invariants.
        if (domain == SimulationDomain::FieldGrid2D) {
            const auto& fg = physicsProfile.fieldGrid2D;
            if (fg.gridWidth < 16U || fg.gridHeight < 16U ||
                !std::isfinite(fg.domainHalfExtent) || fg.domainHalfExtent <= 0.0 ||
                !std::isfinite(fg.waveSpeed) || fg.waveSpeed <= 0.0) {
                outError = "FieldGrid2D requires gridWidth/gridHeight >= 16, domainHalfExtent > 0, and waveSpeed > 0.";
                return false;
            }
        } else if (domain == SimulationDomain::RadialAndScaleProfile) {
            const auto& rs = physicsProfile.radialScale;
            if (rs.sampleCount < 8U ||
                !std::isfinite(rs.rangeMin) || !std::isfinite(rs.rangeMax) ||
                rs.rangeMax <= rs.rangeMin) {
                outError = "RadialAndScaleProfile requires sampleCount >= 8 and rangeMax > rangeMin.";
                return false;
            }
            if (rs.logarithmicScale && rs.rangeMin <= 0.0) {
                outError = "RadialAndScaleProfile with logarithmic_scale=true requires range_min > 0.";
                return false;
            }
        }

        if (!std::isfinite(physicsProfile.unifiedField.referenceLightSpeed) ||
            physicsProfile.unifiedField.referenceLightSpeed <= 0.0) {
            outError = "Unified field 'reference_light_speed' must be finite and > 0.";
            return false;
        }

        if (physicsProfile.unifiedField.aetherVortexEnabled) {
            if (!std::isfinite(physicsProfile.unifiedField.aetherVortexCriticalRadius) ||
                physicsProfile.unifiedField.aetherVortexCriticalRadius <= 0.0 ||
                !std::isfinite(physicsProfile.unifiedField.aetherVortexScaleHeight) ||
                physicsProfile.unifiedField.aetherVortexScaleHeight <= 0.0) {
                outError = "Unified field aether vortex requires positive finite critical_radius and scale_height.";
                return false;
            }
        }

        // Validate Mainstream Alcubierre GR 2D slice parameters.
        const auto& alc = physicsProfile.alcubierreGR;
        if (!std::isfinite(alc.bubbleRadiusR) || alc.bubbleRadiusR < 0.0 ||
            !std::isfinite(alc.wallSteepnessSigma) || alc.wallSteepnessSigma <= 0.0 ||
            !std::isfinite(alc.warpVelocityBeta) ||
            !std::isfinite(alc.centerOffsetXM)) {
            outError = "Physics profile 'alcubierre_gr' requires finite parameters with bubble_radius_r >= 0 and wall_steepness_sigma > 0.";
            return false;
        }

        // Validate John Titor C204 parameter invariants.
        const auto& c204p = physicsProfile.unifiedField.titorC204;
        if (!std::isfinite(c204p.powerLevelPercent) || c204p.powerLevelPercent < 0.0 || c204p.powerLevelPercent > 120.0 ||
            !std::isfinite(c204p.envelopeHalfLengthA) || c204p.envelopeHalfLengthA <= 0.0 ||
            !std::isfinite(c204p.envelopeHalfWidthB) || c204p.envelopeHalfWidthB <= 0.0 ||
            !std::isfinite(c204p.envelopeHalfHeightC) || c204p.envelopeHalfHeightC <= 0.0 ||
            !std::isfinite(c204p.vglCheckIntervalSec) || c204p.vglCheckIntervalSec <= 0.0 ||
            !std::isfinite(c204p.payloadMassKg) || c204p.payloadMassKg < 0.0 ||
            c204p.gridDepthZ < 3U ||
            !std::isfinite(c204p.gridHalfExtentZM) || c204p.gridHalfExtentZM <= 0.0 ||
            !std::isfinite(c204p.sliceZM) ||
            !std::isfinite(c204p.groundPlaneZM) ||
            !std::isfinite(c204p.steeringSpinAzimuthDeg)) {
            outError = "Unified field 'titor_c204' requires valid finite positive envelope/3D grid dimensions, VGL interval, payload mass >= 0, and power_level_percent in [0, 120].";
            return false;
        }

        // Validate Alex Collier 6S+3T parameter invariants.
        const auto& col = physicsProfile.unifiedField.collier;
        const double tAxisNormSq =
            (col.temporalAxis[0] * col.temporalAxis[0]) +
            (col.temporalAxis[1] * col.temporalAxis[1]) +
            (col.temporalAxis[2] * col.temporalAxis[2]);
        if (!std::isfinite(col.observerDensity) || col.observerDensity < 1.0 || col.observerDensity > 12.0 ||
            !std::isfinite(col.temporalAxis[0]) || !std::isfinite(col.temporalAxis[1]) ||
            !std::isfinite(col.temporalAxis[2]) || tAxisNormSq <= 0.0 ||
            !std::isfinite(col.spaceTimeMixingAngle) ||
            !std::isfinite(col.blackHoleEmanationStrength) || col.blackHoleEmanationStrength < 0.0 ||
            !std::isfinite(col.collectiveIntentThreshold) || col.collectiveIntentThreshold < 0.0 ||
            col.collectiveIntentThreshold > 1.0 ||
            !std::isfinite(col.cScalingAlpha) ||
            !std::isfinite(col.intentCoherenceThreshold) || col.intentCoherenceThreshold < 0.0 ||
            col.intentCoherenceThreshold > 1.0 ||
            !std::isfinite(col.intentCohesionCoupling) || col.intentCohesionCoupling < 0.0 ||
            !std::isfinite(col.phaseLockAngularRate) || col.phaseLockAngularRate < 0.0 ||
            !std::isfinite(col.coherenceGrowthRate) || col.coherenceGrowthRate < 0.0 ||
            !std::isfinite(col.higherDimSeedScale) || col.higherDimSeedScale < 0.0 ||
            !std::isfinite(col.hollowOuterRadiusMiles) || col.hollowOuterRadiusMiles <= 0.0 ||
            !std::isfinite(col.hollowShellNullDepthMiles) || col.hollowShellNullDepthMiles <= 0.0 ||
            !std::isfinite(col.bodyDiameterMiles) || col.bodyDiameterMiles < 0.0 ||
            !std::isfinite(col.fearWeightCoupling) || col.fearWeightCoupling < 0.0 ||
            !std::isfinite(col.membraneIntentBarrier) || col.membraneIntentBarrier < 0.0 ||
            !std::isfinite(col.membraneAutocatalyticFeedback) || col.membraneAutocatalyticFeedback < 0.0) {
            outError = "Unified field 'collier' requires finite parameters with observer_density in [1, 12], non-zero temporal_axis, collective_intent_threshold in [0, 1], and non-negative couplings.";
            return false;
        }

        std::unordered_set<std::string> seenIds;
        seenIds.reserve(bodies.size());

        for (std::size_t i = 0U; i < bodies.size(); ++i) {
            const BodyEntity& body = bodies[i];
            if (body.id.empty()) {
                outError = "Body at index " + std::to_string(i) + " has an empty 'id'.";
                return false;
            }
            if (!seenIds.insert(body.id).second) {
                outError = "Duplicate body 'id' detected in scene '" + universeId + "': " + body.id;
                return false;
            }
            // NBodyDynamics requires strictly positive gravitational mass; stationary
            // FieldGrid2D device anchors may carry mass >= 0.
            const bool massOk = (domain == SimulationDomain::NBodyDynamics)
                ? (std::isfinite(body.mass) && body.mass > 0.0)
                : (std::isfinite(body.mass) && body.mass >= 0.0);
            if (!massOk) {
                outError = "Body '" + body.id + "' has an invalid mass for domain " + SimulationDomainToString(domain) + ".";
                return false;
            }
            if (!std::isfinite(body.radius) || body.radius < 0.0) {
                outError = "Body '" + body.id + "' must have a finite non-negative radius.";
                return false;
            }
            if (!IsFiniteVec3(body.position) || !IsFiniteVec3(body.velocity)) {
                outError = "Body '" + body.id + "' has non-finite position or velocity components.";
                return false;
            }
        }

        return true;
    }

    nlohmann::json UniverseScene::ToJson() const {
        nlohmann::json bodiesJson = nlohmann::json::array();
        for (const BodyEntity& body : bodies) {
            bodiesJson.push_back({
                {"id", body.id},
                {"name", body.name},
                {"category", body.category},
                {"scale_tier", ScaleTierToString(body.scaleTier)},
                {"parent_id", body.parentId},
                {"mass", body.mass},
                {"radius", body.radius},
                {"position", Vec3ToJson(body.position)},
                {"velocity", Vec3ToJson(body.velocity)},
                {"unified_properties", {
                    {"vibrational_density", body.vibrationalDensity},
                    {"consciousness_coherence", body.consciousnessCoherence},
                    {"phryll_charge", body.phryllCharge}
                }}
            });
        }

        nlohmann::json subSimsJson = nlohmann::json::array();
        for (const auto& sub : subSimulations) {
            subSimsJson.push_back({
                {"id", sub.id},
                {"name", sub.name},
                {"scale_tier", ScaleTierToString(sub.scaleTier)},
                {"domain", SimulationDomainToString(sub.domain)},
                {"parent_id", sub.parentId},
                {"scenario_file", sub.scenarioPath.string()}
            });
        }

        const auto& uf = physicsProfile.unifiedField;
        const auto& fg = physicsProfile.fieldGrid2D;
        const auto& rs = physicsProfile.radialScale;

        return nlohmann::json{
            {"schema_version", schemaVersion},
            {"scope", SimulationScopeToString(scope)},
            {"domain", SimulationDomainToString(domain)},
            {"universe_id", universeId},
            {"name", name},
            {"description", description},
            {"physics_profile", {
                {"type", PhysicsProfileTypeToString(physicsProfile.type)},
                {"default_model", ModelIdToString(physicsProfile.defaultModel)},
                {"recommended_compare_model", physicsProfile.recommendedCompareModel},
                {"integrator", IntegratorTypeToString(physicsProfile.integrator)},
                {"unit_system", physicsProfile.unitSystem},
                {"timestep", physicsProfile.timestep},
                {"default_steps", physicsProfile.defaultSteps},
                {"mainstream_gravity", {
                    {"gravitational_constant", physicsProfile.mainstreamGravity.gravitationalConstant},
                    {"softening_length", physicsProfile.mainstreamGravity.softeningLength}
                }},
                {"dark_matter_nfw", {
                    {"characteristic_density_rho0", physicsProfile.darkMatterNFW.characteristicDensityRho0},
                    {"scale_radius_rs", physicsProfile.darkMatterNFW.scaleRadiusRs}
                }},
                {"alcubierre_gr", {
                    {"bubble_radius_r", physicsProfile.alcubierreGR.bubbleRadiusR},
                    {"wall_steepness_sigma", physicsProfile.alcubierreGR.wallSteepnessSigma},
                    {"warp_velocity_beta", physicsProfile.alcubierreGR.warpVelocityBeta},
                    {"center_offset_x_m", physicsProfile.alcubierreGR.centerOffsetXM},
                    {"propagate_bubble", physicsProfile.alcubierreGR.propagateBubble}
                }},
                {"field_grid_2d", {
                    {"grid_width", fg.gridWidth},
                    {"grid_height", fg.gridHeight},
                    {"domain_half_extent", fg.domainHalfExtent},
                    {"wave_speed", fg.waveSpeed},
                    {"source_frequency", fg.sourceFrequency},
                    {"damping_coeff", fg.dampingCoeff},
                    {"field_quantity_label", fg.fieldQuantityLabel}
                }},
                {"radial_scale", {
                    {"sample_count", rs.sampleCount},
                    {"range_min", rs.rangeMin},
                    {"range_max", rs.rangeMax},
                    {"logarithmic_scale", rs.logarithmicScale},
                    {"reference_schwarzschild_radius", rs.referenceSchwarzschildRadius},
                    {"reference_body_radius", rs.referenceBodyRadius},
                    {"sweep_kind", rs.sweepKind},
                    {"x_axis_label", rs.xAxisLabel},
                    {"y_axis_label", rs.yAxisLabel}
                }},
                {"unified_field", {
                    {"harmonic_vacuum_density", uf.harmonicVacuumDensity},
                    {"reference_light_speed", uf.referenceLightSpeed},
                    {"aether_vortex_enabled", uf.aetherVortexEnabled},
                    {"aether_vortex_critical_radius", uf.aetherVortexCriticalRadius},
                    {"aether_vortex_scale_height", uf.aetherVortexScaleHeight},
                    {"aether_vortex_vertical_field_gz", uf.aetherVortexVerticalFieldGz},
                    {"love_binding_coupling", uf.loveBindingCoupling},
                    {"phryll_field_amplitude", uf.phryllFieldAmplitude},
                    {"base_vibrational_density", uf.baseVibrationalDensity},
                    {"non_linear_time_enabled", uf.nonLinearTimeEnabled},
                    {"haramein", {
                        {"harmonic_vacuum_density", uf.haramein.harmonicVacuumDensity},
                        {"spacetime_torque_omega_z", uf.haramein.spacetimeTorqueOmegaZ}
                    }},
                    {"pais", {
                        {"geometric_factor", uf.pais.geometricFactor},
                        {"surface_charge_density", uf.pais.surfaceChargeDensity},
                        {"rotation_radius", uf.pais.rotationRadius},
                        {"angular_frequency_rad_s", uf.pais.angularFrequencyRadS},
                        {"vibration_amplitude", uf.pais.vibrationAmplitude},
                        {"vibration_frequency_hz", uf.pais.vibrationFrequencyHz},
                        {"translation_speed", uf.pais.translationSpeed},
                        {"inertial_reduction_coupling", uf.pais.inertialReductionCoupling}
                    }},
                    {"vogel_willis", {
                        {"torsion_coil_frequency_hz", uf.vogelWillis.torsionCoilFrequencyHz},
                        {"drive_voltage_v", uf.vogelWillis.driveVoltageV},
                        {"base_termination_angle_deg", uf.vogelWillis.baseTerminationAngleDeg},
                        {"top_termination_angle_deg", uf.vogelWillis.topTerminationAngleDeg},
                        {"saturation_threshold", uf.vogelWillis.saturationThreshold},
                        {"phryll_coupling", uf.vogelWillis.phryllCoupling}
                    }},
                    {"titor_c204", {
                        {"power_level_percent", uf.titorC204.powerLevelPercent},
                        {"injected_charge_coulombs", uf.titorC204.injectedChargeCoulombs},
                        {"target_displacement_years", uf.titorC204.targetDisplacementYears},
                        {"departure_year", uf.titorC204.departureYear},
                        {"payload_mass_kg", uf.titorC204.payloadMassKg},
                        {"envelope_half_length_a", uf.titorC204.envelopeHalfLengthA},
                        {"envelope_half_width_b", uf.titorC204.envelopeHalfWidthB},
                        {"envelope_half_height_c", uf.titorC204.envelopeHalfHeightC},
                        {"envelope_offset_x_m", uf.titorC204.envelopeOffsetXM},
                        {"mass_offset_m", uf.titorC204.massOffsetM},
                        {"singularity_spacing_m", uf.titorC204.singularitySpacingM},
                        {"cabin_probe_distance_m", uf.titorC204.cabinProbeDistanceM},
                        {"tipler_wavelength_m", uf.titorC204.tiplerWavelengthM},
                        {"damping_scale_m", uf.titorC204.dampingScaleM},
                        {"wall_steepness_sigma", uf.titorC204.wallSteepnessSigma},
                        {"xray_vent_cone_deg", uf.titorC204.xrayVentConeDeg},
                        {"vgl_check_interval_sec", uf.titorC204.vglCheckIntervalSec},
                        {"vgl_charge_budget_coulombs", uf.titorC204.vglChargeBudgetCoulombs},
                        {"vgl_fault_threshold", uf.titorC204.vglFaultThreshold},
                        {"simulated_vgl_anomaly", uf.titorC204.simulatedVglAnomaly},
                        {"ramp_up_duration_sec", uf.titorC204.rampUpDurationSec},
                        {"kerr_spin_param", uf.titorC204.kerrSpinParam},
                        {"kerr_charge_param", uf.titorC204.kerrChargeParam},
                        {"tipler_cylinder_param_ar", uf.titorC204.tiplerCylinderParamAR},
                        {"simulate_single_computer_failure", uf.titorC204.simulateSingleComputerFailure},
                        {"grid_depth_z", uf.titorC204.gridDepthZ},
                        {"grid_half_extent_z_m", uf.titorC204.gridHalfExtentZM},
                        {"slice_z_m", uf.titorC204.sliceZM},
                        {"ground_plane_z_m", uf.titorC204.groundPlaneZM},
                        {"steering_spin_azimuth_deg", uf.titorC204.steeringSpinAzimuthDeg},
                        {"enforce_vgl_budget_abort", uf.titorC204.enforceVglBudgetAbort},
                        {"enable_geodesic_ray_tracing", uf.titorC204.enableGeodesicRayTracing}
                    }},
                    {"collier", {
                        {"observer_density", uf.collier.observerDensity},
                        {"temporal_axis", nlohmann::json::array({
                            uf.collier.temporalAxis[0],
                            uf.collier.temporalAxis[1],
                            uf.collier.temporalAxis[2]
                        })},
                        {"space_time_mixing_angle", uf.collier.spaceTimeMixingAngle},
                        {"black_hole_emanation_strength", uf.collier.blackHoleEmanationStrength},
                        {"collective_intent_threshold", uf.collier.collectiveIntentThreshold},
                        {"c_scaling_alpha", uf.collier.cScalingAlpha},
                        {"intent_coherence_threshold", uf.collier.intentCoherenceThreshold},
                        {"intent_cohesion_coupling", uf.collier.intentCohesionCoupling},
                        {"phase_lock_angular_rate", uf.collier.phaseLockAngularRate},
                        {"coherence_growth_rate", uf.collier.coherenceGrowthRate},
                        {"higher_dim_seed_scale", uf.collier.higherDimSeedScale},
                        {"field_mode", uf.collier.fieldMode},
                        {"hollow_outer_radius_miles", uf.collier.hollowOuterRadiusMiles},
                        {"hollow_shell_null_depth_miles", uf.collier.hollowShellNullDepthMiles},
                        {"body_diameter_miles", uf.collier.bodyDiameterMiles},
                        {"fear_weight_coupling", uf.collier.fearWeightCoupling},
                        {"membrane_intent_barrier", uf.collier.membraneIntentBarrier},
                        {"membrane_autocatalytic_feedback", uf.collier.membraneAutocatalyticFeedback}
                    }}
                }}
            }},
            {"bodies", std::move(bodiesJson)},
            {"sub_simulations", std::move(subSimsJson)}
        };
    }

    bool UniverseScene::FromJson(
        const nlohmann::json& jsonObj,
        UniverseScene& outScene,
        std::string& outError
    ) {
        if (!jsonObj.is_object()) {
            outError = "Root of .umgebung document must be a JSON object.";
            return false;
        }

        try {
            UniverseScene parsed{};
            parsed.schemaVersion = jsonObj.value("schema_version", 0U);

            if (jsonObj.contains("scope") && jsonObj["scope"].is_string()) {
                const std::string scopeStr = jsonObj["scope"].get<std::string>();
                if (!SimulationScopeFromString(scopeStr, parsed.scope)) {
                    outError = "Unknown scene 'scope': '" + scopeStr + "'.";
                    return false;
                }
            } else {
                parsed.scope = SimulationScope::Scenario;
            }

            if (jsonObj.contains("domain") && jsonObj["domain"].is_string()) {
                const std::string domainStr = jsonObj["domain"].get<std::string>();
                if (!SimulationDomainFromString(domainStr, parsed.domain)) {
                    outError = "Unknown scene 'domain': '" + domainStr + "'.";
                    return false;
                }
            } else {
                parsed.domain = SimulationDomain::NBodyDynamics;
            }

            if (jsonObj.contains("scenario_id") && jsonObj["scenario_id"].is_string()) {
                parsed.universeId = jsonObj["scenario_id"].get<std::string>();
            } else {
                parsed.universeId = jsonObj.value("universe_id", std::string{});
            }

            parsed.name = jsonObj.value("name", std::string{});
            parsed.description = jsonObj.value("description", std::string{});

            if (jsonObj.contains("physics_profile") && jsonObj["physics_profile"].is_object()) {
                const auto& prof = jsonObj["physics_profile"];

                const std::string typeStr = prof.value("type", std::string("Mainstream"));
                if (!PhysicsProfileTypeFromString(typeStr, parsed.physicsProfile.type)) {
                    outError = "Unknown physics_profile.type '" + typeStr + "'.";
                    return false;
                }

                if (prof.contains("default_model") && prof["default_model"].is_string()) {
                    const std::string modelStr = prof["default_model"].get<std::string>();
                    if (!ModelIdFromString(modelStr, parsed.physicsProfile.defaultModel)) {
                        outError = "Unknown physics_profile.default_model '" + modelStr + "'.";
                        return false;
                    }
                } else {
                    parsed.physicsProfile.defaultModel =
                        InferDefaultModelFromProfileAndDomain(parsed.physicsProfile.type, parsed.domain);
                }

                parsed.physicsProfile.recommendedCompareModel =
                    prof.value("recommended_compare_model", std::string{});

                const std::string integStr = prof.value("integrator", std::string("VelocityVerlet"));
                if (!IntegratorTypeFromString(integStr, parsed.physicsProfile.integrator)) {
                    outError = "Unknown physics_profile.integrator '" + integStr + "'.";
                    return false;
                }

                parsed.physicsProfile.unitSystem = prof.value("unit_system", std::string("Normalized"));
                parsed.physicsProfile.timestep = prof.value("timestep", 1.0e-3);
                parsed.physicsProfile.defaultSteps = prof.value("default_steps", 1000ULL);

                if (prof.contains("mainstream_gravity") && prof["mainstream_gravity"].is_object()) {
                    const auto& grav = prof["mainstream_gravity"];
                    parsed.physicsProfile.mainstreamGravity.gravitationalConstant =
                        grav.value("gravitational_constant", 6.67430e-11);
                    parsed.physicsProfile.mainstreamGravity.softeningLength =
                        grav.value("softening_length", 0.0);
                }

                if (prof.contains("dark_matter_nfw") && prof["dark_matter_nfw"].is_object()) {
                    const auto& nfw = prof["dark_matter_nfw"];
                    parsed.physicsProfile.darkMatterNFW.characteristicDensityRho0 =
                        nfw.value("characteristic_density_rho0", 0.0);
                    parsed.physicsProfile.darkMatterNFW.scaleRadiusRs =
                        nfw.value("scale_radius_rs", 2.0);
                }

                if (prof.contains("alcubierre_gr") && prof["alcubierre_gr"].is_object()) {
                    const auto& alc = prof["alcubierre_gr"];
                    parsed.physicsProfile.alcubierreGR.bubbleRadiusR =
                        alc.value("bubble_radius_r", 0.0);
                    parsed.physicsProfile.alcubierreGR.wallSteepnessSigma =
                        alc.value("wall_steepness_sigma", 1.0);
                    parsed.physicsProfile.alcubierreGR.warpVelocityBeta =
                        alc.value("warp_velocity_beta", 1.25);
                    parsed.physicsProfile.alcubierreGR.centerOffsetXM =
                        alc.value("center_offset_x_m", 0.0);
                    parsed.physicsProfile.alcubierreGR.propagateBubble =
                        alc.value("propagate_bubble", false);
                }

                if (prof.contains("field_grid_2d") && prof["field_grid_2d"].is_object()) {
                    const auto& fg = prof["field_grid_2d"];
                    auto& dst = parsed.physicsProfile.fieldGrid2D;
                    dst.gridWidth = fg.value("grid_width", 128U);
                    dst.gridHeight = fg.value("grid_height", 128U);
                    dst.domainHalfExtent = fg.value("domain_half_extent", 2.0);
                    dst.waveSpeed = fg.value("wave_speed", 1.0);
                    dst.sourceFrequency = fg.value("source_frequency", 1.5);
                    dst.dampingCoeff = fg.value("damping_coeff", 0.002);
                    dst.fieldQuantityLabel = fg.value("field_quantity_label", std::string("|S| / Field Amplitude"));
                }

                if (prof.contains("radial_scale") && prof["radial_scale"].is_object()) {
                    const auto& rs = prof["radial_scale"];
                    auto& dst = parsed.physicsProfile.radialScale;
                    dst.sampleCount = rs.value("sample_count", 256U);
                    dst.rangeMin = rs.value("range_min", 0.05);
                    dst.rangeMax = rs.value("range_max", 5.0);
                    dst.logarithmicScale = rs.value("logarithmic_scale", false);
                    dst.referenceSchwarzschildRadius = rs.value("reference_schwarzschild_radius", 1.0);
                    dst.referenceBodyRadius = rs.value("reference_body_radius", 1.5);
                    dst.sweepKind = rs.value("sweep_kind", std::string("VacuumHorizon"));
                    dst.xAxisLabel = rs.value("x_axis_label", std::string("r / R_s"));
                    dst.yAxisLabel = rs.value("y_axis_label", std::string("P(r)/P_0 and c'(r)/c"));
                }

                if (prof.contains("unified_field") && prof["unified_field"].is_object()) {
                    const auto& uf = prof["unified_field"];
                    auto& dst = parsed.physicsProfile.unifiedField;

                    dst.harmonicVacuumDensity = uf.value("harmonic_vacuum_density", 5.155e96);
                    dst.haramein.harmonicVacuumDensity = dst.harmonicVacuumDensity;
                    dst.referenceLightSpeed = uf.value("reference_light_speed", 299792458.0);
                    dst.aetherVortexEnabled = uf.value("aether_vortex_enabled", false);
                    dst.aetherVortexCriticalRadius = uf.value("aether_vortex_critical_radius", 1.0);
                    dst.aetherVortexScaleHeight = uf.value("aether_vortex_scale_height", 1.0);
                    dst.aetherVortexVerticalFieldGz = uf.value("aether_vortex_vertical_field_gz", 0.0);
                    dst.loveBindingCoupling = uf.value("love_binding_coupling", 0.0);
                    dst.phryllFieldAmplitude = uf.value("phryll_field_amplitude", 0.0);
                    dst.baseVibrationalDensity = uf.value("base_vibrational_density", 3.0);
                    dst.nonLinearTimeEnabled = uf.value("non_linear_time_enabled", false);

                    if (uf.contains("haramein") && uf["haramein"].is_object()) {
                        const auto& h = uf["haramein"];
                        dst.haramein.harmonicVacuumDensity = h.value("harmonic_vacuum_density", dst.harmonicVacuumDensity);
                        dst.haramein.spacetimeTorqueOmegaZ = h.value("spacetime_torque_omega_z", 0.0);
                    }

                    if (uf.contains("pais") && uf["pais"].is_object()) {
                        const auto& p = uf["pais"];
                        dst.pais.geometricFactor = p.value("geometric_factor", 1.0);
                        dst.pais.surfaceChargeDensity = p.value("surface_charge_density", 0.0);
                        dst.pais.rotationRadius = p.value("rotation_radius", 2.0);
                        dst.pais.angularFrequencyRadS = p.value("angular_frequency_rad_s", 0.0);
                        dst.pais.vibrationAmplitude = p.value("vibration_amplitude", 0.0);
                        dst.pais.vibrationFrequencyHz = p.value("vibration_frequency_hz", 0.0);
                        dst.pais.translationSpeed = p.value("translation_speed", 0.0);
                        dst.pais.inertialReductionCoupling = p.value("inertial_reduction_coupling", 0.0);
                    }

                    if (uf.contains("vogel_willis") && uf["vogel_willis"].is_object()) {
                        const auto& vw = uf["vogel_willis"];
                        dst.vogelWillis.torsionCoilFrequencyHz = vw.value("torsion_coil_frequency_hz", 4096.0);
                        dst.vogelWillis.driveVoltageV = vw.value("drive_voltage_v", 20.0);
                        dst.vogelWillis.baseTerminationAngleDeg = vw.value("base_termination_angle_deg", 51.84);
                        dst.vogelWillis.topTerminationAngleDeg = vw.value("top_termination_angle_deg", 60.0);
                        dst.vogelWillis.saturationThreshold = vw.value("saturation_threshold", 1000.0);
                        dst.vogelWillis.phryllCoupling = vw.value("phryll_coupling", 0.0);
                    }

                    if (uf.contains("titor_c204") && uf["titor_c204"].is_object()) {
                        const auto& tc = uf["titor_c204"];
                        dst.titorC204.powerLevelPercent = tc.value("power_level_percent", 100.0);
                        dst.titorC204.injectedChargeCoulombs = tc.value("injected_charge_coulombs", 288000.0);
                        dst.titorC204.targetDisplacementYears = tc.value("target_displacement_years", -61.0);
                        dst.titorC204.departureYear = tc.value("departure_year", 2036.0);
                        dst.titorC204.payloadMassKg = tc.value("payload_mass_kg", 1850.0);
                        dst.titorC204.envelopeHalfLengthA = tc.value("envelope_half_length_a", 11.0);
                        dst.titorC204.envelopeHalfWidthB = tc.value("envelope_half_width_b", 3.0);
                        dst.titorC204.envelopeHalfHeightC = tc.value("envelope_half_height_c", 3.0);
                        dst.titorC204.envelopeOffsetXM = tc.value("envelope_offset_x_m", 1.5);
                        dst.titorC204.massOffsetM = tc.value("mass_offset_m", 5.0);
                        dst.titorC204.singularitySpacingM = tc.value("singularity_spacing_m", 0.48);
                        dst.titorC204.cabinProbeDistanceM = tc.value("cabin_probe_distance_m", 1.8);
                        dst.titorC204.tiplerWavelengthM = tc.value("tipler_wavelength_m", 3.84);
                        dst.titorC204.dampingScaleM = tc.value("damping_scale_m", 6.5);
                        dst.titorC204.wallSteepnessSigma = tc.value("wall_steepness_sigma", 4.0);
                        dst.titorC204.xrayVentConeDeg = tc.value("xray_vent_cone_deg", 170.0);
                        dst.titorC204.vglCheckIntervalSec = tc.value("vgl_check_interval_sec", 240.0);
                        dst.titorC204.vglChargeBudgetCoulombs = tc.value("vgl_charge_budget_coulombs", 54000.0);
                        dst.titorC204.vglFaultThreshold = tc.value("vgl_fault_threshold", 0.15);
                        dst.titorC204.simulatedVglAnomaly = tc.value("simulated_vgl_anomaly", 0.0);
                        dst.titorC204.rampUpDurationSec = tc.value("ramp_up_duration_sec", 10.0);
                        dst.titorC204.kerrSpinParam = tc.value("kerr_spin_param", 0.92);
                        dst.titorC204.kerrChargeParam = tc.value("kerr_charge_param", 0.45);
                        dst.titorC204.tiplerCylinderParamAR = tc.value("tipler_cylinder_param_ar", 0.75);
                        dst.titorC204.simulateSingleComputerFailure = tc.value("simulate_single_computer_failure", false);
                        dst.titorC204.gridDepthZ = tc.value("grid_depth_z", 17U);
                        dst.titorC204.gridHalfExtentZM = tc.value("grid_half_extent_z_m", 4.0);
                        dst.titorC204.sliceZM = tc.value("slice_z_m", 0.0);
                        dst.titorC204.groundPlaneZM = tc.value("ground_plane_z_m", -0.85);
                        dst.titorC204.steeringSpinAzimuthDeg = tc.value("steering_spin_azimuth_deg", 90.0);
                        dst.titorC204.enforceVglBudgetAbort = tc.value("enforce_vgl_budget_abort", true);
                        dst.titorC204.enableGeodesicRayTracing = tc.value("enable_geodesic_ray_tracing", true);
                    }

                    if (uf.contains("collier") && uf["collier"].is_object()) {
                        const auto& col = uf["collier"];
                        dst.collier.observerDensity = col.value("observer_density", 3.0);
                        if (col.contains("temporal_axis")) {
                            Vec3d axisVec{};
                            if (!JsonToVec3(col["temporal_axis"], axisVec, "unified_field.collier.temporal_axis", outError)) {
                                return false;
                            }
                            dst.collier.temporalAxis = {axisVec.x, axisVec.y, axisVec.z};
                        }
                        dst.collier.spaceTimeMixingAngle = col.value("space_time_mixing_angle", 0.0);
                        dst.collier.blackHoleEmanationStrength = col.value("black_hole_emanation_strength", 0.25);
                        dst.collier.collectiveIntentThreshold = col.value("collective_intent_threshold", 0.10);
                        dst.collier.cScalingAlpha = col.value("c_scaling_alpha", 0.15);
                        dst.collier.intentCoherenceThreshold = col.value("intent_coherence_threshold", 0.75);
                        dst.collier.intentCohesionCoupling = col.value("intent_cohesion_coupling", 0.15);
                        dst.collier.phaseLockAngularRate = col.value("phase_lock_angular_rate", 0.35);
                        dst.collier.coherenceGrowthRate = col.value("coherence_growth_rate", 0.12);
                        dst.collier.higherDimSeedScale = col.value("higher_dim_seed_scale", 0.25);
                        dst.collier.fieldMode = col.value("field_mode", std::string("BlackHole12DPhaseGrid"));
                        dst.collier.hollowOuterRadiusMiles = col.value("hollow_outer_radius_miles", 3959.0);
                        dst.collier.hollowShellNullDepthMiles = col.value("hollow_shell_null_depth_miles", 715.0);
                        dst.collier.bodyDiameterMiles = col.value("body_diameter_miles", 0.0);
                        dst.collier.fearWeightCoupling = col.value("fear_weight_coupling", 0.45);
                        dst.collier.membraneIntentBarrier = col.value("membrane_intent_barrier", 0.35);
                        dst.collier.membraneAutocatalyticFeedback = col.value("membrane_autocatalytic_feedback", 0.25);
                    }
                }
            }

            if (jsonObj.contains("bodies")) {
                if (!jsonObj["bodies"].is_array()) {
                    outError = "Field 'bodies' must be a JSON array.";
                    return false;
                }

                parsed.bodies.reserve(jsonObj["bodies"].size());
                for (const auto& bodyJson : jsonObj["bodies"]) {
                    if (!bodyJson.is_object()) {
                        outError = "Every element in 'bodies' must be a JSON object.";
                        return false;
                    }

                    BodyEntity body{};
                    body.id = bodyJson.value("id", std::string{});
                    body.name = bodyJson.value("name", body.id);
                    body.category = bodyJson.value("category", std::string("Body"));
                    body.parentId = bodyJson.value("parent_id", std::string{});
                    body.mass = bodyJson.value("mass", 1.0);
                    body.radius = bodyJson.value("radius", 0.05);

                    if (bodyJson.contains("scale_tier") && bodyJson["scale_tier"].is_string()) {
                        ScaleTier tier{};
                        if (ScaleTierFromString(bodyJson["scale_tier"].get<std::string>(), tier)) {
                            body.scaleTier = tier;
                        }
                    }

                    if (!bodyJson.contains("position") ||
                        !JsonToVec3(bodyJson["position"], body.position, "bodies[].position", outError)) {
                        return false;
                    }
                    if (!bodyJson.contains("velocity") ||
                        !JsonToVec3(bodyJson["velocity"], body.velocity, "bodies[].velocity", outError)) {
                        return false;
                    }

                    if (bodyJson.contains("unified_properties") && bodyJson["unified_properties"].is_object()) {
                        const auto& up = bodyJson["unified_properties"];
                        body.vibrationalDensity = up.value("vibrational_density", 3.0);
                        body.consciousnessCoherence = up.value("consciousness_coherence", 0.0);
                        body.phryllCharge = up.value("phryll_charge", 0.0);
                    }

                    parsed.bodies.push_back(std::move(body));
                }
            }

            if (jsonObj.contains("sub_simulations") && jsonObj["sub_simulations"].is_array()) {
                for (const auto& subJson : jsonObj["sub_simulations"]) {
                    if (!subJson.is_object()) {
                        continue;
                    }
                    ScaleTierSubSimulation sub{};
                    sub.id = subJson.value("id", std::string{});
                    sub.name = subJson.value("name", sub.id);
                    sub.parentId = subJson.value("parent_id", std::string{});
                    sub.scenarioPath = std::filesystem::path(subJson.value("scenario_file", std::string{}));

                    if (subJson.contains("scale_tier") && subJson["scale_tier"].is_string()) {
                        ScaleTier tier{};
                        if (ScaleTierFromString(subJson["scale_tier"].get<std::string>(), tier)) {
                            sub.scaleTier = tier;
                        }
                    }
                    if (subJson.contains("domain") && subJson["domain"].is_string()) {
                        SimulationDomain dom{};
                        if (SimulationDomainFromString(subJson["domain"].get<std::string>(), dom)) {
                            sub.domain = dom;
                        }
                    }
                    if (!sub.id.empty() && !sub.scenarioPath.empty()) {
                        parsed.subSimulations.push_back(std::move(sub));
                    }
                }
            }

            if (!parsed.Validate(outError)) {
                return false;
            }

            outScene = std::move(parsed);
            return true;
        } catch (const nlohmann::json::exception& ex) {
            outError = std::string("JSON parsing error: ") + ex.what();
            return false;
        }
    }

    bool UniverseScene::LoadFromFile(
        const std::filesystem::path& filePath,
        UniverseScene& outScene,
        std::string& outError
    ) {
        std::ifstream file(filePath);
        if (!file.is_open()) {
            outError = "Failed to open .umgebung file: " + filePath.string();
            return false;
        }

        nlohmann::json parsedJson;
        try {
            file >> parsedJson;
        } catch (const nlohmann::json::exception& ex) {
            outError = "Malformed JSON in '" + filePath.string() + "': " + ex.what();
            return false;
        }

        if (!FromJson(parsedJson, outScene, outError)) {
            return false;
        }

        outScene.sourcePath = filePath;

        // Resolve relative `sub_simulations[].scenarioPath` against the parent `.umgebung` file.
        const std::filesystem::path baseDir = filePath.parent_path();
        for (auto& sub : outScene.subSimulations) {
            if (sub.scenarioPath.is_relative()) {
                sub.scenarioPath = (baseDir / sub.scenarioPath).lexically_normal();
            }
        }

        return true;
    }

    bool UniverseScene::SaveToFile(
        const std::filesystem::path& filePath,
        std::string& outError
    ) const {
        if (!Validate(outError)) {
            return false;
        }

        std::ofstream file(filePath);
        if (!file.is_open()) {
            outError = "Failed to open destination file for writing: " + filePath.string();
            return false;
        }

        file << ToJson().dump(2) << '\n';
        if (!file.good()) {
            outError = "I/O error while writing .umgebung file: " + filePath.string();
            return false;
        }
        return true;
    }

} // namespace umgebung::scene
