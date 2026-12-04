#include "sensor_synthesizer.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace ac_core {
namespace {

Vec3 parse_vec3(const nlohmann::json& j, const char* key, const Vec3& def) {
    if (!j.contains(key) || !j[key].is_array() || j[key].size() < 3) return def;
    return {j[key][0].get<double>(), j[key][1].get<double>(), j[key][2].get<double>()};
}

ConeColor swapped_color(ConeColor c) {
    switch (c) {
        case ConeColor::Blue: return ConeColor::Yellow;
        case ConeColor::Yellow: return ConeColor::Blue;
        case ConeColor::OrangeSmall: return ConeColor::OrangeLarge;
        case ConeColor::OrangeLarge: return ConeColor::OrangeSmall;
        default: return ConeColor::Unknown;
    }
}

// XY covariance in base_link of a polar (range, bearing) measurement.
std::array<double, 4> polar_cov_xy(double range, double bearing, double sigma_r, double sigma_b) {
    const double cb = std::cos(bearing), sb = std::sin(bearing);
    const double vr = sigma_r * sigma_r;
    const double vt = (range * sigma_b) * (range * sigma_b);
    return {
        vr * cb * cb + vt * sb * sb,
        (vr - vt) * cb * sb,
        (vr - vt) * cb * sb,
        vr * sb * sb + vt * cb * cb,
    };
}

double range_sigma(const ConeDetectorConfig& cfg, double range) {
    return std::max(cfg.min_range_sigma_m, cfg.range_noise_pct * range + cfg.range_noise_quad_per_m * range * range);
}

}  // namespace

std::vector<DetectedCone> simulate_cone_scan(
    const ConeDetectorConfig& cfg,
    const Pose3D& ego,
    const std::vector<TrackCone>& cones,
    bool enable_noise,
    std::mt19937_64& rng) {
    std::vector<DetectedCone> dets;
    const double half_fov = 0.5 * cfg.hfov_deg * kDegToRad;
    const double max_r = std::max(cfg.max_range_m, cfg.min_range_m + 1e-3);
    const double sigma_b = cfg.bearing_noise_deg * kDegToRad;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Visibility is decided from the real sensor pose (nominal mount + calibration error).
    const Basis3 sensor_in_base = basis_from_rpy_deg(0.0, 0.0, cfg.extrinsic_yaw_bias_deg);
    const Vec3 sensor_pos_world = ego.pos + ego.basis.to_world(cfg.mount_pos_base_m + cfg.extrinsic_pos_bias_m);

    struct Candidate {
        const TrackCone* cone;
        Vec3 rel;              // cone base in the real sensor frame
        double range;
        double bearing;
        double half_width;     // angular half-width of the silhouette
        double visible = 1.0;  // unoccluded fraction
    };
    // Cones closer than min_range or just outside the FOV still occlude, so collect them too.
    std::vector<Candidate> cands;
    for (const auto& cone : cones) {
        const Vec3 rel = sensor_in_base.to_local(ego.basis.to_local(cone.pos_enu - sensor_pos_world));
        const double range = std::hypot(rel.x, rel.y);
        if (range < 0.05 || range > max_r) continue;
        const double bearing = std::atan2(rel.y, rel.x);
        const double half_width = std::atan2(cfg.cone_base_radius_m, range);
        if (std::abs(bearing) > half_fov + half_width) continue;
        cands.push_back({&cone, rel, range, bearing, half_width});
    }

    if (cfg.occlusion && cfg.cone_height_m > 0.0) {
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.range < b.range; });
        const double c = cfg.cone_height_m;
        for (size_t i = 0; i < cands.size(); ++i) {
            Candidate& far = cands[i];
            for (size_t k = 0; k < i; ++k) {
                const Candidate& near = cands[k];
                const double lo = std::max(far.bearing - far.half_width, near.bearing - near.half_width);
                const double hi = std::min(far.bearing + far.half_width, near.bearing + near.half_width);
                if (hi <= lo) continue;
                const double h_overlap = std::clamp((hi - lo) / (2.0 * far.half_width), 0.0, 1.0);
                // The line from the sensor over the near cone's tip reaches this height at the far
                // cone's range; everything of the far cone below it is hidden.
                const double h = -near.rel.z;  // sensor height above the near cone's base
                const double shadow = h - (h - c) * (far.range / near.range);
                const double v_hidden = std::clamp(shadow / c, 0.0, 1.0);
                far.visible *= 1.0 - h_overlap * v_hidden;
            }
        }
    }

    for (const auto& cand : cands) {
        if (cand.range < cfg.min_range_m || std::abs(cand.bearing) > half_fov) continue;
        if (cfg.occlusion && cand.visible < cfg.min_visible_fraction) continue;
        const double r = cand.range;
        if (enable_noise) {
            double p = cfg.detect_prob_near * (1.0 - cfg.dropout_prob) * cand.visible;
            if (cfg.range_50pct_m > 0.0) {
                p /= 1.0 + std::exp((r - cfg.range_50pct_m) / std::max(0.05, cfg.falloff_width_m));
            }
            if (u01(rng) >= p) continue;
        }

        const double sigma_r = range_sigma(cfg, r);
        double meas_r = r;
        double meas_b = cand.bearing;
        if (enable_noise) {
            std::normal_distribution<double> nr(0.0, sigma_r);
            std::normal_distribution<double> nb(0.0, sigma_b);
            meas_r = std::max(0.1, r + nr(rng));
            meas_b = cand.bearing + nb(rng);
        }

        const TrackCone& cone = *cand.cone;
        DetectedCone dc{};
        dc.id = cfg.expose_gt_ids ? cone.id : 0;
        dc.color = cone.color;
        dc.confidence = static_cast<float>(std::clamp(1.0 - 0.3 * (r / max_r), 0.3, 0.99) * cand.visible);
        if (enable_noise) {
            double acc = cfg.color_accuracy;
            if (cfg.color_accuracy_at_max_range >= 0.0) {
                acc += (cfg.color_accuracy_at_max_range - cfg.color_accuracy) * std::clamp(r / max_r, 0.0, 1.0);
            }
            if (u01(rng) > acc) {
                const ConeColor swapped = swapped_color(cone.color);
                if (cfg.color_swap_share > 0.0 && swapped != ConeColor::Unknown && u01(rng) < cfg.color_swap_share) {
                    dc.color = swapped;  // a confidently wrong colour: keep the confidence
                } else {
                    dc.color = ConeColor::Unknown;
                    dc.confidence *= 0.5f;
                }
            }
        }
        // Reported in base_link through the nominal mount (the detector doesn't know its calibration error).
        dc.pos_base = cfg.mount_pos_base_m + Vec3{meas_r * std::cos(meas_b), meas_r * std::sin(meas_b), cand.rel.z};
        dc.cov_xy = polar_cov_xy(meas_r, meas_b, sigma_r, sigma_b);

        dc.gt_id = cone.id;
        dc.gt_color = cone.color;
        dc.gt_pos_base = ego.basis.to_local(cone.pos_enu - ego.pos);
        dc.visible_fraction = static_cast<float>(cand.visible);
        dets.push_back(dc);
    }

    if (enable_noise && cfg.false_positives_per_scan > 0.0) {
        std::poisson_distribution<int> n_fp(cfg.false_positives_per_scan);
        const int n = n_fp(rng);
        const double r0 = cfg.min_range_m;
        for (int k = 0; k < n; ++k) {
            // Uniform over the FOV sector area
            const double r = std::sqrt(r0 * r0 + u01(rng) * (max_r * max_r - r0 * r0));
            const double b = (2.0 * u01(rng) - 1.0) * half_fov;
            const double pick = u01(rng);
            DetectedCone dc{};
            dc.color = pick < 0.4 ? ConeColor::Blue : (pick < 0.8 ? ConeColor::Yellow : ConeColor::Unknown);
            dc.confidence = static_cast<float>(0.2 + 0.3 * u01(rng));
            dc.pos_base = {cfg.mount_pos_base_m.x + r * std::cos(b), cfg.mount_pos_base_m.y + r * std::sin(b), 0.0};
            dc.cov_xy = polar_cov_xy(r, b, range_sigma(cfg, r), sigma_b);
            dc.gt_pos_base = dc.pos_base;
            dc.visible_fraction = 0.0f;
            dets.push_back(dc);
        }
    }

    // Real detectors emit in no particular order; don't leak "sorted by range" or "clutter last".
    if (enable_noise) std::shuffle(dets.begin(), dets.end(), rng);
    return dets;
}

bool load_rig_preset(const std::filesystem::path& preset_path, RigPreset& out, std::string* error,
                     const std::string& mount_variant) {
    std::ifstream in(preset_path);
    if (!in.is_open()) {
        if (error) *error = "Cannot open preset file: " + preset_path.string();
        return false;
    }
    nlohmann::json root;
    try {
        in >> root;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Preset JSON error: ") + e.what();
        return false;
    }

    out = RigPreset{};
    out.preset_id = root.value("preset_id", preset_path.stem().string());
    out.car_id = root.value("car_id", "*");
    out.vehicle_class = root.value("vehicle_class", "generic_fs");

    if (root.contains("vehicle") && root["vehicle"].is_object()) {
        const auto& v = root["vehicle"];
        out.vehicle.wheelbase_m = v.value("wheelbase_m", out.vehicle.wheelbase_m);
        out.vehicle.track_front_m = v.value("track_front_m", out.vehicle.track_front_m);
        out.vehicle.track_rear_m = v.value("track_rear_m", out.vehicle.track_rear_m);
        out.vehicle.cg_location = v.value("cg_location", out.vehicle.cg_location);
        out.vehicle.mass_kg = v.value("mass_kg", out.vehicle.mass_kg);
        out.vehicle.steer_lock_deg = v.value("steer_lock_deg", out.vehicle.steer_lock_deg);
        out.vehicle.steer_ratio = v.value("steer_ratio", out.vehicle.steer_ratio);
        out.vehicle.max_wheel_steer_deg = v.value("max_wheel_steer_deg", out.vehicle.max_wheel_steer_deg);
        out.vehicle.tyre_radius_m = v.value("tyre_radius_m", out.vehicle.tyre_radius_m);
        out.vehicle.gear_count = v.value("gear_count", out.vehicle.gear_count);
        out.vehicle.auto_shift = v.value("auto_shift", out.vehicle.auto_shift);
        out.vehicle.shift_up_rpm = v.value("shift_up_rpm", out.vehicle.shift_up_rpm);
        out.vehicle.shift_down_rpm = v.value("shift_down_rpm", out.vehicle.shift_down_rpm);
    }

    if (root.contains("sensors") && root["sensors"].is_object()) {
        const auto& s = root["sensors"];
        out.show_mounts_3d = s.value("show_mounts_3d", true);

        // Mount variant: per-name overrides merged into the camera / lidar entries before they are parsed.
        nlohmann::json variant = nlohmann::json::object();
        if (s.contains("mount_variants") && s["mount_variants"].is_object()) {
            for (const auto& [name, v] : s["mount_variants"].items()) out.mount_variants.push_back(name);
            if (!mount_variant.empty()) {
                if (s["mount_variants"].contains(mount_variant) && s["mount_variants"][mount_variant].is_object()) {
                    variant = s["mount_variants"][mount_variant];
                    out.mount_variant = mount_variant;
                } else if (error) {
                    *error = "mount variant '" + mount_variant + "' not in preset; base rig kept";
                }
            }
        } else if (!mount_variant.empty() && error) {
            *error = "preset has no mount_variants; base rig kept";
        }
        auto merged = [&](const nlohmann::json& item, const char* section) {
            nlohmann::json j = item;
            const std::string name = item.value("name", "");
            if (variant.contains(section) && variant[section].is_object() && variant[section].contains(name)) {
                j.merge_patch(variant[section][name]);
            }
            return j;
        };
        // The base entries of a section, then the variant's entries whose name the base lacks (a variant may add
        // a sensor, e.g. the extra depth cameras of a rotating LiDAR; the key is the name).
        auto entries = [&](const char* section) {
            std::vector<nlohmann::json> items;
            std::vector<std::string> names;
            if (s.contains(section) && s[section].is_array()) {
                for (const auto& j0 : s[section]) {
                    items.push_back(merged(j0, section));
                    names.push_back(j0.value("name", ""));
                }
            }
            if (variant.contains(section) && variant[section].is_object()) {
                for (const auto& [name, v] : variant[section].items()) {
                    if (std::find(names.begin(), names.end(), name) != names.end() || !v.is_object()) continue;
                    nlohmann::json j = v;
                    j["name"] = name;
                    items.push_back(j);
                }
            }
            return items;
        };

        if (s.contains("imu") && s["imu"].is_object()) {
            const auto& j = s["imu"];
            out.imu.frame_id = j.value("frame_id", out.imu.frame_id);
            out.imu.mount_pos_base_m = parse_vec3(j, "mount_pos_base_m", out.imu.mount_pos_base_m);
            out.imu.mount_rpy_deg = parse_vec3(j, "mount_rpy_deg", out.imu.mount_rpy_deg);
            out.imu.include_gravity = j.value("include_gravity", out.imu.include_gravity);
            out.imu.accel_noise_std_mps2 = j.value("accel_noise_std_mps2", out.imu.accel_noise_std_mps2);
            out.imu.gyro_noise_std_radps = j.value("gyro_noise_std_radps", out.imu.gyro_noise_std_radps);
        }

        if (s.contains("gnss") && s["gnss"].is_object()) {
            const auto& j = s["gnss"];
            out.gnss.frame_id = j.value("frame_id", out.gnss.frame_id);
            out.gnss.mount_pos_base_m = parse_vec3(j, "mount_pos_base_m", out.gnss.mount_pos_base_m);
            out.gnss.rate_hz = j.value("rate_hz", out.gnss.rate_hz);
            out.gnss.rtk_sigma_xy_m = j.value("rtk_sigma_xy_m", out.gnss.rtk_sigma_xy_m);
            out.gnss.rtk_sigma_z_m = j.value("rtk_sigma_z_m", out.gnss.rtk_sigma_z_m);
            out.gnss.reference_lla = parse_vec3(j, "reference_lla", out.gnss.reference_lla);
        }

        {
            for (const auto& j : entries("cameras")) {
                CameraMountConfig c{};
                c.name = j.value("name", c.name);
                c.frame_id = j.value("frame_id", c.name + "_optical_frame");
                c.enabled = j.value("enabled", true);
                c.width = j.value("width", c.width);
                c.height = j.value("height", c.height);
                c.fov_deg = j.value("fov_deg", c.fov_deg);
                c.near_m = j.value("near_m", c.near_m);
                c.far_m = j.value("far_m", c.far_m);
                c.target_hz = j.value("target_hz", c.target_hz);
                c.preview_hz = j.value("preview_hz", c.preview_hz);
                c.mount_pos_base_m = parse_vec3(j, "mount_pos_base_m", c.mount_pos_base_m);
                c.mount_rpy_deg = parse_vec3(j, "mount_rpy_deg", c.mount_rpy_deg);
                out.cameras.push_back(c);
            }
        }

        {
            for (const auto& j : entries("lidars")) {
                LidarMountConfig l{};
                l.name = j.value("name", l.name);
                l.frame_id = j.value("frame_id", l.frame_id);
                l.source_camera = j.value("source_camera", l.source_camera);
                l.enabled = j.value("enabled", true);
                l.rings = j.value("rings", l.rings);
                l.min_elev_deg = j.value("min_elev_deg", l.min_elev_deg);
                l.max_elev_deg = j.value("max_elev_deg", l.max_elev_deg);
                l.horiz_fov_deg = j.value("horiz_fov_deg", l.horiz_fov_deg);
                l.horiz_samples = j.value("horiz_samples", l.horiz_samples);
                l.min_range_m = j.value("min_range_m", l.min_range_m);
                l.max_range_m = j.value("max_range_m", l.max_range_m);
                l.preview_stride = j.value("preview_stride", l.preview_stride);
                l.scan_period_s = j.value("scan_period_s", l.scan_period_s);
                l.self_mask = j.value("self_mask", l.self_mask);
                l.self_mask_min_base_m = parse_vec3(j, "self_mask_min_base_m", l.self_mask_min_base_m);
                l.self_mask_max_base_m = parse_vec3(j, "self_mask_max_base_m", l.self_mask_max_base_m);
                l.columns_per_rev = j.value("columns_per_rev", l.columns_per_rev);
                if (j.contains("source_cameras") && j["source_cameras"].is_array()) {
                    for (const auto& c : j["source_cameras"]) l.source_cameras.push_back(c.get<std::string>());
                }
                l.az_min_deg = j.value("az_min_deg", l.az_min_deg);
                l.az_max_deg = j.value("az_max_deg", l.az_max_deg);
                l.has_mount = j.contains("mount_pos_base_m");
                l.mount_pos_base_m = parse_vec3(j, "mount_pos_base_m", l.mount_pos_base_m);
                l.mount_rpy_deg = parse_vec3(j, "mount_rpy_deg", l.mount_rpy_deg);
                out.lidars.push_back(l);
            }
        }

        if (s.contains("cone_detector") && s["cone_detector"].is_object()) {
            const auto& j = s["cone_detector"];
            out.cone_detector.enabled = j.value("enabled", true);
            out.cone_detector.frame_id = j.value("frame_id", out.cone_detector.frame_id);
            out.cone_detector.mount_pos_base_m = parse_vec3(j, "mount_pos_base_m", out.cone_detector.mount_pos_base_m);
            out.cone_detector.rate_hz = j.value("rate_hz", out.cone_detector.rate_hz);
            out.cone_detector.max_range_m = j.value("max_range_m", out.cone_detector.max_range_m);
            out.cone_detector.min_range_m = j.value("min_range_m", out.cone_detector.min_range_m);
            out.cone_detector.hfov_deg = j.value("hfov_deg", out.cone_detector.hfov_deg);
            auto& cd = out.cone_detector;
            cd.range_noise_pct = j.value("range_noise_pct", cd.range_noise_pct);
            cd.range_noise_quad_per_m = j.value("range_noise_quad_per_m", cd.range_noise_quad_per_m);
            cd.min_range_sigma_m = j.value("min_range_sigma_m", cd.min_range_sigma_m);
            cd.bearing_noise_deg = j.value("bearing_noise_deg", cd.bearing_noise_deg);
            cd.detect_prob_near = j.value("detect_prob_near", cd.detect_prob_near);
            cd.range_50pct_m = j.value("range_50pct_m", cd.range_50pct_m);
            cd.falloff_width_m = j.value("falloff_width_m", cd.falloff_width_m);
            cd.dropout_prob = j.value("dropout_prob", cd.dropout_prob);
            cd.color_accuracy = j.value("color_accuracy", cd.color_accuracy);
            cd.color_accuracy_at_max_range = j.value("color_accuracy_at_max_range", cd.color_accuracy_at_max_range);
            cd.color_swap_share = j.value("color_swap_share", cd.color_swap_share);
            cd.occlusion = j.value("occlusion", cd.occlusion);
            cd.cone_base_radius_m = j.value("cone_base_radius_m", cd.cone_base_radius_m);
            cd.cone_height_m = j.value("cone_height_m", cd.cone_height_m);
            cd.min_visible_fraction = j.value("min_visible_fraction", cd.min_visible_fraction);
            cd.false_positives_per_scan = j.value("false_positives_per_scan", cd.false_positives_per_scan);
            cd.latency_s = j.value("latency_s", cd.latency_s);
            cd.extrinsic_yaw_bias_deg = j.value("extrinsic_yaw_bias_deg", cd.extrinsic_yaw_bias_deg);
            cd.extrinsic_pos_bias_m = parse_vec3(j, "extrinsic_pos_bias_m", cd.extrinsic_pos_bias_m);
            cd.expose_gt_ids = j.value("expose_gt_ids", cd.expose_gt_ids);
        }
    }
    return true;
}

SensorSynthesizer::SensorSynthesizer(const RigPreset& preset, bool enable_noise, uint64_t seed)
    : preset_(preset), enable_noise_(enable_noise), rng_(seed) {
    imu_basis_in_base_ = basis_from_rpy_deg(
        preset_.imu.mount_rpy_deg.x,
        preset_.imu.mount_rpy_deg.y,
        preset_.imu.mount_rpy_deg.z);
    projection_.lat0 = preset_.gnss.reference_lla.x;
    projection_.lng0 = preset_.gnss.reference_lla.y;
    projection_.alt0 = preset_.gnss.reference_lla.z;
    projection_.mlat = 110540.0;
    projection_.mlng = 111320.0 * std::cos(projection_.lat0 * kDegToRad);
}

void SensorSynthesizer::set_track_projection(const GeoProjection& proj) {
    projection_ = proj;
}

void SensorSynthesizer::reset() {
    initialized_ = false;
    prev_sim_us_ = 0;
    next_gnss_us_ = 0;
    next_cone_us_ = 0;
    pending_cone_scans_.clear();
    prev_vel_enu_ = {};
    prev_omega_base_ = {};
    filtered_alpha_base_ = {};
    odom_x_ = 0.0;
    odom_y_ = 0.0;
    odom_yaw_ = 0.0;
}

SynthesizedFrame SensorSynthesizer::update(const ac_ipc::AcStateShm& state, const TrackMap* track) {
    SynthesizedFrame out{};
    out.stamp_us = state.paused_sim_time_us;
    out.ego_pose = build_base_link_pose(state);

    const Vec3 vel_enu = ac_to_enu(state.vel_ac);
    out.vel_base = out.ego_pose.basis.to_local(vel_enu);

    // Angular velocity in ROS FLU base_link
    const Vec3 omega_world_enu = ac_to_enu(state.angular_vel_ac);
    if (norm(omega_world_enu) > 1e-9) {
        out.omega_base = out.ego_pose.basis.to_local(omega_world_enu);
    } else {
        // Fallback from AC car-local angular velocity (X_right, Y_up, Z_fwd) -> FLU (+Z, -X, +Y)
        out.omega_base = {state.local_angular_vel[2], -state.local_angular_vel[0], state.local_angular_vel[1]};
    }

    double dt = 0.0;
    const bool paused = (state.flags & ac_ipc::kFlagPaused) != 0;
    if (initialized_ && !paused && state.paused_sim_time_us > prev_sim_us_) {
        dt = static_cast<double>(state.paused_sim_time_us - prev_sim_us_) * 1e-6;
    }

    // World linear acceleration of CG via exact velocity differentiation when dt is valid
    Vec3 accel_world_enu{};
    if (dt >= 0.0005 && dt <= 0.25) {
        accel_world_enu = (vel_enu - prev_vel_enu_) / dt;
        const Vec3 raw_alpha = (out.omega_base - prev_omega_base_) / dt;
        // Mild low-pass on numerical angular acceleration to suppress jitter
        const double a_lpf = std::clamp(dt / (0.02 + dt), 0.0, 1.0);
        filtered_alpha_base_ = filtered_alpha_base_ * (1.0 - a_lpf) + raw_alpha * a_lpf;
    } else {
        // Initial frame fallback from AC G-forces
        const Vec3 a_local_fallback{
            state.accel_g[2] * kGravity,
            -state.accel_g[0] * kGravity,
            state.accel_g[1] * kGravity,
        };
        accel_world_enu = out.ego_pose.basis.to_world(a_local_fallback);
        filtered_alpha_base_ = {};
    }
    out.accel_base = out.ego_pose.basis.to_local(accel_world_enu);

    // Specific force at CG in base_link FLU: a_specific = R^T * (a_world + [0, 0, +g])
    const Vec3 specific_world = preset_.imu.include_gravity
        ? (accel_world_enu + Vec3{0.0, 0.0, kGravity})
        : accel_world_enu;
    const Vec3 specific_cg_base = out.ego_pose.basis.to_local(specific_world);

    // Rigid-body lever-arm transport from CG to arbitrary imu_mount_pos_base_m
    const Vec3 cg_in_base{preset_.vehicle.wheelbase_m * (1.0 - preset_.vehicle.cg_location), 0.0, state.cg_height_m > 0.05f ? state.cg_height_m : 0.28};
    const Vec3 r_imu = preset_.imu.mount_pos_base_m - cg_in_base;
    const Vec3 a_imu_base = specific_cg_base
        + cross(filtered_alpha_base_, r_imu)
        + cross(out.omega_base, cross(out.omega_base, r_imu));

    // Rotate from base_link into imu_link frame
    out.imu.linear_accel_mps2 = imu_basis_in_base_.to_local(a_imu_base);
    out.imu.angular_vel_radps = imu_basis_in_base_.to_local(out.omega_base);
    out.imu.orientation = quat_multiply(
        out.ego_pose.quat,
        quat_from_basis(imu_basis_in_base_));

    if (enable_noise_) {
        std::normal_distribution<double> n_acc(0.0, preset_.imu.accel_noise_std_mps2);
        std::normal_distribution<double> n_gyr(0.0, preset_.imu.gyro_noise_std_radps);
        out.imu.linear_accel_mps2.x += n_acc(rng_);
        out.imu.linear_accel_mps2.y += n_acc(rng_);
        out.imu.linear_accel_mps2.z += n_acc(rng_);
        out.imu.angular_vel_radps.x += n_gyr(rng_);
        out.imu.angular_vel_radps.y += n_gyr(rng_);
        out.imu.angular_vel_radps.z += n_gyr(rng_);
    }

    // Wheel steering angles and wheel odometry integration
    for (size_t i = 0; i < 4; ++i) {
        const Vec3 w_look_enu = ac_to_enu(state.wheels[i].look_ac);
        if (norm(w_look_enu) > 0.1) {
            const double lf = dot(w_look_enu, out.ego_pose.basis.fwd);
            const double ll = dot(w_look_enu, out.ego_pose.basis.left);
            out.wheel_odom.steering_angle_rad[i] = std::atan2(ll, lf);
        } else {
            out.wheel_odom.steering_angle_rad[i] = 0.0;
        }
    }
    const double r_rl = state.wheels[2].tyre_loaded_radius_m > 0.05f ? state.wheels[2].tyre_loaded_radius_m : preset_.vehicle.tyre_radius_m;
    const double r_rr = state.wheels[3].tyre_loaded_radius_m > 0.05f ? state.wheels[3].tyre_loaded_radius_m : preset_.vehicle.tyre_radius_m;
    const double v_rl = static_cast<double>(state.wheels[2].angular_speed_radps) * r_rl;
    const double v_rr = static_cast<double>(state.wheels[3].angular_speed_radps) * r_rr;
    const double vx_wheel = (std::abs(v_rl) + std::abs(v_rr) > 1e-4) ? 0.5 * (v_rl + v_rr) : out.vel_base.x;
    const double steer_front = 0.5 * (out.wheel_odom.steering_angle_rad[0] + out.wheel_odom.steering_angle_rad[1]);
    const double wb = std::max(0.5, preset_.vehicle.wheelbase_m);
    const double wz_wheel = (vx_wheel / wb) * std::tan(steer_front);

    if (dt >= 0.0005 && dt <= 0.25) {
        const double mid_yaw = odom_yaw_ + 0.5 * wz_wheel * dt;
        odom_x_ += vx_wheel * std::cos(mid_yaw) * dt;
        odom_y_ += vx_wheel * std::sin(mid_yaw) * dt;
        odom_yaw_ += wz_wheel * dt;
    }
    out.wheel_odom.x = odom_x_;
    out.wheel_odom.y = odom_y_;
    out.wheel_odom.yaw = odom_yaw_;
    out.wheel_odom.vx = vx_wheel;
    out.wheel_odom.wz = wz_wheel;

    // Rate-limited RTK GNSS at arbitrary gnss_mount_pos_base_m
    const uint64_t gnss_period_us = static_cast<uint64_t>(1e6 / std::max(1.0, preset_.gnss.rate_hz));
    if (!initialized_ || state.paused_sim_time_us >= next_gnss_us_) {
        next_gnss_us_ = state.paused_sim_time_us + gnss_period_us;
        Vec3 gnss_enu = out.ego_pose.pos + out.ego_pose.basis.to_world(preset_.gnss.mount_pos_base_m);
        const Vec3 r_gnss_from_cg = preset_.gnss.mount_pos_base_m - cg_in_base;
        const Vec3 gnss_vel_enu = vel_enu + out.ego_pose.basis.to_world(cross(out.omega_base, r_gnss_from_cg));

        if (enable_noise_) {
            std::normal_distribution<double> n_xy(0.0, preset_.gnss.rtk_sigma_xy_m);
            std::normal_distribution<double> n_z(0.0, preset_.gnss.rtk_sigma_z_m);
            gnss_enu.x += n_xy(rng_);
            gnss_enu.y += n_xy(rng_);
            gnss_enu.z += n_z(rng_);
        }
        const Vec3 lla = projection_.enu_to_wgs84(gnss_enu);
        GnssOutput g{};
        g.latitude_deg = lla.x;
        g.longitude_deg = lla.y;
        g.altitude_m = lla.z;
        g.vel_enu_mps = gnss_vel_enu;
        g.cov_e = preset_.gnss.rtk_sigma_xy_m * preset_.gnss.rtk_sigma_xy_m;
        g.cov_n = g.cov_e;
        g.cov_u = preset_.gnss.rtk_sigma_z_m * preset_.gnss.rtk_sigma_z_m;
        out.gnss = g;
    }

    // Rate-limited virtual cone detector from track cone GT; each scan is released after the
    // processing latency and keeps its capture time as stamp.
    if (preset_.cone_detector.enabled && track && !track->cones.empty()) {
        const uint64_t cone_period_us = static_cast<uint64_t>(1e6 / std::max(1.0, preset_.cone_detector.rate_hz));
        if (!initialized_ || state.paused_sim_time_us >= next_cone_us_) {
            next_cone_us_ = state.paused_sim_time_us + cone_period_us;
            ConeScan scan{};
            scan.capture_us = state.paused_sim_time_us;
            scan.cones = simulate_cone_scan(preset_.cone_detector, out.ego_pose, track->cones, enable_noise_, rng_);
            pending_cone_scans_.push_back(std::move(scan));
            constexpr size_t kMaxPendingScans = 64;
            while (pending_cone_scans_.size() > kMaxPendingScans) pending_cone_scans_.pop_front();
        }
    }
    const uint64_t cone_latency_us = static_cast<uint64_t>(std::max(0.0, preset_.cone_detector.latency_s) * 1e6);
    while (!pending_cone_scans_.empty() &&
           pending_cone_scans_.front().capture_us + cone_latency_us <= state.paused_sim_time_us) {
        out.cone_scans.push_back(std::move(pending_cone_scans_.front()));
        pending_cone_scans_.pop_front();
    }

    prev_sim_us_ = state.paused_sim_time_us;
    prev_vel_enu_ = vel_enu;
    prev_omega_base_ = out.omega_base;
    initialized_ = true;
    return out;
}

}  // namespace ac_core
