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

}  // namespace

bool load_rig_preset(const std::filesystem::path& preset_path, RigPreset& out, std::string* error) {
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

        if (s.contains("cameras") && s["cameras"].is_array()) {
            for (const auto& j : s["cameras"]) {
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

        if (s.contains("lidars") && s["lidars"].is_array()) {
            for (const auto& j : s["lidars"]) {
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
            out.cone_detector.range_noise_pct = j.value("range_noise_pct", out.cone_detector.range_noise_pct);
            out.cone_detector.bearing_noise_deg = j.value("bearing_noise_deg", out.cone_detector.bearing_noise_deg);
            out.cone_detector.color_accuracy = j.value("color_accuracy", out.cone_detector.color_accuracy);
            out.cone_detector.dropout_prob = j.value("dropout_prob", out.cone_detector.dropout_prob);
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

    // Rate-limited virtual cone detector from track cone GT
    if (preset_.cone_detector.enabled && track && !track->cones.empty()) {
        const uint64_t cone_period_us = static_cast<uint64_t>(1e6 / std::max(1.0, preset_.cone_detector.rate_hz));
        if (!initialized_ || state.paused_sim_time_us >= next_cone_us_) {
            next_cone_us_ = state.paused_sim_time_us + cone_period_us;
            std::vector<DetectedCone> dets;
            const double half_fov_rad = 0.5 * preset_.cone_detector.hfov_deg * kDegToRad;
            const Vec3 sensor_pos_enu = out.ego_pose.pos + out.ego_pose.basis.to_world(preset_.cone_detector.mount_pos_base_m);
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            for (const auto& cone : track->cones) {
                const Vec3 rel_enu = cone.pos_enu - sensor_pos_enu;
                const Vec3 rel_sensor = out.ego_pose.basis.to_local(rel_enu);
                const double range = std::hypot(rel_sensor.x, rel_sensor.y);
                if (range < preset_.cone_detector.min_range_m || range > preset_.cone_detector.max_range_m) {
                    continue;
                }
                const double bearing = std::atan2(rel_sensor.y, rel_sensor.x);
                if (std::abs(bearing) > half_fov_rad) {
                    continue;
                }
                if (enable_noise_ && u01(rng_) < preset_.cone_detector.dropout_prob) {
                    continue;
                }

                double meas_range = range;
                double meas_bearing = bearing;
                const double sigma_r = std::max(0.02, range * preset_.cone_detector.range_noise_pct);
                const double sigma_b = preset_.cone_detector.bearing_noise_deg * kDegToRad;
                if (enable_noise_) {
                    std::normal_distribution<double> nr(0.0, sigma_r);
                    std::normal_distribution<double> nb(0.0, sigma_b);
                    meas_range = std::max(0.1, range + nr(rng_));
                    meas_bearing = bearing + nb(rng_);
                }

                DetectedCone dc{};
                dc.id = cone.id;
                dc.color = cone.color;
                dc.confidence = static_cast<float>(std::clamp(1.0 - 0.3 * (range / preset_.cone_detector.max_range_m), 0.3, 0.99));
                if (enable_noise_ && u01(rng_) > preset_.cone_detector.color_accuracy) {
                    dc.color = ConeColor::Unknown;
                    dc.confidence *= 0.5f;
                }
                const Vec3 pos_in_sensor{
                    meas_range * std::cos(meas_bearing),
                    meas_range * std::sin(meas_bearing),
                    rel_sensor.z,
                };
                dc.pos_base = preset_.cone_detector.mount_pos_base_m + pos_in_sensor;

                // Approximate XY covariance in base_link
                const double cb = std::cos(meas_bearing), sb = std::sin(meas_bearing);
                const double vr = sigma_r * sigma_r;
                const double vt = (meas_range * sigma_b) * (meas_range * sigma_b);
                dc.cov_xy = {
                    vr * cb * cb + vt * sb * sb,
                    (vr - vt) * cb * sb,
                    (vr - vt) * cb * sb,
                    vr * sb * sb + vt * cb * cb,
                };
                dets.push_back(dc);
            }
            out.detected_cones = std::move(dets);
        }
    }

    prev_sim_us_ = state.paused_sim_time_us;
    prev_vel_enu_ = vel_enu;
    prev_omega_base_ = out.omega_base;
    initialized_ = true;
    return out;
}

}  // namespace ac_core
