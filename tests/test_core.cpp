#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "depth_lidar.hpp"
#include "path_follower.hpp"
#include "sensor_synthesizer.hpp"
#include "track_loader.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(x) check((x), #x, __LINE__)
#define CHECK_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __LINE__)

void test_coord_frames_and_track() {
    // Verified against FSK-2026-Endurance.json pt[0] and fast_lane.ai pt[0]
    const ac_core::Vec3 enu{-33.2068, -27.6011, 0.4265};
    const ac_core::Vec3 ac = ac_core::enu_to_ac(enu);
    CHECK_NEAR(ac.x, -33.2068, 1e-6);
    CHECK_NEAR(ac.y, 0.4265, 1e-6);
    CHECK_NEAR(ac.z, 27.6011, 1e-6);
    const ac_core::Vec3 back = ac_core::ac_to_enu(ac);
    CHECK_NEAR(back.x, enu.x, 1e-6);
    CHECK_NEAR(back.y, enu.y, 1e-6);
    CHECK_NEAR(back.z, enu.z, 1e-6);

    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::TrackMap endur{};
    std::string err;
    CHECK(ac_core::find_and_load_track_map(root / "tracks", "FSK-2026-Endurance", endur, &err));
    CHECK(endur.closed);
    CHECK(endur.cones.size() == 373);
    CHECK(endur.centerline.size() == 872);

    // Round-trip WGS84 <-> ENU at track start
    const auto lla = endur.projection.enu_to_wgs84(endur.centerline[0].pos_enu);
    CHECK_NEAR(lla.x, 35.2919102, 1e-5);
    CHECK_NEAR(lla.y, 126.5741477, 1e-5);
}

void test_sensor_synthesizer_lever_arm_and_gnss() {
    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::RigPreset preset{};
    std::string err;
    CHECK(ac_core::load_rig_preset(root / "bridge" / "presets" / "fsk_e_m17c.json", preset, &err));

    // Place IMU 1.0 m ahead of CG so centripetal acceleration under wz = 1.0 rad/s is -1.0 m/s^2 in X
    const double cg_x = preset.vehicle.wheelbase_m * (1.0 - preset.vehicle.cg_location);
    preset.imu.mount_pos_base_m = {cg_x + 1.0, 0.0, 0.28};
    preset.imu.mount_rpy_deg = {0.0, 0.0, 0.0};

    ac_core::SensorSynthesizer synth(preset, false, 1);

    ac_ipc::AcStateShm st{};
    st.magic = ac_ipc::kMagicState;
    st.abi_version = ac_ipc::kAbiVersion;
    st.paused_sim_time_us = 1000000;
    // Car facing East (+X_enu = +X_ac), level (+Z_enu = +Y_ac), rotating at wz = +1.0 rad/s
    st.look_ac[0] = 1.0; st.look_ac[1] = 0.0; st.look_ac[2] = 0.0;
    st.up_ac[0] = 0.0; st.up_ac[1] = 1.0; st.up_ac[2] = 0.0;
    st.angular_vel_ac[0] = 0.0; st.angular_vel_ac[1] = 1.0; st.angular_vel_ac[2] = 0.0;
    st.cg_height_m = 0.28f;

    const auto f1 = synth.update(st, nullptr);
    st.paused_sim_time_us = 1010000;
    const auto f2 = synth.update(st, nullptr);

    // Stationary CG + lever arm r=[+1,0,0] + omega=[0,0,+1] -> omega x (omega x r) = [-1, 0, 0]
    CHECK_NEAR(f2.imu.angular_vel_radps.z, 1.0, 1e-4);
    CHECK_NEAR(f2.imu.linear_accel_mps2.x, -1.0, 1e-3);
    CHECK_NEAR(f2.imu.linear_accel_mps2.y, 0.0, 1e-3);
    CHECK_NEAR(f2.imu.linear_accel_mps2.z, ac_core::kGravity, 1e-3);
    CHECK(f1.gnss.has_value());
    CHECK_NEAR(f1.gnss->latitude_deg, 35.2921599, 1e-4);
}

void test_depth_lidar_unprojection() {
    const uint32_t w = 320, h = 180;
    std::vector<float> depth(w * h, 10.0f);  // Flat vertical wall 10 m ahead along camera optical Z
    ac_core::LidarMountConfig lcfg{};
    lcfg.rings = 8;
    lcfg.min_elev_deg = -10.0;
    lcfg.max_elev_deg = 10.0;
    lcfg.horiz_fov_deg = 90.0;
    lcfg.horiz_samples = 64;
    lcfg.min_range_m = 0.5;
    lcfg.max_range_m = 50.0;

    const auto pts = ac_core::sample_lidar_from_depth(depth.data(), w, h, 70.0, lcfg, 1);
    CHECK(pts.size() > 100);
    for (const auto& pt : pts) {
        CHECK_NEAR(pt.x, 10.0f, 0.05f);
        CHECK(pt.range >= 9.95f);
    }
}

void test_path_follower_closed_loop_skidpad() {
    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::TrackMap track{};
    CHECK(ac_core::find_and_load_track_map(root / "tracks", "FSK-2026-Endurance", track));

    std::vector<ac_core::Vec3> pts;
    pts.reserve(track.centerline.size());
    for (const auto& cp : track.centerline) pts.push_back(cp.pos_enu);

    ac_core::PathFollowerConfig cfg{};
    cfg.max_speed_mps = 10.0;
    cfg.max_lat_accel_mps2 = 8.0;
    ac_core::PathFollower follower(cfg);
    follower.set_path(pts, track.closed);

    double x = pts[0].x, y = pts[0].y;
    double yaw = std::atan2(pts[1].y - pts[0].y, pts[1].x - pts[0].x);
    double v = 0.0;
    const double dt = 0.02;
    double max_cte = 0.0;
    double dist_traveled = 0.0;

    for (int step = 0; step < 500; ++step) {
        const auto u = follower.compute(x, y, yaw, v, dt, 1, 5000.0);
        max_cte = std::max(max_cte, std::abs(u.cross_track_error_m));
        const double delta = u.steer_norm * cfg.max_wheel_steer_rad;
        const double a = 7.0 * u.throttle - 10.0 * u.brake;
        v = std::max(0.0, v + a * dt);
        const double wz = (v / cfg.wheelbase_m) * std::tan(delta);
        x += v * std::cos(yaw) * dt;
        y += v * std::sin(yaw) * dt;
        yaw += wz * dt;
        dist_traveled += v * dt;
    }

    CHECK(dist_traveled > 50.0);
    CHECK(max_cte < 0.8);
}

}  // namespace

int main() {
    test_coord_frames_and_track();
    test_sensor_synthesizer_lever_arm_and_gnss();
    test_depth_lidar_unprojection();
    test_path_follower_closed_loop_skidpad();
    if (g_failures == 0) {
        std::cout << "[PASS] All portable C++ core tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertions failed.\n";
    return 1;
}
