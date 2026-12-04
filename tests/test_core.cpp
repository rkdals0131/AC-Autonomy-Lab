#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "depth_frame_tag.hpp"
#include "depth_lidar.hpp"
#include "path_follower.hpp"
#include "producer_clock.hpp"
#include "sensor_synthesizer.hpp"
#include "sim_cmd_shm.hpp"
#include "sim_command_util.hpp"
#include "track_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

// FSK track data is not redistributed with the repo (see tracks/README.md); tests that need it skip.
bool have_track(const std::filesystem::path& root, const char* track_id, const char* test_name) {
    if (std::filesystem::exists(root / "tracks" / (std::string(track_id) + ".json"))) return true;
    std::cout << "[SKIP] " << test_name << ": tracks/" << track_id << ".json not installed\n";
    return false;
}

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
    if (!have_track(root, "FSK-2026-Endurance", "test_coord_frames_and_track (track part)")) return;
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

void test_cone_detector_realism() {
    using ac_core::ConeColor;
    using ac_core::DetectedCone;
    using ac_core::TrackCone;

    ac_core::ConeDetectorConfig base_cfg{};
    base_cfg.mount_pos_base_m = {0.48, 0.0, 1.02};
    base_cfg.max_range_m = 25.0;
    base_cfg.min_range_m = 0.8;
    base_cfg.hfov_deg = 110.0;
    const ac_core::Pose3D ego{};  // base_link at the world origin, facing +x
    std::mt19937_64 rng(7);

    auto cone_at = [](const ac_core::ConeDetectorConfig& cfg, uint32_t id, double range, double y = 0.0) {
        TrackCone c{};
        c.id = id;
        c.color = ConeColor::Blue;
        c.pos_enu = {cfg.mount_pos_base_m.x + range, y, 0.0};
        return c;
    };
    auto find = [](const std::vector<DetectedCone>& dets, uint32_t gt_id) -> const DetectedCone* {
        for (const auto& d : dets) {
            if (d.gt_id == gt_id) return &d;
        }
        return nullptr;
    };

    // Occlusion (deterministic, no noise)
    {
        auto cfg = base_cfg;
        cfg.occlusion = true;
        // From 1.02 m a cone 3 m behind another is seen over it ...
        auto d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0), cone_at(cfg, 2, 8.0)}, false, rng);
        CHECK(find(d, 1) != nullptr);
        CHECK(find(d, 2) != nullptr);
        // ... one 0.5 m behind it is hidden ...
        d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0), cone_at(cfg, 3, 5.5)}, false, rng);
        CHECK(find(d, 1) != nullptr);
        CHECK(find(d, 3) == nullptr);
        // ... unless it is laterally clear of the silhouette
        d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0), cone_at(cfg, 4, 5.5, 1.0)}, false, rng);
        CHECK(find(d, 4) != nullptr);
        // A sensor below the cone tip (0.3 m < 0.325 m) loses the cone behind entirely
        auto low = cfg;
        low.mount_pos_base_m = {0.48, 0.0, 0.3};
        d = ac_core::simulate_cone_scan(low, ego, {cone_at(low, 1, 5.0), cone_at(low, 2, 8.0)}, false, rng);
        CHECK(find(d, 2) == nullptr);

        // No GT identity leaks into the reported id; truth carries it
        d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0)}, false, rng);
        CHECK(d.size() == 1);
        if (!d.empty()) {
            CHECK(d[0].id == 0u);
            CHECK(d[0].gt_id == 1u);
            CHECK_NEAR(d[0].pos_base.x, 5.48, 1e-9);
            CHECK_NEAR(d[0].pos_base.z, 0.0, 1e-9);
            CHECK_NEAR(d[0].gt_pos_base.x, 5.48, 1e-9);
        }
        cfg.expose_gt_ids = true;
        d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0)}, false, rng);
        CHECK(!d.empty() && d[0].id == 1u);
    }

    // Extrinsic yaw bias: sensor really turned +1 deg, so a cone dead ahead is reported 1 deg right
    {
        auto cfg = base_cfg;
        cfg.extrinsic_yaw_bias_deg = 1.0;
        const auto d = ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 10.0)}, false, rng);
        CHECK(d.size() == 1);
        if (!d.empty()) {
            CHECK_NEAR(d[0].pos_base.y, 10.0 * std::sin(-1.0 * ac_core::kDegToRad), 1e-3);
            CHECK_NEAR(d[0].gt_pos_base.y, 0.0, 1e-9);
        }
    }

    constexpr int kScans = 4000;
    // Detection probability falls to ~50% (x detect_prob_near) at range_50pct_m
    {
        auto cfg = base_cfg;
        cfg.detect_prob_near = 0.97;
        cfg.range_50pct_m = 18.0;
        cfg.falloff_width_m = 2.5;
        cfg.dropout_prob = 0.0;
        int hits = 0;
        for (int i = 0; i < kScans; ++i) {
            hits += find(ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 18.0)}, true, rng), 1) ? 1 : 0;
        }
        CHECK_NEAR(static_cast<double>(hits) / kScans, 0.485, 0.04);
    }
    // Clutter: Poisson mean per scan, all inside the FOV sector and marked as false positives
    {
        auto cfg = base_cfg;
        cfg.false_positives_per_scan = 0.3;
        int fps = 0;
        bool all_in_fov = true;
        for (int i = 0; i < kScans; ++i) {
            for (const auto& d : ac_core::simulate_cone_scan(cfg, ego, {}, true, rng)) {
                ++fps;
                const double dx = d.pos_base.x - cfg.mount_pos_base_m.x;
                const double dy = d.pos_base.y - cfg.mount_pos_base_m.y;
                const double r = std::hypot(dx, dy);
                all_in_fov = all_in_fov && d.gt_id == 0 && r >= cfg.min_range_m - 1e-9 && r <= cfg.max_range_m + 1e-9 &&
                             std::abs(std::atan2(dy, dx)) <= 0.5 * cfg.hfov_deg * ac_core::kDegToRad + 1e-9;
            }
        }
        CHECK_NEAR(static_cast<double>(fps) / kScans, 0.3, 0.03);
        CHECK(all_in_fov);
    }
    // Colour errors: with swap share 1 they become blue<->yellow swaps, never Unknown
    {
        auto cfg = base_cfg;
        cfg.dropout_prob = 0.0;
        cfg.color_accuracy = 0.5;
        cfg.color_swap_share = 1.0;
        int yellow = 0, unknown = 0, total = 0;
        for (int i = 0; i < kScans; ++i) {
            for (const auto& d : ac_core::simulate_cone_scan(cfg, ego, {cone_at(cfg, 1, 5.0)}, true, rng)) {
                ++total;
                yellow += d.color == ConeColor::Yellow ? 1 : 0;
                unknown += d.color == ConeColor::Unknown ? 1 : 0;
            }
        }
        CHECK(total == kScans);
        CHECK_NEAR(static_cast<double>(yellow) / std::max(1, total), 0.5, 0.04);
        CHECK(unknown == 0);
    }
}

void test_cone_detector_latency() {
    ac_core::RigPreset preset{};
    preset.cone_detector.rate_hz = 20.0;
    preset.cone_detector.latency_s = 0.05;
    ac_core::SensorSynthesizer synth(preset, false, 3);

    ac_core::TrackMap track{};
    ac_core::TrackCone cone{};
    cone.id = 9;
    cone.color = ac_core::ConeColor::Yellow;
    cone.pos_enu = {10.0, 0.0, 0.0};
    track.cones.push_back(cone);

    ac_ipc::AcStateShm st{};
    st.magic = ac_ipc::kMagicState;
    st.abi_version = ac_ipc::kAbiVersion;
    st.look_ac[0] = 1.0;  // facing East
    st.up_ac[1] = 1.0;
    st.cg_height_m = 0.28f;

    st.paused_sim_time_us = 1000000;  // scan captured here ...
    CHECK(synth.update(st, &track).cone_scans.empty());
    st.paused_sim_time_us = 1020000;  // ... still inside the 50 ms latency ...
    CHECK(synth.update(st, &track).cone_scans.empty());
    st.paused_sim_time_us = 1060000;  // ... released, stamped with its capture time
    const auto f = synth.update(st, &track);
    CHECK(f.cone_scans.size() == 1);
    if (!f.cone_scans.empty()) {
        CHECK(f.cone_scans[0].capture_us == 1000000u);
        CHECK(f.cone_scans[0].cones.size() == 1);
        CHECK(!f.cone_scans[0].cones.empty() && f.cone_scans[0].cones[0].gt_id == 9u);
    }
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

// Flat ground seen by a camera 1 m above it (optical depth per pixel), for the sweep / mask tests.
std::vector<float> ground_depth(uint32_t w, uint32_t h, double vfov_deg, double cam_h) {
    std::vector<float> d(static_cast<size_t>(w) * h, 0.0f);
    const double f = 0.5 * h / std::tan(0.5 * vfov_deg * ac_core::kDegToRad);
    for (uint32_t v = 0; v < h; ++v) {
        const double dy = (v + 0.5 - 0.5 * h) / f;  // optical y (down) per unit z
        if (dy <= 1e-3) continue;
        for (uint32_t u = 0; u < w; ++u) d[static_cast<size_t>(v) * w + u] = static_cast<float>(cam_h / dy);
    }
    return d;
}

void test_depth_lidar_sweep_time_and_distortion() {
    const uint32_t w = 640, h = 360;
    std::vector<float> depth(w * h, 10.0f);  // wall 10 m ahead
    ac_core::LidarMountConfig cfg{};
    cfg.rings = 4;
    cfg.min_elev_deg = -5.0;
    cfg.max_elev_deg = 5.0;
    cfg.horiz_fov_deg = 90.0;
    cfg.horiz_samples = 91;
    cfg.scan_period_s = 0.1;

    // Instantaneous scan: all times 0 (old behaviour)
    ac_core::LidarMountConfig cfg0 = cfg;
    cfg0.scan_period_s = 0.0;
    for (const auto& p : ac_core::sample_lidar_from_depth(depth.data(), w, h, 70.0, cfg0, 1)) CHECK(p.time == 0.0f);

    // Sweep without twist: time grows from the left edge (y > 0) to the right edge, span = 90/360 * period
    const auto pts = ac_core::sample_lidar_from_depth(depth.data(), w, h, 70.0, cfg, 1);
    float tmin = 1e9f, tmax = -1e9f;
    for (const auto& p : pts) {
        tmin = std::min(tmin, p.time);
        tmax = std::max(tmax, p.time);
        CHECK_NEAR(p.x, 10.0f, 0.05f);  // no twist: no distortion
        if (p.y > 9.0f) CHECK(p.time < 0.002f);
        if (p.y < -9.0f) CHECK(p.time > 0.023f);
    }
    CHECK_NEAR(tmin, 0.0f, 1e-4f);
    CHECK_NEAR(tmax, 0.025f, 1e-3f);

    // Driving forward at 20 m/s: a point measured t later is 20 t closer; the deskew (p + v t) restores the wall
    const auto ctx = ac_core::make_sweep_context({1.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, {20.0, 0.0, 0.0},
                                                 {1.0, 0.0, 1.0}, {0.0, 0.0, 0.0});
    const auto mv = ac_core::sample_lidar_from_depth(depth.data(), w, h, 70.0, cfg, 1, &ctx);
    CHECK(mv.size() == pts.size());
    for (const auto& p : mv) {
        CHECK_NEAR(p.x, 10.0f - 20.0f * p.time, 0.06f);
        CHECK_NEAR(p.x + 20.0f * p.time, 10.0f, 0.06f);
    }

    // Yaw rate: the sensor twist includes w x r of the mount lever arm
    const auto ctx_w = ac_core::make_sweep_context({2.0, 0.0, 0.3}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                   {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0});
    CHECK_NEAR(ctx_w.v_sensor.y, 2.0, 1e-9);
    CHECK_NEAR(ctx_w.w_sensor.z, 1.0, 1e-9);
    // Pitched mount: base forward velocity seen partly along the sensor's -z
    const auto ctx_p = ac_core::make_sweep_context({0.5, 0.0, 1.1}, {0.0, 10.0, 0.0}, {10.0, 0.0, 0.0},
                                                   {0.5, 0.0, 1.1}, {0.0, 0.0, 0.0});
    CHECK_NEAR(ctx_p.v_sensor.x, 10.0 * std::cos(10.0 * ac_core::kDegToRad), 1e-6);
    CHECK_NEAR(ctx_p.v_sensor.z, 10.0 * std::sin(10.0 * ac_core::kDegToRad), 1e-6);
}

void test_depth_lidar_self_mask() {
    const uint32_t w = 640, h = 360;
    const auto depth = ground_depth(w, h, 77.0, 1.0);
    ac_core::LidarMountConfig cfg{};
    cfg.rings = 16;
    cfg.min_elev_deg = -35.0;
    cfg.max_elev_deg = -5.0;
    cfg.horiz_fov_deg = 100.0;
    cfg.horiz_samples = 200;
    cfg.min_range_m = 0.3;
    cfg.max_range_m = 50.0;
    const auto ctx = ac_core::make_sweep_context({0.5, 0.0, 1.0}, {0.0, 0.0, 0.0}, {}, {}, {}, false);
    const auto all = ac_core::sample_lidar_from_depth(depth.data(), w, h, 77.0, cfg, 1, &ctx);
    cfg.self_mask = true;
    cfg.self_mask_min_base_m = {-1.0, -1.0, -0.5};
    cfg.self_mask_max_base_m = {3.0, 1.0, 1.5};
    const auto masked = ac_core::sample_lidar_from_depth(depth.data(), w, h, 77.0, cfg, 1, &ctx);
    CHECK(masked.size() < all.size());
    size_t inside = 0;
    for (const auto& p : all) {
        const double xb = 0.5 + p.x, yb = p.y;
        if (xb > -1.0 && xb < 3.0 && yb > -1.0 && yb < 1.0) ++inside;
        CHECK_NEAR(p.z, -1.0f, 0.12f);  // ground 1 m below
    }
    CHECK(inside > 0);
    CHECK(masked.size() == all.size() - inside);
    for (const auto& p : masked) CHECK(!(0.5 + p.x < 3.0 && std::abs(p.y) < 1.0));
    // Without a context the mask cannot be applied (no mount): everything kept
    CHECK(ac_core::sample_lidar_from_depth(depth.data(), w, h, 77.0, cfg, 1).size() == all.size());
}

void test_camera_capture_stamp() {
    CHECK(ac_core::capture_stamp_us(1000000, 0) == 1000000);
    CHECK(ac_core::capture_stamp_us(1000000, 16667) == 983333);
    CHECK(ac_core::capture_stamp_us(10, 16667) == 10);  // never before the session start
    CHECK(offsetof(ac_ipc::AcCameraStreamSlot, capture_age_us) == 188);
}

void test_preset_mount_variants() {
    const std::filesystem::path root = AC_LAB_ROOT;
    const auto p = root / "bridge" / "presets" / "fsk_e_ucm2016.json";
    ac_core::RigPreset base{}, nose{}, hoop{}, bad{};
    std::string err;
    CHECK(ac_core::load_rig_preset(p, base, &err));
    CHECK(err.empty());
    CHECK(base.mount_variant.empty());
    CHECK(base.mount_variants.size() == 3);
    CHECK(ac_core::load_rig_preset(p, nose, &err, "nose_front"));
    CHECK(ac_core::load_rig_preset(p, hoop, &err, "hoop"));
    CHECK(nose.mount_variant == "nose_front");
    auto cam = [](const ac_core::RigPreset& r, const char* n) {
        for (const auto& c : r.cameras) if (c.name == n) return c;
        return ac_core::CameraMountConfig{};
    };
    // Only the named entries change; the variant keys are merged over the base entry
    CHECK(cam(nose, "C_NOSE_WIDE").mount_pos_base_m.x > cam(base, "C_NOSE_WIDE").mount_pos_base_m.x + 0.3);
    CHECK(cam(hoop, "C_NOSE_WIDE").mount_pos_base_m.z > 1.0);
    CHECK(cam(hoop, "C_NOSE_WIDE").width == cam(base, "C_NOSE_WIDE").width);
    CHECK_NEAR(cam(hoop, "C_FRONT").mount_pos_base_m.x, cam(base, "C_FRONT").mount_pos_base_m.x, 1e-12);
    CHECK(base.lidars.size() == 1 && hoop.lidars.size() == 1);
    CHECK(!base.lidars[0].self_mask && base.lidars[0].scan_period_s == 0.0);
    CHECK(hoop.lidars[0].self_mask && hoop.lidars[0].rings == 32 && hoop.lidars[0].scan_period_s > 0.0);
    CHECK(hoop.lidars[0].source_camera == base.lidars[0].source_camera);
    // Unknown variant: base rig, reported
    err.clear();
    CHECK(ac_core::load_rig_preset(p, bad, &err, "roof"));
    CHECK(!err.empty() && bad.mount_variant.empty());
    CHECK_NEAR(cam(bad, "C_NOSE_WIDE").mount_pos_base_m.x, cam(base, "C_NOSE_WIDE").mount_pos_base_m.x, 1e-12);
}

void test_path_follower_closed_loop_skidpad() {
    const std::filesystem::path root = AC_LAB_ROOT;
    if (!have_track(root, "FSK-2026-Endurance", "test_path_follower_closed_loop_skidpad")) return;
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

// Relay -> producer clock mapping used for command stamps (bridge/common/producer_clock.hpp).
void test_producer_clock_and_stamp_age() {
    constexpr uint64_t kMs = 1000000ULL;
    // Producer clock = host - 316763 s (the in-game Lua clock offset measured in lat_game2).
    const uint64_t offset = 316763ULL * 1000ULL * kMs;
    const uint64_t host0 = 400000ULL * 1000ULL * kMs;
    ac_core::ProducerClock pc;
    CHECK(!pc.valid());
    CHECK(pc.to_producer(host0) == 0);

    // 60 Hz frames read 0.3..15 ms after they were written: the estimate converges to the smallest lag.
    const double lags_ms[] = {9.0, 4.0, 15.0, 0.3, 7.5, 12.0};
    for (int i = 0; i < 60; ++i) {
        const uint64_t write_host = host0 + static_cast<uint64_t>(i) * 16667000ULL;
        const uint64_t lag = static_cast<uint64_t>(lags_ms[i % 6] * 1e6);
        pc.observe(7, write_host + lag, write_host - offset);
    }
    CHECK(pc.valid());
    CHECK(pc.offset_ns() >= static_cast<int64_t>(offset));
    CHECK(pc.offset_ns() - static_cast<int64_t>(offset) <= static_cast<int64_t>(0.3 * 1e6) + 1);

    // A command written by the host now, read by the producer 2 ms later: fresh (age ~2 ms).
    const uint64_t host_cmd = host0 + 1000 * kMs;
    const uint64_t stamp = pc.to_producer(host_cmd);
    const uint64_t producer_now = host_cmd + 2 * kMs - offset;
    const double age = ac_core::stamp_age_ms(producer_now, stamp);
    CHECK(age >= 2.0 && age <= 2.4);
    // The same stamp seen 300 ms later is older than the 200 ms lease.
    CHECK(ac_core::stamp_age_ms(producer_now + 300 * kMs, stamp) > 200.0);
    // The old bug: a host-QPC stamp compared with the producer clock looks 316763 s in the future.
    CHECK(std::isinf(ac_core::stamp_age_ms(producer_now, host_cmd)));
    // Small negative ages (estimate jitter) clamp to 0.
    CHECK(ac_core::stamp_age_ms(producer_now, producer_now + 10 * kMs) == 0.0);

    // New producer session (script reload / game restart): estimate restarts from its frames.
    const uint64_t offset2 = 5000ULL * kMs;
    pc.observe(8, host0 + 2000 * kMs + kMs, host0 + 2000 * kMs - offset2);
    CHECK(pc.offset_ns() == static_cast<int64_t>(offset2 + kMs));

    // Sliding window: a drifted offset replaces an old minimum after two 1 s buckets.
    ac_core::ProducerClock drift;
    drift.observe(1, host0 + kMs, host0);  // offset 1 ms
    for (int i = 1; i <= 200; ++i) {
        const uint64_t h = host0 + static_cast<uint64_t>(i) * 20 * kMs;  // 4 s of frames
        drift.observe(1, h + 3 * kMs, h);   // now offset 3 ms
    }
    CHECK(drift.offset_ns() == static_cast<int64_t>(3 * kMs));
}


// The sim command's velocity (Local\AC_Autonomy_SimCmdExt) as host and producer exchange it: a request flagged
// with the extension carries the body velocity of exactly its command id; a request without the flag (an old relay,
// or a teleport without vx / vy) is a standing one even while the block of an earlier command is still in the
// mapping; and the extension never moves the main request / ack layout an older app or relay reads.
void test_sim_command_velocity_extension() {
    ac_ipc::AcSimCmdShm shm{};
    ac_ipc::AcSimCmdExtShm ext_shm{};
    uint64_t req_seq = 0, ext_seq = 0;

    // TELEPORT with vx, vy: extension first, then the flagged request.
    ac_ipc::AcSimCmdExtShm ext{};
    ext.command_id = 7;
    ext.ext_flags = ac_ipc::kSimExtFlagVelocity;
    ext.velocity_base[0] = 7.88;
    ext.velocity_base[1] = 1.39;
    ac_win::write_simcmd_ext(&ext_shm, ext, ext_seq);
    ac_ipc::AcSimCmdShm req{};
    req.command_id = 7;
    req.command = static_cast<uint32_t>(ac_ipc::SimCommand::Teleport);
    req.req_flags = ac_ipc::kSimReqFlagStampProducerClock | ac_ipc::kSimReqFlagExtension;
    ac_win::write_simcmd_request(&shm, req, req_seq);

    ac_ipc::AcSimCmdShm got{};
    CHECK(ac_win::read_simcmd_request(&shm, got));
    CHECK(got.command_id == 7 && (got.req_flags & ac_ipc::kSimReqFlagExtension) != 0);
    ac_ipc::AcSimCmdExtShm gext{};
    CHECK(ac_win::read_simcmd_ext(&ext_shm, got.command_id, gext));
    CHECK((gext.ext_flags & ac_ipc::kSimExtFlagVelocity) != 0);
    CHECK_NEAR(gext.velocity_base[0], 7.88, 1e-12);
    CHECK_NEAR(gext.velocity_base[1], 1.39, 1e-12);

    // The next teleport without a velocity: no flag, and the old block (id 7) is not taken for id 8.
    req.command_id = 8;
    req.req_flags = ac_ipc::kSimReqFlagStampProducerClock;
    ac_win::write_simcmd_request(&shm, req, req_seq);
    CHECK(ac_win::read_simcmd_request(&shm, got));
    CHECK(got.command_id == 8 && (got.req_flags & ac_ipc::kSimReqFlagExtension) == 0);
    CHECK(!ac_win::read_simcmd_ext(&ext_shm, 8, gext));
    // A torn extension write (odd sequence) is never read.
    ext_shm.seq_begin += 1;
    CHECK(!ac_win::read_simcmd_ext(&ext_shm, 7, gext));

    // The main mapping is unchanged by the extension (old apps / relays keep reading it).
    CHECK(sizeof(ac_ipc::AcSimCmdShm) == 336 && ac_ipc::kSimCmdAbiVersion == 1u);
    CHECK(std::string(ac_core::sim_command_name(static_cast<uint32_t>(ac_ipc::SimCommand::SetVelocity))) ==
          "SET_VELOCITY");
}

// The 20 Hz rotating LiDAR (RotatingLidar, the preset's lidar20 rig): a car at 20 m/s turning at 1.2 rad/s inside
// a walled box, its two co-located depth cameras rendered every game frame (60 Hz with jitter and one dropped
// frame). Every emitted point, moved into the world with the sensor's TRUE pose at its column time, must lie on a
// wall: the scan is what a spinning sensor measures (real sweep distortion). With the pose of one instant instead
// (no deskew) the walls smear by v x the column's time offset. Column times are c * T / 1024.
void test_rotating_lidar_sweep() {
    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::RigPreset rig{};
    std::string err;
    CHECK(ac_core::load_rig_preset(root / "bridge" / "presets" / "fsk_e_ucm2016.json", rig, &err, "lidar20"));
    const ac_core::LidarMountConfig* lc = nullptr;
    for (const auto& l : rig.lidars) if (l.columns_per_rev > 0) lc = &l;
    CHECK(lc != nullptr);
    if (!lc) return;
    std::vector<ac_core::LidarSourceCamera> cams;
    const ac_core::Basis3 lidar_axes = ac_core::basis_from_rpy_deg(lc->mount_rpy_deg.x, lc->mount_rpy_deg.y,
                                                                  lc->mount_rpy_deg.z);
    for (const auto& name : lc->source_cameras) {
        for (const auto& c : rig.cameras) {
            if (c.name != name) continue;
            CHECK_NEAR(ac_core::norm(c.mount_pos_base_m - lc->mount_pos_base_m), 0.0, 1e-9);  // co-located
            const auto b = ac_core::basis_from_rpy_deg(c.mount_rpy_deg.x, c.mount_rpy_deg.y, c.mount_rpy_deg.z);
            ac_core::LidarSourceCamera sc{c.width, c.height, c.fov_deg, {}};
            sc.axes_in_lidar = {lidar_axes.to_local(b.fwd), lidar_axes.to_local(b.left), lidar_axes.to_local(b.up)};
            cams.push_back(sc);
        }
    }
    CHECK(cams.size() == lc->source_cameras.size() && cams.size() >= 2);
    ac_core::RotatingLidar lidar;
    CHECK(lidar.configure(*lc, cams, &err));
    CHECK(lc->columns_per_rev == 1024 && lc->rings >= 32);
    const double T = lc->scan_period_s;
    const double v = 20.0, w = 1.2;
    const ac_core::Vec3 mpos = lc->mount_pos_base_m;
    // base_link world pose at t (an arc from the origin, heading +x)
    auto yaw_at = [&](double t) { return w * t; };
    auto pos_at = [&](double t) { return ac_core::Vec3{v / w * std::sin(w * t), v / w * (1.0 - std::cos(w * t)), 0.0}; };
    auto rotz = [](const ac_core::Vec3& p, double a) {
        return ac_core::Vec3{std::cos(a) * p.x - std::sin(a) * p.y, std::sin(a) * p.x + std::cos(a) * p.y, p.z};
    };
    auto sensor_to_world = [&](const ac_core::Vec3& p_l, double t) {
        return pos_at(t) + rotz(mpos + lidar_axes.to_world(p_l), yaw_at(t));
    };
    const double X0 = -30.0, X1 = 22.0, Y = 13.0;   // walls of the box (and ground z = 0)
    auto wall_residual = [&](const ac_core::Vec3& q) {
        return std::min({std::abs(q.x - X0), std::abs(q.x - X1), std::abs(q.y - Y), std::abs(q.y + Y)});
    };
    auto render = [&](const ac_core::LidarSourceCamera& cam, double t) {
        std::vector<float> d(static_cast<size_t>(cam.width) * cam.height, 0.0f);
        const double f = 0.5 * cam.height / std::tan(0.5 * cam.vfov_deg * ac_core::kDegToRad);
        const ac_core::Vec3 o = sensor_to_world({0, 0, 0}, t);
        for (uint32_t vi = 0; vi < cam.height; ++vi) {
            for (uint32_t ui = 0; ui < cam.width; ++ui) {
                const ac_core::Vec3 dc = ac_core::normalize({1.0, -(ui - 0.5 * cam.width) / f, -(vi - 0.5 * cam.height) / f});
                const ac_core::Vec3 dw = rotz(lidar_axes.to_world(cam.axes_in_lidar.to_world(dc)), yaw_at(t));
                double s = 1e9;
                if (dw.z < -1e-6) s = std::min(s, -o.z / dw.z);
                if (dw.x > 1e-6) s = std::min(s, (X1 - o.x) / dw.x);
                if (dw.x < -1e-6) s = std::min(s, (X0 - o.x) / dw.x);
                if (dw.y > 1e-6) s = std::min(s, (Y - o.y) / dw.y);
                if (dw.y < -1e-6) s = std::min(s, (-Y - o.y) / dw.y);
                if (s < 80.0) d[static_cast<size_t>(vi) * cam.width + ui] = static_cast<float>(s * dc.x);
            }
        }
        return d;
    };
    const auto ctx = ac_core::make_sweep_context(mpos, lc->mount_rpy_deg, {v, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, w});
    const uint64_t t0_us = 1'000'000'000ULL;   // stamp clock
    std::vector<ac_core::RotatingScan> scans;
    for (int k = 0; k < 30; ++k) {
        if (k == 13) continue;                                       // a dropped game frame
        const int jitter = (k % 3 == 0) ? 900 : (k % 3 == 1 ? -700 : 0);
        const uint64_t tf = t0_us + static_cast<uint64_t>(k) * 16667 + jitter;
        const double t = static_cast<double>(tf - t0_us) * 1e-6;
        std::vector<std::vector<float>> frames;
        for (const auto& c : cams) frames.push_back(render(c, t));
        std::vector<const float*> ptrs;
        for (const auto& fr : frames) ptrs.push_back(fr.data());
        ac_core::RotatingScan sc{};
        if (lidar.push_frame(ptrs, std::vector<uint64_t>(cams.size(), tf), &ctx, sc)) scans.push_back(std::move(sc));
    }
    CHECK(scans.size() >= 7);                                        // ~0.48 s at 20 Hz, the first one partial
    double worst_true = 0.0;
    std::vector<double> res_true, res_inst;
    for (const auto& sc : scans) {
        CHECK(sc.stamp_us % 50000 == 0);                             // phase-locked revolution start
        CHECK(sc.frames_used >= 1 && sc.frames_used <= 3);
        const double t_ref = static_cast<double>(sc.last_column_us - t0_us) * 1e-6;
        for (const auto& pt : sc.points) {
            const double cols = pt.time / T * 1024.0;
            CHECK_NEAR(cols, std::round(cols), 0.025);               // column time = c * T / 1024 (1 us steps)
            const double t = static_cast<double>(sc.stamp_us - t0_us) * 1e-6 + pt.time;
            const ac_core::Vec3 q = sensor_to_world({pt.x, pt.y, pt.z}, t);
            if (q.z < 0.25 || pt.range > 25.0f) continue;            // wall points
            res_true.push_back(wall_residual(q));
            worst_true = std::max(worst_true, res_true.back());
            res_inst.push_back(wall_residual(sensor_to_world({pt.x, pt.y, pt.z}, t_ref)));
        }
    }
    CHECK(res_true.size() > 2000);
    auto pct = [](std::vector<double> a, double q) {
        std::sort(a.begin(), a.end());
        return a.empty() ? 0.0 : a[static_cast<size_t>(q * (a.size() - 1))];
    };
    // Nearest-pixel sampling (~0.2 deg/px) and the first-order residual shift: a few cm on oblique walls.
    CHECK(pct(res_true, 0.95) < 0.04);
    // One instant: the 25 ms sector at 20 m/s smears the walls by up to 0.5 m (median ~v * T/8).
    CHECK(pct(res_inst, 0.5) > 0.08);
    std::cout << "  rotating lidar: scans " << scans.size() << ", wall residual p95 true pose "
              << pct(res_true, 0.95) << " m, one instant p50 " << pct(res_inst, 0.5) << " m\n";
}

// 27 m/s toward a wall; the relay's depth reads return the announced render, then the next one, one torn copy, then the
// previous one. Through DepthStampTracker + RotatingLidar, the wall seen with the true pose at each point time must be
// in place (one frame of stamp error = 27 m/s x 16.7 ms = 0.45 m); stamped with the announced time it must not be.
void test_rotating_lidar_racy_readback_stamp() {
    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::RigPreset rig{};
    std::string err;
    CHECK(ac_core::load_rig_preset(root / "bridge" / "presets" / "fsk_e_ucm2016.json", rig, &err, "lidar20"));
    const ac_core::LidarMountConfig* lc = nullptr;
    for (const auto& l : rig.lidars) if (l.columns_per_rev > 0) lc = &l;
    CHECK(lc != nullptr);
    if (!lc) return;
    const ac_core::Basis3 lidar_axes = ac_core::basis_from_rpy_deg(lc->mount_rpy_deg.x, lc->mount_rpy_deg.y,
                                                                  lc->mount_rpy_deg.z);
    std::vector<ac_core::LidarSourceCamera> cams;
    for (const auto& name : lc->source_cameras) {
        for (const auto& c : rig.cameras) {
            if (c.name != name) continue;
            const auto b = ac_core::basis_from_rpy_deg(c.mount_rpy_deg.x, c.mount_rpy_deg.y, c.mount_rpy_deg.z);
            ac_core::LidarSourceCamera sc{c.width, c.height, c.fov_deg, {}};
            sc.axes_in_lidar = {lidar_axes.to_local(b.fwd), lidar_axes.to_local(b.left), lidar_axes.to_local(b.up)};
            cams.push_back(sc);
        }
    }
    CHECK(cams.size() >= 2);
    const double v = 27.0;
    const ac_core::Vec3 mpos = lc->mount_pos_base_m;
    const double X1 = 40.0, Y = 5.0;
    auto sensor_to_world = [&](const ac_core::Vec3& p_l, double t) {
        return ac_core::Vec3{v * t, 0.0, 0.0} + mpos + lidar_axes.to_world(p_l);
    };
    auto render = [&](const ac_core::LidarSourceCamera& cam, double t) {
        std::vector<float> d(static_cast<size_t>(cam.width) * cam.height, 0.0f);
        const double f = 0.5 * cam.height / std::tan(0.5 * cam.vfov_deg * ac_core::kDegToRad);
        const ac_core::Vec3 o = sensor_to_world({0, 0, 0}, t);
        for (uint32_t vi = 0; vi < cam.height; ++vi) {
            for (uint32_t ui = 0; ui < cam.width; ++ui) {
                const ac_core::Vec3 dc = ac_core::normalize({1.0, -(ui - 0.5 * cam.width) / f, -(vi - 0.5 * cam.height) / f});
                const ac_core::Vec3 dw = lidar_axes.to_world(cam.axes_in_lidar.to_world(dc));
                double s = 1e9;
                if (dw.z < -1e-6) s = std::min(s, -o.z / dw.z);
                if (dw.x > 1e-6) s = std::min(s, (X1 - o.x) / dw.x);
                if (dw.y > 1e-6) s = std::min(s, (Y - o.y) / dw.y);
                if (dw.y < -1e-6) s = std::min(s, (-Y - o.y) / dw.y);
                if (s < 80.0) d[static_cast<size_t>(vi) * cam.width + ui] = static_cast<float>(s * dc.x);
            }
        }
        return d;
    };
    const uint64_t t0_us = 1'000'000'000ULL;
    const int n_frames = 40;
    std::vector<uint64_t> t_render(n_frames + 1);
    for (int k = 0; k <= n_frames; ++k) {
        const int jitter = (k % 3 == 0) ? 900 : (k % 3 == 1 ? -700 : 0);
        t_render[k] = t0_us + static_cast<uint64_t>(k) * 16667 + jitter;
    }
    enum class Read { Same, Next, Torn, Prev };
    auto read_kind = [](int k) {
        return k < 12 ? Read::Same : (k < 27 ? Read::Next : (k == 27 ? Read::Torn : Read::Prev));
    };
    const auto ctx = ac_core::make_sweep_context(mpos, lc->mount_rpy_deg, {v, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

    struct Run { std::vector<ac_core::RotatingScan> scans; std::vector<ac_ipc::DepthStampTracker> trk; };
    auto run = [&](bool use_tag) {
        Run r;
        r.trk.resize(cams.size());
        ac_core::RotatingLidar lidar;
        CHECK(lidar.configure(*lc, cams, &err));
        std::vector<std::vector<float>> depth(cams.size());
        std::vector<uint64_t> depth_us(cams.size(), 0);
        std::vector<bool> fresh(cams.size(), false);
        for (int k = 0; k < n_frames; ++k) {
            const Read kind = read_kind(k);
            const int j = (kind == Read::Next || kind == Read::Torn) ? k + 1 : (kind == Read::Prev ? k - 1 : k);
            const uint64_t announced_id = static_cast<uint64_t>(k) + 1;     // IPC-ABI: frame_id 0 = no frame
            for (size_t c = 0; c < cams.size(); ++c) {
                std::vector<float> buf = render(cams[c], static_cast<double>(t_render[j] - t0_us) * 1e-6);
                const auto w = cams[c].width, h = cams[c].height;
                ac_ipc::write_depth_frame_tag(buf.data(), w, h, static_cast<uint64_t>(j) + 1, t_render[j]);
                if (kind == Read::Torn) {
                    std::vector<float> old = render(cams[c], static_cast<double>(t_render[k] - t0_us) * 1e-6);
                    ac_ipc::write_depth_frame_tag(old.data(), w, h, announced_id, t_render[k]);
                    std::copy(old.end() - static_cast<long>(w) * 40, old.end(), buf.end() - static_cast<long>(w) * 40);
                }
                uint64_t us = t_render[k];
                if (use_tag) {
                    if (!r.trk[c].stamp(buf.data(), w, h, announced_id, t_render[k], us)) continue;
                }
                depth[c] = std::move(buf);
                depth_us[c] = us;
                fresh[c] = true;
            }
            if (std::find(fresh.begin(), fresh.end(), false) != fresh.end()) continue;
            std::fill(fresh.begin(), fresh.end(), false);
            std::vector<const float*> ptrs;
            for (const auto& d : depth) ptrs.push_back(d.data());
            ac_core::RotatingScan sc{};
            if (lidar.push_frame(ptrs, depth_us, &ctx, sc)) r.scans.push_back(std::move(sc));
        }
        return r;
    };
    auto wall_bias = [&](const ac_core::RotatingScan& sc, size_t& n) {
        std::vector<double> e;
        for (const auto& pt : sc.points) {
            const double t = static_cast<double>(sc.stamp_us - t0_us) * 1e-6 + pt.time;
            const ac_core::Vec3 q = sensor_to_world({pt.x, pt.y, pt.z}, t);
            if (q.z > 0.05 && std::abs(q.y) < Y - 1.0 && std::abs(q.x - X1) < 1.5) e.push_back(q.x - X1);
        }
        n = e.size();
        if (e.empty()) return 0.0;
        std::nth_element(e.begin(), e.begin() + static_cast<long>(e.size() / 2), e.end());
        return e[e.size() / 2];
    };
    const Run fixed = run(true);
    const Run announced = run(false);
    CHECK(fixed.scans.size() >= 9 && announced.scans.size() >= 9);
    double worst_fixed = 0.0, worst_announced = 0.0;
    size_t pts_fixed = 0;
    for (const auto& sc : fixed.scans) {
        size_t n = 0;
        const double b = wall_bias(sc, n);
        if (n >= 20) worst_fixed = std::max(worst_fixed, std::abs(b));
        pts_fixed += n;
    }
    for (const auto& sc : announced.scans) {
        size_t n = 0;
        const double b = wall_bias(sc, n);
        if (n >= 20) worst_announced = std::max(worst_announced, std::abs(b));
    }
    CHECK(pts_fixed > 500);
    CHECK(worst_fixed < 0.03);
    CHECK(worst_announced > 0.3);
    for (const auto& t : fixed.trk) {
        CHECK(t.newer >= 12 && t.same >= 10 && t.older >= 8 && t.torn == 1 && t.repeats >= 1 && t.absent == 0);
    }
    {
        ac_ipc::DepthStampTracker t;
        std::vector<float> d(64 * 8, 5.0f);
        uint64_t us = 0;
        CHECK(t.stamp(d.data(), 64, 8, 7, 123456, us) && us == 123456 && t.absent == 1 && d[0] == 5.0f);
    }
    std::cout << "  racy readback: wall bias worst scan, pixel stamp " << worst_fixed << " m, announced stamp "
              << worst_announced << " m; reads next " << fixed.trk[0].newer << ", same " << fixed.trk[0].same
              << ", previous " << fixed.trk[0].older << ", repeats " << fixed.trk[0].repeats << ", torn "
              << fixed.trk[0].torn << "\n";
}
}  // namespace

int main() {
    test_coord_frames_and_track();
    test_sensor_synthesizer_lever_arm_and_gnss();
    test_cone_detector_realism();
    test_cone_detector_latency();
    test_depth_lidar_unprojection();
    test_depth_lidar_sweep_time_and_distortion();
    test_depth_lidar_self_mask();
    test_camera_capture_stamp();
    test_preset_mount_variants();
    test_rotating_lidar_sweep();
    test_rotating_lidar_racy_readback_stamp();
    test_path_follower_closed_loop_skidpad();
    test_producer_clock_and_stamp_age();
    test_sim_command_velocity_extension();
    if (g_failures == 0) {
        std::cout << "[PASS] All portable C++ core tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertions failed.\n";
    return 1;
}
