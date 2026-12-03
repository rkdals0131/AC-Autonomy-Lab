#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "depth_lidar.hpp"
#include "path_follower.hpp"
#include "producer_clock.hpp"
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

}  // namespace

int main() {
    test_coord_frames_and_track();
    test_sensor_synthesizer_lever_arm_and_gnss();
    test_cone_detector_realism();
    test_cone_detector_latency();
    test_depth_lidar_unprojection();
    test_path_follower_closed_loop_skidpad();
    test_producer_clock_and_stamp_age();
    if (g_failures == 0) {
        std::cout << "[PASS] All portable C++ core tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertions failed.\n";
    return 1;
}
