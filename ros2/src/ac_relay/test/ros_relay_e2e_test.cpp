// End-to-end ROS 2 test on isolated ROS_DOMAIN_ID=72:
// Spawns mock_ac (FSK-2026-Skidpad, m17c) + ac_relay + baseline_driver_node (pose_source:=gnss_imu)
// and verifies live IMU, RTK GNSS (35.292N, 126.574E), Wheel Odometry, Cone Detections, TF tree,
// and closed-loop autonomous progress with bounded cross-track error.
// Timing tests: relay publish latency (state write -> subscriber receive) against mock_ac at 60 Hz, and
// the producer-clock command stamp (a stale command left in the control mapping is rejected by a
// restarted producer that has no QPC, like the in-game Lua app; fresh commands are accepted).
// Sim-command velocity: TELEPORT with vx / vy gives the car that body velocity (none by default), SET_VELOCITY
// kicks it while the drive stays armed, and an app that predates the request extension is never sent one.
// Executables come from this build's install prefix (AC_INSTALL_LIB), so an alternate
// --install-base never runs (or needs) the binaries of the main install.

#include <gtest/gtest.h>

#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "sensor_synthesizer.hpp"
#include "track_loader.hpp"
#include "win_shm.hpp"

#include <nlohmann/json.hpp>

#include <ac_msgs/msg/cone_array.hpp>
#include <ac_msgs/msg/drive_command.hpp>
#include <ac_msgs/msg/drive_state.hpp>
#include <ac_msgs/msg/sim_command_result.hpp>
#include <ac_msgs/msg/vehicle_state.hpp>
#include <ac_msgs/srv/drive_control.hpp>
#include <ac_msgs/srv/sim_command.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

struct ChildProc {
    PROCESS_INFORMATION pi{};
    bool running = false;

    bool start(const std::string& cmdline, const std::string& cwd) {
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        std::string mutable_cmd = cmdline;
        if (!CreateProcessA(
                nullptr,
                mutable_cmd.data(),
                nullptr,
                nullptr,
                FALSE,
                CREATE_NO_WINDOW,
                nullptr,
                cwd.c_str(),
                &si,
                &pi)) {
            return false;
        }
        running = true;
        return true;
    }

    void stop() {
        if (running) {
            TerminateProcess(pi.hProcess, 0);
            WaitForSingleObject(pi.hProcess, 2000);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            running = false;
        }
    }

    ~ChildProc() { stop(); }
};

std::filesystem::path install_lib() { return std::filesystem::path(AC_INSTALL_LIB); }

// AC_E2E_RELAY_EXE overrides the relay under test (e.g. to measure an older build); default: this install.
std::filesystem::path relay_exe_under_test() {
    if (const char* p = std::getenv("AC_E2E_RELAY_EXE"); p && *p) return p;
    return install_lib() / "ac_relay" / "ac_relay.exe";
}

// Each test runs its pair on its own shared-memory names (children inherit the environment).
void use_shm_namespace(const char* ns) { SetEnvironmentVariableA("AC_AUTONOMY_SHM_NAMESPACE", ns); }

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return std::nan("");
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5));
    return v[i];
}

}  // namespace

TEST(AcRelayE2E, SensorsAndClosedLoopGnssImuDrive) {
    const std::filesystem::path root = AC_LAB_ROOT;
    const std::filesystem::path lib = install_lib();
    const auto mock_exe = lib / "ac_relay" / "mock_ac.exe";
    const auto relay_exe = relay_exe_under_test();
    const auto driver_exe = lib / "ac_autonomy" / "baseline_driver_node.exe";

    ASSERT_TRUE(std::filesystem::exists(mock_exe)) << "Missing " << mock_exe;
    ASSERT_TRUE(std::filesystem::exists(relay_exe)) << "Missing " << relay_exe;
    ASSERT_TRUE(std::filesystem::exists(driver_exe)) << "Missing " << driver_exe;

    if (!std::filesystem::exists(root / "tracks" / "FSK-2026-Skidpad.json")) {
        GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed (see tracks/README.md)";
    }
    ac_core::TrackMap skidpad{};
    ASSERT_TRUE(ac_core::find_and_load_track_map(root / "tracks", "FSK-2026-Skidpad", skidpad));
    use_shm_namespace("e2e72");

    ChildProc mock_proc, relay_proc, driver_proc;
    ASSERT_TRUE(mock_proc.start(
        "\"" + mock_exe.string() + "\" --track FSK-2026-Skidpad --car m17c --tracks-dir \"" +
            (root / "tracks").string() + "\" --hz 100",
        root.string()));
    ASSERT_TRUE(relay_proc.start(
        "\"" + relay_exe.string() + "\" --config \"" +
            (root / "bridge" / "config" / "bridge.local.json").string() + "\"",
        root.string()));
    ASSERT_TRUE(driver_proc.start(
        "\"" + driver_exe.string() + "\" --ros-args -p pose_source:=gnss_imu -p auto_arm:=true -p max_speed_mps:=6.0",
        root.string()));

    int argc = 0;
    rclcpp::init(argc, nullptr);
    {
        auto node = std::make_shared<rclcpp::Node>("e2e_verifier");

        int imu_count = 0;
        int gnss_count = 0;
        int wheel_odom_count = 0;
        int gt_cone_count = 0;
        int det_cone_msgs = 0;
        bool saw_armed = false;
        double last_lat = 0.0, last_lon = 0.0;
        double imu_z_sum = 0.0;
        double start_x = 0.0, start_y = 0.0;
        bool has_start = false;
        double max_travel_m = 0.0;
        double max_cte_m = 0.0;
        std::set<std::string> static_frames;

        auto qos_rel = rclcpp::QoS(10).reliable();
        auto qos_tl = rclcpp::QoS(1).reliable().transient_local();
        auto qos_be = rclcpp::QoS(2).best_effort();

        auto sub_imu = node->create_subscription<sensor_msgs::msg::Imu>(
            "/ac/imu/data_raw", qos_rel,
            [&](const sensor_msgs::msg::Imu::SharedPtr m) {
                ++imu_count;
                imu_z_sum += m->linear_acceleration.z;
            });
        auto sub_gnss = node->create_subscription<sensor_msgs::msg::NavSatFix>(
            "/ac/gnss/fix", qos_rel,
            [&](const sensor_msgs::msg::NavSatFix::SharedPtr m) {
                ++gnss_count;
                last_lat = m->latitude;
                last_lon = m->longitude;
            });
        auto sub_wo = node->create_subscription<nav_msgs::msg::Odometry>(
            "/ac/wheels/odometry", qos_rel,
            [&](const nav_msgs::msg::Odometry::SharedPtr) { ++wheel_odom_count; });
        auto sub_gt_cones = node->create_subscription<ac_msgs::msg::ConeArray>(
            "/ac/ground_truth/cones", qos_tl,
            [&](const ac_msgs::msg::ConeArray::SharedPtr m) {
                gt_cone_count = static_cast<int>(m->cones.size());
            });
        auto sub_det_cones = node->create_subscription<ac_msgs::msg::ConeArray>(
            "/ac/sensing/cones", qos_be,
            [&](const ac_msgs::msg::ConeArray::SharedPtr) { ++det_cone_msgs; });
        auto sub_ds = node->create_subscription<ac_msgs::msg::DriveState>(
            "/ac/drive/state", qos_rel,
            [&](const ac_msgs::msg::DriveState::SharedPtr m) {
                if (m->armed) saw_armed = true;
            });
        auto sub_tf_static = node->create_subscription<tf2_msgs::msg::TFMessage>(
            "/tf_static", qos_tl,
            [&](const tf2_msgs::msg::TFMessage::SharedPtr m) {
                for (const auto& t : m->transforms) static_frames.insert(t.child_frame_id);
            });
        auto sub_odom = node->create_subscription<nav_msgs::msg::Odometry>(
            "/ac/ground_truth/ego/odom", qos_rel,
            [&](const nav_msgs::msg::Odometry::SharedPtr m) {
                const double x = m->pose.pose.position.x;
                const double y = m->pose.pose.position.y;
                if (!has_start) {
                    start_x = x;
                    start_y = y;
                    has_start = true;
                }
                max_travel_m = std::max(max_travel_m, std::hypot(x - start_x, y - start_y));
                double best_d = 1e9;
                for (const auto& cp : skidpad.centerline) {
                    best_d = std::min(best_d, std::hypot(cp.pos_enu.x - x, cp.pos_enu.y - y));
                }
                max_cte_m = std::max(max_cte_m, best_d);
            });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (std::chrono::steady_clock::now() < deadline) {
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (saw_armed && max_travel_m > 12.0 && gnss_count >= 15 && det_cone_msgs >= 5) {
                break;
            }
        }

        EXPECT_GT(imu_count, 20);
        EXPECT_NEAR(imu_z_sum / std::max(1, imu_count), ac_core::kGravity, 0.5);
        EXPECT_GT(gnss_count, 5);
        EXPECT_NEAR(last_lat, 35.292, 0.01);
        EXPECT_NEAR(last_lon, 126.574, 0.01);
        EXPECT_GT(wheel_odom_count, 20);
        EXPECT_EQ(gt_cone_count, 88);
        EXPECT_GT(det_cone_msgs, 3);
        EXPECT_TRUE(static_frames.count("imu_link") > 0);
        EXPECT_TRUE(static_frames.count("gnss_link") > 0);
        EXPECT_TRUE(static_frames.count("lidar_nose_link") > 0);
        EXPECT_TRUE(saw_armed);
        EXPECT_GT(max_travel_m, 8.0);
        EXPECT_LT(max_cte_m, 1.0);
    }
    rclcpp::shutdown();
}

namespace {

struct RelayPair {
    ChildProc mock, relay;
    std::filesystem::path root = AC_LAB_ROOT;

    bool start_mock(const std::string& extra, const std::string& car = "m17c") {
        const auto mock_exe = install_lib() / "ac_relay" / "mock_ac.exe";
        return mock.start("\"" + mock_exe.string() + "\" --track FSK-2026-Skidpad --car " + car + " --tracks-dir \"" +
                              (root / "tracks").string() + "\" " + extra,
                          root.string());
    }
    bool start_relay() {
        return relay.start("\"" + relay_exe_under_test().string() + "\" --config \"" +
                               (root / "bridge" / "config" / "bridge.local.json").string() + "\"",
                           root.string());
    }
};

bool have_skidpad() {
    return std::filesystem::exists(std::filesystem::path(AC_LAB_ROOT) / "tracks" / "FSK-2026-Skidpad.json");
}

bool have_relay_config() {
    return std::filesystem::exists(std::filesystem::path(AC_LAB_ROOT) / "bridge" / "config" / "bridge.local.json");
}

}  // namespace

// State written by the producer -> /ac/vehicle/state received here. The mock stamps every frame with
// host QPC (AcStateShm.qpc_ns); at receive time the test reads the mapping and, if it still holds the
// received frame (same sim time), age = receive QPC - qpc_ns. The mock writes at exactly 60 Hz
// (--precise-rate, like the game's FPS limiter), so frames are not aligned with the system timer tick.
// Before the 1 kHz poll + timeBeginPeriod(1) the relay woke every 15.6 ms (median ~8 ms); goal < 2 ms.
TEST(AcRelayE2E, PublishLatencyAgainstMock) {
    if (!have_skidpad()) GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed";
    if (!have_relay_config()) GTEST_SKIP() << "bridge/config/bridge.local.json missing (pixi run configure)";
    use_shm_namespace("e2e72lat");

    ac_win::SharedMemory<ac_ipc::AcStateShm> state_shm;
    std::string err;
    ASSERT_TRUE(state_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameState).c_str(), &err)) << err;

    RelayPair pair;
    ASSERT_TRUE(pair.start_mock("--hz 60 --precise-rate"));
    ASSERT_TRUE(pair.start_relay());

    std::vector<double> ages_ms, intervals_ms;
    uint64_t last_recv_ns = 0;
    int unmatched = 0;
    std::mutex mtx;

    int argc = 0;
    rclcpp::init(argc, nullptr);
    {
        auto node = std::make_shared<rclcpp::Node>("e2e_latency");
        auto sub = node->create_subscription<ac_msgs::msg::VehicleState>(
            "/ac/vehicle/state", rclcpp::QoS(10).reliable(),
            [&](const ac_msgs::msg::VehicleState::SharedPtr m) {
                const uint64_t recv_ns = ac_win::now_qpc_ns();
                ac_ipc::AcStateShm st{};
                if (!ac_win::read_state_seqlock(state_shm.get(), st)) return;
                const uint64_t stamp_us = static_cast<uint64_t>(m->header.stamp.sec) * 1000000ULL +
                                          m->header.stamp.nanosec / 1000ULL;
                std::lock_guard<std::mutex> lk(mtx);
                if (last_recv_ns != 0) intervals_ms.push_back(static_cast<double>(recv_ns - last_recv_ns) * 1e-6);
                last_recv_ns = recv_ns;
                if (st.paused_sim_time_us != stamp_us || recv_ns < st.qpc_ns) {
                    ++unmatched;  // a newer frame was already written: cannot attribute the write time
                    return;
                }
                ages_ms.push_back(static_cast<double>(recv_ns - st.qpc_ns) * 1e-6);
            });
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(node);
        std::thread spin([&]() { exec.spin(); });

        // Discovery + warm-up, then measure.
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::lock_guard<std::mutex> lk(mtx);
            if (ages_ms.size() >= 30) break;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            ages_ms.clear();
            intervals_ms.clear();
            unmatched = 0;
        }
        std::this_thread::sleep_for(std::chrono::seconds(5));
        exec.cancel();
        spin.join();
    }
    rclcpp::shutdown();

    std::lock_guard<std::mutex> lk(mtx);
    const double med = percentile(ages_ms, 0.5);
    std::printf("[latency] relay=%s\n[latency] n=%zu unmatched=%d age_ms p10=%.2f median=%.2f p90=%.2f max=%.2f | "
                "recv interval median=%.2f ms\n",
                relay_exe_under_test().string().c_str(), ages_ms.size(), unmatched, percentile(ages_ms, 0.1), med,
                percentile(ages_ms, 0.9), percentile(ages_ms, 1.0), percentile(intervals_ms, 0.5));
    ASSERT_GT(ages_ms.size(), 200u);  // 60 Hz for 5 s
    EXPECT_LT(med, 2.0);
}

// A command left in the control mapping must not drive a producer that starts (or reloads its script)
// after the lease: the relay stamps commands in the producer's clock (cmd_flags), so a producer without
// QPC (mock --lua-clock = the in-game Lua app) can age them. Fresh commands are accepted before and after.
TEST(AcRelayE2E, StaleCommandRejectedFreshAccepted) {
    if (!have_skidpad()) GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed";
    if (!have_relay_config()) GTEST_SKIP() << "bridge/config/bridge.local.json missing (pixi run configure)";
    use_shm_namespace("e2e72lease");

    ac_win::SharedMemory<ac_ipc::AcControlShm> control_shm;
    std::string err;
    ASSERT_TRUE(control_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameControl).c_str(), &err)) << err;

    // The emulated Lua clock keeps its origin across the mock restart, like os.preciseClock across a
    // script reload inside one AC process.
    const std::string mock_args = "--hz 60 --lua-clock-origin-ns " + std::to_string(ac_win::now_qpc_ns());
    RelayPair pair;
    ASSERT_TRUE(pair.start_mock(mock_args));
    ASSERT_TRUE(pair.start_relay());

    struct Obs {
        bool armed;
        uint32_t reason;
        uint64_t epoch;
    };
    std::mutex mtx;
    std::vector<Obs> obs;

    int argc = 0;
    rclcpp::init(argc, nullptr);
    {
        auto node = std::make_shared<rclcpp::Node>("e2e_lease");
        auto sub = node->create_subscription<ac_msgs::msg::DriveState>(
            "/ac/drive/state", rclcpp::QoS(10).reliable(),
            [&](const ac_msgs::msg::DriveState::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mtx);
                obs.push_back({m->armed, m->disarm_reason, m->epoch});
            });
        auto pub = node->create_publisher<ac_msgs::msg::DriveCommand>("/ac/drive/command", rclcpp::QoS(1).best_effort());
        auto cli = node->create_client<ac_msgs::srv::DriveControl>("/ac/drive/control");
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(node);
        std::thread spin([&]() { exec.spin(); });

        ASSERT_TRUE(cli->wait_for_service(std::chrono::seconds(10)));
        auto req = std::make_shared<ac_msgs::srv::DriveControl::Request>();
        req->owner = "e2e_lease";
        req->arm = true;
        auto fut = cli->async_send_request(req);
        ASSERT_EQ(fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        const auto res = fut.get();
        ASSERT_TRUE(res->accepted);
        const uint64_t epoch = res->epoch;

        std::atomic<bool> sending{true};
        std::atomic<uint64_t> seq{0};
        std::thread sender([&]() {
            while (sending) {
                ac_msgs::msg::DriveCommand c{};
                c.owner = "e2e_lease";
                c.epoch = epoch;
                c.sequence = ++seq;
                c.sent_steady_ns = ac_win::now_qpc_ns();
                c.steering = 0.0f;
                c.throttle = 0.1f;
                c.clutch = 1.0f;
                c.requested_gear = -2;
                pub->publish(c);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
        auto wait_for = [&](auto pred, std::chrono::milliseconds timeout) {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < timeout) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (pred()) return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return false;
        };

        // 1) Fresh commands are accepted.
        const bool armed1 = wait_for([&]() { return !obs.empty() && obs.back().armed; }, std::chrono::milliseconds(8000));
        EXPECT_TRUE(armed1) << "fresh commands were not accepted";
        // The relay writes the stamp in the producer's clock once it has seen a frame.
        const auto* ctl = control_shm.get();
        ASSERT_NE(ctl, nullptr);
        EXPECT_NE(ctl->cmd_flags & ac_ipc::kCmdFlagStampProducerClock, 0u);

        // 2) Stop sending; the last command stays in the control mapping. Restart the producer well after
        //    the lease (200 ms): its first sight of that command must be rejected (LeaseTimeout), never armed.
        sending = false;
        sender.join();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        pair.mock.stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        {
            std::lock_guard<std::mutex> lk(mtx);
            obs.clear();
        }
        ASSERT_TRUE(pair.start_mock(mock_args));
        const bool saw_reject = wait_for(
            [&]() {
                return std::count_if(obs.begin(), obs.end(), [](const Obs& o) {
                           return !o.armed && o.reason == static_cast<uint32_t>(ac_ipc::DisarmReason::LeaseTimeout);
                       }) >= 30;
            },
            std::chrono::milliseconds(8000));
        {
            std::lock_guard<std::mutex> lk(mtx);
            const auto n_armed = std::count_if(obs.begin(), obs.end(), [](const Obs& o) { return o.armed; });
            EXPECT_TRUE(saw_reject) << "restarted producer did not report LeaseTimeout (" << obs.size() << " states)";
            EXPECT_EQ(n_armed, 0) << "stale command drove the restarted producer for " << n_armed << " frames";
            EXPECT_FALSE(obs.empty() || obs.front().epoch != epoch) << "the producer did not see the stale epoch";
        }

        // 3) Fresh commands on the same epoch are accepted again.
        sending = true;
        std::thread sender2([&]() {
            while (sending) {
                ac_msgs::msg::DriveCommand c{};
                c.owner = "e2e_lease";
                c.epoch = epoch;
                c.sequence = ++seq;
                c.sent_steady_ns = ac_win::now_qpc_ns();
                c.throttle = 0.1f;
                c.clutch = 1.0f;
                c.requested_gear = -2;
                pub->publish(c);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
        const bool armed2 = wait_for([&]() { return !obs.empty() && obs.back().armed; }, std::chrono::milliseconds(5000));
        EXPECT_TRUE(armed2) << "fresh commands were not accepted after the stale one was rejected";
        sending = false;
        sender2.join();

        exec.cancel();
        spin.join();
    }
    rclcpp::shutdown();
}

// A car whose preset differs from the configured one (mock car ucm_2016, config preset fsk_e_m17c): the relay
// auto-matches the preset and the camera / LiDAR rig follows it (publishers, /tf_static, sensors config), not
// only the IMU / GNSS / virtual detector. The camera stamps are announced as capture time.
TEST(AcRelayE2E, RigFollowsAutoMatchedPreset) {
    if (!have_skidpad()) GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed";
    if (!have_relay_config()) GTEST_SKIP() << "bridge/config/bridge.local.json missing (pixi run configure)";
    use_shm_namespace("e2e72rig");

    const std::filesystem::path root = AC_LAB_ROOT;
    ac_core::RigPreset ucm{};
    ASSERT_TRUE(ac_core::load_rig_preset(root / "bridge" / "presets" / "fsk_e_ucm2016.json", ucm));
    double want_x = std::nan("");
    for (const auto& c : ucm.cameras) if (c.name == "C_NOSE_WIDE") want_x = c.mount_pos_base_m.x;
    ASSERT_FALSE(std::isnan(want_x));

    RelayPair pair;
    ASSERT_TRUE(pair.start_mock("--hz 60", "ucm_2016"));
    ASSERT_TRUE(pair.start_relay());

    int argc = 0;
    rclcpp::init(argc, nullptr);
    {
        auto node = std::make_shared<rclcpp::Node>("e2e_rig");
        auto qos_tl = rclcpp::QoS(1).reliable().transient_local();
        double nose_x = std::nan("");
        bool lidar_tf = false;
        std::string preset_id, camera_stamp;
        auto sub_tf = node->create_subscription<tf2_msgs::msg::TFMessage>(
            "/tf_static", qos_tl, [&](const tf2_msgs::msg::TFMessage::SharedPtr m) {
                for (const auto& t : m->transforms) {
                    if (t.child_frame_id == "camera_C_NOSE_WIDE_link") nose_x = t.transform.translation.x;
                    if (t.child_frame_id == "lidar_nose_link") lidar_tf = true;
                }
            });
        auto sub_cfg = node->create_subscription<std_msgs::msg::String>(
            "/ac/sensors/config", qos_tl, [&](const std_msgs::msg::String::SharedPtr m) {
                const auto j = nlohmann::json::parse(m->data, nullptr, false);
                if (j.is_object()) {
                    preset_id = j.value("preset_id", "");
                    camera_stamp = j.value("camera_stamp", "");
                }
            });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (std::chrono::steady_clock::now() < deadline) {
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (preset_id == ucm.preset_id && std::abs(nose_x - want_x) < 1e-6) break;
        }
        EXPECT_EQ(preset_id, ucm.preset_id);
        EXPECT_NEAR(nose_x, want_x, 1e-6);
        EXPECT_TRUE(lidar_tf);
        EXPECT_EQ(camera_stamp, "capture");
    }
    rclcpp::shutdown();
}

// The velocity of a sim command reaches the producer (mock_ac, which executes it like sim_commands.lua) through the
// relay: TELEPORT with vx / vy -> the first frames after the result move with it (the mock's lateral part decays,
// tau 0.3 s), a TELEPORT without them stands still (the default, as before), SET_VELOCITY while armed changes the
// velocity without a SIM_COMMAND disarm, and with an app that predates the extension the relay refuses a velocity
// (it would be ignored) but still teleports.
TEST(AcRelayE2E, SimCommandVelocity) {
    if (!have_skidpad()) GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed";
    if (!have_relay_config()) GTEST_SKIP() << "bridge/config/bridge.local.json missing (pixi run configure)";
    use_shm_namespace("e2e72vel");

    RelayPair pair;
    ASSERT_TRUE(pair.start_mock("--hz 60"));
    ASSERT_TRUE(pair.start_relay());

    int argc = 0;
    rclcpp::init(argc, nullptr);
    {
        using SimCommand = ac_msgs::srv::SimCommand;
        auto node = std::make_shared<rclcpp::Node>("e2e_simvel");
        std::mutex mtx;
        struct Vel {
            double t, vx, vy;
        };
        std::vector<Vel> vels;
        std::vector<ac_msgs::msg::DriveState> drive_states;
        std::map<uint64_t, ac_msgs::msg::SimCommandResult> results;
        nav_msgs::msg::Odometry last_odom{};
        bool have_odom = false;
        auto stamp = [](const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; };
        auto sub_vs = node->create_subscription<ac_msgs::msg::VehicleState>(
            "/ac/vehicle/state", rclcpp::QoS(50).reliable(), [&](const ac_msgs::msg::VehicleState::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mtx);
                vels.push_back({stamp(m->header.stamp), m->velocity_base_mps[0], m->velocity_base_mps[1]});
            });
        auto sub_ds = node->create_subscription<ac_msgs::msg::DriveState>(
            "/ac/drive/state", rclcpp::QoS(50).reliable(), [&](const ac_msgs::msg::DriveState::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mtx);
                drive_states.push_back(*m);
            });
        auto sub_res = node->create_subscription<ac_msgs::msg::SimCommandResult>(
            "/ac/sim/command_result", rclcpp::QoS(20).reliable(),
            [&](const ac_msgs::msg::SimCommandResult::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mtx);
                results[m->command_id] = *m;
            });
        auto sub_odom = node->create_subscription<nav_msgs::msg::Odometry>(
            "/ac/ground_truth/ego/odom", rclcpp::QoS(10).reliable(), [&](const nav_msgs::msg::Odometry::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mtx);
                last_odom = *m;
                have_odom = true;
            });
        auto cli = node->create_client<SimCommand>("/ac/sim/command");
        auto cli_drive = node->create_client<ac_msgs::srv::DriveControl>("/ac/drive/control");
        auto pub = node->create_publisher<ac_msgs::msg::DriveCommand>("/ac/drive/command", rclcpp::QoS(1).best_effort());
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(node);
        std::thread spin([&]() { exec.spin(); });
        auto wait_for = [&](auto pred, std::chrono::milliseconds timeout) {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < timeout) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (pred()) return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return false;
        };
        ASSERT_TRUE(cli->wait_for_service(std::chrono::seconds(10)));
        ASSERT_TRUE(wait_for([&]() { return have_odom; }, std::chrono::milliseconds(8000)));
        double x0, y0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            x0 = last_odom.pose.pose.position.x;
            y0 = last_odom.pose.pose.position.y;
        }

        // Sends a command until the relay accepts it (the sim channel is "alive" once the producer's ack changed
        // while the relay watched it); the result and the first velocity sample stamped at or after it.
        struct Outcome {
            ac_msgs::msg::SimCommandResult res;
            Vel first;
            std::string message;
            bool accepted = false;
        };
        auto send = [&](uint8_t command, double vx, double vy, bool retry_until_alive = true) {
            Outcome o;
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                auto req = std::make_shared<SimCommand::Request>();
                req->command = command;
                req->x = x0 + 5.0;
                req->y = y0;
                req->yaw = 0.0;
                req->vx = vx;
                req->vy = vy;
                auto fut = cli->async_send_request(req);
                if (fut.wait_for(std::chrono::seconds(5)) != std::future_status::ready) return o;
                const auto r = fut.get();
                o.message = r->message;
                o.accepted = r->accepted;
                if (r->accepted) {
                    const uint64_t id = r->command_id;
                    if (!wait_for([&]() { return results.count(id) > 0; }, std::chrono::milliseconds(8000))) return o;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        o.res = results[id];
                    }
                    const double t_res = stamp(o.res.header.stamp);
                    wait_for([&]() { return !vels.empty() && vels.back().t >= t_res; }, std::chrono::milliseconds(3000));
                    std::lock_guard<std::mutex> lk(mtx);
                    for (const auto& v : vels) {
                        if (v.t >= t_res) {
                            o.first = v;
                            break;
                        }
                    }
                    return o;
                }
                if (!retry_until_alive || r->message.find("not detected") == std::string::npos ||
                    std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                    return o;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        };

        // 1) TELEPORT with a velocity rotated 10 deg from the heading: the car moves with it after the result.
        const double v = 6.0, beta = 10.0 * ac_core::kDegToRad;
        auto o = send(SimCommand::Request::TELEPORT, v * std::cos(beta), v * std::sin(beta));
        ASSERT_TRUE(o.accepted) << o.message;
        EXPECT_EQ(o.res.result_name, "OK") << o.res.message;
        EXPECT_NEAR(o.first.vx, v * std::cos(beta), 0.4);                  // coasting a few frames
        EXPECT_GT(o.first.vy, 0.6 * v * std::sin(beta));                    // the lateral part decays (tau 0.3 s)
        EXPECT_LE(o.first.vy, v * std::sin(beta) + 1e-6);

        // 2) The same TELEPORT without vx / vy: standing, as before.
        o = send(SimCommand::Request::TELEPORT, 0.0, 0.0);
        ASSERT_TRUE(o.accepted) << o.message;
        EXPECT_EQ(o.res.result_name, "OK");
        EXPECT_LT(std::hypot(o.first.vx, o.first.vy), 0.05);

        // 3) SET_VELOCITY while armed: the velocity changes, the drive stays armed (no SIM_COMMAND disarm).
        auto areq = std::make_shared<ac_msgs::srv::DriveControl::Request>();
        areq->owner = "e2e_simvel";
        areq->arm = true;
        areq->axes = 0b111;
        auto afut = cli_drive->async_send_request(areq);
        ASSERT_EQ(afut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        const auto ares = afut.get();
        ASSERT_TRUE(ares->accepted);
        std::atomic<bool> sending{true};
        std::thread sender([&]() {
            uint64_t seq = 0;
            while (sending) {
                ac_msgs::msg::DriveCommand c{};
                c.owner = "e2e_simvel";
                c.epoch = ares->epoch;
                c.sequence = ++seq;
                c.sent_steady_ns = ac_win::now_qpc_ns();
                c.throttle = 0.0f;
                c.clutch = 1.0f;
                c.requested_gear = -2;
                pub->publish(c);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
        ASSERT_TRUE(wait_for([&]() { return !drive_states.empty() && drive_states.back().armed; },
                             std::chrono::milliseconds(5000)));
        {
            std::lock_guard<std::mutex> lk(mtx);
            drive_states.clear();
        }
        o = send(SimCommand::Request::SET_VELOCITY, 5.0, 0.8);
        ASSERT_TRUE(o.accepted) << o.message;
        EXPECT_EQ(o.res.result_name, "OK") << o.res.message;
        EXPECT_NEAR(o.first.vx, 5.0, 0.3);
        EXPECT_GT(o.first.vy, 0.5);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        {
            std::lock_guard<std::mutex> lk(mtx);
            ASSERT_FALSE(drive_states.empty());
            for (const auto& d : drive_states) {
                EXPECT_TRUE(d.armed) << "disarmed by the kick, reason " << d.disarm_reason;
                if (!d.armed) break;
            }
        }
        sending = false;
        sender.join();

        // 4) An app without the request extension: a velocity is refused (it would be ignored), a plain teleport
        //    still works.
        pair.mock.stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        ASSERT_TRUE(pair.start_mock("--hz 60 --no-simcmd-ext"));
        ASSERT_TRUE(wait_for([&]() { return !vels.empty(); }, std::chrono::milliseconds(5000)));
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));      // the relay sees the new capabilities
        o = send(SimCommand::Request::TELEPORT, 4.0, 0.0);
        EXPECT_FALSE(o.accepted);
        EXPECT_NE(o.message.find("predates the velocity extension"), std::string::npos) << o.message;
        o = send(SimCommand::Request::TELEPORT, 0.0, 0.0);
        EXPECT_TRUE(o.accepted) << o.message;
        EXPECT_EQ(o.res.result_name, "OK");

        exec.cancel();
        spin.join();
    }
    rclcpp::shutdown();
}
