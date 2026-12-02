// End-to-end ROS 2 test on isolated ROS_DOMAIN_ID=72:
// Spawns mock_ac (FSK-2026-Skidpad, m17c) + ac_relay + baseline_driver_node (pose_source:=gnss_imu)
// and verifies live IMU, RTK GNSS (35.292N, 126.574E), Wheel Odometry, Cone Detections, TF tree,
// and closed-loop autonomous progress with bounded cross-track error.

#include <gtest/gtest.h>

#include "coord_frames.hpp"
#include "track_loader.hpp"

#include <ac_msgs/msg/cone_array.hpp>
#include <ac_msgs/msg/drive_state.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <set>
#include <string>
#include <thread>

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

    ~ChildProc() {
        if (running) {
            TerminateProcess(pi.hProcess, 0);
            WaitForSingleObject(pi.hProcess, 2000);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
    }
};

}  // namespace

TEST(AcRelayE2E, SensorsAndClosedLoopGnssImuDrive) {
    const std::filesystem::path root = AC_LAB_ROOT;
    const std::filesystem::path install_lib = root / "ros2" / "install" / "lib";
    const auto mock_exe = install_lib / "ac_relay" / "mock_ac.exe";
    const auto relay_exe = install_lib / "ac_relay" / "ac_relay.exe";
    const auto driver_exe = install_lib / "ac_autonomy" / "baseline_driver_node.exe";

    ASSERT_TRUE(std::filesystem::exists(mock_exe)) << "Missing " << mock_exe;
    ASSERT_TRUE(std::filesystem::exists(relay_exe)) << "Missing " << relay_exe;
    ASSERT_TRUE(std::filesystem::exists(driver_exe)) << "Missing " << driver_exe;

    if (!std::filesystem::exists(root / "tracks" / "FSK-2026-Skidpad.json")) {
        GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed (see tracks/README.md)";
    }
    ac_core::TrackMap skidpad{};
    ASSERT_TRUE(ac_core::find_and_load_track_map(root / "tracks", "FSK-2026-Skidpad", skidpad));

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
