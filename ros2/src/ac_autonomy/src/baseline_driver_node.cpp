// Baseline FSK path-following node supporting both GT pose and GNSS+IMU+Wheel sensor fusion.
// Uses rclcpp-free ac_core::PathFollower and drives ac_relay via /ac/drive/control + /ac/drive/command.

#include "coord_frames.hpp"
#include "path_follower.hpp"
#include "win_shm.hpp"

#include <ac_msgs/msg/drive_command.hpp>
#include <ac_msgs/msg/drive_state.hpp>
#include <ac_msgs/msg/vehicle_state.hpp>
#include <ac_msgs/srv/drive_control.hpp>

#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <std_msgs/msg/string.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

namespace {

double yaw_from_quat(double x, double y, double z, double w) {
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

class BaselineDriverNode : public rclcpp::Node {
public:
    BaselineDriverNode() : Node("baseline_driver_node") {
        pose_source_ = declare_parameter<std::string>("pose_source", "gnss_imu");
        auto_arm_ = declare_parameter<bool>("auto_arm", false);
        max_speed_mps_ = declare_parameter<double>("max_speed_mps", 12.0);
        max_lat_accel_ = declare_parameter<double>("max_lat_accel_mps2", 7.5);
        owner_ = declare_parameter<std::string>("owner", "baseline_driver");

        ac_core::PathFollowerConfig cfg{};
        cfg.max_speed_mps = max_speed_mps_;
        cfg.max_lat_accel_mps2 = max_lat_accel_;
        follower_.set_config(cfg);

        auto qos_rel = rclcpp::QoS(10).reliable();
        auto qos_tl = rclcpp::QoS(1).reliable().transient_local();
        auto qos_be = rclcpp::QoS(1).best_effort();

        pub_cmd_ = create_publisher<ac_msgs::msg::DriveCommand>("/ac/drive/command", qos_be);
        pub_overlay_ = create_publisher<nav_msgs::msg::Path>("/ac/overlay/path", qos_be);
        cli_arm_ = create_client<ac_msgs::srv::DriveControl>("/ac/drive/control");

        sub_cfg_ = create_subscription<std_msgs::msg::String>(
            "/ac/sensors/config", qos_tl,
            [this](const std_msgs::msg::String::SharedPtr msg) { on_sensors_config(*msg); });

        sub_path_ = create_subscription<nav_msgs::msg::Path>(
            "/ac/ground_truth/track_centerline", qos_tl,
            [this](const nav_msgs::msg::Path::SharedPtr msg) { on_track_path(*msg); });

        sub_gt_odom_ = create_subscription<nav_msgs::msg::Odometry>(
            "/ac/ground_truth/ego/odom", qos_rel,
            [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
                gt_x_ = msg->pose.pose.position.x;
                gt_y_ = msg->pose.pose.position.y;
                gt_yaw_ = yaw_from_quat(
                    msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
                    msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
                gt_speed_ = msg->twist.twist.linear.x;
                has_gt_pose_ = true;
            });

        sub_gnss_ = create_subscription<sensor_msgs::msg::NavSatFix>(
            "/ac/gnss/fix", qos_rel,
            [this](const sensor_msgs::msg::NavSatFix::SharedPtr msg) { on_gnss(*msg); });

        sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
            "/ac/imu/data_raw", qos_rel,
            [this](const sensor_msgs::msg::Imu::SharedPtr msg) { on_imu(*msg); });

        sub_wheel_odom_ = create_subscription<nav_msgs::msg::Odometry>(
            "/ac/wheels/odometry", qos_rel,
            [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
                wheel_vx_ = msg->twist.twist.linear.x;
                has_wheel_odom_ = true;
            });

        sub_vehicle_ = create_subscription<ac_msgs::msg::VehicleState>(
            "/ac/vehicle/state", qos_rel,
            [this](const ac_msgs::msg::VehicleState::SharedPtr msg) {
                current_gear_ = msg->gear;
                current_rpm_ = msg->rpm;
            });

        timer_ = create_wall_timer(std::chrono::milliseconds(10), [this]() { on_control_tick(); });

        RCLCPP_INFO(
            get_logger(),
            "baseline_driver_node ready | pose_source=%s | auto_arm=%s | max_speed=%.1f m/s",
            pose_source_.c_str(), auto_arm_ ? "true" : "false", max_speed_mps_);
    }

private:
    void on_sensors_config(const std_msgs::msg::String& msg) {
        try {
            const auto j = nlohmann::json::parse(msg.data);
            if (j.contains("projection")) {
                const auto& p = j["projection"];
                proj_.lat0 = p.value("lat0", proj_.lat0);
                proj_.lng0 = p.value("lng0", proj_.lng0);
                proj_.alt0 = p.value("alt0", proj_.alt0);
                proj_.mlat = p.value("mlat", proj_.mlat);
                proj_.mlng = p.value("mlng", proj_.mlng);
                has_proj_ = true;
            }
            if (j.contains("gnss") && j["gnss"].contains("mount_pos_base_m")) {
                const auto& m = j["gnss"]["mount_pos_base_m"];
                if (m.is_array() && m.size() >= 3) {
                    gnss_mount_base_ = {m[0].get<double>(), m[1].get<double>(), m[2].get<double>()};
                }
            }
            if (j.contains("vehicle")) {
                const auto& v = j["vehicle"];
                ac_core::PathFollowerConfig cfg{};
                cfg.wheelbase_m = v.value("wheelbase_m", 1.55);
                cfg.max_wheel_steer_rad = v.value("max_wheel_steer_deg", 24.0) * ac_core::kDegToRad;
                cfg.max_speed_mps = max_speed_mps_;
                cfg.max_lat_accel_mps2 = max_lat_accel_;
                cfg.gear_count = v.value("gear_count", 6);
                cfg.auto_shift = v.value("auto_shift", true);
                cfg.shift_up_rpm = v.value("shift_up_rpm", 11500.0);
                cfg.shift_down_rpm = v.value("shift_down_rpm", 6000.0);
                follower_.set_config(cfg);
            }
        } catch (...) {
        }
    }

    void on_track_path(const nav_msgs::msg::Path& msg) {
        if (msg.poses.size() < 2) return;
        std::vector<ac_core::Vec3> pts;
        pts.reserve(msg.poses.size());
        for (const auto& ps : msg.poses) {
            pts.push_back({ps.pose.position.x, ps.pose.position.y, ps.pose.position.z});
        }
        const double loop_dist = std::hypot(
            pts.front().x - pts.back().x, pts.front().y - pts.back().y);
        follower_.set_path(pts, loop_dist < 5.0);
        has_path_ = true;
        RCLCPP_INFO(get_logger(), "Loaded centerline (%zu pts, closed=%s)",
                    pts.size(), loop_dist < 5.0 ? "true" : "false");
    }

    void on_imu(const sensor_msgs::msg::Imu& msg) {
        imu_yaw_ = yaw_from_quat(msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w);
        imu_wz_ = msg.angular_velocity.z;
        const double t_s = static_cast<double>(msg.header.stamp.sec) + static_cast<double>(msg.header.stamp.nanosec) * 1e-9;
        if (has_fused_pose_ && last_imu_s_ > 0.0) {
            const double dt = t_s - last_imu_s_;
            if (dt > 0.0005 && dt < 0.2) {
                const double vx = has_wheel_odom_ ? wheel_vx_ : gt_speed_;
                fused_yaw_ = imu_yaw_;
                fused_x_ += vx * std::cos(fused_yaw_) * dt;
                fused_y_ += vx * std::sin(fused_yaw_) * dt;
            }
        }
        last_imu_s_ = t_s;
        has_imu_ = true;
    }

    void on_gnss(const sensor_msgs::msg::NavSatFix& msg) {
        if (!has_proj_ || !has_imu_) return;
        const auto gnss_enu = proj_.wgs84_to_enu(msg.latitude, msg.longitude, msg.altitude);
        // Remove GNSS antenna lever-arm offset back to base_link
        const double cy = std::cos(imu_yaw_);
        const double sy = std::sin(imu_yaw_);
        const double base_x = gnss_enu.x - (cy * gnss_mount_base_.x - sy * gnss_mount_base_.y);
        const double base_y = gnss_enu.y - (sy * gnss_mount_base_.x + cy * gnss_mount_base_.y);
        if (!has_fused_pose_) {
            fused_x_ = base_x;
            fused_y_ = base_y;
            fused_yaw_ = imu_yaw_;
            has_fused_pose_ = true;
        } else {
            // Complementary correction toward RTK GNSS fix
            constexpr double alpha = 0.65;
            fused_x_ = (1.0 - alpha) * fused_x_ + alpha * base_x;
            fused_y_ = (1.0 - alpha) * fused_y_ + alpha * base_y;
            fused_yaw_ = imu_yaw_;
        }
    }

    void maybe_request_arm() {
        if (!auto_arm_ || armed_epoch_ > 0 || arm_in_flight_) return;
        if (!cli_arm_->service_is_ready()) return;
        auto req = std::make_shared<ac_msgs::srv::DriveControl::Request>();
        req->owner = owner_;
        req->arm = true;
        req->axes = static_cast<uint8_t>(ac_ipc::kAxisSteer | ac_ipc::kAxisPedals | ac_ipc::kAxisGear);
        arm_in_flight_ = true;
        cli_arm_->async_send_request(
            req,
            [this](rclcpp::Client<ac_msgs::srv::DriveControl>::SharedFuture fut) {
                arm_in_flight_ = false;
                const auto res = fut.get();
                if (res && res->accepted) {
                    armed_epoch_ = res->epoch;
                    cmd_seq_ = 0;
                    RCLCPP_INFO(get_logger(), "Armed baseline_driver (epoch=%llu)",
                                static_cast<unsigned long long>(armed_epoch_));
                }
            });
    }

    void on_control_tick() {
        if (!has_path_) return;
        maybe_request_arm();

        double x = 0.0, y = 0.0, yaw = 0.0, speed = 0.0;
        if (pose_source_ == "gnss_imu") {
            if (!has_fused_pose_) return;
            x = fused_x_;
            y = fused_y_;
            yaw = fused_yaw_;
            speed = has_wheel_odom_ ? wheel_vx_ : gt_speed_;
        } else {
            if (!has_gt_pose_) return;
            x = gt_x_;
            y = gt_y_;
            yaw = gt_yaw_;
            speed = gt_speed_;
        }

        const auto out = follower_.compute(x, y, yaw, speed, 0.01, current_gear_, current_rpm_);

        if (armed_epoch_ > 0) {
            ac_msgs::msg::DriveCommand cmd{};
            cmd.owner = owner_;
            cmd.epoch = armed_epoch_;
            cmd.sequence = ++cmd_seq_;
            cmd.sent_steady_ns = ac_win::now_qpc_ns();
            cmd.axes = static_cast<uint8_t>(ac_ipc::kAxisSteer | ac_ipc::kAxisPedals | ac_ipc::kAxisGear);
            cmd.steering = out.steer_norm;
            cmd.throttle = out.throttle;
            cmd.brake = out.brake;
            cmd.clutch = out.clutch;
            cmd.requested_gear = static_cast<int8_t>(out.requested_gear);
            pub_cmd_->publish(cmd);
        }

        // Publish forward trajectory slice for in-game AC 3D overlay at 10 Hz
        if ((++tick_count_ % 10) == 0 && !follower_.waypoints().empty()) {
            nav_msgs::msg::Path ov{};
            ov.header.stamp = now();
            ov.header.frame_id = "world";
            const auto& wps = follower_.waypoints();
            const size_t n = wps.size();
            const size_t horizon = std::min<size_t>(40, n);
            ov.poses.reserve(horizon);
            for (size_t k = 0; k < horizon; ++k) {
                const size_t idx = (out.closest_index + k) % n;
                geometry_msgs::msg::PoseStamped ps{};
                ps.header = ov.header;
                ps.pose.position.x = wps[idx].pos.x;
                ps.pose.position.y = wps[idx].pos.y;
                ps.pose.position.z = wps[idx].pos.z;
                ps.pose.orientation.w = 1.0;
                ov.poses.push_back(ps);
            }
            pub_overlay_->publish(ov);
        }
    }

    std::string pose_source_;
    bool auto_arm_ = false;
    double max_speed_mps_ = 12.0;
    double max_lat_accel_ = 7.5;
    std::string owner_;

    ac_core::PathFollower follower_{};
    ac_core::GeoProjection proj_{};
    ac_core::Vec3 gnss_mount_base_{0.42, 0.0, 1.06};
    bool has_proj_ = false;
    bool has_path_ = false;

    bool has_gt_pose_ = false;
    double gt_x_ = 0.0, gt_y_ = 0.0, gt_yaw_ = 0.0, gt_speed_ = 0.0;

    bool has_imu_ = false;
    bool has_wheel_odom_ = false;
    bool has_fused_pose_ = false;
    double imu_yaw_ = 0.0, imu_wz_ = 0.0, last_imu_s_ = 0.0, wheel_vx_ = 0.0;
    double fused_x_ = 0.0, fused_y_ = 0.0, fused_yaw_ = 0.0;

    int32_t current_gear_ = 1;
    double current_rpm_ = 0.0;

    bool arm_in_flight_ = false;
    uint64_t armed_epoch_ = 0;
    uint64_t cmd_seq_ = 0;
    uint64_t tick_count_ = 0;

    rclcpp::Publisher<ac_msgs::msg::DriveCommand>::SharedPtr pub_cmd_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_overlay_;
    rclcpp::Client<ac_msgs::srv::DriveControl>::SharedPtr cli_arm_;

    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_cfg_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr sub_path_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_gt_odom_;
    rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr sub_gnss_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_wheel_odom_;
    rclcpp::Subscription<ac_msgs::msg::VehicleState>::SharedPtr sub_vehicle_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<BaselineDriverNode>());
    rclcpp::shutdown();
    return 0;
}
