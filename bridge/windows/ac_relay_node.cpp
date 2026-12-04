// Windows ROS 2 Jazzy relay node for AC-Autonomy-Lab.
// Bridges Local\AC_Autonomy_{State,Control,Overlay} + DX11 shared GPU textures to ROS 2 topics.

#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "depth_frame_tag.hpp"
#include "depth_lidar.hpp"
#include "gpu_texture_reader.hpp"
#include "producer_clock.hpp"
#include "sensor_synthesizer.hpp"
#include "sim_cmd_shm.hpp"
#include "sim_command_util.hpp"
#include "track_loader.hpp"
#include "win_shm.hpp"

#include <ac_msgs/msg/cone_array.hpp>
#include <ac_msgs/msg/drive_command.hpp>
#include <ac_msgs/msg/drive_state.hpp>
#include <ac_msgs/msg/sim_command_result.hpp>
#include <ac_msgs/msg/vehicle_state.hpp>
#include <ac_msgs/msg/wheel_state.hpp>
#include <ac_msgs/srv/drive_control.hpp>
#include <ac_msgs/srv/sim_command.hpp>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <timeapi.h>

namespace {

// Windows wakes timers only at the system timer resolution (default 15.6 ms), whatever period the
// rclcpp wall timer asks for: the relay then saw a new game frame 0-16 ms late (lat_game2: observation
// age median 9.1 ms, p90 15.3 ms). Request 1 ms for the lifetime of the process, and opt out of the
// Windows 11 power throttling that may ignore the request for background processes.
class TimerResolutionGuard {
public:
    explicit TimerResolutionGuard(UINT period_ms) : period_ms_(period_ms) {
#if defined(PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION)
        PROCESS_POWER_THROTTLING_STATE pt{};
        pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        pt.ControlMask = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        pt.StateMask = 0;  // 0 = do not ignore this process's timer-resolution request
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt));
#endif
        active_ = timeBeginPeriod(period_ms_) == TIMERR_NOERROR;
    }
    ~TimerResolutionGuard() {
        if (active_) timeEndPeriod(period_ms_);
    }
    TimerResolutionGuard(const TimerResolutionGuard&) = delete;
    TimerResolutionGuard& operator=(const TimerResolutionGuard&) = delete;
    bool active() const { return active_; }

private:
    UINT period_ms_;
    bool active_ = false;
};

std::string read_cstr(const char* buf, size_t max_len) {
    size_t n = 0;
    while (n < max_len && buf[n] != '\0') ++n;
    return std::string(buf, n);
}

builtin_interfaces::msg::Time stamp_from_us(uint64_t us) {
    builtin_interfaces::msg::Time t{};
    t.sec = static_cast<int32_t>(us / 1000000ULL);
    t.nanosec = static_cast<uint32_t>((us % 1000000ULL) * 1000ULL);
    return t;
}

visualization_msgs::msg::Marker make_cone_marker(
    int32_t id,
    const std::string& ns,
    const std::string& frame_id,
    const builtin_interfaces::msg::Time& stamp,
    const ac_core::Vec3& pos,
    ac_core::ConeColor color) {
    visualization_msgs::msg::Marker m{};
    m.header.stamp = stamp;
    m.header.frame_id = frame_id;
    m.ns = ns;
    m.id = id;
    m.type = visualization_msgs::msg::Marker::CYLINDER;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose.position.x = pos.x;
    m.pose.position.y = pos.y;
    m.pose.position.z = pos.z + 0.16;
    m.pose.orientation.w = 1.0;
    const bool big = (color == ac_core::ConeColor::OrangeLarge);
    m.scale.x = big ? 0.28 : 0.22;
    m.scale.y = big ? 0.28 : 0.22;
    m.scale.z = big ? 0.50 : 0.32;
    m.color.a = 0.95f;
    switch (color) {
        case ac_core::ConeColor::Blue:
            m.color.r = 0.10f; m.color.g = 0.40f; m.color.b = 1.00f;
            break;
        case ac_core::ConeColor::Yellow:
            m.color.r = 1.00f; m.color.g = 0.85f; m.color.b = 0.05f;
            break;
        case ac_core::ConeColor::OrangeSmall:
        case ac_core::ConeColor::OrangeLarge:
            m.color.r = 1.00f; m.color.g = 0.35f; m.color.b = 0.02f;
            break;
        default:
            m.color.r = 0.80f; m.color.g = 0.80f; m.color.b = 0.80f;
            break;
    }
    return m;
}

sensor_msgs::msg::PointCloud2 make_lidar_cloud(
    const std::vector<ac_core::LidarPoint>& pts,
    const std::string& frame_id,
    const builtin_interfaces::msg::Time& stamp) {
    sensor_msgs::msg::PointCloud2 msg{};
    msg.header.stamp = stamp;
    msg.header.frame_id = frame_id;
    msg.height = 1;
    msg.width = static_cast<uint32_t>(pts.size());
    msg.is_bigendian = false;
    msg.is_dense = true;

    auto add_field = [&](const char* name, uint32_t offset, uint8_t dt) {
        sensor_msgs::msg::PointField f{};
        f.name = name;
        f.offset = offset;
        f.datatype = dt;
        f.count = 1;
        msg.fields.push_back(f);
    };
    add_field("x", 0, sensor_msgs::msg::PointField::FLOAT32);
    add_field("y", 4, sensor_msgs::msg::PointField::FLOAT32);
    add_field("z", 8, sensor_msgs::msg::PointField::FLOAT32);
    add_field("range", 12, sensor_msgs::msg::PointField::FLOAT32);
    add_field("ring", 16, sensor_msgs::msg::PointField::UINT16);
    add_field("time", 20, sensor_msgs::msg::PointField::FLOAT32);  // s after the stamp (sweep), velodyne style

    msg.point_step = 24;
    msg.row_step = msg.point_step * msg.width;
    msg.data.resize(msg.row_step);
    for (size_t i = 0; i < pts.size(); ++i) {
        uint8_t* dst = msg.data.data() + i * msg.point_step;
        std::memcpy(dst + 0, &pts[i].x, 4);
        std::memcpy(dst + 4, &pts[i].y, 4);
        std::memcpy(dst + 8, &pts[i].z, 4);
        std::memcpy(dst + 12, &pts[i].range, 4);
        std::memcpy(dst + 16, &pts[i].ring, 2);
        dst[18] = 0;
        dst[19] = 0;
        std::memcpy(dst + 20, &pts[i].time, 4);
    }
    return msg;
}

class AcRelayNode : public rclcpp::Node {
public:
    explicit AcRelayNode(const std::filesystem::path& config_path)
        : Node("ac_relay") {
        load_config(config_path);

        std::string err;
        if (!state_shm_.open_or_create(ac_win::shm_name(ac_ipc::kShmNameState).c_str(), &err) ||
            !control_shm_.open_or_create(ac_win::shm_name(ac_ipc::kShmNameControl).c_str(), &err) ||
            !overlay_shm_.open_or_create(ac_win::shm_name(ac_ipc::kShmNameOverlay).c_str(), &err)) {
            throw std::runtime_error("Failed to open AC shared memory: " + err);
        }
        {
            const std::wstring state_name = ac_win::shm_name(ac_ipc::kShmNameState);
            if (state_name != ac_ipc::kShmNameState) {
                RCLCPP_WARN(get_logger(), "AC_AUTONOMY_SHM_NAMESPACE is set: using isolated mappings (%s), NOT the game's",
                            std::string(state_name.begin(), state_name.end()).c_str());
            }
        }
        // Sim-command channel is optional: without it the relay still bridges sensors and driving.
        if (!simcmd_shm_.open_or_create(ac_win::shm_name(ac_ipc::kShmNameSimCmd).c_str(), &err)) {
            RCLCPP_WARN(get_logger(), "Sim-command channel unavailable (%s); /ac/sim/command disabled", err.c_str());
        } else {
            seed_sim_command_ids();
            // The request extension (initial velocity, SET_VELOCITY): without it those requests are refused.
            if (!simcmd_ext_shm_.open_or_create(ac_win::shm_name(ac_ipc::kShmNameSimCmdExt).c_str(), &err)) {
                RCLCPP_WARN(get_logger(), "Sim-command extension unavailable (%s); no velocity teleports", err.c_str());
            } else {
                sim_ext_seq_ = std::max(simcmd_ext_shm_.get()->seq_begin, simcmd_ext_shm_.get()->seq_end);
                if (sim_ext_seq_ & 1u) ++sim_ext_seq_;
            }
        }

        // Standard QoS profiles
        auto qos_rel = rclcpp::QoS(10).reliable();
        auto qos_tl = rclcpp::QoS(1).reliable().transient_local();
        auto qos_be = rclcpp::QoS(2).best_effort();

        pub_clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", qos_rel);
        pub_tf_ = create_publisher<tf2_msgs::msg::TFMessage>("/tf", qos_rel);
        pub_tf_static_ = create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", qos_tl);
        pub_vehicle_ = create_publisher<ac_msgs::msg::VehicleState>("/ac/vehicle/state", qos_rel);
        pub_wheels_ = create_publisher<ac_msgs::msg::WheelState>("/ac/wheels/state", qos_rel);
        pub_wheel_odom_ = create_publisher<nav_msgs::msg::Odometry>("/ac/wheels/odometry", qos_rel);
        pub_imu_ = create_publisher<sensor_msgs::msg::Imu>("/ac/imu/data_raw", qos_rel);
        pub_gnss_ = create_publisher<sensor_msgs::msg::NavSatFix>("/ac/gnss/fix", qos_rel);
        pub_gnss_vel_ = create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>("/ac/gnss/vel", qos_rel);
        pub_gt_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("/ac/ground_truth/ego/pose", qos_rel);
        pub_gt_odom_ = create_publisher<nav_msgs::msg::Odometry>("/ac/ground_truth/ego/odom", qos_rel);
        pub_track_path_ = create_publisher<nav_msgs::msg::Path>("/ac/ground_truth/track_centerline", qos_tl);
        pub_gt_cones_ = create_publisher<ac_msgs::msg::ConeArray>("/ac/ground_truth/cones", qos_tl);
        pub_gt_cone_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>("/ac/ground_truth/cone_markers", qos_tl);
        pub_det_cones_ = create_publisher<ac_msgs::msg::ConeArray>("/ac/sensing/cones", qos_be);
        pub_det_cone_truth_ = create_publisher<ac_msgs::msg::ConeArray>("/ac/debug/cone_detection_truth", qos_be);
        pub_det_cone_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>("/ac/sensing/cone_markers", qos_be);
        pub_drive_state_ = create_publisher<ac_msgs::msg::DriveState>("/ac/drive/state", qos_rel);
        pub_sensors_cfg_ = create_publisher<std_msgs::msg::String>("/ac/sensors/config", qos_tl);
        pub_diag_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", qos_rel);
        pub_sim_result_ = create_publisher<ac_msgs::msg::SimCommandResult>(
            "/ac/sim/command_result", rclcpp::QoS(20).reliable());
        pub_sim_caps_ = create_publisher<std_msgs::msg::String>("/ac/sim/capabilities", qos_tl);

        // Camera & LiDAR publishers based on active preset
        setup_sensor_publishers();

        sub_cmd_ = create_subscription<ac_msgs::msg::DriveCommand>(
            "/ac/drive/command", rclcpp::QoS(1).best_effort(),
            [this](const ac_msgs::msg::DriveCommand::SharedPtr msg) { on_drive_command(*msg); });

        sub_overlay_ = create_subscription<nav_msgs::msg::Path>(
            "/ac/overlay/path", qos_be,
            [this](const nav_msgs::msg::Path::SharedPtr msg) { on_overlay_path(*msg); });

        srv_drive_ctrl_ = create_service<ac_msgs::srv::DriveControl>(
            "/ac/drive/control",
            [this](
                const std::shared_ptr<ac_msgs::srv::DriveControl::Request> req,
                std::shared_ptr<ac_msgs::srv::DriveControl::Response> res) {
                on_drive_control(req, res);
            });

        srv_sim_cmd_ = create_service<ac_msgs::srv::SimCommand>(
            "/ac/sim/command",
            [this](
                const std::shared_ptr<ac_msgs::srv::SimCommand::Request> req,
                std::shared_ptr<ac_msgs::srv::SimCommand::Response> res) {
                on_sim_command(*req, *res);
            });

        publish_static_tf();
        publish_sensors_config_json();
        push_sensor_rig_to_shm(true);

        // Poll the state mapping at poll_hz (default 1 kHz; needs the 1 ms timer resolution set in main)
        // and publish a new game frame as soon as it is seen. publish_hz caps the publish rate: a frame
        // that arrives sooner than 0.9/publish_hz after the last published one waits for a later poll
        // (0.9: frame-time jitter at a game rate equal to publish_hz must not delay frames).
        const auto poll_period = std::chrono::microseconds(
            static_cast<int64_t>(1e6 / std::clamp(poll_hz_, 50.0, 4000.0)));
        min_publish_interval_ns_ = publish_hz_ > 0.0 ? static_cast<uint64_t>(0.9e9 / publish_hz_) : 0;
        timer_ = create_wall_timer(poll_period, [this]() { on_tick(); });

        RCLCPP_INFO(
            get_logger(),
            "ac_relay ready | preset=%s | tracks_dir=%s | publish_hz=%.0f (cap) | poll_hz=%.0f",
            preset_.preset_id.c_str(),
            tracks_dir_.string().c_str(),
            publish_hz_,
            poll_hz_);
    }

private:
    struct CameraPubs {
        size_t slot_index = 0;
        ac_core::CameraMountConfig cfg{};
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr rgb;
        rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr preview;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth;
        rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info;
        uint64_t last_frame_id = 0;
        uint64_t last_preview_ns = 0;
        ac_ipc::DepthStampTracker depth_tag{};
    };

    struct LidarPubs {
        ac_core::LidarMountConfig cfg{};
        size_t source_cam_idx = 0;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr preview;
        // Rotating column LiDAR (cfg.columns_per_rev > 0): every source camera's newest depth, pushed into the
        // assembler once all of them have a new frame.
        std::vector<size_t> src_idx;
        std::shared_ptr<ac_core::RotatingLidar> rot;
        std::vector<std::vector<float>> depth;
        std::vector<uint64_t> depth_us;
        std::vector<bool> fresh;
        uint64_t scans = 0;
        uint64_t frames_in_scans = 0;
        double max_residual_s = 0.0;
        bool wanted() const {
            return points->get_subscription_count() > 0 || preview->get_subscription_count() > 0;
        }
    };

    void load_config(const std::filesystem::path& config_path) {
        presets_dir_ = "bridge/presets";
        tracks_dir_ = "tracks";
        std::string preset_name = "fsk_e_m17c";

        if (std::filesystem::exists(config_path)) {
            std::ifstream in(config_path);
            nlohmann::json j;
            in >> j;
            preset_name = j.value("preset", preset_name);
            auto_match_car_preset_ = j.value("auto_match_car_preset", true);
            sensor_mount_variant_ = j.value("sensor_mount_variant", sensor_mount_variant_);
            presets_dir_ = j.value("presets_dir", presets_dir_.string());
            tracks_dir_ = j.value("tracks_dir", tracks_dir_.string());
            gt_localization_tf_ = j.value("gt_localization_tf", true);
            publish_hz_ = j.value("publish_hz", 100.0);
            poll_hz_ = j.value("poll_hz", 1000.0);
            max_command_age_ms_ = j.value("max_command_age_ms", 50.0);
            lease_timeout_ms_ = j.value("lease_timeout_ms", 200u);
            enable_gpu_cameras_ = j.value("enable_gpu_cameras", true);
            enable_sensor_noise_ = j.value("enable_sensor_noise", true);
        }

        const auto preset_file = presets_dir_ / (preset_name + ".json");
        std::string err;
        if (!ac_core::load_rig_preset(preset_file, preset_, &err, sensor_mount_variant_)) {
            RCLCPP_WARN(get_logger(), "Could not load preset %s (%s); using built-in defaults",
                        preset_file.string().c_str(), err.c_str());
        } else if (!err.empty()) {
            RCLCPP_WARN(get_logger(), "Preset %s: %s", preset_file.string().c_str(), err.c_str());
        }
        synth_ = std::make_unique<ac_core::SensorSynthesizer>(preset_, enable_sensor_noise_, 42);
    }

    void setup_sensor_publishers() {
        cam_pubs_.clear();
        lidar_pubs_.clear();
        auto qos_be = rclcpp::QoS(2).best_effort();

        const size_t n_cams = std::min(preset_.cameras.size(), ac_ipc::kMaxCameras);
        for (size_t i = 0; i < n_cams; ++i) {
            const auto& c = preset_.cameras[i];
            if (!c.enabled) continue;
            CameraPubs cp{};
            cp.slot_index = i;
            cp.cfg = c;
            const std::string base = "/ac/camera/" + c.name;
            cp.rgb = create_publisher<sensor_msgs::msg::Image>(base + "/image_raw", qos_be);
            cp.preview = create_publisher<sensor_msgs::msg::CompressedImage>(base + "/preview/image/compressed", qos_be);
            cp.depth = create_publisher<sensor_msgs::msg::Image>(base + "/depth/image_raw", qos_be);
            cp.info = create_publisher<sensor_msgs::msg::CameraInfo>(base + "/camera_info", qos_be);
            cam_pubs_.push_back(cp);
        }

        for (const auto& l : preset_.lidars) {
            if (!l.enabled) continue;
            if (l.columns_per_rev > 0) {
                setup_rotating_lidar(l, qos_be);
                continue;
            }
            for (size_t i = 0; i < cam_pubs_.size(); ++i) {
                if (cam_pubs_[i].cfg.name == l.source_camera) {
                    LidarPubs lp{};
                    lp.cfg = l;
                    lp.source_cam_idx = i;
                    const std::string base = "/ac/lidar/" + l.name;
                    lp.points = create_publisher<sensor_msgs::msg::PointCloud2>(base + "/points", qos_be);
                    lp.preview = create_publisher<sensor_msgs::msg::PointCloud2>(base + "/preview/points", qos_be);
                    lidar_pubs_.push_back(lp);
                    break;
                }
            }
        }
    }

    // The rotating column LiDAR of a preset entry with columns_per_rev (e.g. fsk_e_ucm2016 variant lidar20): the
    // source cameras must be co-located with the LiDAR mount; their axes relative to it give the ray tables.
    void setup_rotating_lidar(const ac_core::LidarMountConfig& l, const rclcpp::QoS& qos) {
        LidarPubs lp{};
        lp.cfg = l;
        std::vector<ac_core::LidarSourceCamera> cams;
        const auto lidar_axes = ac_core::basis_from_rpy_deg(l.mount_rpy_deg.x, l.mount_rpy_deg.y, l.mount_rpy_deg.z);
        for (const auto& name : l.source_cameras) {
            bool found = false;
            for (size_t i = 0; i < cam_pubs_.size(); ++i) {
                const auto& c = cam_pubs_[i].cfg;
                if (c.name != name) continue;
                found = true;
                if (ac_core::norm(c.mount_pos_base_m - l.mount_pos_base_m) > 0.01) {
                    RCLCPP_WARN(get_logger(), "LiDAR %s: camera %s is not at the LiDAR mount (parallax)",
                                l.name.c_str(), name.c_str());
                }
                const auto b = ac_core::basis_from_rpy_deg(c.mount_rpy_deg.x, c.mount_rpy_deg.y, c.mount_rpy_deg.z);
                ac_core::LidarSourceCamera sc{c.width, c.height, c.fov_deg, {}};
                sc.axes_in_lidar = {lidar_axes.to_local(b.fwd), lidar_axes.to_local(b.left), lidar_axes.to_local(b.up)};
                cams.push_back(sc);
                lp.src_idx.push_back(i);
            }
            if (!found) {
                RCLCPP_WARN(get_logger(), "LiDAR %s: source camera %s missing or disabled (max %zu cameras); LiDAR off",
                            l.name.c_str(), name.c_str(), ac_ipc::kMaxCameras);
                return;
            }
        }
        lp.rot = std::make_shared<ac_core::RotatingLidar>();
        std::string err;
        if (!lp.rot->configure(l, cams, &err)) {
            RCLCPP_WARN(get_logger(), "LiDAR %s: %s; LiDAR off", l.name.c_str(), err.c_str());
            return;
        }
        lp.source_cam_idx = lp.src_idx.front();
        lp.depth.resize(cams.size());
        lp.depth_us.assign(cams.size(), 0);
        lp.fresh.assign(cams.size(), false);
        const std::string base = "/ac/lidar/" + l.name;
        lp.points = create_publisher<sensor_msgs::msg::PointCloud2>(base + "/points", qos);
        lp.preview = create_publisher<sensor_msgs::msg::PointCloud2>(base + "/preview/points", qos);
        RCLCPP_INFO(get_logger(), "LiDAR %s: rotating, %u columns / %.0f ms, %u rings, %u columns in [%.0f, %.0f] deg "
                    "from %zu cameras", l.name.c_str(), l.columns_per_rev, 1e3 * l.scan_period_s, l.rings,
                    lp.rot->sector_columns(), l.az_min_deg, l.az_max_deg, cams.size());
        lidar_pubs_.push_back(lp);
    }

    void publish_static_tf() {
        tf2_msgs::msg::TFMessage msg{};
        const auto stamp = now();

        auto add_tf = [&](const std::string& parent, const std::string& child,
                          const ac_core::Vec3& t, const ac_core::Quat& q) {
            geometry_msgs::msg::TransformStamped ts{};
            ts.header.stamp = stamp;
            ts.header.frame_id = parent;
            ts.child_frame_id = child;
            ts.transform.translation.x = t.x;
            ts.transform.translation.y = t.y;
            ts.transform.translation.z = t.z;
            ts.transform.rotation.x = q.x;
            ts.transform.rotation.y = q.y;
            ts.transform.rotation.z = q.z;
            ts.transform.rotation.w = q.w;
            msg.transforms.push_back(ts);
        };

        add_tf("base_link", preset_.imu.frame_id, preset_.imu.mount_pos_base_m,
               ac_core::quat_from_rpy_deg(
                   preset_.imu.mount_rpy_deg.x, preset_.imu.mount_rpy_deg.y, preset_.imu.mount_rpy_deg.z));

        add_tf("base_link", preset_.gnss.frame_id, preset_.gnss.mount_pos_base_m, {0, 0, 0, 1});

        const auto q_opt = ac_core::quat_flu_to_optical();
        for (const auto& cp : cam_pubs_) {
            const std::string link = "camera_" + cp.cfg.name + "_link";
            const auto q_mount = ac_core::quat_from_rpy_deg(
                cp.cfg.mount_rpy_deg.x, cp.cfg.mount_rpy_deg.y, cp.cfg.mount_rpy_deg.z);
            add_tf("base_link", link, cp.cfg.mount_pos_base_m, q_mount);
            add_tf(link, cp.cfg.frame_id, {0, 0, 0}, q_opt);
        }

        for (const auto& lp : lidar_pubs_) {
            if (lp.cfg.has_mount) {
                add_tf("base_link", lp.cfg.frame_id, lp.cfg.mount_pos_base_m,
                       ac_core::quat_from_rpy_deg(lp.cfg.mount_rpy_deg.x, lp.cfg.mount_rpy_deg.y, lp.cfg.mount_rpy_deg.z));
                continue;
            }
            const auto& src_cam = cam_pubs_[lp.source_cam_idx].cfg;
            const auto q_mount = ac_core::quat_from_rpy_deg(
                src_cam.mount_rpy_deg.x, src_cam.mount_rpy_deg.y, src_cam.mount_rpy_deg.z);
            add_tf("base_link", lp.cfg.frame_id, src_cam.mount_pos_base_m, q_mount);
        }

        pub_tf_static_->publish(msg);
    }

    void publish_sensors_config_json() {
        nlohmann::json j;
        j["preset_id"] = preset_.preset_id;
        j["car_id"] = active_car_id_.empty() ? preset_.car_id : active_car_id_;
        j["track_id"] = active_track_id_;
        j["vehicle"] = {
            {"wheelbase_m", preset_.vehicle.wheelbase_m},
            {"max_wheel_steer_deg", preset_.vehicle.max_wheel_steer_deg},
            {"steer_lock_deg", preset_.vehicle.steer_lock_deg},
            {"gear_count", preset_.vehicle.gear_count},
            {"auto_shift", preset_.vehicle.auto_shift},
            {"shift_up_rpm", preset_.vehicle.shift_up_rpm},
            {"shift_down_rpm", preset_.vehicle.shift_down_rpm},
        };
        const auto& p = synth_->projection();
        j["projection"] = {
            {"lat0", p.lat0}, {"lng0", p.lng0}, {"alt0", p.alt0},
            {"mlat", p.mlat}, {"mlng", p.mlng},
        };
        j["imu"] = {
            {"frame_id", preset_.imu.frame_id},
            {"mount_pos_base_m", {preset_.imu.mount_pos_base_m.x, preset_.imu.mount_pos_base_m.y, preset_.imu.mount_pos_base_m.z}},
        };
        j["gnss"] = {
            {"frame_id", preset_.gnss.frame_id},
            {"mount_pos_base_m", {preset_.gnss.mount_pos_base_m.x, preset_.gnss.mount_pos_base_m.y, preset_.gnss.mount_pos_base_m.z}},
            {"rate_hz", preset_.gnss.rate_hz},
        };
        // Camera / depth / LiDAR headers carry the render time (state stamp - AcCameraStreamSlot.capture_age_us).
        j["camera_stamp"] = "capture";
        j["sensor_mount_variant"] = preset_.mount_variant;
        j["sensor_mount_variants"] = preset_.mount_variants;
        nlohmann::json lidars = nlohmann::json::array();
        for (const auto& lp : lidar_pubs_) {
            nlohmann::json e = {{"name", lp.cfg.name}, {"frame_id", lp.cfg.frame_id},
                                {"scan_period_s", lp.cfg.scan_period_s}, {"self_mask", lp.cfg.self_mask},
                                {"time_field", "time"}, {"rings", lp.cfg.rings},
                                {"min_elev_deg", lp.cfg.min_elev_deg}, {"max_elev_deg", lp.cfg.max_elev_deg}};
            if (lp.rot) {
                // docs/17 section 11: stamp = revolution start, time = s after it; column c at azimuth
                // 180 - c * 360 / columns_per_rev deg (clockwise from above), only [az_min_deg, az_max_deg]
                e["model"] = "rotating_columns";
                e["columns_per_rev"] = lp.cfg.columns_per_rev;
                e["az_min_deg"] = lp.cfg.az_min_deg;
                e["az_max_deg"] = lp.cfg.az_max_deg;
                e["column0_az_deg"] = 180.0;
                e["rotation"] = "cw";
                e["stamp"] = "revolution_start";
                e["ring0"] = "lowest";
                e["source_cameras"] = lp.cfg.source_cameras;
            }
            lidars.push_back(e);
        }
        j["lidars"] = lidars;
        std_msgs::msg::String msg{};
        msg.data = j.dump();
        pub_sensors_cfg_->publish(msg);
    }

    void push_sensor_rig_to_shm(bool force_seq_bump) {
        auto* ctl = control_shm_.get();
        if (!ctl) return;

        bool demand_changed = force_seq_bump;
        std::array<bool, ac_ipc::kMaxCameras> want_rgb{};
        std::array<bool, ac_ipc::kMaxCameras> want_depth{};

        if (enable_gpu_cameras_) {
            for (size_t i = 0; i < cam_pubs_.size() && i < ac_ipc::kMaxCameras; ++i) {
                const auto& cp = cam_pubs_[i];
                want_rgb[i] = (cp.rgb->get_subscription_count() > 0 || cp.preview->get_subscription_count() > 0);
                want_depth[i] = (cp.depth->get_subscription_count() > 0);
            }
            for (const auto& lp : lidar_pubs_) {
                if (lp.points->get_subscription_count() > 0 || lp.preview->get_subscription_count() > 0) {
                    want_depth[lp.source_cam_idx] = true;
                    for (const size_t k : lp.src_idx) want_depth[k] = true;
                }
            }
        }

        if (want_rgb != last_want_rgb_ || want_depth != last_want_depth_) {
            last_want_rgb_ = want_rgb;
            last_want_depth_ = want_depth;
            demand_changed = true;
        }

        const uint64_t hb = ac_win::now_qpc_ns();
        if (!demand_changed && (hb - last_cfg_heartbeat_ns_) < 250000000ULL) {
            return;
        }
        last_cfg_heartbeat_ns_ = hb;

        cfg_seq_ += 1;
        ctl->cfg_seq_begin = cfg_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->magic = ac_ipc::kMagicControl;
        ctl->abi_version = ac_ipc::kAbiVersion;
        ctl->relay_heartbeat_qpc_ns = hb;
        ctl->show_sensor_mounts_3d = preset_.show_mounts_3d ? 1u : 0u;
        ctl->camera_count = static_cast<uint32_t>(std::min(cam_pubs_.size(), ac_ipc::kMaxCameras));

        for (size_t i = 0; i < ac_ipc::kMaxCameras; ++i) {
            auto& dst = ctl->cameras[i];
            std::memset(&dst, 0, sizeof(dst));
            if (i < cam_pubs_.size()) {
                const auto& c = cam_pubs_[i].cfg;
                std::strncpy(dst.name, c.name.c_str(), sizeof(dst.name) - 1);
                dst.enabled = c.enabled ? 1u : 0u;
                dst.want_rgb = want_rgb[i] ? 1u : 0u;
                dst.want_depth = want_depth[i] ? 1u : 0u;
                dst.width = c.width;
                dst.height = c.height;
                dst.fov_deg = c.fov_deg;
                dst.near_m = c.near_m;
                dst.far_m = c.far_m;
                dst.target_hz = c.target_hz;
                dst.mount_pos_base_m[0] = c.mount_pos_base_m.x;
                dst.mount_pos_base_m[1] = c.mount_pos_base_m.y;
                dst.mount_pos_base_m[2] = c.mount_pos_base_m.z;
                dst.mount_rpy_deg[0] = c.mount_rpy_deg.x;
                dst.mount_rpy_deg[1] = c.mount_rpy_deg.y;
                dst.mount_rpy_deg[2] = c.mount_rpy_deg.z;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        cfg_seq_ += 1;
        ctl->cfg_seq_end = cfg_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->cfg_seq_begin = cfg_seq_;
    }

    void maybe_switch_car_and_track(const ac_ipc::AcStateShm& st) {
        const std::string car_id = read_cstr(st.car_id, sizeof(st.car_id));
        const std::string track_id = read_cstr(st.track_id, sizeof(st.track_id));

        if (!car_id.empty() && car_id != active_car_id_) {
            active_car_id_ = car_id;
            if (auto_match_car_preset_) {
                for (const auto& entry : std::filesystem::directory_iterator(presets_dir_)) {
                    if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
                    ac_core::RigPreset cand{};
                    std::string verr;
                    if (ac_core::load_rig_preset(entry.path(), cand, &verr, sensor_mount_variant_) &&
                        cand.car_id == car_id) {
                        preset_ = cand;
                        synth_ = std::make_unique<ac_core::SensorSynthesizer>(preset_, enable_sensor_noise_, 42);
                        if (has_track_ && track_.has_projection) {
                            synth_->set_track_projection(track_.projection);
                        }
                        // The camera / LiDAR rig follows the new preset: publishers, tf_static and the
                        // rig pushed to the app (it re-renders from the new mounts).
                        setup_sensor_publishers();
                        publish_static_tf();
                        push_sensor_rig_to_shm(true);
                        if (!verr.empty()) {
                            RCLCPP_WARN(get_logger(), "Preset %s: %s", preset_.preset_id.c_str(), verr.c_str());
                        }
                        RCLCPP_INFO(get_logger(), "Auto-matched car '%s' -> preset '%s'",
                                    car_id.c_str(), preset_.preset_id.c_str());
                        break;
                    }
                }
            }
            publish_sensors_config_json();
        }

        // Track id as ac.getTrackFullID('-'): "<track>-<layout>" for tracks with layouts. The GT JSON is looked
        // up under that id first, then under the bare track id (single-layout tracks, older JSON names).
        const std::string layout = read_cstr(st.track_layout, sizeof(st.track_layout));
        const std::string full_id = layout.empty() ? track_id : track_id + "-" + layout;
        if (!track_id.empty() && full_id != requested_track_id_) {
            requested_track_id_ = full_id;
            active_track_id_ = full_id;
            std::string err;
            ac_core::TrackMap loaded{};
            bool found = ac_core::find_and_load_track_map(tracks_dir_, full_id, loaded, &err);
            if (!found && full_id != track_id) {
                std::string err2;
                found = ac_core::find_and_load_track_map(tracks_dir_, track_id, loaded, &err2);
                if (found) active_track_id_ = track_id;
            }
            if (found) {
                track_ = std::move(loaded);
                has_track_ = true;
                if (track_.has_projection) {
                    synth_->set_track_projection(track_.projection);
                }
                publish_track_gt();
                publish_sensors_config_json();
                RCLCPP_INFO(get_logger(), "Loaded track GT '%s' (%zu cones, %zu centerline pts)",
                            track_.name.c_str(), track_.cones.size(), track_.centerline.size());
            } else {
                has_track_ = false;
                RCLCPP_WARN(get_logger(), "No track GT JSON for '%s' (%s)", full_id.c_str(), err.c_str());
            }
        }
    }

    void publish_track_gt() {
        if (!has_track_) return;
        const auto stamp = stamp_from_us(last_sim_us_);

        nav_msgs::msg::Path path{};
        path.header.stamp = stamp;
        path.header.frame_id = "world";
        path.poses.reserve(track_.centerline.size());
        for (const auto& cp : track_.centerline) {
            geometry_msgs::msg::PoseStamped ps{};
            ps.header = path.header;
            ps.pose.position.x = cp.pos_enu.x;
            ps.pose.position.y = cp.pos_enu.y;
            ps.pose.position.z = cp.pos_enu.z;
            ps.pose.orientation.w = 1.0;
            path.poses.push_back(ps);
        }
        pub_track_path_->publish(path);

        ac_msgs::msg::ConeArray cones{};
        cones.header.stamp = stamp;
        cones.header.frame_id = "world";
        visualization_msgs::msg::MarkerArray markers{};
        cones.cones.reserve(track_.cones.size());
        markers.markers.reserve(track_.cones.size());

        for (size_t i = 0; i < track_.cones.size(); ++i) {
            const auto& tc = track_.cones[i];
            ac_msgs::msg::Cone c{};
            c.id = tc.id;
            c.color = static_cast<uint8_t>(tc.color);
            c.position.x = tc.pos_enu.x;
            c.position.y = tc.pos_enu.y;
            c.position.z = tc.pos_enu.z;
            c.confidence = 1.0f;
            cones.cones.push_back(c);
            markers.markers.push_back(
                make_cone_marker(static_cast<int32_t>(i), "gt_cones", "world", stamp, tc.pos_enu, tc.color));
        }
        pub_gt_cones_->publish(cones);
        pub_gt_cone_markers_->publish(markers);
    }

    void publish_gpu_sensors(const ac_ipc::AcStateShm& st, const ac_core::SynthesizedFrame& frame) {
        if (!enable_gpu_cameras_) return;
        // Body twist for the LiDAR sweep: velocity of the AC car reference point (vel_ac) and where that point
        // sits in base_link.
        const ac_core::Vec3 r_ref = frame.ego_pose.basis.to_local(ac_core::ac_to_enu(st.pos_ac) - frame.ego_pose.pos);

        std::vector<uint8_t> rgb_buf;
        std::vector<float> depth_buf;
        const uint64_t now_ns = ac_win::now_qpc_ns();

        for (size_t i = 0; i < cam_pubs_.size() && i < ac_ipc::kMaxCameras; ++i) {
            auto& cp = cam_pubs_[i];
            const auto& slot = st.cameras[i];
            if (!slot.enabled || slot.frame_id == 0 || slot.frame_id == cp.last_frame_id) continue;
            cp.last_frame_id = slot.frame_id;
            const uint64_t capture_us = ac_core::capture_stamp_us(frame.stamp_us, slot.capture_age_us);
            const auto stamp = stamp_from_us(capture_us);

            const bool need_rgb = cp.rgb->get_subscription_count() > 0;
            const bool need_preview = cp.preview->get_subscription_count() > 0;
            bool need_depth = cp.depth->get_subscription_count() > 0;
            for (const auto& lp : lidar_pubs_) {
                if (!lp.wanted()) continue;
                if (lp.source_cam_idx == i) need_depth = true;
                for (const size_t k : lp.src_idx) need_depth = need_depth || k == i;
            }

            if (cp.info->get_subscription_count() > 0 && slot.width > 0 && slot.height > 0) {
                sensor_msgs::msg::CameraInfo ci{};
                ci.header.stamp = stamp;
                ci.header.frame_id = cp.cfg.frame_id;
                ci.width = slot.width;
                ci.height = slot.height;
                const double fy = 0.5 * slot.height / std::tan(0.5 * slot.fov_deg * ac_core::kDegToRad);
                const double fx = fy;
                const double cx = 0.5 * slot.width;
                const double cy = 0.5 * slot.height;
                ci.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
                ci.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                ci.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};
                cp.info->publish(ci);
            }

            if ((need_rgb || need_preview) && slot.rgb_shared_handle != 0) {
                uint32_t w = 0, h = 0;
                std::string err;
                if (gpu_reader_.read_rgba_as_rgb8(slot.rgb_shared_handle, st.producer_pid, w, h, rgb_buf, &err)) {
                    if (need_rgb) {
                        sensor_msgs::msg::Image img{};
                        img.header.stamp = stamp;
                        img.header.frame_id = cp.cfg.frame_id;
                        img.width = w;
                        img.height = h;
                        img.encoding = "rgb8";
                        img.step = w * 3;
                        img.data = rgb_buf;
                        cp.rgb->publish(img);
                    }
                    if (need_preview) {
                        const uint64_t preview_period_ns = static_cast<uint64_t>(1e9 / std::max(1.0f, cp.cfg.preview_hz));
                        if (now_ns - cp.last_preview_ns >= preview_period_ns) {
                            cp.last_preview_ns = now_ns;
                            sensor_msgs::msg::CompressedImage jpeg{};
                            jpeg.header.stamp = stamp;
                            jpeg.header.frame_id = cp.cfg.frame_id;
                            jpeg.format = "jpeg";
                            if (ac_win::GpuTextureReader::encode_rgb8_to_jpeg(
                                    rgb_buf.data(), w, h, true, 0.78f, jpeg.data)) {
                                cp.preview->publish(jpeg);
                            }
                        }
                    }
                }
            }

            if (need_depth && slot.depth_shared_handle != 0) {
                uint32_t w = 0, h = 0;
                std::string err;
                if (gpu_reader_.read_r32f_depth(slot.depth_shared_handle, st.producer_pid, w, h, depth_buf, &err)) {
                    // EXT(CSP): the app's shared texture has no cross-process GPU sync; the read may hold another
                    // render than the announced one, so the stamp is the render time tagged in its pixels.
                    uint64_t depth_us = capture_us;
                    auto& tr = cp.depth_tag;
                    const uint64_t n0 = tr.tagged();
                    if (!tr.stamp(depth_buf.data(), w, h, slot.frame_id, capture_us, depth_us)) {
                        continue;
                    }
                    if (tr.tagged() != n0 && tr.tagged() % 1200 == 0) {
                        RCLCPP_INFO(get_logger(),
                                    "depth %s: read = announced frame %llu, next %llu, previous %llu, other %llu; "
                                    "repeats %llu, torn %llu; mean (pixel stamp - announced) %.2f ms",
                                    cp.cfg.name.c_str(), static_cast<unsigned long long>(tr.same),
                                    static_cast<unsigned long long>(tr.newer), static_cast<unsigned long long>(tr.older),
                                    static_cast<unsigned long long>(tr.other), static_cast<unsigned long long>(tr.repeats),
                                    static_cast<unsigned long long>(tr.torn), tr.mean_offset_ms());
                    }
                    const auto depth_stamp = stamp_from_us(depth_us);
                    if (cp.depth->get_subscription_count() > 0) {
                        sensor_msgs::msg::Image dimg{};
                        dimg.header.stamp = depth_stamp;
                        dimg.header.frame_id = cp.cfg.frame_id;
                        dimg.width = w;
                        dimg.height = h;
                        dimg.encoding = "32FC1";
                        dimg.step = w * 4;
                        dimg.data.resize(depth_buf.size() * sizeof(float));
                        std::memcpy(dimg.data.data(), depth_buf.data(), dimg.data.size());
                        cp.depth->publish(dimg);
                    }
                    for (auto& lp : lidar_pubs_) {
                        if (lp.rot) {
                            for (size_t k = 0; k < lp.src_idx.size(); ++k) {
                                if (lp.src_idx[k] != i || w != cp.cfg.width || h != cp.cfg.height) continue;
                                lp.depth[k] = depth_buf;
                                lp.depth_us[k] = depth_us;
                                lp.fresh[k] = true;
                            }
                            continue;
                        }
                        if (lp.source_cam_idx != i) continue;
                        const auto sweep = ac_core::make_sweep_context(
                            cp.cfg.mount_pos_base_m, cp.cfg.mount_rpy_deg, frame.vel_base, r_ref, frame.omega_base);
                        if (lp.points->get_subscription_count() > 0) {
                            auto pts = ac_core::sample_lidar_from_depth(
                                depth_buf.data(), w, h, slot.fov_deg, lp.cfg, 1, &sweep);
                            lp.points->publish(make_lidar_cloud(pts, lp.cfg.frame_id, depth_stamp));
                        }
                        if (lp.preview->get_subscription_count() > 0) {
                            auto pts = ac_core::sample_lidar_from_depth(
                                depth_buf.data(), w, h, slot.fov_deg, lp.cfg, lp.cfg.preview_stride, &sweep);
                            lp.preview->publish(make_lidar_cloud(pts, lp.cfg.frame_id, depth_stamp));
                        }
                    }
                }
            }
        }
        publish_rotating_lidars(frame, r_ref);
    }

    // One push per game frame once every source camera of a rotating LiDAR has a new depth frame; a completed
    // revolution is published (stamp = revolution start, per-point time after it).
    void publish_rotating_lidars(const ac_core::SynthesizedFrame& frame, const ac_core::Vec3& r_ref) {
        for (auto& lp : lidar_pubs_) {
            if (!lp.rot || !lp.wanted()) continue;
            if (std::find(lp.fresh.begin(), lp.fresh.end(), false) != lp.fresh.end()) continue;
            std::vector<const float*> ptrs;
            for (const auto& d : lp.depth) ptrs.push_back(d.data());
            std::fill(lp.fresh.begin(), lp.fresh.end(), false);
            const auto sweep = ac_core::make_sweep_context(lp.cfg.mount_pos_base_m, lp.cfg.mount_rpy_deg,
                                                           frame.vel_base, r_ref, frame.omega_base);
            ac_core::RotatingScan scan{};
            if (!lp.rot->push_frame(ptrs, lp.depth_us, &sweep, scan)) continue;
            lp.scans += 1;
            lp.frames_in_scans += scan.frames_used;
            lp.max_residual_s = std::max(lp.max_residual_s, scan.max_residual_s);
            const auto stamp = stamp_from_us(scan.stamp_us);
            if (lp.points->get_subscription_count() > 0) {
                lp.points->publish(make_lidar_cloud(scan.points, lp.cfg.frame_id, stamp));
            }
            if (lp.preview->get_subscription_count() > 0) {
                std::vector<ac_core::LidarPoint> sub;
                const size_t k = std::max<uint32_t>(1, lp.cfg.preview_stride);
                for (size_t j = 0; j < scan.points.size(); j += k) sub.push_back(scan.points[j]);
                lp.preview->publish(make_lidar_cloud(sub, lp.cfg.frame_id, stamp));
            }
            if (lp.scans % 200 == 0) {
                RCLCPP_INFO(get_logger(), "LiDAR %s: %llu scans, %.2f depth frames per scan, max residual %.1f ms",
                            lp.cfg.name.c_str(), static_cast<unsigned long long>(lp.scans),
                            static_cast<double>(lp.frames_in_scans) / static_cast<double>(lp.scans),
                            1e3 * lp.max_residual_s);
            }
        }
    }

    void on_drive_control(
        const std::shared_ptr<ac_msgs::srv::DriveControl::Request> req,
        std::shared_ptr<ac_msgs::srv::DriveControl::Response> res) {
        std::lock_guard<std::mutex> lk(cmd_mtx_);
        if (req->arm) {
            armed_epoch_ += 1;
            armed_owner_ = req->owner.empty() ? "default" : req->owner;
            armed_axes_ = req->axes != 0 ? req->axes : static_cast<uint8_t>(ac_ipc::kAxisSteer | ac_ipc::kAxisPedals | ac_ipc::kAxisGear);
            armed_requested_ = true;
            res->accepted = true;
            res->epoch = armed_epoch_;
            res->message = "Armed for owner " + armed_owner_;
        } else {
            armed_requested_ = false;
            write_disarm_to_shm();
            res->accepted = true;
            res->epoch = armed_epoch_;
            res->message = "Disarmed";
        }
    }

    void write_disarm_to_shm() {
        auto* ctl = control_shm_.get();
        if (!ctl) return;
        cmd_seq_ += 1;
        ctl->cmd_seq_begin = cmd_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->magic = ac_ipc::kMagicControl;
        ctl->abi_version = ac_ipc::kAbiVersion;
        ctl->arm_requested = 0;
        ctl->axes_mask = 0;
        ctl->steer_norm = 0.0f;
        ctl->throttle = 0.0f;
        ctl->brake = 0.0f;
        ctl->clutch = 1.0f;
        ctl->requested_gear = -2;
        std::atomic_thread_fence(std::memory_order_release);
        cmd_seq_ += 1;
        ctl->cmd_seq_end = cmd_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->cmd_seq_begin = cmd_seq_;
    }

    void on_drive_command(const ac_msgs::msg::DriveCommand& msg) {
        std::lock_guard<std::mutex> lk(cmd_mtx_);
        if (!armed_requested_ || msg.epoch != armed_epoch_) {
            ++dropped_commands_;
            return;
        }
        const uint64_t now_ns = ac_win::now_qpc_ns();
        if (msg.sent_steady_ns > 0 && now_ns > msg.sent_steady_ns) {
            const double age_ms = static_cast<double>(now_ns - msg.sent_steady_ns) * 1e-6;
            if (age_ms > max_command_age_ms_) {
                ++dropped_commands_;
                return;
            }
        }
        auto* ctl = control_shm_.get();
        if (!ctl) return;

        cmd_seq_ += 1;
        ctl->cmd_seq_begin = cmd_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->magic = ac_ipc::kMagicControl;
        ctl->abi_version = ac_ipc::kAbiVersion;
        ctl->arm_requested = 1;
        ctl->axes_mask = msg.axes != 0 ? msg.axes : armed_axes_;
        ctl->epoch = msg.epoch;
        ctl->sequence = msg.sequence;
        const auto [stamp_ns, stamp_flags] = producer_stamp(now_ns);
        ctl->sent_qpc_ns = stamp_ns;
        ctl->cmd_flags = stamp_flags ? ac_ipc::kCmdFlagStampProducerClock : 0u;
        ctl->lease_timeout_ms = lease_timeout_ms_;
        ctl->owner_hash = ac_win::fnv1a_hash(msg.owner);
        ctl->steer_norm = std::clamp(msg.steering, -1.0f, 1.0f);
        ctl->throttle = std::clamp(msg.throttle, 0.0f, 1.0f);
        ctl->brake = std::clamp(msg.brake, 0.0f, 1.0f);
        ctl->clutch = std::clamp(msg.clutch, 0.0f, 1.0f);
        ctl->requested_gear = msg.requested_gear;
        ctl->gear_up_pulses = msg.gear_up_pulses;
        ctl->gear_down_pulses = msg.gear_down_pulses;
        std::atomic_thread_fence(std::memory_order_release);
        cmd_seq_ += 1;
        ctl->cmd_seq_end = cmd_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ctl->cmd_seq_begin = cmd_seq_;
    }

    void on_overlay_path(const nav_msgs::msg::Path& msg) {
        auto* ov = overlay_shm_.get();
        if (!ov) return;
        const size_t n = std::min(msg.poses.size(), ac_ipc::kMaxOverlayPathPoints);
        overlay_seq_ += 1;
        ov->seq_begin = overlay_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ov->magic = ac_ipc::kMagicOverlay;
        ov->abi_version = ac_ipc::kAbiVersion;
        ov->updated_qpc_ns = ac_win::now_qpc_ns();
        ov->path_count = static_cast<uint32_t>(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& p = msg.poses[i].pose.position;
            const auto ac_pt = ac_core::enu_to_ac({p.x, p.y, p.z});
            ov->path_points_ac[i][0] = static_cast<float>(ac_pt.x);
            ov->path_points_ac[i][1] = static_cast<float>(ac_pt.y);
            ov->path_points_ac[i][2] = static_cast<float>(ac_pt.z);
            ov->path_points_ac[i][3] = 0.7f;
        }
        std::atomic_thread_fence(std::memory_order_release);
        overlay_seq_ += 1;
        ov->seq_end = overlay_seq_;
        std::atomic_thread_fence(std::memory_order_release);
        ov->seq_begin = overlay_seq_;
    }

    // ----- Sim-command channel (Local\AC_Autonomy_SimCmd) -----------------------------------------
    // The service only writes the request block and returns; the ack is polled in on_tick, so the
    // relay loop never blocks on the game.
    struct PendingSimCommand {
        uint64_t id = 0;
        uint32_t command = 0;
        uint64_t sent_ns = 0;
        uint64_t deadline_ns = 0;
    };

    void seed_sim_command_ids() {
        // Ids are wall-clock seeded and strictly increasing, also across relay restarts while AC keeps
        // running (the in-game app keys "already executed" on the id).
        sim_next_id_ = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                 std::chrono::system_clock::now().time_since_epoch())
                                                 .count());
        const auto* shm = simcmd_shm_.get();
        if (!shm) return;
        ac_ipc::AcSimCmdShm ack{};
        if (ac_win::read_simcmd_ack(shm, ack)) {
            sim_next_id_ = std::max({sim_next_id_, ack.received_command_id + 1, ack.acked_command_id + 1});
        }
        sim_next_id_ = std::max(sim_next_id_, shm->command_id + 1);
        sim_req_seq_ = std::max(shm->req_seq_begin, shm->req_seq_end);
        if (sim_req_seq_ & 1u) ++sim_req_seq_;
    }

    bool sim_channel_alive(uint64_t now_ns) const {
        return sim_ack_alive_ && (now_ns - sim_last_ack_change_ns_) < 3000000000ULL;
    }

    double nearest_centerline_z(double x, double y) const {
        if (!has_track_ || track_.centerline.empty()) return std::numeric_limits<double>::quiet_NaN();
        double best_d2 = 15.0 * 15.0;
        double z = std::numeric_limits<double>::quiet_NaN();
        for (const auto& cp : track_.centerline) {
            const double dx = cp.pos_enu.x - x;
            const double dy = cp.pos_enu.y - y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                z = cp.pos_enu.z;
            }
        }
        return z;
    }

    void on_sim_command(const ac_msgs::srv::SimCommand::Request& req, ac_msgs::srv::SimCommand::Response& res) {
        res.accepted = false;
        res.command_id = 0;
        auto* shm = simcmd_shm_.get();
        if (!shm) {
            res.message = "sim-command shared memory unavailable";
            return;
        }
        const uint64_t now_ns = ac_win::now_qpc_ns();
        poll_sim_command(now_ns);
        if (req.command < ac_msgs::srv::SimCommand::Request::TELEPORT ||
            req.command > ac_msgs::srv::SimCommand::Request::SET_VELOCITY) {
            res.message = "unknown command " + std::to_string(req.command);
            return;
        }
        if (!sim_channel_alive(now_ns)) {
            res.message =
                "in-game sim-command channel not detected (AC not running, or the installed ac_autonomy_bridge "
                "app predates the sim-command channel: run scripts/install_ac_app.py)";
            return;
        }
        if (sim_pending_) {
            res.message = "busy: command " + std::to_string(sim_pending_->id) + " (" +
                          ac_core::sim_command_name(sim_pending_->command) + ") still pending";
            return;
        }

        // Velocity: TELEPORT with a non-zero vx/vy, or SET_VELOCITY (any, 0 stops the car). It travels in the
        // request extension, which an app without kSimApiRequestExtension would ignore: refused then.
        const bool set_vel = req.command == ac_msgs::srv::SimCommand::Request::SET_VELOCITY;
        const bool with_velocity =
            set_vel || (req.command == ac_msgs::srv::SimCommand::Request::TELEPORT && (req.vx != 0.0 || req.vy != 0.0));
        if (with_velocity) {
            if (!std::isfinite(req.vx) || !std::isfinite(req.vy) || std::hypot(req.vx, req.vy) > 80.0) {
                res.message = "velocity non-finite or above 80 m/s";
                return;
            }
            if (!simcmd_ext_shm_.get()) {
                res.message = "sim-command extension shared memory unavailable (velocity)";
                return;
            }
            if ((std::get<0>(sim_caps_key_) & ac_ipc::kSimApiRequestExtension) == 0) {
                res.message =
                    "the installed ac_autonomy_bridge app predates the velocity extension: run scripts/install_ac_app.py";
                return;
            }
        }

        ac_ipc::AcSimCmdShm r{};
        r.command = req.command;
        r.pos_tolerance_m = req.pos_tolerance_m > 0.0f ? req.pos_tolerance_m : 1.0f;
        r.yaw_tolerance_deg = req.yaw_tolerance_deg > 0.0f ? req.yaw_tolerance_deg : 10.0f;
        const bool restart = req.command == ac_msgs::srv::SimCommand::Request::RESTART_SESSION;
        const uint32_t default_verify_ms = restart ? 8000u : 1500u;
        r.verify_timeout_ms = req.verify_timeout_ms > 0 ? std::clamp(req.verify_timeout_ms, 200u, 30000u) : default_verify_ms;
        r.fuel_mult = req.fuel_mult;

        if (req.command == ac_msgs::srv::SimCommand::Request::TELEPORT) {
            if (!std::isfinite(req.x) || !std::isfinite(req.y) || !std::isfinite(req.yaw)) {
                res.message = "non-finite teleport target";
                return;
            }
            if (!has_last_state_ || (now_ns - last_state_ns_) > 1000000000ULL) {
                res.message = "no fresh vehicle state to compute the teleport target";
                return;
            }
            const auto t = ac_core::compute_teleport_target(
                last_state_, req.x, req.y, req.yaw, nearest_centerline_z(req.x, req.y));
            r.target_pos_ac[0] = t.pos_ac.x;
            r.target_pos_ac[1] = t.pos_ac.y;
            r.target_pos_ac[2] = t.pos_ac.z;
            r.target_dir_ac[0] = t.dir_ac.x;
            r.target_dir_ac[1] = t.dir_ac.y;
            r.target_dir_ac[2] = t.dir_ac.z;
        }

        const uint64_t id = sim_next_id_++;
        r.command_id = id;
        {
            const auto [stamp_ns, stamp_flags] = producer_stamp(now_ns);
            r.sent_qpc_ns = stamp_ns;
            r.req_flags = stamp_flags ? ac_ipc::kSimReqFlagStampProducerClock : 0u;
        }
        if (with_velocity) {
            ac_ipc::AcSimCmdExtShm ext{};
            ext.command_id = id;
            ext.ext_flags = ac_ipc::kSimExtFlagVelocity;
            ext.velocity_base[0] = req.vx;
            ext.velocity_base[1] = req.vy;
            ac_win::write_simcmd_ext(simcmd_ext_shm_.get(), ext, sim_ext_seq_);  // before the request it belongs to
            r.req_flags |= ac_ipc::kSimReqFlagExtension;
        }
        ac_win::write_simcmd_request(shm, r, sim_req_seq_);

        const uint64_t grace_ms = restart ? 15000u : 5000u;
        sim_pending_ = PendingSimCommand{id, r.command, now_ns, now_ns + (r.verify_timeout_ms + grace_ms) * 1000000ULL};
        res.accepted = true;
        res.command_id = id;
        res.message = std::string("queued ") + ac_core::sim_command_name(r.command);
        RCLCPP_INFO(get_logger(), "Sim command %llu %s queued (x=%.2f y=%.2f yaw=%.1fdeg vx=%.2f vy=%.2f)",
                    static_cast<unsigned long long>(id), ac_core::sim_command_name(r.command),
                    req.x, req.y, req.yaw * ac_core::kRadToDeg, with_velocity ? req.vx : 0.0,
                    with_velocity ? req.vy : 0.0);
    }

    void clear_sim_request(uint64_t id) {
        // Mark the slot consumed so a reloaded in-game script can never pick the command up again.
        ac_ipc::AcSimCmdShm r{};
        r.command_id = id;
        r.command = static_cast<uint32_t>(ac_ipc::SimCommand::None);
        const auto [stamp_ns, stamp_flags] = producer_stamp(ac_win::now_qpc_ns());
        r.sent_qpc_ns = stamp_ns;
        r.req_flags = stamp_flags ? ac_ipc::kSimReqFlagStampProducerClock : 0u;
        ac_win::write_simcmd_request(simcmd_shm_.get(), r, sim_req_seq_);
    }

    void publish_sim_result(const ac_ipc::AcSimCmdShm& ack, uint32_t result, const std::string& host_message) {
        ac_msgs::msg::SimCommandResult m{};
        m.header.stamp = stamp_from_us(last_sim_us_);
        m.header.frame_id = "world";
        m.command_id = sim_pending_->id;
        m.command = static_cast<uint8_t>(sim_pending_->command);
        m.command_name = ac_core::sim_command_name(sim_pending_->command);
        m.result = static_cast<uint8_t>(result);
        m.result_name = ac_core::sim_result_name(result);
        m.api_used_mask = ack.api_used_mask;
        m.api_used = ac_core::sim_api_names(ack.api_used_mask);
        m.message = host_message.empty() ? read_cstr(ack.message, sizeof(ack.message)) : host_message;
        const auto p = ac_core::ac_to_enu(ack.final_pos_ac);
        m.final_position.x = p.x;
        m.final_position.y = p.y;
        m.final_position.z = p.z;
        m.pos_error_m = ack.pos_error_m;
        m.yaw_error_deg = ack.yaw_error_deg;
        m.frames_waited = ack.frames_waited;
        m.elapsed_ms = ack.elapsed_ms;
        pub_sim_result_->publish(m);
        RCLCPP_INFO(get_logger(), "Sim command %llu %s -> %s [%s] %s",
                    static_cast<unsigned long long>(m.command_id), m.command_name.c_str(), m.result_name.c_str(),
                    m.api_used.c_str(), m.message.c_str());
    }

    void maybe_publish_sim_capabilities(const ac_ipc::AcSimCmdShm& ack, bool alive) {
        const auto key = std::make_tuple(ack.capability_mask, ack.physics_allowed, ack.reset_allowed,
                                         ack.session_id, ack.producer_pid, alive);
        if (sim_caps_published_ && key == sim_caps_key_) return;
        sim_caps_published_ = true;
        sim_caps_key_ = key;
        nlohmann::json j;
        j["present"] = alive;
        j["session_id"] = ack.session_id;
        j["producer_pid"] = ack.producer_pid;
        j["capability_mask"] = ack.capability_mask;
        j["functions"] = ac_core::sim_api_names(ack.capability_mask);
        j["physics_allowed"] = ack.physics_allowed;
        j["reset_allowed"] = ack.reset_allowed;
        std_msgs::msg::String msg{};
        msg.data = j.dump();
        pub_sim_caps_->publish(msg);
        RCLCPP_INFO(get_logger(), "Sim-command capabilities: %s", msg.data.c_str());
    }

    void poll_sim_command(uint64_t now_ns) {
        auto* shm = simcmd_shm_.get();
        if (!shm) return;
        ac_ipc::AcSimCmdShm ack{};
        uint64_t seq = 0;
        const bool have_ack = ac_win::read_simcmd_ack(shm, ack, &seq);
        if (have_ack) {
            // Alive only after the ack section changed while we watched (the probe refreshes ~1 Hz), so a
            // block left behind by a dead game is never mistaken for a live bridge.
            if (!sim_ack_initialized_) {
                sim_ack_initialized_ = true;
                sim_last_ack_seq_ = seq;
            } else if (seq != sim_last_ack_seq_) {
                sim_last_ack_seq_ = seq;
                sim_last_ack_change_ns_ = now_ns;
                sim_ack_alive_ = true;
            }
            maybe_publish_sim_capabilities(ack, sim_channel_alive(now_ns));
        } else if (sim_caps_published_ && std::get<5>(sim_caps_key_) && !sim_channel_alive(now_ns)) {
            maybe_publish_sim_capabilities(ack, false);
        }
        if (!sim_pending_) return;
        if (have_ack && ack.acked_command_id == sim_pending_->id &&
            ack.result != static_cast<uint32_t>(ac_ipc::SimCommandResult::Pending)) {
            publish_sim_result(ack, ack.result, "");
            clear_sim_request(sim_pending_->id);
            sim_pending_.reset();
            return;
        }
        if (now_ns > sim_pending_->deadline_ns) {
            const bool received = have_ack && ack.received_command_id == sim_pending_->id;
            ac_ipc::AcSimCmdShm none{};
            publish_sim_result(none, ac_core::kSimResultTimeout,
                               received ? "in-game bridge took the command but reported no result in time"
                                        : "no acknowledgement from the in-game bridge");
            clear_sim_request(sim_pending_->id);
            sim_pending_.reset();
        }
    }

    // Command stamp in the producer's clock (see producer_clock.hpp); host QPC and no flag until the
    // first state frame of the current producer session was seen.
    std::pair<uint64_t, bool> producer_stamp(uint64_t host_ns) {
        std::lock_guard<std::mutex> lk(clock_mtx_);
        const uint64_t p = producer_clock_.to_producer(host_ns);
        if (p == 0) return {host_ns, false};
        return {p, true};
    }

    void on_tick() {
        const uint64_t tick_ns = ac_win::now_qpc_ns();
        // Housekeeping at <= 100 Hz; the state mapping is polled every tick.
        if (tick_ns - last_housekeeping_ns_ >= 10000000ULL) {
            last_housekeeping_ns_ = tick_ns;
            push_sensor_rig_to_shm(false);
            poll_sim_command(tick_ns);
        }

        // Cheap peek first: the producer bumps seq_begin on every write, so an unchanged counter means
        // no new frame and the full seqlock copy can be skipped (most 1 kHz polls).
        const auto* shm = state_shm_.get();
        if (!shm) return;
        const uint64_t seq_now = *static_cast<const volatile uint64_t*>(&shm->seq_begin);
        if (seq_now == last_state_seq_ && last_frame_index_ != 0 && last_frame_index_ == last_seen_frame_index_) {
            return;
        }
        ac_ipc::AcStateShm st{};
        if (!ac_win::read_state_seqlock(shm, st)) {
            return;
        }
        last_state_seq_ = seq_now;
        const uint64_t read_ns = ac_win::now_qpc_ns();
        if (st.session_id != active_session_id_) {
            active_session_id_ = st.session_id;
            last_frame_index_ = 0;
            last_seen_frame_index_ = 0;
            synth_->reset();
            for (auto& cp : cam_pubs_) {
                cp.last_frame_id = 0;
                cp.depth_tag.reset();
            }
            RCLCPP_INFO(get_logger(), "Connected to AC producer PID=%u session=%llu",
                        st.producer_pid, static_cast<unsigned long long>(st.session_id));
        }
        if (st.frame_index != last_seen_frame_index_) {
            // First sight of this frame: (read time - producer write stamp) = clock offset + read lag.
            last_seen_frame_index_ = st.frame_index;
            std::lock_guard<std::mutex> lk(clock_mtx_);
            producer_clock_.observe(st.session_id, read_ns, st.qpc_ns);
        }
        if (st.frame_index == last_frame_index_) return;
        if (min_publish_interval_ns_ > 0 && last_publish_ns_ != 0 &&
            read_ns - last_publish_ns_ < min_publish_interval_ns_) {
            return;  // publish_hz cap: publish the newest frame on a later poll
        }
        last_publish_ns_ = read_ns;
        last_frame_index_ = st.frame_index;
        last_sim_us_ = st.paused_sim_time_us;
        last_state_ = st;
        has_last_state_ = true;
        last_state_ns_ = ac_win::now_qpc_ns();

        maybe_switch_car_and_track(st);

        const auto frame = synth_->update(st, has_track_ ? &track_ : nullptr);
        const auto stamp = stamp_from_us(frame.stamp_us);

        // /clock
        rosgraph_msgs::msg::Clock clk{};
        clk.clock = stamp;
        pub_clock_->publish(clk);

        // /tf: world -> gt/base_link (always) and world -> base_link (when gt_localization_tf)
        {
            tf2_msgs::msg::TFMessage tf_msg{};
            auto add = [&](const std::string& child) {
                geometry_msgs::msg::TransformStamped ts{};
                ts.header.stamp = stamp;
                ts.header.frame_id = "world";
                ts.child_frame_id = child;
                ts.transform.translation.x = frame.ego_pose.pos.x;
                ts.transform.translation.y = frame.ego_pose.pos.y;
                ts.transform.translation.z = frame.ego_pose.pos.z;
                ts.transform.rotation.x = frame.ego_pose.quat.x;
                ts.transform.rotation.y = frame.ego_pose.quat.y;
                ts.transform.rotation.z = frame.ego_pose.quat.z;
                ts.transform.rotation.w = frame.ego_pose.quat.w;
                tf_msg.transforms.push_back(ts);
            };
            add("gt/base_link");
            if (gt_localization_tf_) add("base_link");
            pub_tf_->publish(tf_msg);
        }

        // /ac/ground_truth/ego/pose & odom
        {
            geometry_msgs::msg::PoseStamped ps{};
            ps.header.stamp = stamp;
            ps.header.frame_id = "world";
            ps.pose.position.x = frame.ego_pose.pos.x;
            ps.pose.position.y = frame.ego_pose.pos.y;
            ps.pose.position.z = frame.ego_pose.pos.z;
            ps.pose.orientation.x = frame.ego_pose.quat.x;
            ps.pose.orientation.y = frame.ego_pose.quat.y;
            ps.pose.orientation.z = frame.ego_pose.quat.z;
            ps.pose.orientation.w = frame.ego_pose.quat.w;
            pub_gt_pose_->publish(ps);

            nav_msgs::msg::Odometry odom{};
            odom.header = ps.header;
            odom.child_frame_id = "gt/base_link";
            odom.pose.pose = ps.pose;
            odom.twist.twist.linear.x = frame.vel_base.x;
            odom.twist.twist.linear.y = frame.vel_base.y;
            odom.twist.twist.linear.z = frame.vel_base.z;
            odom.twist.twist.angular.x = frame.omega_base.x;
            odom.twist.twist.angular.y = frame.omega_base.y;
            odom.twist.twist.angular.z = frame.omega_base.z;
            pub_gt_odom_->publish(odom);
        }

        // /ac/vehicle/state
        {
            ac_msgs::msg::VehicleState vs{};
            vs.header.stamp = stamp;
            vs.header.frame_id = "base_link";
            vs.frame_index = st.frame_index;
            vs.paused = (st.flags & ac_ipc::kFlagPaused) != 0;
            vs.sim_time_us = st.sim_time_us;
            vs.paused_sim_time_us = st.paused_sim_time_us;
            vs.car_id = active_car_id_;
            vs.track_id = active_track_id_;
            vs.speed_mps = st.speed_mps;
            vs.rpm = st.rpm;
            vs.gear = st.gear;
            vs.engaged_gear = st.engaged_gear;
            vs.steering_deg_applied = st.steer_deg_applied;
            vs.throttle_applied = st.gas_applied;
            vs.brake_applied = st.brake_applied;
            vs.clutch_applied = st.clutch_applied;
            vs.user_steering = st.user_steer;
            vs.user_throttle = st.user_gas;
            vs.user_brake = st.user_brake;
            vs.velocity_base_mps = {frame.vel_base.x, frame.vel_base.y, frame.vel_base.z};
            vs.angular_velocity_base_radps = {frame.omega_base.x, frame.omega_base.y, frame.omega_base.z};
            vs.acceleration_base_mps2 = {frame.accel_base.x, frame.accel_base.y, frame.accel_base.z};
            vs.drivetrain_torque_nm = st.drivetrain_torque_nm;
            vs.drivetrain_power_w = st.drivetrain_power_w;
            vs.spline_position = st.spline_pos;
            vs.lap_count = st.lap_count;
            vs.lap_time_ms = st.lap_time_ms;
            pub_vehicle_->publish(vs);
        }

        // /ac/wheels/state & /ac/wheels/odometry
        {
            ac_msgs::msg::WheelState ws{};
            ws.header.stamp = stamp;
            ws.header.frame_id = "base_link";
            for (size_t i = 0; i < 4; ++i) {
                ws.index[i] = static_cast<uint32_t>(i);
                ws.angular_velocity_radps[i] = st.wheels[i].angular_speed_radps;
                ws.steering_angle_rad[i] = frame.wheel_odom.steering_angle_rad[i];
                ws.radius_m[i] = st.wheels[i].tyre_radius_m;
                ws.loaded_radius_m[i] = st.wheels[i].tyre_loaded_radius_m;
                ws.suspension_travel_m[i] = st.wheels[i].suspension_travel_m;
                ws.load_n[i] = st.wheels[i].load_n;
                ws.slip_angle_deg[i] = st.wheels[i].slip_angle_deg;
                ws.slip_ratio[i] = st.wheels[i].slip_ratio;
                ws.fx[i] = st.wheels[i].fx;
                ws.fy[i] = st.wheels[i].fy;
                ws.mz[i] = st.wheels[i].mz;
                ws.surface_grip[i] = st.wheels[i].surface_grip;
                ws.on_ground[i] = st.wheels[i].on_ground != 0;
            }
            pub_wheels_->publish(ws);

            nav_msgs::msg::Odometry wo{};
            wo.header.stamp = stamp;
            wo.header.frame_id = "wheel_odom";
            wo.child_frame_id = "base_link";
            wo.pose.pose.position.x = frame.wheel_odom.x;
            wo.pose.pose.position.y = frame.wheel_odom.y;
            const auto q_yaw = ac_core::quat_from_rpy_deg(0.0, 0.0, frame.wheel_odom.yaw * ac_core::kRadToDeg);
            wo.pose.pose.orientation.x = q_yaw.x;
            wo.pose.pose.orientation.y = q_yaw.y;
            wo.pose.pose.orientation.z = q_yaw.z;
            wo.pose.pose.orientation.w = q_yaw.w;
            wo.twist.twist.linear.x = frame.wheel_odom.vx;
            wo.twist.twist.angular.z = frame.wheel_odom.wz;
            pub_wheel_odom_->publish(wo);
        }

        // /ac/imu/data_raw
        {
            sensor_msgs::msg::Imu imu{};
            imu.header.stamp = stamp;
            imu.header.frame_id = preset_.imu.frame_id;
            imu.orientation.x = frame.imu.orientation.x;
            imu.orientation.y = frame.imu.orientation.y;
            imu.orientation.z = frame.imu.orientation.z;
            imu.orientation.w = frame.imu.orientation.w;
            imu.angular_velocity.x = frame.imu.angular_vel_radps.x;
            imu.angular_velocity.y = frame.imu.angular_vel_radps.y;
            imu.angular_velocity.z = frame.imu.angular_vel_radps.z;
            imu.linear_acceleration.x = frame.imu.linear_accel_mps2.x;
            imu.linear_acceleration.y = frame.imu.linear_accel_mps2.y;
            imu.linear_acceleration.z = frame.imu.linear_accel_mps2.z;
            const double av = preset_.imu.accel_noise_std_mps2 * preset_.imu.accel_noise_std_mps2;
            const double gv = preset_.imu.gyro_noise_std_radps * preset_.imu.gyro_noise_std_radps;
            imu.linear_acceleration_covariance = {av, 0, 0, 0, av, 0, 0, 0, av};
            imu.angular_velocity_covariance = {gv, 0, 0, 0, gv, 0, 0, 0, gv};
            pub_imu_->publish(imu);
        }

        // /ac/gnss/fix & /ac/gnss/vel
        if (frame.gnss.has_value()) {
            const auto& g = *frame.gnss;
            sensor_msgs::msg::NavSatFix fix{};
            fix.header.stamp = stamp;
            fix.header.frame_id = preset_.gnss.frame_id;
            fix.status.status = sensor_msgs::msg::NavSatStatus::STATUS_GBAS_FIX;
            fix.status.service = sensor_msgs::msg::NavSatStatus::SERVICE_GPS;
            fix.latitude = g.latitude_deg;
            fix.longitude = g.longitude_deg;
            fix.altitude = g.altitude_m;
            fix.position_covariance = {g.cov_e, 0, 0, 0, g.cov_n, 0, 0, 0, g.cov_u};
            fix.position_covariance_type = sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_DIAGONAL_KNOWN;
            pub_gnss_->publish(fix);

            geometry_msgs::msg::TwistWithCovarianceStamped gv{};
            gv.header.stamp = stamp;
            gv.header.frame_id = "world";
            gv.twist.twist.linear.x = g.vel_enu_mps.x;
            gv.twist.twist.linear.y = g.vel_enu_mps.y;
            gv.twist.twist.linear.z = g.vel_enu_mps.z;
            pub_gnss_vel_->publish(gv);
        }

        // /ac/sensing/cones (+ index-aligned privileged truth on /ac/debug/cone_detection_truth).
        // Stamped with the capture time; released after the configured detector latency.
        for (const auto& scan : frame.cone_scans) {
            const auto scan_stamp = stamp_from_us(scan.capture_us);
            ac_msgs::msg::ConeArray arr{};
            arr.header.stamp = scan_stamp;
            arr.header.frame_id = preset_.cone_detector.frame_id;
            ac_msgs::msg::ConeArray truth{};
            truth.header = arr.header;
            visualization_msgs::msg::MarkerArray marr{};
            visualization_msgs::msg::Marker clear{};
            clear.action = visualization_msgs::msg::Marker::DELETEALL;
            marr.markers.push_back(clear);

            for (size_t i = 0; i < scan.cones.size(); ++i) {
                const auto& dc = scan.cones[i];
                ac_msgs::msg::Cone c{};
                c.id = dc.id;
                c.color = static_cast<uint8_t>(dc.color);
                c.position.x = dc.pos_base.x;
                c.position.y = dc.pos_base.y;
                c.position.z = dc.pos_base.z;
                c.confidence = dc.confidence;
                c.covariance_xy = dc.cov_xy;
                arr.cones.push_back(c);

                // id = GT cone id (0 = false positive), colour/position = truth, confidence = visible fraction
                ac_msgs::msg::Cone t{};
                t.id = dc.gt_id;
                t.color = static_cast<uint8_t>(dc.gt_color);
                t.position.x = dc.gt_pos_base.x;
                t.position.y = dc.gt_pos_base.y;
                t.position.z = dc.gt_pos_base.z;
                t.confidence = dc.visible_fraction;
                truth.cones.push_back(t);

                marr.markers.push_back(
                    make_cone_marker(static_cast<int32_t>(i + 1), "det_cones", arr.header.frame_id, scan_stamp, dc.pos_base, dc.color));
            }
            pub_det_cones_->publish(arr);
            pub_det_cone_truth_->publish(truth);
            pub_det_cone_markers_->publish(marr);
        }

        // /ac/drive/state
        {
            ac_msgs::msg::DriveState ds{};
            ds.header.stamp = stamp;
            ds.header.frame_id = "base_link";
            ds.armed = (st.flags & ac_ipc::kFlagArmed) != 0;
            ds.override_active = (st.flags & ac_ipc::kFlagOverrideActive) != 0;
            ds.owner = armed_owner_;
            ds.epoch = st.active_epoch;
            ds.last_sequence = st.last_cmd_seq;
            ds.disarm_reason = st.disarm_reason;
            ds.applied_steering = st.steer_deg_applied;
            ds.applied_throttle = st.gas_applied;
            ds.applied_brake = st.brake_applied;
            pub_drive_state_->publish(ds);
        }

        // GPU cameras + Depth-LiDAR (demand-driven)
        publish_gpu_sensors(st, frame);
    }

    std::filesystem::path presets_dir_;
    std::filesystem::path tracks_dir_;
    bool auto_match_car_preset_ = true;
    std::string sensor_mount_variant_;  // bridge config "sensor_mount_variant": preset sensors.mount_variants entry
    bool gt_localization_tf_ = true;
    double publish_hz_ = 100.0;   // publish-rate cap
    double poll_hz_ = 1000.0;     // state-mapping poll rate
    uint64_t min_publish_interval_ns_ = 0;
    uint64_t last_publish_ns_ = 0;
    uint64_t last_housekeeping_ns_ = 0;
    uint64_t last_seen_frame_index_ = 0;
    uint64_t last_state_seq_ = 0;
    std::mutex clock_mtx_;
    ac_core::ProducerClock producer_clock_;
    double max_command_age_ms_ = 50.0;
    uint32_t lease_timeout_ms_ = 200;
    bool enable_gpu_cameras_ = true;
    bool enable_sensor_noise_ = true;

    ac_core::RigPreset preset_{};
    std::unique_ptr<ac_core::SensorSynthesizer> synth_;
    ac_core::TrackMap track_{};
    bool has_track_ = false;
    std::string active_car_id_;
    std::string active_track_id_;
    std::string requested_track_id_;   // "<track>-<layout>" the game reported last
    uint64_t active_session_id_ = 0;
    uint64_t last_frame_index_ = 0;
    uint64_t last_sim_us_ = 0;

    ac_win::SharedMemory<ac_ipc::AcStateShm> state_shm_;
    ac_win::SharedMemory<ac_ipc::AcControlShm> control_shm_;
    ac_win::SharedMemory<ac_ipc::AcOverlayShm> overlay_shm_;
    ac_win::SharedMemory<ac_ipc::AcSimCmdShm> simcmd_shm_;
    ac_win::SharedMemory<ac_ipc::AcSimCmdExtShm> simcmd_ext_shm_;
    ac_win::GpuTextureReader gpu_reader_;

    ac_ipc::AcStateShm last_state_{};
    bool has_last_state_ = false;
    uint64_t last_state_ns_ = 0;

    uint64_t sim_next_id_ = 1;
    uint64_t sim_req_seq_ = 0;
    uint64_t sim_ext_seq_ = 0;
    std::optional<PendingSimCommand> sim_pending_;
    bool sim_ack_initialized_ = false;
    bool sim_ack_alive_ = false;
    uint64_t sim_last_ack_seq_ = 0;
    uint64_t sim_last_ack_change_ns_ = 0;
    bool sim_caps_published_ = false;
    std::tuple<uint32_t, int32_t, int32_t, uint64_t, uint32_t, bool> sim_caps_key_{};

    uint64_t cfg_seq_ = 0;
    uint64_t cmd_seq_ = 0;
    uint64_t overlay_seq_ = 0;
    uint64_t last_cfg_heartbeat_ns_ = 0;
    std::array<bool, ac_ipc::kMaxCameras> last_want_rgb_{};
    std::array<bool, ac_ipc::kMaxCameras> last_want_depth_{};

    std::mutex cmd_mtx_;
    bool armed_requested_ = false;
    // Seeded from wall-clock ms so epochs never repeat across relay restarts while AC keeps running:
    // the in-game bridge keys its command sequence and takeover latch on the epoch.
    uint64_t armed_epoch_ = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    uint8_t armed_axes_ = 0;
    std::string armed_owner_;
    uint64_t dropped_commands_ = 0;

    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr pub_clock_;
    rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr pub_tf_;
    rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr pub_tf_static_;
    rclcpp::Publisher<ac_msgs::msg::VehicleState>::SharedPtr pub_vehicle_;
    rclcpp::Publisher<ac_msgs::msg::WheelState>::SharedPtr pub_wheels_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_wheel_odom_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_imu_;
    rclcpp::Publisher<sensor_msgs::msg::NavSatFix>::SharedPtr pub_gnss_;
    rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr pub_gnss_vel_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_gt_pose_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_gt_odom_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_track_path_;
    rclcpp::Publisher<ac_msgs::msg::ConeArray>::SharedPtr pub_gt_cones_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_gt_cone_markers_;
    rclcpp::Publisher<ac_msgs::msg::ConeArray>::SharedPtr pub_det_cones_;
    rclcpp::Publisher<ac_msgs::msg::ConeArray>::SharedPtr pub_det_cone_truth_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_det_cone_markers_;
    rclcpp::Publisher<ac_msgs::msg::DriveState>::SharedPtr pub_drive_state_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_sensors_cfg_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr pub_diag_;

    std::vector<CameraPubs> cam_pubs_;
    std::vector<LidarPubs> lidar_pubs_;

    rclcpp::Subscription<ac_msgs::msg::DriveCommand>::SharedPtr sub_cmd_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr sub_overlay_;
    rclcpp::Service<ac_msgs::srv::DriveControl>::SharedPtr srv_drive_ctrl_;
    rclcpp::Service<ac_msgs::srv::SimCommand>::SharedPtr srv_sim_cmd_;
    rclcpp::Publisher<ac_msgs::msg::SimCommandResult>::SharedPtr pub_sim_result_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_sim_caps_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    std::filesystem::path cfg_path = "bridge/config/bridge.local.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            cfg_path = argv[i + 1];
        }
    }
    const TimerResolutionGuard timer_resolution(1);
    if (!timer_resolution.active()) {
        RCLCPP_WARN(rclcpp::get_logger("ac_relay"), "timeBeginPeriod(1) failed: state polling runs at the default timer resolution");
    }
    try {
        auto node = std::make_shared<AcRelayNode>(cfg_path);
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_FATAL(rclcpp::get_logger("ac_relay"), "Fatal error: %s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
