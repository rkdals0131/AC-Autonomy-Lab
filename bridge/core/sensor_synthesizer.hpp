#pragma once
#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "track_loader.hpp"
#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace ac_core {

struct ImuConfig {
    std::string frame_id = "imu_link";
    Vec3 mount_pos_base_m{0.65, 0.0, 0.28};
    Vec3 mount_rpy_deg{0.0, 0.0, 0.0};
    bool include_gravity = true;
    double accel_noise_std_mps2 = 0.02;
    double gyro_noise_std_radps = 0.002;
};

struct GnssConfig {
    std::string frame_id = "gnss_link";
    Vec3 mount_pos_base_m{0.42, 0.0, 1.05};
    double rate_hz = 20.0;
    double rtk_sigma_xy_m = 0.015;
    double rtk_sigma_z_m = 0.030;
    Vec3 reference_lla{35.29215989591741, 126.5745131515104, 45.0};
};

struct CameraMountConfig {
    std::string name = "C_FRONT";
    std::string frame_id = "camera_front_optical_frame";
    bool enabled = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    float fov_deg = 70.0f;
    float near_m = 0.2f;
    float far_m = 80.0f;
    float target_hz = 30.0f;
    float preview_hz = 10.0f;
    Vec3 mount_pos_base_m{0.48, 0.0, 1.02};
    Vec3 mount_rpy_deg{0.0, 6.0, 0.0};
};

struct LidarMountConfig {
    std::string name = "L_NOSE";
    std::string frame_id = "lidar_nose_link";
    std::string source_camera = "C_NOSE_WIDE";
    bool enabled = true;
    uint32_t rings = 16;
    double min_elev_deg = -12.0;
    double max_elev_deg = 8.0;
    double horiz_fov_deg = 110.0;
    uint32_t horiz_samples = 320;
    double min_range_m = 0.3;
    double max_range_m = 45.0;
    uint32_t preview_stride = 2;
    // Rotating sweep: > 0 gives every point a time field and, with the ego twist, the motion distortion of a
    // real spinning LiDAR (0 = instantaneous scan, all times 0).
    double scan_period_s = 0.0;
    // Self mask: drop points inside this base_link box (the car's own body), as a real LiDAR driver's filter.
    bool self_mask = false;
    Vec3 self_mask_min_base_m{-0.8, -0.8, -0.5};
    Vec3 self_mask_max_base_m{2.5, 0.8, 1.3};
    // Rotating column model (columns_per_rev > 0, docs/17 section 11): a spinning LiDAR with columns_per_rev
    // columns per revolution of scan_period_s, column c at time c * scan_period_s / columns_per_rev after the
    // revolution start and azimuth 180 - c * 360 / columns_per_rev deg (column 0 points backwards, clockwise seen
    // from above); only the columns with azimuth in [az_min_deg, az_max_deg] are emitted. The rays are sampled
    // from the depth of every source_cameras entry (co-located with the LiDAR), each column from the frame
    // nearest its time. The LiDAR frame is its own mount (mount_pos_base_m / mount_rpy_deg).
    uint32_t columns_per_rev = 0;
    std::vector<std::string> source_cameras;
    double az_min_deg = -90.0;
    double az_max_deg = 90.0;
    bool has_mount = false;
    Vec3 mount_pos_base_m{};
    Vec3 mount_rpy_deg{};
};

// Virtual cone detector fed by track GT. Every realism option defaults to "off" so that a preset
// without the key keeps the original behaviour; the shipped presets turn them on explicitly.
struct ConeDetectorConfig {
    bool enabled = true;
    std::string frame_id = "base_link";
    Vec3 mount_pos_base_m{0.48, 0.0, 1.02};
    double rate_hz = 20.0;
    double max_range_m = 25.0;
    double min_range_m = 0.8;
    double hfov_deg = 110.0;

    // Range noise sigma = max(min_range_sigma_m, range_noise_pct * r + range_noise_quad_per_m * r^2)
    double range_noise_pct = 0.015;
    double range_noise_quad_per_m = 0.0;
    double min_range_sigma_m = 0.02;
    double bearing_noise_deg = 0.3;

    // Detection probability p(r) = detect_prob_near / (1 + exp((r - range_50pct_m) / falloff_width_m)),
    // times (1 - dropout_prob) and the visible fraction. range_50pct_m <= 0 disables the falloff.
    double detect_prob_near = 1.0;
    double range_50pct_m = 0.0;
    double falloff_width_m = 2.0;
    double dropout_prob = 0.02;

    // Colour accuracy falls linearly from color_accuracy (0 m) to color_accuracy_at_max_range
    // (< 0: constant). Of the colour errors, color_swap_share become blue<->yellow or
    // small<->large orange swaps, the rest become Unknown.
    double color_accuracy = 0.96;
    double color_accuracy_at_max_range = -1.0;
    double color_swap_share = 0.0;

    // Occlusion by nearer cones: horizontal overlap of silhouettes combined with the vertical
    // shadow cast from the sensor height. Cones below min_visible_fraction are not detected.
    bool occlusion = false;
    double cone_base_radius_m = 0.114;
    double cone_height_m = 0.325;
    double min_visible_fraction = 0.4;

    // Clutter: Poisson-distributed false positives per scan, uniform over the FOV area.
    double false_positives_per_scan = 0.0;

    // Processing latency: a scan is released latency_s after capture, stamped with capture time.
    double latency_s = 0.0;

    // Fixed extrinsic calibration error: the real sensor sits at mount + pos bias, rotated by the
    // yaw bias, but detections are converted to base_link with the nominal mount.
    double extrinsic_yaw_bias_deg = 0.0;
    Vec3 extrinsic_pos_bias_m{0.0, 0.0, 0.0};

    // Debug only: report GT cone ids in Cone.id. Real detectors have no persistent identity, so this
    // hands SLAM free data association. Use /ac/debug/cone_detection_truth instead.
    bool expose_gt_ids = false;
};

struct VehicleParams {
    double wheelbase_m = 1.55;
    double track_front_m = 1.15;
    double track_rear_m = 1.15;
    double cg_location = 0.45;
    double mass_kg = 260.0;
    double steer_lock_deg = 120.0;
    double steer_ratio = 5.0;
    double max_wheel_steer_deg = 24.0;
    double tyre_radius_m = 0.225;
    int32_t gear_count = 6;
    bool auto_shift = true;
    double shift_up_rpm = 11500.0;
    double shift_down_rpm = 6000.0;
};

struct RigPreset {
    std::string preset_id = "default";
    std::string car_id = "*";
    std::string vehicle_class = "generic_fs";
    bool show_mounts_3d = true;
    VehicleParams vehicle{};
    ImuConfig imu{};
    GnssConfig gnss{};
    std::vector<CameraMountConfig> cameras;
    std::vector<LidarMountConfig> lidars;
    ConeDetectorConfig cone_detector{};
    std::string mount_variant;                 // applied sensors.mount_variants entry ("" = base rig)
    std::vector<std::string> mount_variants;   // entries the preset offers
};

// mount_variant: name of an entry of the preset's sensors.mount_variants ({"<name>": {"cameras": {"<camera
// name>": {<keys>}}, "lidars": {"<lidar name>": {<keys>}}}}); its keys override the named camera / lidar entries
// (e.g. a nose-front or main-hoop mount). An unknown name keeps the base rig and reports it in *error (the load
// still succeeds).
bool load_rig_preset(const std::filesystem::path& preset_path, RigPreset& out, std::string* error = nullptr,
                     const std::string& mount_variant = "");

struct ImuOutput {
    Vec3 linear_accel_mps2{};
    Vec3 angular_vel_radps{};
    Quat orientation{};
};

struct GnssOutput {
    double latitude_deg = 0.0;
    double longitude_deg = 0.0;
    double altitude_m = 0.0;
    Vec3 vel_enu_mps{};
    double cov_e = 0.0;
    double cov_n = 0.0;
    double cov_u = 0.0;
};

struct WheelOdomOutput {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double vx = 0.0;
    double wz = 0.0;
    std::array<double, 4> steering_angle_rad{};
};

struct DetectedCone {
    // What the detector reports
    uint32_t id = 0;  // 0 unless expose_gt_ids
    ConeColor color = ConeColor::Unknown;
    Vec3 pos_base{};
    float confidence = 1.0f;
    std::array<double, 4> cov_xy{};

    // Privileged truth for the same detection (debug/teacher only)
    uint32_t gt_id = 0;  // 0 = false positive
    ConeColor gt_color = ConeColor::Unknown;
    Vec3 gt_pos_base{};
    float visible_fraction = 1.0f;
};

struct ConeScan {
    uint64_t capture_us = 0;
    std::vector<DetectedCone> cones;
};

// One scan of the virtual cone detector at the given ego pose (pure function, used by
// SensorSynthesizer and the tests). Occlusion and extrinsic bias apply even without noise.
std::vector<DetectedCone> simulate_cone_scan(
    const ConeDetectorConfig& cfg,
    const Pose3D& ego,
    const std::vector<TrackCone>& cones,
    bool enable_noise,
    std::mt19937_64& rng);

struct SynthesizedFrame {
    uint64_t stamp_us = 0;
    Pose3D ego_pose{};
    Vec3 vel_base{};
    Vec3 omega_base{};
    Vec3 accel_base{};
    ImuOutput imu{};
    WheelOdomOutput wheel_odom{};
    std::optional<GnssOutput> gnss;
    // Cone scans whose latency elapsed during this update (usually zero or one).
    std::vector<ConeScan> cone_scans;
};

class SensorSynthesizer {
public:
    explicit SensorSynthesizer(const RigPreset& preset, bool enable_noise = true, uint64_t seed = 42);

    void set_track_projection(const GeoProjection& proj);
    void set_noise_enabled(bool enabled) { enable_noise_ = enabled; }
    void reset();

    SynthesizedFrame update(const ac_ipc::AcStateShm& state, const TrackMap* track = nullptr);

    const RigPreset& preset() const { return preset_; }
    const GeoProjection& projection() const { return projection_; }

private:
    RigPreset preset_;
    GeoProjection projection_{};
    Basis3 imu_basis_in_base_{};
    bool enable_noise_ = true;
    std::mt19937_64 rng_;

    bool initialized_ = false;
    uint64_t prev_sim_us_ = 0;
    uint64_t next_gnss_us_ = 0;
    uint64_t next_cone_us_ = 0;
    std::deque<ConeScan> pending_cone_scans_;
    Vec3 prev_vel_enu_{};
    Vec3 prev_omega_base_{};
    Vec3 filtered_alpha_base_{};
    double odom_x_ = 0.0;
    double odom_y_ = 0.0;
    double odom_yaw_ = 0.0;
};

}  // namespace ac_core
