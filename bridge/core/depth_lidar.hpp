#pragma once
#include "sensor_synthesizer.hpp"
#include <cstdint>
#include <vector>

namespace ac_core {

struct LidarPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float range = 0.0f;
    uint16_t ring = 0;
    uint16_t reserved = 0;
    float time = 0.0f;  // s after the cloud stamp (rotating sweep, LidarMountConfig::scan_period_s), else 0
};

// Mount and motion of the sensor for one sweep. Without it (nullptr) no self mask and no distortion.
struct LidarSweepContext {
    Vec3 mount_pos_base_m{};   // lidar_link origin in base_link
    Basis3 mount_basis{};      // lidar_link axes in base_link
    bool has_twist = false;
    Vec3 v_sensor{};           // sensor velocity in lidar_link axes (m/s)
    Vec3 w_sensor{};           // angular velocity in lidar_link axes (rad/s)
};

// Sensor twist from the body twist: v_ref is the velocity of the point r_ref (base_link), omega the body rate
// (base_link axes); v_mount = v_ref + omega x (mount - r_ref), both rotated into the mount axes.
LidarSweepContext make_sweep_context(const Vec3& mount_pos_base_m, const Vec3& mount_rpy_deg,
                                     const Vec3& v_ref_base, const Vec3& r_ref_base, const Vec3& omega_base,
                                     bool has_twist = true);

// Unproject a 32FC1 optical depth buffer (meters along camera optical +Z axis) into a
// multi-ring 3D LiDAR point cloud in ROS FLU lidar_link (+x fwd, +y left, +z up).
// cfg.scan_period_s > 0: each point gets the time of a sweep rotating from the left FOV edge to the right at
// 360 deg per scan_period_s (t = 0 at the left edge = the cloud stamp); with a twist in ctx the point is moved
// to where a sensor moving with that twist measures it at that time (the motion distortion of a real sweep;
// a consumer deskews with its odometry). cfg.self_mask with ctx drops points inside the base_link box.
std::vector<LidarPoint> sample_lidar_from_depth(
    const float* depth_m,
    uint32_t width,
    uint32_t height,
    double vfov_deg,
    const LidarMountConfig& cfg,
    uint32_t horiz_stride = 1,
    const LidarSweepContext* ctx = nullptr);

// Stamp of a GPU camera frame: the state stamp minus the frame's capture age (AcCameraStreamSlot).
inline uint64_t capture_stamp_us(uint64_t state_stamp_us, uint32_t capture_age_us) {
    return capture_age_us >= state_stamp_us ? state_stamp_us : state_stamp_us - capture_age_us;
}

}  // namespace ac_core
