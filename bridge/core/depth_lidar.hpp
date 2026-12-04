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

// 32FC1 optical depth (m along optical +Z) -> multi-ring point cloud in FLU lidar_link.
// scan_period_s > 0: point times of a left-to-right sweep (t = 0 = stamp), moved by the ctx twist (sweep
// distortion). cfg.self_mask with ctx drops points inside the base_link box.
std::vector<LidarPoint> sample_lidar_from_depth(
    const float* depth_m,
    uint32_t width,
    uint32_t height,
    double vfov_deg,
    const LidarMountConfig& cfg,
    uint32_t horiz_stride = 1,
    const LidarSweepContext* ctx = nullptr);

// One source camera of a rotating LiDAR: its image size, vertical fov and axes in the LiDAR frame (FLU; the
// camera is co-located with the LiDAR).
struct LidarSourceCamera {
    uint32_t width = 0;
    uint32_t height = 0;
    double vfov_deg = 60.0;
    Basis3 axes_in_lidar{};
};

// A completed revolution (the emitted sector) of a RotatingLidar.
struct RotatingScan {
    uint64_t stamp_us = 0;           // revolution start (column 0); LidarPoint::time is s after it
    uint64_t last_column_us = 0;     // time of the sector's last column
    std::vector<LidarPoint> points;  // column-major (time order), ring 0 = lowest beam
    uint32_t frames_used = 0;        // depth frames the sector's columns came from
    double max_residual_s = 0.0;     // max |column time - its frame's capture time|
};

// Rotating column LiDAR from the depth frames of co-located cameras (columns_per_rev > 0). Each column comes
// from the frame nearest its time, the residual applied with the sensor twist; revolution k starts at
// k * scan_period_s, and only revolutions seen from their first sector column are emitted.
class RotatingLidar {
public:
    // false (and *err) when a column of the sector has no camera that sees it.
    bool configure(const LidarMountConfig& cfg, const std::vector<LidarSourceCamera>& cams, std::string* err = nullptr);
    bool configured() const { return n_cols_ > 0; }
    // depths[k] (width x height optical z, metres) of camera k, rendered at t_cam_us[k]. Returns true and fills
    // `out` when this frame completes a revolution's sector.
    bool push_frame(const std::vector<const float*>& depths, const std::vector<uint64_t>& t_cam_us,
                    const LidarSweepContext* ctx, RotatingScan& out);
    uint32_t sector_columns() const { return static_cast<uint32_t>(sector_.size()); }
    double column_azimuth_deg(uint32_t c) const;

private:
    struct Ray {
        int cam = -1;
        uint32_t pix = 0;
        float inv_cos = 0.0f;   // range = optical z * inv_cos
        Vec3 dir{};             // unit ray in the LiDAR frame
    };
    LidarMountConfig cfg_{};
    std::vector<LidarSourceCamera> cams_;
    uint32_t n_cols_ = 0;
    uint64_t period_us_ = 0;
    std::vector<uint32_t> sector_;          // emitted column indices, increasing (time order)
    std::vector<int32_t> sector_pos_;       // column -> index in sector_ (-1 outside)
    std::vector<Ray> rays_;                 // sector_.size() x rings
    // streaming state
    bool have_next_ = false;
    uint64_t g_next_ = 0;                   // next global column (rev * n_cols + c) to fill
    uint64_t cur_rev_ = 0;
    bool cur_valid_ = false;
    uint64_t last_frame_us_ = 0;
    double dt_frame_s_ = 1.0 / 60.0;
    RotatingScan cur_{};
    uint64_t cur_last_frame_us_ = 0;

    uint64_t col_time_us(uint64_t g) const { return (g * period_us_) / n_cols_; }
};

// Stamp of a GPU camera frame: the state stamp minus the frame's capture age (AcCameraStreamSlot).
inline uint64_t capture_stamp_us(uint64_t state_stamp_us, uint32_t capture_age_us) {
    return capture_age_us >= state_stamp_us ? state_stamp_us : state_stamp_us - capture_age_us;
}

}  // namespace ac_core
