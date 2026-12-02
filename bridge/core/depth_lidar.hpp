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
};

// Unproject a 32FC1 optical depth buffer (meters along camera optical +Z axis) into a
// multi-ring 3D LiDAR point cloud in ROS FLU lidar_link (+x fwd, +y left, +z up).
std::vector<LidarPoint> sample_lidar_from_depth(
    const float* depth_m,
    uint32_t width,
    uint32_t height,
    double vfov_deg,
    const LidarMountConfig& cfg,
    uint32_t horiz_stride = 1);

}  // namespace ac_core
