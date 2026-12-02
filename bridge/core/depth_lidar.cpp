#include "depth_lidar.hpp"
#include <algorithm>
#include <cmath>

namespace ac_core {

std::vector<LidarPoint> sample_lidar_from_depth(
    const float* depth_m,
    uint32_t width,
    uint32_t height,
    double vfov_deg,
    const LidarMountConfig& cfg,
    uint32_t horiz_stride) {
    std::vector<LidarPoint> points;
    if (!depth_m || width < 2 || height < 2 || cfg.rings == 0 || cfg.horiz_samples == 0) {
        return points;
    }

    const uint32_t stride = std::max<uint32_t>(1, horiz_stride);
    const double fy = 0.5 * static_cast<double>(height) / std::tan(0.5 * vfov_deg * kDegToRad);
    const double fx = fy;  // Square pixels
    const double cx = 0.5 * static_cast<double>(width);
    const double cy = 0.5 * static_cast<double>(height);

    const double half_hfov = 0.5 * cfg.horiz_fov_deg * kDegToRad;
    const double min_el = cfg.min_elev_deg * kDegToRad;
    const double max_el = cfg.max_elev_deg * kDegToRad;

    points.reserve(static_cast<size_t>(cfg.rings) * ((cfg.horiz_samples + stride - 1) / stride));

    for (uint32_t r = 0; r < cfg.rings; ++r) {
        const double t_el = (cfg.rings > 1)
            ? static_cast<double>(r) / static_cast<double>(cfg.rings - 1)
            : 0.5;
        const double el = min_el + t_el * (max_el - min_el);
        const double cos_el = std::cos(el);
        const double sin_el = std::sin(el);

        for (uint32_t h = 0; h < cfg.horiz_samples; h += stride) {
            const double t_az = (cfg.horiz_samples > 1)
                ? static_cast<double>(h) / static_cast<double>(cfg.horiz_samples - 1)
                : 0.5;
            // Azimuth +left to -right in FLU
            const double az = half_hfov - t_az * (2.0 * half_hfov);

            // Unit ray in camera FLU (+x fwd, +y left, +z up)
            const double dx = cos_el * std::cos(az);
            const double dy = cos_el * std::sin(az);
            const double dz = sin_el;
            if (dx <= 1e-3) continue;

            // Project to optical frame (+x_opt = -y_flu, +y_opt = -z_flu, +z_opt = +x_flu)
            const double u = cx + fx * (-dy / dx);
            const double v = cy + fy * (-dz / dx);
            const int ui = static_cast<int>(std::lround(u));
            const int vi = static_cast<int>(std::lround(v));
            if (ui < 0 || ui >= static_cast<int>(width) || vi < 0 || vi >= static_cast<int>(height)) {
                continue;
            }

            const float z_opt = depth_m[static_cast<size_t>(vi) * width + static_cast<size_t>(ui)];
            if (!std::isfinite(z_opt) || z_opt <= 0.0f) continue;

            const double range = static_cast<double>(z_opt) / dx;
            if (range < cfg.min_range_m || range > cfg.max_range_m) continue;

            LidarPoint pt{};
            pt.x = static_cast<float>(range * dx);
            pt.y = static_cast<float>(range * dy);
            pt.z = static_cast<float>(range * dz);
            pt.range = static_cast<float>(range);
            pt.ring = static_cast<uint16_t>(r);
            points.push_back(pt);
        }
    }
    return points;
}

}  // namespace ac_core
