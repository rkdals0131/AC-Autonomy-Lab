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
    uint32_t horiz_stride,
    const LidarSweepContext* ctx) {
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
    const bool sweep = cfg.scan_period_s > 0.0;
    const bool distort = sweep && ctx && ctx->has_twist;
    const bool mask = cfg.self_mask && ctx;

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

            double range = static_cast<double>(z_opt) / dx;
            Vec3 p{range * dx, range * dy, range * dz};
            if (mask) {
                const Vec3 pb = ctx->mount_pos_base_m + ctx->mount_basis.to_world(p);
                const Vec3& lo = cfg.self_mask_min_base_m;
                const Vec3& hi = cfg.self_mask_max_base_m;
                if (pb.x > lo.x && pb.x < hi.x && pb.y > lo.y && pb.y < hi.y && pb.z > lo.z && pb.z < hi.z) {
                    continue;
                }
            }
            double t = 0.0;
            if (sweep) {
                t = (half_hfov - az) / (2.0 * kPi) * cfg.scan_period_s;
                if (distort) {
                    // Sensor frame at time t: p_t = R(w t)^T (p - v t) ~= p - v t - (w t) x p (first order).
                    p = p - ctx->v_sensor * t - cross(ctx->w_sensor * t, p);
                    range = norm(p);
                }
            }
            if (range < cfg.min_range_m || range > cfg.max_range_m) continue;

            LidarPoint pt{};
            pt.x = static_cast<float>(p.x);
            pt.y = static_cast<float>(p.y);
            pt.z = static_cast<float>(p.z);
            pt.range = static_cast<float>(range);
            pt.ring = static_cast<uint16_t>(r);
            pt.time = static_cast<float>(t);
            points.push_back(pt);
        }
    }
    return points;
}

LidarSweepContext make_sweep_context(const Vec3& mount_pos_base_m, const Vec3& mount_rpy_deg,
                                     const Vec3& v_ref_base, const Vec3& r_ref_base, const Vec3& omega_base,
                                     bool has_twist) {
    LidarSweepContext c{};
    c.mount_pos_base_m = mount_pos_base_m;
    c.mount_basis = basis_from_rpy_deg(mount_rpy_deg.x, mount_rpy_deg.y, mount_rpy_deg.z);
    c.has_twist = has_twist;
    const Vec3 v_mount = v_ref_base + cross(omega_base, mount_pos_base_m - r_ref_base);
    c.v_sensor = c.mount_basis.to_local(v_mount);
    c.w_sensor = c.mount_basis.to_local(omega_base);
    return c;
}

}  // namespace ac_core

namespace ac_core {

double RotatingLidar::column_azimuth_deg(uint32_t c) const {
    double az = 180.0 - 360.0 * static_cast<double>(c) / static_cast<double>(std::max<uint32_t>(1, n_cols_));
    while (az <= -180.0) az += 360.0;
    while (az > 180.0) az -= 360.0;
    return az;
}

bool RotatingLidar::configure(const LidarMountConfig& cfg, const std::vector<LidarSourceCamera>& cams,
                              std::string* err) {
    *this = RotatingLidar{};
    if (cfg.columns_per_rev == 0 || cfg.scan_period_s <= 0.0 || cfg.rings == 0 || cams.empty()) {
        if (err) *err = "rotating LiDAR needs columns_per_rev, scan_period_s, rings and a source camera";
        return false;
    }
    cfg_ = cfg;
    cams_ = cams;
    n_cols_ = cfg.columns_per_rev;
    period_us_ = static_cast<uint64_t>(std::llround(cfg.scan_period_s * 1e6));
    sector_pos_.assign(n_cols_, -1);
    for (uint32_t c = 0; c < n_cols_; ++c) {
        const double az = column_azimuth_deg(c);
        if (az >= cfg.az_min_deg - 1e-9 && az <= cfg.az_max_deg + 1e-9) {
            sector_pos_[c] = static_cast<int32_t>(sector_.size());
            sector_.push_back(c);
        }
    }
    if (sector_.empty()) {
        if (err) *err = "rotating LiDAR: no column in [az_min_deg, az_max_deg]";
        n_cols_ = 0;
        return false;
    }
    rays_.resize(sector_.size() * cfg.rings);
    for (size_t s = 0; s < sector_.size(); ++s) {
        const double az = column_azimuth_deg(sector_[s]) * kDegToRad;
        for (uint32_t r = 0; r < cfg.rings; ++r) {
            const double t_el = cfg.rings > 1 ? static_cast<double>(r) / static_cast<double>(cfg.rings - 1) : 0.5;
            const double el = (cfg.min_elev_deg + t_el * (cfg.max_elev_deg - cfg.min_elev_deg)) * kDegToRad;
            const Vec3 dir{std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
            Ray best{};
            double best_x = 0.0;
            for (size_t k = 0; k < cams.size(); ++k) {
                const auto& cam = cams[k];
                const Vec3 d = cam.axes_in_lidar.to_local(dir);
                if (d.x <= 1e-3 || d.x <= best_x) continue;
                const double f = 0.5 * static_cast<double>(cam.height) / std::tan(0.5 * cam.vfov_deg * kDegToRad);
                const double u = 0.5 * cam.width + f * (-d.y / d.x);
                const double v = 0.5 * cam.height + f * (-d.z / d.x);
                const long ui = std::lround(u), vi = std::lround(v);
                if (ui < 0 || vi < 0 || ui >= static_cast<long>(cam.width) || vi >= static_cast<long>(cam.height)) continue;
                best_x = d.x;
                best.cam = static_cast<int>(k);
                best.pix = static_cast<uint32_t>(vi) * cam.width + static_cast<uint32_t>(ui);
                best.inv_cos = static_cast<float>(1.0 / d.x);
                best.dir = dir;
            }
            if (best.cam < 0) {
                if (err) {
                    *err = "rotating LiDAR: no source camera sees azimuth " + std::to_string(az * kRadToDeg) +
                           " deg, elevation " + std::to_string(el * kRadToDeg) + " deg";
                }
                n_cols_ = 0;
                return false;
            }
            rays_[s * cfg.rings + r] = best;
        }
    }
    return true;
}

bool RotatingLidar::push_frame(const std::vector<const float*>& depths, const std::vector<uint64_t>& t_cam_us,
                               const LidarSweepContext* ctx, RotatingScan& out) {
    if (n_cols_ == 0 || depths.size() != cams_.size() || t_cam_us.size() != cams_.size()) return false;
    uint64_t t_f = 0;
    for (size_t k = 0; k < cams_.size(); ++k) {
        if (!depths[k]) return false;
        t_f = std::max(t_f, t_cam_us[k]);
    }
    if (have_next_ && t_f <= last_frame_us_) {
        if (t_f + period_us_ >= last_frame_us_) return false;    // the same frame again
        have_next_ = false;                                      // the clock went back: start over
    }
    if (have_next_) {
        const double dt = static_cast<double>(t_f - last_frame_us_) * 1e-6;
        if (dt > 0.004 && dt < 0.05) dt_frame_s_ = 0.9 * dt_frame_s_ + 0.1 * dt;
    }
    const uint64_t half_us = static_cast<uint64_t>(0.5e6 * dt_frame_s_);
    const uint64_t gap_us = std::max<uint64_t>(period_us_, 3 * 2 * half_us);
    if (!have_next_ || col_time_us(g_next_) + gap_us < t_f) {
        // start (or a pause / skipped frames longer than a revolution): resume at the columns of this frame and
        // drop the revolution in progress
        const uint64_t t0 = t_f > half_us ? t_f - half_us : 0;
        g_next_ = (t0 * n_cols_ + period_us_ - 1) / period_us_;
        have_next_ = true;
        cur_rev_ = UINT64_MAX;
        cur_valid_ = false;
    }
    last_frame_us_ = t_f;
    const uint64_t horizon = t_f + half_us;
    const bool distort = ctx && ctx->has_twist;
    const bool mask = cfg_.self_mask && ctx;
    const uint32_t rings = cfg_.rings;
    bool done = false;
    while (col_time_us(g_next_) < horizon) {
        const uint64_t rev = g_next_ / n_cols_;
        const uint32_t c = static_cast<uint32_t>(g_next_ % n_cols_);
        if (rev != cur_rev_) {
            cur_rev_ = rev;
            cur_ = RotatingScan{};
            cur_.stamp_us = col_time_us(rev * n_cols_);
            cur_valid_ = c <= sector_.front();
            cur_last_frame_us_ = 0;
        }
        const int32_t sp = sector_pos_[c];
        if (sp >= 0 && cur_valid_) {
            const uint64_t t_col = col_time_us(g_next_);
            if (cur_last_frame_us_ != t_f) {
                cur_.frames_used += 1;
                cur_last_frame_us_ = t_f;
            }
            const float t_rel = static_cast<float>(static_cast<double>(t_col - cur_.stamp_us) * 1e-6);
            for (uint32_t r = 0; r < rings; ++r) {
                const Ray& ray = rays_[static_cast<size_t>(sp) * rings + r];
                const double dt = static_cast<double>(static_cast<int64_t>(t_col - t_cam_us[ray.cam])) * 1e-6;
                cur_.max_residual_s = std::max(cur_.max_residual_s, std::abs(dt));
                const float z_opt = depths[ray.cam][ray.pix];
                if (!std::isfinite(z_opt) || z_opt <= 0.0f) continue;
                double range = static_cast<double>(z_opt) * ray.inv_cos;
                Vec3 p = ray.dir * range;
                if (mask) {
                    const Vec3 pb = ctx->mount_pos_base_m + ctx->mount_basis.to_world(p);
                    const Vec3& lo = cfg_.self_mask_min_base_m;
                    const Vec3& hi = cfg_.self_mask_max_base_m;
                    if (pb.x > lo.x && pb.x < hi.x && pb.y > lo.y && pb.y < hi.y && pb.z > lo.z && pb.z < hi.z) {
                        continue;
                    }
                }
                if (distort) {
                    // seen from the sensor at the column time instead of the frame's capture time (first order)
                    p = p - ctx->v_sensor * dt - cross(ctx->w_sensor * dt, p);
                    range = norm(p);
                }
                if (range < cfg_.min_range_m || range > cfg_.max_range_m) continue;
                LidarPoint pt{};
                pt.x = static_cast<float>(p.x);
                pt.y = static_cast<float>(p.y);
                pt.z = static_cast<float>(p.z);
                pt.range = static_cast<float>(range);
                pt.ring = static_cast<uint16_t>(r);
                pt.time = t_rel;
                cur_.points.push_back(pt);
            }
            if (c == sector_.back()) {
                cur_.last_column_us = t_col;
                out = std::move(cur_);
                cur_ = RotatingScan{};
                cur_valid_ = false;
                done = true;
            }
        }
        ++g_next_;
        if (done) break;
    }
    return done;
}

}  // namespace ac_core
