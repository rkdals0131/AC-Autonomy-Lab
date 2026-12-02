#pragma once
#include "coord_frames.hpp"
#include "track_loader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ac_core {

struct PathFollowerConfig {
    double wheelbase_m = 1.55;
    double max_wheel_steer_rad = 24.0 * kDegToRad;
    double lookahead_min_m = 2.0;
    double lookahead_gain_s = 0.22;
    double lookahead_max_m = 6.5;
    double stanley_gain = 1.6;
    double max_speed_mps = 14.0;
    double min_speed_mps = 3.0;
    double max_lat_accel_mps2 = 8.5;
    double max_lon_accel_mps2 = 6.0;
    double max_lon_brake_mps2 = 9.0;
    double kp_speed = 0.35;
    double ki_speed = 0.06;
    int32_t gear_count = 6;
    bool auto_shift = true;
    double shift_up_rpm = 11500.0;
    double shift_down_rpm = 6000.0;
};

struct ControlOutput {
    float steer_norm = 0.0f;   // [-1, 1] positive-left
    float throttle = 0.0f;     // [0, 1]
    float brake = 0.0f;        // [0, 1]
    float clutch = 1.0f;       // [0, 1] (1 = engaged/pedal up)
    int32_t requested_gear = -2;
    double target_speed_mps = 0.0;
    double cross_track_error_m = 0.0;
    double heading_error_rad = 0.0;
    size_t closest_index = 0;
};

struct PathWaypoint {
    Vec3 pos{};
    double heading_rad = 0.0;
    double curvature = 0.0;
    double target_speed_mps = 5.0;
};

class PathFollower {
public:
    explicit PathFollower(const PathFollowerConfig& cfg = {}) : cfg_(cfg) {}

    void set_config(const PathFollowerConfig& cfg) { cfg_ = cfg; }

    void set_path(const std::vector<Vec3>& points, bool closed) {
        closed_ = closed;
        waypoints_.clear();
        const size_t n = points.size();
        if (n < 2) return;

        waypoints_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            waypoints_[i].pos = points[i];
        }

        auto idx = [&](int i) -> size_t {
            if (closed_) {
                int m = i % static_cast<int>(n);
                if (m < 0) m += static_cast<int>(n);
                return static_cast<size_t>(m);
            }
            return static_cast<size_t>(std::clamp(i, 0, static_cast<int>(n) - 1));
        };

        // Headings and discrete Menger curvature
        for (size_t i = 0; i < n; ++i) {
            const Vec3& p0 = waypoints_[idx(static_cast<int>(i) - 1)].pos;
            const Vec3& p1 = waypoints_[i].pos;
            const Vec3& p2 = waypoints_[idx(static_cast<int>(i) + 1)].pos;
            const double dx = p2.x - p0.x;
            const double dy = p2.y - p0.y;
            waypoints_[i].heading_rad = std::atan2(dy, dx);

            const double a = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const double b = std::hypot(p2.x - p1.x, p2.y - p1.y);
            const double c = std::hypot(p2.x - p0.x, p2.y - p0.y);
            const double area2 = std::abs((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x));
            const double denom = a * b * c;
            waypoints_[i].curvature = (denom > 1e-6) ? (2.0 * area2 / denom) : 0.0;
            const double v_lat = (waypoints_[i].curvature > 1e-4)
                ? std::sqrt(cfg_.max_lat_accel_mps2 / waypoints_[i].curvature)
                : cfg_.max_speed_mps;
            waypoints_[i].target_speed_mps = std::clamp(v_lat, cfg_.min_speed_mps, cfg_.max_speed_mps);
        }

        // Forward-backward speed profile pass respecting acceleration & braking limits
        const int passes = closed_ ? 2 : 1;
        for (int pass = 0; pass < passes; ++pass) {
            for (size_t i = 1; i < n; ++i) {
                const double ds = std::hypot(
                    waypoints_[i].pos.x - waypoints_[i - 1].pos.x,
                    waypoints_[i].pos.y - waypoints_[i - 1].pos.y);
                const double v_prev = waypoints_[i - 1].target_speed_mps;
                const double v_max = std::sqrt(v_prev * v_prev + 2.0 * cfg_.max_lon_accel_mps2 * ds);
                waypoints_[i].target_speed_mps = std::min(waypoints_[i].target_speed_mps, v_max);
            }
            if (closed_) {
                const double ds = std::hypot(
                    waypoints_[0].pos.x - waypoints_[n - 1].pos.x,
                    waypoints_[0].pos.y - waypoints_[n - 1].pos.y);
                const double v_prev = waypoints_[n - 1].target_speed_mps;
                waypoints_[0].target_speed_mps = std::min(
                    waypoints_[0].target_speed_mps,
                    std::sqrt(v_prev * v_prev + 2.0 * cfg_.max_lon_accel_mps2 * ds));
            }
            for (int i = static_cast<int>(n) - 2; i >= 0; --i) {
                const double ds = std::hypot(
                    waypoints_[i + 1].pos.x - waypoints_[i].pos.x,
                    waypoints_[i + 1].pos.y - waypoints_[i].pos.y);
                const double v_next = waypoints_[i + 1].target_speed_mps;
                const double v_max = std::sqrt(v_next * v_next + 2.0 * cfg_.max_lon_brake_mps2 * ds);
                waypoints_[i].target_speed_mps = std::min(waypoints_[i].target_speed_mps, v_max);
            }
            if (closed_) {
                const double ds = std::hypot(
                    waypoints_[0].pos.x - waypoints_[n - 1].pos.x,
                    waypoints_[0].pos.y - waypoints_[n - 1].pos.y);
                const double v_next = waypoints_[0].target_speed_mps;
                waypoints_[n - 1].target_speed_mps = std::min(
                    waypoints_[n - 1].target_speed_mps,
                    std::sqrt(v_next * v_next + 2.0 * cfg_.max_lon_brake_mps2 * ds));
            }
        }
        if (!closed_ && n > 0) {
            waypoints_.back().target_speed_mps = 0.0;
        }
        speed_integrator_ = 0.0;
        has_last_index_ = false;
        last_index_ = 0;
    }

    static double wrap_angle(double a) {
        while (a > kPi) a -= 2.0 * kPi;
        while (a < -kPi) a += 2.0 * kPi;
        return a;
    }

    ControlOutput compute(
        double x,
        double y,
        double yaw,
        double speed_mps,
        double dt,
        int32_t current_gear = 1,
        double current_rpm = 0.0) {
        ControlOutput out{};
        if (waypoints_.size() < 2) {
            out.brake = 0.5f;
            return out;
        }

        // Closest waypoint (local forward window first to handle self-intersecting Skidpad figure-8s)
        const size_t n_pts = waypoints_.size();
        size_t best = 0;
        double best_d2 = 1e18;
        if (has_last_index_) {
            const int base = static_cast<int>(last_index_);
            for (int off = -8; off <= 40; ++off) {
                int cand = base + off;
                if (closed_) {
                    cand %= static_cast<int>(n_pts);
                    if (cand < 0) cand += static_cast<int>(n_pts);
                } else {
                    if (cand < 0 || cand >= static_cast<int>(n_pts)) continue;
                }
                const size_t idx_c = static_cast<size_t>(cand);
                const double dx = waypoints_[idx_c].pos.x - x;
                const double dy = waypoints_[idx_c].pos.y - y;
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = idx_c;
                }
            }
        }
        if (!has_last_index_ || best_d2 > 64.0) {
            best_d2 = 1e18;
            for (size_t i = 0; i < n_pts; ++i) {
                const double dx = waypoints_[i].pos.x - x;
                const double dy = waypoints_[i].pos.y - y;
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = i;
                }
            }
        }
        last_index_ = best;
        has_last_index_ = true;
        out.closest_index = best;

        const auto& wp = waypoints_[best];
        const double dx0 = x - wp.pos.x;
        const double dy0 = y - wp.pos.y;
        // Signed cross-track error (+left of path)
        out.cross_track_error_m = -std::sin(wp.heading_rad) * dx0 + std::cos(wp.heading_rad) * dy0;
        out.heading_error_rad = wrap_angle(wp.heading_rad - yaw);

        // Lookahead target point
        const double ld = std::clamp(
            cfg_.lookahead_min_m + cfg_.lookahead_gain_s * speed_mps,
            cfg_.lookahead_min_m,
            cfg_.lookahead_max_m);
        size_t target_idx = best;
        double accum = 0.0;
        const size_t n = waypoints_.size();
        for (size_t step = 0; step < n; ++step) {
            const size_t next = (target_idx + 1 < n) ? (target_idx + 1) : (closed_ ? 0 : target_idx);
            if (next == target_idx) break;
            accum += std::hypot(
                waypoints_[next].pos.x - waypoints_[target_idx].pos.x,
                waypoints_[next].pos.y - waypoints_[target_idx].pos.y);
            target_idx = next;
            if (accum >= ld) break;
        }

        const auto& target = waypoints_[target_idx];
        const double alpha = wrap_angle(std::atan2(target.pos.y - y, target.pos.x - x) - yaw);
        const double dist = std::max(0.5, std::hypot(target.pos.x - x, target.pos.y - y));
        const double delta_pp = std::atan2(2.0 * cfg_.wheelbase_m * std::sin(alpha), dist);

        // Mild Stanley cross-track damping blended with Pure Pursuit
        const double delta_ct = std::atan2(-cfg_.stanley_gain * out.cross_track_error_m, speed_mps + 1.5);
        const double delta = std::clamp(delta_pp + 0.55 * delta_ct, -cfg_.max_wheel_steer_rad, cfg_.max_wheel_steer_rad);
        out.steer_norm = static_cast<float>(std::clamp(delta / cfg_.max_wheel_steer_rad, -1.0, 1.0));

        // Longitudinal speed PI
        out.target_speed_mps = std::min(wp.target_speed_mps, target.target_speed_mps);
        const double err = out.target_speed_mps - speed_mps;
        if (dt > 0.0 && dt < 0.2) {
            speed_integrator_ = std::clamp(speed_integrator_ + err * dt, -4.0, 4.0);
        }
        const double u = cfg_.kp_speed * err + cfg_.ki_speed * speed_integrator_;
        if (u >= 0.0) {
            out.throttle = static_cast<float>(std::clamp(u, 0.0, 1.0));
            out.brake = 0.0f;
        } else {
            out.throttle = 0.0f;
            out.brake = static_cast<float>(std::clamp(-u, 0.0, 1.0));
        }

        // Gear selector (neutral -> 1st on launch, sequential upshift/downshift for multi-gear cars)
        if (cfg_.auto_shift && cfg_.gear_count > 1) {
            if (current_gear <= 0 && out.target_speed_mps > 0.2) {
                out.requested_gear = 1;
            } else if (current_gear >= 1 && current_gear < cfg_.gear_count && current_rpm >= cfg_.shift_up_rpm) {
                out.requested_gear = current_gear + 1;
            } else if (current_gear > 1 && current_rpm > 100.0 && current_rpm <= cfg_.shift_down_rpm) {
                out.requested_gear = current_gear - 1;
            }
        } else if (current_gear <= 0 && out.target_speed_mps > 0.2) {
            out.requested_gear = 1;
        }

        return out;
    }

    const std::vector<PathWaypoint>& waypoints() const { return waypoints_; }

private:
    PathFollowerConfig cfg_;
    bool closed_ = false;
    std::vector<PathWaypoint> waypoints_;
    double speed_integrator_ = 0.0;
    bool has_last_index_ = false;
    size_t last_index_ = 0;
};

}  // namespace ac_core
