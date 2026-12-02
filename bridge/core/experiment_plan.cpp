#include "experiment_plan.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>

namespace ac_exp {

double wrap_pi(double a) {
    if (!std::isfinite(a)) return 0.0;
    a = std::fmod(a + kPi, 2.0 * kPi);
    if (a < 0.0) a += 2.0 * kPi;
    return a - kPi;
}

// ------------------------------- SafeArea -------------------------------

void SafeArea::add_circle(const Vec2& c, double r, const std::string& name) {
    SafeShape s{};
    s.kind = SafeShape::Kind::Circle;
    s.name = name;
    s.center = c;
    s.radius = r;
    shapes_.push_back(s);
}

void SafeArea::add_polygon(const std::vector<Vec2>& pts, const std::string& name) {
    SafeShape s{};
    s.kind = SafeShape::Kind::Polygon;
    s.name = name;
    s.polygon = pts;
    shapes_.push_back(s);
}

namespace {

double segment_distance(const Vec2& p, const Vec2& a, const Vec2& b) {
    const double vx = b.x - a.x, vy = b.y - a.y;
    const double wx = p.x - a.x, wy = p.y - a.y;
    const double vv = vx * vx + vy * vy;
    double t = vv > 1e-12 ? (wx * vx + wy * vy) / vv : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    const double dx = a.x + t * vx - p.x;
    const double dy = a.y + t * vy - p.y;
    return std::sqrt(dx * dx + dy * dy);
}

bool point_in_polygon(const Vec2& p, const std::vector<Vec2>& poly) {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2& a = poly[i];
        const Vec2& b = poly[j];
        if (((a.y > p.y) != (b.y > p.y)) && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) {
            inside = !inside;
        }
    }
    return inside;
}

}  // namespace

double SafeArea::clearance(const Vec2& p) const {
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& s : shapes_) {
        double c = 0.0;
        if (s.kind == SafeShape::Kind::Circle) {
            c = s.radius - std::hypot(p.x - s.center.x, p.y - s.center.y);
        } else {
            if (s.polygon.size() < 3) continue;
            double d = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < s.polygon.size(); ++i) {
                d = std::min(d, segment_distance(p, s.polygon[i], s.polygon[(i + 1) % s.polygon.size()]));
            }
            c = point_in_polygon(p, s.polygon) ? d : -d;
        }
        best = std::max(best, c);
    }
    return best;
}

// ------------------------------- Route -------------------------------

Route Route::line(const Vec2& start, double heading, double length) {
    Route r{};
    r.kind_ = Kind::Line;
    r.start = start;
    r.heading = heading;
    r.length_m = length;
    return r;
}

Route Route::circle(const Vec2& center, double radius, bool clockwise) {
    Route r{};
    r.kind_ = Kind::Circle;
    r.center = center;
    r.radius = radius;
    r.clockwise = clockwise;
    return r;
}

double Route::length() const {
    return kind_ == Kind::Line ? length_m : 2.0 * kPi * radius;
}

double Route::curvature() const {
    if (kind_ == Kind::Line || radius <= 0.0) return 0.0;
    return clockwise ? -1.0 / radius : 1.0 / radius;
}

RouteProjection Route::project(const Vec2& p) const {
    RouteProjection out{};
    if (kind_ == Kind::Line) {
        const double dx = std::cos(heading), dy = std::sin(heading);
        const double rx = p.x - start.x, ry = p.y - start.y;
        out.s = rx * dx + ry * dy;
        out.cte = dx * ry - dy * rx;
        out.heading = heading;
        out.curvature = 0.0;
        out.remaining = length_m - out.s;
        out.point = {start.x + dx * out.s, start.y + dy * out.s};
        return out;
    }
    const double rx = p.x - center.x, ry = p.y - center.y;
    const double dist = std::hypot(rx, ry);
    const double theta = std::atan2(ry, rx);
    out.s = clockwise ? -radius * theta : radius * theta;
    out.heading = wrap_pi(clockwise ? theta - kPi / 2.0 : theta + kPi / 2.0);
    out.curvature = curvature();
    out.cte = clockwise ? dist - radius : radius - dist;
    out.remaining = std::numeric_limits<double>::infinity();
    out.point = {center.x + radius * std::cos(theta), center.y + radius * std::sin(theta)};
    return out;
}

Vec2 Route::point_at(double s) const {
    if (kind_ == Kind::Line) {
        return {start.x + std::cos(heading) * s, start.y + std::sin(heading) * s};
    }
    const double theta = clockwise ? -s / radius : s / radius;
    return {center.x + radius * std::cos(theta), center.y + radius * std::sin(theta)};
}

double Route::heading_at(double s) const {
    if (kind_ == Kind::Line) return heading;
    const double theta = clockwise ? -s / radius : s / radius;
    return wrap_pi(clockwise ? theta - kPi / 2.0 : theta + kPi / 2.0);
}

Pose2 Route::entry_pose(const Vec2& near) const {
    if (kind_ == Kind::Line) return {start.x, start.y, heading};
    const auto pr = project(near);
    return {pr.point.x, pr.point.y, pr.heading};
}

// ------------------------------- Plan parsing -------------------------------

const std::vector<std::string>& known_maneuver_types() {
    static const std::vector<std::string> kTypes{
        "coast_down", "full_throttle", "brake_step", "steady_state_circle", "ramp_steer",
        "step_steer", "chirp", "multisine", "prbs",
    };
    return kTypes;
}

const std::vector<std::string>& known_reset_methods() {
    static const std::vector<std::string> kMethods{"teleport", "reset_to_track", "restart_session", "teleport_to_pits"};
    return kMethods;
}

namespace {

bool read_vec2(const nlohmann::json& j, Vec2& out) {
    if (j.is_array() && j.size() == 2 && j[0].is_number() && j[1].is_number()) {
        out = {j[0].get<double>(), j[1].get<double>()};
        return true;
    }
    if (j.is_object() && j.contains("x") && j.contains("y")) {
        out = {j["x"].get<double>(), j["y"].get<double>()};
        return true;
    }
    return false;
}

template <typename T>
void opt(const nlohmann::json& j, const char* key, T& field) {
    if (j.is_object() && j.contains(key) && !j[key].is_null()) field = j[key].get<T>();
}

void warn_unknown_keys(const nlohmann::json& j, const std::set<std::string>& known, const std::string& where,
                       std::vector<std::string>* warnings) {
    if (!warnings || !j.is_object()) return;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!it.key().empty() && it.key()[0] == '_') continue;  // "_comment" etc.
        if (!known.count(it.key())) warnings->push_back("unknown key '" + it.key() + "' in " + where);
    }
}

}  // namespace

bool parse_plan(const nlohmann::json& j, Plan& out, std::vector<std::string>* warnings, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    try {
        out = Plan{};
        out.raw = j;
        if (!j.is_object()) return fail("plan must be a JSON object");
        warn_unknown_keys(j,
                          {"name", "description", "track_id", "car_id", "safe_area_validated_in_game", "safe_area",
                           "start_poses", "routes", "limits", "reset", "controller", "maneuvers", "plan_repeats",
                           "max_attempts_per_run", "shuffle", "seed"},
                          "plan", warnings);
        out.name = j.value("name", std::string("unnamed"));
        out.description = j.value("description", std::string());
        out.track_id = j.value("track_id", std::string());
        out.car_id = j.value("car_id", std::string());
        out.safe_area_validated_in_game = j.value("safe_area_validated_in_game", false);
        out.plan_repeats = j.value("plan_repeats", 1);
        out.max_attempts_per_run = std::max(1, j.value("max_attempts_per_run", 2));
        out.shuffle = j.value("shuffle", false);
        out.seed = j.value("seed", 1u);

        // Safe area
        if (!j.contains("safe_area")) return fail("plan needs a safe_area");
        const auto& sa = j["safe_area"];
        const nlohmann::json shapes = sa.is_array() ? sa : nlohmann::json::array({sa});
        for (const auto& s : shapes) {
            const std::string type = s.value("type", std::string());
            const std::string nm = s.value("name", std::string());
            if (type == "circle") {
                Vec2 c{};
                if (!s.contains("center") || !read_vec2(s["center"], c)) return fail("safe_area circle needs center [x, y]");
                const double r = s.value("radius", 0.0);
                if (!(r > 0.0)) return fail("safe_area circle needs radius > 0");
                out.safe_area.add_circle(c, r, nm);
            } else if (type == "polygon") {
                std::vector<Vec2> pts;
                if (!s.contains("points") || !s["points"].is_array()) return fail("safe_area polygon needs points");
                for (const auto& p : s["points"]) {
                    Vec2 v{};
                    if (!read_vec2(p, v)) return fail("safe_area polygon point must be [x, y]");
                    pts.push_back(v);
                }
                if (pts.size() < 3) return fail("safe_area polygon needs >= 3 points");
                out.safe_area.add_polygon(pts, nm);
            } else {
                return fail("safe_area shape type must be 'circle' or 'polygon'");
            }
        }
        if (out.safe_area.empty()) return fail("safe_area is empty");

        // Start poses
        if (j.contains("start_poses")) {
            for (auto it = j["start_poses"].begin(); it != j["start_poses"].end(); ++it) {
                if (!it.key().empty() && it.key()[0] == '_') continue;
                const auto& p = it.value();
                Pose2 pose{};
                pose.x = p.at("x").get<double>();
                pose.y = p.at("y").get<double>();
                pose.yaw = p.value("yaw_deg", 0.0) * kDegToRad;
                out.start_poses[it.key()] = pose;
            }
        }

        // Routes
        if (j.contains("routes")) {
            for (auto it = j["routes"].begin(); it != j["routes"].end(); ++it) {
                if (!it.key().empty() && it.key()[0] == '_') continue;
                const auto& r = it.value();
                const std::string type = r.value("type", std::string());
                if (type == "line") {
                    Vec2 s{};
                    if (!r.contains("start") || !read_vec2(r["start"], s)) return fail("route '" + it.key() + "' needs start [x, y]");
                    const double len = r.value("length_m", 0.0);
                    if (!(len > 0.0)) return fail("route '" + it.key() + "' needs length_m > 0");
                    out.routes[it.key()] = Route::line(s, r.value("heading_deg", 0.0) * kDegToRad, len);
                } else if (type == "circle") {
                    Vec2 c{};
                    if (!r.contains("center") || !read_vec2(r["center"], c)) return fail("route '" + it.key() + "' needs center [x, y]");
                    const double rad = r.value("radius", 0.0);
                    if (!(rad > 1.0)) return fail("route '" + it.key() + "' needs radius > 1 m");
                    const std::string dir = r.value("direction", std::string("ccw"));
                    if (dir != "cw" && dir != "ccw") return fail("route '" + it.key() + "' direction must be cw or ccw");
                    out.routes[it.key()] = Route::circle(c, rad, dir == "cw");
                } else {
                    return fail("route '" + it.key() + "' type must be 'line' or 'circle'");
                }
            }
        }

        // Limits
        if (j.contains("limits")) {
            const auto& l = j["limits"];
            warn_unknown_keys(l,
                              {"max_speed_mps", "overspeed_margin_mps", "max_yaw_rate_radps", "max_sideslip_deg",
                               "sideslip_min_speed_mps", "spin_hold_s", "max_route_heading_error_deg", "stale_state_s",
                               "standstill_speed_mps", "settle_hold_s", "safe_area_margin_m", "route_end_margin_m",
                               "route_end_decel_mps2", "timeouts_s"},
                              "limits", warnings);
            auto& L = out.limits;
            opt(l, "max_speed_mps", L.max_speed_mps);
            opt(l, "overspeed_margin_mps", L.overspeed_margin_mps);
            opt(l, "max_yaw_rate_radps", L.max_yaw_rate_radps);
            opt(l, "max_sideslip_deg", L.max_sideslip_deg);
            opt(l, "sideslip_min_speed_mps", L.sideslip_min_speed_mps);
            opt(l, "spin_hold_s", L.spin_hold_s);
            opt(l, "max_route_heading_error_deg", L.max_route_heading_error_deg);
            opt(l, "stale_state_s", L.stale_state_s);
            opt(l, "standstill_speed_mps", L.standstill_speed_mps);
            opt(l, "settle_hold_s", L.settle_hold_s);
            opt(l, "safe_area_margin_m", L.safe_area_margin_m);
            opt(l, "route_end_margin_m", L.route_end_margin_m);
            opt(l, "route_end_decel_mps2", L.route_end_decel_mps2);
            if (l.contains("timeouts_s")) {
                const auto& t = l["timeouts_s"];
                warn_unknown_keys(t, {"reset", "settle", "arm", "prep", "excite", "recover", "disarm"}, "limits.timeouts_s",
                                  warnings);
                opt(t, "reset", L.timeouts.reset_s);
                opt(t, "settle", L.timeouts.settle_s);
                opt(t, "arm", L.timeouts.arm_s);
                opt(t, "prep", L.timeouts.prep_s);
                opt(t, "excite", L.timeouts.excite_s);
                opt(t, "recover", L.timeouts.recover_s);
                opt(t, "disarm", L.timeouts.disarm_s);
            }
            if (L.max_speed_mps <= 0.0) return fail("limits.max_speed_mps must be > 0");
            if (L.route_end_decel_mps2 <= 0.1) return fail("limits.route_end_decel_mps2 must be > 0.1");
        }

        // Reset policy
        if (j.contains("reset")) {
            const auto& r = j["reset"];
            warn_unknown_keys(r,
                              {"methods", "pos_tolerance_m", "yaw_tolerance_deg", "verify_timeout_ms", "result_timeout_s",
                               "max_consecutive_failures", "fuel_mult", "max_rounds", "retry_backoff_s",
                               "failure_pause_s"},
                              "reset", warnings);
            auto& R = out.reset;
            if (r.contains("methods")) R.methods = r["methods"].get<std::vector<std::string>>();
            opt(r, "pos_tolerance_m", R.pos_tolerance_m);
            opt(r, "yaw_tolerance_deg", R.yaw_tolerance_deg);
            opt(r, "verify_timeout_ms", R.verify_timeout_ms);
            opt(r, "result_timeout_s", R.result_timeout_s);
            opt(r, "max_consecutive_failures", R.max_consecutive_failures);
            opt(r, "fuel_mult", R.fuel_mult);
            opt(r, "max_rounds", R.max_rounds);
            opt(r, "retry_backoff_s", R.retry_backoff_s);
            opt(r, "failure_pause_s", R.failure_pause_s);
            const auto& known = known_reset_methods();
            if (R.methods.empty()) return fail("reset.methods is empty");
            for (const auto& m : R.methods) {
                if (std::find(known.begin(), known.end(), m) == known.end()) return fail("unknown reset method '" + m + "'");
            }
        }

        // Controller
        if (j.contains("controller")) {
            const auto& c = j["controller"];
            auto& C = out.controller;
            warn_unknown_keys(c,
                              {"vehicle_from_relay", "wheelbase_m", "max_wheel_steer_deg", "gear_count", "auto_shift",
                               "shift_up_rpm", "shift_down_rpm", "lookahead_min_m", "lookahead_gain_s",
                               "lookahead_max_m", "cte_gain", "speed_kp", "speed_ki", "speed_integral_limit",
                               "brake_scale", "max_throttle", "prep_speed_tolerance_mps", "prep_settle_s",
                               "prep_max_cte_m", "prep_max_heading_error_deg", "align_speed_mps", "align_cte_m",
                               "align_heading_deg", "standstill_brake", "recover_brake", "spin_recover_brake",
                               "recover_track_min_speed_mps", "trim_window_s", "command_hz", "transfer_speed_mps",
                               "transfer_join_cte_m", "transfer_join_heading_deg", "transfer_join_max_s_m",
                               "transfer_max_offset_m", "transfer_timeout_s"},
                              "controller", warnings);
            opt(c, "vehicle_from_relay", C.vehicle_from_relay);
            opt(c, "wheelbase_m", C.wheelbase_m);
            opt(c, "max_wheel_steer_deg", C.max_wheel_steer_deg);
            opt(c, "gear_count", C.gear_count);
            opt(c, "auto_shift", C.auto_shift);
            opt(c, "shift_up_rpm", C.shift_up_rpm);
            opt(c, "shift_down_rpm", C.shift_down_rpm);
            opt(c, "lookahead_min_m", C.lookahead_min_m);
            opt(c, "lookahead_gain_s", C.lookahead_gain_s);
            opt(c, "lookahead_max_m", C.lookahead_max_m);
            opt(c, "cte_gain", C.cte_gain);
            opt(c, "speed_kp", C.speed_kp);
            opt(c, "speed_ki", C.speed_ki);
            opt(c, "speed_integral_limit", C.speed_integral_limit);
            opt(c, "brake_scale", C.brake_scale);
            opt(c, "max_throttle", C.max_throttle);
            opt(c, "prep_speed_tolerance_mps", C.prep_speed_tolerance_mps);
            opt(c, "prep_settle_s", C.prep_settle_s);
            opt(c, "prep_max_cte_m", C.prep_max_cte_m);
            opt(c, "prep_max_heading_error_deg", C.prep_max_heading_error_deg);
            opt(c, "align_speed_mps", C.align_speed_mps);
            opt(c, "align_cte_m", C.align_cte_m);
            opt(c, "align_heading_deg", C.align_heading_deg);
            opt(c, "standstill_brake", C.standstill_brake);
            opt(c, "recover_brake", C.recover_brake);
            opt(c, "spin_recover_brake", C.spin_recover_brake);
            opt(c, "recover_track_min_speed_mps", C.recover_track_min_speed_mps);
            opt(c, "trim_window_s", C.trim_window_s);
            opt(c, "command_hz", C.command_hz);
            opt(c, "transfer_speed_mps", C.transfer_speed_mps);
            opt(c, "transfer_join_cte_m", C.transfer_join_cte_m);
            opt(c, "transfer_join_heading_deg", C.transfer_join_heading_deg);
            opt(c, "transfer_join_max_s_m", C.transfer_join_max_s_m);
            opt(c, "transfer_max_offset_m", C.transfer_max_offset_m);
            opt(c, "transfer_timeout_s", C.transfer_timeout_s);
            if (C.wheelbase_m <= 0.3 || C.max_wheel_steer_deg <= 1.0) return fail("controller wheelbase/steer invalid");
            if (C.command_hz < 20.0) return fail("controller.command_hz must be >= 20 (200 ms lease)");
        }

        // Maneuvers
        if (!j.contains("maneuvers") || !j["maneuvers"].is_array() || j["maneuvers"].empty()) {
            return fail("plan needs a non-empty maneuvers array");
        }
        const auto& types = known_maneuver_types();
        std::set<std::string> names;
        for (const auto& m : j["maneuvers"]) {
            ManeuverSpec ms{};
            warn_unknown_keys(m, {"name", "type", "route", "start_pose", "repetitions", "enabled", "params", "grid"},
                              "maneuver", warnings);
            ms.type = m.value("type", std::string());
            ms.name = m.value("name", ms.type);
            ms.route = m.value("route", std::string());
            ms.start_pose = m.value("start_pose", std::string());
            ms.repetitions = std::max(0, m.value("repetitions", 1));
            ms.enabled = m.value("enabled", true);
            if (m.contains("params")) ms.params = m["params"];
            if (m.contains("grid")) ms.grid = m["grid"];
            if (std::find(types.begin(), types.end(), ms.type) == types.end()) {
                return fail("maneuver '" + ms.name + "': unknown type '" + ms.type + "'");
            }
            if (!names.insert(ms.name).second) return fail("duplicate maneuver name '" + ms.name + "'");
            if (!out.routes.count(ms.route)) return fail("maneuver '" + ms.name + "': unknown route '" + ms.route + "'");
            if (!ms.start_pose.empty() && !out.start_poses.count(ms.start_pose)) {
                return fail("maneuver '" + ms.name + "': unknown start_pose '" + ms.start_pose + "'");
            }
            if (ms.start_pose.empty() && warnings) {
                warnings->push_back("maneuver '" + ms.name + "' has no start_pose: teleport resets are skipped for it");
            }
            if (!ms.params.is_object()) return fail("maneuver '" + ms.name + "': params must be an object");
            if (!ms.grid.is_object()) return fail("maneuver '" + ms.name + "': grid must be an object");
            for (auto it = ms.grid.begin(); it != ms.grid.end(); ++it) {
                if (!it.value().is_array() || it.value().empty()) {
                    return fail("maneuver '" + ms.name + "': grid '" + it.key() + "' must be a non-empty array");
                }
            }
            out.maneuvers.push_back(ms);
        }
        return true;
    } catch (const std::exception& e) {
        return fail(std::string("plan parse error: ") + e.what());
    }
}

bool load_plan_file(const std::filesystem::path& path, Plan& out, std::vector<std::string>* warnings,
                    std::string* error) {
    std::ifstream in(path);
    if (!in.is_open()) {
        if (error) *error = "cannot open plan file " + path.string();
        return false;
    }
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(in, nullptr, true, true);  // allow comments
    } catch (const std::exception& e) {
        if (error) *error = std::string("plan JSON parse error: ") + e.what();
        return false;
    }
    return parse_plan(j, out, warnings, error);
}

std::vector<RunSpec> expand_runs(const Plan& plan, int pass) {
    std::vector<RunSpec> runs;
    for (size_t mi = 0; mi < plan.maneuvers.size(); ++mi) {
        const auto& m = plan.maneuvers[mi];
        if (!m.enabled || m.repetitions <= 0) continue;

        // Cartesian product of grid values (keys in sorted order => deterministic variant numbering).
        std::vector<nlohmann::json> combos{nlohmann::json::object()};
        for (auto it = m.grid.begin(); it != m.grid.end(); ++it) {
            std::vector<nlohmann::json> next;
            for (const auto& base : combos) {
                for (const auto& v : it.value()) {
                    nlohmann::json c = base;
                    c[it.key()] = v;
                    next.push_back(c);
                }
            }
            combos.swap(next);
        }
        // Repetition-major order: every variant once, then again (spreads drift over the session).
        for (int rep = 0; rep < m.repetitions; ++rep) {
            for (size_t vi = 0; vi < combos.size(); ++vi) {
                RunSpec r{};
                r.maneuver_index = mi;
                r.maneuver = m.name;
                r.type = m.type;
                r.route = m.route;
                r.start_pose = m.start_pose;
                r.variant = static_cast<int>(vi);
                r.repetition = rep;
                r.params = m.params;
                for (auto it = combos[vi].begin(); it != combos[vi].end(); ++it) r.params[it.key()] = it.value();
                r.params["repetition"] = rep;
                r.params["variant"] = static_cast<int>(vi);
                runs.push_back(std::move(r));
            }
        }
    }
    if (plan.shuffle) {
        std::mt19937 rng(plan.seed + static_cast<uint32_t>(pass) * 7919u);
        std::shuffle(runs.begin(), runs.end(), rng);
    }
    for (size_t i = 0; i < runs.size(); ++i) runs[i].slot = i;
    return runs;
}

std::vector<std::string> check_geometry(const Plan& plan) {
    std::vector<std::string> issues;
    const double margin = plan.limits.safe_area_margin_m;
    for (const auto& [name, pose] : plan.start_poses) {
        const double c = plan.safe_area.clearance({pose.x, pose.y});
        if (c < margin) {
            std::ostringstream ss;
            ss << "start pose '" << name << "' is outside the safe area (clearance " << c << " m)";
            issues.push_back(ss.str());
        }
    }
    for (const auto& [name, route] : plan.routes) {
        const double len = route.length();
        const int n = std::max(2, static_cast<int>(std::ceil(len)));
        int outside = 0;
        for (int i = 0; i <= n; ++i) {
            if (plan.safe_area.clearance(route.point_at(len * i / n)) < margin) ++outside;
        }
        if (outside > 0) {
            std::ostringstream ss;
            ss << "route '" << name << "': " << outside << "/" << (n + 1) << " sample points outside the safe area";
            issues.push_back(ss.str());
        }
    }
    for (const auto& m : plan.maneuvers) {
        if (m.start_pose.empty()) continue;
        const auto& pose = plan.start_poses.at(m.start_pose);
        const auto pr = plan.routes.at(m.route).project({pose.x, pose.y});
        if (std::abs(pr.cte) > 3.0 || std::abs(wrap_pi(pr.heading - pose.yaw)) > 30.0 * kDegToRad) {
            std::ostringstream ss;
            ss << "maneuver '" << m.name << "': start pose '" << m.start_pose << "' is " << pr.cte
               << " m / " << wrap_pi(pr.heading - pose.yaw) * kRadToDeg << " deg off route '" << m.route << "'";
            issues.push_back(ss.str());
        }
    }
    return issues;
}

}  // namespace ac_exp
