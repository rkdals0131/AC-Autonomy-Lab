#pragma once
// Unattended system-identification experiment plans (rclcpp-free).
// A plan (experiments/plans/*.json) defines a safe area, start poses, reference routes, limits, the
// reset policy and a list of maneuvers with parameter grids and repetitions. See
// docs/02_unattended_experiments.md for the schema.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace ac_exp {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

double wrap_pi(double a);

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Pose2 {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;  // ENU, radians, CCW from +x (East)
};

// ---------------------------------------------------------------------------------------------
// Safe area: union of circles and simple polygons in the ROS world frame (ENU).
// ---------------------------------------------------------------------------------------------
struct SafeShape {
    enum class Kind { Circle, Polygon };
    Kind kind = Kind::Circle;
    std::string name;
    Vec2 center{};
    double radius = 0.0;
    std::vector<Vec2> polygon;
};

class SafeArea {
public:
    void add_circle(const Vec2& c, double r, const std::string& name = "");
    void add_polygon(const std::vector<Vec2>& pts, const std::string& name = "");
    bool empty() const { return shapes_.empty(); }
    const std::vector<SafeShape>& shapes() const { return shapes_; }

    // Clearance to the boundary of the best containing shape (> 0 inside, < 0 outside all shapes).
    double clearance(const Vec2& p) const;
    bool contains(const Vec2& p, double margin = 0.0) const { return clearance(p) >= margin; }

private:
    std::vector<SafeShape> shapes_;
};

// ---------------------------------------------------------------------------------------------
// Reference routes for PREP/EXCITE line keeping: straight line segments and circles.
// ---------------------------------------------------------------------------------------------
struct RouteProjection {
    double s = 0.0;           // arc length along the driving direction
    double cte = 0.0;         // signed cross-track error, + = vehicle left of the route
    double heading = 0.0;     // route heading at the projection (ENU rad)
    double curvature = 0.0;   // signed, + = left turn
    double remaining = 0.0;   // distance to the end of a line route (+inf for circles)
    Vec2 point{};
};

class Route {
public:
    enum class Kind { Line, Circle };

    static Route line(const Vec2& start, double heading, double length);
    static Route circle(const Vec2& center, double radius, bool clockwise);

    Kind kind() const { return kind_; }
    bool closed() const { return kind_ == Kind::Circle; }
    double length() const;
    double curvature() const;
    RouteProjection project(const Vec2& p) const;
    // Point/heading at arc length s (lines extend beyond their ends; circles wrap).
    Vec2 point_at(double s) const;
    double heading_at(double s) const;
    // Pose at the start of the route (line start, or the circle point closest to `near`).
    Pose2 entry_pose(const Vec2& near) const;

    Vec2 start{};
    double heading = 0.0;
    double length_m = 0.0;
    Vec2 center{};
    double radius = 0.0;
    bool clockwise = false;

private:
    Kind kind_ = Kind::Line;
};

// ---------------------------------------------------------------------------------------------
// Plan configuration
// ---------------------------------------------------------------------------------------------
struct PhaseTimeouts {
    double reset_s = 90.0;     // whole reset incl. fallbacks and settling, per round
    double settle_s = 15.0;    // standstill after a reset
    double arm_s = 3.0;
    double prep_s = 40.0;
    double excite_s = 90.0;    // hard cap on top of each maneuver's own duration
    double recover_s = 20.0;
    double disarm_s = 3.0;
};

struct Limits {
    double max_speed_mps = 16.0;
    double overspeed_margin_mps = 1.5;
    double max_yaw_rate_radps = 2.0;
    double max_sideslip_deg = 20.0;
    double sideslip_min_speed_mps = 3.0;
    double spin_hold_s = 0.2;
    double max_route_heading_error_deg = 100.0;
    double stale_state_s = 0.5;
    double standstill_speed_mps = 0.3;
    double settle_hold_s = 1.0;
    double safe_area_margin_m = 0.0;
    double route_end_margin_m = 3.0;     // line routes: keep this much beyond the stopping distance
    double route_end_decel_mps2 = 4.0;   // assumed deceleration for the stopping distance
    PhaseTimeouts timeouts{};
};

struct ResetConfig {
    std::vector<std::string> methods{"teleport", "reset_to_track", "restart_session"};
    double pos_tolerance_m = 1.5;
    double yaw_tolerance_deg = 15.0;
    uint32_t verify_timeout_ms = 1500;
    double result_timeout_s = 25.0;      // waiting for /ac/sim/command_result
    int max_consecutive_failures = 3;    // per method, then disabled for the session
    double fuel_mult = -1.0;             // physics.resetCarState fuelMult (<= 0: CSP default)
    int max_rounds = 3;                  // full passes over the method list before giving up
    double retry_backoff_s = 5.0;
    double failure_pause_s = 300.0;      // auto-retry after a reset_failed pause (0 = stay paused)
};

struct ControllerConfig {
    bool vehicle_from_relay = true;  // use wheelbase/steer/gears from /ac/sensors/config when available
    double wheelbase_m = 1.55;
    double max_wheel_steer_deg = 24.0;
    int gear_count = 6;
    bool auto_shift = true;
    double shift_up_rpm = 11500.0;
    double shift_down_rpm = 6000.0;

    double lookahead_min_m = 3.0;
    double lookahead_gain_s = 0.3;
    double lookahead_max_m = 8.0;
    double cte_gain = 0.3;

    double speed_kp = 0.35;
    double speed_ki = 0.10;
    double speed_integral_limit = 3.0;
    double brake_scale = 0.5;      // brake = -u * brake_scale when the speed PI asks for deceleration
    double max_throttle = 1.0;

    double prep_speed_tolerance_mps = 0.4;
    double prep_settle_s = 1.5;
    double prep_max_cte_m = 0.75;
    double prep_max_heading_error_deg = 10.0;
    double align_speed_mps = 2.5;
    double align_cte_m = 0.3;
    double align_heading_deg = 4.0;
    double standstill_brake = 0.35;  // held at standstill (ARM, standstill starts)
    double recover_brake = 0.6;
    double spin_recover_brake = 1.0;
    double recover_track_min_speed_mps = 1.0;
    double trim_window_s = 1.0;
    double command_hz = 100.0;

    // Transfer: when a reset leaves the car away from the run's route (reset_to_track / restart_session),
    // the runner follows the track centerline at low speed until it can join the route.
    double transfer_speed_mps = 4.0;
    double transfer_join_cte_m = 1.0;
    double transfer_join_heading_deg = 20.0;
    double transfer_join_max_s_m = 5.0;     // line routes: join only within this distance after the line start
    double transfer_max_offset_m = 6.0;     // farther from the centerline than this: no transfer possible
    double transfer_timeout_s = 240.0;
};

struct ManeuverSpec {
    std::string name;
    std::string type;
    std::string route;
    std::string start_pose;
    int repetitions = 1;
    bool enabled = true;
    nlohmann::json params = nlohmann::json::object();
    nlohmann::json grid = nlohmann::json::object();  // key -> array of values (cartesian product)
};

struct RunSpec {
    size_t slot = 0;            // index within one pass of the expanded plan
    size_t maneuver_index = 0;
    std::string maneuver;
    std::string type;
    std::string route;
    std::string start_pose;
    int variant = 0;
    int repetition = 0;
    nlohmann::json params = nlohmann::json::object();  // params + one grid combination (+ "repetition")
};

struct Plan {
    std::string name;
    std::string description;
    std::string track_id;
    std::string car_id;
    bool safe_area_validated_in_game = false;
    SafeArea safe_area;
    Limits limits;
    ResetConfig reset;
    ControllerConfig controller;
    std::map<std::string, Pose2> start_poses;
    std::map<std::string, Route> routes;
    std::vector<ManeuverSpec> maneuvers;
    int plan_repeats = 1;          // passes over the run list; 0 = repeat until stopped
    int max_attempts_per_run = 2;  // aborted/failed runs are retried up to this many attempts
    bool shuffle = false;          // shuffle the run order per pass (deterministic with seed)
    uint32_t seed = 1;
    nlohmann::json raw;
};

const std::vector<std::string>& known_maneuver_types();
const std::vector<std::string>& known_reset_methods();

bool parse_plan(const nlohmann::json& j, Plan& out, std::vector<std::string>* warnings, std::string* error);
bool load_plan_file(const std::filesystem::path& path, Plan& out, std::vector<std::string>* warnings,
                    std::string* error);

// One pass of the plan, expanded into individual runs (grid x repetitions), in plan order
// (shuffled deterministically per pass when plan.shuffle is set).
std::vector<RunSpec> expand_runs(const Plan& plan, int pass = 0);

// Geometry sanity checks (start poses and route samples against the safe area).
std::vector<std::string> check_geometry(const Plan& plan);

}  // namespace ac_exp
