#pragma once
// Maneuver library + route/speed controller for unattended system-identification runs (rclcpp-free).
//
// Every maneuver runs in three phases driven by the experiment runner:
//   PREP   : the RouteTracker holds the maneuver's prep speed on its route (or brings the car to a
//            standstill for standstill starts); trim steer/throttle are averaged at the end of PREP.
//   EXCITE : Maneuver::step() produces the actuator command (open-loop signal around the trim, optionally
//            blended with a fraction of the route-tracking feedback so the car stays on the route).
//   RECOVER: handled by the runner (brake to a stop, wheels straight).

#include "experiment_plan.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ac_exp {

struct VehicleSample {
    double t = 0.0;         // seconds, runner monotonic clock
    double x = 0.0;         // base_link (rear-axle ground point), ENU
    double y = 0.0;
    double yaw = 0.0;
    double vx = 0.0;        // base_link forward velocity
    double vy = 0.0;        // base_link lateral velocity (+left)
    double yaw_rate = 0.0;  // +CCW
    int32_t gear = 0;
    double rpm = 0.0;

    double speed() const;
    // Body sideslip angle (rad), 0 below min_speed.
    double sideslip(double min_speed) const;
};

constexpr int32_t kGearAuto = -3;

struct DriveOutput {
    double steer = 0.0;     // normalized [-1, 1], +left (ROS convention)
    double throttle = 0.0;  // [0, 1]
    double brake = 0.0;     // [0, 1]
    double clutch = 1.0;    // [0, 1], 1 = engaged (pedal up)
    int32_t gear = -2;      // -2 keep, 0 neutral, 1..N, kGearAuto = runner applies auto shifting
};

struct VehicleParams {
    double wheelbase_m = 1.55;
    double max_wheel_steer_rad = 24.0 * kDegToRad;
    int32_t gear_count = 6;
    bool auto_shift = true;
    double shift_up_rpm = 11500.0;
    double shift_down_rpm = 6000.0;
};

VehicleParams vehicle_params_from(const ControllerConfig& c);

// Pure pursuit on an analytic route (line/circle) + cross-track damping, speed PI and gear logic.
class RouteTracker {
public:
    RouteTracker() = default;
    RouteTracker(const ControllerConfig& cfg, const VehicleParams& vp) : cfg_(cfg), vp_(vp) {}

    void configure(const ControllerConfig& cfg, const VehicleParams& vp) {
        cfg_ = cfg;
        vp_ = vp;
    }
    const VehicleParams& vehicle() const { return vp_; }
    void reset_speed_integrator() { integ_ = 0.0; }

    // Steering (normalized, +left) to follow the route. Fills `proj` with the projection.
    double steer(const Route& route, const VehicleSample& s, RouteProjection* proj = nullptr) const;
    // Steering to follow a polyline (e.g. the track centerline) from the closest point forward.
    double steer_polyline(const std::vector<Vec2>& pts, bool closed, const VehicleSample& s, size_t* hint,
                          double* cte_out = nullptr, double* heading_out = nullptr) const;
    // Speed PI: throttle/brake to track v_ref.
    void speed(double v_ref, double v, double dt, double* throttle, double* brake);
    // Gear request (-2 = keep).
    int32_t gear(int32_t current_gear, double rpm, bool want_motion) const;
    // Normalized steer for a given path curvature (kinematic feedforward).
    double steer_for_curvature(double curvature) const;

private:
    double steer_to_point(const VehicleSample& s, const Vec2& target, double cte) const;

    ControllerConfig cfg_{};
    VehicleParams vp_{};
    double integ_ = 0.0;
};

struct ExciteInput {
    double t = 0.0;              // seconds since excitation start
    double dt = 0.01;
    VehicleSample s{};
    double fb_steer = 0.0;       // full route-tracking steer
    double hold_throttle = 0.0;  // speed PI output for speed_ref(t)
    double hold_brake = 0.0;
    double trim_steer = 0.0;     // averaged over the end of PREP
    double trim_throttle = 0.0;
    double start_speed = 0.0;    // speed at excitation start
};

struct ExciteOutput {
    DriveOutput cmd{};
    double signal = 0.0;  // excitation signal value (logged)
    bool done = false;
    std::string end_reason;  // set when done
};

class Maneuver {
public:
    virtual ~Maneuver() = default;

    const std::string& type() const { return type_; }
    // Speed held during PREP; 0 means a standstill start.
    double prep_speed() const { return prep_speed_; }
    bool standstill_start() const { return prep_speed_ <= 0.05; }
    // Speed reference for the hold PI during EXCITE (NaN = maneuver does not use the hold).
    virtual double speed_ref(double t) const;
    virtual ExciteOutput step(const ExciteInput& in) = 0;
    // Hard cap for the excitation phase (s).
    double max_duration() const { return max_duration_; }
    // Highest speed the maneuver may request (for plan validation against limits.max_speed_mps).
    double max_requested_speed() const { return max_requested_speed_; }
    const nlohmann::json& resolved_params() const { return resolved_; }

protected:
    double num(const nlohmann::json& p, const char* key, double def);
    std::string str(const nlohmann::json& p, const char* key, const std::string& def);
    bool flag(const nlohmann::json& p, const char* key, bool def);

    std::string type_;
    double prep_speed_ = 0.0;
    double max_duration_ = 30.0;
    double max_requested_speed_ = 0.0;
    nlohmann::json resolved_ = nlohmann::json::object();
};

// Builds a maneuver from its type and (expanded) params. Returns nullptr with *error on bad params.
std::unique_ptr<Maneuver> make_maneuver(const std::string& type, const nlohmann::json& params, std::string* error);

// Builds every expanded run of the plan once: parameter errors and requested speeds above
// limits.max_speed_mps are reported as errors (one line per problem).
std::vector<std::string> validate_plan_maneuvers(const Plan& plan);

// ---- Signal generators (exposed for tests) ----
double chirp_phase(double t, double f0, double f1, double duration, bool log_sweep);
double taper_window(double t, double duration, double taper_s);
std::vector<double> multisine_frequencies(double f_min, double f_max, int n, double period_s);
std::vector<int8_t> prbs_sequence(int order, uint32_t seed);

class Multisine {
public:
    Multisine() = default;
    Multisine(const std::vector<double>& freqs, double peak, bool schroeder, uint32_t seed, double period_s);
    double value(double t) const;
    const std::vector<double>& freqs() const { return freqs_; }

private:
    std::vector<double> freqs_;
    std::vector<double> phases_;
    double scale_ = 0.0;
};

}  // namespace ac_exp
