// Portable tests for the unattended-experiment core: plan parsing/geometry, signal generators, the
// route tracker and the full ExperimentEngine state machine against a simulated vehicle + an emulation
// of the relay/CSP bridge semantics (epochs, latches, lease, sim commands). No ROS, no shared memory.

#include "ac_ipc_layout.hpp"
#include "experiment_engine.hpp"
#include "experiment_plan.hpp"
#include "maneuvers.hpp"
#include "track_loader.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(x) check((x), #x, __LINE__)
#define CHECK_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __LINE__)

const std::filesystem::path kRoot = AC_LAB_ROOT;

// FSK track data is not redistributed with the repo (see tracks/README.md); tests that need it skip.
bool have_skidpad() {
    if (std::filesystem::exists(kRoot / "tracks" / "FSK-2026-Skidpad.json")) return true;
    std::cout << "[SKIP] tracks/FSK-2026-Skidpad.json not installed\n";
    return false;
}

ac_exp::Plan load_plan(const std::filesystem::path& p) {
    ac_exp::Plan plan;
    std::vector<std::string> warnings;
    std::string err;
    const bool ok = ac_exp::load_plan_file(p, plan, &warnings, &err);
    if (!ok) std::cerr << "plan " << p << ": " << err << "\n";
    CHECK(ok);
    for (const auto& w : warnings) {
        if (w.find("unknown key") != std::string::npos) {
            std::cerr << "plan " << p.filename() << " warning: " << w << "\n";
            CHECK(false);
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------
void test_plans_and_geometry() {
    for (const char* name : {"fsk_skidpad_lateral.json", "fsk_endurance_longitudinal.json"}) {
        const auto plan = load_plan(kRoot / "experiments" / "plans" / name);
        const auto geo = ac_exp::check_geometry(plan);
        for (const auto& g : geo) std::cerr << name << " geometry: " << g << "\n";
        CHECK(geo.empty());
        const auto errs = ac_exp::validate_plan_maneuvers(plan);
        for (const auto& e : errs) std::cerr << name << " maneuver: " << e << "\n";
        CHECK(errs.empty());
        CHECK(!plan.safe_area_validated_in_game);  // shipped plans must be validated in-game by the user
        CHECK(!ac_exp::expand_runs(plan).empty());
    }
    const auto tiny = load_plan(kRoot / "ros2" / "src" / "ac_experiments" / "test" / "e2e_tiny_plan.json");
    CHECK(ac_exp::check_geometry(tiny).empty());
    CHECK(ac_exp::validate_plan_maneuvers(tiny).empty());
    CHECK(ac_exp::expand_runs(tiny).size() == 2);

    // Grid expansion: 3 speeds x 2 amplitudes x 2 repetitions = 12 runs for step_steer_right.
    const auto sk = load_plan(kRoot / "experiments" / "plans" / "fsk_skidpad_lateral.json");
    const auto runs = ac_exp::expand_runs(sk);
    int step_right = 0;
    std::set<std::pair<double, double>> combos;
    for (const auto& r : runs) {
        if (r.maneuver != "step_steer_right") continue;
        ++step_right;
        combos.insert({r.params["speed_mps"].get<double>(), r.params["amplitude_norm"].get<double>()});
    }
    CHECK(step_right == 12);
    CHECK(combos.size() == 6);
    for (size_t i = 0; i < runs.size(); ++i) CHECK(runs[i].slot == i);
    CHECK(std::none_of(runs.begin(), runs.end(), [](const auto& r) { return r.maneuver == "ramp_steer_right"; }));

    // Parse errors are reported, not thrown.
    ac_exp::Plan bad;
    std::string err;
    nlohmann::json j = nlohmann::json::parse(R"({"safe_area": {"type": "circle", "center": [0,0], "radius": 5},
        "routes": {"r": {"type": "line", "start": [0,0], "heading_deg": 0, "length_m": 10}},
        "maneuvers": [{"name": "m", "type": "warp_drive", "route": "r"}]})");
    CHECK(!ac_exp::parse_plan(j, bad, nullptr, &err));
    CHECK(err.find("warp_drive") != std::string::npos);
    j["maneuvers"][0]["type"] = "step_steer";
    j["maneuvers"][0]["route"] = "nope";
    CHECK(!ac_exp::parse_plan(j, bad, nullptr, &err));
    j["maneuvers"][0]["route"] = "r";
    CHECK(ac_exp::parse_plan(j, bad, nullptr, &err));
    // Requested speed above the plan limit is reported by validate_plan_maneuvers.
    j["limits"] = {{"max_speed_mps", 4.0}};
    j["maneuvers"][0]["params"] = {{"speed_mps", 6.0}};
    CHECK(ac_exp::parse_plan(j, bad, nullptr, &err));
    CHECK(!ac_exp::validate_plan_maneuvers(bad).empty());
}

void test_safe_area_and_routes() {
    ac_exp::SafeArea a;
    a.add_circle({0, 0}, 10.0);
    a.add_polygon({{20, -1}, {30, -1}, {30, 1}, {20, 1}});
    CHECK_NEAR(a.clearance({0, 0}), 10.0, 1e-9);
    CHECK_NEAR(a.clearance({12, 0}), -2.0, 1e-9);
    CHECK_NEAR(a.clearance({25, 0}), 1.0, 1e-9);
    CHECK(a.contains({25, 0.5}));
    CHECK(!a.contains({25, 1.5}));

    const auto cw = ac_exp::Route::circle({0, 0}, 9.0, true);
    auto pr = cw.project({0, -9});  // bottom of the circle, clockwise -> heading west (180 deg)
    CHECK_NEAR(std::abs(pr.heading), ac_exp::kPi, 1e-9);
    CHECK_NEAR(pr.cte, 0.0, 1e-9);
    pr = cw.project({0, -10});  // outside a clockwise circle = left of the driving direction
    CHECK_NEAR(pr.cte, 1.0, 1e-9);
    CHECK(pr.curvature < 0.0);
    const auto ccw = ac_exp::Route::circle({0, 0}, 9.0, false);
    pr = ccw.project({0, -10});  // outside a ccw circle = right of the driving direction
    CHECK_NEAR(pr.cte, -1.0, 1e-9);
    CHECK_NEAR(pr.heading, 0.0, 1e-9);
    // point_at/heading_at advance along the driving direction
    const double s0 = ccw.project({9, 0}).s;
    const auto p1 = ccw.point_at(s0 + 9.0 * ac_exp::kPi / 2.0);
    CHECK_NEAR(p1.x, 0.0, 1e-9);
    CHECK_NEAR(p1.y, 9.0, 1e-9);

    const auto line = ac_exp::Route::line({1, 1}, ac_exp::kPi / 2.0, 20.0);
    pr = line.project({0, 6});
    CHECK_NEAR(pr.s, 5.0, 1e-9);
    CHECK_NEAR(pr.cte, 1.0, 1e-9);  // x=0 is left of a northbound line through x=1
    CHECK_NEAR(pr.remaining, 15.0, 1e-9);
}

void test_signals() {
    for (int order = 3; order <= 15; ++order) {
        const auto seq = ac_exp::prbs_sequence(order, 1);
        const size_t n = (1u << order) - 1u;
        CHECK(seq.size() == n);
        const auto ones = std::count(seq.begin(), seq.end(), int8_t{1});
        CHECK(static_cast<size_t>(ones) == (n + 1) / 2);  // maximal-length sequences have 2^(n-1) ones
        // Maximal length: the sequence has no shorter period.
        bool shorter_period = false;
        for (size_t p = 1; p < n && !shorter_period; ++p) {
            if (n % p != 0) continue;
            bool same = true;
            for (size_t i = 0; i + p < n && same; ++i) same = seq[i] == seq[i + p];
            shorter_period = same;
        }
        CHECK(!shorter_period);
    }

    // Chirp: instantaneous frequency f0 at t=0 and f1 at t=T, for log and linear sweeps.
    for (bool log_sweep : {true, false}) {
        const double f0 = 0.2, f1 = 3.0, T = 20.0, h = 1e-4;
        const double fa = (ac_exp::chirp_phase(h, f0, f1, T, log_sweep) - ac_exp::chirp_phase(0.0, f0, f1, T, log_sweep)) /
                          (2.0 * ac_exp::kPi * h);
        const double fb = (ac_exp::chirp_phase(T, f0, f1, T, log_sweep) - ac_exp::chirp_phase(T - h, f0, f1, T, log_sweep)) /
                          (2.0 * ac_exp::kPi * h);
        CHECK_NEAR(fa, f0, 1e-3);
        CHECK_NEAR(fb, f1, 1e-2);
    }
    CHECK_NEAR(ac_exp::taper_window(0.0, 10.0, 1.0), 0.0, 1e-12);
    CHECK_NEAR(ac_exp::taper_window(5.0, 10.0, 1.0), 1.0, 1e-12);
    CHECK_NEAR(ac_exp::taper_window(10.0, 10.0, 1.0), 0.0, 1e-12);

    // Multisine: frequencies on the 1/period grid, periodic, peak equals the requested amplitude.
    const auto freqs = ac_exp::multisine_frequencies(0.1, 3.0, 12, 10.0);
    CHECK(freqs.size() >= 8);
    for (double f : freqs) CHECK_NEAR(f * 10.0, std::round(f * 10.0), 1e-9);
    const ac_exp::Multisine ms(freqs, 0.05, true, 1, 10.0);
    double peak = 0.0;
    for (int i = 0; i < 20000; ++i) peak = std::max(peak, std::abs(ms.value(i * 10.0 / 20000.0)));
    CHECK_NEAR(peak, 0.05, 2e-3);
    CHECK_NEAR(ms.value(1.234), ms.value(11.234), 1e-9);

    // Every maneuver type builds with defaults; bad params are rejected with a message.
    for (const auto& t : ac_exp::known_maneuver_types()) {
        std::string err;
        auto m = ac_exp::make_maneuver(t, nlohmann::json::object(), &err);
        if (!m) std::cerr << t << ": " << err << "\n";
        CHECK(m != nullptr);
    }
    std::string err;
    CHECK(!ac_exp::make_maneuver("chirp", {{"amplitude_norm", 2.0}}, &err));
    CHECK(err.find("amplitude_norm") != std::string::npos);
    CHECK(!ac_exp::make_maneuver("coast_down", {{"speed_mps", 2.0}, {"end_speed_mps", 3.0}}, &err));
    CHECK(!ac_exp::make_maneuver("step_steer", {{"speed_mps", "fast"}}, &err));

    // Step steer timeline around the trim.
    auto step = ac_exp::make_maneuver("step_steer", {{"amplitude_norm", 0.1}, {"pre_s", 1.0}, {"hold_s", 2.0},
                                                     {"post_s", 1.0}, {"ramp_s", 0.0}},
                                      &err);
    ac_exp::ExciteInput in{};
    in.trim_steer = 0.2;
    in.fb_steer = 0.5;
    in.t = 0.5;
    CHECK_NEAR(step->step(in).cmd.steer, 0.2, 1e-12);
    in.t = 1.5;
    CHECK_NEAR(step->step(in).cmd.steer, 0.3, 1e-12);
    in.t = 3.5;
    auto o = step->step(in);
    CHECK_NEAR(o.cmd.steer, 0.2, 1e-12);
    CHECK(!o.done);
    in.t = 4.01;
    CHECK(step->step(in).done);

    // Steady-state ramp: speed reference ramps after pre_s.
    auto ss = ac_exp::make_maneuver("steady_state_circle", {{"speed_mps", 4.0}, {"end_speed_mps", 6.0},
                                                            {"ramp_rate_mps2", 0.5}, {"pre_s", 1.0}, {"hold_s", 1.0}},
                                    &err);
    CHECK_NEAR(ss->speed_ref(0.5), 4.0, 1e-12);
    CHECK_NEAR(ss->speed_ref(3.0), 5.0, 1e-12);
    CHECK_NEAR(ss->speed_ref(10.0), 6.0, 1e-12);
    CHECK_NEAR(ss->max_requested_speed(), 6.0, 1e-12);
}

// Kinematic bicycle (rear-axle reference), like mock_ac.
struct Bicycle {
    double x = 0, y = 0, yaw = 0, v = 0, wz = 0;
    double L = 1.55, max_steer = 24.0 * ac_exp::kDegToRad;
    void step(double steer_norm, double throttle, double brake, double dt, bool driven = true) {
        const double delta = std::clamp(steer_norm, -1.0, 1.0) * max_steer;
        const double a = driven ? (7.5 * throttle - 11.0 * brake - 0.015 * v * v - 0.15 * v) : -0.5 * v;
        v = std::max(0.0, v + a * dt);
        wz = v / L * std::tan(delta);
        const double my = yaw + 0.5 * wz * dt;
        x += v * std::cos(my) * dt;
        y += v * std::sin(my) * dt;
        yaw = ac_exp::wrap_pi(yaw + wz * dt);
    }
};

void test_tracker_closed_loop() {
    ac_exp::ControllerConfig cfg{};
    ac_exp::RouteTracker tr(cfg, ac_exp::vehicle_params_from(cfg));
    const auto route = ac_exp::Route::circle({8.14, 2.91}, 9.0, true);
    Bicycle b;
    b.x = -0.25;
    b.y = -0.35;
    b.yaw = 111.2 * ac_exp::kDegToRad;
    double max_cte = 0.0;
    for (int i = 0; i < 2000; ++i) {
        ac_exp::VehicleSample s{};
        s.x = b.x;
        s.y = b.y;
        s.yaw = b.yaw;
        s.vx = b.v;
        ac_exp::RouteProjection pr{};
        const double steer = tr.steer(route, s, &pr);
        double thr = 0, brk = 0;
        tr.speed(8.0, b.v, 0.01, &thr, &brk);
        b.step(steer, thr, brk, 0.01);
        if (i > 400) max_cte = std::max(max_cte, std::abs(pr.cte));
    }
    CHECK(max_cte < 0.3);
    CHECK_NEAR(b.v, 8.0, 0.3);

    // Polyline following on the skidpad centerline from the entry.
    if (!have_skidpad()) return;
    ac_core::TrackMap track;
    CHECK(ac_core::find_and_load_track_map(kRoot / "tracks", "FSK-2026-Skidpad", track));
    std::vector<ac_exp::Vec2> cl;
    for (const auto& p : track.centerline) cl.push_back({p.pos_enu.x, p.pos_enu.y});
    Bicycle c;
    c.x = cl[0].x;
    c.y = cl[0].y;
    c.yaw = std::atan2(cl[3].y - cl[0].y, cl[3].x - cl[0].x);
    size_t hint = static_cast<size_t>(-1);
    double max_off = 0.0;
    for (int i = 0; i < 4000; ++i) {
        ac_exp::VehicleSample s{};
        s.x = c.x;
        s.y = c.y;
        s.yaw = c.yaw;
        s.vx = c.v;
        double cte = 0;
        const double steer = tr.steer_polyline(cl, false, s, &hint, &cte);
        double thr = 0, brk = 0;
        tr.speed(4.0, c.v, 0.01, &thr, &brk);
        c.step(steer, thr, brk, 0.01);
        if (i > 100) max_off = std::max(max_off, std::abs(cte));
    }
    if (max_off >= 1.0) std::cerr << "polyline max offset " << max_off << " m, hint " << hint << "\n";
    CHECK(max_off < 1.0);  // centerline transfer at the figure-8 crossing (lane half-width ~1.5 m)
    CHECK(hint > 100);  // made progress along the figure-8 (no jump back at the crossing)
}

// ---------------------------------------------------------------------------------------------
// Simulated world: vehicle + relay/CSP-bridge drive semantics + sim-command executor.
// ---------------------------------------------------------------------------------------------
struct SimWorld : ac_exp::EngineIO {
    Bicycle car;
    double now = 0.0;
    ac_exp::ExperimentEngine* eng = nullptr;
    std::vector<ac_exp::Vec2> centerline;
    ac_exp::Pose2 session_start{};

    // options
    bool teleport_available = true;
    bool reset_available = true;
    double takeover_at = -1.0;     // inject USER_BRAKE while armed after this time
    bool takeover_done = false;
    double pause_from = -1.0, pause_to = -1.0;  // game paused window
    bool verbose = false;

    // relay
    uint64_t relay_epoch = 5000;
    bool relay_armed_requested = false;
    // CSP bridge (Lua) emulation
    uint64_t lua_epoch = 0;
    bool lua_armed = false;
    uint32_t lua_reason = 0;
    std::optional<uint64_t> latched_epoch;
    uint32_t latched_reason = 0;
    ac_exp::DriveOutput cmd{};
    double last_cmd_t = -1.0;
    int gear = 0;

    // sim commands
    uint64_t next_cmd_id = 900;
    int sim_requests = 0;
    std::vector<std::string> sim_methods;
    std::vector<std::pair<double, std::function<void()>>> scheduled;

    // outputs
    std::vector<nlohmann::json> runs;
    std::vector<ac_exp::ExperimentEventOut> events;
    int drive_cmds = 0;
    int drive_cmds_while_paused = 0;

    void at(double t, std::function<void()> f) { scheduled.push_back({t, std::move(f)}); }
    bool game_paused() const { return pause_from >= 0.0 && now >= pause_from && now < pause_to; }

    void release(uint32_t reason) {
        lua_armed = false;
        lua_reason = reason;
    }
    void latch(uint32_t reason, uint64_t epoch) {
        latched_epoch = epoch;
        latched_reason = reason;
        release(reason);
    }

    // --- EngineIO ---
    void request_sim_command(const ac_exp::SimCommandRequestOut& req) override {
        ++sim_requests;
        const uint64_t id = ++next_cmd_id;
        const auto r = req;
        sim_methods.push_back(r.command == 1 ? "teleport" : r.command == 2 ? "reset_to_track" : r.command == 3 ? "restart_session" : "pits");
        at(now + 0.01, [this, r, id] { eng->on_sim_command_response(r.token, true, id, "queued"); });
        at(now + 0.06, [this, r, id] {
            ac_exp::SimCommandResultIn res{};
            res.command_id = id;
            res.command = r.command;
            if (game_paused()) {
                res.result = 5;
                res.message = "game paused";
                eng->on_sim_command_result(res);
                return;
            }
            // Like the Lua bridge: release the override and latch the streaming epoch.
            if (latched_epoch && *latched_epoch == lua_epoch) {
                release(latched_reason);
            } else {
                latch(static_cast<uint32_t>(ac_ipc::DisarmReason::SimCommand), lua_epoch);
            }
            if (r.command == 1) {
                if (!teleport_available) {
                    res.result = 2;
                    res.message = "physics.setCarPosition missing";
                } else {
                    car.x = r.x;
                    car.y = r.y;
                    car.yaw = r.yaw;
                    car.v = 0.0;
                    res.result = 1;
                    res.api_used = "physics.setCarPosition,physics.setCarVelocity,physics.resetCarState";
                }
            } else if (r.command == 2) {
                if (!reset_available) {
                    res.result = 2;
                } else {
                    size_t best = 0;
                    double bd = 1e18;
                    for (size_t i = 0; i < centerline.size(); ++i) {
                        const double d = std::hypot(centerline[i].x - car.x, centerline[i].y - car.y);
                        if (d < bd) {
                            bd = d;
                            best = i;
                        }
                    }
                    const size_t nx = std::min(best + 1, centerline.size() - 1);
                    const size_t pv = nx == best ? best - 1 : best;
                    car.x = centerline[best].x;
                    car.y = centerline[best].y;
                    car.yaw = std::atan2(centerline[nx].y - centerline[pv].y, centerline[nx].x - centerline[pv].x);
                    car.v = 0.0;
                    res.result = 1;
                    res.api_used = "ac.resetCar";
                }
            } else {
                car.x = session_start.x;
                car.y = session_start.y;
                car.yaw = session_start.yaw;
                car.v = 0.0;
                res.result = 1;
            }
            eng->on_sim_command_result(res);
        });
    }
    void request_arm(uint64_t token) override {
        at(now + 0.01, [this, token] {
            relay_epoch += 1;
            relay_armed_requested = true;
            eng->on_arm_response(token, true, relay_epoch, "Armed");
        });
    }
    void request_disarm(uint64_t token) override {
        at(now + 0.01, [this, token] {
            relay_armed_requested = false;
            if (lua_armed) release(static_cast<uint32_t>(ac_ipc::DisarmReason::HostDisarm));
            eng->on_disarm_response(token, true, "Disarmed");
        });
    }
    void send_drive(uint64_t epoch, const ac_exp::DriveOutput& c) override {
        ++drive_cmds;
        if (eng->phase() == ac_exp::Phase::Paused) ++drive_cmds_while_paused;
        if (!relay_armed_requested || epoch != relay_epoch) return;  // relay drops it
        if (game_paused()) {
            if (lua_armed) release(static_cast<uint32_t>(ac_ipc::DisarmReason::GamePaused));
            return;
        }
        if (epoch != lua_epoch) {
            lua_epoch = epoch;
            lua_reason = 0;
        }
        if (latched_epoch) {
            if (*latched_epoch == epoch) {
                release(latched_reason);
                return;
            }
            latched_epoch.reset();
        }
        lua_armed = true;
        lua_reason = 0;
        cmd = c;
        last_cmd_t = now;
        if (c.gear >= 1) gear = c.gear;
    }
    void emit_event(const ac_exp::ExperimentEventOut& ev) override {
        events.push_back(ev);
        if (verbose) std::cerr << "  [" << now << "] " << ev.phase << " " << ev.event << " " << ev.status << " " << ev.reason << "\n";
    }
    void run_finished(const nlohmann::json& r) override { runs.push_back(r); }
    void log(int, const std::string& msg) override {
        if (verbose) std::cerr << "  [" << now << "] log: " << msg << "\n";
    }

    void step(double dt) {
        now += dt;
        std::vector<std::function<void()>> due;
        for (auto it = scheduled.begin(); it != scheduled.end();) {
            if (it->first <= now) {
                due.push_back(std::move(it->second));
                it = scheduled.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& f : due) f();
        if (lua_armed && now - last_cmd_t > 0.2) release(static_cast<uint32_t>(ac_ipc::DisarmReason::LeaseTimeout));
        if (lua_armed && game_paused()) release(static_cast<uint32_t>(ac_ipc::DisarmReason::GamePaused));
        if (takeover_at >= 0.0 && !takeover_done && lua_armed && now >= takeover_at) {
            takeover_done = true;
            latch(static_cast<uint32_t>(ac_ipc::DisarmReason::UserBrake), lua_epoch);
        }
        if (!game_paused()) {
            const double throttle = (lua_armed && gear >= 1) ? cmd.throttle : 0.0;
            car.step(lua_armed ? cmd.steer : 0.0, throttle, lua_armed ? cmd.brake : 0.0, dt, lua_armed);
        }

        ac_exp::EngineTickInput in{};
        in.now = now;
        in.has_sample = true;
        in.sample.t = now;
        in.sample.x = car.x;
        in.sample.y = car.y;
        in.sample.yaw = car.yaw;
        in.sample.vx = car.v;
        in.sample.yaw_rate = car.wz;
        in.sample.gear = gear;
        in.sample.rpm = 2500.0 + 450.0 * car.v;
        in.sample_age_s = 0.0;
        in.frame_index = static_cast<uint64_t>(now * 100.0);
        in.game_paused = game_paused();
        in.drive.valid = true;
        in.drive.armed = lua_armed;
        in.drive.epoch = lua_epoch;
        in.drive.disarm_reason = lua_reason;
        in.drive.age_s = 0.0;
        eng->tick(in);
    }

    void run_until(double t_end, const std::function<bool()>& stop_when) {
        while (now < t_end && !stop_when()) step(0.01);
    }

    void summary(const char* test) const {
        std::cout << "  " << test << ": t=" << now << " s, " << runs.size() << " runs, " << sim_requests
                  << " sim commands, " << drive_cmds << " drive commands\n";
        for (const auto& r : runs) {
            const std::string reason = r.value("reason", "");
            const double excite_s = r.contains("excite") && r["excite"].is_object() ? r["excite"].value("duration_s", 0.0) : 0.0;
            std::cout << "    " << r.value("run_id", "") << " " << r.value("maneuver", "") << " -> " << r.value("status", "")
                      << (reason.empty() ? "" : " (" + reason + ")") << " reset=" << r["reset"].value("method", "-")
                      << " excite=" << excite_s << " s\n";
        }
    }

    int count_events(const std::string& name) const {
        return static_cast<int>(std::count_if(events.begin(), events.end(), [&](const auto& e) { return e.event == name; }));
    }
};

struct Fixture {
    ac_exp::Plan plan;
    SimWorld world;
    std::unique_ptr<ac_exp::ExperimentEngine> eng;

    explicit Fixture(ac_exp::Plan p) : plan(std::move(p)) {
        ac_core::TrackMap track;
        CHECK(ac_core::find_and_load_track_map(kRoot / "tracks", "FSK-2026-Skidpad", track));
        for (const auto& c : track.centerline) world.centerline.push_back({c.pos_enu.x, c.pos_enu.y});
        world.session_start = {world.centerline[0].x, world.centerline[0].y,
                               std::atan2(world.centerline[3].y - world.centerline[0].y,
                                          world.centerline[3].x - world.centerline[0].x)};
        world.car.x = world.session_start.x;
        world.car.y = world.session_start.y;
        world.car.yaw = world.session_start.yaw;
        eng = std::make_unique<ac_exp::ExperimentEngine>(plan, world, "test");
        world.eng = eng.get();
        eng->set_centerline(world.centerline, false);
        eng->on_capabilities({{"present", true}, {"capability_mask", 1023}, {"physics_allowed", 1}, {"reset_allowed", 1}});
    }
};

ac_exp::Plan tiny_plan() { return load_plan(kRoot / "ros2" / "src" / "ac_experiments" / "test" / "e2e_tiny_plan.json"); }

void test_engine_nominal() {
    Fixture f(tiny_plan());
    f.world.run_until(120.0, [&] { return f.eng->done(); });
    CHECK(f.eng->done());
    CHECK(f.world.runs.size() == 2);
    for (const auto& r : f.world.runs) {
        if (r.value("status", "") != "ok") std::cerr << "nominal run: " << r.dump() << "\n";
        CHECK(r.value("status", "") == "ok");
        CHECK(r["reset"].value("method", "") == "teleport");
        CHECK(r["reset"].value("at_start_pose", false));
        CHECK(r["excite"].value("end_reason", "") == "complete");
        CHECK(r["excite"].value("max_abs_cte_m", 99.0) < 1.0);
        CHECK(r["excite"].value("duration_s", 0.0) > 1.0);
        CHECK(r.value("counts_as_attempt", false));
    }
    CHECK(f.world.runs[0].value("maneuver", "") == "step_right");
    CHECK(f.world.runs[1].value("maneuver", "") == "chirp_left");
    CHECK(f.world.sim_requests == 2);
    CHECK(f.world.count_events("excite_start") == 2);
    CHECK(f.world.count_events("plan_done") == 1);
    f.world.summary("nominal");
    CHECK(!f.world.lua_armed);
    const auto st = f.eng->status();
    CHECK(st["totals"].value("ok", 0) == 2);
    CHECK(st["reset_methods"]["teleport"].value("ok", 0) == 2);
}

void test_engine_teleport_unavailable_falls_back() {
    Fixture f(tiny_plan());
    f.world.teleport_available = false;
    f.world.run_until(400.0, [&] { return f.eng->done(); });
    CHECK(f.eng->done());
    CHECK(f.world.runs.size() == 2);
    for (const auto& r : f.world.runs) {
        if (r.value("status", "") != "ok") std::cerr << "fallback run: " << r.dump() << "\n";
        CHECK(r.value("status", "") == "ok");
        CHECK(r["reset"].value("method", "") == "reset_to_track");
        CHECK(r.value("transfer_m", 0.0) >= 0.0);
    }
    // Teleport tried once, NOT_AVAILABLE disables it for the session.
    CHECK(std::count(f.world.sim_methods.begin(), f.world.sim_methods.end(), "teleport") == 1);
    const auto st = f.eng->status();
    CHECK(st["reset_methods"]["teleport"].value("disabled", false));
    CHECK(st["reset_methods"]["teleport"].value("not_available", 0) == 1);
    // The left-circle run needed a transfer along the centerline (reset puts the car on the right circle/entry).
    CHECK(f.world.count_events("transfer_joined") >= 1);
    f.world.summary("teleport NOT_AVAILABLE -> reset_to_track + transfer");
}

void test_engine_takeover_pauses_without_reset() {
    Fixture f(tiny_plan());
    // First excitation starts ~4-5 s in; take over in the middle of the first run.
    f.world.takeover_at = 4.0;
    f.world.run_until(60.0, [&] { return f.eng->phase() == ac_exp::Phase::Paused; });
    CHECK(f.eng->phase() == ac_exp::Phase::Paused);
    CHECK(f.world.runs.size() == 1);
    CHECK(f.world.runs[0].value("status", "") == "takeover");
    CHECK(f.world.runs[0].value("disarm_reason", "") == "USER_BRAKE");
    CHECK(!f.world.runs[0].value("counts_as_attempt", true));
    CHECK(f.eng->status().value("pause_reason", "") == "takeover:USER_BRAKE");
    // Paused: no reset, no drive commands while the human has the car.
    const int sims = f.world.sim_requests;
    const int cmds = f.world.drive_cmds;
    f.world.run_until(f.world.now + 30.0, [] { return false; });
    CHECK(f.eng->phase() == ac_exp::Phase::Paused);
    CHECK(f.world.sim_requests == sims);
    CHECK(f.world.drive_cmds == cmds);
    CHECK(f.world.drive_cmds_while_paused == 0);
    // Resume: the interrupted run is repeated and the plan completes.
    f.eng->resume();
    f.world.run_until(f.world.now + 120.0, [&] { return f.eng->done(); });
    CHECK(f.eng->done());
    CHECK(f.world.runs.size() == 3);
    CHECK(f.world.runs[1].value("maneuver", "") == "step_right");
    CHECK(f.world.runs[1].value("status", "") == "ok");
    CHECK(f.world.runs[2].value("status", "") == "ok");
    f.world.summary("takeover -> pause -> resume");
}

void test_engine_game_pause_and_resume_history() {
    Fixture f(tiny_plan());
    f.world.pause_from = 4.0;
    f.world.pause_to = 9.0;
    f.world.run_until(200.0, [&] { return f.eng->done(); });
    CHECK(f.eng->done());
    int ok = 0, interrupted = 0;
    for (const auto& r : f.world.runs) {
        if (r.value("status", "") == "ok") ++ok;
        if (r.value("status", "") == "interrupted") {
            ++interrupted;
            CHECK(r.value("reason", "") == "game_paused");
        }
    }
    CHECK(ok == 2);
    CHECK(interrupted == 1);
    CHECK(f.world.count_events("waiting_for_unpause") == 1);
    f.world.summary("game paused mid-run");

    // Resume support: a new engine with the first run in its history only runs the second slot.
    Fixture g(tiny_plan());
    std::vector<nlohmann::json> hist;
    for (const auto& r : f.world.runs) {
        if (r.value("maneuver", "") == "step_right") hist.push_back(r);
    }
    g.eng->load_history(hist);
    g.world.run_until(120.0, [&] { return g.eng->done(); });
    CHECK(g.eng->done());
    CHECK(g.world.runs.size() == 1);
    CHECK(g.world.runs[0].value("maneuver", "") == "chirp_left");
}

void test_engine_safe_area_abort_and_give_up() {
    auto plan = tiny_plan();
    // Only the right circle, a tight safe area, and a large outward step: the car must leave it.
    plan.maneuvers.resize(1);
    plan.maneuvers[0].params["amplitude_norm"] = 0.35;  // trim is ~-0.4 (right turn): +0.35 = nearly straight
    plan.maneuvers[0].params["hold_s"] = 3.0;
    plan.safe_area = ac_exp::SafeArea{};
    plan.safe_area.add_circle({8.14, 2.91}, 10.0);
    Fixture f(plan);
    f.world.run_until(200.0, [&] { return f.eng->done(); });
    CHECK(f.eng->done());
    CHECK(f.world.runs.size() == 2);  // max_attempts_per_run = 2
    for (const auto& r : f.world.runs) {
        CHECK(r.value("status", "") == "aborted");
        CHECK(r.value("reason", "") == "left_safe_area");
        CHECK(r.value("abort_phase", "") == "EXCITE");
    }
    CHECK(f.world.count_events("gave_up") == 1);
    CHECK(!f.world.lua_armed);
    CHECK(f.world.car.v < 0.5);  // recovered to a stop
    f.world.summary("safe-area abort x2 -> gave up");
}

void test_engine_reset_failure_pauses() {
    Fixture f(tiny_plan());
    f.world.teleport_available = false;
    f.world.reset_available = false;
    // restart_session also "fails": report the capability as missing.
    f.eng->on_capabilities({{"present", true},
                            {"capability_mask", 1023u & ~ac_ipc::kSimApiTryToRestartSession},
                            {"physics_allowed", 1},
                            {"reset_allowed", 1}});
    f.world.run_until(60.0, [&] { return f.eng->phase() == ac_exp::Phase::Paused; });
    CHECK(f.eng->phase() == ac_exp::Phase::Paused);
    CHECK(f.eng->status().value("pause_reason", "") == "reset_failed");
    CHECK(f.world.runs.size() == 1);
    CHECK(f.world.runs[0].value("status", "") == "reset_failed");
    CHECK(f.world.drive_cmds == 0);
    f.world.summary("all reset methods fail -> pause");
}

}  // namespace

int main() {
    test_plans_and_geometry();
    test_safe_area_and_routes();
    test_signals();
    test_tracker_closed_loop();
    if (have_skidpad()) {  // the engine fixture drives on the skidpad centerline
        test_engine_nominal();
        test_engine_teleport_unavailable_falls_back();
        test_engine_takeover_pauses_without_reset();
        test_engine_game_pause_and_resume_history();
        test_engine_safe_area_abort_and_give_up();
        test_engine_reset_failure_pauses();
    }
    if (g_failures == 0) {
        std::cout << "[PASS] All experiment core tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertions failed.\n";
    return 1;
}
