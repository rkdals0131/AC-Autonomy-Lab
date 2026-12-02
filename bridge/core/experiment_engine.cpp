#include "experiment_engine.hpp"

#include "ac_ipc_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <sstream>

namespace ac_exp {

namespace {

constexpr double kAcceptTimeoutS = 5.0;     // relay service response
constexpr double kFreshHoldS = 1.0;         // fresh state needed before a run starts
constexpr double kRecoverStillS = 0.5;
constexpr int kMaxConsecutiveBad = 10;      // non-ok runs in a row -> pause "too_many_failures"

uint32_t sim_command_of(const std::string& m) {
    if (m == "teleport") return static_cast<uint32_t>(ac_ipc::SimCommand::Teleport);
    if (m == "reset_to_track") return static_cast<uint32_t>(ac_ipc::SimCommand::ResetToTrack);
    if (m == "restart_session") return static_cast<uint32_t>(ac_ipc::SimCommand::RestartSession);
    if (m == "teleport_to_pits") return static_cast<uint32_t>(ac_ipc::SimCommand::TeleportToPits);
    return 0;
}

uint32_t api_bit_of(const std::string& m) {
    if (m == "teleport") return ac_ipc::kSimApiSetCarPosition;
    if (m == "reset_to_track") return ac_ipc::kSimApiResetCar;
    if (m == "restart_session") return ac_ipc::kSimApiTryToRestartSession;
    if (m == "teleport_to_pits") return ac_ipc::kSimApiTryToTeleportToPits;
    return 0;
}

std::string result_name(uint32_t r) {
    switch (r) {
        case 0: return "PENDING";
        case 1: return "OK";
        case 2: return "NOT_AVAILABLE";
        case 3: return "ERROR";
        case 4: return "NOT_VERIFIED";
        case 5: return "REJECTED";
        case 6: return "TIMEOUT";
        default: return "UNKNOWN";
    }
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

double finite_or(double v, double def) { return std::isfinite(v) ? v : def; }

}  // namespace

const char* disarm_reason_name(uint32_t reason) {
    switch (static_cast<ac_ipc::DisarmReason>(reason)) {
        case ac_ipc::DisarmReason::None: return "NONE";
        case ac_ipc::DisarmReason::LeaseTimeout: return "TIMEOUT";
        case ac_ipc::DisarmReason::UserBrake: return "USER_BRAKE";
        case ac_ipc::DisarmReason::UserSteer: return "USER_STEER";
        case ac_ipc::DisarmReason::PanicKeyF11: return "PANIC_F11";
        case ac_ipc::DisarmReason::GamePaused: return "PAUSED";
        case ac_ipc::DisarmReason::HostDisarm: return "HOST";
        case ac_ipc::DisarmReason::ReplayMode: return "REPLAY";
        case ac_ipc::DisarmReason::SimCommand: return "SIM_COMMAND";
    }
    return "UNKNOWN";
}

const char* phase_name(Phase p) {
    switch (p) {
        case Phase::Init: return "INIT";
        case Phase::WaitState: return "WAIT_STATE";
        case Phase::Reset: return "RESET";
        case Phase::Arm: return "ARM";
        case Phase::Prep: return "PREP";
        case Phase::Excite: return "EXCITE";
        case Phase::Recover: return "RECOVER";
        case Phase::Disarm: return "DISARM";
        case Phase::Paused: return "PAUSED";
        case Phase::WaitUnpause: return "WAIT_UNPAUSE";
        case Phase::Done: return "DONE";
    }
    return "?";
}

std::string utc_iso8601_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[40];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
    char out[48];
    std::snprintf(out, sizeof(out), "%s.%03dZ", buf, static_cast<int>(ms));
    return out;
}

// =============================================================================================
// Construction / inputs
// =============================================================================================

ExperimentEngine::ExperimentEngine(Plan plan, EngineIO& io, std::string session)
    : plan_(std::move(plan)), io_(io), session_(std::move(session)) {
    vp_ = vehicle_params_from(plan_.controller);
    tracker_.configure(plan_.controller, vp_);
    for (const auto& m : plan_.reset.methods) methods_[m];
}

void ExperimentEngine::load_history(const std::vector<nlohmann::json>& runs) {
    int max_pass = 0;
    for (const auto& r : runs) {
        if (!r.is_object() || !r.contains("slot") || !r.contains("status")) continue;
        const int pass = r.value("pass", 0);
        const size_t slot = r.value("slot", static_cast<size_t>(0));
        const std::string status = r.value("status", std::string());
        const auto key = std::make_pair(pass, slot);
        if (r.value("counts_as_attempt", false)) attempts_[key] += 1;
        if (status == "ok" || status == "invalid") finished_.insert(key);
        per_maneuver_[r.value("maneuver", std::string("?"))][status] += 1;
        totals_[status] += 1;
        max_pass = std::max(max_pass, pass);
        ++run_seq_;
    }
    pass_ = max_pass;
    if (!runs.empty()) {
        io_.log(0, "resuming session: " + std::to_string(runs.size()) + " previous runs, continuing at pass " +
                       std::to_string(pass_));
    }
}

void ExperimentEngine::set_vehicle(const VehicleParams& vp) {
    vp_ = vp;
    tracker_.configure(plan_.controller, vp_);
}

void ExperimentEngine::set_centerline(std::vector<Vec2> pts, bool closed) {
    centerline_ = std::move(pts);
    centerline_closed_ = closed;
    cl_hint_ = static_cast<size_t>(-1);
}

void ExperimentEngine::on_capabilities(const nlohmann::json& caps) {
    caps_.known = true;
    caps_.present = caps.value("present", false);
    caps_.mask = caps.value("capability_mask", 0u);
    caps_.physics_allowed = caps.value("physics_allowed", -1);
    caps_.reset_allowed = caps.value("reset_allowed", -1);
}

bool ExperimentEngine::streaming() const {
    switch (phase_) {
        case Phase::Arm: return run_.arm_accepted;
        case Phase::Prep:
        case Phase::Excite:
        case Phase::Recover: return true;
        default: return false;
    }
}

int32_t ExperimentEngine::auto_gear() const { return tracker_.gear(s().gear, s().rpm, true); }

void ExperimentEngine::send(const DriveOutput& cmd) {
    if (run_.arm_accepted && run_.epoch != 0) io_.send_drive(run_.epoch, cmd);
}

void ExperimentEngine::emit(const std::string& event, const std::string& status, const std::string& reason,
                            nlohmann::json data) {
    ExperimentEventOut ev{};
    if (run_.active) {
        ev.run_id = run_.run_id;
        ev.pass = pass_;
        ev.slot = static_cast<int64_t>(run_.spec.slot);
        ev.maneuver = run_.spec.maneuver;
        ev.maneuver_type = run_.spec.type;
        ev.variant = run_.spec.variant;
        ev.repetition = run_.spec.repetition;
        ev.attempt = run_.attempt;
    } else {
        ev.pass = pass_;
    }
    ev.phase = phase_name(phase_);
    ev.event = event;
    ev.status = status;
    ev.reason = reason;
    ev.data = std::move(data);
    last_event_ = event + (reason.empty() ? "" : ":" + reason);
    io_.emit_event(ev);
}

void ExperimentEngine::mark_phase(const std::string& name) {
    if (!run_.active) return;
    run_.phases.push_back({{"phase", name},
                           {"t_s", now_ - run_.t_start},
                           {"stamp_ns", in_.ros_time_ns},
                           {"frame_index", in_.frame_index}});
}

void ExperimentEngine::enter(Phase p) {
    phase_ = p;
    phase_t0_ = now_;
    if (run_.active && p != Phase::Paused && p != Phase::Done && p != Phase::WaitUnpause) {
        mark_phase(phase_name(p));
        emit("phase_start");
    }
}

// =============================================================================================
// Operator control
// =============================================================================================

void ExperimentEngine::pause(const std::string& reason) {
    if (phase_ == Phase::Done || phase_ == Phase::Paused) return;
    const std::string r = reason.empty() ? "operator" : reason;
    if (run_.active) {
        pending_operator_pause_ = r;  // the active run finishes safely first
    } else {
        enter_pause(r, -1.0);
    }
}

void ExperimentEngine::resume() {
    pending_operator_pause_.clear();
    if (phase_ == Phase::Paused) resume_requested_ = true;
}

void ExperimentEngine::stop() { stop_requested_ = true; }

void ExperimentEngine::enter_pause(const std::string& reason, double auto_resume_s) {
    pause_reason_ = reason;
    pause_t0_ = now_;
    auto_resume_at_ = auto_resume_s > 0.0 ? now_ + auto_resume_s : -1.0;
    enter(Phase::Paused);
    nlohmann::json d = nlohmann::json::object();
    if (auto_resume_at_ > 0.0) d["auto_resume_in_s"] = auto_resume_s;
    emit("paused", "", reason, d);
    io_.log(1, "plan PAUSED: " + reason +
                   (auto_resume_at_ > 0.0 ? " (auto-resume in " + std::to_string(static_cast<int>(auto_resume_s)) + " s)"
                                           : " (resume with the /ac/experiment/resume service)"));
}

void ExperimentEngine::do_resume() {
    resume_requested_ = false;
    emit("resumed", "", pause_reason_);
    io_.log(0, "plan resumed (was paused: " + pause_reason_ + ")");
    if (pause_reason_ == "reset_failed" || pause_reason_ == "too_many_failures") {
        for (auto& [name, ms] : methods_) {
            ms.disabled = false;
            ms.disabled_reason.clear();
            ms.consecutive_failures = 0;
        }
    }
    consecutive_bad_ = 0;
    pause_reason_.clear();
    auto_resume_at_ = -1.0;
    begin_next_run();
}

// =============================================================================================
// Scheduling
// =============================================================================================

void ExperimentEngine::begin_next_run() {
    run_ = RunCtx{};
    while (true) {
        if (stop_requested_) {
            done_reason_ = "stopped";
            enter(Phase::Done);
            emit("plan_done", "stopped");
            return;
        }
        if (cached_pass_ != pass_) {
            runs_ = expand_runs(plan_, pass_);
            cached_pass_ = pass_;
        }
        if (runs_.empty()) {
            done_reason_ = "no_enabled_runs";
            enter(Phase::Done);
            emit("plan_done", "empty");
            return;
        }
        const RunSpec* pick = nullptr;
        for (const auto& r : runs_) {
            const auto key = std::make_pair(pass_, r.slot);
            if (finished_.count(key)) continue;
            if (attempts_[key] >= plan_.max_attempts_per_run) {
                finished_.insert(key);
                emit("gave_up", "", r.maneuver, {{"slot", r.slot}, {"attempts", attempts_[key]}});
                continue;
            }
            pick = &r;
            break;
        }
        if (!pick) {
            ++pass_;
            if (plan_.plan_repeats > 0 && pass_ >= plan_.plan_repeats) {
                done_reason_ = "complete";
                enter(Phase::Done);
                emit("plan_done", "complete");
                io_.log(0, "plan complete");
                return;
            }
            emit("pass_start", "", "", {{"pass", pass_}});
            continue;
        }
        const auto key = std::make_pair(pass_, pick->slot);
        std::string err;
        auto man = make_maneuver(pick->type, pick->params, &err);
        if (!man) {
            nlohmann::json res = {{"session", session_}, {"plan", plan_.name}, {"run_id", ""}, {"pass", pass_},
                                  {"slot", pick->slot}, {"maneuver", pick->maneuver}, {"type", pick->type},
                                  {"variant", pick->variant}, {"repetition", pick->repetition}, {"status", "invalid"},
                                  {"reason", err}, {"counts_as_attempt", false}, {"params", pick->params}};
            io_.run_finished(res);
            io_.log(2, "invalid maneuver params: " + err);
            finished_.insert(key);
            per_maneuver_[pick->maneuver]["invalid"] += 1;
            totals_["invalid"] += 1;
            continue;
        }
        run_.active = true;
        run_.spec = *pick;
        run_.man = std::move(man);
        run_.route = &plan_.routes.at(pick->route);
        if (!pick->start_pose.empty()) run_.start_pose = plan_.start_poses.at(pick->start_pose);
        char id[32];
        std::snprintf(id, sizeof(id), "r%05llu", static_cast<unsigned long long>(++run_seq_));
        run_.run_id = id;
        run_.attempt = attempts_[key] + 1;
        run_.t_start = now_;
        run_.ros_start_ns = in_.ros_time_ns;
        run_.frame_start = in_.frame_index;
        run_.wall_start = utc_iso8601_now();
        emit("run_start", "", "",
             {{"params", run_.man->resolved_params()}, {"route", pick->route}, {"start_pose", pick->start_pose}});
        io_.log(0, "run " + run_.run_id + ": " + pick->maneuver + " variant " + std::to_string(pick->variant) +
                       " rep " + std::to_string(pick->repetition) + " (pass " + std::to_string(pass_) + ", slot " +
                       std::to_string(pick->slot) + ", attempt " + std::to_string(run_.attempt) + ")");
        enter(Phase::WaitState);
        return;
    }
}

void ExperimentEngine::finish_run() {
    if (!run_.active) return;
    const auto key = std::make_pair(pass_, run_.spec.slot);
    const std::string status = run_.status.empty() ? "aborted" : run_.status;
    const bool counts = status == "ok" || status == "aborted";
    if (counts) attempts_[key] += 1;
    if (status == "ok") finished_.insert(key);
    per_maneuver_[run_.spec.maneuver][status] += 1;
    totals_[status] += 1;
    if (status == "ok") {
        consecutive_bad_ = 0;
    } else if (status != "takeover") {
        ++consecutive_bad_;
    }

    nlohmann::json res;
    res["session"] = session_;
    res["plan"] = plan_.name;
    res["run_id"] = run_.run_id;
    res["pass"] = pass_;
    res["slot"] = run_.spec.slot;
    res["maneuver"] = run_.spec.maneuver;
    res["type"] = run_.spec.type;
    res["route"] = run_.spec.route;
    res["start_pose"] = run_.spec.start_pose;
    res["variant"] = run_.spec.variant;
    res["repetition"] = run_.spec.repetition;
    res["attempt"] = run_.attempt;
    res["params"] = run_.man ? run_.man->resolved_params() : run_.spec.params;
    res["status"] = status;
    res["reason"] = run_.reason;
    res["abort_phase"] = run_.abort_phase;
    res["counts_as_attempt"] = counts;
    if (run_.disarm_reason != 0) res["disarm_reason"] = disarm_reason_name(run_.disarm_reason);
    res["reset"] = {{"method", run_.reset_method},
                    {"at_start_pose", run_.at_start_pose},
                    {"rounds", run_.round + (run_.reset_method.empty() ? 0 : 1)},
                    {"attempts", run_.reset_attempts}};
    res["epoch"] = run_.epoch;
    res["t_start_s"] = run_.t_start;
    res["duration_s"] = now_ - run_.t_start;
    res["wall_time_start"] = run_.wall_start;
    res["wall_time_end"] = utc_iso8601_now();
    res["stamp_start_ns"] = run_.ros_start_ns;
    res["stamp_end_ns"] = in_.ros_time_ns;
    res["frame_index_start"] = run_.frame_start;
    res["frame_index_end"] = in_.frame_index;
    res["phases"] = run_.phases;
    res["excite"] = run_.excite;
    res["transfer_m"] = run_.transfer_s;
    res["recover_timeout"] = run_.recover_timeout;
    io_.run_finished(res);
    emit("run_end", status, run_.reason, {{"duration_s", now_ - run_.t_start}});
    io_.log(status == "ok" ? 0 : 1, "run " + run_.run_id + " " + run_.spec.maneuver + " -> " + status +
                                        (run_.reason.empty() ? "" : " (" + run_.reason + ")"));

    const std::string after = run_.after;
    const std::string after_reason = run_.after_reason;
    run_ = RunCtx{};

    if (after == "pause") {
        enter_pause(after_reason, after_reason == "reset_failed" ? plan_.reset.failure_pause_s : -1.0);
    } else if (after == "wait_unpause") {
        enter(Phase::WaitUnpause);
        emit("waiting_for_unpause");
    } else if (stop_requested_) {
        done_reason_ = "stopped";
        enter(Phase::Done);
        emit("plan_done", "stopped");
    } else if (!pending_operator_pause_.empty()) {
        const std::string r = pending_operator_pause_;
        pending_operator_pause_.clear();
        enter_pause(r, -1.0);
    } else if (consecutive_bad_ >= kMaxConsecutiveBad) {
        enter_pause("too_many_failures", plan_.reset.failure_pause_s);
    } else {
        begin_next_run();
    }
}

// =============================================================================================
// Tick
// =============================================================================================

void ExperimentEngine::tick(const EngineTickInput& in) {
    in_ = in;
    now_ = in.now;
    dt_ = last_tick_ < 0.0 ? 0.01 : std::clamp(now_ - last_tick_, 0.0, 0.2);
    last_tick_ = now_;
    if (fresh() && !in_.game_paused) {
        if (fresh_since_ < 0.0) fresh_since_ = now_;
    } else {
        fresh_since_ = -1.0;
    }

    switch (phase_) {
        case Phase::Init:
            emit("session_start", "", "",
                 {{"plan", plan_.name}, {"safe_area_validated_in_game", plan_.safe_area_validated_in_game}});
            begin_next_run();
            break;
        case Phase::WaitState: tick_wait_state(); break;
        case Phase::Reset: tick_reset(); break;
        case Phase::Arm: tick_arm(); break;
        case Phase::Prep: tick_prep(); break;
        case Phase::Excite: tick_excite(); break;
        case Phase::Recover: tick_recover(); break;
        case Phase::Disarm: tick_disarm(); break;
        case Phase::Paused: tick_paused(); break;
        case Phase::WaitUnpause: tick_wait_unpause(); break;
        case Phase::Done: break;
    }
}

void ExperimentEngine::tick_wait_state() {
    if (stop_requested_ || !pending_operator_pause_.empty()) {
        run_.status = "interrupted";
        run_.reason = stop_requested_ ? "stopped" : "operator_pause";
        run_.abort_phase = phase_name(phase_);
        finish_run();
        return;
    }
    if (fresh_since_ >= 0.0 && since(fresh_since_) >= kFreshHoldS) {
        enter(Phase::Reset);
        run_.round = 0;
        start_reset_round();
        return;
    }
    if (since(phase_t0_) > 10.0 && std::fmod(since(phase_t0_), 30.0) < dt_) {
        io_.log(1, in_.game_paused ? "waiting: game is paused" : "waiting for fresh vehicle state (is AC running?)");
    }
}

// ------------------------------- RESET -------------------------------

bool ExperimentEngine::method_available(const std::string& m, std::string* why) const {
    const auto it = methods_.find(m);
    if (it != methods_.end() && it->second.disabled) {
        if (why) *why = it->second.disabled_reason;
        return false;
    }
    if (caps_.known && caps_.present) {
        const uint32_t bit = api_bit_of(m);
        if (bit != 0 && (caps_.mask & bit) == 0) {
            if (why) *why = "function missing in CSP";
            return false;
        }
        if (m == "reset_to_track" && caps_.reset_allowed == 0) {
            if (why) *why = "ac.isCarResetAllowed() == false";
            return false;
        }
    }
    return true;
}

void ExperimentEngine::start_reset_round() {
    run_.chain.clear();
    nlohmann::json skipped = nlohmann::json::object();
    for (const auto& m : plan_.reset.methods) {
        std::string why;
        if (m == "teleport" && !run_.start_pose) {
            skipped[m] = "maneuver has no start_pose";
            continue;
        }
        if (!method_available(m, &why)) {
            skipped[m] = why;
            continue;
        }
        run_.chain.push_back(m);
    }
    run_.method_idx = 0;
    run_.round_t0 = now_;
    run_.rsub = ResetSub::Choose;
    run_.rsub_t0 = now_;
    emit("reset_round", "", "", {{"round", run_.round}, {"chain", run_.chain}, {"skipped", skipped}});
    if (run_.chain.empty()) reset_round_failed("no_reset_method_available");
}

void ExperimentEngine::send_reset_command() {
    const std::string m = run_.chain[run_.method_idx];
    run_.method = m;
    run_.token = ++token_seq_;
    run_.command_id = 0;
    run_.verified_by_bridge = false;
    run_.still_since = -1.0;
    methods_[m].attempts += 1;

    SimCommandRequestOut req{};
    req.token = run_.token;
    req.command = sim_command_of(m);
    if (m == "teleport" && run_.start_pose) {
        req.x = run_.start_pose->x;
        req.y = run_.start_pose->y;
        req.yaw = run_.start_pose->yaw;
    }
    req.pos_tolerance_m = plan_.reset.pos_tolerance_m;
    req.yaw_tolerance_deg = plan_.reset.yaw_tolerance_deg;
    req.verify_timeout_ms = plan_.reset.verify_timeout_ms;
    req.fuel_mult = plan_.reset.fuel_mult;
    run_.current_attempt = {{"method", m}, {"round", run_.round}, {"t_s", now_ - run_.t_start}};
    emit("reset_command", "", m);
    run_.rsub = ResetSub::AwaitAccept;
    run_.rsub_t0 = now_;
    io_.request_sim_command(req);
}

void ExperimentEngine::reset_attempt_done(const std::string& outcome, const std::string& detail, bool count_failure,
                                          bool disable) {
    auto& ms = methods_[run_.method];
    if (count_failure) {
        ms.failed += 1;
        ms.consecutive_failures += 1;
        if (ms.consecutive_failures >= plan_.reset.max_consecutive_failures) {
            ms.disabled = true;
            ms.disabled_reason = std::to_string(ms.consecutive_failures) + " consecutive failures";
        }
    }
    if (disable) {
        ms.not_available += 1;
        ms.disabled = true;
        ms.disabled_reason = "NOT_AVAILABLE: " + detail;
    }
    run_.current_attempt["outcome"] = outcome;
    run_.current_attempt["detail"] = detail;
    run_.current_attempt["elapsed_s"] = now_ - run_.t_start - run_.current_attempt.value("t_s", 0.0);
    run_.reset_attempts.push_back(run_.current_attempt);
    emit("reset_attempt", outcome, run_.method, run_.current_attempt);
    io_.log(1, "reset " + run_.method + " failed: " + outcome + (detail.empty() ? "" : " (" + detail + ")"));
    run_.method_idx += 1;
    run_.rsub = ResetSub::Choose;
    run_.rsub_t0 = now_;
}

void ExperimentEngine::reset_succeeded() {
    auto& ms = methods_[run_.method];
    ms.ok += 1;
    ms.consecutive_failures = 0;
    run_.current_attempt["outcome"] = "ok";
    run_.current_attempt["elapsed_s"] = now_ - run_.t_start - run_.current_attempt.value("t_s", 0.0);
    run_.reset_attempts.push_back(run_.current_attempt);
    run_.reset_method = run_.method;
    emit("reset_done", "ok", run_.method, run_.current_attempt);
    start_arm();
}

void ExperimentEngine::reset_round_failed(const std::string& why) {
    emit("reset_round_failed", "", why, {{"round", run_.round}});
    run_.round += 1;
    if (run_.chain.empty() || run_.round >= plan_.reset.max_rounds) {
        run_.status = "reset_failed";
        run_.reason = why;
        run_.abort_phase = "RESET";
        run_.after = "pause";
        run_.after_reason = "reset_failed";
        finish_run();
        return;
    }
    run_.rsub = ResetSub::Backoff;
    run_.rsub_t0 = now_;
}

bool ExperimentEngine::near_route_or_centerline() const {
    if (!fresh()) return false;
    const auto& v = s();
    const double max_off = plan_.controller.transfer_max_offset_m;
    if (run_.route) {
        const auto pr = run_.route->project({v.x, v.y});
        const bool along = run_.route->closed() || (pr.s >= -max_off && pr.remaining >= 0.0);
        if (std::abs(pr.cte) <= max_off && along) return true;
    }
    for (const auto& p : centerline_) {
        if (std::hypot(p.x - v.x, p.y - v.y) <= max_off) return true;
    }
    return false;
}

bool ExperimentEngine::route_joinable(const VehicleSample& v) const {
    if (!run_.route) return false;
    const auto pr = run_.route->project({v.x, v.y});
    if (std::abs(pr.cte) > plan_.controller.transfer_join_cte_m) return false;
    if (std::abs(wrap_pi(pr.heading - v.yaw)) > plan_.controller.transfer_join_heading_deg * kDegToRad) return false;
    if (!run_.route->closed() && (pr.s < -2.0 || pr.s > plan_.controller.transfer_join_max_s_m)) return false;
    return true;
}

void ExperimentEngine::on_sim_command_response(uint64_t token, bool accepted, uint64_t command_id,
                                               const std::string& message) {
    if (phase_ != Phase::Reset || run_.rsub != ResetSub::AwaitAccept || token != run_.token) {
        io_.log(0, "ignoring late sim-command response (" + message + ")");
        return;
    }
    run_.current_attempt["relay_message"] = message;
    if (!accepted) {
        reset_attempt_done("relay_rejected", message, true, false);
        return;
    }
    run_.command_id = command_id;
    run_.current_attempt["command_id"] = command_id;
    run_.rsub = ResetSub::AwaitResult;
    run_.rsub_t0 = now_;
}

void ExperimentEngine::on_sim_command_result(const SimCommandResultIn& r) {
    if (phase_ != Phase::Reset || run_.rsub != ResetSub::AwaitResult || r.command_id != run_.command_id) {
        return;  // another client's command, or a late result
    }
    const std::string name = r.result_name.empty() ? result_name(r.result) : r.result_name;
    run_.current_attempt["result"] = name;
    run_.current_attempt["api_used"] = r.api_used;
    run_.current_attempt["message"] = r.message;
    if (std::isfinite(r.pos_error_m)) run_.current_attempt["bridge_pos_error_m"] = r.pos_error_m;
    if (std::isfinite(r.yaw_error_deg)) run_.current_attempt["bridge_yaw_error_deg"] = r.yaw_error_deg;
    run_.current_attempt["bridge_elapsed_ms"] = r.elapsed_ms;
    switch (r.result) {
        case static_cast<uint32_t>(ac_ipc::SimCommandResult::Ok):
            run_.verified_by_bridge = true;
            run_.rsub = ResetSub::Settle;
            run_.rsub_t0 = now_;
            run_.still_since = -1.0;
            break;
        case static_cast<uint32_t>(ac_ipc::SimCommandResult::NotVerified):
            run_.verified_by_bridge = false;
            run_.rsub = ResetSub::Settle;
            run_.rsub_t0 = now_;
            run_.still_since = -1.0;
            break;
        case static_cast<uint32_t>(ac_ipc::SimCommandResult::NotAvailable):
            reset_attempt_done("not_available", r.message, false, true);
            break;
        default:
            reset_attempt_done(lower(name), r.message, true, false);
            break;
    }
}

void ExperimentEngine::tick_reset() {
    if (stop_requested_ || !pending_operator_pause_.empty()) {
        run_.status = "interrupted";
        run_.reason = stop_requested_ ? "stopped" : "operator_pause";
        run_.abort_phase = "RESET";
        finish_run();
        return;
    }
    if (in_.game_paused && (run_.rsub == ResetSub::Choose || run_.rsub == ResetSub::Backoff)) {
        run_.round_t0 += dt_;  // the round clock does not run while the game is paused
        run_.rsub_t0 += dt_;
        return;
    }
    if (run_.rsub != ResetSub::Backoff && since(run_.round_t0) > plan_.limits.timeouts.reset_s) {
        if (run_.rsub != ResetSub::Choose) {
            run_.current_attempt["outcome"] = "round_timeout";
            run_.reset_attempts.push_back(run_.current_attempt);
        }
        reset_round_failed("reset_round_timeout");
        return;
    }
    switch (run_.rsub) {
        case ResetSub::Choose:
            if (run_.method_idx >= run_.chain.size()) {
                reset_round_failed("all_methods_failed");
            } else {
                send_reset_command();
            }
            break;
        case ResetSub::AwaitAccept:
            if (since(run_.rsub_t0) > kAcceptTimeoutS) reset_attempt_done("no_service_response", "", true, false);
            break;
        case ResetSub::AwaitResult:
            if (since(run_.rsub_t0) > plan_.reset.result_timeout_s) reset_attempt_done("no_result", "", true, false);
            break;
        case ResetSub::Settle: {
            if (since(run_.rsub_t0) > plan_.limits.timeouts.settle_s) {
                reset_attempt_done("settle_timeout", fresh() ? "car did not come to rest" : "no fresh state", true, false);
                break;
            }
            if (!fresh() || s().speed() >= plan_.limits.standstill_speed_mps) {
                run_.still_since = -1.0;
                break;
            }
            if (run_.still_since < 0.0) run_.still_since = now_;
            if (since(run_.still_since) < plan_.limits.settle_hold_s) break;
            const auto& v = s();
            if (run_.method == "teleport" && run_.start_pose) {
                const double pe = std::hypot(v.x - run_.start_pose->x, v.y - run_.start_pose->y);
                const double ye = std::abs(wrap_pi(v.yaw - run_.start_pose->yaw)) * kRadToDeg;
                run_.current_attempt["pose_error_m"] = pe;
                run_.current_attempt["yaw_error_deg"] = ye;
                run_.current_attempt["verified_by"] = run_.verified_by_bridge ? "bridge+runner" : "runner";
                if (pe <= plan_.reset.pos_tolerance_m && ye <= plan_.reset.yaw_tolerance_deg) {
                    run_.at_start_pose = true;
                    reset_succeeded();
                } else {
                    std::ostringstream ss;
                    ss << "pose error " << pe << " m / " << ye << " deg after settling";
                    reset_attempt_done("pose_check_failed", ss.str(), true, false);
                }
            } else if (near_route_or_centerline()) {
                run_.current_attempt["pose"] = {v.x, v.y, v.yaw * kRadToDeg};
                reset_succeeded();
            } else {
                std::ostringstream ss;
                ss << "car at (" << v.x << ", " << v.y << ") is not near the route or the centerline";
                reset_attempt_done("not_near_route", ss.str(), true, false);
            }
            break;
        }
        case ResetSub::Backoff:
            if (since(run_.rsub_t0) >= plan_.reset.retry_backoff_s) start_reset_round();
            break;
    }
}

// ------------------------------- ARM -------------------------------

void ExperimentEngine::start_arm() {
    enter(Phase::Arm);
    run_.arm_token = ++token_seq_;
    run_.arm_accepted = false;
    run_.armed_confirmed = false;
    run_.epoch = 0;
    io_.request_arm(run_.arm_token);
}

void ExperimentEngine::on_arm_response(uint64_t token, bool accepted, uint64_t epoch, const std::string& message) {
    if (phase_ != Phase::Arm || token != run_.arm_token || run_.arm_accepted) {
        // A late answer to an arm request we gave up on: its epoch is never streamed, so the bridge
        // never engages it (and a disarm here could cancel a newer arm).
        return;
    }
    if (!accepted) {
        abort_run("interrupted", "arm_rejected: " + message, RecoverMode::Normal, false);
        return;
    }
    run_.arm_accepted = true;
    run_.epoch = epoch;
    emit("arm_accepted", "", "", {{"epoch", epoch}});
}

void ExperimentEngine::on_disarm_response(uint64_t, bool accepted, const std::string& message) {
    if (!accepted) io_.log(1, "disarm request not accepted: " + message);
}

void ExperimentEngine::tick_arm() {
    if (stop_requested_ || !pending_operator_pause_.empty()) {
        abort_run("interrupted", stop_requested_ ? "stopped" : "operator_pause", RecoverMode::Normal, false);
        return;
    }
    if (!run_.arm_accepted) {
        if (since(phase_t0_) > plan_.limits.timeouts.arm_s) {
            abort_run("interrupted", "arm_no_response", RecoverMode::Normal, false);
        }
        return;
    }
    if (!fresh()) {
        abort_run("interrupted", "stale_state", RecoverMode::Normal, false);
        return;
    }
    DriveOutput hold{};
    hold.brake = plan_.controller.standstill_brake;
    hold.gear = auto_gear();
    send(hold);
    const auto& d = in_.drive;
    if (d.valid && d.epoch == run_.epoch) {
        if (d.armed) {
            run_.armed_confirmed = true;
            emit("armed", "", "", {{"epoch", run_.epoch}});
            start_prep();
            return;
        }
        if (d.disarm_reason != 0 && d.disarm_reason != static_cast<uint32_t>(ac_ipc::DisarmReason::HostDisarm)) {
            handle_unexpected_disarm(d.disarm_reason);
            return;
        }
    }
    if (since(phase_t0_) > plan_.limits.timeouts.arm_s) {
        abort_run("interrupted", "arm_timeout", RecoverMode::Normal, false);
    }
}

// ------------------------------- Safety -------------------------------

void ExperimentEngine::abort_run(const std::string& status, const std::string& reason, RecoverMode mode,
                                 bool recover) {
    if (!run_.active) return;
    const bool in_recover = phase_ == Phase::Recover || phase_ == Phase::Disarm;
    if (in_recover && !run_.status.empty()) {
        // The run already has its outcome (e.g. a completed excitation); keep it, note the issue.
        run_.excite["post_issue"] = reason;
    } else {
        run_.status = status;
        run_.reason = reason;
        run_.abort_phase = phase_name(phase_);
        abort_reasons_[reason] += 1;
    }
    if (phase_ == Phase::Excite) {
        run_.end_reason = "aborted:" + reason;
        run_.frame_excite_end = in_.frame_index;
        run_.ros_excite_end_ns = in_.ros_time_ns;
        run_.excite["duration_s"] = now_ - run_.excite_t0;
        run_.excite["end_reason"] = run_.end_reason;
        run_.excite["frame_index_end"] = in_.frame_index;
        run_.excite["stamp_end_ns"] = in_.ros_time_ns;
    }
    emit("abort", status, reason);
    if (recover && run_.armed_confirmed && phase_ != Phase::Recover && phase_ != Phase::Disarm) {
        start_recover(mode);
    } else if (run_.arm_accepted && phase_ != Phase::Disarm) {
        start_disarm();
    } else if (phase_ != Phase::Disarm) {
        finish_run();
    }
}

void ExperimentEngine::handle_unexpected_disarm(uint32_t reason) {
    run_.disarm_reason = reason;
    const std::string rname = disarm_reason_name(reason);
    disarm_reasons_[rname] += 1;
    if (ac_ipc::is_human_takeover(reason)) {
        // Someone is at the PC: no recovery commands, no reset. The plan waits for resume().
        run_.after = "pause";
        run_.after_reason = "takeover:" + rname;
        abort_run("takeover", rname, RecoverMode::Normal, false);
        return;
    }
    switch (static_cast<ac_ipc::DisarmReason>(reason)) {
        case ac_ipc::DisarmReason::GamePaused:
            run_.after = "wait_unpause";
            abort_run("interrupted", "game_paused", RecoverMode::Normal, false);
            break;
        case ac_ipc::DisarmReason::ReplayMode:
            run_.after = "pause";
            run_.after_reason = "replay";
            abort_run("interrupted", "replay", RecoverMode::Normal, false);
            break;
        case ac_ipc::DisarmReason::HostDisarm:
            // Someone disarmed through the relay (operator tool / another node): treat as an operator pause.
            run_.after = "pause";
            run_.after_reason = "host_disarm";
            abort_run("interrupted", "host_disarm", RecoverMode::Normal, false);
            break;
        case ac_ipc::DisarmReason::LeaseTimeout:
            abort_run("interrupted", "lease_timeout", RecoverMode::Normal, false);
            break;
        case ac_ipc::DisarmReason::SimCommand:
            abort_run("interrupted", "sim_command", RecoverMode::Normal, false);
            break;
        default:
            abort_run("interrupted", "disarmed:" + rname, RecoverMode::Normal, false);
            break;
    }
}

bool ExperimentEngine::check_stream_health() {
    if (!fresh()) {
        abort_run("interrupted", "stale_state", RecoverMode::Normal, false);
        return false;
    }
    const auto& d = in_.drive;
    if (d.valid && d.age_s < 1.0) {
        if (d.epoch != run_.epoch && d.epoch > run_.epoch) {
            run_.after = "pause";
            run_.after_reason = "foreign_arm";
            abort_run("interrupted", "foreign_arm", RecoverMode::Normal, false);
            return false;
        }
        if (d.epoch == run_.epoch && !d.armed) {
            handle_unexpected_disarm(d.disarm_reason);
            return false;
        }
    }
    return true;
}

bool ExperimentEngine::check_motion_limits(bool include_area, bool include_heading, const RouteProjection* proj) {
    const auto& v = s();
    const auto& L = plan_.limits;
    const bool spin_cond = std::abs(v.yaw_rate) > L.max_yaw_rate_radps ||
                           (std::abs(v.vx) > L.sideslip_min_speed_mps &&
                            std::abs(v.sideslip(L.sideslip_min_speed_mps)) > L.max_sideslip_deg * kDegToRad);
    if (spin_cond) {
        if (run_.spin_since < 0.0) run_.spin_since = now_;
        if (since(run_.spin_since) >= L.spin_hold_s) {
            abort_run("aborted", "spin", RecoverMode::Spin, true);
            return false;
        }
    } else {
        run_.spin_since = -1.0;
    }
    if (v.speed() > L.max_speed_mps + L.overspeed_margin_mps) {
        abort_run("aborted", "overspeed", RecoverMode::Normal, true);
        return false;
    }
    if (include_area && plan_.safe_area.clearance({v.x, v.y}) < L.safe_area_margin_m) {
        abort_run("aborted", "left_safe_area", RecoverMode::Out, true);
        return false;
    }
    if (include_heading && proj &&
        std::abs(wrap_pi(proj->heading - v.yaw)) > L.max_route_heading_error_deg * kDegToRad) {
        abort_run("aborted", "heading_error", RecoverMode::Out, true);
        return false;
    }
    return true;
}

// ------------------------------- PREP -------------------------------

void ExperimentEngine::start_prep() {
    enter(Phase::Prep);
    tracker_.reset_speed_integrator();
    run_.trim_buf.clear();
    run_.ok_since = -1.0;
    run_.psub_t0 = now_;
    const bool on_route = run_.at_start_pose || route_joinable(s());
    if (on_route) {
        run_.psub = run_.man->standstill_start() ? PrepSub::Stop : PrepSub::Hold;
        return;
    }
    if (centerline_.size() < 2) {
        abort_run("interrupted", "no_route_to_start: car is off the route and no centerline is loaded",
                  RecoverMode::Normal, true);
        return;
    }
    double best = std::numeric_limits<double>::infinity();
    for (const auto& p : centerline_) best = std::min(best, std::hypot(p.x - s().x, p.y - s().y));
    if (best > plan_.controller.transfer_max_offset_m) {
        abort_run("interrupted", "no_route_to_start: car is " + std::to_string(best) + " m from the centerline",
                  RecoverMode::Normal, true);
        return;
    }
    run_.psub = PrepSub::Transfer;
    run_.transfer_t0 = now_;
    cl_hint_ = static_cast<size_t>(-1);
    emit("transfer_start", "", "", {{"centerline_distance_m", best}});
}

void ExperimentEngine::tick_prep() {
    if (stop_requested_ || !pending_operator_pause_.empty()) {
        abort_run("interrupted", stop_requested_ ? "stopped" : "operator_pause", RecoverMode::Normal, true);
        return;
    }
    if (!check_stream_health()) return;
    const auto& v = s();
    const auto& C = plan_.controller;
    DriveOutput cmd{};
    cmd.gear = auto_gear();

    if (run_.psub == PrepSub::Transfer) {
        if (!check_motion_limits(false, false, nullptr)) return;
        cmd.steer = tracker_.steer_polyline(centerline_, centerline_closed_, v, &cl_hint_);
        tracker_.speed(C.transfer_speed_mps, v.vx, dt_, &cmd.throttle, &cmd.brake);
        run_.transfer_s += std::abs(v.vx) * dt_;
        if (route_joinable(v)) {
            emit("transfer_joined", "", "", {{"transfer_m", run_.transfer_s}});
            run_.psub = run_.man->standstill_start() ? PrepSub::Stop : PrepSub::Hold;
            run_.psub_t0 = now_;
            run_.ok_since = -1.0;
        } else if (since(run_.transfer_t0) > C.transfer_timeout_s) {
            abort_run("interrupted", "transfer_timeout", RecoverMode::Normal, true);
            return;
        } else if (!centerline_closed_ && cl_hint_ + 2 >= centerline_.size()) {
            abort_run("interrupted", "transfer_end_of_centerline", RecoverMode::Normal, true);
            return;
        }
        send(cmd);
        return;
    }

    RouteProjection pr{};
    const double fb = tracker_.steer(*run_.route, v, &pr);
    if (!check_motion_limits(true, true, &pr)) return;
    const double head_err = std::abs(wrap_pi(pr.heading - v.yaw));
    cmd.steer = fb;

    if (run_.psub == PrepSub::Hold) {
        const double target = run_.man->prep_speed();
        tracker_.speed(target, v.vx, dt_, &cmd.throttle, &cmd.brake);
        if (!run_.route->closed()) {
            const double stop_d = v.vx * v.vx / (2.0 * plan_.limits.route_end_decel_mps2);
            if (pr.remaining - stop_d < plan_.limits.route_end_margin_m) {
                abort_run("aborted", "route_too_short", RecoverMode::Normal, true);
                return;
            }
        }
        run_.trim_buf.push_back({now_, {cmd.steer, cmd.throttle}});
        while (!run_.trim_buf.empty() && now_ - run_.trim_buf.front().first > C.trim_window_s) run_.trim_buf.pop_front();
        const bool ok = std::abs(v.vx - target) <= C.prep_speed_tolerance_mps && std::abs(pr.cte) <= C.prep_max_cte_m &&
                        head_err <= C.prep_max_heading_error_deg * kDegToRad;
        if (ok) {
            if (run_.ok_since < 0.0) run_.ok_since = now_;
            if (since(run_.ok_since) >= C.prep_settle_s) {
                double ss = 0.0, st = 0.0;
                for (const auto& e : run_.trim_buf) {
                    ss += e.second.first;
                    st += e.second.second;
                }
                const double n = static_cast<double>(std::max<size_t>(1, run_.trim_buf.size()));
                run_.trim_steer = ss / n;
                run_.trim_throttle = st / n;
                send(cmd);
                start_excite();
                return;
            }
        } else {
            run_.ok_since = -1.0;
        }
    } else {  // Stop: standstill start
        cmd.throttle = 0.0;
        if (v.speed() > plan_.limits.standstill_speed_mps) {
            double thr = 0.0, brk = 0.0;
            tracker_.speed(0.0, v.vx, dt_, &thr, &brk);
            cmd.brake = std::max(brk, C.standstill_brake);
            run_.ok_since = -1.0;
        } else {
            cmd.brake = C.standstill_brake;
            if (run_.ok_since < 0.0) run_.ok_since = now_;
            if (since(run_.ok_since) >= plan_.limits.settle_hold_s) {
                run_.trim_steer = fb;
                run_.trim_throttle = 0.0;
                send(cmd);
                start_excite();
                return;
            }
        }
    }
    if (since(run_.psub_t0) > plan_.limits.timeouts.prep_s) {
        abort_run("aborted", "timeout_prep", RecoverMode::Normal, true);
        return;
    }
    send(cmd);
}

// ------------------------------- EXCITE -------------------------------

void ExperimentEngine::start_excite() {
    enter(Phase::Excite);
    run_.excite_t0 = now_;
    run_.start_speed = s().vx;
    run_.max_speed = run_.max_yaw_rate = run_.max_sideslip = run_.max_cte = run_.sum_abs_cte = 0.0;
    run_.excite_samples = 0;
    run_.frame_excite_start = in_.frame_index;
    run_.ros_excite_start_ns = in_.ros_time_ns;
    run_.excite = {{"trim_steer", run_.trim_steer},
                   {"trim_throttle", run_.trim_throttle},
                   {"start_speed_mps", run_.start_speed},
                   {"frame_index_start", in_.frame_index},
                   {"stamp_start_ns", in_.ros_time_ns},
                   {"t_start_s", now_ - run_.t_start}};
    emit("excite_start", "", "", run_.excite);
}

void ExperimentEngine::tick_excite() {
    if (stop_requested_ || !pending_operator_pause_.empty()) {
        abort_run("interrupted", stop_requested_ ? "stopped" : "operator_pause", RecoverMode::Normal, true);
        return;
    }
    if (!check_stream_health()) return;
    const auto& v = s();
    RouteProjection pr{};
    const double fb = tracker_.steer(*run_.route, v, &pr);
    if (!check_motion_limits(true, true, &pr)) return;

    const double t = now_ - run_.excite_t0;
    ExciteInput ei{};
    ei.t = t;
    ei.dt = dt_;
    ei.s = v;
    ei.fb_steer = fb;
    ei.trim_steer = run_.trim_steer;
    ei.trim_throttle = run_.trim_throttle;
    ei.start_speed = run_.start_speed;
    const double vref = run_.man->speed_ref(t);
    if (std::isfinite(vref)) tracker_.speed(vref, v.vx, dt_, &ei.hold_throttle, &ei.hold_brake);
    const ExciteOutput out = run_.man->step(ei);
    DriveOutput cmd = out.cmd;
    if (cmd.gear == kGearAuto) cmd.gear = auto_gear();

    run_.max_speed = std::max(run_.max_speed, v.speed());
    run_.max_yaw_rate = std::max(run_.max_yaw_rate, std::abs(v.yaw_rate));
    run_.max_sideslip = std::max(run_.max_sideslip, std::abs(v.sideslip(plan_.limits.sideslip_min_speed_mps)));
    run_.max_cte = std::max(run_.max_cte, std::abs(pr.cte));
    run_.sum_abs_cte += std::abs(pr.cte);
    run_.excite_samples += 1;

    bool done = out.done;
    std::string end = out.end_reason;
    if (!done && !run_.route->closed()) {
        const double stop_d = v.vx * v.vx / (2.0 * plan_.limits.route_end_decel_mps2);
        if (pr.remaining - stop_d < plan_.limits.route_end_margin_m) {
            done = true;
            end = "route_end";
            run_.truncated = true;
        }
    }
    if (!done && t >= run_.man->max_duration()) {
        done = true;
        end = "max_duration";
        run_.truncated = true;
    }
    if (!done && t >= plan_.limits.timeouts.excite_s) {
        abort_run("aborted", "timeout_excite", RecoverMode::Normal, true);
        return;
    }
    if (done) {
        run_.end_reason = end;
        run_.excite["duration_s"] = t;
        run_.excite["end_reason"] = end;
        run_.excite["truncated"] = run_.truncated;
        run_.excite["end_speed_mps"] = v.vx;
        run_.excite["max_speed_mps"] = run_.max_speed;
        run_.excite["max_abs_yaw_rate_radps"] = run_.max_yaw_rate;
        run_.excite["max_abs_sideslip_deg"] = run_.max_sideslip * kRadToDeg;
        run_.excite["max_abs_cte_m"] = run_.max_cte;
        run_.excite["mean_abs_cte_m"] = run_.sum_abs_cte / static_cast<double>(std::max<uint64_t>(1, run_.excite_samples));
        run_.excite["samples"] = run_.excite_samples;
        run_.excite["frame_index_end"] = in_.frame_index;
        run_.excite["stamp_end_ns"] = in_.ros_time_ns;
        run_.status = "ok";
        emit("excite_end", "ok", end, run_.excite);
        send(cmd);
        start_recover(RecoverMode::Normal);
        return;
    }
    send(cmd);
}

// ------------------------------- RECOVER / DISARM -------------------------------

void ExperimentEngine::start_recover(RecoverMode mode) {
    enter(Phase::Recover);
    run_.rmode = mode;
    run_.recover_still_since = -1.0;
    tracker_.reset_speed_integrator();
}

void ExperimentEngine::tick_recover() {
    const auto& d = in_.drive;
    if (!fresh()) {
        abort_run("interrupted", "stale_state", RecoverMode::Normal, false);
        return;
    }
    if (d.valid && d.age_s < 1.0 && d.epoch == run_.epoch && !d.armed) {
        run_.disarm_reason = d.disarm_reason;
        const std::string rname = disarm_reason_name(d.disarm_reason);
        disarm_reasons_[rname] += 1;
        if (ac_ipc::is_human_takeover(d.disarm_reason)) {
            run_.after = "pause";
            run_.after_reason = "takeover:" + rname;
            if (run_.status.empty() || run_.status == "aborted") run_.status = "takeover";
        }
        run_.excite["post_issue"] = "disarmed during recover: " + rname;
        start_disarm();
        return;
    }
    const auto& v = s();
    const auto& C = plan_.controller;
    DriveOutput cmd{};
    cmd.throttle = 0.0;
    cmd.gear = -2;
    switch (run_.rmode) {
        case RecoverMode::Spin:
            cmd.steer = 0.0;
            cmd.brake = C.spin_recover_brake;
            break;
        case RecoverMode::Out:
            cmd.steer = 0.0;
            cmd.brake = C.recover_brake;
            break;
        case RecoverMode::Normal: {
            RouteProjection pr{};
            const double fb = tracker_.steer(*run_.route, v, &pr);
            const bool track = v.vx > C.recover_track_min_speed_mps && std::abs(pr.cte) < 3.0 &&
                               std::abs(wrap_pi(pr.heading - v.yaw)) < 45.0 * kDegToRad;
            cmd.steer = track ? fb : 0.0;
            cmd.brake = C.recover_brake;
            break;
        }
    }
    if (v.speed() < plan_.limits.standstill_speed_mps) {
        if (run_.recover_still_since < 0.0) run_.recover_still_since = now_;
        if (since(run_.recover_still_since) >= kRecoverStillS) {
            send(cmd);
            start_disarm();
            return;
        }
    } else {
        run_.recover_still_since = -1.0;
    }
    if (since(phase_t0_) > plan_.limits.timeouts.recover_s) {
        run_.recover_timeout = true;
        start_disarm();
        return;
    }
    send(cmd);
}

void ExperimentEngine::start_disarm() {
    enter(Phase::Disarm);
    run_.disarm_token = ++token_seq_;
    run_.disarm_requested = true;
    io_.request_disarm(run_.disarm_token);
}

void ExperimentEngine::tick_disarm() {
    const auto& d = in_.drive;
    const bool released = !d.valid || d.epoch != run_.epoch || !d.armed;
    if (released && since(phase_t0_) >= 0.05) {
        finish_run();
        return;
    }
    if (since(phase_t0_) > plan_.limits.timeouts.disarm_s) {
        run_.excite["post_issue"] = "disarm not confirmed by the bridge";
        io_.log(1, "disarm not confirmed within timeouts_s.disarm (the bridge lease will release the car)");
        finish_run();
    }
}

// ------------------------------- PAUSED / WAIT_UNPAUSE -------------------------------

void ExperimentEngine::tick_paused() {
    if (stop_requested_) {
        done_reason_ = "stopped";
        enter(Phase::Done);
        emit("plan_done", "stopped");
        return;
    }
    if (resume_requested_) {
        do_resume();
        return;
    }
    if (auto_resume_at_ > 0.0 && now_ >= auto_resume_at_) {
        emit("auto_resume", "", pause_reason_);
        do_resume();
    }
}

void ExperimentEngine::tick_wait_unpause() {
    if (stop_requested_) {
        done_reason_ = "stopped";
        enter(Phase::Done);
        emit("plan_done", "stopped");
        return;
    }
    if (!pending_operator_pause_.empty()) {
        const std::string r = pending_operator_pause_;
        pending_operator_pause_.clear();
        enter_pause(r, -1.0);
        return;
    }
    if (fresh_since_ >= 0.0 && since(fresh_since_) >= kFreshHoldS) {
        emit("unpaused");
        begin_next_run();
    }
}

// ------------------------------- Status -------------------------------

nlohmann::json ExperimentEngine::status() const {
    nlohmann::json j;
    j["session"] = session_;
    j["plan"] = plan_.name;
    j["phase"] = phase_name(phase_);
    j["paused"] = phase_ == Phase::Paused;
    j["pause_reason"] = pause_reason_;
    j["pending_pause"] = pending_operator_pause_;
    j["auto_resume_in_s"] = (phase_ == Phase::Paused && auto_resume_at_ > 0.0) ? auto_resume_at_ - now_ : -1.0;
    j["done"] = phase_ == Phase::Done;
    j["done_reason"] = done_reason_;
    j["stop_requested"] = stop_requested_;
    j["pass"] = pass_;
    j["plan_repeats"] = plan_.plan_repeats;
    j["runs_per_pass"] = runs_.size();
    size_t finished_this_pass = 0;
    for (const auto& k : finished_) {
        if (k.first == pass_) ++finished_this_pass;
    }
    j["finished_in_pass"] = finished_this_pass;
    j["last_event"] = last_event_;
    j["safe_area_validated_in_game"] = plan_.safe_area_validated_in_game;
    if (run_.active) {
        j["run"] = {{"run_id", run_.run_id},
                    {"maneuver", run_.spec.maneuver},
                    {"type", run_.spec.type},
                    {"slot", run_.spec.slot},
                    {"variant", run_.spec.variant},
                    {"repetition", run_.spec.repetition},
                    {"attempt", run_.attempt},
                    {"reset_method", run_.reset_method},
                    {"epoch", run_.epoch}};
    }
    j["totals"] = totals_;
    j["per_maneuver"] = per_maneuver_;
    nlohmann::json methods = nlohmann::json::object();
    for (const auto& [name, ms] : methods_) {
        methods[name] = {{"attempts", ms.attempts},
                         {"ok", ms.ok},
                         {"failed", ms.failed},
                         {"not_available", ms.not_available},
                         {"consecutive_failures", ms.consecutive_failures},
                         {"disabled", ms.disabled},
                         {"disabled_reason", ms.disabled_reason}};
    }
    j["reset_methods"] = methods;
    j["disarm_reasons"] = disarm_reasons_;
    j["abort_reasons"] = abort_reasons_;
    j["capabilities"] = {{"known", caps_.known},
                         {"present", caps_.present},
                         {"mask", caps_.mask},
                         {"physics_allowed", caps_.physics_allowed},
                         {"reset_allowed", caps_.reset_allowed}};
    j["centerline_points"] = centerline_.size();
    return j;
}

// =============================================================================================
// SessionLog
// =============================================================================================

bool SessionLog::open(const std::filesystem::path& dir, std::string* err) {
    try {
        std::filesystem::create_directories(dir);
    } catch (const std::exception& e) {
        if (err) *err = std::string("cannot create session dir: ") + e.what();
        return false;
    }
    dir_ = dir;
    runs_.open(dir / "runs.jsonl", std::ios::app | std::ios::binary);
    events_.open(dir / "events.jsonl", std::ios::app | std::ios::binary);
    if (!runs_.is_open() || !events_.is_open()) {
        if (err) *err = "cannot open runs.jsonl/events.jsonl in " + dir.string();
        return false;
    }
    return true;
}

void SessionLog::append_run(const nlohmann::json& j) {
    if (!runs_.is_open()) return;
    runs_ << j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
    runs_.flush();
}

void SessionLog::append_event(const nlohmann::json& j) {
    if (!events_.is_open()) return;
    events_ << j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
    events_.flush();
}

void SessionLog::write_status(const nlohmann::json& j) {
    if (dir_.empty()) return;
    const auto tmp = dir_ / "status.json.tmp";
    try {
        {
            std::ofstream out(tmp, std::ios::trunc | std::ios::binary);
            if (!out.is_open()) return;
            out << j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
        }
        std::error_code ec;
        std::filesystem::rename(tmp, dir_ / "status.json", ec);  // replaces; a reader holding it open -> retry next time
    } catch (...) {
    }
}

std::vector<nlohmann::json> SessionLog::read_jsonl(const std::filesystem::path& file) {
    std::vector<nlohmann::json> out;
    std::ifstream in(file, std::ios::binary);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        try {
            out.push_back(nlohmann::json::parse(line));
        } catch (...) {
        }
    }
    return out;
}

}  // namespace ac_exp
