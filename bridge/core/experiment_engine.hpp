#pragma once
// Unattended experiment state machine (rclcpp-free, deterministic: time comes from the caller).
//
// Per run:  RESET -> ARM -> PREP -> EXCITE -> RECOVER -> DISARM -> result
//   RESET  : sim command (fallback chain from the plan, e.g. teleport -> reset_to_track -> restart_session),
//            wait for the in-game ack, settle at standstill, check the pose.
//   ARM    : DriveControl arm (new epoch), stream standstill-brake commands until the bridge reports armed.
//   PREP   : [TRANSFER along the track centerline if the reset did not leave the car on the route]
//            then hold the maneuver's speed on its route (or stop for standstill starts), capture trim.
//   EXCITE : Maneuver::step() with safety monitors (safe area, spin, overspeed, heading, route end).
//   RECOVER: brake to a standstill, wheels straight (route-tracking at speed in normal recoveries).
//   DISARM : DriveControl disarm, wait until the bridge reports disarmed, write the run result.
// A human takeover (USER_BRAKE / USER_STEER / PANIC_F11) pauses the whole plan: no recovery commands,
// no reset; only resume() continues. The ROS node (ac_experiments/experiment_runner) is a thin adapter
// around this class; tests drive it with a simulated vehicle.

#include "experiment_plan.hpp"
#include "maneuvers.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ac_exp {

const char* disarm_reason_name(uint32_t reason);

struct DriveStatus {
    bool valid = false;
    bool armed = false;
    uint64_t epoch = 0;
    uint32_t disarm_reason = 0;
    double age_s = std::numeric_limits<double>::infinity();
};

struct EngineTickInput {
    double now = 0.0;                 // monotonic seconds
    int64_t ros_time_ns = 0;          // header-stamp clock of the latest vehicle state (logs only, 0 if unknown)
    bool has_sample = false;
    VehicleSample sample{};
    double sample_age_s = std::numeric_limits<double>::infinity();
    uint64_t frame_index = 0;
    bool game_paused = false;
    DriveStatus drive{};
};

struct SimCommandRequestOut {
    uint64_t token = 0;
    uint32_t command = 0;  // ac_ipc::SimCommand
    double x = 0.0, y = 0.0, yaw = 0.0;
    double pos_tolerance_m = 0.0;
    double yaw_tolerance_deg = 0.0;
    uint32_t verify_timeout_ms = 0;
    double fuel_mult = 0.0;
};

struct SimCommandResultIn {
    uint64_t command_id = 0;
    uint32_t command = 0;
    uint32_t result = 0;  // ac_ipc::SimCommandResult or kSimResultTimeout (6)
    std::string result_name;
    std::string api_used;
    std::string message;
    double pos_error_m = std::numeric_limits<double>::quiet_NaN();
    double yaw_error_deg = std::numeric_limits<double>::quiet_NaN();
    double elapsed_ms = 0.0;
    uint32_t frames_waited = 0;
};

struct ExperimentEventOut {
    std::string run_id;
    int pass = 0;
    int64_t slot = -1;
    std::string maneuver;
    std::string maneuver_type;
    int variant = 0;
    int repetition = 0;
    int attempt = 0;
    std::string phase;
    std::string event;
    std::string status;
    std::string reason;
    nlohmann::json data = nlohmann::json::object();
};

class EngineIO {
public:
    virtual ~EngineIO() = default;
    // All requests are asynchronous: answer through the engine's on_*_response() later (never re-entrantly).
    virtual void request_sim_command(const SimCommandRequestOut& req) = 0;
    virtual void request_arm(uint64_t token) = 0;
    virtual void request_disarm(uint64_t token) = 0;
    virtual void send_drive(uint64_t epoch, const DriveOutput& cmd) = 0;
    virtual void emit_event(const ExperimentEventOut& ev) = 0;
    virtual void run_finished(const nlohmann::json& result) = 0;
    virtual void log(int level, const std::string& msg) = 0;  // 0 info, 1 warn, 2 error
};

enum class Phase { Init, WaitState, Reset, Arm, Prep, Excite, Recover, Disarm, Paused, WaitUnpause, Done };
const char* phase_name(Phase p);

class ExperimentEngine {
public:
    ExperimentEngine(Plan plan, EngineIO& io, std::string session);

    // Resume support: previous runs.jsonl lines of the same session.
    void load_history(const std::vector<nlohmann::json>& runs);
    void set_vehicle(const VehicleParams& vp);
    void set_centerline(std::vector<Vec2> pts, bool closed);
    void on_capabilities(const nlohmann::json& caps);

    void on_sim_command_response(uint64_t token, bool accepted, uint64_t command_id, const std::string& message);
    void on_sim_command_result(const SimCommandResultIn& r);
    void on_arm_response(uint64_t token, bool accepted, uint64_t epoch, const std::string& message);
    void on_disarm_response(uint64_t token, bool accepted, const std::string& message);

    void pause(const std::string& reason);  // operator pause (finishes the current run safely first)
    void resume();
    void stop();                            // finish safely, then Done

    void tick(const EngineTickInput& in);

    Phase phase() const { return phase_; }
    bool done() const { return phase_ == Phase::Done; }
    bool streaming() const;  // currently sending drive commands
    nlohmann::json status() const;
    const Plan& plan() const { return plan_; }
    const Route* current_route() const { return run_.active ? run_.route : nullptr; }

private:
    enum class ResetSub { Choose, AwaitAccept, AwaitResult, Settle, Backoff };
    enum class PrepSub { Transfer, Hold, Stop };
    enum class RecoverMode { Normal, Spin, Out };

    struct MethodStats {
        int attempts = 0;
        int ok = 0;
        int failed = 0;
        int not_available = 0;
        int consecutive_failures = 0;
        bool disabled = false;
        std::string disabled_reason;
    };

    struct RunCtx {
        bool active = false;
        RunSpec spec{};
        std::unique_ptr<Maneuver> man;
        const Route* route = nullptr;
        std::optional<Pose2> start_pose;
        std::string run_id;
        int attempt = 1;
        double t_start = 0.0;
        int64_t ros_start_ns = 0;
        uint64_t frame_start = 0;
        std::string wall_start;
        nlohmann::json phases = nlohmann::json::array();
        Phase phase_entered = Phase::Init;
        double phase_t0 = 0.0;

        std::string status;        // ok / aborted / interrupted / takeover / reset_failed
        std::string reason;        // abort/interruption reason
        std::string abort_phase;
        uint32_t disarm_reason = 0;
        std::string after;         // "", "pause", "wait_unpause", "done"
        std::string after_reason;  // pause reason

        // RESET
        ResetSub rsub = ResetSub::Choose;
        double rsub_t0 = 0.0;
        double round_t0 = 0.0;
        int round = 0;
        std::vector<std::string> chain;
        size_t method_idx = 0;
        std::string method;
        uint64_t token = 0;
        uint64_t command_id = 0;
        bool verified_by_bridge = false;
        double still_since = -1.0;
        nlohmann::json reset_attempts = nlohmann::json::array();
        nlohmann::json current_attempt = nlohmann::json::object();
        std::string reset_method;
        bool at_start_pose = false;

        // ARM
        uint64_t arm_token = 0;
        bool arm_accepted = false;
        bool armed_confirmed = false;
        uint64_t epoch = 0;

        // PREP
        PrepSub psub = PrepSub::Hold;
        double psub_t0 = 0.0;
        double ok_since = -1.0;
        double transfer_t0 = -1.0;
        double transfer_s = 0.0;
        std::deque<std::pair<double, std::pair<double, double>>> trim_buf;  // t, (steer, throttle)

        // EXCITE
        double excite_t0 = -1.0;
        double trim_steer = 0.0;
        double trim_throttle = 0.0;
        double start_speed = 0.0;
        bool truncated = false;
        std::string end_reason;
        nlohmann::json excite = nlohmann::json::object();
        double max_speed = 0.0, max_yaw_rate = 0.0, max_sideslip = 0.0, max_cte = 0.0, sum_abs_cte = 0.0;
        uint64_t excite_samples = 0;
        uint64_t frame_excite_start = 0, frame_excite_end = 0;
        int64_t ros_excite_start_ns = 0, ros_excite_end_ns = 0;

        // RECOVER / DISARM
        RecoverMode rmode = RecoverMode::Normal;
        double recover_still_since = -1.0;
        bool recover_timeout = false;
        uint64_t disarm_token = 0;
        bool disarm_requested = false;
        double spin_since = -1.0;
    };

    // scheduling
    void begin_next_run();
    void enter(Phase p);
    void finish_run();
    void enter_pause(const std::string& reason, double auto_resume_s);
    void do_resume();

    // phases
    void tick_wait_state();
    void tick_reset();
    void tick_arm();
    void tick_prep();
    void tick_excite();
    void tick_recover();
    void tick_disarm();
    void tick_paused();
    void tick_wait_unpause();

    // reset helpers
    void start_reset_round();
    void send_reset_command();
    void reset_attempt_done(const std::string& outcome, const std::string& detail, bool count_failure, bool disable);
    void reset_succeeded();
    void reset_round_failed(const std::string& why);
    bool method_available(const std::string& m, std::string* why) const;
    bool near_route_or_centerline() const;
    bool route_joinable(const VehicleSample& s) const;

    // run control
    void start_arm();
    void start_prep();
    void start_excite();
    void start_recover(RecoverMode mode);
    void start_disarm();
    void abort_run(const std::string& status, const std::string& reason, RecoverMode mode, bool recover);
    void handle_unexpected_disarm(uint32_t reason);
    bool check_stream_health();  // stale state / drive status; returns false if the run was aborted
    bool check_motion_limits(bool include_area, bool include_heading, const RouteProjection* proj);

    void send(const DriveOutput& cmd);
    void emit(const std::string& event, const std::string& status = "", const std::string& reason = "",
              nlohmann::json data = nlohmann::json::object());
    void mark_phase(const std::string& name);
    double since(double t0) const { return now_ - t0; }
    const VehicleSample& s() const { return in_.sample; }
    bool fresh() const { return in_.has_sample && in_.sample_age_s <= plan_.limits.stale_state_s; }
    int32_t auto_gear() const;

    Plan plan_;
    EngineIO& io_;
    std::string session_;
    RouteTracker tracker_;
    VehicleParams vp_{};
    std::vector<Vec2> centerline_;
    bool centerline_closed_ = false;
    mutable size_t cl_hint_ = 0;

    struct Caps {
        bool known = false;
        bool present = false;
        uint32_t mask = 0;
        int physics_allowed = -1;
        int reset_allowed = -1;
    } caps_;

    EngineTickInput in_{};
    double now_ = 0.0;
    double dt_ = 0.01;
    double last_tick_ = -1.0;
    uint64_t token_seq_ = 0;

    Phase phase_ = Phase::Init;
    double phase_t0_ = 0.0;
    double fresh_since_ = -1.0;

    // schedule
    int pass_ = 0;
    int cached_pass_ = -1;
    std::vector<RunSpec> runs_;
    std::set<std::pair<int, size_t>> finished_;
    std::map<std::pair<int, size_t>, int> attempts_;
    uint64_t run_seq_ = 0;
    int consecutive_bad_ = 0;

    // pause
    std::string pause_reason_;
    double pause_t0_ = 0.0;
    double auto_resume_at_ = -1.0;
    bool resume_requested_ = false;
    bool stop_requested_ = false;
    std::string pending_operator_pause_;

    RunCtx run_{};

    // statistics
    std::map<std::string, std::map<std::string, int>> per_maneuver_;
    std::map<std::string, int> totals_;
    std::map<std::string, MethodStats> methods_;
    std::map<std::string, int> disarm_reasons_;
    std::map<std::string, int> abort_reasons_;
    std::string last_event_;
    std::string done_reason_;
};

// runs.jsonl / events.jsonl / status.json in one session directory.
class SessionLog {
public:
    bool open(const std::filesystem::path& dir, std::string* err);
    const std::filesystem::path& dir() const { return dir_; }
    void append_run(const nlohmann::json& j);
    void append_event(const nlohmann::json& j);
    void write_status(const nlohmann::json& j);
    static std::vector<nlohmann::json> read_jsonl(const std::filesystem::path& file);

private:
    std::filesystem::path dir_;
    std::ofstream runs_;
    std::ofstream events_;
};

std::string utc_iso8601_now();

}  // namespace ac_exp
