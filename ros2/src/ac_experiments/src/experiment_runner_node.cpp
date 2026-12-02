// experiment_runner: unattended system-identification runs driven by a JSON plan.
//
// Thin ROS 2 adapter around the rclcpp-free ac_exp::ExperimentEngine (bridge/core/experiment_engine.*):
//   inputs : /ac/ground_truth/ego/odom, /ac/vehicle/state, /ac/drive/state, /ac/sim/command_result,
//            /ac/sim/capabilities, /ac/sensors/config, /ac/ground_truth/track_centerline
//   outputs: /ac/drive/command, /ac/drive/control (arm/disarm), /ac/sim/command (resets),
//            /ac/experiment/event (run/phase markers), /ac/experiment/status (JSON), /ac/overlay/path
//   control: /ac/experiment/{pause,resume,stop} (std_srvs/Trigger)
//   files  : <output_root>/<session>/{runs.jsonl, events.jsonl, status.json, plan.json, session.json}
//
// Usage: experiment_runner --ros-args -p plan:=experiments/plans/fsk_skidpad_lateral.json
//          [-p session:=<name>] [-p output_root:=bridge/recordings/experiments]
//          [-p allow_unvalidated_safe_area:=false] [-p start_paused:=false] [-p exit_when_done:=true]

#include "ac_ipc_layout.hpp"
#include "experiment_engine.hpp"
#include "experiment_plan.hpp"
#include "maneuvers.hpp"
#include "sim_command_util.hpp"
#include "win_shm.hpp"

#include <ac_msgs/msg/drive_command.hpp>
#include <ac_msgs/msg/drive_state.hpp>
#include <ac_msgs/msg/experiment_event.hpp>
#include <ac_msgs/msg/sim_command_result.hpp>
#include <ac_msgs/msg/vehicle_state.hpp>
#include <ac_msgs/srv/drive_control.hpp>
#include <ac_msgs/srv/sim_command.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_signal_stop{false};
void on_signal(int) { g_signal_stop = true; }

double yaw_from_quat(double x, double y, double z, double w) {
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

double steady_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string default_session_name(const std::string& plan_name) {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm);
    return std::string(buf) + "_" + plan_name;
}

class ExperimentRunnerNode : public rclcpp::Node, public ac_exp::EngineIO {
public:
    ExperimentRunnerNode() : Node("experiment_runner") {
        const std::string plan_path = declare_parameter<std::string>("plan", "");
        std::string session = declare_parameter<std::string>("session", "");
        const std::string output_root = declare_parameter<std::string>("output_root", "bridge/recordings/experiments");
        const bool allow_unvalidated = declare_parameter<bool>("allow_unvalidated_safe_area", false);
        const bool start_paused = declare_parameter<bool>("start_paused", false);
        exit_when_done_ = declare_parameter<bool>("exit_when_done", true);
        owner_ = declare_parameter<std::string>("owner", "experiment_runner");

        // ---- plan ----
        if (plan_path.empty()) throw std::runtime_error("parameter 'plan' (path to experiments/plans/*.json) is required");
        ac_exp::Plan plan;
        std::vector<std::string> warnings;
        std::string err;
        if (!ac_exp::load_plan_file(plan_path, plan, &warnings, &err)) throw std::runtime_error(err);
        for (const auto& w : warnings) RCLCPP_WARN(get_logger(), "plan: %s", w.c_str());
        const auto geo = ac_exp::check_geometry(plan);
        for (const auto& g : geo) RCLCPP_WARN(get_logger(), "plan geometry: %s", g.c_str());
        const auto merr = ac_exp::validate_plan_maneuvers(plan);
        for (const auto& e : merr) RCLCPP_ERROR(get_logger(), "plan: %s", e.c_str());
        if (!merr.empty()) throw std::runtime_error("plan has invalid maneuvers (see above)");
        if (!plan.safe_area_validated_in_game) {
            if (!allow_unvalidated) {
                throw std::runtime_error(
                    "plan '" + plan.name + "' has safe_area_validated_in_game=false. Check the safe area in-game "
                    "(docs/02_unattended_experiments.md) and set it to true, or pass -p allow_unvalidated_safe_area:=true");
            }
            RCLCPP_WARN(get_logger(), "RUNNING WITH AN UNVALIDATED SAFE AREA (allow_unvalidated_safe_area:=true)");
        }
        plan_track_ = plan.track_id;
        plan_car_ = plan.car_id;
        vehicle_from_relay_ = plan.controller.vehicle_from_relay;
        const double hz = std::clamp(plan.controller.command_hz, 20.0, 200.0);

        // ---- session directory ----
        if (session.empty()) session = default_session_name(plan.name);
        session_ = session;
        plan_name_ = plan.name;
        const std::filesystem::path dir = std::filesystem::absolute(std::filesystem::path(output_root) / session);
        if (!log_.open(dir, &err)) throw std::runtime_error(err);
        const auto history = ac_exp::SessionLog::read_jsonl(dir / "runs.jsonl");
        {
            std::error_code ec;
            if (!std::filesystem::exists(dir / "plan.json")) std::filesystem::copy_file(plan_path, dir / "plan.json", ec);
            nlohmann::json meta = nlohmann::json::object();
            std::ifstream in(dir / "session.json");
            if (in.is_open()) {
                try {
                    meta = nlohmann::json::parse(in);
                } catch (...) {
                }
            }
            meta["session"] = session_;
            meta["plan"] = plan.name;
            meta["plan_path"] = std::filesystem::absolute(plan_path).string();
            meta["track_id"] = plan.track_id;
            meta["car_id"] = plan.car_id;
            meta["safe_area_validated_in_game"] = plan.safe_area_validated_in_game;
            if (!meta.contains("starts")) meta["starts"] = nlohmann::json::array();
            meta["starts"].push_back({{"wall_time", ac_exp::utc_iso8601_now()}, {"previous_runs", history.size()}});
            std::ofstream out(dir / "session.json", std::ios::trunc);
            out << meta.dump(2) << "\n";
        }

        engine_ = std::make_unique<ac_exp::ExperimentEngine>(std::move(plan), *this, session_);
        engine_->load_history(history);
        if (start_paused) engine_->pause("start_paused");

        // ---- ROS I/O ----
        auto qos_rel = rclcpp::QoS(10).reliable();
        auto qos_tl = rclcpp::QoS(1).reliable().transient_local();
        pub_cmd_ = create_publisher<ac_msgs::msg::DriveCommand>("/ac/drive/command", rclcpp::QoS(1).best_effort());
        pub_event_ = create_publisher<ac_msgs::msg::ExperimentEvent>("/ac/experiment/event", rclcpp::QoS(200).reliable());
        pub_status_ = create_publisher<std_msgs::msg::String>("/ac/experiment/status", qos_tl);
        pub_overlay_ = create_publisher<nav_msgs::msg::Path>("/ac/overlay/path", rclcpp::QoS(2).best_effort());
        cli_drive_ = create_client<ac_msgs::srv::DriveControl>("/ac/drive/control");
        cli_sim_ = create_client<ac_msgs::srv::SimCommand>("/ac/sim/command");

        sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
            "/ac/ground_truth/ego/odom", qos_rel, [this](const nav_msgs::msg::Odometry::SharedPtr m) {
                const auto& q = m->pose.pose.orientation;
                sample_.x = m->pose.pose.position.x;
                sample_.y = m->pose.pose.position.y;
                sample_.yaw = yaw_from_quat(q.x, q.y, q.z, q.w);
                sample_.vx = m->twist.twist.linear.x;
                sample_.vy = m->twist.twist.linear.y;
                sample_.yaw_rate = m->twist.twist.angular.z;
                sample_rx_ = steady_s();
                has_sample_ = true;
            });
        sub_vehicle_ = create_subscription<ac_msgs::msg::VehicleState>(
            "/ac/vehicle/state", qos_rel, [this](const ac_msgs::msg::VehicleState::SharedPtr m) {
                sample_.gear = m->gear;
                sample_.rpm = m->rpm;
                frame_index_ = m->frame_index;
                game_paused_ = m->paused;
                stamp_ns_ = static_cast<int64_t>(m->header.stamp.sec) * 1000000000LL + m->header.stamp.nanosec;
                last_stamp_ = m->header.stamp;
                check_track(m->track_id, m->car_id);
            });
        sub_drive_ = create_subscription<ac_msgs::msg::DriveState>(
            "/ac/drive/state", qos_rel, [this](const ac_msgs::msg::DriveState::SharedPtr m) {
                drive_.valid = true;
                drive_.armed = m->armed;
                drive_.epoch = m->epoch;
                drive_.disarm_reason = m->disarm_reason;
                drive_rx_ = steady_s();
            });
        sub_result_ = create_subscription<ac_msgs::msg::SimCommandResult>(
            "/ac/sim/command_result", rclcpp::QoS(20).reliable(),
            [this](const ac_msgs::msg::SimCommandResult::SharedPtr m) {
                ac_exp::SimCommandResultIn r{};
                r.command_id = m->command_id;
                r.command = m->command;
                r.result = m->result;
                r.result_name = m->result_name;
                r.api_used = m->api_used;
                r.message = m->message;
                r.pos_error_m = m->pos_error_m;
                r.yaw_error_deg = m->yaw_error_deg;
                r.elapsed_ms = m->elapsed_ms;
                r.frames_waited = m->frames_waited;
                engine_->on_sim_command_result(r);
            });
        sub_caps_ = create_subscription<std_msgs::msg::String>(
            "/ac/sim/capabilities", qos_tl, [this](const std_msgs::msg::String::SharedPtr m) {
                try {
                    engine_->on_capabilities(nlohmann::json::parse(m->data));
                } catch (...) {
                }
            });
        sub_cfg_ = create_subscription<std_msgs::msg::String>(
            "/ac/sensors/config", qos_tl, [this](const std_msgs::msg::String::SharedPtr m) { on_sensors_config(m->data); });
        sub_path_ = create_subscription<nav_msgs::msg::Path>(
            "/ac/ground_truth/track_centerline", qos_tl, [this](const nav_msgs::msg::Path::SharedPtr m) {
                std::vector<ac_exp::Vec2> pts;
                for (const auto& ps : m->poses) pts.push_back({ps.pose.position.x, ps.pose.position.y});
                if (pts.size() < 2) return;
                const bool closed = std::hypot(pts.front().x - pts.back().x, pts.front().y - pts.back().y) < 5.0;
                engine_->set_centerline(pts, closed);
                RCLCPP_INFO(get_logger(), "centerline: %zu points (closed=%s)", pts.size(), closed ? "true" : "false");
            });

        srv_pause_ = create_service<std_srvs::srv::Trigger>(
            "/ac/experiment/pause", [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                           std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
                engine_->pause("operator");
                res->success = true;
                res->message = "pause requested (the current run finishes safely first)";
            });
        srv_resume_ = create_service<std_srvs::srv::Trigger>(
            "/ac/experiment/resume", [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                            std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
                const bool paused = engine_->phase() == ac_exp::Phase::Paused;
                engine_->resume();
                res->success = paused;
                res->message = paused ? "resuming" : "not paused";
            });
        srv_stop_ = create_service<std_srvs::srv::Trigger>(
            "/ac/experiment/stop", [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                          std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
                engine_->stop();
                res->success = true;
                res->message = "stopping after a safe stop";
            });

        timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / hz), [this]() { on_tick(); });
        RCLCPP_INFO(get_logger(), "experiment_runner: plan '%s', session '%s' -> %s (%zu previous runs), %.0f Hz",
                    plan_name_.c_str(), session_.c_str(), dir.string().c_str(), history.size(), hz);
    }

    bool finished() const { return engine_ && engine_->done(); }
    bool exit_when_done() const { return exit_when_done_; }
    void request_stop() { engine_->stop(); }
    bool streaming() const { return engine_ && engine_->streaming(); }

    void write_final_status() {
        auto st = engine_->status();
        st["runner_alive"] = false;
        st["wall_time"] = ac_exp::utc_iso8601_now();
        log_.write_status(st);
        std_msgs::msg::String m;
        m.data = st.dump();
        pub_status_->publish(m);
    }

    // Best-effort disarm on shutdown (the bridge's 200 ms lease releases the car anyway).
    void emergency_disarm() {
        if (!cli_drive_->service_is_ready()) return;
        auto req = std::make_shared<ac_msgs::srv::DriveControl::Request>();
        req->owner = owner_;
        req->arm = false;
        cli_drive_->async_send_request(req);
    }

    // ---- EngineIO ----
    void request_sim_command(const ac_exp::SimCommandRequestOut& r) override {
        const uint64_t token = r.token;
        if (!cli_sim_->service_is_ready()) {
            defer([this, token] {
                engine_->on_sim_command_response(token, false, 0, "service /ac/sim/command not available (relay down?)");
            });
            return;
        }
        auto req = std::make_shared<ac_msgs::srv::SimCommand::Request>();
        req->command = static_cast<uint8_t>(r.command);
        req->x = r.x;
        req->y = r.y;
        req->yaw = r.yaw;
        req->pos_tolerance_m = static_cast<float>(r.pos_tolerance_m);
        req->yaw_tolerance_deg = static_cast<float>(r.yaw_tolerance_deg);
        req->verify_timeout_ms = r.verify_timeout_ms;
        req->fuel_mult = static_cast<float>(r.fuel_mult);
        cli_sim_->async_send_request(req, [this, token](rclcpp::Client<ac_msgs::srv::SimCommand>::SharedFuture f) {
            const auto res = f.get();
            engine_->on_sim_command_response(token, res && res->accepted, res ? res->command_id : 0,
                                             res ? res->message : std::string("no response"));
        });
    }

    void request_arm(uint64_t token) override { drive_control(token, true); }
    void request_disarm(uint64_t token) override { drive_control(token, false); }

    void send_drive(uint64_t epoch, const ac_exp::DriveOutput& c) override {
        ac_msgs::msg::DriveCommand cmd{};
        cmd.owner = owner_;
        cmd.epoch = epoch;
        cmd.sequence = ++cmd_seq_;
        cmd.sent_steady_ns = ac_win::now_qpc_ns();
        cmd.axes = static_cast<uint8_t>(ac_ipc::kAxisSteer | ac_ipc::kAxisPedals | ac_ipc::kAxisGear);
        cmd.steering = static_cast<float>(std::clamp(c.steer, -1.0, 1.0));
        cmd.throttle = static_cast<float>(std::clamp(c.throttle, 0.0, 1.0));
        cmd.brake = static_cast<float>(std::clamp(c.brake, 0.0, 1.0));
        cmd.clutch = static_cast<float>(std::clamp(c.clutch, 0.0, 1.0));
        cmd.requested_gear = static_cast<int8_t>(c.gear < -2 ? -2 : c.gear);
        pub_cmd_->publish(cmd);
    }

    void emit_event(const ac_exp::ExperimentEventOut& ev) override {
        ac_msgs::msg::ExperimentEvent m{};
        if (stamp_ns_ > 0) {
            m.header.stamp = last_stamp_;
        } else {
            m.header.stamp = now();
        }
        m.header.frame_id = "world";
        m.session = session_;
        m.plan = plan_name_;
        m.run_id = ev.run_id;
        m.plan_pass = static_cast<uint32_t>(std::max(0, ev.pass));
        m.slot = static_cast<int32_t>(ev.slot);
        m.maneuver = ev.maneuver;
        m.maneuver_type = ev.maneuver_type;
        m.variant = static_cast<uint32_t>(std::max(0, ev.variant));
        m.repetition = static_cast<uint32_t>(std::max(0, ev.repetition));
        m.attempt = static_cast<uint32_t>(std::max(0, ev.attempt));
        m.phase = ev.phase;
        m.event = ev.event;
        m.status = ev.status;
        m.reason = ev.reason;
        m.data_json = ev.data.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        pub_event_->publish(m);

        nlohmann::json j = {{"wall_time", ac_exp::utc_iso8601_now()},
                            {"stamp_ns", stamp_ns_},
                            {"frame_index", frame_index_},
                            {"run_id", ev.run_id},
                            {"pass", ev.pass},
                            {"slot", ev.slot},
                            {"maneuver", ev.maneuver},
                            {"phase", ev.phase},
                            {"event", ev.event},
                            {"status", ev.status},
                            {"reason", ev.reason},
                            {"data", ev.data}};
        log_.append_event(j);
        status_dirty_ = true;
    }

    void run_finished(const nlohmann::json& result) override { log_.append_run(result); }

    void log(int level, const std::string& msg) override {
        if (level >= 2) {
            RCLCPP_ERROR(get_logger(), "%s", msg.c_str());
        } else if (level == 1) {
            RCLCPP_WARN(get_logger(), "%s", msg.c_str());
        } else {
            RCLCPP_INFO(get_logger(), "%s", msg.c_str());
        }
    }

private:
    void defer(std::function<void()> f) { deferred_.push_back(std::move(f)); }

    void drive_control(uint64_t token, bool arm) {
        if (!cli_drive_->service_is_ready()) {
            defer([this, token, arm] {
                if (arm) {
                    engine_->on_arm_response(token, false, 0, "service /ac/drive/control not available (relay down?)");
                } else {
                    engine_->on_disarm_response(token, false, "service /ac/drive/control not available");
                }
            });
            return;
        }
        // Right after startup the relay's /ac/drive/command subscription may not have matched our
        // publisher yet (DDS discovery): arming then lets the bridge's lease expire before the first
        // command arrives. Hold the arm request (well inside the plan's arm timeout) until it matches.
        if (arm && pub_cmd_->get_subscription_count() == 0) {
            const double now = steady_s();
            if (arm_wait_token_ != token) {
                arm_wait_token_ = token;
                arm_wait_since_ = now;
            }
            if (now - arm_wait_since_ < kArmMatchWaitS) {
                defer([this, token] { drive_control(token, true); });
                return;
            }
            RCLCPP_WARN(get_logger(), "no subscriber on /ac/drive/command after %.1f s; arming anyway", kArmMatchWaitS);
        }
        auto req = std::make_shared<ac_msgs::srv::DriveControl::Request>();
        req->owner = owner_;
        req->arm = arm;
        req->axes = static_cast<uint8_t>(ac_ipc::kAxisSteer | ac_ipc::kAxisPedals | ac_ipc::kAxisGear);
        cli_drive_->async_send_request(req, [this, token, arm](rclcpp::Client<ac_msgs::srv::DriveControl>::SharedFuture f) {
            const auto res = f.get();
            if (arm) {
                if (res && res->accepted) cmd_seq_ = 0;
                engine_->on_arm_response(token, res && res->accepted, res ? res->epoch : 0,
                                         res ? res->message : std::string("no response"));
            } else {
                engine_->on_disarm_response(token, res && res->accepted, res ? res->message : std::string("no response"));
            }
        });
    }

    void on_sensors_config(const std::string& data) {
        if (!vehicle_from_relay_) return;
        try {
            const auto j = nlohmann::json::parse(data);
            if (!j.contains("vehicle")) return;
            const auto& v = j["vehicle"];
            ac_exp::VehicleParams vp{};
            vp.wheelbase_m = v.value("wheelbase_m", vp.wheelbase_m);
            vp.max_wheel_steer_rad = v.value("max_wheel_steer_deg", vp.max_wheel_steer_rad * ac_exp::kRadToDeg) * ac_exp::kDegToRad;
            vp.gear_count = v.value("gear_count", vp.gear_count);
            vp.auto_shift = v.value("auto_shift", vp.auto_shift);
            vp.shift_up_rpm = v.value("shift_up_rpm", vp.shift_up_rpm);
            vp.shift_down_rpm = v.value("shift_down_rpm", vp.shift_down_rpm);
            engine_->set_vehicle(vp);
            RCLCPP_INFO(get_logger(), "vehicle from relay: wheelbase %.3f m, max wheel steer %.1f deg, %d gears",
                        vp.wheelbase_m, vp.max_wheel_steer_rad * ac_exp::kRadToDeg, vp.gear_count);
        } catch (...) {
        }
    }

    void check_track(const std::string& track_id, const std::string& car_id) {
        if (track_checked_ || track_id.empty()) return;
        track_checked_ = true;
        if (!plan_track_.empty() && lower(track_id) != lower(plan_track_)) {
            RCLCPP_ERROR(get_logger(), "game track '%s' does not match the plan's track_id '%s': pausing the plan",
                         track_id.c_str(), plan_track_.c_str());
            engine_->pause("track_mismatch: game '" + track_id + "', plan '" + plan_track_ + "'");
        }
        if (!plan_car_.empty() && !car_id.empty() && lower(car_id) != lower(plan_car_)) {
            RCLCPP_WARN(get_logger(), "game car '%s' differs from the plan's car_id '%s'", car_id.c_str(), plan_car_.c_str());
        }
    }

    void on_tick() {
        auto pending = std::move(deferred_);
        deferred_.clear();
        for (auto& f : pending) f();

        const double t = steady_s();
        ac_exp::EngineTickInput in{};
        in.now = t;
        in.ros_time_ns = stamp_ns_;
        in.has_sample = has_sample_;
        in.sample = sample_;
        in.sample.t = sample_rx_;
        in.sample_age_s = has_sample_ ? t - sample_rx_ : std::numeric_limits<double>::infinity();
        in.frame_index = frame_index_;
        in.game_paused = game_paused_;
        in.drive = drive_;
        in.drive.age_s = drive_.valid ? t - drive_rx_ : std::numeric_limits<double>::infinity();

        const auto before = engine_->phase();
        engine_->tick(in);
        if (engine_->phase() != before) status_dirty_ = true;

        if (status_dirty_ || t - last_status_ >= 1.0) {
            status_dirty_ = false;
            last_status_ = t;
            auto st = engine_->status();
            st["runner_alive"] = true;
            st["wall_time"] = ac_exp::utc_iso8601_now();
            st["state_age_s"] = has_sample_ ? t - sample_rx_ : -1.0;
            st["frame_index"] = frame_index_;
            log_.write_status(st);
            std_msgs::msg::String m;
            m.data = st.dump();
            pub_status_->publish(m);
        }
        if (engine_->streaming() && t - last_overlay_ >= 0.2) {
            last_overlay_ = t;
            publish_overlay();
        }
    }

    void publish_overlay() {
        // Route ahead of the car for the in-game 3D overlay.
        const ac_exp::Route* route = engine_->current_route();
        if (!route) return;
        nav_msgs::msg::Path ov{};
        ov.header.stamp = now();
        ov.header.frame_id = "world";
        const double s0 = route->project({sample_.x, sample_.y}).s;
        for (int k = 0; k < 40; ++k) {
            const auto p = route->point_at(s0 + 0.75 * k);
            geometry_msgs::msg::PoseStamped ps{};
            ps.header = ov.header;
            ps.pose.position.x = p.x;
            ps.pose.position.y = p.y;
            ps.pose.orientation.w = 1.0;
            ov.poses.push_back(ps);
        }
        pub_overlay_->publish(ov);
    }

    std::unique_ptr<ac_exp::ExperimentEngine> engine_;
    ac_exp::SessionLog log_;
    std::string session_;
    std::string plan_name_;
    std::string plan_track_;
    std::string plan_car_;
    std::string owner_;
    bool exit_when_done_ = true;
    bool vehicle_from_relay_ = true;
    bool track_checked_ = false;

    ac_exp::VehicleSample sample_{};
    bool has_sample_ = false;
    double sample_rx_ = 0.0;
    uint64_t frame_index_ = 0;
    bool game_paused_ = false;
    int64_t stamp_ns_ = 0;
    builtin_interfaces::msg::Time last_stamp_{};
    ac_exp::DriveStatus drive_{};
    double drive_rx_ = 0.0;
    uint64_t cmd_seq_ = 0;
    std::vector<std::function<void()>> deferred_;
    static constexpr double kArmMatchWaitS = 2.0;  // < default timeouts_s.arm (3 s)
    uint64_t arm_wait_token_ = 0;
    double arm_wait_since_ = 0.0;
    bool status_dirty_ = true;
    double last_status_ = 0.0;
    double last_overlay_ = 0.0;

    rclcpp::Publisher<ac_msgs::msg::DriveCommand>::SharedPtr pub_cmd_;
    rclcpp::Publisher<ac_msgs::msg::ExperimentEvent>::SharedPtr pub_event_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_status_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_overlay_;
    rclcpp::Client<ac_msgs::srv::DriveControl>::SharedPtr cli_drive_;
    rclcpp::Client<ac_msgs::srv::SimCommand>::SharedPtr cli_sim_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
    rclcpp::Subscription<ac_msgs::msg::VehicleState>::SharedPtr sub_vehicle_;
    rclcpp::Subscription<ac_msgs::msg::DriveState>::SharedPtr sub_drive_;
    rclcpp::Subscription<ac_msgs::msg::SimCommandResult>::SharedPtr sub_result_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_caps_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_cfg_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr sub_path_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_pause_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_resume_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_stop_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
    // Own signal handling: Ctrl+C / Ctrl+Break / SIGTERM request a safe stop (recover + disarm) instead of
    // killing the node mid-maneuver. A second signal exits immediately (the bridge lease releases the car).
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, on_signal);
#endif
    int rc = 0;
    try {
        auto node = std::make_shared<ExperimentRunnerNode>();
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(node);
        bool stop_sent = false;
        double stop_t0 = 0.0;
        while (rclcpp::ok()) {
            exec.spin_some(std::chrono::milliseconds(20));
            if (node->finished() && node->exit_when_done()) break;
            if (g_signal_stop && !stop_sent) {
                stop_sent = true;
                stop_t0 = steady_s();
                g_signal_stop = false;
                RCLCPP_WARN(node->get_logger(), "signal received: safe stop (recover + disarm), signal again to exit now");
                node->request_stop();
            } else if (stop_sent && (g_signal_stop || steady_s() - stop_t0 > 30.0)) {
                RCLCPP_WARN(node->get_logger(), "exiting without a completed safe stop");
                node->emergency_disarm();
                exec.spin_some(std::chrono::milliseconds(200));
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        node->write_final_status();
        exec.spin_some(std::chrono::milliseconds(100));
    } catch (const std::exception& e) {
        RCLCPP_FATAL(rclcpp::get_logger("experiment_runner"), "%s", e.what());
        rc = 2;
    }
    rclcpp::shutdown();
    return rc;
}
