// End-to-end test: mock_ac + ac_relay + experiment_runner with the tiny 2-maneuver plan.
// Runs on ROS_DOMAIN_ID=73 and AC_AUTONOMY_SHM_NAMESPACE=e2e73 (set by CMake), so it never touches a
// running Assetto Corsa: the in-game CSP app only uses the plain shared-memory names.
//
//  1. Nominal: both runs complete with teleport resets, runs.jsonl / status.json are written.
//  2. Teleport missing in "CSP" (mock --simcmd-missing teleport): fallback to reset_to_track + transfer.
//  3. Human takeover (mock --takeover-at-s): the plan pauses, no reset is attempted while paused.

#include <gtest/gtest.h>

#include <ac_msgs/msg/experiment_event.hpp>
#include <ac_msgs/msg/sim_command_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

const std::filesystem::path kRoot = AC_LAB_ROOT;

struct ChildProc {
    PROCESS_INFORMATION pi{};
    bool running = false;

    bool start(const std::string& cmdline, const std::string& cwd) {
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        std::string mutable_cmd = cmdline;
        if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, cwd.c_str(),
                            &si, &pi)) {
            return false;
        }
        running = true;
        return true;
    }
    bool exited(DWORD* code = nullptr) const {
        if (!running) return true;
        if (WaitForSingleObject(pi.hProcess, 0) != WAIT_OBJECT_0) return false;
        if (code) GetExitCodeProcess(pi.hProcess, code);
        return true;
    }
    ~ChildProc() {
        if (running) {
            TerminateProcess(pi.hProcess, 0);
            WaitForSingleObject(pi.hProcess, 2000);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
    }
};

std::vector<nlohmann::json> read_jsonl(const std::filesystem::path& p) {
    std::vector<nlohmann::json> out;
    std::ifstream in(p);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            out.push_back(nlohmann::json::parse(line));
        } catch (...) {
        }
    }
    return out;
}

nlohmann::json read_json(const std::filesystem::path& p) {
    std::ifstream in(p);
    try {
        return nlohmann::json::parse(in);
    } catch (...) {
        return nlohmann::json::object();
    }
}

struct Stack {
    ChildProc mock, relay, runner;
    std::filesystem::path out_dir;
    std::filesystem::path session_dir;

    bool start(const std::string& mock_args, const std::string& session) {
        const auto lib = kRoot / "ros2" / "install" / "lib";
        const auto mock_exe = lib / "ac_relay" / "mock_ac.exe";
        const auto relay_exe = lib / "ac_relay" / "ac_relay.exe";
        const auto runner_exe = lib / "ac_experiments" / "experiment_runner.exe";
        if (!std::filesystem::exists(mock_exe) || !std::filesystem::exists(relay_exe) || !std::filesystem::exists(runner_exe)) {
            ADD_FAILURE() << "missing executables under " << lib;
            return false;
        }
        out_dir = std::filesystem::temp_directory_path() / ("ac_exp_e2e_" + std::to_string(GetCurrentProcessId()));
        session_dir = out_dir / session;
        std::error_code ec;
        std::filesystem::remove_all(session_dir, ec);
        const auto plan = kRoot / "ros2" / "src" / "ac_experiments" / "test" / "e2e_tiny_plan.json";
        if (!mock.start("\"" + mock_exe.string() + "\" --track FSK-2026-Skidpad --car m17c --tracks-dir \"" +
                            (kRoot / "tracks").string() + "\" --hz 100 " + mock_args,
                        kRoot.string())) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (mock.exited()) {
            ADD_FAILURE() << "mock_ac exited immediately (another producer on the e2e shared-memory names?)";
            return false;
        }
        if (!relay.start("\"" + relay_exe.string() + "\" --config \"" +
                             (kRoot / "bridge" / "config" / "bridge.local.json").string() + "\"",
                         kRoot.string())) {
            return false;
        }
        return runner.start("\"" + runner_exe.string() + "\" --ros-args -p plan:=\"" + plan.string() +
                                "\" -p session:=" + session + " -p output_root:=\"" + out_dir.string() +
                                "\" -p allow_unvalidated_safe_area:=true",
                            kRoot.string());
    }
};

struct Observer {
    rclcpp::Node::SharedPtr node;
    std::vector<ac_msgs::msg::ExperimentEvent> events;
    std::vector<ac_msgs::msg::SimCommandResult> results;
    rclcpp::Subscription<ac_msgs::msg::ExperimentEvent>::SharedPtr sub_ev;
    rclcpp::Subscription<ac_msgs::msg::SimCommandResult>::SharedPtr sub_res;

    explicit Observer(const std::string& name) {
        node = std::make_shared<rclcpp::Node>(name);
        sub_ev = node->create_subscription<ac_msgs::msg::ExperimentEvent>(
            "/ac/experiment/event", rclcpp::QoS(200).reliable(),
            [this](const ac_msgs::msg::ExperimentEvent::SharedPtr m) { events.push_back(*m); });
        sub_res = node->create_subscription<ac_msgs::msg::SimCommandResult>(
            "/ac/sim/command_result", rclcpp::QoS(20).reliable(),
            [this](const ac_msgs::msg::SimCommandResult::SharedPtr m) { results.push_back(*m); });
    }
    void spin_until(double timeout_s, const std::function<bool()>& done) {
        const auto t0 = std::chrono::steady_clock::now();
        while (rclcpp::ok() && !done()) {
            rclcpp::spin_some(node);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) break;
        }
    }
    int count(const std::string& event) const {
        int n = 0;
        for (const auto& e : events) n += e.event == event ? 1 : 0;
        return n;
    }
};

class RunnerE2E : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        int argc = 0;
        rclcpp::init(argc, nullptr);
    }
    static void TearDownTestSuite() { rclcpp::shutdown(); }
};

}  // namespace

TEST_F(RunnerE2E, NominalTwoManeuversWithTeleportResets) {
    if (!std::filesystem::exists(kRoot / "tracks" / "FSK-2026-Skidpad.json")) {
        GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed (see tracks/README.md)";
    }
    Stack stack;
    ASSERT_TRUE(stack.start("", "nominal"));
    Observer obs("e2e_runner_observer_nominal");
    DWORD code = 99;
    obs.spin_until(150.0, [&] { return stack.runner.exited(&code); });
    ASSERT_TRUE(stack.runner.exited(&code)) << "runner did not finish the tiny plan in time";
    EXPECT_EQ(code, 0u);

    const auto runs = read_jsonl(stack.session_dir / "runs.jsonl");
    ASSERT_EQ(runs.size(), 2u) << "runs.jsonl in " << stack.session_dir;
    for (const auto& r : runs) {
        EXPECT_EQ(r.value("status", ""), "ok") << r.dump();
        EXPECT_EQ(r["reset"].value("method", ""), "teleport") << r.dump();
        EXPECT_TRUE(r["reset"].value("at_start_pose", false));
        EXPECT_GT(r["excite"].value("duration_s", 0.0), 1.0);
    }
    EXPECT_EQ(runs[0].value("maneuver", ""), "step_right");
    EXPECT_EQ(runs[1].value("maneuver", ""), "chirp_left");
    const auto status = read_json(stack.session_dir / "status.json");
    EXPECT_TRUE(status.value("done", false));
    EXPECT_EQ(status["reset_methods"]["teleport"].value("ok", 0), 2);
    EXPECT_TRUE(std::filesystem::exists(stack.session_dir / "events.jsonl"));
    EXPECT_TRUE(std::filesystem::exists(stack.session_dir / "plan.json"));

    int teleport_ok = 0;
    for (const auto& r : obs.results) teleport_ok += (r.command == 1 && r.result == 1) ? 1 : 0;
    EXPECT_GE(teleport_ok, 2);
    EXPECT_GE(obs.count("excite_start"), 2);
    EXPECT_GE(obs.count("run_end"), 2);
}

TEST_F(RunnerE2E, TeleportMissingFallsBackToResetToTrack) {
    if (!std::filesystem::exists(kRoot / "tracks" / "FSK-2026-Skidpad.json")) {
        GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed (see tracks/README.md)";
    }
    Stack stack;
    ASSERT_TRUE(stack.start("--simcmd-missing teleport", "fallback"));
    Observer obs("e2e_runner_observer_fallback");
    DWORD code = 99;
    obs.spin_until(200.0, [&] { return stack.runner.exited(&code); });
    ASSERT_TRUE(stack.runner.exited(&code)) << "runner did not finish the tiny plan in time";
    EXPECT_EQ(code, 0u);
    const auto runs = read_jsonl(stack.session_dir / "runs.jsonl");
    ASSERT_EQ(runs.size(), 2u);
    for (const auto& r : runs) {
        EXPECT_EQ(r.value("status", ""), "ok") << r.dump();
        EXPECT_EQ(r["reset"].value("method", ""), "reset_to_track") << r.dump();
    }
    const auto status = read_json(stack.session_dir / "status.json");
    // The capability probe reports setCarPosition missing: teleport is skipped without being tried.
    EXPECT_EQ(status["reset_methods"]["teleport"].value("ok", 0), 0);
    EXPECT_EQ(status["reset_methods"]["reset_to_track"].value("ok", 0), 2);
}

TEST_F(RunnerE2E, HumanTakeoverPausesPlanWithoutReset) {
    if (!std::filesystem::exists(kRoot / "tracks" / "FSK-2026-Skidpad.json")) {
        GTEST_SKIP() << "tracks/FSK-2026-Skidpad.json not installed (see tracks/README.md)";
    }
    Stack stack;
    // Relative to the first arm (not absolute sim time), so it always lands in the first run.
    ASSERT_TRUE(stack.start("--takeover-after-armed-s 3", "takeover"));
    Observer obs("e2e_runner_observer_takeover");
    obs.spin_until(90.0, [&] { return obs.count("paused") > 0; });
    ASSERT_GT(obs.count("paused"), 0) << "plan did not pause after the injected USER_BRAKE takeover";
    const size_t results_at_pause = obs.results.size();
    obs.spin_until(6.0, [] { return false; });  // stay paused: no further sim commands
    EXPECT_EQ(obs.results.size(), results_at_pause);

    const auto runs = read_jsonl(stack.session_dir / "runs.jsonl");
    ASSERT_EQ(runs.size(), 1u);
    // The injection time is wall-clock dependent: it can land during the excitation (run status
    // "takeover") or after it completed, during RECOVER (status "ok": the excitation data is valid,
    // and the takeover is noted as a post_issue). Either way the plan must pause.
    const std::string run_status = runs[0].value("status", "");
    if (run_status == "ok") {
        EXPECT_NE(runs[0]["excite"].value("post_issue", "").find("USER_BRAKE"), std::string::npos) << runs[0].dump();
    } else {
        EXPECT_EQ(run_status, "takeover") << runs[0].dump();
    }
    EXPECT_EQ(runs[0].value("disarm_reason", ""), "USER_BRAKE");
    const auto status = read_json(stack.session_dir / "status.json");
    EXPECT_TRUE(status.value("paused", false));
    EXPECT_EQ(status.value("pause_reason", ""), "takeover:USER_BRAKE");

    // Stop through the service; the runner exits cleanly.
    auto cli = obs.node->create_client<std_srvs::srv::Trigger>("/ac/experiment/stop");
    ASSERT_TRUE(cli->wait_for_service(std::chrono::seconds(5)));
    auto fut = cli->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    rclcpp::spin_until_future_complete(obs.node, fut, std::chrono::seconds(5));
    DWORD code = 99;
    obs.spin_until(15.0, [&] { return stack.runner.exited(&code); });
    EXPECT_TRUE(stack.runner.exited(&code));
    EXPECT_EQ(code, 0u);
}
