// Standalone headless dynamic bicycle simulator speaking the exact Local\AC_Autonomy_* MMF protocol.
// Enables full offline testing of ac_relay, sensors (IMU/RTK GNSS/Wheel Odom/Cones), controllers and the
// unattended experiment runner without Steam/AC.
//
// Drive-by-wire mirrors the in-game Lua bridge: epochs, lease watchdog, host disarm, and latched
// takeover/sim-command disarms that only a new epoch clears. The sim-command channel
// (Local\AC_Autonomy_SimCmd) is executed like the Lua app does it: TELEPORT sets the pose,
// RESET_TO_TRACK snaps to the nearest centerline point, RESTART_SESSION / TELEPORT_TO_PITS go to the
// start pose. A request with the extension (Local\AC_Autonomy_SimCmdExt) gives the car a body velocity:
// TELEPORT after the reset, SET_VELOCITY where it is without touching the drive override; the lateral part
// decays (time constant 0.3 s, the mock has no tyres). Fault-injection flags let tests exercise the fallbacks the
// real game might need.

#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "producer_clock.hpp"
#include "sim_cmd_shm.hpp"
#include "sim_command_util.hpp"
#include "track_loader.hpp"
#include "win_shm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

namespace {
volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

struct Options {
    std::string track_id = "FSK-2026-Skidpad";
    std::string car_id = "m17c";
    std::filesystem::path tracks_dir = "tracks";
    double duration_s = 0.0;      // 0 = run until SIGINT
    double hz = 100.0;
    uint32_t missing_api = 0;     // kSimApi* bits reported as missing
    bool physics_not_allowed = false;
    bool reset_not_allowed = false;
    bool teleport_noop = false;   // calls "succeed" but the car does not move (-> NOT_VERIFIED)
    double takeover_at_s = -1.0;  // inject a USER_BRAKE takeover while armed after this sim time
    double takeover_after_armed_s = -1.0;  // inject it once the car has been armed this long (first arm)
    double freeze_after_s = -1.0; // stop publishing frames (simulated hang) after this wall time
    bool no_simcmd = false;       // behave like an old bridge without the sim-command channel
    bool no_simcmd_ext = false;   // behave like an app that predates the request extension (no velocity)
    bool force_shared = false;    // run even if another live producer owns the mappings
    // Emulate the in-game Lua clock: CSP blocks ffi.C, so the app has no QPC and its nowQpcNs() is
    // os.preciseClock() * 1e9, whose origin is the AC process start. qpc_ns / heartbeats are then written
    // in that clock and only stamps flagged as producer-clock can be aged (like the Lua app).
    bool lua_clock = false;
    uint64_t lua_clock_origin_ns = 0;  // host QPC ns of the emulated clock's origin (0 = mock start);
                                       // pass the same value to a restarted mock = a Lua script reload
    // Write frames at exactly --hz on absolute deadlines (high-resolution waitable timer + short spin),
    // like the game's FPS limiter. The default sleep_for(dt) rounds up to the 15.6 ms system tick, so
    // frames land on the same tick the relay's timer wakes on, which hides the relay's poll latency.
    bool precise_rate = false;
};

// Waits until the host QPC reaches deadline_ns: a high-resolution waitable timer for the bulk, then a
// short spin (sub-0.1 ms accuracy without changing the process timer resolution).
void wait_until_qpc(HANDLE hr_timer, uint64_t deadline_ns) {
    for (;;) {
        const uint64_t now = ac_win::now_qpc_ns();
        if (now >= deadline_ns) return;
        const uint64_t left = deadline_ns - now;
        if (left > 1500000ULL) {
            const uint64_t sleep_ns = left - 1000000ULL;
            if (hr_timer) {
                LARGE_INTEGER due{};
                due.QuadPart = -static_cast<LONGLONG>(sleep_ns / 100ULL);  // relative, 100 ns units
                if (SetWaitableTimer(hr_timer, &due, 0, nullptr, nullptr, FALSE)) {
                    WaitForSingleObject(hr_timer, INFINITE);
                    continue;
                }
            }
            Sleep(static_cast<DWORD>(sleep_ns / 1000000ULL));
        } else {
            YieldProcessor();
        }
    }
}

// PID of a live process currently publishing on the state mapping (0 = none / not alive / not ours).
// Returns the producer's PID if another live producer writes the State mapping, kLiveUnknownPid if
// one is live but did not report a PID, 0 if none. The in-game CSP Lua app cannot call Win32 through
// ffi.C, so it reports producer_pid = 0; liveness is then judged by its frame counter advancing.
constexpr uint32_t kLiveUnknownPid = 0xFFFFFFFFu;

uint32_t live_state_producer(const std::wstring& name) {
    HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, name.c_str());
    if (!h) return 0;
    const auto* st = static_cast<const ac_ipc::AcStateShm*>(MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof(ac_ipc::AcStateShm)));
    if (!st) {
        CloseHandle(h);
        return 0;
    }
    uint32_t result = 0;
    if (st->magic == ac_ipc::kMagicState) {
        const uint32_t pid = st->producer_pid;
        if (pid != 0 && pid != GetCurrentProcessId()) {
            if (HANDLE proc = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
                if (WaitForSingleObject(proc, 0) == WAIT_TIMEOUT) result = pid;
                CloseHandle(proc);
            }
        }
        if (result == 0 && pid != GetCurrentProcessId()) {
            // No usable PID: watch the seqlock counter for a moment (the game writes every frame).
            const volatile uint64_t* seq = &st->seq_begin;
            const uint64_t s0 = *seq;
            for (int i = 0; i < 25 && result == 0; ++i) {
                Sleep(20);
                if (*seq != s0) result = (pid != 0) ? pid : kLiveUnknownPid;
            }
        }
    }
    UnmapViewOfFile(st);
    CloseHandle(h);
    return result;
}

uint32_t parse_api_list(const std::string& list) {
    uint32_t mask = 0;
    std::stringstream ss(list);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item == "teleport") mask |= ac_ipc::kSimApiSetCarPosition;
        else if (item == "reset_to_track") mask |= ac_ipc::kSimApiResetCar;
        else if (item == "restart_session") mask |= ac_ipc::kSimApiTryToRestartSession;
        else if (item == "teleport_to_pits") mask |= ac_ipc::kSimApiTryToTeleportToPits;
    }
    return mask;
}

double wrap_pi(double a) {
    while (a > ac_core::kPi) a -= 2.0 * ac_core::kPi;
    while (a < -ac_core::kPi) a += 2.0 * ac_core::kPi;
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    Options opt{};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--track" && i + 1 < argc) opt.track_id = argv[++i];
        else if (a == "--car" && i + 1 < argc) opt.car_id = argv[++i];
        else if (a == "--tracks-dir" && i + 1 < argc) opt.tracks_dir = argv[++i];
        else if (a == "--duration" && i + 1 < argc) opt.duration_s = std::stod(argv[++i]);
        else if (a == "--hz" && i + 1 < argc) opt.hz = std::stod(argv[++i]);
        else if (a == "--simcmd-missing" && i + 1 < argc) opt.missing_api = parse_api_list(argv[++i]);
        else if (a == "--physics-not-allowed") opt.physics_not_allowed = true;
        else if (a == "--reset-not-allowed") opt.reset_not_allowed = true;
        else if (a == "--teleport-noop") opt.teleport_noop = true;
        else if (a == "--takeover-at-s" && i + 1 < argc) opt.takeover_at_s = std::stod(argv[++i]);
        else if (a == "--takeover-after-armed-s" && i + 1 < argc) opt.takeover_after_armed_s = std::stod(argv[++i]);
        else if (a == "--freeze-after-s" && i + 1 < argc) opt.freeze_after_s = std::stod(argv[++i]);
        else if (a == "--no-simcmd") opt.no_simcmd = true;
        else if (a == "--no-simcmd-ext") opt.no_simcmd_ext = true;
        else if (a == "--force-shared") opt.force_shared = true;
        else if (a == "--lua-clock") opt.lua_clock = true;
        else if (a == "--precise-rate") opt.precise_rate = true;
        else if (a == "--lua-clock-origin-ns" && i + 1 < argc) {
            opt.lua_clock = true;
            opt.lua_clock_origin_ns = std::stoull(argv[++i]);
        }
    }
    if (opt.lua_clock && opt.lua_clock_origin_ns == 0) opt.lua_clock_origin_ns = ac_win::now_qpc_ns();
    // The producer's own clock (what the Lua app's nowQpcNs() returns); the emulated Lua clock starts at 1 s.
    auto producer_now = [&]() -> uint64_t {
        const uint64_t host = ac_win::now_qpc_ns();
        if (!opt.lua_clock) return host;
        const int64_t t = static_cast<int64_t>(host - opt.lua_clock_origin_ns) + 1000000000LL;
        return t > 1 ? static_cast<uint64_t>(t) : 1;
    };
    const bool qpc_available = !opt.lua_clock;

    ac_core::TrackMap track{};
    std::string err;
    double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;
    bool has_track = false;
    if (ac_core::find_and_load_track_map(opt.tracks_dir, opt.track_id, track, &err) && track.centerline.size() >= 2) {
        has_track = true;
        x = track.centerline[0].pos_enu.x;
        y = track.centerline[0].pos_enu.y;
        z = track.centerline[0].pos_enu.z;
        yaw = std::atan2(
            track.centerline[1].pos_enu.y - track.centerline[0].pos_enu.y,
            track.centerline[1].pos_enu.x - track.centerline[0].pos_enu.x);
        std::cout << "[mock_ac] Loaded track " << track.name << " start=(" << x << ", " << y << ") yaw_deg="
                  << (yaw * ac_core::kRadToDeg) << "\n";
    } else {
        std::cerr << "[mock_ac] Warning: " << err << " - starting at origin\n";
    }
    const double start_x = x, start_y = y, start_z = z, start_yaw = yaw;

    // Never fight a live producer (the game, or another mock) on the same mappings: a mock + relay pair
    // on the game's names would let a test drive the user's in-game car.
    if (const auto other = live_state_producer(ac_win::shm_name(ac_ipc::kShmNameState)); other != 0 && !opt.force_shared) {
        std::cerr << "[mock_ac] Another producer ("
                  << (other == kLiveUnknownPid ? std::string("live, PID not reported") : "PID " + std::to_string(other))
                  << ") is publishing on these shared-memory names "
                  << "(Assetto Corsa or another mock). Set AC_AUTONOMY_SHM_NAMESPACE for an isolated run, "
                  << "or pass --force-shared.\n";
        return 3;
    }
    if (ac_win::shm_name(ac_ipc::kShmNameState) != ac_ipc::kShmNameState) {
        std::cout << "[mock_ac] Using isolated shared-memory namespace (AC_AUTONOMY_SHM_NAMESPACE)\n";
    }

    ac_win::SharedMemory<ac_ipc::AcStateShm> state_shm;
    ac_win::SharedMemory<ac_ipc::AcControlShm> control_shm;
    ac_win::SharedMemory<ac_ipc::AcSimCmdShm> simcmd_shm;
    if (!state_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameState).c_str(), &err) ||
        !control_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameControl).c_str(), &err)) {
        std::cerr << "[mock_ac] Shared memory error: " << err << "\n";
        return 1;
    }
    if (!opt.no_simcmd && !simcmd_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameSimCmd).c_str(), &err)) {
        std::cerr << "[mock_ac] Sim-command shared memory error: " << err << "\n";
        return 1;
    }
    ac_win::SharedMemory<ac_ipc::AcSimCmdExtShm> simcmd_ext_shm;
    if (!opt.no_simcmd && !opt.no_simcmd_ext &&
        !simcmd_ext_shm.open_or_create(ac_win::shm_name(ac_ipc::kShmNameSimCmdExt).c_str(), &err)) {
        std::cerr << "[mock_ac] Sim-command extension shared memory error: " << err << "\n";
        return 1;
    }

    const double dt = 1.0 / std::max(20.0, opt.hz);
    const double wheelbase = 1.55;
    const double half_track = 0.55;
    const double tyre_r = 0.22;
    const double max_wheel_steer = 24.0 * ac_core::kDegToRad;
    const double cg_fwd = wheelbase * 0.6;  // car.position (CG) ahead of base_link
    const double cg_up = 0.28;

    double v = 0.0;
    double v_lat = 0.0;  // lateral body velocity (+left) from a velocity command, decays
    int32_t gear = 1;
    uint64_t sim_us = 0;
    uint64_t frame_idx = 0;
    uint64_t state_seq = 0;
    const uint64_t session_id = ac_win::now_qpc_ns();
    const uint32_t pid = static_cast<uint32_t>(GetCurrentProcessId());
    const auto start_wall = std::chrono::steady_clock::now();

    // Drive-by-wire state (mirrors ac_autonomy_bridge.lua processDriveCommands)
    bool armed = false;
    uint64_t active_epoch = 0;
    uint64_t last_cmd_seq = 0;
    uint32_t disarm_reason = 0;
    uint64_t last_cmd_recv_ns = 0;
    std::optional<uint64_t> latched_epoch;
    uint32_t latched_reason = 0;
    bool takeover_injected = false;
    double armed_since_s = -1.0;  // sim time of the current arm, -1 while disarmed
    double cmd_steer_norm = 0.0, cmd_throttle = 0.0, cmd_brake = 0.0;

    auto release = [&](uint32_t reason) {
        armed = false;
        cmd_steer_norm = cmd_throttle = cmd_brake = 0.0;
        disarm_reason = reason;
    };
    auto host_epoch = [&]() -> uint64_t {
        const auto* ctl = control_shm.get();
        if (ctl && ctl->magic == ac_ipc::kMagicControl && ctl->epoch != 0) return ctl->epoch;
        return active_epoch;
    };
    auto latch = [&](uint32_t reason, uint64_t epoch) {
        release(reason);
        latched_epoch = epoch;
        latched_reason = reason;
    };

    // Sim-command state
    uint64_t ack_seq = 0;
    uint64_t received_id = 0;
    ac_ipc::AcSimCmdShm ack{};
    uint64_t last_ack_write_ns = 0;
    struct ActiveCmd {
        ac_ipc::AcSimCmdShm req{};
        int frames = 0;
        uint32_t api = 0;
        double vx = 0.0, vy = 0.0;  // velocity given with the teleport (ENU target advanced by it while verifying)
    };
    std::optional<ActiveCmd> active_cmd;
    if (auto* shm = simcmd_shm.get()) {
        ac_ipc::AcSimCmdShm prev{};
        if (ac_win::read_simcmd_ack(shm, prev)) {
            received_id = prev.received_command_id;
            ack = prev;
        }
        ack_seq = std::max(shm->ack_seq_begin, shm->ack_seq_end);
        if (ack_seq & 1u) ++ack_seq;
    }
    const uint32_t all_api = ac_ipc::kSimApiSetCarPosition | ac_ipc::kSimApiSetCarVelocity |
                             ac_ipc::kSimApiResetCarState | ac_ipc::kSimApiResetCar |
                             ac_ipc::kSimApiTryToRestartSession | ac_ipc::kSimApiTryToTeleportToPits |
                             ac_ipc::kSimApiIsCarResetAllowed | ac_ipc::kSimApiPhysicsAllowed |
                             ac_ipc::kSimApiOnCarJumped | ac_ipc::kSimApiOnSessionStart |
                             (simcmd_ext_shm.get() ? ac_ipc::kSimApiRequestExtension : 0u);

    auto finish_cmd = [&](const ac_ipc::AcSimCmdShm& req, uint32_t result, uint32_t api, int frames,
                          float pos_err, float yaw_err, const std::string& msg) {
        ack.acked_command_id = req.command_id;
        ack.acked_command = req.command;
        ack.result = result;
        ack.api_used_mask = api;
        ack.frames_waited = static_cast<uint32_t>(frames);
        const ac_core::Vec3 cg = ac_core::Vec3{x, y, z} + ac_core::Vec3{std::cos(yaw), std::sin(yaw), 0.0} * cg_fwd +
                                 ac_core::Vec3{0.0, 0.0, cg_up};
        const auto cg_ac = ac_core::enu_to_ac(cg);
        ack.final_pos_ac[0] = cg_ac.x;
        ack.final_pos_ac[1] = cg_ac.y;
        ack.final_pos_ac[2] = cg_ac.z;
        ack.pos_error_m = pos_err;
        ack.yaw_error_deg = yaw_err;
        ack.elapsed_ms = static_cast<float>(frames * dt * 1000.0);
        std::memset(ack.message, 0, sizeof(ack.message));
        std::strncpy(ack.message, msg.c_str(), sizeof(ack.message) - 1);
        std::cout << "[mock_ac] sim command " << req.command_id << " " << ac_core::sim_command_name(req.command)
                  << " -> " << ac_core::sim_result_name(result) << " " << msg << "\n";
    };
    auto set_pose = [&](double nx, double ny, double nyaw) {
        x = nx;
        y = ny;
        yaw = nyaw;
        v = 0.0;
        v_lat = 0.0;
        if (has_track) {
            double best = 1e18;
            for (const auto& cp : track.centerline) {
                const double d2 = (cp.pos_enu.x - nx) * (cp.pos_enu.x - nx) + (cp.pos_enu.y - ny) * (cp.pos_enu.y - ny);
                if (d2 < best) {
                    best = d2;
                    z = cp.pos_enu.z;  // "aligned on track surface"
                }
            }
        }
    };

    HANDLE hr_timer = nullptr;
    if (opt.precise_rate) {
#if defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
        hr_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
        if (!hr_timer) hr_timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    }
    const uint64_t dt_ns = static_cast<uint64_t>(dt * 1e9);
    uint64_t next_frame_ns = ac_win::now_qpc_ns() + dt_ns;

    while (!g_stop) {
        const double wall_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_wall).count();
        if (opt.duration_s > 0.0 && wall_elapsed >= opt.duration_s) break;
        if (opt.freeze_after_s >= 0.0 && wall_elapsed >= opt.freeze_after_s) {
            // Simulated hang: process alive, no new frames, no acks.
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        const uint64_t now_ns = ac_win::now_qpc_ns();
        const uint64_t pnow_ns = producer_now();
        const double sim_s = static_cast<double>(sim_us) * 1e-6;

        // ---- Sim commands (before drive processing, like the Lua app) ----
        if (auto* shm = simcmd_shm.get()) {
            bool dirty = (now_ns - last_ack_write_ns) > 500000000ULL;  // ~2 Hz probe refresh
            if (active_cmd) {
                ActiveCmd& ac = *active_cmd;
                ac.frames += 1;
                if (ac.frames >= 3) {  // verification window: a few frames like the Lua side
                    const auto& rq = ac.req;
                    const auto cmd = static_cast<ac_ipc::SimCommand>(rq.command);
                    if (cmd == ac_ipc::SimCommand::Teleport) {
                        const ac_core::Vec3 cg = ac_core::Vec3{x, y, z} +
                                                 ac_core::Vec3{std::cos(yaw), std::sin(yaw), 0.0} * cg_fwd;
                        const double ty0 = ac_core::yaw_from_ac_dir(rq.target_dir_ac);
                        const double t_cmd = ac.frames * dt;  // a moving car: the target advanced by its velocity
                        const auto tgt = ac_core::ac_to_enu(rq.target_pos_ac) +
                                         ac_core::Vec3{std::cos(ty0) * ac.vx - std::sin(ty0) * ac.vy,
                                                       std::sin(ty0) * ac.vx + std::cos(ty0) * ac.vy, 0.0} * t_cmd;
                        const double pe = std::hypot(cg.x - tgt.x, cg.y - tgt.y);
                        const double ye = std::abs(wrap_pi(yaw - ac_core::yaw_from_ac_dir(rq.target_dir_ac))) *
                                          ac_core::kRadToDeg;
                        const bool ok = pe <= rq.pos_tolerance_m && ye <= rq.yaw_tolerance_deg;
                        uint32_t res = static_cast<uint32_t>(ok ? ac_ipc::SimCommandResult::Ok
                                                                : ac_ipc::SimCommandResult::NotVerified);
                        std::string msg = ok ? "verified" : "target not reached";
                        if (!ok && opt.physics_not_allowed) {
                            res = static_cast<uint32_t>(ac_ipc::SimCommandResult::NotAvailable);
                            msg = "physics.allowed()=false; target not reached";
                        }
                        finish_cmd(rq, res, ac.api, ac.frames, static_cast<float>(pe), static_cast<float>(ye), msg);
                    } else {
                        finish_cmd(rq, static_cast<uint32_t>(ac_ipc::SimCommandResult::Ok), ac.api, ac.frames, 0.0f,
                                   0.0f, "onCarJumped");
                    }
                    active_cmd.reset();
                    dirty = true;
                }
            } else {
                ac_ipc::AcSimCmdShm rq{};
                if (ac_win::read_simcmd_request(shm, rq) && rq.command_id != 0 && rq.command_id != received_id &&
                    rq.command != static_cast<uint32_t>(ac_ipc::SimCommand::None)) {
                    received_id = rq.command_id;
                    dirty = true;
                    // Same rule as sim_commands.lua startCommand.
                    const bool own_clock = (rq.req_flags & ac_ipc::kSimReqFlagStampProducerClock) != 0;
                    const double age_ms = (rq.sent_qpc_ns > 0 && (own_clock || qpc_available))
                                              ? std::min(ac_core::stamp_age_ms(pnow_ns, rq.sent_qpc_ns), 1e9)
                                              : 0.0;
                    const auto cmd = static_cast<ac_ipc::SimCommand>(rq.command);
                    const uint32_t avail = all_api & ~opt.missing_api;
                    auto reject = [&](uint32_t res, uint32_t api, const std::string& msg) {
                        finish_cmd(rq, res, api, 0, 0.0f, 0.0f, msg);
                    };
                    // The request extension, like sim_commands.lua readExtension.
                    bool has_vel = false, ext_bad = false;
                    double evx = 0.0, evy = 0.0;
                    if (rq.req_flags & ac_ipc::kSimReqFlagExtension) {
                        ac_ipc::AcSimCmdExtShm ext{};
                        if (ac_win::read_simcmd_ext(simcmd_ext_shm.get(), rq.command_id, ext) &&
                            (ext.ext_flags & ac_ipc::kSimExtFlagVelocity)) {
                            has_vel = true;
                            evx = ext.velocity_base[0];
                            evy = ext.velocity_base[1];
                        } else {
                            ext_bad = true;
                        }
                    }
                    if (age_ms > 2000.0) {
                        reject(static_cast<uint32_t>(ac_ipc::SimCommandResult::Rejected), 0, "stale request");
                    } else if (ext_bad) {
                        reject(static_cast<uint32_t>(ac_ipc::SimCommandResult::Rejected), 0, "extension block missing");
                    } else if (cmd == ac_ipc::SimCommand::SetVelocity) {
                        // a kick while driving: the drive override is not touched; done at once
                        if (!has_vel) {
                            reject(static_cast<uint32_t>(ac_ipc::SimCommandResult::Rejected), 0,
                                   "SET_VELOCITY without a velocity");
                        } else {
                            v = std::max(0.0, evx);
                            v_lat = evy;
                            finish_cmd(rq, static_cast<uint32_t>(ac_ipc::SimCommandResult::Ok),
                                       ac_ipc::kSimApiSetCarVelocity, 1, 0.0f, 0.0f, "verified");
                        }
                    } else {
                        // Release the drive override and require a new epoch afterwards.
                        const uint64_t he = host_epoch();
                        if (latched_epoch && *latched_epoch == he) release(latched_reason);
                        else latch(static_cast<uint32_t>(ac_ipc::DisarmReason::SimCommand), he);

                        const auto na = static_cast<uint32_t>(ac_ipc::SimCommandResult::NotAvailable);
                        uint32_t api = 0;
                        bool started = false;
                        switch (cmd) {
                            case ac_ipc::SimCommand::Teleport:
                                if (!(avail & ac_ipc::kSimApiSetCarPosition)) {
                                    reject(na, 0, "physics.setCarPosition missing");
                                    break;
                                }
                                api = ac_ipc::kSimApiSetCarPosition | ac_ipc::kSimApiSetCarVelocity |
                                      ac_ipc::kSimApiResetCarState;
                                if (!opt.teleport_noop && !opt.physics_not_allowed) {
                                    const auto tgt = ac_core::ac_to_enu(rq.target_pos_ac);
                                    const double ty = ac_core::yaw_from_ac_dir(rq.target_dir_ac);
                                    set_pose(tgt.x - std::cos(ty) * cg_fwd, tgt.y - std::sin(ty) * cg_fwd, ty);
                                    if (has_vel) {
                                        v = std::max(0.0, evx);
                                        v_lat = evy;
                                    }
                                }
                                started = true;
                                break;
                            case ac_ipc::SimCommand::ResetToTrack:
                                if (!(avail & ac_ipc::kSimApiResetCar)) {
                                    reject(na, 0, "ac.resetCar missing");
                                    break;
                                }
                                api = ac_ipc::kSimApiIsCarResetAllowed;
                                if (opt.reset_not_allowed) {
                                    reject(na, api, "ac.isCarResetAllowed()=false");
                                    break;
                                }
                                api |= ac_ipc::kSimApiResetCar;
                                if (has_track) {
                                    size_t best_i = 0;
                                    double best = 1e18;
                                    for (size_t i = 0; i < track.centerline.size(); ++i) {
                                        const auto& p = track.centerline[i].pos_enu;
                                        const double d2 = (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y);
                                        if (d2 < best) {
                                            best = d2;
                                            best_i = i;
                                        }
                                    }
                                    const size_t j = std::min(best_i + 1, track.centerline.size() - 1);
                                    const size_t i0 = (j == best_i) ? best_i - 1 : best_i;
                                    const auto& p0 = track.centerline[i0].pos_enu;
                                    const auto& p1 = track.centerline[j].pos_enu;
                                    set_pose(track.centerline[best_i].pos_enu.x, track.centerline[best_i].pos_enu.y,
                                             std::atan2(p1.y - p0.y, p1.x - p0.x));
                                } else {
                                    v = 0.0;
                                }
                                started = true;
                                break;
                            case ac_ipc::SimCommand::RestartSession:
                            case ac_ipc::SimCommand::TeleportToPits: {
                                const uint32_t bit = (cmd == ac_ipc::SimCommand::RestartSession)
                                                         ? ac_ipc::kSimApiTryToRestartSession
                                                         : ac_ipc::kSimApiTryToTeleportToPits;
                                if (!(avail & bit)) {
                                    reject(na, 0, std::string(ac_core::sim_api_names(bit)) + " missing");
                                    break;
                                }
                                api = bit;
                                set_pose(start_x, start_y, start_yaw);
                                z = start_z;
                                started = true;
                                break;
                            }
                            default:
                                reject(static_cast<uint32_t>(ac_ipc::SimCommandResult::Rejected), 0, "unknown command");
                                break;
                        }
                        if (started) active_cmd = ActiveCmd{rq, 0, api, has_vel ? evx : 0.0, has_vel ? evy : 0.0};
                    }
                }
            }
            if (dirty) {
                ack.producer_pid = pid;
                ack.capability_mask = all_api & ~opt.missing_api;
                ack.session_id = session_id;
                ack.heartbeat_qpc_ns = pnow_ns;
                ack.physics_allowed = opt.physics_not_allowed ? 0 : 1;
                ack.reset_allowed = opt.reset_not_allowed ? 0 : 1;
                ack.received_command_id = received_id;
                ac_win::write_simcmd_ack(shm, ack, ack_seq);
                last_ack_write_ns = now_ns;
            }
        }

        // ---- Drive commands (mirrors the Lua bridge) ----
        if (!armed) armed_since_s = -1.0;
        else if (armed_since_s < 0.0) armed_since_s = sim_s;
        const bool takeover_due =
            (opt.takeover_at_s >= 0.0 && sim_s >= opt.takeover_at_s) ||
            (opt.takeover_after_armed_s >= 0.0 && armed_since_s >= 0.0 && sim_s - armed_since_s >= opt.takeover_after_armed_s);
        if (!takeover_injected && armed && takeover_due) {
            takeover_injected = true;
            latch(static_cast<uint32_t>(ac_ipc::DisarmReason::UserBrake), active_epoch);
            std::cout << "[mock_ac] injected USER_BRAKE takeover at t=" << sim_s << "s (epoch " << active_epoch << ")\n";
        } else if (active_cmd) {
            if (armed) release(static_cast<uint32_t>(ac_ipc::DisarmReason::SimCommand));
        } else if (const auto* ctl = control_shm.get()) {
            const uint64_t s1 = ctl->cmd_seq_begin;
            std::atomic_thread_fence(std::memory_order_acquire);
            ac_ipc::AcControlShm copy{};
            bool consistent = false;
            if (s1 > 0 && (s1 & 1u) == 0 && ctl->magic == ac_ipc::kMagicControl) {
                std::memcpy(&copy, ctl, sizeof(copy));
                std::atomic_thread_fence(std::memory_order_acquire);
                consistent = (s1 == ctl->cmd_seq_end && s1 == ctl->cmd_seq_begin);
            }
            if (consistent) {
                if (copy.arm_requested == 0) {
                    if (armed) release(static_cast<uint32_t>(ac_ipc::DisarmReason::HostDisarm));
                } else {
                    if (copy.epoch != active_epoch) {
                        active_epoch = copy.epoch;
                        last_cmd_seq = copy.sequence;
                        last_cmd_recv_ns = now_ns;
                        disarm_reason = 0;
                    } else if (copy.sequence > last_cmd_seq) {
                        last_cmd_seq = copy.sequence;
                        last_cmd_recv_ns = now_ns;
                    }
                    bool latched_now = false;
                    if (latched_epoch) {
                        if (copy.epoch == *latched_epoch) {
                            release(latched_reason);
                            latched_now = true;
                        } else {
                            latched_epoch.reset();
                        }
                    }
                    if (!latched_now) {
                        // Same rule as ac_autonomy_bridge.lua: local arrival age, and the host stamp's age when
                        // it is in our clock (flag) or we have QPC.
                        double age_ms = static_cast<double>(now_ns - last_cmd_recv_ns) * 1e-6;
                        const bool own_clock = (copy.cmd_flags & ac_ipc::kCmdFlagStampProducerClock) != 0;
                        if (copy.sent_qpc_ns > 0 && (own_clock || qpc_available)) {
                            age_ms = std::max(age_ms, ac_core::stamp_age_ms(pnow_ns, copy.sent_qpc_ns));
                        }
                        if (age_ms > std::max<uint32_t>(50, copy.lease_timeout_ms)) {
                            release(static_cast<uint32_t>(ac_ipc::DisarmReason::LeaseTimeout));
                        } else {
                            armed = true;
                            disarm_reason = 0;
                            cmd_steer_norm = (copy.axes_mask & ac_ipc::kAxisSteer)
                                                 ? std::clamp(static_cast<double>(copy.steer_norm), -1.0, 1.0)
                                                 : 0.0;
                            if (copy.axes_mask & ac_ipc::kAxisPedals) {
                                cmd_throttle = std::clamp(static_cast<double>(copy.throttle), 0.0, 1.0);
                                cmd_brake = std::clamp(static_cast<double>(copy.brake), 0.0, 1.0);
                            } else {
                                cmd_throttle = cmd_brake = 0.0;
                            }
                            if ((copy.axes_mask & ac_ipc::kAxisGear) && copy.requested_gear >= 1 &&
                                copy.requested_gear <= 6) {
                                gear = copy.requested_gear;
                            }
                        }
                    }
                }
            }
        }

        // Kinematic + longitudinal dynamics step (rear-axle base_link)
        const double delta = cmd_steer_norm * max_wheel_steer;
        const double a_lon = armed ? (7.5 * cmd_throttle - 11.0 * cmd_brake - 0.015 * v * v - 0.15 * v) : (-0.5 * v);
        v = std::max(0.0, v + a_lon * dt);
        v_lat *= std::exp(-dt / 0.3);
        const double wz = (v / wheelbase) * std::tan(delta);
        const double mid_yaw = yaw + 0.5 * wz * dt;
        x += (v * std::cos(mid_yaw) - v_lat * std::sin(mid_yaw)) * dt;
        y += (v * std::sin(mid_yaw) + v_lat * std::cos(mid_yaw)) * dt;
        yaw = wrap_pi(yaw + wz * dt);
        sim_us += static_cast<uint64_t>(dt * 1e6);
        ++frame_idx;

        const ac_core::Vec3 fwd_enu{std::cos(yaw), std::sin(yaw), 0.0};
        const ac_core::Vec3 left_enu{-std::sin(yaw), std::cos(yaw), 0.0};
        const ac_core::Vec3 up_enu{0.0, 0.0, 1.0};
        const ac_core::Vec3 base_enu{x, y, z};
        const ac_core::Vec3 cg_enu = base_enu + fwd_enu * cg_fwd + up_enu * cg_up;
        const ac_core::Vec3 vel_enu = fwd_enu * v + left_enu * v_lat;

        const auto cg_ac = ac_core::enu_to_ac(cg_enu);
        const auto vel_ac = ac_core::enu_to_ac(vel_enu);
        const auto look_ac = ac_core::enu_to_ac(fwd_enu);
        const auto up_ac = ac_core::enu_to_ac(up_enu);
        const auto omega_ac = ac_core::enu_to_ac({0.0, 0.0, wz});

        ac_ipc::AcStateShm st{};
        st.magic = ac_ipc::kMagicState;
        st.abi_version = ac_ipc::kAbiVersion;
        st.producer_pid = pid;
        st.flags = ac_ipc::kFlagPhysicsAvailable | (armed ? (ac_ipc::kFlagArmed | ac_ipc::kFlagOverrideActive) : 0u);
        st.session_id = session_id;
        st.frame_index = frame_idx;
        st.qpc_ns = producer_now();
        st.sim_time_us = sim_us;
        st.paused_sim_time_us = sim_us;
        st.active_epoch = active_epoch;
        st.last_cmd_seq = last_cmd_seq;
        st.disarm_reason = disarm_reason;

        std::strncpy(st.car_id, opt.car_id.c_str(), sizeof(st.car_id) - 1);
        std::strncpy(st.track_id, opt.track_id.c_str(), sizeof(st.track_id) - 1);
        st.mass_kg = 275.0f;
        st.steer_lock_deg = 120.0f;
        st.cg_height_m = 0.28f;
        st.rpm_limiter = 12500.0f;
        st.gear_count = 6;
        st.traction_type = 0;

        st.pos_ac[0] = cg_ac.x; st.pos_ac[1] = cg_ac.y; st.pos_ac[2] = cg_ac.z;
        st.vel_ac[0] = vel_ac.x; st.vel_ac[1] = vel_ac.y; st.vel_ac[2] = vel_ac.z;
        st.look_ac[0] = look_ac.x; st.look_ac[1] = look_ac.y; st.look_ac[2] = look_ac.z;
        st.up_ac[0] = up_ac.x; st.up_ac[1] = up_ac.y; st.up_ac[2] = up_ac.z;
        st.local_vel[0] = -v_lat;  // AC car-local: X right
        st.local_vel[2] = v;
        st.accel_g[2] = a_lon / ac_core::kGravity;
        st.angular_vel_ac[0] = omega_ac.x; st.angular_vel_ac[1] = omega_ac.y; st.angular_vel_ac[2] = omega_ac.z;
        st.local_angular_vel[1] = wz;
        st.ground_normal_ac[1] = 1.0;

        st.speed_mps = static_cast<float>(v);
        st.rpm = static_cast<float>(2500.0 + v * 450.0);
        st.gear = gear;
        st.engaged_gear = gear;
        st.gas_applied = static_cast<float>(cmd_throttle);
        st.brake_applied = static_cast<float>(cmd_brake);
        st.clutch_applied = 1.0f;
        st.steer_deg_applied = static_cast<float>(-cmd_steer_norm * 120.0);

        // 4 wheels in ENU -> AC (0=FL, 1=FR, 2=RL, 3=RR)
        const ac_core::Vec3 w_offsets[4] = {
            {wheelbase, +half_track, tyre_r},
            {wheelbase, -half_track, tyre_r},
            {0.0, +half_track, tyre_r},
            {0.0, -half_track, tyre_r},
        };
        const ac_core::Vec3 w_front_look_enu{std::cos(yaw + delta), std::sin(yaw + delta), 0.0};
        for (int i = 0; i < 4; ++i) {
            const ac_core::Vec3 wp_enu = base_enu + fwd_enu * w_offsets[i].x + left_enu * w_offsets[i].y + up_enu * w_offsets[i].z;
            const auto wp_ac = ac_core::enu_to_ac(wp_enu);
            const auto wl_ac = ac_core::enu_to_ac(i < 2 ? w_front_look_enu : fwd_enu);
            st.wheels[i].pos_ac[0] = wp_ac.x; st.wheels[i].pos_ac[1] = wp_ac.y; st.wheels[i].pos_ac[2] = wp_ac.z;
            st.wheels[i].look_ac[0] = wl_ac.x; st.wheels[i].look_ac[1] = wl_ac.y; st.wheels[i].look_ac[2] = wl_ac.z;
            st.wheels[i].angular_speed_radps = static_cast<float>(v / tyre_r);
            st.wheels[i].tyre_radius_m = static_cast<float>(tyre_r);
            st.wheels[i].tyre_loaded_radius_m = static_cast<float>(tyre_r);
            st.wheels[i].load_n = 670.0f;
            st.wheels[i].surface_grip = 1.0f;
            st.wheels[i].on_ground = 1;
        }

        ac_win::write_state_seqlock(state_shm.get(), st, state_seq);
        if (opt.precise_rate) {
            wait_until_qpc(hr_timer, next_frame_ns);
            next_frame_ns += dt_ns;
            const uint64_t now = ac_win::now_qpc_ns();
            if (now > next_frame_ns + dt_ns) next_frame_ns = now + dt_ns;  // fell behind: do not burst
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(dt * 1e6)));
        }
    }
    if (hr_timer) CloseHandle(hr_timer);
    return 0;
}
