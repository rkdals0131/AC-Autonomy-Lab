// Standalone headless dynamic bicycle simulator speaking the exact Local\AC_Autonomy_* MMF protocol.
// Enables full offline testing of ac_relay, sensors (IMU/RTK GNSS/Wheel Odom/Cones), and controllers without Steam/AC.

#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"
#include "track_loader.hpp"
#include "win_shm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace {
volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string track_id = "FSK-2026-Skidpad";
    std::string car_id = "m17c";
    std::filesystem::path tracks_dir = "tracks";
    double duration_s = 0.0;  // 0 = run until SIGINT
    double hz = 100.0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--track" && i + 1 < argc) track_id = argv[++i];
        else if (a == "--car" && i + 1 < argc) car_id = argv[++i];
        else if (a == "--tracks-dir" && i + 1 < argc) tracks_dir = argv[++i];
        else if (a == "--duration" && i + 1 < argc) duration_s = std::stod(argv[++i]);
        else if (a == "--hz" && i + 1 < argc) hz = std::stod(argv[++i]);
    }

    ac_core::TrackMap track{};
    std::string err;
    double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;
    if (ac_core::find_and_load_track_map(tracks_dir, track_id, track, &err) && track.centerline.size() >= 2) {
        x = track.centerline[0].pos_enu.x;
        y = track.centerline[0].pos_enu.y;
        z = track.centerline[0].pos_enu.z;
        yaw = std::atan2(
            track.centerline[1].pos_enu.y - track.centerline[0].pos_enu.y,
            track.centerline[1].pos_enu.x - track.centerline[0].pos_enu.x);
        std::cout << "[mock_ac] Loaded track " << track.name << " start=(" << x << ", " << y << ") yaw_deg="
                  << (yaw * ac_core::kRadToDeg) << "\n";
    } else {
        std::cerr << "[mock_ac] Warning: " << err << " — starting at origin\n";
    }

    ac_win::SharedMemory<ac_ipc::AcStateShm> state_shm;
    ac_win::SharedMemory<ac_ipc::AcControlShm> control_shm;
    if (!state_shm.open_or_create(ac_ipc::kShmNameState, &err) ||
        !control_shm.open_or_create(ac_ipc::kShmNameControl, &err)) {
        std::cerr << "[mock_ac] Shared memory error: " << err << "\n";
        return 1;
    }

    const double dt = 1.0 / std::max(20.0, hz);
    const double wheelbase = 1.55;
    const double half_track = 0.55;
    const double tyre_r = 0.22;
    const double max_wheel_steer = 24.0 * ac_core::kDegToRad;

    double v = 0.0;
    int32_t gear = 1;
    uint64_t sim_us = 0;
    uint64_t frame_idx = 0;
    uint64_t state_seq = 0;
    const uint64_t session_id = ac_win::now_qpc_ns();
    const uint32_t pid = static_cast<uint32_t>(GetCurrentProcessId());
    const auto start_wall = std::chrono::steady_clock::now();

    while (!g_stop) {
        if (duration_s > 0.0) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_wall).count();
            if (elapsed >= duration_s) break;
        }

        // Read latest drive command from AcControlShm
        bool armed = false;
        double cmd_steer_norm = 0.0;
        double cmd_throttle = 0.0;
        double cmd_brake = 0.0;
        uint64_t active_epoch = 0;
        uint64_t last_cmd_seq = 0;
        uint32_t disarm_reason = 0;

        if (const auto* ctl = control_shm.get()) {
            const uint64_t s1 = ctl->cmd_seq_begin;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (s1 > 0 && (s1 & 1u) == 0 && ctl->magic == ac_ipc::kMagicControl) {
                ac_ipc::AcControlShm copy{};
                std::memcpy(&copy, ctl, sizeof(copy));
                std::atomic_thread_fence(std::memory_order_acquire);
                if (s1 == ctl->cmd_seq_end && s1 == ctl->cmd_seq_begin && copy.arm_requested != 0) {
                    const uint64_t now_ns = ac_win::now_qpc_ns();
                    const double age_ms = (now_ns > copy.sent_qpc_ns)
                        ? static_cast<double>(now_ns - copy.sent_qpc_ns) * 1e-6
                        : 0.0;
                    if (age_ms <= std::max<uint32_t>(50, copy.lease_timeout_ms)) {
                        armed = true;
                        cmd_steer_norm = std::clamp(static_cast<double>(copy.steer_norm), -1.0, 1.0);
                        cmd_throttle = std::clamp(static_cast<double>(copy.throttle), 0.0, 1.0);
                        cmd_brake = std::clamp(static_cast<double>(copy.brake), 0.0, 1.0);
                        active_epoch = copy.epoch;
                        last_cmd_seq = copy.sequence;
                        if (copy.requested_gear >= 1 && copy.requested_gear <= 6) {
                            gear = copy.requested_gear;
                        }
                    } else {
                        disarm_reason = static_cast<uint32_t>(ac_ipc::DisarmReason::LeaseTimeout);
                    }
                }
            }
        }

        // Kinematic + longitudinal dynamics step (rear-axle base_link)
        const double delta = cmd_steer_norm * max_wheel_steer;
        const double a_lon = armed ? (7.5 * cmd_throttle - 11.0 * cmd_brake - 0.015 * v * v - 0.15 * v) : (-0.5 * v);
        v = std::max(0.0, v + a_lon * dt);
        const double wz = (v / wheelbase) * std::tan(delta);
        const double mid_yaw = yaw + 0.5 * wz * dt;
        x += v * std::cos(mid_yaw) * dt;
        y += v * std::sin(mid_yaw) * dt;
        yaw += wz * dt;
        sim_us += static_cast<uint64_t>(dt * 1e6);
        ++frame_idx;

        const ac_core::Vec3 fwd_enu{std::cos(yaw), std::sin(yaw), 0.0};
        const ac_core::Vec3 left_enu{-std::sin(yaw), std::cos(yaw), 0.0};
        const ac_core::Vec3 up_enu{0.0, 0.0, 1.0};
        const ac_core::Vec3 base_enu{x, y, z};
        const ac_core::Vec3 cg_enu = base_enu + fwd_enu * (wheelbase * 0.6) + up_enu * 0.28;
        const ac_core::Vec3 vel_enu = fwd_enu * v;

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
        st.qpc_ns = ac_win::now_qpc_ns();
        st.sim_time_us = sim_us;
        st.paused_sim_time_us = sim_us;
        st.active_epoch = active_epoch;
        st.last_cmd_seq = last_cmd_seq;
        st.disarm_reason = disarm_reason;

        std::strncpy(st.car_id, car_id.c_str(), sizeof(st.car_id) - 1);
        std::strncpy(st.track_id, track_id.c_str(), sizeof(st.track_id) - 1);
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
        std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>(dt * 1e6)));
    }
    return 0;
}
