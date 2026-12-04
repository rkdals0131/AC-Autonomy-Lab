#pragma once
// Portable helpers for the Local\AC_Autonomy_SimCmd channel (no Windows / rclcpp dependency):
// names for logging/ROS messages and the base_link -> car.position teleport target geometry.

#include "ac_ipc_layout.hpp"
#include "coord_frames.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace ac_core {

inline const char* sim_command_name(uint32_t cmd) {
    switch (static_cast<ac_ipc::SimCommand>(cmd)) {
        case ac_ipc::SimCommand::None: return "NONE";
        case ac_ipc::SimCommand::Teleport: return "TELEPORT";
        case ac_ipc::SimCommand::ResetToTrack: return "RESET_TO_TRACK";
        case ac_ipc::SimCommand::RestartSession: return "RESTART_SESSION";
        case ac_ipc::SimCommand::TeleportToPits: return "TELEPORT_TO_PITS";
        case ac_ipc::SimCommand::SetVelocity: return "SET_VELOCITY";
    }
    return "UNKNOWN";
}

// Result codes 0..5 mirror ac_ipc::SimCommandResult; 6 is the host-side "no acknowledgement" timeout.
constexpr uint32_t kSimResultTimeout = 6;

inline const char* sim_result_name(uint32_t res) {
    switch (res) {
        case 0: return "PENDING";
        case 1: return "OK";
        case 2: return "NOT_AVAILABLE";
        case 3: return "ERROR";
        case 4: return "NOT_VERIFIED";
        case 5: return "REJECTED";
        case kSimResultTimeout: return "TIMEOUT";
        default: return "UNKNOWN";
    }
}

inline std::string sim_api_names(uint32_t mask) {
    static const struct {
        uint32_t bit;
        const char* name;
    } kNames[] = {
        {ac_ipc::kSimApiSetCarPosition, "physics.setCarPosition"},
        {ac_ipc::kSimApiSetCarVelocity, "physics.setCarVelocity"},
        {ac_ipc::kSimApiResetCarState, "physics.resetCarState"},
        {ac_ipc::kSimApiResetCar, "ac.resetCar"},
        {ac_ipc::kSimApiTryToRestartSession, "ac.tryToRestartSession"},
        {ac_ipc::kSimApiTryToTeleportToPits, "ac.tryToTeleportToPits"},
        {ac_ipc::kSimApiIsCarResetAllowed, "ac.isCarResetAllowed"},
        {ac_ipc::kSimApiPhysicsAllowed, "physics.allowed"},
        {ac_ipc::kSimApiOnCarJumped, "ac.onCarJumped"},
        {ac_ipc::kSimApiOnSessionStart, "ac.onSessionStart"},
        {ac_ipc::kSimApiRestartAssettoCorsa, "ac.restartAssettoCorsa"},
        {ac_ipc::kSimApiRequestExtension, "request_extension"},
    };
    std::string out;
    for (const auto& n : kNames) {
        if (mask & n.bit) {
            if (!out.empty()) out += ",";
            out += n.name;
        }
    }
    return out;
}

struct TeleportTarget {
    Vec3 pos_ac{};  // target for car.position (AC world)
    Vec3 dir_ac{};  // target forward direction (AC world, unit, horizontal)
};

// Convert a desired base_link pose (ENU x, y, yaw) into the car.position target that
// physics.setCarPosition expects. The offset between car.position and base_link is measured in the
// car's FLU frame from the latest state, so it works for any car model/CG. ground_z_enu is the road
// height at the target (NaN: keep the current base_link height); lift_m raises the drop point slightly
// (setCarPosition aligns the car onto the track surface).
inline TeleportTarget compute_teleport_target(
    const ac_ipc::AcStateShm& st, double x, double y, double yaw, double ground_z_enu, double lift_m = 0.1) {
    const Pose3D base = build_base_link_pose(st);
    const Vec3 car_enu = ac_to_enu(st.pos_ac);
    const Vec3 offset_local = base.basis.to_local(car_enu - base.pos);

    const Vec3 fwd{std::cos(yaw), std::sin(yaw), 0.0};
    const Vec3 left{-std::sin(yaw), std::cos(yaw), 0.0};
    const Vec3 up{0.0, 0.0, 1.0};
    const double gz = std::isfinite(ground_z_enu) ? ground_z_enu : base.pos.z;
    const Vec3 target_enu = Vec3{x, y, gz} + fwd * offset_local.x + left * offset_local.y + up * (offset_local.z + lift_m);

    TeleportTarget t{};
    t.pos_ac = enu_to_ac(target_enu);
    t.dir_ac = enu_to_ac(fwd);
    return t;
}

// Horizontal heading (ENU yaw) of an AC-world direction vector.
inline double yaw_from_ac_dir(const double dir_ac[3]) {
    const Vec3 d = ac_to_enu(dir_ac);
    return std::atan2(d.y, d.x);
}

}  // namespace ac_core
