#pragma once
#include <cstddef>
#include <cstdint>

namespace ac_ipc {

// Shared-memory ABI between in-game CSP Lua app (ac_autonomy_bridge) and Windows C++ ac_relay.
// Every struct uses natural 8-byte alignment with fixed-width fields only (no bool) so MSVC x64
// and LuaJIT FFI share identical byte layouts.

constexpr uint32_t kMagicState = 0x41434155u;    // 'ACAU'
constexpr uint32_t kMagicControl = 0x41434354u;  // 'ACCT'
constexpr uint32_t kMagicOverlay = 0x41434F56u;  // 'ACOV'
constexpr uint32_t kAbiVersion = 1u;

constexpr size_t kMaxCameras = 4;
constexpr size_t kMaxOverlayPathPoints = 256;
constexpr size_t kMaxOverlayMarkers = 128;

constexpr const wchar_t* kShmNameState = L"Local\\AC_Autonomy_State";
constexpr const wchar_t* kShmNameControl = L"Local\\AC_Autonomy_Control";
constexpr const wchar_t* kShmNameOverlay = L"Local\\AC_Autonomy_Overlay";

// State flags bitmask
constexpr uint32_t kFlagPaused = 1u << 0;
constexpr uint32_t kFlagReplay = 1u << 1;
constexpr uint32_t kFlagPhysicsAvailable = 1u << 2;
constexpr uint32_t kFlagArmed = 1u << 3;
constexpr uint32_t kFlagOverrideActive = 1u << 4;

// Control axes bitmask
constexpr uint32_t kAxisSteer = 1u << 0;
constexpr uint32_t kAxisPedals = 1u << 1;
constexpr uint32_t kAxisGear = 1u << 2;

// AcControlShm.cmd_flags
// kCmdFlagStampProducerClock: sent_qpc_ns is in the PRODUCER's clock (the clock of AcStateShm.qpc_ns,
// mapped by the relay from its QPC with ac_core::ProducerClock), not host QPC. The in-game Lua app has
// no QPC (CSP blocks ffi.C), so only a stamp in its own clock can be aged. Without the bit (old relays)
// the stamp is host QPC.
constexpr uint32_t kCmdFlagStampProducerClock = 1u << 0;

// Disarm reasons
enum class DisarmReason : uint32_t {
    None = 0,
    LeaseTimeout = 1,
    UserBrake = 2,
    UserSteer = 3,
    PanicKeyF11 = 4,
    GamePaused = 5,
    HostDisarm = 6,
    ReplayMode = 7,
    // The in-game bridge executed a sim command (teleport/reset/restart) and released the drive override.
    // Latched against the epoch that was streaming at that moment, like takeover/panic, so a new arm
    // (new epoch) is required afterwards. Not a human takeover.
    SimCommand = 8,
};

// Human takeover / panic reasons: someone is at the PC. Unattended tooling must pause, not reset.
constexpr bool is_human_takeover(uint32_t reason) {
    return reason == static_cast<uint32_t>(DisarmReason::UserBrake) ||
           reason == static_cast<uint32_t>(DisarmReason::UserSteer) ||
           reason == static_cast<uint32_t>(DisarmReason::PanicKeyF11);
}

struct AcWheelSample {
    double pos_ac[3];
    double contact_pos_ac[3];
    double look_ac[3];
    float angular_speed_radps;
    float tyre_radius_m;
    float tyre_loaded_radius_m;
    float suspension_travel_m;
    float load_n;
    float slip_angle_deg;
    float slip_ratio;
    float fx;
    float fy;
    float mz;
    float surface_grip;
    uint32_t on_ground;
};
static_assert(sizeof(AcWheelSample) == 120, "AcWheelSample size must be 120 bytes");

struct AcCameraStreamSlot {
    uint64_t frame_id;
    uint64_t rgb_shared_handle;
    uint64_t depth_shared_handle;
    double world_pos_ac[3];
    double world_look_ac[3];
    double world_up_ac[3];
    float proj_matrix[16];
    uint32_t enabled;
    uint32_t width;
    uint32_t height;
    float fov_deg;
    float near_m;
    float far_m;
    uint32_t has_depth;
    // Sim microseconds (paused_sim_time_us timeline) from the render of frame_id to this state publish. The app
    // renders after publishing a frame's state, so a new frame first appears one game frame later; the relay
    // stamps camera/depth/LiDAR with paused_sim_time_us - capture_age_us (the pose the frame was rendered at).
    // 0 = same frame or an older app that did not fill it (was `reserved`, same layout).
    uint32_t capture_age_us;
};
static_assert(sizeof(AcCameraStreamSlot) == 192, "AcCameraStreamSlot size must be 192 bytes");

struct AcStateShm {
    // Seqlock: writer increments seq_begin (odd), memory barrier, writes payload, barrier, writes seq_end = seq_begin + 1 (even)
    uint64_t seq_begin;
    uint32_t magic;
    uint32_t abi_version;
    uint32_t producer_pid;
    uint32_t flags;
    uint64_t session_id;
    uint64_t frame_index;
    uint64_t qpc_ns;
    uint64_t sim_time_us;
    uint64_t paused_sim_time_us;
    uint64_t active_epoch;
    uint64_t last_cmd_seq;
    uint32_t disarm_reason;
    uint32_t active_owner_hash;

    // Session & vehicle static metadata
    char car_id[64];
    char track_id[64];
    char track_layout[64];
    float mass_kg;
    float steer_lock_deg;
    float cg_height_m;
    float rpm_limiter;
    int32_t gear_count;
    int32_t traction_type;

    // Ego kinematics & dynamics in AC world (X=East, Y=Up, Z=South) and car-local axes
    double pos_ac[3];
    double vel_ac[3];
    double look_ac[3];
    double up_ac[3];
    double local_vel[3];
    double accel_g[3];
    double angular_vel_ac[3];
    double local_angular_vel[3];
    double ground_normal_ac[3];
    double ground_dist_m;
    double spline_pos;
    int32_t lap_count;
    int32_t lap_time_ms;

    // Powertrain & inputs
    float speed_mps;
    float rpm;
    int32_t gear;
    int32_t engaged_gear;
    float gas_applied;
    float brake_applied;
    float clutch_applied;
    float handbrake_applied;
    float steer_deg_applied;
    float user_gas;
    float user_brake;
    float user_steer;
    float drivetrain_torque_nm;
    float drivetrain_power_w;
    float kers_charge;
    float fuel_l;

    // 4 wheels: 0=FL, 1=FR, 2=RL, 3=RR
    AcWheelSample wheels[4];

    // Up to 4 GPU sensor cameras
    AcCameraStreamSlot cameras[kMaxCameras];

    uint64_t seq_end;
};
static_assert(offsetof(AcStateShm, car_id) == 88, "AcStateShm.car_id offset mismatch");
static_assert(offsetof(AcStateShm, pos_ac) == 304, "AcStateShm.pos_ac offset mismatch");
static_assert(offsetof(AcStateShm, wheels) == 608, "AcStateShm.wheels offset mismatch");
static_assert(offsetof(AcStateShm, cameras) == 1088, "AcStateShm.cameras offset mismatch");
static_assert(offsetof(AcStateShm, seq_end) == 1856, "AcStateShm.seq_end offset mismatch");
static_assert(sizeof(AcStateShm) == 1864, "AcStateShm total size mismatch");

struct AcCameraConfigSlot {
    char name[16];
    uint32_t enabled;
    uint32_t want_rgb;
    uint32_t want_depth;
    uint32_t width;
    uint32_t height;
    float fov_deg;
    float near_m;
    float far_m;
    float target_hz;
    uint32_t reserved;
    double mount_pos_base_m[3];
    double mount_rpy_deg[3];
};
static_assert(sizeof(AcCameraConfigSlot) == 104, "AcCameraConfigSlot size must be 104 bytes");

struct AcControlShm {
    // Drive command section (seqlock)
    uint64_t cmd_seq_begin;
    uint32_t magic;
    uint32_t abi_version;
    uint32_t arm_requested;
    uint32_t axes_mask;
    uint64_t epoch;
    uint64_t sequence;
    uint64_t sent_qpc_ns;       // write time: host QPC, or the producer's clock with kCmdFlagStampProducerClock
    uint32_t lease_timeout_ms;
    uint32_t owner_hash;
    float steer_norm;
    float throttle;
    float brake;
    float clutch;
    int32_t requested_gear;     // -2 = keep, -1 = R, 0 = N, 1..N = gear
    uint32_t gear_up_pulses;
    uint32_t gear_down_pulses;
    uint32_t cmd_flags;         // kCmdFlag* bits
    uint64_t cmd_seq_end;

    // Sensor rig config section (seqlock)
    uint64_t cfg_seq_begin;
    uint64_t relay_heartbeat_qpc_ns;
    double base_offset_car_m[3];  // Optional override for rear-axle ground point in AC car space (NaN = auto from rear wheels)
    uint32_t show_sensor_mounts_3d;
    uint32_t camera_count;
    AcCameraConfigSlot cameras[kMaxCameras];
    uint64_t cfg_seq_end;
};
static_assert(offsetof(AcControlShm, cmd_seq_end) == 88, "AcControlShm.cmd_seq_end offset mismatch");
static_assert(offsetof(AcControlShm, cfg_seq_begin) == 96, "AcControlShm.cfg_seq_begin offset mismatch");
static_assert(offsetof(AcControlShm, cameras) == 144, "AcControlShm.cameras offset mismatch");
static_assert(offsetof(AcControlShm, cfg_seq_end) == 560, "AcControlShm.cfg_seq_end offset mismatch");
static_assert(sizeof(AcControlShm) == 568, "AcControlShm total size mismatch");

struct AcOverlayShm {
    uint64_t seq_begin;
    uint32_t magic;
    uint32_t abi_version;
    uint64_t updated_qpc_ns;
    uint32_t path_count;
    uint32_t marker_count;
    float path_points_ac[kMaxOverlayPathPoints][4];   // x, y, z, speed_ratio
    float markers_ac[kMaxOverlayMarkers][8];          // x, y, z, radius, r, g, b, a
    uint64_t seq_end;
};
static_assert(offsetof(AcOverlayShm, path_points_ac) == 32, "AcOverlayShm.path_points_ac offset mismatch");
static_assert(offsetof(AcOverlayShm, markers_ac) == 4128, "AcOverlayShm.markers_ac offset mismatch");
static_assert(offsetof(AcOverlayShm, seq_end) == 8224, "AcOverlayShm.seq_end offset mismatch");
static_assert(sizeof(AcOverlayShm) == 8232, "AcOverlayShm total size mismatch");

// ---------------------------------------------------------------------------------------------
// Sim-command channel: Local\AC_Autonomy_SimCmd (separate mapping with its own magic/ABI so the
// three structs above stay untouched). Two independent seqlock sections in one mapping:
//   * request section: written only by the host (ac_relay / mock tooling), read by the Lua app;
//   * ack section:     written only by the in-game Lua app (or mock_ac), read by the host.
// The Lua app also publishes a capability probe (which CSP functions exist) in the ack section.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kMagicSimCmdRequest = 0x41435351u;  // 'ACSQ'
constexpr uint32_t kMagicSimCmdAck = 0x41435341u;      // 'ACSA'
constexpr uint32_t kSimCmdAbiVersion = 1u;
constexpr size_t kSimCmdMessageLen = 96;
constexpr const wchar_t* kShmNameSimCmd = L"Local\\AC_Autonomy_SimCmd";

enum class SimCommand : uint32_t {
    None = 0,            // request slot consumed / nothing to do
    Teleport = 1,        // physics.setCarPosition + resetCarState + setCarVelocity (0, or the extension's), verified
    ResetToTrack = 2,    // ac.resetCar()
    RestartSession = 3,  // ac.tryToRestartSession()
    TeleportToPits = 4,  // ac.tryToTeleportToPits()
    SetVelocity = 5,     // physics.setCarVelocity(extension velocity) where the car is; the drive override stays
};

enum class SimCommandResult : uint32_t {
    Pending = 0,       // received, still executing / verifying
    Ok = 1,            // executed and verified
    NotAvailable = 2,  // function missing, not allowed in this session, or returned false
    Error = 3,         // a call raised an error (see message)
    NotVerified = 4,   // calls succeeded but the effect could not be confirmed in time
    Rejected = 5,      // not executed (paused, replay, stale request, unknown command)
};

// Capability / API bitmask (capability_mask = function exists; api_used_mask = function was called)
// AcSimCmdShm.req_flags: sent_qpc_ns is in the producer's clock (see kCmdFlagStampProducerClock).
constexpr uint32_t kSimReqFlagStampProducerClock = 1u << 0;
// AcSimCmdShm.req_flags: this request has an AcSimCmdExtShm block (same command_id) in Local\AC_Autonomy_SimCmdExt.
constexpr uint32_t kSimReqFlagExtension = 1u << 1;

constexpr uint32_t kSimApiSetCarPosition = 1u << 0;
constexpr uint32_t kSimApiSetCarVelocity = 1u << 1;
constexpr uint32_t kSimApiResetCarState = 1u << 2;
constexpr uint32_t kSimApiResetCar = 1u << 3;
constexpr uint32_t kSimApiTryToRestartSession = 1u << 4;
constexpr uint32_t kSimApiTryToTeleportToPits = 1u << 5;
constexpr uint32_t kSimApiIsCarResetAllowed = 1u << 6;
constexpr uint32_t kSimApiPhysicsAllowed = 1u << 7;
constexpr uint32_t kSimApiOnCarJumped = 1u << 8;
constexpr uint32_t kSimApiOnSessionStart = 1u << 9;
constexpr uint32_t kSimApiRestartAssettoCorsa = 1u << 10;
// Not a CSP function: the app reads the request extension (initial velocity, SET_VELOCITY). An app without this
// bit predates it and would ignore the velocity, so the host refuses velocity requests then.
constexpr uint32_t kSimApiRequestExtension = 1u << 11;

struct AcSimCmdShm {
    // Host -> Lua request section (seqlock, host-written)
    uint64_t req_seq_begin;
    uint32_t req_magic;
    uint32_t req_abi_version;
    uint64_t command_id;          // unique, strictly increasing (wall-clock seeded); 0 = none
    uint64_t sent_qpc_ns;         // write time (stale guard): host QPC, or producer clock with kSimReqFlagStampProducerClock
    uint32_t command;             // SimCommand
    uint32_t req_flags;           // kSimReqFlag* bits
    double target_pos_ac[3];      // TELEPORT: target for car.position (AC world, X=East Y=Up Z=South)
    double target_dir_ac[3];      // TELEPORT: target forward direction (AC world, unit)
    float pos_tolerance_m;        // TELEPORT verification: horizontal position tolerance
    float yaw_tolerance_deg;      // TELEPORT verification: heading tolerance
    uint32_t verify_timeout_ms;   // verification window
    float fuel_mult;              // physics.resetCarState fuelMult (<= 0: CSP default)
    uint64_t req_seq_end;

    // Lua -> host ack section (seqlock, Lua-written)
    uint64_t ack_seq_begin;
    uint32_t ack_magic;
    uint32_t ack_abi_version;
    uint32_t producer_pid;
    uint32_t capability_mask;     // kSimApi* bits of functions that exist
    uint64_t session_id;          // same value as AcStateShm.session_id
    uint64_t heartbeat_qpc_ns;    // refreshed with every ack-section write (probe refresh ~1 Hz)
    int32_t physics_allowed;      // physics.allowed(): -1 unknown/missing, 0 false, 1 true
    int32_t reset_allowed;        // ac.isCarResetAllowed(): -1 unknown/missing, 0 false, 1 true
    uint64_t received_command_id; // last request id taken (executing or done); persists across script reloads
    uint64_t acked_command_id;    // id the result fields below belong to
    uint32_t acked_command;       // SimCommand of acked_command_id
    uint32_t result;              // SimCommandResult
    uint32_t api_used_mask;       // kSimApi* bits actually called for acked_command_id
    uint32_t frames_waited;       // frames spent verifying
    double final_pos_ac[3];       // car.position when the result was decided
    float pos_error_m;            // TELEPORT: horizontal error to target (else 0)
    float yaw_error_deg;          // TELEPORT: heading error to target (else 0)
    float elapsed_ms;             // execution + verification time
    uint32_t ack_reserved;
    char message[kSimCmdMessageLen];  // short human-readable detail (error text, probe notes)
    uint64_t ack_seq_end;
};
static_assert(offsetof(AcSimCmdShm, command_id) == 16, "AcSimCmdShm.command_id offset mismatch");
static_assert(offsetof(AcSimCmdShm, target_pos_ac) == 40, "AcSimCmdShm.target_pos_ac offset mismatch");
static_assert(offsetof(AcSimCmdShm, req_seq_end) == 104, "AcSimCmdShm.req_seq_end offset mismatch");
static_assert(offsetof(AcSimCmdShm, ack_seq_begin) == 112, "AcSimCmdShm.ack_seq_begin offset mismatch");
static_assert(offsetof(AcSimCmdShm, received_command_id) == 160, "AcSimCmdShm.received_command_id offset mismatch");
static_assert(offsetof(AcSimCmdShm, final_pos_ac) == 192, "AcSimCmdShm.final_pos_ac offset mismatch");
static_assert(offsetof(AcSimCmdShm, message) == 232, "AcSimCmdShm.message offset mismatch");
static_assert(offsetof(AcSimCmdShm, ack_seq_end) == 328, "AcSimCmdShm.ack_seq_end offset mismatch");
static_assert(sizeof(AcSimCmdShm) == 336, "AcSimCmdShm total size mismatch");

// ---------------------------------------------------------------------------------------------
// Sim-command request extension: Local\AC_Autonomy_SimCmdExt (own magic/ABI). Request fields that do not fit
// into AcSimCmdShm without moving its ack section, so a relay and an app of different versions keep working
// (the old ones never open this mapping). The host writes it BEFORE the request it belongs to (same command_id)
// and sets kSimReqFlagExtension in that request; the app reads it only then and requires the same command_id.
// One seqlock, host-written, Lua-read.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kMagicSimCmdExt = 0x41435358u;  // 'ACSX'
constexpr uint32_t kSimCmdExtAbiVersion = 1u;
constexpr const wchar_t* kShmNameSimCmdExt = L"Local\\AC_Autonomy_SimCmdExt";

// AcSimCmdExtShm.ext_flags
constexpr uint32_t kSimExtFlagVelocity = 1u << 0;  // velocity_base is set

struct AcSimCmdExtShm {
    uint64_t seq_begin;
    uint32_t magic;
    uint32_t abi_version;
    uint64_t command_id;          // the AcSimCmdShm request this belongs to
    uint32_t ext_flags;           // kSimExtFlag* bits
    uint32_t ext_reserved;
    double velocity_base[3];      // car-body velocity in the car's base_link axes (FLU, m/s; the frame of
                                  // VehicleState.velocity_base_mps): TELEPORT at the target heading after the
                                  // reset, SET_VELOCITY at the car's heading when executed; [2] unused (0)
    uint64_t seq_end;
};
static_assert(offsetof(AcSimCmdExtShm, command_id) == 16, "AcSimCmdExtShm.command_id offset mismatch");
static_assert(offsetof(AcSimCmdExtShm, velocity_base) == 32, "AcSimCmdExtShm.velocity_base offset mismatch");
static_assert(offsetof(AcSimCmdExtShm, seq_end) == 56, "AcSimCmdExtShm.seq_end offset mismatch");
static_assert(sizeof(AcSimCmdExtShm) == 64, "AcSimCmdExtShm total size mismatch");

}  // namespace ac_ipc
