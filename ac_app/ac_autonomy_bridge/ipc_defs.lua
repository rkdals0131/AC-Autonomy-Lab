-- Shared-memory struct definitions mirrored 1:1 with bridge/common/ac_ipc_layout.hpp.
local ffi = require('ffi')

pcall(ffi.cdef, [[
typedef struct AcWheelSample {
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
} AcWheelSample;

typedef struct AcCameraStreamSlot {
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
  uint32_t capture_age_us;
} AcCameraStreamSlot;

typedef struct AcCameraConfigSlot {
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
} AcCameraConfigSlot;
]])

local M = {}

M.MAGIC_STATE = 0x41434155
M.MAGIC_CONTROL = 0x41434354
M.MAGIC_OVERLAY = 0x41434F56
M.ABI_VERSION = 1

M.MAX_CAMERAS = 4
M.MAX_OVERLAY_PATH = 256
M.MAX_OVERLAY_MARKERS = 128

M.FLAG_PAUSED = 1
M.FLAG_REPLAY = 2
M.FLAG_PHYSICS_AVAILABLE = 4
M.FLAG_ARMED = 8
M.FLAG_OVERRIDE_ACTIVE = 16

M.AXIS_STEER = 1
M.AXIS_PEDALS = 2
M.AXIS_GEAR = 4

-- controlMm.cmd_flags: sent_qpc_ns is in this app's own clock (nowQpcNs), mapped by the relay
M.CMD_FLAG_STAMP_PRODUCER_CLOCK = 1

M.DISARM_NONE = 0
M.DISARM_TIMEOUT = 1
M.DISARM_USER_BRAKE = 2
M.DISARM_USER_STEER = 3
M.DISARM_PANIC_F11 = 4
M.DISARM_PAUSED = 5
M.DISARM_HOST = 6
M.DISARM_REPLAY = 7
M.DISARM_SIM_COMMAND = 8

M.SHM_STATE_NAME = 'AC_Autonomy_State'
M.SHM_CONTROL_NAME = 'AC_Autonomy_Control'
M.SHM_OVERLAY_NAME = 'AC_Autonomy_Overlay'
M.SHM_SIMCMD_NAME = 'AC_Autonomy_SimCmd'
M.SHM_SIMCMD_EXT_NAME = 'AC_Autonomy_SimCmdExt'

-- Sim-command channel (Local\AC_Autonomy_SimCmd), own magic/ABI: see AcSimCmdShm in ac_ipc_layout.hpp
M.MAGIC_SIMCMD_REQUEST = 0x41435351
M.MAGIC_SIMCMD_ACK = 0x41435341
M.SIMCMD_ABI_VERSION = 1
M.SIMCMD_MESSAGE_LEN = 96

M.SIMCMD_NONE = 0
M.SIMCMD_TELEPORT = 1
M.SIMCMD_RESET_TO_TRACK = 2
M.SIMCMD_RESTART_SESSION = 3
M.SIMCMD_TELEPORT_TO_PITS = 4
M.SIMCMD_SET_VELOCITY = 5

M.SIMRES_PENDING = 0
M.SIMRES_OK = 1
M.SIMRES_NOT_AVAILABLE = 2
M.SIMRES_ERROR = 3
M.SIMRES_NOT_VERIFIED = 4
M.SIMRES_REJECTED = 5

-- simcmd req_flags: sent_qpc_ns is in this app's own clock (nowQpcNs)
M.SIMREQ_FLAG_STAMP_PRODUCER_CLOCK = 1
-- simcmd req_flags: the request has an extension block (same command_id) in Local\AC_Autonomy_SimCmdExt
M.SIMREQ_FLAG_EXTENSION = 2

M.SIMAPI_SET_CAR_POSITION = 1
M.SIMAPI_SET_CAR_VELOCITY = 2
M.SIMAPI_RESET_CAR_STATE = 4
M.SIMAPI_RESET_CAR = 8
M.SIMAPI_TRY_TO_RESTART_SESSION = 16
M.SIMAPI_TRY_TO_TELEPORT_TO_PITS = 32
M.SIMAPI_IS_CAR_RESET_ALLOWED = 64
M.SIMAPI_PHYSICS_ALLOWED = 128
M.SIMAPI_ON_CAR_JUMPED = 256
M.SIMAPI_ON_SESSION_START = 512
M.SIMAPI_RESTART_ASSETTO_CORSA = 1024
-- not a CSP function: this app reads the request extension (initial velocity, SET_VELOCITY)
M.SIMAPI_REQUEST_EXTENSION = 2048

-- Sim-command request extension (Local\AC_Autonomy_SimCmdExt): see AcSimCmdExtShm in ac_ipc_layout.hpp
M.MAGIC_SIMCMD_EXT = 0x41435358
M.SIMCMD_EXT_ABI_VERSION = 1
M.SIMEXT_FLAG_VELOCITY = 1

M.STATE_LAYOUT = [[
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

  char car_id[64];
  char track_id[64];
  char track_layout[64];
  float mass_kg;
  float steer_lock_deg;
  float cg_height_m;
  float rpm_limiter;
  int32_t gear_count;
  int32_t traction_type;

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

  AcWheelSample wheels[4];
  AcCameraStreamSlot cameras[4];
  uint64_t seq_end;
]]

M.CONTROL_LAYOUT = [[
  uint64_t cmd_seq_begin;
  uint32_t magic;
  uint32_t abi_version;
  uint32_t arm_requested;
  uint32_t axes_mask;
  uint64_t epoch;
  uint64_t sequence;
  uint64_t sent_qpc_ns;
  uint32_t lease_timeout_ms;
  uint32_t owner_hash;
  float steer_norm;
  float throttle;
  float brake;
  float clutch;
  int32_t requested_gear;
  uint32_t gear_up_pulses;
  uint32_t gear_down_pulses;
  uint32_t cmd_flags;
  uint64_t cmd_seq_end;

  uint64_t cfg_seq_begin;
  uint64_t relay_heartbeat_qpc_ns;
  double base_offset_car_m[3];
  uint32_t show_sensor_mounts_3d;
  uint32_t camera_count;
  AcCameraConfigSlot cameras[4];
  uint64_t cfg_seq_end;
]]

M.OVERLAY_LAYOUT = [[
  uint64_t seq_begin;
  uint32_t magic;
  uint32_t abi_version;
  uint64_t updated_qpc_ns;
  uint32_t path_count;
  uint32_t marker_count;
  float path_points_ac[256][4];
  float markers_ac[128][8];
  uint64_t seq_end;
]]

M.SIMCMD_LAYOUT = [[
  uint64_t req_seq_begin;
  uint32_t req_magic;
  uint32_t req_abi_version;
  uint64_t command_id;
  uint64_t sent_qpc_ns;
  uint32_t command;
  uint32_t req_flags;
  double target_pos_ac[3];
  double target_dir_ac[3];
  float pos_tolerance_m;
  float yaw_tolerance_deg;
  uint32_t verify_timeout_ms;
  float fuel_mult;
  uint64_t req_seq_end;

  uint64_t ack_seq_begin;
  uint32_t ack_magic;
  uint32_t ack_abi_version;
  uint32_t producer_pid;
  uint32_t capability_mask;
  uint64_t session_id;
  uint64_t heartbeat_qpc_ns;
  int32_t physics_allowed;
  int32_t reset_allowed;
  uint64_t received_command_id;
  uint64_t acked_command_id;
  uint32_t acked_command;
  uint32_t result;
  uint32_t api_used_mask;
  uint32_t frames_waited;
  double final_pos_ac[3];
  float pos_error_m;
  float yaw_error_deg;
  float elapsed_ms;
  uint32_t ack_reserved;
  char message[96];
  uint64_t ack_seq_end;
]]

M.SIMCMD_EXT_LAYOUT = [[
  uint64_t seq_begin;
  uint32_t magic;
  uint32_t abi_version;
  uint64_t command_id;
  uint32_t ext_flags;
  uint32_t ext_reserved;
  double velocity_base[3];
  uint64_t seq_end;
]]

return M
