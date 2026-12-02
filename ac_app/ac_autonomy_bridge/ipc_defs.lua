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
  uint32_t reserved;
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

M.DISARM_NONE = 0
M.DISARM_TIMEOUT = 1
M.DISARM_USER_BRAKE = 2
M.DISARM_USER_STEER = 3
M.DISARM_PANIC_F11 = 4
M.DISARM_PAUSED = 5
M.DISARM_HOST = 6
M.DISARM_REPLAY = 7

M.SHM_STATE_NAME = 'AC_Autonomy_State'
M.SHM_CONTROL_NAME = 'AC_Autonomy_Control'
M.SHM_OVERLAY_NAME = 'AC_Autonomy_Overlay'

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
  uint32_t cmd_reserved;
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

return M
