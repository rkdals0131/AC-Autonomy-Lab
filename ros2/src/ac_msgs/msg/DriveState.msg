# Drive-by-wire state (/ac/drive/state), published by the platform (ac_relay in the game, car_bridge on the car).
# disarm_reason: why the platform let go of the car. TIMEOUT .. SIM_COMMAND are the game's (docs/01 section 5);
# RES and FAULT are the real car's. A driver never re-arms on its own after USER_*, PANIC, RES or FAULT.
uint32 DISARM_NONE = 0
uint32 DISARM_TIMEOUT = 1        # no command within the lease (200 ms)
uint32 DISARM_USER_BRAKE = 2     # a person braked harder than the command
uint32 DISARM_USER_STEER = 3     # a person steered
uint32 DISARM_PANIC = 4          # F11 / panic button (game); the operator's stop button (car)
uint32 DISARM_PAUSED = 5         # game paused
uint32 DISARM_HOST = 6           # the owner (or the host) disarmed
uint32 DISARM_REPLAY = 7         # game replay
uint32 DISARM_SIM_COMMAND = 8    # a sim command (teleport, reset) ran
uint32 DISARM_RES = 9            # real car: remote emergency stop / EBS triggered
uint32 DISARM_FAULT = 10         # real car: actuator, inverter or AS fault (details on /diagnostics)

std_msgs/Header header
bool armed
bool override_active
string owner
uint64 epoch
uint64 last_sequence
uint32 disarm_reason
float32 applied_steering
float32 applied_throttle
float32 applied_brake
