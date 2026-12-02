# Outcome of an ac_msgs/srv/SimCommand (published once per command_id on /ac/sim/command_result).
uint8 RESULT_PENDING=0
uint8 RESULT_OK=1             # executed and verified in-game
uint8 RESULT_NOT_AVAILABLE=2  # CSP function missing / not allowed in this session / returned false
uint8 RESULT_ERROR=3          # a CSP call raised an error (see message)
uint8 RESULT_NOT_VERIFIED=4   # calls returned but the effect was not confirmed within the window
uint8 RESULT_REJECTED=5       # not executed (game paused, replay, stale request, bad command)
uint8 RESULT_TIMEOUT=6        # host-side: no acknowledgement from the in-game bridge in time

std_msgs/Header header        # stamp = AC paused-sim clock (same as /clock); frame_id = world
uint64 command_id
uint8 command
string command_name
uint8 result
string result_name
uint32 api_used_mask
string api_used               # comma-separated CSP functions actually called
string message
geometry_msgs/Point final_position  # car.position (ENU) when the result was decided
float32 pos_error_m           # TELEPORT: horizontal error to the target
float32 yaw_error_deg         # TELEPORT: heading error to the target
uint32 frames_waited
float32 elapsed_ms
