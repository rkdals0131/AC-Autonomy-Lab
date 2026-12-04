# Autonomous-system state (/ac/as/state, RELIABLE + TRANSIENT_LOCAL, 20 Hz and on every change), published by the
# stack's AS node (apps/laplab/as_state.py). Contract v2: docs/16 section 2.3. KSAE driverless rules (2026 v6):
# states art. 6, indicator art. 20, missions art. 21, start art. 26 / 37, finish art. 35 / 39 / 40.
uint8 STATE_OFF = 0          # DSMS off / manual state: the stack must not drive
uint8 STATE_CHECK = 1        # system check (KSAE art. 6 (4)): DSMS on, the stack checks its conditions
uint8 STATE_READY = 2        # RTAD (art. 6 (5)): >= 5 s of check with every condition met; brakes held
uint8 STATE_DRIVING = 3      # driverless state, after the start button (art. 26 (2)); the only state the driver arms in
uint8 STATE_FINISHED = 4     # mission done and the car stands (art. 6 (6), 35 (3)); latched until DSMS off
uint8 STATE_EMERGENCY = 5    # the stack's emergency (RES / stop button, DSB, fault, heartbeat, disarm): brake +
                             # disarm, latched until DSMS off at standstill (KSAE has no own state: DSSI off)

# missions (KSAE art. 21); the stack drives ACCELERATION and SKIDPAD
uint8 MISSION_NONE = 0
uint8 MISSION_INSPECTION = 1
uint8 MISSION_ACCELERATION = 2
uint8 MISSION_SKIDPAD = 3
uint8 MISSION_AUTOCROSS = 4
uint8 MISSION_TRACKDRIVE = 5

# what the DSSI shows (KSAE art. 20): the car_bridge drives the lamps from this
uint8 DSSI_OFF = 0
uint8 DSSI_YELLOW_FLASHING = 1
uint8 DSSI_YELLOW = 2
uint8 DSSI_BLUE = 3

std_msgs/Header header
uint16 contract_version
uint8 state
uint8 previous_state
uint8 mission
string event                 # the stack's course + driver config of the mission, e.g. skidpad:skidpad_std:ksae
uint8 dssi
bool drive_allowed           # state == DRIVING
bool brake_request           # READY / FINISHED / EMERGENCY: the brakes must hold (car side: DSB)
string reason                # why the last transition happened
float32 time_in_state_s
uint32 transitions
string[] blocking            # CHECK / READY: the conditions not met now (empty: all met)
