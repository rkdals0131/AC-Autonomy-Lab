# Car-side autonomous-system signals (/ac/as/car, >= 20 Hz), published by the platform (the car's car_bridge; a sim
# car_bridge in the mock / game runs). The hardware safety chain (DSMS, DSB, shutdown circuit, stop button) is the
# car's: these are its readings, the stack only decides on them. Contract v2: docs/16 section 2.3.
std_msgs/Header header
bool dsms_on                 # DSMS (KSAE art. 8) on: the driverless system has power
bool dsb_armed               # DSB (art. 14) ready and its self-check passed
bool dsb_triggered           # the DSB / EBS has fired (hardware)
bool brake_pressure_ok       # enough brake pressure to hold the car (art. 25 (1) 2.)
float32 brake_pressure_bar   # front circuit, NaN when not measured
bool emergency_stop          # RES or the on-board stop button (art. 11) pressed, or the shutdown circuit opened
uint32 go_count              # presses of the start button (art. 10) / RES go since power-up (counted, edge-safe)
bool standstill              # all wheel speeds below the car's standstill threshold
