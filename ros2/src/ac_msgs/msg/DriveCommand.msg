string owner
uint64 epoch
uint64 sequence
# Windows QPC steady_clock in ns (C++ std::chrono::steady_clock, Python time.perf_counter_ns)
uint64 sent_steady_ns
# Axes mask: bit0=steer, bit1=pedals, bit2=gear (0 defaults to steer+pedals)
uint8 axes
# ROS convention: steering [-1, 1] positive-left; throttle/brake/clutch [0, 1]
float32 steering
float32 throttle
float32 brake
float32 clutch
# -2 = keep current, -1 = reverse, 0 = neutral, 1..N = target gear
int8 requested_gear
uint32 gear_up_pulses
uint32 gear_down_pulses
