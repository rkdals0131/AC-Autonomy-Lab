# Acceleration course parameters (CourseEstimate.accel), in the CourseEstimate's frame_id (x, y in metres).
float64[2] start_line       # centre of the start line
float64[2] dir              # unit driving direction
float64 length_m            # timed length from the start line
float64 half_width_m        # lane half width (cone line to the lane axis)
float64 stage_gap_m         # nose to start line when staged
float64 run_out_m           # braking zone after the finish
string event                # the driver's event name (accel)
