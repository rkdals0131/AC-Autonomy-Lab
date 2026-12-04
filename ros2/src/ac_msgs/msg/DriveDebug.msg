# Controller internals of the drive loop, one message per controller frame (drive.py --env ros,
# apps/laplab/drive_viz.py), on /ac/viz/drive/debug (BEST_EFFORT, depth 10). Visualization and logging only: no node
# acts on it. The same values are in the frame log (frames.py log__<field>). NaN: not computed this frame (the MPC's
# fields while the trim drives the launch / stop, tc_req while the slip is under the target, ...).

std_msgs/Header header       # stamp = the frame's time (the ground-truth clock, = frame log t); frame_id = pose frame
string source                # whose internals: "primary" (the executed driver) or "shadow:<name>"
string driver                # the controller's class, e.g. MpcDriver
string mode                  # MPC: launch / mpc / tail / recover / trim / fallback / stop ("" when the driver has none)
string why                   # why the MPC fell back this frame: hung / slide / nan / status / time / slack ("" none)
uint8 phase                  # episode phase: 0 scored part, 1 stopping after it
string event_phase           # the course timer's phase: skidpad entry / right_1 / right_2 / left_1 / left_2 / exit;
                             # accel run; circuit lap_<n>; finished / dnf

# the executed command (after the actuator model; what /ac/drive/command carries)
float32 steer                # [-1, 1], + left
float32 throttle             # [0, 1]
float32 brake                # [0, 1]

# speed tracking
float64 vx                   # the controller's state vx (m/s)
float64 v_ref                # speed reference at the first node (MPC) / the stop curve's target (stop phase), m/s

# grip
float64 grip                 # grip scale the MPC plans with this frame
float64 mu_hat               # grip posterior mean
float64 mu_sd                # grip posterior standard deviation

# solver
float64 slack                # largest slack over the first nodes (the fallback's slack test)
float64 slack_max            # largest slack over the horizon
float64 solve_ms             # the solver's own time
float64 wall_ms              # the controller's whole act() (estimator + MPC + fallback logic), ms
int32 status                 # acados status (0 ok, 2 max iterations; -4 hung: the solve deadline was missed)
int32 qp_iter
bool fallback                # the MPC's command was not used this frame
string slack_at              # where the largest slack sits: constraint@node, e.g. slip_r@3 ("" none)
float64 shadow_ms            # the shadow drivers of this frame (they run after the command is out), ms

# recovery funnel (mpc_recover, docs/10 section 15): the measured excess over the limits in a slide (NaN: no slide)
bool funnel_open             # the funnel shaped this frame's limits
bool funnel_onset            # the slide began this frame
float64 funnel_ell           # friction-ellipse excess (lambda^2 units)
float64 funnel_alpha_f_deg   # front slip angle beyond its planning limit (deg)
float64 funnel_alpha_r_deg   # rear slip angle beyond its planning limit (deg)

# traction control
float64 tc_slip              # largest wheel slip ratio the traction control saw
float64 tc_req               # this frame's throttle cut request (NaN: slip under the target)
float64 tc_cut               # the cut applied (NaN: none)

# the driver's state estimate (estimator.EstimatedDriver; NaN without one)
float64 est_vx
float64 est_vy
float64 est_yaw_rate

# front slip angle (deg): at the current state and at the end of the frame on the plan
float64 alpha_f0
float64 alpha_f_pred

# position on the reference path
float64 s                    # arc length (m)
float64 n                    # lateral offset, + left (m)

float64 pub_ms               # wall time of the previous frame's visualization publishing (this message + plan), ms
