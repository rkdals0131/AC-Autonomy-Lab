# Course estimate: course node (apps/laplab/perception_course.py) -> driver (drive.py --perception ...,remote=1).
# Topic /ac/perception/course, RELIABLE + TRANSIENT_LOCAL, depth 1. Contract: docs/16 section 2, apps/laplab/contract.py.
#
# The driver builds its own path from the event geometry (skidpad / accel) with its own driving options. centerline,
# left and right are the course's reference line and lane edges for consumers that do not know the event (logging,
# visualization, a generic path follower): the default driving options, about 1 m apart.

uint8 KIND_UNKNOWN = 0
uint8 KIND_SKIDPAD = 1
uint8 KIND_ACCEL = 2

uint8 PHASE_STATIC = 0       # first fit after a reset command (car standing at the start)
uint8 PHASE_ONLINE = 1       # a refit while driving that moved a course parameter by at least the node's min change
uint8 PHASE_FAILED = 2       # the static fit failed (reason); the node tries again with more scans

std_msgs/Header header       # stamp = pose time of the newest scan in the map; frame_id = frame of the pose input
uint16 contract_version      # the producer's contract version (apps/laplab/contract.py CONTRACT_VERSION)
string episode               # map epoch: the episode of the reset command this map started from
uint32 seq                   # 1, 2, ... within the episode (0 when failed); newer = larger
uint8 phase
uint8 kind
string reason                # PHASE_FAILED: why
bool limited                 # this refit was clipped to the node's max step from the last published course
float64[3] pose0             # x, y, yaw of the car at the reset (the fit's start-pose prior)
string track_id              # the layout prior's track id + "~est"

# event geometry: the driver's input (only the block of `kind` is filled)
SkidpadGeometry skidpad
AccelGeometry accel
Cone[] cones                 # the map cones the fit used (color: Cone.COLOR_*)

# reference line and lane edges (information)
geometry_msgs/Point[] centerline
geometry_msgs/Point[] left
geometry_msgs/Point[] right

# quality
float32 fit_rms_m            # RMS distance of the cones on the course's cone lines from them (NaN: none)
uint32 fit_cones             # cones within 0.5 m of a cone line
uint32 map_cones             # cones in the map at the fit
uint32 scans                 # scans in the map since the reset
string fit_gate              # skidpad: fit | prior_fit | prior; accel: both | left | right | none
string diag_json             # the fit's other diagnostics as JSON (information only, not part of the contract)
