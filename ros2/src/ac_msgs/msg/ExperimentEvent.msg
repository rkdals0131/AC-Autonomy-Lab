# Run/phase markers from ac_experiments/experiment_runner for slicing MCAP recordings.
std_msgs/Header header        # stamp = AC paused-sim clock of the latest vehicle state
string session
string plan
uint32 run_id                 # 0 for plan-level events
uint32 slot                   # index in the expanded run list
string maneuver               # plan entry name
string maneuver_type
uint32 variant
uint32 repetition
uint32 attempt
string phase                  # RESET, SETTLE, ARM, PREP, EXCITE, RECOVER, DISARM, RESULT, PAUSED, WAIT_STATE, DONE
string event                  # plan_start, run_start, phase, abort, run_end, pause, resume, plan_end, info
string status                 # run_end: ok / aborted / takeover / failed
string reason
string params_json            # JSON object with the run parameters (run_start) or event details
