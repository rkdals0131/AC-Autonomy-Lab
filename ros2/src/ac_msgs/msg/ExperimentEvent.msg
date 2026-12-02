# Run/phase markers from ac_experiments/experiment_runner for slicing MCAP recordings.
std_msgs/Header header        # stamp = header stamp of the latest /ac/vehicle/state (AC sim clock, same as /clock)
string session
string plan
string run_id                 # session-unique, e.g. "r00012"; empty for plan-level events
uint32 plan_pass              # pass over the expanded plan (not "pass": a Python keyword breaks the generated module)
int32 slot                    # index in the expanded run list of the pass; -1 for plan-level events
string maneuver               # plan entry name
string maneuver_type
uint32 variant
uint32 repetition
uint32 attempt
string phase                  # INIT, WAIT_STATE, RESET, ARM, PREP, EXCITE, RECOVER, DISARM, PAUSED, WAIT_UNPAUSE, DONE
string event                  # session_start, run_start, phase_start, reset_*, armed, transfer_*, excite_start,
                              # excite_end, abort, run_end, paused, resumed, gave_up, pass_start, plan_done, ...
string status                 # run_end: ok / aborted / interrupted / takeover / reset_failed
string reason
string data_json              # JSON object with event details (run_start: resolved maneuver params)
