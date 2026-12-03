#pragma once
// Maps the relay's host clock (Windows QPC in ns, ac_win::now_qpc_ns) onto the clock of the state
// producer (the in-game CSP Lua app or mock_ac), so the host can stamp commands in a clock the
// producer can compare with its own "now".
//
// Why: CSP Lua cannot call Win32 through ffi.C, so the in-game app has no QPC; its nowQpcNs() falls
// back to os.preciseClock() * 1e9, whose origin is the AC process start (measured offset to host QPC:
// 316763 s in lat_game2). A command stamped with host QPC therefore always looked like it came from
// the future and the Lua command-age check was skipped / meaningless.
//
// Estimation: every new state frame carries the producer's write time (AcStateShm.qpc_ns). When the
// host reads that frame at host time h, h - producer_ns = offset + read_lag with read_lag >= 0, so the
// minimum over recent frames converges to the offset (error = smallest read lag, < 1 ms with the relay's
// 1 ms poll). A sliding two-bucket minimum (window 1-2 s) tracks slow drift; a new producer session
// (script reload, game restart, mock restart) resets the estimate because its clock origin may change.
// Mapping a host time through offset + lag makes the stamp slightly OLDER than the true producer time,
// so the producer's age check errs on the strict side by at most the read lag.

#include <cstdint>
#include <limits>

namespace ac_core {

class ProducerClock {
public:
    explicit ProducerClock(uint64_t bucket_ns = 1000000000ULL) : bucket_ns_(bucket_ns) {}

    // One new state frame: host read time and the producer's own write stamp for that frame.
    void observe(uint64_t session_id, uint64_t host_ns, uint64_t producer_ns) {
        if (producer_ns == 0) return;
        if (!has_session_ || session_id != session_id_) {
            reset();
            session_id_ = session_id;
            has_session_ = true;
        }
        const int64_t sample = static_cast<int64_t>(host_ns - producer_ns);
        if (bucket_start_ns_ == 0) bucket_start_ns_ = host_ns;
        if (host_ns - bucket_start_ns_ >= bucket_ns_) {
            // Roll: the finished bucket becomes "previous"; an empty current bucket keeps the old estimate.
            prev_min_ = cur_min_;
            cur_min_ = kNone;
            bucket_start_ns_ = host_ns;
        }
        if (sample < cur_min_) cur_min_ = sample;
        ++samples_;
    }

    void reset() {
        has_session_ = false;
        session_id_ = 0;
        bucket_start_ns_ = 0;
        prev_min_ = kNone;
        cur_min_ = kNone;
        samples_ = 0;
    }

    bool valid() const { return samples_ > 0; }

    // host - producer clock offset (ns); 0 if not valid.
    int64_t offset_ns() const {
        if (!valid()) return 0;
        return prev_min_ < cur_min_ ? prev_min_ : cur_min_;
    }

    // Host time expressed in the producer's clock; 0 (= "no stamp") while no frame was seen or the
    // mapped value would not be positive.
    uint64_t to_producer(uint64_t host_ns) const {
        if (!valid()) return 0;
        const int64_t p = static_cast<int64_t>(host_ns) - offset_ns();
        return p > 0 ? static_cast<uint64_t>(p) : 0;
    }

private:
    static constexpr int64_t kNone = std::numeric_limits<int64_t>::max();
    uint64_t bucket_ns_;
    bool has_session_ = false;
    uint64_t session_id_ = 0;
    uint64_t bucket_start_ns_ = 0;
    int64_t prev_min_ = kNone;
    int64_t cur_min_ = kNone;
    uint64_t samples_ = 0;
};

// The producer-side rule (ac_autonomy_bridge.lua processDriveCommands, mock_ac): age of a command stamp
// in the producer's own clock. A stamp clearly in the future means it was made for another clock domain
// (e.g. before a script reload changed the clock origin): treat it as stale.
constexpr double kStampFutureToleranceMs = 50.0;

inline double stamp_age_ms(uint64_t producer_now_ns, uint64_t stamp_ns) {
    const double age = static_cast<double>(static_cast<int64_t>(producer_now_ns - stamp_ns)) * 1e-6;
    if (age < -kStampFutureToleranceMs) return std::numeric_limits<double>::infinity();
    return age < 0.0 ? 0.0 : age;
}

}  // namespace ac_core
