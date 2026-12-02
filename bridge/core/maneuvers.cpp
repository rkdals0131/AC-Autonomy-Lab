#include "maneuvers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ac_exp {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double clamp01(double v) { return std::clamp(v, 0.0, 1.0); }
double clamp_steer(double v) { return std::clamp(v, -1.0, 1.0); }

class ParamError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void require(bool cond, const std::string& msg) {
    if (!cond) throw ParamError(msg);
}
}  // namespace

// ------------------------------- VehicleSample -------------------------------

double VehicleSample::speed() const { return std::hypot(vx, vy); }

double VehicleSample::sideslip(double min_speed) const {
    if (std::abs(vx) < min_speed) return 0.0;
    return std::atan2(vy, std::abs(vx));
}

VehicleParams vehicle_params_from(const ControllerConfig& c) {
    VehicleParams vp{};
    vp.wheelbase_m = c.wheelbase_m;
    vp.max_wheel_steer_rad = c.max_wheel_steer_deg * kDegToRad;
    vp.gear_count = c.gear_count;
    vp.auto_shift = c.auto_shift;
    vp.shift_up_rpm = c.shift_up_rpm;
    vp.shift_down_rpm = c.shift_down_rpm;
    return vp;
}

// ------------------------------- RouteTracker -------------------------------

double RouteTracker::steer_to_point(const VehicleSample& s, const Vec2& target, double cte) const {
    const double alpha = wrap_pi(std::atan2(target.y - s.y, target.x - s.x) - s.yaw);
    const double dist = std::max(0.5, std::hypot(target.x - s.x, target.y - s.y));
    const double delta_pp = std::atan2(2.0 * vp_.wheelbase_m * std::sin(alpha), dist);
    const double delta_ct = std::atan2(-cfg_.cte_gain * cte, std::abs(s.vx) + 1.5);
    const double max_d = std::max(1e-3, vp_.max_wheel_steer_rad);
    const double delta = std::clamp(delta_pp + delta_ct, -max_d, max_d);
    return clamp_steer(delta / max_d);
}

double RouteTracker::steer(const Route& route, const VehicleSample& s, RouteProjection* proj) const {
    const RouteProjection pr = route.project({s.x, s.y});
    if (proj) *proj = pr;
    const double ld = std::clamp(cfg_.lookahead_min_m + cfg_.lookahead_gain_s * std::abs(s.vx), cfg_.lookahead_min_m,
                                 cfg_.lookahead_max_m);
    return steer_to_point(s, route.point_at(pr.s + ld), pr.cte);
}

double RouteTracker::steer_polyline(const std::vector<Vec2>& pts, bool closed, const VehicleSample& s, size_t* hint,
                                    double* cte_out, double* heading_out) const {
    const size_t n = pts.size();
    if (n < 2) return 0.0;
    auto wrap_idx = [&](long long i) -> size_t {
        if (closed) {
            long long m = i % static_cast<long long>(n);
            if (m < 0) m += static_cast<long long>(n);
            return static_cast<size_t>(m);
        }
        return static_cast<size_t>(std::clamp<long long>(i, 0, static_cast<long long>(n) - 1));
    };
    size_t best = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    // Local forward window first (the skidpad centerline crosses itself), global search as fallback.
    if (hint && *hint < n) {
        for (long long off = -8; off <= 40; ++off) {
            const long long raw = static_cast<long long>(*hint) + off;
            if (!closed && (raw < 0 || raw >= static_cast<long long>(n))) continue;
            const size_t i = wrap_idx(raw);
            const double d2 = (pts[i].x - s.x) * (pts[i].x - s.x) + (pts[i].y - s.y) * (pts[i].y - s.y);
            if (d2 < best_d2) {
                best_d2 = d2;
                best = i;
            }
        }
    }
    if (!(best_d2 <= 25.0)) {
        best_d2 = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            const double d2 = (pts[i].x - s.x) * (pts[i].x - s.x) + (pts[i].y - s.y) * (pts[i].y - s.y);
            // Prefer points whose direction matches the car's heading (figure-8 crossings).
            const size_t j = (i + 1 < n) ? i + 1 : (closed ? 0 : i);
            const size_t k = (j == i && i > 0) ? i - 1 : i;
            const double h = (j != i) ? std::atan2(pts[j].y - pts[i].y, pts[j].x - pts[i].x)
                                      : std::atan2(pts[i].y - pts[k].y, pts[i].x - pts[k].x);
            const double penalty = std::abs(wrap_pi(h - s.yaw)) > kPi / 2.0 ? 400.0 : 0.0;
            if (d2 + penalty < best_d2) {
                best_d2 = d2 + penalty;
                best = i;
            }
        }
    }
    if (hint) *hint = best;
    const size_t nxt = wrap_idx(static_cast<long long>(best) + 1);
    const size_t prv = wrap_idx(static_cast<long long>(best) - 1);
    const Vec2& a = pts[nxt != best ? best : prv];
    const Vec2& b = pts[nxt != best ? nxt : best];
    const double heading = std::atan2(b.y - a.y, b.x - a.x);
    const double cte = -std::sin(heading) * (s.x - pts[best].x) + std::cos(heading) * (s.y - pts[best].y);
    if (cte_out) *cte_out = cte;
    if (heading_out) *heading_out = heading;

    const double ld = std::clamp(cfg_.lookahead_min_m + cfg_.lookahead_gain_s * std::abs(s.vx), cfg_.lookahead_min_m,
                                 cfg_.lookahead_max_m);
    size_t idx = best;
    double acc = 0.0;
    for (size_t step = 0; step < n; ++step) {
        const size_t next = wrap_idx(static_cast<long long>(idx) + 1);
        if (next == idx) break;
        acc += std::hypot(pts[next].x - pts[idx].x, pts[next].y - pts[idx].y);
        idx = next;
        if (acc >= ld) break;
    }
    Vec2 target = pts[idx];
    if (acc < ld && !closed) {
        // Past the end of an open polyline: extend along the last heading.
        const double extra = ld - acc;
        target = {target.x + std::cos(heading) * extra, target.y + std::sin(heading) * extra};
    }
    return steer_to_point(s, target, cte);
}

void RouteTracker::speed(double v_ref, double v, double dt, double* throttle, double* brake) {
    const double err = v_ref - v;
    const double prev = integ_;
    if (dt > 0.0 && dt < 0.2) {
        integ_ = std::clamp(integ_ + err * dt, -cfg_.speed_integral_limit, cfg_.speed_integral_limit);
    }
    double u = cfg_.speed_kp * err + cfg_.speed_ki * integ_;
    const double min_u = -1.0 / std::max(1e-3, cfg_.brake_scale);
    if ((u > cfg_.max_throttle && err > 0.0) || (u < min_u && err < 0.0)) {
        integ_ = prev;  // anti-windup: no integration while saturated
        u = cfg_.speed_kp * err + cfg_.speed_ki * integ_;
    }
    if (u >= 0.0) {
        *throttle = std::clamp(u, 0.0, cfg_.max_throttle);
        *brake = 0.0;
    } else {
        *throttle = 0.0;
        *brake = clamp01(-u * cfg_.brake_scale);
    }
}

int32_t RouteTracker::gear(int32_t current_gear, double rpm, bool want_motion) const {
    if (vp_.auto_shift && vp_.gear_count > 1) {
        if (current_gear <= 0 && want_motion) return 1;
        if (current_gear >= 1 && current_gear < vp_.gear_count && rpm >= vp_.shift_up_rpm) return current_gear + 1;
        if (current_gear > 1 && rpm > 100.0 && rpm <= vp_.shift_down_rpm) return current_gear - 1;
        return -2;
    }
    if (current_gear <= 0 && want_motion) return 1;
    return -2;
}

double RouteTracker::steer_for_curvature(double curvature) const {
    const double max_d = std::max(1e-3, vp_.max_wheel_steer_rad);
    return clamp_steer(std::atan(vp_.wheelbase_m * curvature) / max_d);
}

// ------------------------------- Signals -------------------------------

double chirp_phase(double t, double f0, double f1, double duration, bool log_sweep) {
    if (duration <= 0.0) return 2.0 * kPi * f0 * t;
    if (!log_sweep || std::abs(f1 - f0) < 1e-12 || f0 <= 0.0 || f1 <= 0.0) {
        return 2.0 * kPi * (f0 * t + 0.5 * (f1 - f0) / duration * t * t);
    }
    const double k = std::pow(f1 / f0, 1.0 / duration);
    return 2.0 * kPi * f0 * (std::pow(k, t) - 1.0) / std::log(k);
}

double taper_window(double t, double duration, double taper_s) {
    if (t < 0.0 || t > duration) return 0.0;
    if (taper_s <= 0.0) return 1.0;
    const double tp = std::min(taper_s, 0.5 * duration);
    if (t < tp) return 0.5 * (1.0 - std::cos(kPi * t / tp));
    if (t > duration - tp) return 0.5 * (1.0 - std::cos(kPi * (duration - t) / tp));
    return 1.0;
}

std::vector<double> multisine_frequencies(double f_min, double f_max, int n, double period_s) {
    std::vector<double> out;
    if (n <= 0 || period_s <= 0.0 || f_max <= 0.0) return out;
    const double df = 1.0 / period_s;
    const double lo = std::max(df, f_min);
    const double hi = std::max(lo, f_max);
    for (int i = 0; i < n; ++i) {
        const double f = (n == 1) ? lo : lo * std::pow(hi / lo, static_cast<double>(i) / (n - 1));
        const double snapped = std::max(1.0, std::round(f / df)) * df;
        if (out.empty() || snapped > out.back() + 0.5 * df) out.push_back(snapped);
    }
    return out;
}

std::vector<int8_t> prbs_sequence(int order, uint32_t seed) {
    // Maximal-length Fibonacci LFSR taps (polynomial exponents).
    static const std::vector<std::vector<int>> kTaps = {
        {},           {},           {},           {3, 2},          {4, 3},          {5, 3},
        {6, 5},       {7, 6},       {8, 6, 5, 4}, {9, 5},          {10, 7},         {11, 9},
        {12, 11, 10, 4}, {13, 12, 11, 8}, {14, 13, 12, 2}, {15, 14},
    };
    std::vector<int8_t> out;
    if (order < 3 || order > 15) return out;
    const uint32_t mask = (1u << order) - 1u;
    uint32_t lfsr = seed & mask;
    if (lfsr == 0) lfsr = 1;
    const size_t len = static_cast<size_t>(mask);
    out.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        out.push_back((lfsr & 1u) ? int8_t{1} : int8_t{-1});
        uint32_t bit = 0;
        for (int tap : kTaps[static_cast<size_t>(order)]) bit ^= (lfsr >> (order - tap)) & 1u;
        lfsr = (lfsr >> 1) | (bit << (order - 1));
    }
    return out;
}

Multisine::Multisine(const std::vector<double>& freqs, double peak, bool schroeder, uint32_t seed, double period_s)
    : freqs_(freqs) {
    const size_t n = freqs_.size();
    phases_.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 2.0 * kPi);
    for (size_t k = 0; k < n; ++k) {
        phases_[k] = schroeder ? -kPi * static_cast<double>(k + 1) * static_cast<double>(k) / static_cast<double>(n)
                               : uni(rng);
    }
    // Normalize to the requested peak over one period.
    double max_abs = 0.0;
    const double fmax = freqs_.empty() ? 1.0 : freqs_.back();
    const int samples = std::max(4000, static_cast<int>(period_s * fmax * 64.0));
    for (int i = 0; i < samples; ++i) {
        const double t = period_s * i / samples;
        double v = 0.0;
        for (size_t k = 0; k < n; ++k) v += std::sin(2.0 * kPi * freqs_[k] * t + phases_[k]);
        max_abs = std::max(max_abs, std::abs(v));
    }
    scale_ = max_abs > 1e-9 ? peak / max_abs : 0.0;
}

double Multisine::value(double t) const {
    double v = 0.0;
    for (size_t k = 0; k < freqs_.size(); ++k) v += std::sin(2.0 * kPi * freqs_[k] * t + phases_[k]);
    return scale_ * v;
}

// ------------------------------- Maneuver base -------------------------------

double Maneuver::speed_ref(double) const { return prep_speed_; }

double Maneuver::num(const nlohmann::json& p, const char* key, double def) {
    double v = def;
    if (p.contains(key) && !p[key].is_null()) {
        require(p[key].is_number(), std::string("param '") + key + "' must be a number");
        v = p[key].get<double>();
    }
    require(std::isfinite(v), std::string("param '") + key + "' must be finite");
    resolved_[key] = v;
    return v;
}

std::string Maneuver::str(const nlohmann::json& p, const char* key, const std::string& def) {
    std::string v = def;
    if (p.contains(key) && !p[key].is_null()) {
        require(p[key].is_string(), std::string("param '") + key + "' must be a string");
        v = p[key].get<std::string>();
    }
    resolved_[key] = v;
    return v;
}

bool Maneuver::flag(const nlohmann::json& p, const char* key, bool def) {
    bool v = def;
    if (p.contains(key) && !p[key].is_null()) {
        require(p[key].is_boolean(), std::string("param '") + key + "' must be true/false");
        v = p[key].get<bool>();
    }
    resolved_[key] = v;
    return v;
}

namespace {

// Shared handling for excitations around the PREP trim (steer or throttle channel).
struct TrimExcitation {
    std::string channel = "steer";
    std::string throttle_mode = "hold_speed";
    double feedback_fraction = 0.0;

    DriveOutput compose(const ExciteInput& in, double sig) const {
        DriveOutput d{};
        d.gear = kGearAuto;
        if (channel == "throttle") {
            d.steer = in.fb_steer;
            d.throttle = clamp01(in.trim_throttle + sig);
            d.brake = 0.0;
            return d;
        }
        d.steer = clamp_steer(in.trim_steer + sig + feedback_fraction * (in.fb_steer - in.trim_steer));
        if (throttle_mode == "trim") {
            d.throttle = clamp01(in.trim_throttle);
            d.brake = 0.0;
        } else {
            d.throttle = in.hold_throttle;
            d.brake = in.hold_brake;
        }
        return d;
    }
};

class TrimManeuver : public Maneuver {
protected:
    void read_common(const nlohmann::json& p, double default_ff, bool allow_throttle_channel) {
        prep_speed_ = num(p, "speed_mps", 8.0);
        require(prep_speed_ >= 1.0, "speed_mps must be >= 1 m/s for excitations around a trim");
        max_requested_speed_ = prep_speed_;
        trim_.feedback_fraction = num(p, "feedback_fraction", default_ff);
        require(trim_.feedback_fraction >= 0.0 && trim_.feedback_fraction <= 1.0, "feedback_fraction must be in [0, 1]");
        trim_.throttle_mode = str(p, "throttle_mode", "hold_speed");
        require(trim_.throttle_mode == "hold_speed" || trim_.throttle_mode == "trim",
                "throttle_mode must be 'hold_speed' or 'trim'");
        if (allow_throttle_channel) {
            trim_.channel = str(p, "channel", "steer");
            require(trim_.channel == "steer" || trim_.channel == "throttle", "channel must be 'steer' or 'throttle'");
        }
        pre_s_ = num(p, "pre_s", 0.5);
        post_s_ = num(p, "post_s", 1.0);
        require(pre_s_ >= 0.0 && post_s_ >= 0.0, "pre_s/post_s must be >= 0");
    }
    double amplitude(const nlohmann::json& p, double def) {
        const double a = num(p, "amplitude_norm", def);
        require(std::abs(a) <= 1.0, "amplitude_norm must be within [-1, 1]");
        return a;
    }
    ExciteOutput finish(const ExciteInput& in, double sig, double total) const {
        ExciteOutput o{};
        o.signal = sig;
        o.cmd = trim_.compose(in, sig);
        if (in.t >= total) {
            o.done = true;
            o.end_reason = "complete";
        }
        return o;
    }

    TrimExcitation trim_{};
    double pre_s_ = 0.5;
    double post_s_ = 1.0;
};

class StepSteer final : public TrimManeuver {
public:
    explicit StepSteer(const nlohmann::json& p) {
        type_ = "step_steer";
        read_common(p, 0.0, false);
        amp_ = amplitude(p, 0.1);
        hold_s_ = num(p, "hold_s", 2.0);
        ramp_s_ = num(p, "ramp_s", 0.05);
        release_ = flag(p, "release", true);
        require(hold_s_ > 0.0 && ramp_s_ >= 0.0, "hold_s must be > 0, ramp_s >= 0");
        total_ = pre_s_ + hold_s_ + (release_ ? post_s_ : 0.0);
        max_duration_ = total_ + 5.0;
    }
    ExciteOutput step(const ExciteInput& in) override {
        const double u = in.t - pre_s_;
        double sig = 0.0;
        if (u >= 0.0) {
            sig = amp_ * (ramp_s_ > 0.0 ? std::min(1.0, u / ramp_s_) : 1.0);
            if (release_ && u > hold_s_) {
                const double v = u - hold_s_;
                sig = amp_ * (ramp_s_ > 0.0 ? std::max(0.0, 1.0 - v / ramp_s_) : 0.0);
            }
        }
        return finish(in, sig, total_);
    }

private:
    double amp_ = 0.1, hold_s_ = 2.0, ramp_s_ = 0.05, total_ = 0.0;
    bool release_ = true;
};

class RampSteer final : public TrimManeuver {
public:
    explicit RampSteer(const nlohmann::json& p) {
        type_ = "ramp_steer";
        read_common(p, 0.0, false);
        rate_ = num(p, "rate_norm_per_s", 0.03);
        max_steer_ = num(p, "max_steer_norm", 0.5);
        hold_s_ = num(p, "hold_s", 1.0);
        dir_ = str(p, "direction", "auto");
        require(rate_ > 0.0 && rate_ <= 2.0, "rate_norm_per_s must be in (0, 2]");
        require(max_steer_ > 0.0 && max_steer_ <= 1.0, "max_steer_norm must be in (0, 1]");
        require(dir_ == "auto" || dir_ == "left" || dir_ == "right", "direction must be auto/left/right");
        max_duration_ = pre_s_ + 2.0 / rate_ + hold_s_ + 5.0;
    }
    ExciteOutput step(const ExciteInput& in) override {
        if (sign_ == 0.0) {
            if (dir_ == "left") sign_ = 1.0;
            else if (dir_ == "right") sign_ = -1.0;
            else sign_ = (in.trim_steer < -0.02) ? -1.0 : 1.0;  // tighten the current turn
        }
        const double u = std::max(0.0, in.t - pre_s_);
        double target = in.trim_steer + sign_ * rate_ * u;
        target = std::clamp(target, -max_steer_, max_steer_);
        const double sig = target - in.trim_steer;
        ExciteOutput o = finish(in, sig, std::numeric_limits<double>::infinity());
        const bool at_max = std::abs(target) >= max_steer_ - 1e-9;
        if (at_max) {
            if (reached_t_ < 0.0) reached_t_ = in.t;
            if (in.t - reached_t_ >= hold_s_) {
                o.done = true;
                o.end_reason = "complete";
            }
        }
        return o;
    }

private:
    double rate_ = 0.03, max_steer_ = 0.5, hold_s_ = 1.0, sign_ = 0.0, reached_t_ = -1.0;
    std::string dir_ = "auto";
};

class Chirp final : public TrimManeuver {
public:
    explicit Chirp(const nlohmann::json& p) {
        type_ = "chirp";
        read_common(p, 0.25, true);
        amp_ = amplitude(p, 0.05);
        f0_ = num(p, "f0_hz", 0.2);
        f1_ = num(p, "f1_hz", 3.0);
        dur_ = num(p, "duration_s", 20.0);
        taper_ = num(p, "taper_s", 1.0);
        log_ = str(p, "sweep", "log") == "log";
        require(f0_ > 0.0 && f1_ > 0.0 && dur_ > 0.0, "chirp needs f0_hz, f1_hz, duration_s > 0");
        require(f1_ <= 20.0, "f1_hz must be <= 20 Hz (command rate)");
        total_ = pre_s_ + dur_ + post_s_;
        max_duration_ = total_ + 5.0;
    }
    ExciteOutput step(const ExciteInput& in) override {
        const double u = in.t - pre_s_;
        const double sig = amp_ * taper_window(u, dur_, taper_) * std::sin(chirp_phase(std::clamp(u, 0.0, dur_), f0_, f1_, dur_, log_));
        return finish(in, sig, total_);
    }

private:
    double amp_ = 0.05, f0_ = 0.2, f1_ = 3.0, dur_ = 20.0, taper_ = 1.0, total_ = 0.0;
    bool log_ = true;
};

class MultisineManeuver final : public TrimManeuver {
public:
    explicit MultisineManeuver(const nlohmann::json& p) {
        type_ = "multisine";
        read_common(p, 0.25, true);
        const double amp = amplitude(p, 0.05);
        const double fmin = num(p, "f_min_hz", 0.1);
        const double fmax = num(p, "f_max_hz", 3.0);
        const int n = static_cast<int>(num(p, "n_freqs", 12));
        period_ = num(p, "period_s", 10.0);
        const int periods = static_cast<int>(num(p, "periods", 3));
        const bool schroeder = str(p, "phase", "schroeder") == "schroeder";
        const uint32_t seed = static_cast<uint32_t>(num(p, "seed", 1));
        taper_ = num(p, "taper_s", 0.5);
        require(fmin > 0.0 && fmax > fmin && fmax <= 20.0, "multisine needs 0 < f_min_hz < f_max_hz <= 20");
        require(n >= 1 && n <= 64 && period_ > 0.0 && periods >= 1, "multisine needs n_freqs 1..64, period_s > 0, periods >= 1");
        sig_ = Multisine(multisine_frequencies(fmin, fmax, n, period_), amp, schroeder, seed, period_);
        resolved_["frequencies_hz"] = sig_.freqs();
        dur_ = period_ * periods;
        total_ = pre_s_ + dur_ + post_s_;
        max_duration_ = total_ + 5.0;
    }
    ExciteOutput step(const ExciteInput& in) override {
        const double u = in.t - pre_s_;
        const double sig = (u >= 0.0 && u <= dur_) ? taper_window(u, dur_, taper_) * sig_.value(u) : 0.0;
        return finish(in, sig, total_);
    }

private:
    Multisine sig_{};
    double period_ = 10.0, dur_ = 30.0, taper_ = 0.5, total_ = 0.0;
};

class Prbs final : public TrimManeuver {
public:
    explicit Prbs(const nlohmann::json& p) {
        type_ = "prbs";
        read_common(p, 0.25, true);
        amp_ = amplitude(p, 0.05);
        bit_s_ = num(p, "bit_s", 0.2);
        const int order = static_cast<int>(num(p, "order", 7));
        const int periods = static_cast<int>(num(p, "periods", 1));
        const uint32_t seed = static_cast<uint32_t>(num(p, "seed", 1));
        require(bit_s_ >= 0.02, "bit_s must be >= 0.02 s");
        require(order >= 3 && order <= 15, "order must be in [3, 15]");
        require(periods >= 1, "periods must be >= 1");
        seq_ = prbs_sequence(order, seed);
        dur_ = bit_s_ * static_cast<double>(seq_.size()) * periods;
        total_ = pre_s_ + dur_ + post_s_;
        max_duration_ = total_ + 5.0;
    }
    ExciteOutput step(const ExciteInput& in) override {
        const double u = in.t - pre_s_;
        double sig = 0.0;
        if (u >= 0.0 && u < dur_ && !seq_.empty()) {
            const size_t k = static_cast<size_t>(u / bit_s_) % seq_.size();
            sig = amp_ * seq_[k];
        }
        return finish(in, sig, total_);
    }

private:
    std::vector<int8_t> seq_;
    double amp_ = 0.05, bit_s_ = 0.2, dur_ = 0.0, total_ = 0.0;
};

class CoastDown final : public Maneuver {
public:
    explicit CoastDown(const nlohmann::json& p) {
        type_ = "coast_down";
        prep_speed_ = num(p, "speed_mps", 12.0);
        end_speed_ = num(p, "end_speed_mps", 2.0);
        driveline_ = str(p, "driveline", "clutch");
        max_duration_ = num(p, "max_duration_s", 60.0);
        require(prep_speed_ > end_speed_ && end_speed_ >= 0.0, "coast_down needs speed_mps > end_speed_mps >= 0");
        require(driveline_ == "clutch" || driveline_ == "neutral" || driveline_ == "in_gear",
                "driveline must be clutch/neutral/in_gear");
        max_requested_speed_ = prep_speed_;
    }
    double speed_ref(double) const override { return kNaN; }
    ExciteOutput step(const ExciteInput& in) override {
        ExciteOutput o{};
        o.cmd.steer = in.fb_steer;
        o.cmd.throttle = 0.0;
        o.cmd.brake = 0.0;
        o.cmd.clutch = driveline_ == "clutch" ? 0.0 : 1.0;
        o.cmd.gear = driveline_ == "neutral" ? 0 : -2;
        if (in.s.vx <= end_speed_) {
            o.done = true;
            o.end_reason = "end_speed";
        }
        return o;
    }

private:
    double end_speed_ = 2.0;
    std::string driveline_ = "clutch";
};

class FullThrottle final : public Maneuver {
public:
    explicit FullThrottle(const nlohmann::json& p) {
        type_ = "full_throttle";
        prep_speed_ = num(p, "start_speed_mps", 0.0);
        end_speed_ = num(p, "end_speed_mps", 14.0);
        throttle_ = num(p, "throttle", 1.0);
        max_duration_ = num(p, "max_duration_s", 20.0);
        require(end_speed_ > prep_speed_ + 0.5, "full_throttle needs end_speed_mps > start_speed_mps");
        require(throttle_ > 0.0 && throttle_ <= 1.0, "throttle must be in (0, 1]");
        max_requested_speed_ = end_speed_;
    }
    double speed_ref(double) const override { return kNaN; }
    ExciteOutput step(const ExciteInput& in) override {
        ExciteOutput o{};
        o.cmd.steer = in.fb_steer;
        o.cmd.throttle = throttle_;
        o.cmd.brake = 0.0;
        o.cmd.gear = kGearAuto;
        o.signal = throttle_;
        if (in.s.vx >= end_speed_) {
            o.done = true;
            o.end_reason = "end_speed";
        }
        return o;
    }

private:
    double end_speed_ = 14.0, throttle_ = 1.0;
};

class BrakeStep final : public Maneuver {
public:
    explicit BrakeStep(const nlohmann::json& p) {
        type_ = "brake_step";
        prep_speed_ = num(p, "speed_mps", 10.0);
        brake_ = num(p, "brake", 0.5);
        pre_s_ = num(p, "pre_s", 0.5);
        end_speed_ = num(p, "end_speed_mps", 1.0);
        max_duration_ = num(p, "max_duration_s", 15.0);
        require(prep_speed_ >= 1.0 && prep_speed_ > end_speed_, "brake_step needs speed_mps >= 1 and > end_speed_mps");
        require(brake_ > 0.0 && brake_ <= 1.0, "brake must be in (0, 1]");
        max_requested_speed_ = prep_speed_;
    }
    ExciteOutput step(const ExciteInput& in) override {
        ExciteOutput o{};
        o.cmd.steer = in.fb_steer;
        o.cmd.gear = -2;
        if (in.t < pre_s_) {
            o.cmd.throttle = in.hold_throttle;
            o.cmd.brake = in.hold_brake;
            return o;
        }
        o.cmd.throttle = 0.0;
        o.cmd.brake = brake_;
        o.signal = brake_;
        if (in.s.vx <= end_speed_) {
            o.done = true;
            o.end_reason = "end_speed";
        }
        return o;
    }

private:
    double brake_ = 0.5, pre_s_ = 0.5, end_speed_ = 1.0;
};

class SteadyStateCircle final : public Maneuver {
public:
    explicit SteadyStateCircle(const nlohmann::json& p) {
        type_ = "steady_state_circle";
        prep_speed_ = num(p, "speed_mps", 6.0);
        end_speed_ = num(p, "end_speed_mps", prep_speed_);
        rate_ = num(p, "ramp_rate_mps2", 0.15);
        pre_s_ = num(p, "pre_s", 2.0);
        hold_s_ = num(p, "hold_s", 3.0);
        stop_steer_ = num(p, "stop_at_steer_norm", 0.95);
        stop_slip_deg_ = num(p, "stop_at_sideslip_deg", 0.0);
        require(prep_speed_ >= 1.0 && end_speed_ >= 1.0, "steady_state_circle speeds must be >= 1 m/s");
        require(rate_ > 0.0, "ramp_rate_mps2 must be > 0");
        require(hold_s_ >= 0.0 && pre_s_ >= 0.0, "pre_s/hold_s must be >= 0");
        ramp_s_ = std::abs(end_speed_ - prep_speed_) / rate_;
        total_ = pre_s_ + ramp_s_ + hold_s_;
        max_duration_ = total_ + 10.0;
        max_requested_speed_ = std::max(prep_speed_, end_speed_);
    }
    double speed_ref(double t) const override {
        const double u = std::clamp(t - pre_s_, 0.0, ramp_s_);
        const double dir = end_speed_ >= prep_speed_ ? 1.0 : -1.0;
        return prep_speed_ + dir * rate_ * u;
    }
    ExciteOutput step(const ExciteInput& in) override {
        ExciteOutput o{};
        o.cmd.steer = in.fb_steer;
        o.cmd.throttle = in.hold_throttle;
        o.cmd.brake = in.hold_brake;
        o.cmd.gear = kGearAuto;
        o.signal = speed_ref(in.t);
        if (in.t >= total_) {
            o.done = true;
            o.end_reason = "complete";
        } else if (in.t > pre_s_ && stop_steer_ > 0.0 && std::abs(in.fb_steer) >= stop_steer_) {
            o.done = true;
            o.end_reason = "steer_limit";
        } else if (in.t > pre_s_ && stop_slip_deg_ > 0.0 &&
                   std::abs(in.s.sideslip(2.0)) * kRadToDeg >= stop_slip_deg_) {
            o.done = true;
            o.end_reason = "sideslip_limit";
        }
        return o;
    }

private:
    double end_speed_ = 6.0, rate_ = 0.15, pre_s_ = 2.0, hold_s_ = 3.0, stop_steer_ = 0.95, stop_slip_deg_ = 0.0;
    double ramp_s_ = 0.0, total_ = 0.0;
};

}  // namespace

std::unique_ptr<Maneuver> make_maneuver(const std::string& type, const nlohmann::json& params, std::string* error) {
    try {
        const nlohmann::json& p = params.is_object() ? params : nlohmann::json::object();
        if (type == "coast_down") return std::make_unique<CoastDown>(p);
        if (type == "full_throttle") return std::make_unique<FullThrottle>(p);
        if (type == "brake_step") return std::make_unique<BrakeStep>(p);
        if (type == "steady_state_circle") return std::make_unique<SteadyStateCircle>(p);
        if (type == "ramp_steer") return std::make_unique<RampSteer>(p);
        if (type == "step_steer") return std::make_unique<StepSteer>(p);
        if (type == "chirp") return std::make_unique<Chirp>(p);
        if (type == "multisine") return std::make_unique<MultisineManeuver>(p);
        if (type == "prbs") return std::make_unique<Prbs>(p);
        if (error) *error = "unknown maneuver type '" + type + "'";
    } catch (const std::exception& e) {
        if (error) *error = type + ": " + e.what();
    }
    return nullptr;
}

std::vector<std::string> validate_plan_maneuvers(const Plan& plan) {
    std::vector<std::string> errors;
    for (const auto& run : expand_runs(plan, 0)) {
        std::string err;
        auto m = make_maneuver(run.type, run.params, &err);
        const std::string tag = run.maneuver + " (variant " + std::to_string(run.variant) + ")";
        if (!m) {
            errors.push_back(tag + ": " + err);
            continue;
        }
        if (m->max_requested_speed() > plan.limits.max_speed_mps + 1e-9) {
            std::ostringstream ss;
            ss << tag << ": requested speed " << m->max_requested_speed() << " m/s exceeds limits.max_speed_mps "
               << plan.limits.max_speed_mps;
            errors.push_back(ss.str());
        }
        if (m->max_duration() > plan.limits.timeouts.excite_s + 1e-9) {
            std::ostringstream ss;
            ss << tag << ": maneuver duration up to " << m->max_duration() << " s exceeds limits.timeouts_s.excite "
               << plan.limits.timeouts.excite_s << " (the excite timeout would abort it)";
            errors.push_back(ss.str());
        }
    }
    return errors;
}

}  // namespace ac_exp
