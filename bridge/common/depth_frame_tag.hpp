#pragma once
// EXT(IPC-ABI): render stamp in a shared R32_FLOAT depth frame (app DEPTH_LINEARIZE_SHADER -> relay); EXT(CSP):
// the shared texture has no cross-process GPU sync, so a read may hold another render than the state announces.
// Row 0 cols 0..3 and row h-1 cols w-4..w-1: kDepthTagMagic, -(frame_id mod 2^24)-1, -(t_us >> 20)-1,
// -(t_us & 0xFFFFF)-1; t_us = paused-sim render time. Integers < 2^24 (exact float32), negative (no-return).
#include <cstdint>
#include <cstring>

namespace ac_ipc {

constexpr float kDepthTagMagic = -1234567.0f;
constexpr uint32_t kDepthTagPixels = 4;
constexpr uint64_t kDepthTagFrameMod = 1ull << 24;

struct DepthFrameTag {
    uint32_t frame_id24 = 0;   // the app's camera frame_id mod 2^24
    uint64_t t_us = 0;         // render time, paused-sim microseconds
};

enum class DepthTagResult { Absent, Ok, Torn };

inline void depth_tag_values(uint64_t frame_id, uint64_t t_us, float out[kDepthTagPixels]) {
    out[0] = kDepthTagMagic;
    out[1] = -static_cast<float>(frame_id % kDepthTagFrameMod) - 1.0f;
    out[2] = -static_cast<float>((t_us >> 20) % kDepthTagFrameMod) - 1.0f;
    out[3] = -static_cast<float>(t_us & 0xFFFFFull) - 1.0f;
}

inline void write_depth_frame_tag(float* depth, uint32_t w, uint32_t h, uint64_t frame_id, uint64_t t_us) {
    if (!depth || w < kDepthTagPixels || h < 2) return;
    float v[kDepthTagPixels];
    depth_tag_values(frame_id, t_us, v);
    std::memcpy(depth, v, sizeof(v));
    std::memcpy(depth + static_cast<size_t>(h) * w - kDepthTagPixels, v, sizeof(v));
}

inline bool decode_tag_at(const float* p, DepthFrameTag& out) {
    if (p[0] != kDepthTagMagic) return false;
    for (uint32_t k = 1; k < kDepthTagPixels; ++k) {
        if (!(p[k] <= -1.0f) || p[k] != static_cast<float>(static_cast<int64_t>(p[k]))) return false;
    }
    out.frame_id24 = static_cast<uint32_t>(-p[1] - 1.0f);
    out.t_us = (static_cast<uint64_t>(-p[2] - 1.0f) << 20) | static_cast<uint64_t>(-p[3] - 1.0f);
    return true;
}

// Restores the tag pixels from the row next to them. Torn: the two copies differ.
inline DepthTagResult read_depth_frame_tag(float* depth, uint32_t w, uint32_t h, DepthFrameTag& out) {
    if (!depth || w < kDepthTagPixels || h < 2) return DepthTagResult::Absent;
    float* top = depth;
    float* bot = depth + static_cast<size_t>(h) * w - kDepthTagPixels;
    DepthFrameTag a{}, b{};
    const bool ha = decode_tag_at(top, a);
    const bool hb = decode_tag_at(bot, b);
    if (!ha && !hb) return DepthTagResult::Absent;
    std::memcpy(top, top + w, kDepthTagPixels * sizeof(float));
    std::memcpy(bot, bot - w, kDepthTagPixels * sizeof(float));
    if (!(ha && hb) || a.frame_id24 != b.frame_id24 || a.t_us != b.t_us) return DepthTagResult::Torn;
    out = a;
    return DepthTagResult::Ok;
}

struct DepthStampTracker {
    uint64_t last_content_us = 0;
    uint64_t same = 0, newer = 0, older = 0, other = 0, repeats = 0, torn = 0, absent = 0;
    double offset_sum_ms = 0.0;

    void reset() { last_content_us = 0; }
    uint64_t tagged() const { return same + newer + older + other; }
    double mean_offset_ms() const { return tagged() ? offset_sum_ms / static_cast<double>(tagged()) : 0.0; }

    // false: drop the read (torn, or a render already used). Untagged: the announced time.
    bool stamp(float* depth, uint32_t w, uint32_t h, uint64_t announced_frame_id, uint64_t announced_us,
               uint64_t& out_us) {
        DepthFrameTag tag{};
        const auto r = read_depth_frame_tag(depth, w, h, tag);
        if (r == DepthTagResult::Torn) {
            torn += 1;
            return false;
        }
        if (r == DepthTagResult::Absent) {
            absent += 1;
            out_us = announced_us;
            return true;
        }
        if (tag.t_us <= last_content_us && tag.t_us + 1000000 > last_content_us) {
            repeats += 1;
            return false;
        }
        last_content_us = tag.t_us;
        const int64_t d = static_cast<int64_t>(tag.frame_id24) -
                          static_cast<int64_t>(announced_frame_id % kDepthTagFrameMod);
        (d == 0 ? same : d == 1 ? newer : d == -1 ? older : other) += 1;
        offset_sum_ms += 1e-3 * (static_cast<double>(tag.t_us) - static_cast<double>(announced_us));
        out_us = tag.t_us;
        return true;
    }
};

}  // namespace ac_ipc
