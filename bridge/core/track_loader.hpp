#pragma once
#include "coord_frames.hpp"
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ac_core {

enum class ConeColor : uint8_t {
    Unknown = 0,
    Blue = 1,
    Yellow = 2,
    OrangeSmall = 3,
    OrangeLarge = 4,
};

struct TrackCone {
    uint32_t id = 0;
    ConeColor color = ConeColor::Unknown;
    Vec3 pos_enu{};
    double lat = 0.0;
    double lng = 0.0;
    double alt = 0.0;
};

struct CenterlinePoint {
    Vec3 pos_enu{};
    double width = 5.0;
    double width_l = 2.5;
    double width_r = 2.5;
    double bank = 0.0;
};

struct TrackMap {
    std::string name;
    std::string track_id;
    bool closed = false;
    double length_m = 0.0;
    bool has_projection = false;
    GeoProjection projection{};
    std::vector<TrackCone> cones;
    std::vector<CenterlinePoint> centerline;
};

// Load FSK-2026-*.json track map (RTK cones + projection + centerline).
bool load_track_map_file(const std::filesystem::path& json_path, TrackMap& out, std::string* error = nullptr);

// Search tracks_dir for a JSON matching AC track_id (case-insensitive stem match).
bool find_and_load_track_map(
    const std::filesystem::path& tracks_dir,
    const std::string& track_id,
    TrackMap& out,
    std::string* error = nullptr);

}  // namespace ac_core
