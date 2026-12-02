#include "track_loader.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <nlohmann/json.hpp>

namespace ac_core {
namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

ConeColor parse_side_color(const std::string& side) {
    const std::string s = to_lower_ascii(side);
    if (s == "left" || s == "blue") return ConeColor::Blue;
    if (s == "right" || s == "yellow") return ConeColor::Yellow;
    if (s == "center" || s == "orange_large" || s == "big_orange") return ConeColor::OrangeLarge;
    if (s == "orange" || s == "orange_small") return ConeColor::OrangeSmall;
    return ConeColor::Unknown;
}

}  // namespace

bool load_track_map_file(const std::filesystem::path& json_path, TrackMap& out, std::string* error) {
    std::ifstream in(json_path);
    if (!in.is_open()) {
        if (error) *error = "Cannot open track JSON: " + json_path.string();
        return false;
    }
    nlohmann::json root;
    try {
        in >> root;
    } catch (const std::exception& e) {
        if (error) *error = std::string("JSON parse error: ") + e.what();
        return false;
    }

    out = TrackMap{};
    out.track_id = json_path.stem().string();
    out.name = root.value("name", out.track_id);

    if (root.contains("projection") && root["projection"].is_object()) {
        const auto& p = root["projection"];
        out.projection.lat0 = p.value("lat0", out.projection.lat0);
        out.projection.lng0 = p.value("lng0", out.projection.lng0);
        out.projection.mlat = p.value("mlat", out.projection.mlat);
        out.projection.mlng = p.value("mlng", out.projection.mlng);
        out.has_projection = true;
    }

    if (root.contains("centerline") && root["centerline"].is_object()) {
        const auto& cl = root["centerline"];
        out.closed = cl.value("closed", false);
        out.length_m = cl.value("length_m", 0.0);
        if (cl.contains("points") && cl["points"].is_array()) {
            out.centerline.reserve(cl["points"].size());
            for (const auto& pt : cl["points"]) {
                CenterlinePoint cp{};
                cp.pos_enu.x = pt.value("x", 0.0);
                cp.pos_enu.y = pt.value("y", 0.0);
                cp.pos_enu.z = pt.value("z", 0.0);
                cp.width = pt.value("width", 5.0);
                cp.width_l = pt.value("widthL", cp.width * 0.5);
                cp.width_r = pt.value("widthR", cp.width * 0.5);
                cp.bank = pt.value("bank", 0.0);
                out.centerline.push_back(cp);
            }
        }
    }

    // Determine alt0 from cone altitudes vs centerline z if present so cone z aligns with road z.
    if (root.contains("cones") && root["cones"].is_array() && !root["cones"].empty()) {
        double alt_sum = 0.0;
        size_t alt_cnt = 0;
        for (const auto& c : root["cones"]) {
            if (c.contains("alt") && c["alt"].is_number()) {
                alt_sum += c["alt"].get<double>();
                ++alt_cnt;
            }
        }
        double mean_cl_z = 0.0;
        if (!out.centerline.empty()) {
            for (const auto& cp : out.centerline) mean_cl_z += cp.pos_enu.z;
            mean_cl_z /= static_cast<double>(out.centerline.size());
        }
        if (alt_cnt > 0) {
            out.projection.alt0 = (alt_sum / static_cast<double>(alt_cnt)) - mean_cl_z;
        }

        out.cones.reserve(root["cones"].size());
        uint32_t fallback_id = 1;
        for (const auto& c : root["cones"]) {
            TrackCone tc{};
            tc.id = c.value("id", fallback_id++);
            tc.color = parse_side_color(c.value("side", "unknown"));
            tc.lat = c.value("lat", out.projection.lat0);
            tc.lng = c.value("lng", out.projection.lng0);
            tc.alt = c.value("alt", out.projection.alt0);
            if (c.contains("x") && c.contains("y")) {
                tc.pos_enu.x = c["x"].get<double>();
                tc.pos_enu.y = c["y"].get<double>();
                tc.pos_enu.z = c.value("z", 0.0);
            } else {
                tc.pos_enu = out.projection.wgs84_to_enu(tc.lat, tc.lng, tc.alt);
            }
            out.cones.push_back(tc);
        }
    }

    return true;
}

bool find_and_load_track_map(
    const std::filesystem::path& tracks_dir,
    const std::string& track_id,
    TrackMap& out,
    std::string* error) {
    if (track_id.empty() || !std::filesystem::exists(tracks_dir)) {
        if (error) *error = "Track directory missing or track_id empty";
        return false;
    }
    const std::string target = to_lower_ascii(track_id);
    for (const auto& entry : std::filesystem::directory_iterator(tracks_dir)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
        if (to_lower_ascii(entry.path().stem().string()) == target) {
            return load_track_map_file(entry.path(), out, error);
        }
    }
    if (error) *error = "No track JSON matching track_id=" + track_id;
    return false;
}

}  // namespace ac_core
