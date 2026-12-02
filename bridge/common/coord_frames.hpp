#pragma once
#include "ac_ipc_layout.hpp"
#include <algorithm>
#include <cmath>

namespace ac_core {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kGravity = 9.80665;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
};

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline double norm(const Vec3& v) {
    return std::sqrt(dot(v, v));
}

inline Vec3 normalize(const Vec3& v, const Vec3& fallback = {1.0, 0.0, 0.0}) {
    const double n = norm(v);
    if (n < 1e-12) return fallback;
    return v / n;
}

struct Quat {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct Basis3 {
    Vec3 fwd{1.0, 0.0, 0.0};   // +x in FLU
    Vec3 left{0.0, 1.0, 0.0};  // +y in FLU
    Vec3 up{0.0, 0.0, 1.0};    // +z in FLU

    Vec3 to_world(const Vec3& v_local) const {
        return fwd * v_local.x + left * v_local.y + up * v_local.z;
    }

    Vec3 to_local(const Vec3& v_world) const {
        return {dot(v_world, fwd), dot(v_world, left), dot(v_world, up)};
    }
};

struct Pose3D {
    Vec3 pos{};
    Basis3 basis{};
    Quat quat{};
};

// Verified AC <-> ROS ENU world coordinate transform:
// AC (X_ac, Y_ac, Z_ac) = (East, Up, South)
// ROS world ENU (x, y, z) = (East, North, Up) = (+X_ac, -Z_ac, +Y_ac)
inline Vec3 ac_to_enu(const double v[3]) {
    return {v[0], -v[2], v[1]};
}

inline Vec3 ac_to_enu(const Vec3& v) {
    return {v.x, -v.z, v.y};
}

inline Vec3 enu_to_ac(const Vec3& v) {
    return {v.x, v.z, -v.y};
}

// Rotation matrix R = [fwd, left, up] -> unit quaternion (x, y, z, w)
inline Quat quat_from_basis(const Basis3& b) {
    const double m00 = b.fwd.x, m01 = b.left.x, m02 = b.up.x;
    const double m10 = b.fwd.y, m11 = b.left.y, m12 = b.up.y;
    const double m20 = b.fwd.z, m21 = b.left.z, m22 = b.up.z;
    const double trace = m00 + m11 + m22;
    Quat q{};
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q.w = (m21 - m12) / s;
        q.x = 0.25 * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25 * s;
        q.z = (m12 + m21) / s;
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25 * s;
    }
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (n > 1e-12) {
        q.x /= n;
        q.y /= n;
        q.z /= n;
        q.w /= n;
    }
    return q;
}

// Intrinsic ZYX (ROS RPY: roll around +x, pitch around +y, yaw around +z)
inline Basis3 basis_from_rpy_deg(double roll_deg, double pitch_deg, double yaw_deg) {
    const double r = roll_deg * kDegToRad;
    const double p = pitch_deg * kDegToRad;
    const double y = yaw_deg * kDegToRad;
    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);

    Basis3 b{};
    b.fwd = {cy * cp, sy * cp, -sp};
    b.left = {cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr};
    b.up = {cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr};
    return b;
}

inline Quat quat_from_rpy_deg(double roll_deg, double pitch_deg, double yaw_deg) {
    return quat_from_basis(basis_from_rpy_deg(roll_deg, pitch_deg, yaw_deg));
}

inline Quat quat_multiply(const Quat& a, const Quat& b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

// Camera link (FLU: +x fwd, +y left, +z up) -> ROS optical frame (+x right, +y down, +z fwd)
inline Quat quat_flu_to_optical() {
    // Columns of R_flu_from_optical: x_opt = -y_flu, y_opt = -z_flu, z_opt = +x_flu
    Basis3 b{};
    b.fwd = {0.0, -1.0, 0.0};
    b.left = {0.0, 0.0, -1.0};
    b.up = {1.0, 0.0, 0.0};
    return quat_from_basis(b);
}

inline double yaw_from_basis(const Basis3& b) {
    return std::atan2(b.fwd.y, b.fwd.x);
}

// Construct ROS ENU base_link pose (rear-axle ground projection, right-handed FLU) from AC state.
inline Pose3D build_base_link_pose(const ac_ipc::AcStateShm& state) {
    Pose3D out{};
    const Vec3 fwd = normalize(ac_to_enu(state.look_ac), {1.0, 0.0, 0.0});
    const Vec3 up0 = normalize(ac_to_enu(state.up_ac), {0.0, 0.0, 1.0});
    const Vec3 left = normalize(cross(up0, fwd), {0.0, 1.0, 0.0});
    const Vec3 up = normalize(cross(fwd, left), {0.0, 0.0, 1.0});

    out.basis = {fwd, left, up};
    out.quat = quat_from_basis(out.basis);

    const Vec3 rl = ac_to_enu(state.wheels[2].pos_ac);
    const Vec3 rr = ac_to_enu(state.wheels[3].pos_ac);
    if (norm(rl - rr) > 0.2) {
        const double r_rl = (state.wheels[2].tyre_loaded_radius_m > 0.05f)
            ? static_cast<double>(state.wheels[2].tyre_loaded_radius_m)
            : static_cast<double>(state.wheels[2].tyre_radius_m);
        const double r_rr = (state.wheels[3].tyre_loaded_radius_m > 0.05f)
            ? static_cast<double>(state.wheels[3].tyre_loaded_radius_m)
            : static_cast<double>(state.wheels[3].tyre_radius_m);
        const double r = (r_rl > 0.05 && r_rr > 0.05) ? 0.5 * (r_rl + r_rr) : 0.22;
        out.pos = (rl + rr) * 0.5 - up * r;
    } else {
        out.pos = ac_to_enu(state.pos_ac);
    }
    return out;
}

struct GeoProjection {
    double lat0 = 35.29215989591741;
    double lng0 = 126.5745131515104;
    double alt0 = 45.0;
    double mlat = 110540.0;
    double mlng = 90861.23791785716;

    Vec3 wgs84_to_enu(double lat, double lng, double alt) const {
        return {
            (lng - lng0) * mlng,
            (lat - lat0) * mlat,
            alt - alt0,
        };
    }

    // Returns {lat_deg, lng_deg, alt_m}
    Vec3 enu_to_wgs84(const Vec3& enu) const {
        return {
            lat0 + enu.y / mlat,
            lng0 + enu.x / mlng,
            alt0 + enu.z,
        };
    }
};

}  // namespace ac_core
