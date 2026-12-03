"""Live check of the relay's sensor timing / rig after a deploy (read-only: subscribes, never drives).

  pixi run python apps/laplab/perception_check.py [--camera C_NOSE_WIDE] [--lidar L_NOSE] [--seconds 5]

Prints:
  - /ac/sensors/config: camera_stamp ("capture" = the relay stamps the render time), mount variant, lidar keys;
  - camera stamp age: (newest /ac/vehicle/state stamp when the camera_info arrives) - (camera stamp). A
    capture-stamping relay + app give about one game frame (16.7 ms at 60 FPS) or more; an old pair gives ~0;
  - the LiDAR cloud's fields (x y z range ring time) and the span of the per-point time (scan_period_s * fov/360
    with a sweep, else 0).
Exit code 0 when the config says "capture" and the median age is at least half a frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="C_NOSE_WIDE")
    ap.add_argument("--lidar", default="L_NOSE")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=60.0)
    a = ap.parse_args(argv)

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, PointCloud2
    from std_msgs.msg import String
    from ac_msgs.msg import VehicleState

    from perception_data import cloud_to_array

    def stamp(h) -> float:
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    rclpy.init()
    node = rclpy.create_node("perception_check")
    be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    st = {"state": None, "ages": [], "cfg": None, "fields": None, "tspan": []}

    node.create_subscription(VehicleState, "/ac/vehicle/state",
                             lambda m: st.__setitem__("state", stamp(m.header)), QoSProfile(depth=10))

    def on_info(m):
        if st["state"] is not None:
            st["ages"].append(st["state"] - stamp(m.header))

    def on_cloud(m):
        st["fields"] = [f.name for f in m.fields]
        p = cloud_to_array(m)
        if len(p):
            st["tspan"].append(float(p[:, 6].max() - p[:, 6].min()))

    node.create_subscription(CameraInfo, f"/ac/camera/{a.camera}/camera_info", on_info, be)
    node.create_subscription(PointCloud2, f"/ac/lidar/{a.lidar}/points", on_cloud, be)
    node.create_subscription(String, "/ac/sensors/config", lambda m: st.__setitem__("cfg", m.data), tl)
    t_end = time.monotonic() + a.seconds
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()

    cfg = json.loads(st["cfg"]) if st["cfg"] else {}
    ages = np.array(st["ages"])
    frame = 1.0 / a.fps
    res = {
        "camera_stamp": cfg.get("camera_stamp", "(missing: old relay)"),
        "sensor_mount_variant": cfg.get("sensor_mount_variant"),
        "lidars": cfg.get("lidars"),
        "camera_frames": int(len(ages)),
        "camera_age_ms_p50": round(1e3 * float(np.median(ages)), 2) if len(ages) else None,
        "camera_age_ms_p90": round(1e3 * float(np.percentile(ages, 90)), 2) if len(ages) else None,
        "lidar_fields": st["fields"],
        "lidar_time_span_ms_p50": round(1e3 * float(np.median(st["tspan"])), 2) if st["tspan"] else None,
    }
    print(json.dumps(res, indent=1))
    ok = res["camera_stamp"] == "capture" and len(ages) > 0 and float(np.median(ages)) >= 0.5 * frame
    print("OK" if ok else "NOT OK: camera stamps are not render-time stamps (relay or app not updated?)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
