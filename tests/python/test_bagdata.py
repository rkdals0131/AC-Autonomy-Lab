"""apps/laplab/bagdata.py: reads MCAP (zstd_fast preset, as recorded) and sqlite3 bags to the same frame arrays."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import bagdata  # noqa: E402

HAVE_ROS = all(importlib.util.find_spec(m) is not None for m in ("rosbag2_py", "rclpy", "ac_msgs", "nav_msgs"))

TOPICS = {"/ac/ground_truth/ego/odom": "nav_msgs/msg/Odometry", "/ac/vehicle/state": "ac_msgs/msg/VehicleState",
          "/ac/wheels/state": "ac_msgs/msg/WheelState", "/ac/drive/command": "ac_msgs/msg/DriveCommand",
          "/ac/drive/state": "ac_msgs/msg/DriveState"}
N = 50


def _relay_messages():
    """(topic, msg, receive stamp ns) like the relay publishes: one odom/state/wheels triple per frame, commands
    and drive state in between (one frame lost from /ac/wheels/state)."""
    from ac_msgs.msg import DriveCommand, DriveState, VehicleState, WheelState
    from nav_msgs.msg import Odometry
    out = []
    t0 = 1_700_000_000_000_000_000
    for k in range(N):
        sim_ns = 5_000_000_000 + k * 3_333_333
        rx = t0 + k * 3_400_000
        sec, nsec = divmod(sim_ns, 1_000_000_000)
        c = DriveCommand()
        c.steering, c.throttle, c.brake = 0.01 * k, 0.5, 0.0
        out.append(("/ac/drive/command", c, rx - 1_000_000))
        d = DriveState()
        d.armed, d.epoch = k > 10, 3
        out.append(("/ac/drive/state", d, rx - 500_000))
        o = Odometry()
        o.header.stamp.sec, o.header.stamp.nanosec = sec, nsec
        o.pose.pose.position.x, o.pose.pose.position.y = 0.1 * k, -0.05 * k
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = np.sin(0.01 * k), np.cos(0.01 * k)
        o.twist.twist.linear.x, o.twist.twist.angular.z = 10.0 + k, 0.02 * k
        out.append(("/ac/ground_truth/ego/odom", o, rx))
        v = VehicleState()
        v.header = o.header
        v.steering_deg_applied, v.throttle_applied, v.gear, v.rpm = 1.5 * k, 0.5, 2, 4000.0 + k
        v.acceleration_base_mps2 = [0.1 * k, 0.2, 9.8]
        out.append(("/ac/vehicle/state", v, rx + 10_000))
        if k != 7:
            w = WheelState()
            w.header = o.header
            w.angular_velocity_radps = [30.0 + k, 31.0, 32.0, 33.0]
            w.load_n = [800.0, 810.0, 820.0, 830.0 + k]
            out.append(("/ac/wheels/state", w, rx + 20_000))
    return out


def _write_bag(uri: Path, storage_id: str, preset: str = "", split_at: int = 0) -> None:
    """split_at > 0: start a new file at that message (as --max-bag-duration does), via the writer's split_bagfile."""
    import rosbag2_py
    from rclpy.serialization import serialize_message
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(uri), storage_id=storage_id, storage_preset_profile=preset),
           rosbag2_py.ConverterOptions("", ""))
    for i, (name, typ) in enumerate(TOPICS.items()):
        w.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=typ, serialization_format="cdr"))
    for k, (name, msg, ts) in enumerate(_relay_messages()):
        if split_at and k == split_at:
            w.split_bagfile()
        w.write(name, serialize_message(msg), ts)
    del w


class BagFilesTests(unittest.TestCase):
    def test_split_order_and_storage_pick(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i in (0, 1, 2, 10, 11):
                (d / f"b_{i}.mcap").write_bytes(b"")
            (d / "b_0.db3").write_bytes(b"")
            # no metadata.yaml (recorder still running or killed): MCAP files win, numeric split order
            self.assertEqual([f.name for f in bagdata.bag_files(d)],
                             ["b_0.mcap", "b_1.mcap", "b_2.mcap", "b_10.mcap", "b_11.mcap"])
            (d / "metadata.yaml").write_text("rosbag2_bagfile_information:\n  version: 9\n"
                                             "  storage_identifier: sqlite3\n")
            self.assertEqual([f.name for f in bagdata.bag_files(d)], ["b_0.db3"])
            self.assertEqual(bagdata.bag_files(d / "b_10.mcap"), [d / "b_10.mcap"])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                bagdata.bag_files(Path(td))


@unittest.skipIf(not HAVE_ROS, "needs the ROS environment with ac_msgs built (pixi run build)")
class ReadBagTests(unittest.TestCase):
    def test_generated_ac_msgs_bindings_import(self):
        """Every bag reader imports ac_msgs: a field named after a Python keyword once broke the generated module."""
        import importlib
        for mod in ("ac_msgs.msg", "ac_msgs.srv"):
            importlib.import_module(mod)

    @pytest.mark.slow
    def test_mcap_zstd_fast_matches_sqlite3(self):
        with tempfile.TemporaryDirectory() as td:
            mc, sq = Path(td) / "mc", Path(td) / "sq"
            _write_bag(mc, "mcap", "zstd_fast")
            _write_bag(sq, "sqlite3")
            self.assertTrue(list(mc.glob("*.mcap")))
            self.assertIn("zstd", _chunk_compressions(next(mc.glob("*.mcap"))))
            a, b = bagdata.read_bag(mc), bagdata.read_bag(sq)
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assertTrue(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k)
            # also a single .mcap file (no metadata.yaml needed)
            c = bagdata.read_bag(next(mc.glob("*.mcap")))
            self.assertTrue(np.array_equal(c["t"], a["t"]))
        self.assertEqual(len(a["t"]), N - 1)  # the frame without wheels is dropped
        self.assertAlmostEqual(a["t"][0], 5.0, places=6)
        np.testing.assert_allclose(a["vx"], [10.0 + k for k in range(N) if k != 7])
        np.testing.assert_allclose(a["cmd_steer"], [0.01 * k for k in range(N) if k != 7])
        np.testing.assert_allclose(a["cmd_age"], 1e-3, atol=1e-6)
        self.assertEqual(a["w_load_n"].shape, (N - 1, 4))
        self.assertEqual(int(a["armed"].sum()), N - 11)  # k = 11 .. N-1
        self.assertTrue((a["epoch"] == 3).all())

    def test_split_mcap_bag_reads_each_message_once(self):
        with tempfile.TemporaryDirectory() as td:
            one, two = Path(td) / "one", Path(td) / "two"
            _write_bag(one, "mcap", "zstd_fast")
            _write_bag(two, "mcap", "zstd_fast", split_at=101)
            files = bagdata.bag_files(two)
            self.assertEqual(len(files), 2)
            a, b = bagdata.read_bag(one), bagdata.read_bag(two)
            for k in a:
                self.assertTrue(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k)
            # without metadata.yaml (recorder killed) the files are still found and read once each
            (two / "metadata.yaml").unlink()
            c = bagdata.read_bag(two)
            self.assertTrue(np.array_equal(c["t"], a["t"]))


def _chunk_compressions(path: Path) -> set[str]:
    """Compression names of the Chunk records of an MCAP file (op 0x06), read from the raw records."""
    import struct
    b = path.read_bytes()
    assert b[:8] == b"\x89MCAP0\r\n"
    out, i = set(), 8
    while i + 9 <= len(b):
        op, ln = b[i], struct.unpack_from("<Q", b, i + 1)[0]
        if op == 0x06:  # start, end, uncompressed size (u64 each), crc u32, compression string
            sl = struct.unpack_from("<I", b, i + 9 + 28)[0]
            out.add(b[i + 9 + 32:i + 9 + 32 + sl].decode())
        if op == 0x02:  # footer
            break
        i += 9 + ln
    return out


if __name__ == "__main__":
    unittest.main()
