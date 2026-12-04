"""Feature: the live drive loop keeps the drive lease on a saturated machine whose process tamer lowers the priority
class of the busy processes (docs/16 section 2.2, K2).

The game runner (`recovery.py game`: the MPC drives the skidpad and a SET_VELOCITY kick puts the car in a slide in the
second right lap, the drive staying armed) runs against the stand-in platform dyn_platform.py (DynEnv physics, the
relay's topics and its 200 ms command lease) on ROS domain 67 (LOCALHOST, set for every process; never the game's
43), with the default DDS transports (shared memory, as the game). The machine is saturated the way 4 workers can:
LOAD_PROCS busy processes, the platform and the runner all pinned to LOAD_PROCS cores. A tamer thread plays Process
Lasso's ProBalance (it lowers a busy process's class and later sets back the class it saw first): every 2 s it puts the
runner and the platform in the idle class. In a lowered class the DDS threads that carry the frames and the commands
fall below the batch work, while the loop's own threads stay time-critical: before the fix the frames stopped for a
second (stale_ground_truth) or the commands for 2.4 s (disarm:TIMEOUT).

Pass: both runs (ring_beta-10, ring_beta+15) finished in one attempt with the kick applied (OK), no lease expiry on
the platform, every command within 100 ms of the one before (half the lease), the tamer's changes undone by the
processes themselves (class restores > 0 in both), and every process up until the end (a crash fails the run).
A few minutes (real time, MPC codegen once). Skipped without acados, the track, psutil or on a machine with fewer
than LOAD_PROCS + 2 cores.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRACK = "FSK-2026-Skidpad"
DOMAIN = 67
SPEC = REPO / "docs" / "profiles" / "fs_spec_example.json"
LOAD_PROCS = 4
TAME_EVERY_S = 2.0
sys.path.insert(0, str(REPO / "apps" / "laplab"))


def _missing() -> str:
    try:
        import psutil  # noqa: F401
        from mpc.ocp import acados_available
        from ac_msgs.srv import SimCommand
    except ImportError as e:
        return f"missing {e.name}"
    if not acados_available():
        return "acados / acados_template not available"
    if not hasattr(SimCommand.Request(), "vx"):
        return "ac_msgs SimCommand without vx / vy"
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    if sys.platform != "win32":
        return "priority classes and the process tamer are Windows"
    if (os.cpu_count() or 1) < LOAD_PROCS + 2:
        return "too few cores"
    return ""


def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE", "LAPLAB_MPC_MODEL")}
    env.update(ROS_DOMAIN_ID=str(DOMAIN), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    return env


class Tamer(threading.Thread):
    """Every TAME_EVERY_S: the idle class for the pids (ProBalance lowers to below normal or idle, then restores the
    class it saw first). Counts how often it found a pid not in the idle class (the process had put itself back)."""

    def __init__(self, pids: list[int]):
        super().__init__(daemon=True)
        self.pids, self.stop, self.found_back = pids, threading.Event(), 0

    def run(self):
        import psutil
        while not self.stop.wait(TAME_EVERY_S):
            for pid in self.pids:
                try:
                    p = psutil.Process(pid)
                    if p.nice() != psutil.IDLE_PRIORITY_CLASS:
                        self.found_back += 1
                    p.nice(psutil.IDLE_PRIORITY_CLASS)
                except psutil.Error:
                    pass


@pytest.mark.slow
@unittest.skipIf(_missing(), _missing())
class TestLeaseUnderLoad(unittest.TestCase):
    def test_kicked_runs_keep_the_lease_on_a_tamed_saturated_machine(self):
        import psutil
        import vehicle_spec as VS
        from contract import COMMAND_LEASE_S
        cores = list(range(LOAD_PROCS))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = str(VS.build_all(json.loads(SPEC.read_text(encoding="utf-8")), d)["model"])
            stop, stats = d / "platform.stop", d / "platform_stats.json"
            plog = open(d / "platform.log", "w", encoding="utf-8")
            plat = subprocess.Popen([sys.executable, str(REPO / "apps" / "laplab" / "dyn_platform.py"), "--track", TRACK,
                                     "--model", model, "--vehicle", str(SPEC), "--domain", str(DOMAIN),
                                     "--seconds", "900", "--stop-file", str(stop), "--stats", str(stats)],
                                    cwd=str(REPO), env=_env(), stdout=plog, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
            load = [subprocess.Popen([sys.executable, "-c", "while True: pass"], creationflags=subprocess.NORMAL_PRIORITY_CLASS)
                    for _ in range(LOAD_PROCS)]
            tamer, rlog = None, None
            try:
                rlog = open(d / "recovery.log", "w", encoding="utf-8")
                rec = subprocess.Popen([sys.executable, "-u", str(REPO / "apps" / "laplab" / "recovery.py"), "game",
                                        "--ctrl", "mpc_new", "--scenarios", "ring_beta-10,ring_beta+15", "--seeds", "1",
                                        "--retries", "1", "--out", str(d / "rg"), "--model", model,
                                        "--domain", str(DOMAIN)],
                                       cwd=str(REPO), env=_env(), stdout=rlog, stderr=subprocess.STDOUT)
                for pid in [plat.pid, rec.pid] + [p.pid for p in load]:
                    psutil.Process(pid).cpu_affinity(cores)
                tamer = Tamer([plat.pid, rec.pid])
                tamer.start()
                try:
                    code = rec.wait(600)
                except subprocess.TimeoutExpired:
                    rec.kill()
                    code = "timeout"
                platform_up = plat.poll() is None
            finally:
                if tamer is not None:
                    tamer.stop.set()
                    tamer.join(5)
                for p in load:
                    p.terminate()
                for p in load:
                    p.wait(10)
                stop.write_text("stop")             # a clean DDS shutdown (no stale shared-memory files)
                try:
                    pcode = plat.wait(30)
                except subprocess.TimeoutExpired:
                    plat.kill()
                    pcode = "hung"
                plog.close()
                if rlog is not None:
                    rlog.close()
            log = (d / "recovery.log").read_text(encoding="utf-8")[-4000:] + \
                (d / "platform.log").read_text(encoding="utf-8")[-2000:]
            self.assertTrue(platform_up, "the platform died during the runs\n" + log)
            self.assertEqual((code, pcode), (0, 0), log)
            rows = json.loads((d / "rg" / "results.json").read_text(encoding="utf-8"))["rows"]
            st = json.loads(stats.read_text(encoding="utf-8"))
        self.assertGreater(tamer.found_back, 0)              # the tamer acted and the classes came back
        self.assertEqual([r["scenario"] for r in rows], ["ring_beta-10", "ring_beta+15"])
        for r in rows:
            g = r.get("cmd_gaps") or {}
            self.assertEqual((r["status"], r.get("attempts")), ("ok", 1), (r.get("reason"), r.get("attempt_gaps")))
            self.assertEqual(r["kick"]["result"], "OK", r["kick"])
            self.assertGreater(g["n"], 500, g)                # the run was driven by commands
            self.assertLess(g["max_ms"], 0.5 * COMMAND_LEASE_S * 1e3, g)
            self.assertGreater(g["class_restores"], 0, g)    # the runner undid the tamer while driving
        self.assertEqual(st["lease_timeouts"], 0, st)
        self.assertGreater(st["class_restores"], 0, st)       # and so did the platform


if __name__ == "__main__":
    unittest.main()
