"""Unit tests for apps/supervisor/supervisor.py that never start a process and never touch the game.

  * environment isolation: mock mode gets its own shared-memory namespace + ROS domain, a real run refuses
    AC_AUTONOMY_SHM_NAMESPACE;
  * the read-only state-mapping reader on a mapping that does not exist;
  * the game watch (incidents, pause/resume decisions) with faked bridge headers;
  * REPORT.md generation from runs.jsonl / events.jsonl / status.json.
The full mock stack (mock_ac + relay + runner + recorder) is covered by the colcon test
supervisor_mock_smoke_test (ac_experiments).
"""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SUP_PATH = REPO_ROOT / "apps" / "supervisor" / "supervisor.py"
TINY_PLAN = REPO_ROOT / "ros2" / "src" / "ac_experiments" / "test" / "e2e_tiny_plan.json"

spec = importlib.util.spec_from_file_location("ac_supervisor", SUP_PATH)
sup_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sup_mod)


def make_sup(tmp: Path, *extra: str, env: dict | None = None):
    args = sup_mod.parse_args(["--plan", str(TINY_PLAN), "--output-root", str(tmp), "--session", "t",
                               "--allow-unvalidated-safe-area", "--no-popup", *extra])
    base = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE", "ROS_DOMAIN_ID")}
    base.update(env or {})
    with mock.patch.dict(os.environ, base, clear=True):
        return sup_mod.Supervisor(args)


class FakeBridge:
    """Stands in for the bridge's state mapping header and process table."""

    def __init__(self) -> None:
        self.pid = 0
        self.frame = 0
        self.alive = False
        self.paused = False

    def header(self, _name):
        if self.pid == 0:
            return None
        return {"magic_ok": True, "pid": self.pid, "flags": 1 if self.paused else 0, "session_id": 1,
                "frame_index": self.frame}

    def pid_alive(self, pid):
        return self.alive and pid == self.pid


class SupervisorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sups = []

    def tearDown(self) -> None:
        for s in self.sups:
            s.sup_log.close()
        self._tmp.cleanup()

    def sup(self, *extra, env=None):
        s = make_sup(self.tmp, *extra, env=env)
        self.sups.append(s)
        return s

    def test_mock_mode_is_isolated_from_the_game(self):
        s = self.sup("--mock", env={"ROS_DOMAIN_ID": "43"})
        self.assertEqual(s.child_env["AC_AUTONOMY_SHM_NAMESPACE"], "supervisor_mock")
        self.assertNotEqual(s.child_env["ROS_DOMAIN_ID"], "43")
        self.assertEqual(s.state_name, "Local\\AC_Autonomy_State_supervisor_mock")
        self.assertIn("mock_ac", s.procs)
        self.assertFalse(s.procs["mock_ac"].restart)  # restarted by the game watch, not the crash loop
        self.assertFalse(s.args.foxglove)

    def test_mock_mode_keeps_a_given_namespace_and_domain(self):
        s = self.sup("--mock", env={"ROS_DOMAIN_ID": "74", "AC_AUTONOMY_SHM_NAMESPACE": "e2e74"})
        self.assertEqual(s.child_env["AC_AUTONOMY_SHM_NAMESPACE"], "e2e74")
        self.assertEqual(s.child_env["ROS_DOMAIN_ID"], "74")

    def test_real_run_refuses_a_namespace(self):
        with self.assertRaises(SystemExit):
            self.sup(env={"AC_AUTONOMY_SHM_NAMESPACE": "x"})

    def test_real_run_uses_the_game_mapping_and_no_mock(self):
        s = self.sup()
        self.assertEqual(s.state_name, "Local\\AC_Autonomy_State")
        self.assertNotIn("mock_ac", s.procs)
        self.assertTrue(s.args.foxglove)
        self.assertIn("recorder", s.procs)

    def test_smoke_test_args(self):
        a = sup_mod.parse_args(["--smoke-test"])
        self.assertTrue(a.mock)
        self.assertLess(a.max_hours, 1.0)

    def test_state_header_of_missing_mapping_is_none(self):
        self.assertIsNone(sup_mod.read_state_header(sup_mod.shm_state_name("unit_test_does_not_exist_%d" % os.getpid())))
        self.assertEqual(sup_mod.shm_state_name("a-b c"), "Local\\AC_Autonomy_State_abc")

    def test_runner_argv(self):
        s = self.sup()
        argv = s.runner_argv()
        self.assertIn("allow_unvalidated_safe_area:=true", argv)
        self.assertIn("session:=t", argv)
        self.assertNotIn("start_paused:=true", argv)
        s.incident = {"kind": "dead"}
        self.assertIn("start_paused:=true", s.runner_argv())

    def watch_case(self, s, bridge: FakeBridge, status: dict):
        s.runner_status = lambda: status
        with mock.patch.object(sup_mod, "read_state_header", bridge.header), \
                mock.patch.object(sup_mod, "pid_alive", bridge.pid_alive):
            s.watch_ac()

    def drain(self, s):
        out = []
        while not s.calls.empty():
            out.append(s.calls.get_nowait())
        return out

    def test_watch_hang_then_recovery_resumes(self):
        s = self.sup("--ac-hang-timeout-s", "0.05")
        b = FakeBridge()
        b.pid, b.alive, b.frame = 1234, True, 1
        self.watch_case(s, b, {})
        self.assertEqual(s.ac_state, "running")
        time.sleep(0.1)  # frames stop
        self.watch_case(s, b, {"paused": False})
        self.assertEqual(s.ac_state, "hung")
        self.assertEqual(self.drain(s), ["pause"])
        self.assertTrue(s.alerts)  # no restart command: alert
        b.frame += 1  # same game recovers
        self.watch_case(s, b, {"paused": True, "pause_reason": "operator"})
        self.assertIsNone(s.incident)
        self.assertEqual(self.drain(s), ["resume"])

    def test_watch_game_paused_is_not_a_hang(self):
        s = self.sup("--ac-hang-timeout-s", "0.05")
        b = FakeBridge()
        b.pid, b.alive, b.frame, b.paused = 1234, True, 1, True
        self.watch_case(s, b, {})
        time.sleep(0.1)
        self.watch_case(s, b, {})
        self.assertEqual(s.ac_state, "running")
        self.assertEqual(self.drain(s), [])

    def test_watch_death_without_restart_cmd_stays_paused(self):
        s = self.sup()
        b = FakeBridge()
        b.pid, b.alive, b.frame = 1234, True, 1
        self.watch_case(s, b, {})
        b.alive = False
        self.watch_case(s, b, {})
        self.assertEqual(s.ac_state, "dead")
        self.assertEqual(self.drain(s), ["pause"])
        b.pid, b.alive, b.frame = 5678, True, 1  # restarted by someone else
        self.watch_case(s, b, {"paused": True, "pause_reason": "operator"})
        self.assertIsNone(s.incident)
        self.assertEqual(self.drain(s), [])  # human restarted the game: no auto-resume

    def test_watch_never_resumes_a_takeover(self):
        s = self.sup("--ac-hang-timeout-s", "0.05")
        b = FakeBridge()
        b.pid, b.alive, b.frame = 1234, True, 1
        self.watch_case(s, b, {})
        time.sleep(0.1)
        self.watch_case(s, b, {"paused": True, "pause_reason": "takeover:USER_BRAKE"})
        self.assertEqual(s.incident["plan_was_paused"], True)
        b.frame += 1
        self.watch_case(s, b, {"paused": True, "pause_reason": "takeover:USER_BRAKE"})
        self.assertEqual(self.drain(s), ["pause"])  # the pause is a no-op, no resume

    def test_watch_takeover_during_incident_is_not_resumed(self):
        s = self.sup("--ac-hang-timeout-s", "0.05")
        b = FakeBridge()
        b.pid, b.alive, b.frame = 1234, True, 1
        self.watch_case(s, b, {})
        time.sleep(0.1)
        self.watch_case(s, b, {"paused": False})
        b.frame += 1
        self.watch_case(s, b, {"paused": True, "pause_reason": "takeover:USER_STEER"})
        self.assertEqual(self.drain(s), ["pause"])

    def test_report(self):
        s = self.sup()
        d = s.session_dir
        runs = [
            {"run_id": "r00001", "maneuver": "step_right", "status": "ok", "reset": {"method": "teleport"}},
            {"run_id": "r00002", "maneuver": "step_right", "status": "aborted", "reason": "left_safe_area",
             "reset": {"method": "reset_to_track"}},
            {"run_id": "r00003", "maneuver": "chirp_left", "status": "takeover", "reason": "human takeover",
             "disarm_reason": "USER_BRAKE", "reset": {"method": "teleport"}},
        ]
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
        (d / "events.jsonl").write_text(json.dumps({"event": "paused", "reason": "takeover:USER_BRAKE",
                                                    "wall_time": "2026-12-02T01:00:00Z"}) + "\n", encoding="utf-8")
        (d / "status.json").write_text(json.dumps({
            "phase": "paused", "pass": 0, "paused": True, "pause_reason": "takeover:USER_BRAKE",
            "reset_methods": {"teleport": {"attempts": 2, "ok": 2, "failed": 0, "not_available": 0, "disabled": False},
                              "reset_to_track": {"attempts": 1, "ok": 1, "failed": 0, "not_available": 0,
                                                 "disabled": False}},
            "capabilities": {"present": True, "mask": 15, "physics_allowed": True, "reset_allowed": True}}),
            encoding="utf-8")
        text = sup_mod.build_report(s)
        self.assertIn("| step_right | 1 | 1 | 0 | 0 | 0 | 0 |", text)
        self.assertIn("| chirp_left | 0 | 0 | 0 | 1 | 0 | 0 |", text)
        self.assertIn("aborted: left_safe_area: 1", text)
        self.assertIn("USER_BRAKE x1", text)
        self.assertIn("reset_to_track x1, teleport x2", text)
        self.assertIn("takeover:USER_BRAKE", text)
        self.assertIn("runs.jsonl", text)
        self.assertIn("Safe area not validated in-game", text)


if __name__ == "__main__":
    unittest.main()
