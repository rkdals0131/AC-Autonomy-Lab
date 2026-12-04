"""AC-Autonomy-Lab launcher (PySide6): start an event run, watch its progress and timing, stop it.

    pixi run launcher                        # the window (pythonw, no console)
    pixi run python apps/launcher/launcher.py [--domain 43]

One window, four parts:
- top status bar (always visible): the game (producer frames, track, car, rate), the relay (process, preset,
  sensor variant), the recorder (ros2 bag record / bag_loop.sh, bag file, size, free disk), the game lock, the
  Foxglove bridge (start it, open ws://127.0.0.1:8765 in Foxglove).
- progress and timing (the judge's /ac/event/state; the AS node's /ac/as/state).
- run panel: event, stack, position source, cone input, vehicle spec, model, episodes; Start / Stop; the emergency
  stop (like a RES, rosworker.py); the commands it will run.
- live log tail of the run (collapsible).
Services already running (relay, recorder, Foxglove bridge) are only shown, never stopped; what the launcher
started itself it stops on close. ROS runs in its own thread (rosworker.py); nothing blocks the UI thread.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core  # noqa: E402
from core import (CONES, DRIVERS, EVENTS, POSITIONS, STACKS, ManagedProc, Selection, build_plan,  # noqa: E402
                  lidar_available, lock_text)

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QDesktopServices, QFont  # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFormLayout, QFrame, QGridLayout,  # noqa: E402
                               QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget)

OK, BAD, WARN, DIM, ACCENT = "#2e9d4f", "#d43c3c", "#e0a020", "#7b8490", "#3b82f6"
STYLE = """
QWidget { background: #1c1f24; color: #e6e9ee; }
QLabel, QToolButton { background: transparent; }
QGroupBox { border: 1px solid #343a43; border-radius: 6px; margin-top: 14px; padding: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #aab3bf; }
QComboBox, QSpinBox, QPlainTextEdit { background: #262a31; border: 1px solid #3a414b; border-radius: 4px; padding: 3px; }
QComboBox:disabled, QSpinBox:disabled { color: #5d6570; }
QPushButton { background: #2d333c; border: 1px solid #454d58; border-radius: 5px; padding: 5px 10px; }
QPushButton:hover { background: #38404b; }
QPushButton:disabled { color: #5d6570; background: #23272d; }
QPushButton#start { background: #1f6f3b; font-size: 16px; font-weight: bold; padding: 9px; }
QPushButton#stop { background: #5a4520; font-size: 14px; padding: 8px; }
QPushButton#estop { background: #b3261e; color: white; font-size: 20px; font-weight: bold; padding: 14px;
                    border: 2px solid #ff6b5f; }
QPushButton#estop:hover { background: #d0342b; }
QFrame#chip { background: #262a31; border-radius: 6px; padding: 2px; }
QFrame#card { background: #22262c; border: 1px solid #343a43; border-radius: 8px; }
QLabel#phase { border-radius: 5px; padding: 5px 8px; font-weight: bold; }
"""

SKIDPAD_STRIP = [("entry", "진입"), ("right_1", "우 1 (비계시)"), ("right_2", "우 2 (계시)"),
                 ("left_1", "좌 1 (비계시)"), ("left_2", "좌 2 (계시)"), ("exit", "탈출"), ("stop", "정지")]
ACCEL_STRIP = [("staging", "대기"), ("run", "가속 (계시)"), ("braking", "제동"), ("stop", "정지")]
PHASE_KO = {"staging": "출발 대기", "entry": "진입", "right_1": "우 1 (비계시)", "right_2": "우 2 (계시)",
            "left_1": "좌 1 (비계시)", "left_2": "좌 2 (계시)", "exit": "탈출", "stopping": "정지 중",
            "finished": "완료", "dnf": "DNF", "run": "가속 (계시)", "braking": "제동"}
AS_COLORS = {"OFF": DIM, "CHECK": WARN, "READY": "#f0c419", "DRIVING": ACCENT, "FINISHED": OK, "EMERGENCY": BAD}
REFERENCE = {"skidpad": "국내 최상위 9초대 (참고)"}
DNF_KO = {"emergency": "비상 정지", "stop_fail": "정지 실패", "stop_before_finish": "피니시 전에 정지",
          "no_stop": "30 s 안에 정지 안 함", "timeout": "주행 시간 초과", "off_course": "코스 이탈", "spun": "스핀",
          "stuck": "멈춤", "teleport": "텔레포트 / 리셋", "reset": "주행 중 출발 위치로 돌아옴",
          "reselected": "주행 중 종목 변경"}
DETAIL_KO = {"res": "RES (/ac/as/car)", "as_emergency": "AS EMERGENCY", "lease_timeout": "명령 lease 시간 초과 (TIMEOUT)",
             "launcher_estop": "런처 비상 정지", "panic": "패닉 버튼", "fault": "차량 고장",
             "stop_past_last_cone": "앞코가 마지막 출구 콘 통과", "exit_off_course": "피니시 뒤 레인 이탈",
             "stop_out_of_lane": "레인 밖에서 정지"}
RULES_TIP = ("판정 규칙 값 (docs/19 2절):\n"
             "· 정지 실패 (앞코가 출구 레인 마지막 콘 통과, 피니시 뒤 레인 이탈) = DNF. "
             "'penalty' 모드면 DNF 대신 정지 실패 페널티 초를 더함\n"
             "· Acceleration 콘 페널티: 2 s/개\n"
             "선택 JSON의 stop_fail / stop_penalty_s / cone_penalty_s, 또는 judge.py --stop-fail 등으로 바꿉니다.")


def dnf_text(s: dict) -> str:
    """A DNF banner: the reason and its detail in words, then the codes."""
    why, det = str(s.get("reason") or "?"), str(s.get("reason_detail") or "")
    text = f"DNF: {DNF_KO.get(why, why)}"
    es = s.get("estop") or {}
    if why == "emergency" and es:
        text += f" · {DETAIL_KO.get(es.get('cause'), es.get('cause'))} ({es.get('source', '?')}"
        text += f", {es['detail']})" if es.get("detail") else ")"
    elif det:
        text += f" · {DETAIL_KO.get(det, det)}"
    return text + f"  [{why}{'/' + det if det else ''}]"


def rules_text(s: dict) -> str:
    r = s.get("rules") or {}
    if not r:
        return ""
    sf = r.get("stop_fail", "dnf")
    pen = "DNF" if sf == "dnf" else "+" + fmt_s(r.get("stop_penalty_s"), 1) + " s"
    out = f"정지 실패 = {pen}"
    if str(s.get("event", "")).startswith("acc"):
        out += f" · 콘 {fmt_s(r.get('cone_penalty_s'), 1)} s/개"
    return "규칙: " + out


def font(px: int, bold: bool = False, mono: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(["Consolas", "Malgun Gothic"] if mono else ["Malgun Gothic", "Segoe UI"])
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def fmt_s(x, nd: int = 3) -> str:
    try:
        return f"{float(x):.{nd}f}" if x is not None else "—"
    except (TypeError, ValueError):
        return "—"


def set_color(w: QLabel, color: str, bg: str | None = None) -> None:
    w.setStyleSheet(f"color: {color};" + (f" background: {bg};" if bg else ""))


# ----------------------------------------------------------------------------------------------- status bar
class Chip(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("chip")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        self.dot = QLabel("●")
        self.dot.setFont(font(16))
        self.title = QLabel(title)
        self.title.setFont(font(13, True))
        self.text = QLabel("끊김")
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.dot)
        lay.addWidget(self.title)
        lay.addWidget(self.text, 1)
        self.buttons = lay
        self.set("끊김", DIM)

    def set(self, text: str, color: str, tip: str = "") -> None:
        self.text.setText(text)
        set_color(self.dot, color)
        self.setToolTip(tip or text)
        self.state = (text, color)

    def add_button(self, label: str, slot) -> QPushButton:
        b = QPushButton(label)
        b.clicked.connect(slot)
        self.buttons.addWidget(b)
        return b


class StatusBar(QFrame):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.game = Chip("게임")
        self.relay = Chip("Relay")
        self.recorder = Chip("녹화")
        self.lock = Chip("게임 락")
        self.judge = Chip("판정")
        self.foxglove = Chip("Foxglove")
        self.relay_btn = self.relay.add_button("시작", lambda: win.start_service("relay"))
        self.rec_btn = self.recorder.add_button("시작", lambda: win.start_service("recorder"))
        self.fox_btn = self.foxglove.add_button("시작", lambda: win.start_service("foxglove"))
        self.judge_btn = self.judge.add_button("시작", lambda: win.start_service("judge"))
        self.fox_open = self.foxglove.add_button("Foxglove에서 열기", win.open_foxglove)
        self.fox_open.setToolTip(f"{core.FOXGLOVE_URL}에 연결합니다. 레이아웃: {core.FOXGLOVE_LAYOUT} "
                                 "(Layouts → Import from file)")
        for b in (self.relay_btn, self.rec_btn, self.fox_btn, self.judge_btn):
            b.hide()
        lay.addWidget(self.game, 0, 0)
        lay.addWidget(self.relay, 0, 1)
        lay.addWidget(self.lock, 0, 2)
        lay.addWidget(self.recorder, 1, 0)
        lay.addWidget(self.judge, 1, 1)
        lay.addWidget(self.foxglove, 1, 2)
        lay.setColumnStretch(0, 3)
        lay.setColumnStretch(1, 3)
        lay.setColumnStretch(2, 3)
        self.live: dict = {}
        self.probe: dict = {}

    def on_live(self, d: dict) -> None:
        self.live = d
        age, rate = d.get("vs_age"), d.get("vs_rate") or 0.0
        if age is None or age > 1.0:
            self.game.set("끊김 (프레임 없음)", DIM)
        else:
            what = f"{d.get('track_id') or '?'} · {d.get('car_id') or '?'} · {rate:.0f} Hz"
            if d.get("paused"):
                self.game.set("일시정지 · " + what, WARN)
            else:
                self.game.set("연결 · " + what, OK)
        self._relay()

    def on_probe(self, p: dict) -> None:
        self.probe = p
        self._relay()
        r = p.get("recorder") or {}
        if r.get("up") or r.get("loop"):
            bag = r.get("bag")
            size = f"{r.get('bag_bytes', 0) / 1e6:.0f} MB" if bag else ""
            owner = " (런처가 시작)" if r.get("owned_pid") else (" (bag_loop.sh)" if r.get("loop") else "")
            self.recorder.set(f"녹화 중{owner} · {Path(bag).name if bag else '파일 대기'} {size} · "
                              f"여유 {p.get('disk_free_gb') or 0:.0f} GB", OK, bag or "")
            self.rec_btn.hide()
        else:
            self.recorder.set(f"꺼짐 · 여유 {p.get('disk_free_gb') or 0:.0f} GB", DIM)
            self.rec_btn.setVisible(core.service_command("recorder") is not None)
        lk = p.get("lock") or {}
        self.lock.set(lock_text(lk), (ACCENT if lk.get("mine") else WARN) if lk.get("held") else OK)
        j = p.get("judge") or {}
        age = self.live.get("event_age")
        talking = age is not None and age < 3.0
        if j.get("up"):
            owned = " (런처가 시작)" if j.get("owned_pid") else ""
            self.judge.set(f"켜짐{owned}" + (" · /ac/event/state 수신" if talking else " · 아직 상태 없음"),
                           OK if talking else WARN, f"judge.py PID {j.get('pids')}")
            self.judge_btn.hide()
        elif talking:
            self.judge.set("상태 수신 (프로세스는 다른 곳)", OK)
            self.judge_btn.hide()
        else:
            self.judge.set("꺼짐", DIM)
            self.judge_btn.setVisible(True)
        fx = p.get("foxglove") or {}
        if fx.get("up"):
            self.foxglove.set("켜짐 · " + core.FOXGLOVE_URL + (" (런처가 시작)" if fx.get("owned_pid") else ""), OK)
            self.fox_btn.hide()
        else:
            self.foxglove.set("꺼짐", DIM)
            self.fox_btn.setVisible(True)

    def _relay(self) -> None:
        p, d = self.probe.get("relay") or {}, self.live
        cfg = d.get("sensors") or {}
        topics = d.get("vs_age") is not None and d["vs_age"] < 1.0
        info = f"{cfg.get('preset_id', '?')} · 변형 {cfg.get('sensor_mount_variant') or '기본'}" if cfg else ""
        if p.get("up"):
            owned = " (런처가 시작)" if p.get("owned_pid") else ""
            self.relay.set(f"켜짐{owned}" + (f" · {info}" if info else " · 토픽 없음"), OK if topics else WARN,
                           f"ac_relay.exe PID {p.get('pids')}")
            self.relay_btn.hide()
        elif topics:
            self.relay.set("토픽 살아 있음 (relay 프로세스 없음: mock/플랫폼)" + (f" · {info}" if info else ""), WARN)
            self.relay_btn.hide()
        else:
            other = p.get("other_domain") or []
            why = f" (다른 ROS 도메인에 {len(other)}개)" if other else ""
            self.relay.set(f"꺼짐{why}", DIM)
            self.relay_btn.setVisible(core.service_command("relay") is not None and not other)


# ----------------------------------------------------------------------------------------------- timing
class TimingPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.title = QLabel("판정 노드 끊김")
        self.title.setFont(font(18, True))
        self.judge = QLabel("/ac/event/state 없음")
        set_color(self.judge, DIM)
        self.as_badge = QLabel("AS 없음")
        self.as_badge.setFont(font(18, True))
        self.as_badge.setAlignment(Qt.AlignCenter)
        self.as_badge.setMinimumWidth(240)
        self.as_detail = QLabel("")
        set_color(self.as_detail, DIM)
        self.measure_off = QPushButton("계측 해제")
        self.measure_off.setToolTip("판정 노드를 idle로 (/ac/event/select event none): 진행 중인 주행은 기록 없이 버립니다")
        self.measure_off.setEnabled(False)
        top.addWidget(self.title, 1)
        top.addWidget(self.measure_off)
        top.addWidget(self.judge)
        asv = QVBoxLayout()
        asv.addWidget(self.as_badge)
        asv.addWidget(self.as_detail)
        top.addLayout(asv)
        v.addLayout(top)
        self.strip_box = QHBoxLayout()
        self.strip: list = []
        v.addLayout(self.strip_box)
        self._make_strip(SKIDPAD_STRIP)
        big = QHBoxLayout()
        self.cur = self._big("주행 시간", 44)
        self.official = self._big("공식 기록", 64)
        self.official_cap = self.official[0].itemAt(0).widget()
        self.best = self._big("세션 최고", 30)
        big.addLayout(self.cur[0], 3)
        big.addLayout(self.official[0], 4)
        big.addLayout(self.best[0], 2)
        v.addLayout(big)
        self.reference = QLabel(REFERENCE["skidpad"])
        self.reference.setAlignment(Qt.AlignRight)
        set_color(self.reference, DIM)
        self.rules = QLabel("")
        self.rules.setToolTip(RULES_TIP)
        set_color(self.rules, WARN)
        refs = QHBoxLayout()
        refs.addWidget(self.rules, 1)
        refs.addWidget(self.reference)
        v.addLayout(refs)
        grid = QGridLayout()
        self.laps_box = grid
        v.addLayout(grid)
        self.lap_labels: list = []
        det = QHBoxLayout()
        self.timed_sum = QLabel("계시 합 —")
        self.cones = QLabel("콘 —")
        self.penalty = QLabel("페널티 —")
        self.top_speed = QLabel("")
        for w in (self.timed_sum, self.cones, self.penalty, self.top_speed):
            w.setFont(font(17, True))
            det.addWidget(w)
        det.addStretch(1)
        v.addLayout(det)
        self.stop = QLabel("정지 확인 —")
        self.stop.setFont(font(17, True))
        v.addWidget(self.stop)
        self.dnf = QLabel("")
        self.dnf.setFont(font(22, True))
        self.dnf.setAlignment(Qt.AlignCenter)
        self.dnf.hide()
        v.addWidget(self.dnf)
        v.addStretch(1)
        self.state: dict = {}
        self.best_by_event: dict = {}
        self.runs_seen: set = set()
        self.vmax = None
        self.run_id, self.v_top = None, None

    def _big(self, label: str, px: int):
        lay = QVBoxLayout()
        cap = QLabel(label)
        set_color(cap, DIM)
        val = QLabel("—")
        val.setFont(font(px, True, mono=True))
        lay.addWidget(cap)
        lay.addWidget(val)
        return lay, val

    def _make_strip(self, items) -> None:
        for w in self.strip:
            w.deleteLater()
        self.strip = []
        self.strip_keys = [k for k, _ in items]
        for k, text in items:
            w = QLabel(text)
            w.setObjectName("phase")
            w.setAlignment(Qt.AlignCenter)
            self.strip_box.addWidget(w, 1)
            self.strip.append(w)

    def on_event(self, s: dict) -> None:
        self.state = s
        ev = str(s.get("event", "")).lower()
        accel = ev.startswith("acc")
        keys = [k for k, _ in (ACCEL_STRIP if accel else SKIDPAD_STRIP)]
        if keys != self.strip_keys:
            self._make_strip(ACCEL_STRIP if accel else SKIDPAD_STRIP)
        phase = str(s.get("phase", ""))
        drv = {"stack": "스택", "manual": "직접 운전"}.get(str(s.get("driver")), str(s.get("driver", "")))
        self.measure_off.setEnabled(phase not in ("idle", ""))
        self.rules.setText(rules_text(s) if phase not in ("idle", "") else "")
        if phase == "idle" or ev in ("none", ""):
            bad = str(s.get("reason") or "")
            if bad == "measure_off":
                bad = "계측 해제" + (f" (주행 {s['discarded_run_id']} 기록 없이 버림)" if s.get("discarded_run_id") else "")
            self.title.setText("판정: 선택 없음 (idle)" + (f" · {bad}" if bad else ""))
        else:
            self.title.setText(f"{EVENTS.get('acceleration' if accel else 'skidpad')} · {s.get('track', '?')} · "
                               f"{drv} · {PHASE_KO.get(phase, phase)}")
        extra = ""
        if phase == "staging" and s.get("at_start") is not None:
            extra = " · 출발 위치에 있음 ✓" if s.get("at_start") else " · 출발 위치 아님"
        self.judge.setText(f"run {s.get('run_id') or '—'} · {s.get('record_rule') or s.get('scoring', '')}{extra}")
        if s.get("run_id") != self.run_id:
            self.run_id, self.v_top = s.get("run_id"), None
        v = s.get("v_mps")
        if v is not None and phase in ("run", "braking", "entry", "right_1", "right_2", "left_1", "left_2", "exit"):
            self.v_top = max(self.v_top or 0.0, float(v))
        # phase strip
        key = "stop" if phase in ("stopping", "finished") else phase
        idx = self.strip_keys.index(key) if key in self.strip_keys else (-1 if phase in ("staging", "") else None)
        dnf = bool(s.get("dnf")) or phase == "dnf"
        done_all = phase == "finished"
        last_idx = getattr(self, "_last_idx", -1)
        if idx is not None:
            self._last_idx = idx
        else:
            idx = last_idx
        for i, w in enumerate(self.strip):
            if done_all or i < idx:
                w.setStyleSheet(f"background: #1f4d2e; color: #cfe9d6;")
            elif i == idx:
                w.setStyleSheet(f"background: {BAD if dnf else WARN}; color: #111;")
            else:
                w.setStyleSheet("background: #2a2f36; color: #6c7480;")
        self.cur[1].setText(fmt_s(s.get("current_s"), 2))
        off = s.get("official_s")
        self.official[1].setText(fmt_s(off) if off is not None and not dnf else ("DNF" if dnf else "—"))
        set_color(self.official[1], BAD if dnf else (OK if done_all else "#e6e9ee"))
        if done_all and not dnf and off is not None:
            rid = (ev, s.get("run_id"))
            if rid not in self.runs_seen:
                self.runs_seen.add(rid)
                k = "acceleration" if accel else "skidpad"
                self.best_by_event[k] = min(self.best_by_event.get(k, 1e9), float(off))
        self.official_cap.setText("공식 기록" + (f" ({s['record_rule']})" if s.get("record_rule") else ""))
        b = self.best_by_event.get("acceleration" if accel else "skidpad")
        self.best[1].setText(fmt_s(b))
        self.reference.setText(REFERENCE.get("skidpad", "") if not accel else "")
        # laps
        for w in self.lap_labels:
            w.deleteLater()
        self.lap_labels = []
        for i, lap in enumerate(s.get("laps") or []):
            name = PHASE_KO.get(str(lap.get("name")), str(lap.get("name")))
            timed = bool(lap.get("timed"))
            a = QLabel(name)
            t = QLabel(fmt_s(lap.get("t_s")))
            t.setFont(font(24, True, mono=True))
            c = QLabel("계시" if timed else "비계시")
            set_color(c, ACCENT if timed else DIM)
            set_color(t, "#e6e9ee" if timed else "#9aa3ae")
            for j, w in enumerate((a, t, c)):
                self.laps_box.addWidget(w, i // 2, (i % 2) * 3 + j)
                self.lap_labels.append(w)
        self.timed_sum.setText(f"계시 합 {fmt_s(s.get('timed_sum_s'))} s")
        cones = s.get("cones")
        self.cones.setText(f"콘 {cones if cones is not None else '—'}")
        set_color(self.cones, BAD if cones else "#e6e9ee")
        sp = s.get("stop_penalty_s") or 0.0
        self.penalty.setText(f"페널티 +{fmt_s(s.get('penalty_s'), 3)} s"
                             + (f" · 정지 실패 +{fmt_s(sp, 3)} s" if sp else ""))
        if accel:
            v = self.v_top if self.v_top is not None else self.vmax
            vf = s.get("v_finish_mps")
            self.top_speed.setText(f"최고 속도 {fmt_s(v, 1)} m/s ({fmt_s(None if v is None else v * 3.6, 0)} km/h)"
                                   + (f" · 결승선 {fmt_s(vf, 1)} m/s" if vf is not None else ""))
        else:
            self.top_speed.setText("")
        st = s.get("stop") or {}
        if st and phase in ("exit", "stopping", "braking", "finished", "dnf"):
            final = phase in ("finished", "dnf")
            stop_dnf = dnf and str(s.get("reason", "")).startswith(("stop_", "exit_off", "no_stop"))
            stop_pen = phase == "finished" and bool(s.get("stop_penalty_s"))
            ok = st.get("pass")
            if ok is None:
                ok = not (stop_dnf or stop_pen) if final else None
            d = st.get("nose_to_last_cone_m")
            mark = lambda x: "✓" if x else ("✗" if x is not None else "—")    # noqa: E731
            area = f" · 정지 구역 {mark(st.get('in_area'))}" if "in_area" in st else ""
            why = "/".join(x for x in (s.get("reason"), s.get("reason_detail")) if x)
            verdict = "판정 전" if ok is None else ("통과" if ok else f"실패 ({why or 'stop_fail'})")
            if stop_pen:
                verdict += f" → +{fmt_s(s.get('stop_penalty_s'), 3)} s"
            self.stop.setText(f"정지 확인: 앞코 → 마지막 출구 콘 {fmt_s(d, 2)} m · 정지 {mark(st.get('standstill'))} · "
                              f"레인 안 {mark(st.get('in_lane'))}{area} → {verdict}")
            set_color(self.stop, "#e6e9ee" if ok is None else (OK if ok else BAD))
        else:
            self.stop.setText("정지 확인 —")
            set_color(self.stop, DIM)
        if dnf:
            self.dnf.setText(dnf_text(s))
            self.dnf.setWordWrap(True)
            self.dnf.setStyleSheet(f"background: {BAD}; color: white; border-radius: 6px; padding: 6px;")
            self.dnf.show()
        else:
            self.dnf.hide()

    def on_as(self, a: dict) -> None:
        name = a.get("name", "?")
        text = f"AS {name}"
        if name == "CHECK":
            rem = a.get("check_remaining_s")
            text += f" ({rem:.1f} s)" if rem is not None else " (조건 대기)"
        self.as_badge.setText(text)
        self.as_badge.setStyleSheet(f"background: {AS_COLORS.get(name, DIM)}; color: #111; border-radius: 6px;"
                                    " padding: 6px;")
        det = a.get("reason") or ""
        if a.get("blocking"):
            det = "막힘: " + ", ".join(a["blocking"])
        self.as_detail.setText(det)

    def as_lost(self) -> None:
        self.as_badge.setText("AS 없음")
        self.as_badge.setStyleSheet(f"background: #2a2f36; color: {DIM}; border-radius: 6px; padding: 6px;")
        self.as_detail.setText("")


# ----------------------------------------------------------------------------------------------- run
@dataclass
class Run:
    plan: core.Plan
    sel: Selection
    log_dir: Path
    procs: list = field(default_factory=list)
    lock: object = None
    started: float = field(default_factory=time.time)
    state: str = "running"          # running | stopping | ended


class Bridge(QObject):
    """Signals from plain threads (service probe, process stops) to the UI thread."""
    probe = Signal(object)
    stopped = Signal(object)


class RunPanel(QGroupBox):
    def __init__(self, win: "MainWindow"):
        super().__init__("주행")
        self.win = win
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.event = self._combo(EVENTS)
        self.stack = self._combo(STACKS)
        self.position = self._combo(POSITIONS)
        self.cones = self._combo(CONES)
        self.driver = self._combo(DRIVERS)
        self.cones_why = QLabel("")
        self.cones_why.setWordWrap(True)
        set_color(self.cones_why, WARN)
        self.track = QComboBox()
        self.track.setEditable(True)
        tracks = sorted(p.stem for p in (core.main_checkout() / "tracks").glob("*.json"))
        self.track.addItems([""] + tracks)
        self.track_user = False
        self.track.lineEdit().textEdited.connect(lambda _t: setattr(self, "track_user", True))
        self.track.activated.connect(lambda _i: setattr(self, "track_user", True))
        self.vehicle = self._file_combo(core.DEFAULT_VEHICLE, "data/notes")
        self.model = self._file_combo(core.DEFAULT_MODEL, "data/recordings/models")
        self.wheel_cal = self._file_combo("", "data")
        self.episodes = QSpinBox()
        self.episodes.setRange(1, 20)
        f.addRow("종목", self.event)
        f.addRow("스택", self.stack)
        f.addRow("주행기 (단순)", self.driver)
        f.addRow("위치", self.position)
        f.addRow("콘 입력", self.cones)
        f.addRow("", self.cones_why)
        f.addRow("트랙", self.track)
        f.addRow("차량 사양", self.vehicle[0])
        f.addRow("모델", self.model[0])
        f.addRow("휠 보정 (선택)", self.wheel_cal[0])
        f.addRow("에피소드", self.episodes)
        v.addLayout(f)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(font(11, mono=True))
        self.preview.setMaximumHeight(110)
        v.addWidget(QLabel("실행할 명령"))
        v.addWidget(self.preview)
        self.lock_note = QFrame()
        ln = QHBoxLayout(self.lock_note)
        self.lock_text = QLabel("")
        self.lock_text.setWordWrap(True)
        set_color(self.lock_text, WARN)
        self.wait_btn = QPushButton("비면 시작 (최대 15분)")
        self.cancel_wait = QPushButton("취소")
        ln.addWidget(self.lock_text, 1)
        ln.addWidget(self.wait_btn)
        ln.addWidget(self.cancel_wait)
        self.lock_note.hide()
        v.addWidget(self.lock_note)
        row = QHBoxLayout()
        self.start = QPushButton("시작")
        self.start.setObjectName("start")
        self.stop = QPushButton("중지")
        self.stop.setObjectName("stop")
        self.stop.setEnabled(False)
        row.addWidget(self.start, 2)
        row.addWidget(self.stop, 1)
        v.addLayout(row)
        self.estop = QPushButton("비상 정지 (RES)")
        self.estop.setObjectName("estop")
        self.estop.setToolTip("즉시 전제동(0.1 s 안), AS를 EMERGENCY로, 정지 후 해제하고 실행한 프로세스를 멈춥니다")
        v.addWidget(self.estop)
        self.status = QLabel("대기")
        self.status.setWordWrap(True)
        self.status.setFont(font(14, True))
        v.addWidget(self.status)
        self.estop_report = QLabel("")
        self.estop_report.setWordWrap(True)
        v.addWidget(self.estop_report)
        v.addStretch(1)
        for w in (self.event, self.stack, self.position, self.cones, self.driver, self.track):
            w.currentIndexChanged.connect(self.refresh)
        self.track.editTextChanged.connect(self.refresh)
        self.episodes.valueChanged.connect(self.refresh)
        for c in (self.vehicle, self.model, self.wheel_cal):
            c[1].editTextChanged.connect(self.refresh)
        self.lidar_ok, self.lidar_why = False, "relay 끊김"

    def _combo(self, items: dict) -> QComboBox:
        c = QComboBox()
        for k, text in items.items():
            c.addItem(text, k)
        return c

    def _file_combo(self, default: str, folder: str):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        c = QComboBox()
        c.setEditable(True)
        c.addItem(default)
        c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b = QToolButton()
        b.setText("…")

        def browse():
            start = str(core.REPO / folder)
            p, _ = QFileDialog.getOpenFileName(self, "파일", start, "JSON (*.json)")
            if p:
                try:
                    p = str(Path(p).resolve().relative_to(core.REPO.resolve())).replace("\\", "/")
                except ValueError:
                    pass
                c.setEditText(p)
        b.clicked.connect(browse)
        h.addWidget(c, 1)
        h.addWidget(b)
        return w, c

    def selection(self) -> Selection:
        return Selection(event=self.event.currentData(), stack=self.stack.currentData(),
                         position=self.position.currentData(), cones=self.cones.currentData(),
                         track=self.track.currentText().strip(), vehicle=self.vehicle[1].currentText().strip(),
                         model=self.model[1].currentText().strip(), episodes=self.episodes.value(),
                         driver=self.driver.currentData(), wheel_cal=self.wheel_cal[1].currentText().strip())

    def set_choice(self, combo: QComboBox, key: str) -> None:
        i = combo.findData(key)
        if i >= 0:
            combo.setCurrentIndex(i)

    def on_live(self, d: dict) -> None:
        tid = d.get("track_id") or ""
        if tid and not self.track_user and self.track.currentText() != tid:
            self.track.setEditText(tid)
        ok, why = lidar_available(d.get("sensors"))
        if (ok, why) != (self.lidar_ok, self.lidar_why):
            self.lidar_ok, self.lidar_why = ok, why
            self.refresh()

    def refresh(self, *_a) -> None:
        sel = self.selection()
        manual = sel.stack == "manual"
        for w in (self.position, self.cones, self.vehicle[0], self.model[0], self.episodes, self.wheel_cal[0]):
            w.setEnabled(not manual)
        self.driver.setEnabled(sel.stack == "simple")
        self.wheel_cal[0].setEnabled(not manual and sel.position != "gt")
        item = self.cones.model().item(self.cones.findData("lidar"))
        item.setEnabled(self.lidar_ok)
        if not self.lidar_ok and sel.cones == "lidar":
            self.set_choice(self.cones, "virtual")
            return
        self.cones_why.setText("" if self.lidar_ok or manual else f"LiDAR L20 선택 불가: {self.lidar_why}")
        self.cones_why.setVisible(bool(self.cones_why.text()))
        plan = build_plan(sel, stamp="<시각>")
        text = plan.display()
        if plan.errors:
            text = "\n".join("! " + e for e in plan.errors) + "\n" + text
        self.preview.setPlainText(text)
        self.win.update_buttons()


class LogTail(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.toggle = QToolButton()
        self.toggle.setText("▸ 실행 로그")
        self.toggle.setCheckable(True)
        self.toggle.setStyleSheet("border: none; font-weight: bold;")
        self.files = QComboBox()
        self.files.setMinimumWidth(320)
        h.addWidget(self.toggle)
        h.addWidget(self.files)
        h.addStretch(1)
        v.addLayout(h)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(font(11, mono=True))
        self.text.setMaximumBlockCount(3000)
        self.text.setMinimumHeight(180)
        self.text.hide()
        self.files.hide()
        v.addWidget(self.text)
        self.toggle.toggled.connect(self._toggled)
        self.files.currentIndexChanged.connect(self._switch)
        self.path: Path | None = None
        self.pos = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(500)
        self.run_dirs: list = []

    def _toggled(self, on: bool) -> None:
        self.toggle.setText(("▾" if on else "▸") + " 실행 로그")
        self.text.setVisible(on)
        self.files.setVisible(on)

    def set_files(self, paths: list) -> None:
        cur = self.files.currentData()
        known = [self.files.itemData(i) for i in range(self.files.count())]
        for p in paths:
            if str(p) not in known:
                self.files.addItem(Path(p).name if Path(p).parent.name != "logs" else str(p), str(p))
        if cur is None and self.files.count():
            self.files.setCurrentIndex(0)

    def _switch(self, _i: int) -> None:
        d = self.files.currentData()
        self.path, self.pos = (Path(d) if d else None), 0
        self.text.clear()

    def poll(self) -> None:
        for d in list(self.run_dirs):        # realcar_bringup's own log dir (drive.log, as.log, ...)
            if d.exists():
                self.set_files(sorted(str(f) for f in d.glob("*.log")))
        if self.path is None or not self.path.exists():
            return
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(256 * 1024)
                self.pos += len(data)
        except OSError:
            return
        if data:
            self.text.appendPlainText(data.decode("utf-8", errors="replace").rstrip("\n"))


# ----------------------------------------------------------------------------------------------- window
@dataclass
class Config:
    domain: str = ""
    lock_path: Path | None = None
    log_root: Path | None = None
    probe_s: float = 2.0
    ros: bool = True
    judge: bool = True                  # start the event judge when none runs on this domain (stopped on close)
    judge_args: list | None = None      # its extra arguments (tests: their tracks / log folders)


class MainWindow(QMainWindow):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        QApplication.instance().setFont(font(13))
        self.cfg = cfg = cfg or Config()
        self.domain = cfg.domain or os.environ.get("ROS_DOMAIN_ID", "0")
        self.lock_path = Path(cfg.lock_path) if cfg.lock_path else core.lock_path_default()
        self.log_root = Path(cfg.log_root) if cfg.log_root else core.REPO / "bridge" / "recordings" / "logs" / "launcher"
        self.setWindowTitle(f"AC-Autonomy-Lab 런처 · ROS_DOMAIN_ID {self.domain}")
        self.resize(1400, 900)
        self.job = core.make_job()
        self.run: Run | None = None
        self.owned: dict = {}               # services this launcher started: name -> ManagedProc
        self.wait_until: float | None = None
        self.bridge = Bridge()
        self.bridge.probe.connect(self._on_probe)
        self.bridge.stopped.connect(self._on_stopped)
        self.last_probe: dict = {}
        self.last_live: dict = {}
        self.last_as_t = None
        self.event_phase = None
        self._closing = False
        self._judge_tried = False

        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        self.statusbar = StatusBar(self)
        v.addWidget(self.statusbar)
        mid = QHBoxLayout()
        self.runp = RunPanel(self)
        self.runp.setMaximumWidth(520)
        self.timing = TimingPanel()
        mid.addWidget(self.runp, 0)
        mid.addWidget(self.timing, 1)
        v.addLayout(mid, 1)
        self.logs = LogTail()
        v.addWidget(self.logs)
        self.setStyleSheet(STYLE)

        self.runp.start.clicked.connect(self.on_start)
        self.runp.stop.clicked.connect(self.on_stop)
        self.runp.estop.clicked.connect(self.on_estop)
        self.timing.measure_off.clicked.connect(self.on_measure_off)
        self.runp.wait_btn.clicked.connect(self.on_wait)
        self.runp.cancel_wait.clicked.connect(self.cancel_wait)

        self.ros = None
        if cfg.ros:
            from rosworker import RosWorker
            self.ros = RosWorker(self.domain)
            self.ros.event_state.connect(self._on_event)
            self.ros.as_state.connect(self._on_as)
            self.ros.live.connect(self._on_live)
            self.ros.estop.connect(self._on_estop)
            self.ros.message.connect(lambda m: self.set_status(m, WARN))
            self.ros.start()
        self._probe_stop = threading.Event()
        self._probe_now = threading.Event()
        self._probe_thread = threading.Thread(target=self._probe_loop, name="launcher-probe", daemon=True)
        self._probe_thread.start()
        self.tick = QTimer(self)
        self.tick.timeout.connect(self._tick)
        self.tick.start(500)
        self.runp.refresh()

    # ------------------------------------------------------------------ data in
    def _probe_loop(self) -> None:
        while not self._probe_stop.is_set():
            try:
                p = core.probe_services(self.domain, self.lock_path, dict(self.owned))
                self.bridge.probe.emit(p)
            except Exception as e:  # noqa: BLE001
                self.bridge.probe.emit({"error": str(e)})
            self._probe_now.wait(self.cfg.probe_s)
            self._probe_now.clear()

    def _on_probe(self, p: dict) -> None:
        if "error" in p:
            return
        self.last_probe = p
        if self.cfg.judge and not self._judge_tried and not (p.get("judge") or {}).get("up"):
            self._judge_tried = True             # once: a judge that dies later is shown, not restarted
            self.start_service("judge")
            if "judge" in self.owned:
                pid = self.owned["judge"].pid
                p = dict(p, judge={"up": True, "pids": [pid], "owned_pid": pid})
        self._judge_tried = True
        self.statusbar.on_probe(p)
        self.update_buttons()

    def _on_live(self, d: dict) -> None:
        self.last_live = d
        self.statusbar.on_live(d)
        self.runp.on_live(d)
        self.timing.vmax = d.get("vmax")
        if d.get("as_age") is None or d["as_age"] > 2.0:
            self.timing.as_lost()
        if d.get("event_age") is None or d["event_age"] > 3.0:
            self.timing.judge.setText("판정 노드 끊김 (/ac/event/state 없음)" if d.get("event_age") is None
                                      else f"판정 노드 조용함 ({d['event_age']:.0f} s)")
            set_color(self.timing.judge, DIM)

    def _on_event(self, s: dict) -> None:
        ph = s.get("phase")
        if ph == "run" and self.event_phase != "run" and self.ros is not None:
            self.ros.reset_vmax()
        self.event_phase = ph
        set_color(self.timing.judge, "#aab3bf")
        self.timing.on_event(s)

    def _on_as(self, a: dict) -> None:
        self.timing.on_as(a)

    # ------------------------------------------------------------------ status
    def set_status(self, text: str, color: str = "#e6e9ee") -> None:
        self.runp.status.setText(text)
        set_color(self.runp.status, color)

    def update_buttons(self) -> None:
        running = self.run is not None and self.run.state in ("running", "stopping")
        sel = self.runp.selection()
        plan = build_plan(sel, stamp="x")
        self.runp.start.setEnabled(not running and not plan.errors and self.wait_until is None)
        self.runp.stop.setEnabled(running and self.run.state == "running")
        self.runp.stop.setToolTip("계측만: 판정 노드를 idle로 하고 게임 락을 돌려줍니다" if running and
                                  self.run.sel.stack == "manual" else "실행한 프로세스를 Ctrl+C로 멈춥니다")
        for w in (self.runp.event, self.runp.stack, self.runp.track):
            w.setEnabled(not running)

    # ------------------------------------------------------------------ run
    def lock_holder(self) -> dict | None:
        import gamelock
        h = gamelock.holder(self.lock_path)
        if h is not None and int(h.get("pid", -1)) == os.getpid():
            return None
        return h

    def on_start(self) -> None:
        if self.run is not None and self.run.state != "ended":
            return
        sel = self.runp.selection()
        plan = build_plan(sel)
        if plan.errors:
            self.set_status("시작할 수 없음: " + "; ".join(plan.errors), BAD)
            return
        h = self.lock_holder()
        if h is not None:
            self.runp.lock_text.setText(f"게임 락을 다른 작업이 잡고 있습니다: {lock_text({'held': True, 'info': h})}. "
                                        "실행하지 않았습니다.")
            self.runp.lock_note.show()
            self.set_status("게임 락 사용 중: 시작 안 함", WARN)
            return
        self.runp.lock_note.hide()
        self._launch(sel, plan)

    def on_wait(self) -> None:
        self.wait_until = time.monotonic() + 15 * 60
        self.runp.wait_btn.setEnabled(False)
        self.set_status("게임 락이 비기를 기다리는 중 (최대 15분)", WARN)
        self.update_buttons()

    def cancel_wait(self) -> None:
        self.wait_until = None
        self.runp.wait_btn.setEnabled(True)
        self.runp.lock_note.hide()
        self.set_status("대기")
        self.update_buttons()

    def _launch(self, sel: Selection, plan: core.Plan) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_dir = self.log_root / stamp
        log_dir.mkdir(parents=True, exist_ok=True)
        run = Run(plan=plan, sel=sel, log_dir=log_dir)
        if plan.launcher_lock:
            import gamelock
            try:
                run.lock = gamelock.GameLock(f"launcher 계측만 ({sel.event})", self.lock_path).acquire()
            except gamelock.GameLockHeld as e:
                self.runp.lock_text.setText(f"게임 락: {lock_text({'held': True, 'info': e.info})}")
                self.runp.lock_note.show()
                return
        if self.ros is not None:
            self.ros.publish_select(plan.select)
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = self.domain
        try:
            for spec in plan.procs:
                run.procs.append((spec, ManagedProc(spec.name, spec.argv, log_dir / f"{spec.name}.log", self.job,
                                                    cwd=core.REPO, env=env)))
                if not spec.main:
                    time.sleep(0.3)              # the helpers' publishers first (a few, short)
        except OSError as e:
            self.run = run
            self.set_status(f"시작 실패: {e}", BAD)
            self.stop_run("시작 실패")
            return
        self.run = run
        self.logs.set_files([str(p.log_path) for _, p in run.procs])
        if sel.stack == "realcar":
            out = core.REPO / "data" / "realcar" / Path(sel.vehicle).stem / "logs"
            self._bringup_logs = (out, time.time())
        else:
            self._bringup_logs = None
        what = "계측 중 (직접 운전, 게임 락 보유)" if sel.stack == "manual" else \
            f"실행 중: {', '.join(s.name for s, _ in run.procs)}"
        self.set_status(what, ACCENT)
        self.runp.estop_report.setText("")
        self._probe_now.set()
        self.update_buttons()

    def on_stop(self) -> None:
        if self.run is None or self.run.state != "running":
            return
        if self.run.sel.stack == "manual" and self.ros is not None:
            self.ros.publish_select({"event": "none", "track": self.run.sel.track, "driver": "manual"})
        self.stop_run("중지")

    def on_measure_off(self) -> None:
        """The judge to idle (event none); the processes and the game lock stay."""
        if self.ros is not None:
            self.ros.publish_select({"event": "none", "track": str(self.timing.state.get("track") or ""),
                                     "driver": str(self.timing.state.get("driver") or "")})
        self.set_status("계측 해제: 판정 노드 idle", ACCENT)

    def stop_run(self, why: str) -> None:
        run = self.run
        if run is None or run.state != "running":
            return
        run.state = "stopping"
        self.set_status(f"멈추는 중 ({why}): Ctrl+C", WARN)
        self.update_buttons()

        def work():
            codes = {}
            mains = [(s, p) for s, p in run.procs if s.main]
            aux = [(s, p) for s, p in run.procs if not s.main]
            for s, p in mains + list(reversed(aux)):
                codes[s.name] = p.stop()
            self.bridge.stopped.emit({"run": run, "why": why, "codes": codes})
        threading.Thread(target=work, name="launcher-stop", daemon=True).start()

    def _on_stopped(self, d: dict) -> None:
        run = d["run"]
        if run.lock is not None:
            run.lock.release()
            run.lock = None
        run.state = "ended"
        ctrl_c = (0xC000013A, -1073741510)            # STATUS_CONTROL_C_EXIT: ended by our Ctrl+C
        codes = ", ".join(f"{k} {'Ctrl+C' if v in ctrl_c else v}" for k, v in d["codes"].items())
        self.set_status(f"끝남 ({d['why']})" + (f": 종료 코드 {codes}" if codes else ""),
                        OK if all(v in (0, None) + ctrl_c for v in d["codes"].values()) else WARN)
        self._probe_now.set()
        self.update_buttons()

    def _tick(self) -> None:
        run = self.run
        if run is not None and run.state == "running":
            mains = [p for s, p in run.procs if s.main]
            if mains and not any(p.running() for p in mains):
                self.stop_run(f"주 프로세스 종료 ({mains[0].p.poll()})")
            bl = getattr(self, "_bringup_logs", None)
            if bl is not None and bl[0].exists():
                dirs = [d for d in bl[0].iterdir() if d.is_dir() and d.stat().st_mtime >= bl[1] - 2]
                self.logs.run_dirs = sorted(dirs)[-1:]
        if self.wait_until is not None:
            if self.lock_holder() is None:
                self.wait_until = None
                self.runp.wait_btn.setEnabled(True)
                self.update_buttons()
                self.on_start()
            elif time.monotonic() > self.wait_until:
                self.cancel_wait()
                self.set_status("15분 동안 게임 락이 비지 않음: 시작 안 함", BAD)

    # ------------------------------------------------------------------ emergency stop
    def on_estop(self) -> None:
        t = time.perf_counter()
        if self.ros is not None:
            self.ros.emergency_stop(t)
        self.set_status("비상 정지: 제동 중", BAD)
        if self.wait_until is not None:
            self.cancel_wait()

    def _on_estop(self, d: dict) -> None:
        ph = d.get("phase")
        if ph == "braking":
            self.runp.estop_report.setText(f"제동 명령까지 {d['t_brake_s'] * 1e3:.0f} ms")
        elif ph == "done":
            parts = []
            if d.get("t_brake_s") is not None:
                parts.append(f"제동 명령 {d['t_brake_s'] * 1e3:.0f} ms")
            if d.get("t_as_emergency_s") is not None:
                parts.append(f"AS EMERGENCY {d['t_as_emergency_s'] * 1e3:.0f} ms")
            if d.get("t_stop_s") is not None:
                parts.append(f"정지 {d['t_stop_s']:.2f} s")
            parts.append("해제됨" if d.get("disarmed") else "해제 안 됨")
            parts += d.get("notes") or []
            ok = d.get("t_brake_s") is not None and d["t_brake_s"] <= 0.1 and d.get("disarmed")
            self.runp.estop_report.setText("비상 정지: " + " · ".join(parts))
            set_color(self.runp.estop_report, OK if ok else BAD)
            self.last_estop = d
            if self.run is not None and self.run.state == "running":
                self.stop_run("비상 정지")
            else:
                self.set_status("비상 정지 끝", OK if ok else BAD)

    # ------------------------------------------------------------------ services
    def start_service(self, name: str) -> None:
        mp = self.owned.get(name)
        if mp is not None and mp.running():
            return
        cmd = core.service_command(name, self.cfg.judge_args)
        if cmd is None:
            self.set_status(f"{name}: 실행 파일을 찾지 못함", BAD)
            return
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = self.domain
        self.log_root.mkdir(parents=True, exist_ok=True)
        try:
            self.owned[name] = ManagedProc(name, cmd, self.log_root / f"service_{name}.log", self.job,
                                           cwd=core.main_checkout() if name == "relay" else core.REPO, env=env)
        except OSError as e:
            self.set_status(f"{name} 시작 실패: {e}", BAD)
            return
        self.set_status(f"{name} 시작 (런처가 끝날 때 함께 멈춤)", ACCENT)
        self._probe_now.set()

    def open_foxglove(self) -> None:
        url = QUrl("https://app.foxglove.dev/view?ds=foxglove-websocket&ds.url=" + core.FOXGLOVE_URL)
        QDesktopServices.openUrl(url)

    # ------------------------------------------------------------------ close
    def shutdown(self) -> None:
        """Stop the run, release the lock, stop only the services this launcher started, stop ROS."""
        if self._closing:
            return
        self._closing = True
        run = self.run
        if run is not None and run.state in ("running", "stopping"):
            mains = [(s, p) for s, p in run.procs if s.main]
            aux = [(s, p) for s, p in run.procs if not s.main]
            for _s, p in mains + list(reversed(aux)):
                p.stop()
            if run.lock is not None:
                run.lock.release()
            run.state = "ended"
        for name in ("judge", "recorder", "foxglove", "relay"):
            mp = self.owned.get(name)
            if mp is not None:
                mp.stop()
        self._probe_stop.set()
        self._probe_now.set()
        self.tick.stop()
        if self.ros is not None:
            self.ros.shutdown()
        self._probe_thread.join(5)

    def closeEvent(self, e) -> None:  # noqa: N802
        if self.run is not None and self.run.state == "running" and QApplication.platformName() != "offscreen":
            r = QMessageBox.question(self, "닫기", "실행 중인 주행을 멈추고 닫을까요?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
        self.shutdown()
        e.accept()

    def grab_png(self, path: str | Path) -> bool:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return self.grab().save(str(path))


def offscreen_fonts() -> None:
    """The offscreen platform (tests, screenshots without a display) has no font directory of its own."""
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and not os.environ.get("QT_QPA_FONTDIR"):
        win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if win.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(win)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default="", help="ROS_DOMAIN_ID (default: the environment's; pixi sets 43)")
    ap.add_argument("--screenshot", default="", help="save the window to this PNG after --screenshot-s and exit")
    ap.add_argument("--screenshot-s", type=float, default=3.0)
    a = ap.parse_args(argv)
    offscreen_fonts()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = MainWindow(Config(domain=a.domain))
    w.show()
    if a.screenshot:
        def snap():
            w.grab_png(a.screenshot)
            w.close()
        QTimer.singleShot(int(a.screenshot_s * 1000), snap)
    rc = app.exec()
    w.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
