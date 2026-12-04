"""The ROS contract between the platform (the game's ac_relay, mock_ac + relay, or the real car's car_bridge) and the
autonomy stack (perception node, course node, drive.py with its estimator and MPC). docs/16 section 2 is the same
table in words; tests/python/test_contract.py keeps the two in step.

    import contract as C
    C.CONTRACT_VERSION                      # bump on any change of a topic name, type or meaning below
    C.check_graph(graph, platform="realcar")   # graph: {node: {"sub": [(topic, type)], "pub": [...],
                                               #                "cli": [...], "srv": [...]}}
                                               # -> list of violations (topics the stack uses that the platform
                                               #    does not provide)

Direction: "platform" = the platform publishes / serves it, the stack consumes it; "stack" = the stack publishes it
(to the platform or between its own nodes). Platforms: "ac" (game relay), "realcar" (car_bridge). A topic marked
ac_only must not be needed by any stack node on the real car (check_graph flags it).
Patterns: <name> matches one path segment (camera / lidar names, the same as the spec's sensors).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CONTRACT_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)    # course messages of these versions are read (v2 added topics, changed none of v1)
# The drive lease: the platform disarms (DISARM_TIMEOUT) when no command of the armed epoch arrived for this long.
COMMAND_LEASE_S = 0.2
# The longest a controller frame may wait for one MPC solve (mpc_deadline_s): half the lease, so a missed deadline
# still leaves the frame's other work, the trim fallback's command and the transport inside the lease.
SOLVE_DEADLINE_MAX_S = 0.5 * COMMAND_LEASE_S

# version history (docs/16 section 2.1 has the same rows)
HISTORY = {
    1: "2026-12-04: first frozen contract. Typed course (CourseEstimate / CourseCommand, was std_msgs/String JSON); "
       "DriveState DISARM_* constants with RES (9) and FAULT (10); /diagnostics; odom input topic is a parameter.",
    2: "2026-12-04: autonomous-system state machine (KSAE driverless rules): /ac/as/car (AsCarSignals, platform), "
       "/ac/as/state (AsState, the stack's AS node), /ac/as/select_mission (SelectMission); the driver arms only in "
       "DRIVING; heartbeats every 0.2 s (driver 'laplab' with ready / mission, course node). v1 topics unchanged.",
}


@dataclass(frozen=True)
class Topic:
    name: str
    type: str
    direction: str            # "platform" or "stack"
    kind: str = "topic"       # topic | service
    ac_only: bool = False     # the game / mock only: no stack node may need it on the real car
    realcar: str = "required"  # realcar: required | optional | nan (published, privileged fields NaN) | none
    note: str = ""


TOPICS: tuple[Topic, ...] = (
    # ------------------------------------------------------------------ platform -> stack
    Topic("/ac/ground_truth/ego/odom", "nav_msgs/msg/Odometry", "platform",
          note="pose + twist of base_link (game: GT; car: INS). Stack nodes take the odom topic as a parameter "
               "(--odom), so an estimated odom can replace it"),
    Topic("/ac/vehicle/state", "ac_msgs/msg/VehicleState", "platform", realcar="nan",
          note="applied steering (hand-wheel deg, + right) / pedals, IMU accel + rates in base_link, speed; "
               "rpm, lap fields NaN/0 on the car"),
    Topic("/ac/wheels/state", "ac_msgs/msg/WheelState", "platform", realcar="nan",
          note="wheel speeds + road-wheel angles; loads, slips, forces NaN on the car"),
    Topic("/ac/imu/data_raw", "sensor_msgs/msg/Imu", "platform"),
    Topic("/ac/gnss/fix", "sensor_msgs/msg/NavSatFix", "platform"),
    Topic("/ac/gnss/vel", "geometry_msgs/msg/TwistWithCovarianceStamped", "platform"),
    Topic("/ac/sensing/cones", "ac_msgs/msg/ConeArray", "platform", realcar="optional",
          note="game: the relay's virtual detector; car: a cone detector on the car computer, if any"),
    Topic("/ac/camera/<name>/image_raw", "sensor_msgs/msg/Image", "platform"),
    Topic("/ac/camera/<name>/camera_info", "sensor_msgs/msg/CameraInfo", "platform"),
    Topic("/ac/lidar/<name>/points", "sensor_msgs/msg/PointCloud2", "platform"),
    Topic("/tf_static", "tf2_msgs/msg/TFMessage", "platform", note="sensor mounts (vehicle_spec sensor fragment)"),
    Topic("/ac/sensors/config", "std_msgs/msg/String", "platform",
          note="latched JSON: vehicle block (wheelbase_m, max_wheel_steer_deg, steer_lock_deg, ...) and sensors, "
               "= vehicle_spec sensor fragment; camera_stamp 'capture'. Stack nodes can read it from a file "
               "instead (--vehicle)"),
    Topic("/ac/drive/state", "ac_msgs/msg/DriveState", "platform",
          note="armed / epoch / disarm_reason (DISARM_* incl. RES 9, FAULT 10)"),
    Topic("/ac/drive/control", "ac_msgs/srv/DriveControl", "platform", kind="service",
          note="arm / disarm, single owner, new epoch per arm"),
    Topic("/diagnostics", "diagnostic_msgs/msg/DiagnosticArray", "platform", realcar="required",
          note="platform health (EPS, inverter, INS as key values) and the stack's heartbeats"),
    Topic("/ac/as/car", "ac_msgs/msg/AsCarSignals", "platform",
          note="v2: the car's AS signals, >= 20 Hz: DSMS, DSB armed / fired, brake pressure ok, RES / stop button, "
               "start-button count (go), standstill. The safety chain itself is the car's"),
    # ------------------------------------------------------------------ stack -> platform / within the stack
    Topic("/ac/drive/command", "ac_msgs/msg/DriveCommand", "stack",
          note="normalized steer [-1, 1] + left, throttle / brake [0, 1]; the lease (200 ms) is the driver's "
               "heartbeat"),
    Topic("/ac/perception/cones", "ac_msgs/msg/ConeArray", "stack", note="perception node: base_link, capture stamp"),
    Topic("/ac/perception/map", "ac_msgs/msg/ConeArray", "stack", note="course node: map cones, odom frame, 2 Hz"),
    Topic("/ac/perception/course", "ac_msgs/msg/CourseEstimate", "stack", note="course node -> driver, latched"),
    Topic("/ac/perception/course_cmd", "ac_msgs/msg/CourseCommand", "stack", note="driver -> course node (reset)"),
    Topic("/ac/perception/stats", "std_msgs/msg/String", "stack", realcar="optional",
          note="perception node timing JSON (information)"),
    Topic("/diagnostics", "diagnostic_msgs/msg/DiagnosticArray", "stack",
          note="heartbeats (contract.Heartbeat, 0.2 s): course node 'perception_course' (stale when odom stops), "
               "driver 'laplab' (ready, mission running / done / failed; --as-gate); the AS node reads them"),
    Topic("/ac/as/state", "ac_msgs/msg/AsState", "stack",
          note="v2: AS node -> driver and car_bridge, latched, 20 Hz: state OFF / CHECK / READY / DRIVING / FINISHED / "
               "EMERGENCY, mission, DSSI, brake request, reason, blocking conditions"),
    Topic("/ac/as/select_mission", "ac_msgs/srv/SelectMission", "stack", kind="service",
          note="v2: served by the AS node; the car_bridge (dashboard switch) or the pit laptop selects the mission in "
               "OFF / CHECK"),
    # ------------------------------------------------------------------ the game / mock only
    Topic("/ac/sim/command", "ac_msgs/srv/SimCommand", "platform", kind="service", ac_only=True, realcar="none",
          note="teleport / reset: the car is placed by people (drive.py --platform realcar does not call it)"),
    Topic("/ac/sim/command_result", "ac_msgs/msg/SimCommandResult", "platform", ac_only=True, realcar="none"),
    Topic("/ac/ground_truth/ego/pose", "geometry_msgs/msg/PoseStamped", "platform", ac_only=True, realcar="none"),
    Topic("/ac/ground_truth/cones", "ac_msgs/msg/ConeArray", "platform", ac_only=True, realcar="none"),
    Topic("/ac/ground_truth/track_centerline", "nav_msgs/msg/Path", "platform", ac_only=True, realcar="none"),
    Topic("/ac/ground_truth/cone_markers", "visualization_msgs/msg/MarkerArray", "platform", ac_only=True,
          realcar="none"),
    Topic("/ac/debug/cone_detection_truth", "ac_msgs/msg/ConeArray", "platform", ac_only=True, realcar="none"),
    Topic("/ac/camera/<name>/depth/image_raw", "sensor_msgs/msg/Image", "platform", ac_only=True, realcar="none",
          note="the game's depth render (perception_node --source front); the car uses --source lidar"),
    Topic("/ac/overlay/path", "nav_msgs/msg/Path", "stack", ac_only=True, realcar="none"),
    Topic("/clock", "rosgraph_msgs/msg/Clock", "platform", ac_only=True, realcar="none"),
)

# ROS-internal topics / services every node has (not part of the contract)
_INTERNAL = re.compile(r"^/(rosout|parameter_events)$|/(describe|get|list|set)_parameters(_atomically)?$|"
                       r"/get_parameter_types$|/get_type_description$")
# Visualization for people (Foxglove, docs/20): /ac/viz/... publications are outside the contract (no node may consume
# them: a subscription to one is still a violation), so adding one does not change the contract version
_VIZ = re.compile(r"^/ac/viz/")


def _pattern(name: str) -> str:
    return re.sub(r"<[a-z_]+>", "*", name)


def _match(topic: str, t: Topic) -> bool:
    pat = _pattern(t.name)
    if "*" not in pat:
        return topic == t.name
    rx = "^" + re.escape(pat).replace(r"\*", "[^/]+") + "$"
    return re.match(rx, topic) is not None


def find(topic: str, direction: str | None = None, kind: str | None = None) -> list[Topic]:
    """Contract entries that a topic name matches (optionally only one direction / kind)."""
    return [t for t in TOPICS if (direction is None or t.direction == direction)
            and (kind is None or t.kind == kind) and _match(topic, t)]


def _norm_type(ty: str) -> str:
    return ty if "/msg/" in ty or "/srv/" in ty else ty.replace("/", "/msg/", 1)


def check_graph(graph: dict, platform: str = "realcar") -> list[dict]:
    """Violations of the contract by the stack nodes of a ROS graph.

    graph: {node: {"sub": [(topic, type), ...], "pub": [...], "cli": [...], "srv": [...]}} (the node's own
    subscriptions, publications, service clients and servers, as rclpy's get_*_names_and_types_by_node give them).
    A subscription / client must be provided by the platform or the stack (a contract entry of that topic and type);
    on the real car it must not be ac_only. A publication / server must be a stack entry. Returns
    [{"node", "what", "topic", "type", "why"}] (empty: the stack fits the contract)."""
    bad = []
    for node, io in graph.items():
        for what, kind in (("sub", "topic"), ("cli", "service"), ("pub", "topic"), ("srv", "service")):
            for topic, types in io.get(what, []):
                if _INTERNAL.search(topic) or (what == "pub" and _VIZ.match(topic)):
                    continue
                types = [types] if isinstance(types, str) else list(types)
                ents = find(topic, kind=kind)
                if what in ("pub", "srv"):
                    ents = [t for t in ents if t.direction == "stack"]
                why = ""
                if not ents:
                    why = "not in the contract" if not find(topic) else (
                        "the stack must not provide it" if what in ("pub", "srv") else "wrong kind")
                elif not any(_norm_type(ty) == t.type for ty in types for t in ents):
                    why = f"type {types} != contract {sorted({t.type for t in ents})}"
                elif platform == "realcar" and all(t.ac_only for t in ents):
                    why = "ac_only: the real car does not provide it"
                if why:
                    bad.append({"node": node, "what": what, "topic": topic, "type": ",".join(types), "why": why})
    return bad


def node_graph(node, names: list[tuple[str, str]]) -> dict:
    """{name: {"sub", "pub", "cli"}} of the given (node name, namespace) pairs, seen from an rclpy node. The servers
    are left out: rclpy's get_service_names_and_types_by_node crashes (access violation) on Windows / Fast DDS, and
    the stack nodes serve nothing but their parameter services (no create_service in apps/laplab)."""
    out = {}
    for name, ns in names:
        out[name] = {"sub": node.get_subscriber_names_and_types_by_node(name, ns),
                     "pub": node.get_publisher_names_and_types_by_node(name, ns),
                     "cli": node.get_client_names_and_types_by_node(name, ns)}
    return out


def markdown_table() -> str:
    """The contract table (docs/16 section 2): topic | type | direction | real car | note."""
    rows = ["| topic | type | from | real car | note |", "|---|---|---|---|---|"]
    for t in TOPICS:
        rc = "AC only" if t.ac_only else t.realcar
        rows.append(f"| `{t.name}` | `{t.type}` | {t.direction} | {rc} | {t.note} |")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------- heartbeat
class Heartbeat:
    """Per-node heartbeat on /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz): level OK, or WARN when the node
    has produced nothing for stale_s while it should (tick() marks an output). values: callable -> {key: value}."""

    def __init__(self, node, name: str, period_s: float = 1.0, stale_s: float = 0.0, values=None):
        from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
        self._A, self._S, self._KV = DiagnosticArray, DiagnosticStatus, KeyValue
        self.node, self.name, self.stale_s, self.values = node, name, stale_s, values
        self.pub = node.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.outputs = 0
        self.last = None
        self.expect = False            # set True while outputs are expected (stale -> WARN)
        self.timer = node.create_timer(period_s, self.publish)

    def tick(self) -> None:
        import time
        self.outputs += 1
        self.last = time.monotonic()

    def publish(self) -> None:
        import time
        st = self._S()
        st.name, st.hardware_id = self.name, "laplab"
        age = None if self.last is None else time.monotonic() - self.last
        stale = self.expect and self.stale_s > 0 and (age is None or age > self.stale_s)
        st.level = self._S.WARN if stale else self._S.OK
        st.message = "stale" if stale else "ok"
        vals = {"contract_version": CONTRACT_VERSION, "outputs": self.outputs,
                "last_output_age_s": "" if age is None else round(age, 3)}
        if self.values is not None:
            try:
                vals.update(self.values())
            except Exception as e:  # noqa: BLE001
                vals["values_error"] = str(e)
        st.values = [self._KV(key=str(k), value=str(v)) for k, v in vals.items()]
        arr = self._A()
        arr.header.stamp = self.node.get_clock().now().to_msg()
        arr.status = [st]
        self.pub.publish(arr)
