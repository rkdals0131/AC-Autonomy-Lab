# 16. AC → 실차 sim2real 계획 (S1)

목표: 게임(AC)에서 만든 제어기·정책·도구를 팀의 실차에 옮길 때, 무엇을 믿고 무엇을 다시 재야 하는지, 그리고 차를 처음 굴리는 날부터 자율 주행까지 어떤 순서와 합격 기준으로 가는지 정합니다. 실차 사양 → 모델은 docs/15, 액추에이터는 docs/14, 갭 지표는 docs/03 §8·docs/12 §4를 따릅니다.

## 1. 갭 사슬

```text
                (A) gapeval / dynfit hold-out (측정됨)
   AC 게임  ───────────────────────────────  DynEnv(AC 식별 v2/v3)
      │  (B) day-one 대리 측정 (docs/15 §5)            │
   사양 모델(프록시 사양 → DynEnv)                    │ 같은 구조·같은 도구
                                                         │
   사양 모델(실차 사양)  ──(D) day-one 갭──  실차  ──(C) 같은 도구──  DynEnv(실차 식별, 사후 모델)
```

| 고리 | 무엇을 | 어떻게 | 지금 |
|---|---|---|---|
| A | AC ↔ AC 식별 모델 | `gapeval.py`(폐루프 재주행, 한계 ay 표, DNF), dynfit hold-out 2초 | v2/v3: 한계 ay 0.1 m/s² 안, 2초 0.32–0.43 m |
| B | 사양만으로 만든 모델 ↔ AC | 프록시 사양(게임 파일 → 사양) → `vehicle_spec.build_model` → 같은 지표(`spec_eval.py`, `gapeval.py`) | docs/15 §5: day-one 갭의 크기와 원인 순위 |
| C | 실차 식별 모델 ↔ 실차 | 실차 bag으로 **같은** dynfit(`--sensors realcar`)·gapeval | 실차 후 |
| D | 실차 사양 모델 ↔ 실차 | B와 같은 방법 | 실차 첫 주. B의 결과가 기대값 |

B가 D의 예행입니다. AC 차의 데이터 시트(평문 INI)는 "팀이 CAD·데이터 시트로 아는 값"의 대역이고, 게임은 "실차"의 대역입니다. B에서 갭을 가장 많이 설명한 항목(docs/15 §5: 타이어 마찰)이 실차에서도 먼저 잴 것입니다.

## 2. 실차가 내야 할 ROS 인터페이스 (계약 v2, `apps/laplab/contract.py`)

도구(bagdata → dynfit/realcar, actuator ident, campaign, gapeval, drive.py, 추정기, MPC, 정책)와 스택 노드는 아래 토픽 이름과 메시지 형식만 봅니다. 실차 쪽 `car_bridge` 노드(CAN·INS·인버터 → ROS)가 "platform" 줄을 같은 이름·형식으로 내면 코드 변경 없이 씁니다. 실차에서 잴 수 없는 특권 채널은 **NaN**으로 채웁니다(스택은 NaN 채널을 None으로 읽고, realcar 적합은 NaN을 쓰면 바로 실패). 표의 원본은 `contract.TOPICS`이고 아래는 `contract.markdown_table()` 출력입니다. "AC only" 줄은 실차 스택이 쓰면 안 되는 것이고, `realcar_bringup`이 실행 중인 스택 노드의 그래프를 이 표와 대조합니다(§2.2).

| topic | type | from | real car | note |
|---|---|---|---|---|
| `/ac/ground_truth/ego/odom` | `nav_msgs/msg/Odometry` | platform | required | pose + twist of base_link (game: GT; car: INS). Stack nodes take the odom topic as a parameter (--odom), so an estimated odom can replace it |
| `/ac/vehicle/state` | `ac_msgs/msg/VehicleState` | platform | nan | applied steering (hand-wheel deg, + right) / pedals, IMU accel + rates in base_link, speed; rpm, lap fields NaN/0 on the car |
| `/ac/wheels/state` | `ac_msgs/msg/WheelState` | platform | nan | wheel speeds + road-wheel angles; loads, slips, forces NaN on the car |
| `/ac/imu/data_raw` | `sensor_msgs/msg/Imu` | platform | required |  |
| `/ac/gnss/fix` | `sensor_msgs/msg/NavSatFix` | platform | required |  |
| `/ac/gnss/vel` | `geometry_msgs/msg/TwistWithCovarianceStamped` | platform | required |  |
| `/ac/sensing/cones` | `ac_msgs/msg/ConeArray` | platform | optional | game: the relay's virtual detector; car: a cone detector on the car computer, if any |
| `/ac/camera/<name>/image_raw` | `sensor_msgs/msg/Image` | platform | required |  |
| `/ac/camera/<name>/camera_info` | `sensor_msgs/msg/CameraInfo` | platform | required |  |
| `/ac/lidar/<name>/points` | `sensor_msgs/msg/PointCloud2` | platform | required |  |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | platform | required | sensor mounts (vehicle_spec sensor fragment) |
| `/ac/sensors/config` | `std_msgs/msg/String` | platform | required | latched JSON: vehicle block (wheelbase_m, max_wheel_steer_deg, steer_lock_deg, ...) and sensors, = vehicle_spec sensor fragment; camera_stamp 'capture'. Stack nodes can read it from a file instead (--vehicle) |
| `/ac/drive/state` | `ac_msgs/msg/DriveState` | platform | required | armed / epoch / disarm_reason (DISARM_* incl. RES 9, FAULT 10) |
| `/ac/drive/control` | `ac_msgs/srv/DriveControl` | platform | required | arm / disarm, single owner, new epoch per arm |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | platform | required | platform health (EPS, inverter, INS as key values) and the stack's heartbeats |
| `/ac/as/car` | `ac_msgs/msg/AsCarSignals` | platform | required | v2: the car's AS signals, >= 20 Hz: DSMS, DSB armed / fired, brake pressure ok, RES / stop button, start-button count (go), standstill. The safety chain itself is the car's |
| `/ac/drive/command` | `ac_msgs/msg/DriveCommand` | stack | required | normalized steer [-1, 1] + left, throttle / brake [0, 1]; the lease (200 ms) is the driver's heartbeat |
| `/ac/perception/cones` | `ac_msgs/msg/ConeArray` | stack | required | perception node: base_link, capture stamp |
| `/ac/perception/map` | `ac_msgs/msg/ConeArray` | stack | required | course node: map cones, odom frame, 2 Hz |
| `/ac/perception/course` | `ac_msgs/msg/CourseEstimate` | stack | required | course node -> driver, latched |
| `/ac/perception/course_cmd` | `ac_msgs/msg/CourseCommand` | stack | required | driver -> course node (reset) |
| `/ac/perception/stats` | `std_msgs/msg/String` | stack | optional | perception node timing JSON (information) |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | stack | required | heartbeats (contract.Heartbeat, 0.2 s): course node 'perception_course' (stale when odom stops), driver 'laplab' (ready, mission running / done / failed; --as-gate); the AS node reads them |
| `/ac/as/state` | `ac_msgs/msg/AsState` | stack | required | v2: AS node -> driver and car_bridge, latched, 20 Hz: state OFF / CHECK / READY / DRIVING / FINISHED / EMERGENCY, mission, DSSI, brake request, reason, blocking conditions |
| `/ac/as/select_mission` | `ac_msgs/srv/SelectMission` | stack | required | v2: served by the AS node; the car_bridge (dashboard switch) or the pit laptop selects the mission in OFF / CHECK |
| `/ac/sim/command` | `ac_msgs/srv/SimCommand` | platform | AC only | teleport / reset: the car is placed by people (drive.py --platform realcar does not call it) |
| `/ac/sim/command_result` | `ac_msgs/msg/SimCommandResult` | platform | AC only |  |
| `/ac/ground_truth/ego/pose` | `geometry_msgs/msg/PoseStamped` | platform | AC only |  |
| `/ac/ground_truth/cones` | `ac_msgs/msg/ConeArray` | platform | AC only |  |
| `/ac/ground_truth/track_centerline` | `nav_msgs/msg/Path` | platform | AC only |  |
| `/ac/ground_truth/cone_markers` | `visualization_msgs/msg/MarkerArray` | platform | AC only |  |
| `/ac/debug/cone_detection_truth` | `ac_msgs/msg/ConeArray` | platform | AC only |  |
| `/ac/camera/<name>/depth/image_raw` | `sensor_msgs/msg/Image` | platform | AC only | the game's depth render (perception_node --source front); the car uses --source lidar |
| `/ac/overlay/path` | `nav_msgs/msg/Path` | stack | AC only |  |
| `/clock` | `rosgraph_msgs/msg/Clock` | platform | AC only |  |

시각화 토픽 `/ac/viz/...`(Foxglove 대시보드, docs/20)은 사람이 보는 정보라 계약 밖입니다. 스택 노드가 내는 것은 그래프 대조에서 빼고, 어떤 노드도 구독하면 안 됩니다(구독은 위반으로 잡힘). 그래서 더하거나 빼도 계약 버전은 그대로입니다.

조향 의미: `VehicleState.steering_deg_applied`는 **핸들 각도(deg, + 오른쪽)**, 정규화 명령 1.0 = `vehicle.steer_lock_deg`(= 최대 바퀴각 × 조향비, `vehicle_spec.sensor_fragment`가 씀). `DriveCommand.steer`는 [-1, 1], + 왼쪽(스택 내부 규약, car_bridge가 부호를 바꿔 EPS로).

### 2.1 계약 버전

`contract.CONTRACT_VERSION`과 `CourseEstimate.contract_version`·`CourseCommand.contract_version`이 같은 값을 실어 나릅니다. 메시지 필드를 바꾸거나 토픽을 더하고 빼면 버전을 올리고 아래 표와 `contract.HISTORY`에 한 줄을 씁니다.

| 버전 | 날짜 | 바뀐 것 |
|---|---|---|
| 1 | 2026-12-04 | 첫 고정. 코스 토픽을 타입 메시지로(`ac_msgs/CourseEstimate`·`CourseCommand`, 전에는 `std_msgs/String` JSON. 소비자는 `--transport auto`로 옛 설치에서도 JSON으로 동작, 한 릴리스 뒤 제거). `DriveState.DISARM_*` 상수(RES 9, FAULT 10 추가: 스택은 이 둘로 해제되면 스스로 다시 arm하지 않음). `/diagnostics`(플랫폼 상태와 코스 노드 heartbeat). 스택 노드의 odom 입력 토픽은 파라미터(`--odom`, L1의 추정 odom으로 바꿀 수 있음). |
| 2 | 2026-12-04 | 자율주행 상태 기계(§2.3). 토픽 추가만: `/ac/as/car`(`AsCarSignals`, 플랫폼), `/ac/as/state`(`AsState`, 스택의 AS 노드), `/ac/as/select_mission`(`SelectMission`). 드라이버는 AS DRIVING에서만 arm(`drive.py --as-gate`). 스택 heartbeat 0.2 s(드라이버 `laplab`: ready·mission, 코스 노드). v1 토픽·메시지는 그대로라 v1 소비자는 그대로 동작하고(`contract.SUPPORTED_VERSIONS` = 1, 2), v1 car_bridge(`/ac/as/car` 없음)에는 `realcar --no-as`로 v1 흐름을 씁니다. |

### 2.2 AC 없는 bringup (`pixi run realcar`)

`apps/laplab/realcar_bringup.py`가 실차 스택을 한 번에 띄웁니다: AS 노드(`as_state.py`, §2.3) + (LiDAR 인식 노드) + 코스 노드(`perception_course.py`, CourseEstimate) + `drive.py --platform realcar`(MPC + st 추정기, 그립 저장소, 사양에서 만든 모델). 재매핑 인자: `--odom`, `--cones`, `--lidar`, `--camera`, `--vehicle`(사양 또는 센서 조각; 사양이면 DynEnv 모델·MPC 설정을 여기서 빌드). realcar 모드의 drive는 텔레포트·sim command·게임 락을 쓰지 않습니다. AS 노드를 먼저 띄우고 미션이 정해지면(`--mission` 또는 car_bridge의 선택) 그 미션의 코스·드라이버 설정으로 나머지를 띄웁니다. drive(`--as-gate`)는 출발점에서 정지를 기다려 arm 없이 콘을 보고 코스를 받아 MPC를 빌드한 뒤 준비를 알리고, AS가 DRIVING이 되면 arm합니다(사람이 차를 출발점에 둠). v1 car_bridge에는 `--no-as --event ...`(정지 후 arm, v1 흐름).

`--mock <track>`은 같은 스택을 AC 없이 ROS_DOMAIN_ID 54(`LAPLAB_MOCK_DOMAIN`으로 바꿈: 한 PC에서 여러 실행을 나눌 때. 프로세스 안에서 설정하고 노드 안에서 확인: pixi 활성화가 게임의 43을 넣으므로. 43이면 거부) 위에서 돌립니다. 기본 플랫폼은 `apps/laplab/dyn_platform.py`(`--mock-plant dyn`)입니다. 스택과 같은 DynEnv 모델(사양에서 빌드, 또는 `--plant <모델>`)을 실시간 60 Hz로 돌려 계약의 플랫폼 토픽을 냅니다: GT odom, `/ac/vehicle/state`, 휠(각속도·조향·반경, 하중·슬립은 NaN), `DriveState`, `/ac/sensors/config`, 콘(relay의 가상 콘 검출기 `simulate_cone_scan`을 옮김: 시야·거리·가림·검출 확률·잡음·색 오류, 프리셋의 20 Hz). QoS는 relay와 같고, 명령 lease 200 ms(`contract.COMMAND_LEASE_S`, 끊기면 그 epoch는 다시 arm하지 않음), 해제 중에는 전제동, 텔레포트는 해제 중에만 받습니다. 예전 운동학 플랫폼(mock_ac + ac_relay, 공유 메모리 이름공간 `realcar_mock_<domain>`)은 `--mock-plant kinematic`으로 남겨 둡니다. 차를 출발점에 두는 일만 bringup이 sim command로 대신합니다. 차 쪽 AS 신호와 사람의 조작은 bringup 안의 sim car_bridge(`SimCarBridge`)가 냅니다: DSMS on, 미션 선택 전 시작 버튼 한 번(효과 없어야 함), 미션 선택, RTAD가 보이면 시작 버튼, `--scenario res`면 주행 중(6 m/s 이상) RES, `--scenario heartbeat`면 주행 중 코스 노드 정지. `--game <track>`은 같은 것을 돌고 있는 게임의 relay(도메인 43) 위에서 게임 락을 잡고 돌립니다. 끝나면 판정을 냅니다: 모든 프로세스가 drive가 끝날 때까지 살아 있음, drive 종료 코드 0, 에피소드 완주(콘 0, 코스 이탈 없음), 코스 노드의 CourseEstimate를 받아 달림, 명령이 범위 안, 폐루프로 실제로 움직임(20 m 이상, 3 m/s 이상), 스택 노드가 계약 토픽만 씀. 이 판정은 `tests/python/test_realcar_bringup.py`가 기능 시험으로 돌립니다.

**추정 상태로 달리기(`--localization cones|gnss|dr`).** 위치추정 노드(`localization.py node`, docs/07 §8)를 스택에 넣고, 코스 노드와 drive가 GT(또는 차의 INS) 대신 그 출력 `/ac/estimation/odom`으로 달립니다. 센서는 `--odom`에서 realcar.NOISE로 에뮬레이션합니다(`--loc-seed`, 기본 `--seed`). `--wheel-cal <cal.json>`은 유효 회전반경 보정을 위치추정 노드와 drive의 측정 슬립비에 줍니다. 노드의 출력은 계약의 odom 자리(`--odom` 재매핑)라 그래프 검사는 그 이름으로 봅니다. mock에서는 judge(`judge.py --driver stack`, 플랫폼 GT)가 함께 떠서 공식 기록·콘·정지를 냅니다(보고서 `judge`, 기록 랩 + 콘 벌점 `timed_s`). 판정 `judge_clean`은 두 기록 랩, 콘 0, 그리고 judge의 정지 구역이 탈출 차선 콘에서 왔을 때 그 안에 섰는지입니다(탈출 콘이 없는 배치에서 judge와 drive의 대체 구역이 다름). 추정 상태일 때는 drive의 프레임 기록이 추정이므로 이 값이 기준입니다. 게임에서는 judge를 따로 띄웁니다.

결과(2026-12-04, FSK-2026-Skidpad mock, 대리 사양, 기능 시험 실행): 합격. KSAE 스키드패드 완주(콘 0, 241 m, 원 2바퀴 12.96 s / 12.94 s). 정정(F1): 여기 있던 "MPC가 발진 뒤 프레임의 98 %를 몰았다"는 운동학 mock에서 나온 값이 아닙니다. 그 날의 mock 기록(I1 자신의 것 포함)은 모두 폴백 100 %였고, 98 %는 DynEnv(사양 모델)에서만 재현됩니다. 원인과 DynEnv 플랫폼 결과는 아래 "고친 것(F1)"에 있습니다. 코스 노드의 정지 맞춤은 트랙 배치와 원 중심 0.08–0.13 m, 반지름 0.01–0.12 m 차이였습니다(허용 0.4 m, 같은 날 다른 실행). 드라이버는 CourseEstimate를 매 초 받아 재적합을 반영했습니다. 명령은 범위 안이었고, 스택 노드는 `laplab`·`perception_course` 둘이며 계약 위반 0입니다. 노드 안에서 본 도메인은 52였습니다. 판정에는 "MPC가 발진 뒤 프레임의 절반 이상을 몰았음"도 들어 있습니다.

AS 상태 기계 결과(2026-12-04, 계약 v2, `--scenario`별, 시각은 bringup의 같은 시계):
- mock 스키드패드 미션(3회, 기능 시험 1회 포함): OFF → CHECK → READY → DRIVING → FINISHED. 미션 선택 전 시작 버튼은 무시, go 전 arm·스로틀 0, CHECK 16–48 s(드라이버의 콘 보기와 MPC 빌드를 기다림, 최소 5 s), go → DRIVING 0.05 s, DRIVING → arm 0.01–0.05 s, 완주(콘 0, 240 m) 뒤 FINISHED(정지, 해제, 래치). 세 번 모두 "MPC가 몰았음"만 불합격: 넘겨받을 때 slack 23 이상이 줄지 않다가 풀이 하나가 150 ms 감시 시간을 넘겨 끝까지 trim이 몰았습니다. 기계 부하 87–91 %(게임 + 다른 일괄 작업)였고, 같은 때 AS 없는 v1 흐름(`--no-as`) 대조 실행도 완주했지만 MPC 비율 0이었습니다(다른 대조 실행 하나는 코스 노드의 첫 맞춤이 6.7 s 걸려 출발 전에 끝남). AS 게이트 탓이 아니라 운동학 mock 문제이고(부하는 앞당길 뿐, 아래 "고친 것(F1)"), 게임에서는 MPC가 100 % 몰았습니다. 판정 기준은 그대로 둡니다.
- mock RES(2회, 6 m/s에서): EMERGENCY까지 0.02–0.03 s, 첫 전제동(스로틀 0, 브레이크 1) 0.01–0.05 s, 정지 0.4–0.6 s, RES를 놓은 뒤에도 EMERGENCY 유지, 해제. 합격.
- mock heartbeat(6 m/s에서 코스 노드 정지): 마지막 heartbeat 뒤 1.00–1.03 s에 `heartbeat:perception_course`로 EMERGENCY, 첫 전제동 0.01–0.08 s, 정지 0.9–1.0 s, 래치. 합격. 같은 부하에서 첫 실행은 드라이버의 한 프레임이 250 ms 걸려 lease가 먼저 끊겼고(`disarm:TIMEOUT`으로 EMERGENCY), 이 과정에서 bringup의 Ctrl+C가 자식에 닿지 않던 문제(부모의 "Ctrl+C 무시"가 상속돼 10 s 뒤 강제 종료)를 찾아 고쳤습니다. 판정 시간은 마지막 heartbeat부터 잽니다(제한 1.0 + 0.5 s).
- 게임(ACL `acl_proving_ground-all`, ucm_2016, 도메인 43, 게임 락, 식별 모델 v3 + 게임의 센서 설정): 스키드패드 미션 OFF → CHECK(16.3 s) → READY → go → DRIVING(0.05 s) → FINISHED(DRIVING 뒤 35.5 s, 정지·해제), 콘 0, 245 m, 원 2바퀴 7.90 s / 7.93 s, MPC가 발진 뒤 프레임 100 %를 몰았습니다. RES(5.97 m/s): EMERGENCY 0.04 s, 첫 전제동 0.03 s, 정지 0.52 s, 래치, drive는 스스로 해제하고 멈춤(종료 코드 2). 게임 그래프에는 다른 작업의 `perception_course`(v1, `/ac/estimation/odom` 구독)가 같은 이름으로 있어 미션 실행의 그래프·코스 판정 두 줄만 그 노드 때문에 불합격이었습니다(우리 노드는 위반 없음).

이 과정에서 찾아 고친 것:
- MPC 감시 시간(`mpc_deadline_s` 기본 0.25 s)이 명령 lease(200 ms)보다 깁니다. 풀이가 멈추면 차가 해제됩니다. (F1에서 기본 0.1 s = lease의 절반으로 고침. 아래.) 재무장을 켠 실행 하나에서 제어 스레드가 0.86 s 멈춰 lease가 끊긴 것은 재무장 프레임이 다음 예비를 백그라운드에서 올리던 탓으로 보입니다(GIL 다툼, 보통 아래 우선순위: docs/10 §12.5).
- 부하가 큰 기계(게임 + 다른 일괄 작업으로 CPU 100 %)에서는 drive가 보통 우선순위일 때 MPC 풀이가 150–250 ms까지 늘었습니다. bringup은 drive와 플랫폼(mock_ac, relay)을 보통 이상 우선순위로 띄웁니다(차의 컴퓨터에서는 제어기가 첫 작업).

고친 것(F1, 2026-12-04):
- 운동학 mock에서 MPC가 넘겨받지 못한 원인: mock_ac는 운동학 모델(미끄럼 없음, 조향 즉시, 가속 7.5 m/s² 고정)이라 넘겨받는 순간(0.6 s, 4 m/s) 앞 마찰 타원 slack이 22.9였고 천천히 줄었습니다. slack 폴백이 이어지다 status 4 QP에 NaN이 섞였고, 다음 호출이 돌아오지 않아(기한 초과) 끝까지 trim이었습니다. ROS·부하 없는 오프라인 재생과 I1의 커밋에서도 똑같아서, 부하나 병합(L1·S2·B1)이 원인이 아닙니다. 부하는 기한 초과를 앞당길 뿐입니다.
- 기한 기본 0.1 s = lease의 절반(`contract.SOLVE_DEADLINE_MAX_S`). `drive.py --env ros`와 bringup은 더 큰 값을 거부합니다. bringup의 기한·재무장 덮어쓰기(0.15 s, 재무장 0)는 없앴습니다.
- lease 안에서 아무것도 불러오지 않음: `drive.py`가 준비를 알리기 전에(해제 상태) `MpcDriver.prepare`가 솔버와 예비를 올리고 둘 다 워밍업합니다(준비 18–110 ms). arm 뒤에는 미리 올린 예비만 바꿔 끼웁니다.
- 한 번의 기한 초과가 MPC를 끝까지 빼지 않음: 늦게라도 돌아온 호출은 그 인스턴스를 되살리고(`mpc_revive_max` 3), 돌아오지 않으면 예비로 바꿉니다. 어느 쪽이든 trim이 모는 동안 그림자로 `mpc_rearm_s`(0.5 s) 연속 기한 안·slack 낮음이어야 다시 몹니다. status 4 QP에 NaN이 있으면 그 인스턴스는 바로 은퇴합니다. 운동학 플랜트 오프라인 폴백 100 % → 7.4 %.
- ROS 경로의 `drive.py`는 보통 이상 우선순위(전에는 실차 경로에서 스스로 보통 아래로 낮추고 있었음). 에피소드마다 명령 간격(`cmd_gaps`)과 MPC 요약(hang, 되살림, 재무장, 준비)을 기록하고 판정 요약에 냅니다.
- 코스 노드에 보내는 reset이 사라지던 문제: 명령 토픽은 volatile이라 코스 노드의 구독이 새 publisher와 맞기 전에 보낸 reset은 없어집니다(DynEnv 플랫폼 첫 실행에서 "8 s 안에 코스 없음"). `RosCourseClient.send`가 구독이 맞을 때까지(최대 3 s) 기다립니다.

DynEnv 플랫폼 결과(2026-12-04, FSK-2026-Skidpad, 대리 사양, 도메인 56, 보통 부하): 

- 미션 4회(이 중 3회 끝까지): 합격 3회, MPC 비율 0.988–0.991(나머지는 넘겨받는 순간과 slack 폴백 10–15 프레임), hang 0, 콘 0, 239–240 m, 준비 18–20 ms(예비와 워밍업 포함). 명령 간격 최대 82–139 ms(lease 절반 초과 0–1회), p99 25–32 ms, 플랫폼 lease 끊김 0. 남은 1회는 코스 노드가 시작하자마자 접근 위반(0xC0000005)으로 죽어 불합격이었습니다(판정이 크래시를 잡음). 한 번만 났고 원인은 아직 모릅니다(그 직전 실행이 heartbeat 시나리오였지만, 다른 heartbeat 실행 뒤의 미션 2회는 정상).
- RES 1회, heartbeat 2회: 합격(EMERGENCY까지 0.06 s / 마지막 heartbeat 뒤 1.03 s, 정지 0.67–0.72 s).
- 플랫폼의 한 프레임이 0.3–1.3 s 늦은 일이 해제 중(CHECK 단계)에 몇 번 있었습니다. 주행 중에는 없었고, 어디서 늦는지 `platform_stats.json`의 `slow`에 남깁니다.
- 게임(2026-12-04 17:21–17:24, ACL `acl_proving_ground-all`, ucm_2016, S2의 sim car_bridge, 식별 모델 v3, 기본값 그대로: 기한 0.1 s, 재무장 켬): 스키드패드 미션 합격, 콘 0, 243 m, MPC 100 %, hang 0, 명령 간격 최대 90 ms. 가속 미션 합격, 콘 0, 75 m, 15.0 m/s, MPC 100 %, 명령 간격 최대 70 ms. 두 미션 모두 `disarmed:TIMEOUT` 다시 시작 0.

스택에서 찾은 AC 전용 의존과 처리:
- `ros_env`의 `/ac/sim/command`·`/ac/sim/command_result`(텔레포트 리셋): `--platform ac`에서만. realcar는 정지 대기 후 arm.
- `perception_node --source front`의 깊이 영상(`/ac/camera/<name>/depth/image_raw`): 게임 렌더. 실차는 `--source lidar`.
- `/ac/sensors/config`(차량 블록·센서 장착): 계약 표에 넣음. 실차 car_bridge가 내거나, 스택 노드에 `--vehicle <파일>`.
- MPC의 TC는 `slip_ratio`를 읽는데 실차는 NaN입니다. 휠속도 + 추정 vx + 보정 반경으로 만든 측정 슬립비(`slipmeas.py`, docs/10 §14)를 씁니다. 실차와 추정 odom에서는 기본값이 `--slip measured`입니다.

- 시간: 모든 stamp는 하나의 시계(PTP 또는 차량 컴퓨터 시계). 센서 stamp는 측정 시각, 명령은 발행 시각. `latency.py`와 같은 방식으로 명령 → 바퀴각 응답 지연을 잽니다.
- 녹화: MCAP + zstd_fast(기존 녹화기 설정 그대로).
- 주행 기록: drive.py/campaign이 실차에서도 `trials.jsonl`·`runs.jsonl`·`traj/`를 쓰므로 `gapeval.py --sessions <실차 세션> --maneuver-session <실차 sysid 세션>`이 그대로 돕니다.

#### 스키드패드 미션: 기록, 결승 뒤 정지, 판정 (G1, 2026-12-04)

- 기록: 오른쪽 2바퀴째 + 왼쪽 2바퀴째의 합 + 콘 0.125 s(`ksae` 채점, docs/03 4장). 보고서의 에피소드에 `record_s`, `record_rule`, `lap_times`, `timed_sum`이 있습니다. 실차의 공식 기록은 대회 계측기가 정하고, 이 값은 스택의 추정 코스 위 계측입니다.
- 결승 뒤: 다섯 번째 통과(기록 확정) 뒤 차는 탈출 직선을 따라가서 **코가 탈출 차선의 마지막 콘 쌍을 넘지 않게** 완전히 선 다음 AS Finished입니다(사용자 규칙, 제40조 ④).
  - 정지선은 코스 노드가 지도에 올린 탈출 차선 콘에서 구합니다(양쪽 콘 줄의 끝 중 먼 쪽, 줄 간격 10 m 이하). 결승 마커 뒤에 콘이 없으면 결승 마커 + 6 m입니다. 이것은 가정이고, 현장에서 실제 구역을 재야 합니다.
  - 정지 제동은 계획 그립 안의 감속(최대 5 m/s², 계획 그립 가속도의 절반)이고, 여유는 그 회차 그립 사후분포의 제동 거리 불확실성 + 0.3 m입니다(docs/10 §13.12).
- 판정 `stopped_in_area`: 정지 상태에서 코가 마지막 콘 뒤, 뒤끝이 결승 마커 뒤, 차체가 차선 안. 드라이버가 끝낸 코스(추정)로 보고, 레이아웃을 아는 mock·게임에서는 GT 자세로도 봅니다(`stop_area_gt`). 결과의 `nose_to_last_cone_m`이 코와 마지막 콘 사이 거리(양수 = 뒤)이고, `exit_cones`는 정지선을 구한 콘입니다.
- 결과: DynEnv mock과 게임 수치는 docs/10 §13.12. 게임 5회(빈 저장소 2, 저장된 사후분포 3, 마지막 1회는 최종 코드) 합격, 기록 9.61–9.69 s, 코가 마지막 콘 0.42–1.88 m 뒤. DynEnv ACL 4회는 추정 정지선 0.83–0.84 m 뒤에 섰고, GT 마지막 콘 기준 0.07–0.95 m 뒤.
- 알려진 문제: 추정 지도의 정지선이 실제와 −0.04–+0.81 m 다릅니다(처음 지도에 들어간 먼 콘의 위치 오차). 여유의 위치 몫 0.3 m를 넘는 경우가 있어(DynEnv ×0.7 b: GT 기준 0.07 m만 남음), 실차 전에 탈출 차선 콘의 지도 정확도를 확인해야 합니다.
- 탈출 차선 끝 콘은 차가 다가갈 때야 지도에 들어오므로 정지 단계에서도 코스 노드의 새 코스를 적용합니다(`RemoteRefit`).

#### 정지 단계의 lease 끊김: 전체 GC와 우선순위 역전 (K1, 2026-12-04)

U1이 런처에서 돌린 게임 스키드패드 미션(R2 4.860 + L2 4.794 = 9.654 s)은 정지 단계에서 명령 간격이 263 ms가 되어 lease(200 ms)가 끊겼습니다(`disarm:TIMEOUT` → EMERGENCY). 차는 결승 마커 8 cm 앞에 섰고 판정은 DNF `stop_before_finish`였습니다. lease와 기한 0.1 s는 그대로 둡니다. 고친 것은 루프가 늦지 않게 하는 쪽입니다.

- 계측: `AcRosEnv.cmd_gap_summary()`가 프레임마다 루프를 구간으로 나눠 잽니다. `act`는 두 프레임 사이 호출자의 일(드라이버·타이머·기록), `send`는 `after_send`, `wait`는 다음 프레임 대기이고 `spin`은 그 대기 중 가장 긴 `spin_once` 한 번, `drain`은 프레임 뒤에 쌓인 콜백입니다. 구간마다 p50/p99/max를 냅니다. 50 ms 넘게 늦은 명령(`late`)마다 늦은 구간, 그때 살아 있던 스레드, 그 사이 GC 시간(`gc_ms`, `gc.callbacks`)을 남깁니다. 에피소드의 `cmd_gaps`에 들어가고 bringup 보고서에도 나옵니다.
- 원인: 무거운 계산이 아니었습니다. refit 작업(코스 + 경로 + MPC `set_path`)은 혼자 돌면 약 50 ms이고, 정지 단계의 MPC 호출은 0.1–1.3 ms였습니다. 늦은 명령은 모두 루프 바깥에서 루프가 멈춘 경우였습니다.
  - **전체 GC(2세대)**: 모든 스레드를 멈추고 힙 전체를 훑습니다. 힙은 프레임 기록 때문에 실행 끝으로 갈수록 커집니다. 그래서 정지 단계에서 가장 깁니다. mock의 늦은 명령은 정지 무렵 refit 작업 중의 2세대 GC 66.6–69.5 ms였습니다(그 명령 간격 89–94 ms).
  - **우선순위 역전**: GC는 할당하던 스레드에서 돕니다(대개 refit 작업 스레드). 이 스레드와 MPC 풀이 스레드는 보통 스레드 우선순위였습니다. 부하가 있으면 GIL을 쥔 채 선점되고, 그동안 루프는 GIL을 못 받습니다. 기계가 바쁠 때(다른 에이전트 작업, 게임) mock에서 `spin_once(5 ms)` 한 번이 107 ms, 풀이 2.2 ms인 MPC 호출이 97.8 ms 걸렸습니다.
  - 게임 실행(U1)에서 lease 절반을 넘은 세 번(t = 2.6, 10.9, 24.7 s)은 모두 코스 payload가 와서 refit 작업이 돌던 때였습니다. 마지막 것은 payload 25가 온 지 50 ms 뒤였습니다. 그 기록에는 구간 계측이 없어서 263 ms 안의 몫은 재지 못했습니다.
- 고친 것(`drive.py --env ros`, `lowprio.py`):
  - `ControlThreads`: 루프 스레드와, 루프가 기다리는 GIL을 쥘 수 있는 스레드(MPC `mpc-solver`·`mpc-spare`, `refit`)를 `THREAD_PRIORITY_TIME_CRITICAL`로 올립니다. 이 우선순위는 프로세스 등급과 상관없이 기준 15라서, 보통 작업도 낮춰진 프로세스 등급도 루프를 CPU에서 밀어내지 못합니다. 명령을 보낸 직후마다 새로 생긴 스레드를 올립니다.
  - `LoopGC`: 에피소드 동안 자동 GC를 끕니다. 명령을 보낸 직후(다음 프레임이 오는 중) 할당이 700개를 넘으면 젊은 세대만 모읍니다(0.4–0.7 ms). 전체 GC는 에피소드가 끝난 뒤에 돕니다. 실행 중에 늙은 세대의 순환 쓰레기는 쌓이기만 하고, 한 미션 길이에서는 문제가 없습니다.
  - GIL 전환 간격 5 ms → 1 ms(`sys.setswitchinterval`): 작업 스레드가 GIL을 루프에 더 빨리 돌려줍니다.
- 결과(DynEnv mock, FSK-2026-Skidpad, 대리 사양, 도메인 64, 보통 우선순위 바쁜 프로세스 4개 + 평소 부하): 

  | 실행 | 명령 간격 최대 | p99 | 2세대 GC 최대 | `act` 최대 | `wait` 최대 | 50 ms 넘은 명령 |
  |---|---|---|---|---|---|---|
  | 고치기 전 | 93.5 ms | 25.7 ms | 69.5 ms | 31.5 ms | 75.8 ms | 1 |
  | 고치기 전, 합성 부하 없음, 기계 바쁨 | 100.7–136.2 ms | 25.5–53.1 ms | (미계측) | 98.6–134 ms | 108.8 ms | 1–8 |
  | 고친 뒤 | 38.8 ms | 24.5 ms | 없음(1세대 최대 0.4 ms) | 30.4 ms | 19.4 ms | 0 |

- 게임(2026-12-04 21:50–21:52, `acl_proving_ground-all`, ucm_2016, 식별 모델 v3, U1과 같은 명령, event judge와 함께): 스키드패드 미션 2회 모두 합격(FINISHED, lease 끊김 0)했습니다. judge 공식 기록은 9.580 s와 9.631 s, 콘 0입니다. 정지는 구역 안이었고 코가 마지막 콘 0.25 m / 0.33 m 뒤, 뒤끝이 결승 3.69 / 3.61 m 뒤였습니다. 명령 간격 최대는 49.1 / 35.2 ms(p99 22.7 / 22.4 ms)이고, 50 ms 넘은 명령과 2세대 GC는 없었습니다.
- 시험: `tests/python/test_realcar_bringup.py`의 `test_skidpad_mission_keeps_the_lease_under_cpu_load`(slow)입니다. 바쁜 프로세스 4개를 띄우고 mock 미션을 돌립니다. 판정 전부(정지 구역 안, FINISHED, 크래시 없음), 플랫폼 lease 끊김 0, 명령 간격 최대가 lease의 절반 미만이어야 합니다.
- 남은 것: 정지 단계에 들어갈 때 MPC `stop_mode`가 그립 저장소에 파일을 씁니다(`save_grip`, 루프 안의 동기 I/O). 이번 원인은 아니지만, 디스크가 느리면 그 한 프레임이 늦습니다. MPC 담당에게 넘겼습니다.

#### K1 뒤에 남은 lease 끊김: 프로세스 길들이기 도구가 우선순위 등급을 내림 (K2, 2026-12-05)

K1 뒤에도 가끔 lease가 끊겼습니다. G2의 게임 recovery 시도 하나(344 ms 간격 한 번, GC 아님), V1의 viz 끔 mock 미션(출발 직후 281 ms, CPU 94 %), G2의 첫 슬롯(모든 시도 `disarm:TIMEOUT`)입니다. lease 200 ms와 기한 0.1 s는 그대로 둡니다.

- 원인: 개발 PC에서 도는 프로세스 길들이기 도구(예: Process Lasso의 ProBalance)입니다. 바쁜 **보통 등급** 프로세스를 잠깐 보통 아래로 내렸다가, 끝나면 처음 본 등급으로 "복원"합니다(도구의 로그와 설정은 읽기만 했습니다).
  - 실험: 보통 등급으로 바쁘다가 제한된 프로세스가 스스로 보통 이상으로 올라가도 몇 초 뒤 도구가 **보통으로 되돌렸습니다**. 처음부터 보통 이상인 프로세스는 건드리지 않았습니다(12 s 바쁨, 조치 0).
  - 우리 실시간 프로세스(drive.py, recovery.py game, dyn_platform)는 셸·스크립트에서 보통 등급으로 시작합니다. 무거운 import 뒤에야 `above_normal()`을 불렀으므로 그 사이 제한되면 이후 보통이나 보통 아래로 돌아갑니다.
  - 기록: 도구의 로그에 python.exe 제한이 몇 시간에 수백 회, 보통 등급으로 띄운 relay 제한도 시작 직후 한 번 있었습니다. G2의 끊긴 시도와 같은 시각에 python 프로세스 하나가 제한·복원됐습니다. 로그에 명령줄이 없어 그것이 recovery 프로세스였는지는 확정하지 못합니다.
- 기제: 등급이 내려가도 루프 스레드는 시간 임계(K1)라 그대로입니다. 그러나 프레임과 명령을 나르는 DDS 스레드, 시작 중인 import, ControlThreads가 아직 올리지 않은 새 스레드는 등급의 기본 우선순위로 내려가 배치 작업 아래가 됩니다.
  - 재현: DynEnv mock, 도메인 69, `recovery.py game` mpc_new, SET_VELOCITY 킥. 바쁜 프로세스 4개와 플랫폼·러너를 코어 4개에 묶어 기계를 포화시켰습니다.
    - 러너를 idle 등급으로 내리면 프레임이 1 s 끊겨 `stale_ground_truth`로 끝났습니다(두 시도 모두).
    - 시작 중에 내리면 플랫폼이 첫 프레임도 못 냈고, 러너는 relay를 기다리다 `relay_stall`이 났습니다.
    - 같은 조건에서 보통 이상 등급을 지키면 명령 간격 최대 36 ms였습니다.
- 확인했고 원인이 아닌 것(같은 재현에서):
  - SET_VELOCITY 경로: `call_async`는 기다리지 않고 결과는 spin에서 받습니다. 킥 4회 중 명령 간격 최대 32–36 ms였습니다.
  - DDS 발견: 2.5 s마다 새 참여자 35개가 붙어도 최대 35 ms였습니다.
  - 작업 집합 정리: SmartTrim처럼 drive와 플랫폼을 5 s마다 `EmptyWorkingSet`했습니다(drive 283 → 17 MB). 명령 사이 페이지 폴트는 최대 4489개였지만 간격은 최대 40 ms였습니다. 다만 메모리 부하 69 %에서 잰 값이고, SmartTrim은 75 % 이상에서 돕니다.
  - 타이머 해상도: `spin_once(5 ms)`가 최대 16.6 ms(15.6 ms 틱)입니다. 대기 중 80 ms 재전송이 있어 lease에는 닿지 않습니다.
  - 예비 솔버 교대: 늦은 명령 기록의 스레드는 `mpc-solver` 둘뿐이었습니다.
  - 기준(주입 없음, 부하 4 + 메인 세션 시험): 4회 최대 32–36 ms, p99 20 ms, 플랫폼 lease 끊김 0이었습니다.
- 각 사례:
  - G2 344 ms: 늦은 명령이 `act` 구간이었지만, act_ms 7.8 ms와 이전 프레임이 정상이었습니다. 시간은 step 입구에서 publish 사이에 사라졌습니다. 위 제한 시간과 겹칩니다. 강등 재현에서도 같은 모양의 늦은 명령이 나왔습니다(act 10–12 ms, publish 0.1 ms, 간격 53–91 ms). 다만 그 재현은 진단 덤프(`faulthandler`)가 켜진 상태였고, 그 덤프 스레드도 굶어 루프를 붙잡았습니다. 그래서 덤프는 지웠고, 정확한 대기 지점은 확정하지 못했습니다.
  - V1 281 ms: drive와 플랫폼이 같이 멈췄습니다(플랫폼 프레임 324 ms 늦음). 이 기록은 남은 것이 적어 확정하지 못했습니다. 그 시각 근처에 도구가 python 여러 개의 작업 집합을 정리하고 등급도 제한했습니다.
  - R3 112.8 ms: DynEnv 벤치의 worker는 일부러 보통 아래(`below_normal`)입니다. 부하에서 선점되는 것은 설계대로이고, lease 경로가 아닙니다.
  - G2 첫 슬롯: 오래된 FastDDS SHM 파일로 전송이 망가진 경우로 봅니다(main 세션의 15 Hz 관찰). 그 슬롯의 결과 파일은 둘째 슬롯이 덮어써서 간격 기록이 없습니다. 강제 종료가 금지라 재현하지 않았습니다.
- 고친 것(`lowprio.keep_class`, `ControlThreads`):
  - drive.py(`--env ros`), `recovery.py game`, dyn_platform은 인자를 읽자마자 `above_normal()`을 부르고 `keep_class()`로 그 등급을 지킵니다. 시간 임계 스레드 하나가 50 ms마다 등급을 확인하고, 바뀌었으면 되돌립니다. 시작, relay 대기, 정지 대기, arm 중에도 지키고, `ControlThreads.tick()`도 프레임마다 확인합니다.
  - ProBalance는 보통 등급만 길들이므로, 되돌린 뒤에는 다시 건드리지 않습니다.
  - dyn_platform(mock의 relay 자리)도 플랜트 루프와 ROS executor를 시간 임계로 올립니다.
- 계측:
  - 늦은 명령 기록에 `pub_ms`(publish 호출), `pre_ms`(프레임 입구부터 publish까지), `after_prev_ms`(앞 명령 뒤 정리), `page_faults`, `ws_mb`, `priority_class`(arm 때와 다를 때)가 붙습니다.
  - 요약에는 `page_faults_max`, `class_changed_frames`, `class_restores`가 있습니다.
  - dyn_platform의 `platform_stats`에는 `delivery_ms_max`(보낸 시각 `sent_steady_ns`부터 도착까지, 같은 PC의 QPC)가 있습니다. `lease_events`에는 끊길 때 마지막 명령 뒤 시간, 그 프레임의 지연, 다음 명령이 앞 명령 뒤 몇 ms에 보내졌는지가 남아, 보낸 쪽이 늦었는지 받은 쪽이 늦었는지를 가릅니다. `page_faults_max`, `class_changes`, `class_restores`도 있습니다.
- 시험: `tests/python/test_lease_under_load.py`(slow, 도메인 67, SHM 기본 전송)입니다.
  - 바쁜 프로세스 4개와 플랫폼·러너를 코어 4개에 묶고, 길들이기 스레드가 2 s마다 러너와 플랫폼을 idle 등급으로 내립니다.
  - 그 상태에서 `recovery.py game`(mpc_new, ring_beta-10 / ring_beta+15, 킥)을 돌립니다.
  - 합격 조건:
    - 두 회차 모두 한 번에 완주하고 킥이 OK입니다.
    - 플랫폼 lease 끊김 0입니다.
    - 명령 간격 최대가 100 ms 미만입니다.
    - 러너와 플랫폼이 스스로 등급을 되돌렸습니다(class_restores > 0).
    - 모든 프로세스가 끝까지 살아 있고 종료 코드 0입니다.
  - 고치기 전(같은 시험, 등급 유지 끔): 불합격했습니다. 플랫폼이 idle에서 시작하며 굶어 텔레포트 서비스가 답하지 않았고(`no response from /ac/sim/command`), 러너가 종료 코드 1로 끝났습니다.
  - 고친 뒤: 합격했습니다. 명령 간격 최대 50.3 / 60.3 ms, p99 18.4 / 18.3 ms, 러너 되돌림 15 / 28회, 플랫폼 되돌림 57회, 플랫폼 lease 끊김 0입니다.
- 게임(2026-12-05 02:49–02:53, 게임 락 4분, `acl_proving_ground-all`, ucm_2016, 메인 relay 그대로):
  - 스키드패드 미션 2회(실차 스택 + judge, 식별 모델 v3): 둘 다 합격했습니다. judge 공식 기록은 9.6475 / 9.6155 s, 콘 0, 정지 구역 안입니다. 명령 간격 최대 69.0 / 34.5 ms, p99 21.7 / 22.9 ms, lease 끊김 0입니다. 69 ms 한 번은 프레임이 60.7 ms 늦게 온 경우(대기 구간, 게임·relay 쪽)이고, 루프 안 지연(`pre_ms`)은 0이었습니다. 둘째 미션 중 drive의 등급이 한 번 바뀌었고 keeper가 되돌렸습니다(`class_restores` 1). 같은 시간 도구의 로그에는 python 제한이 20번 넘게 있었습니다.
  - `recovery.py game --ctrl mpc_new`, ring_beta-10 / ring_beta+15 × 2 seed: 4회 모두 한 번에 완주했고 킥은 OK였습니다. 명령 간격 최대 31.4–35.3 ms, p99 20.4–20.9 ms, 50 ms 넘은 명령 0입니다.
- 개발 PC에 이런 도구가 있으면:
  - 우선순위 조정(Process Lasso라면 ProBalance)의 제외 목록에 `python.exe`, `ac_relay.exe`, `acs.exe`를 넣거나, 실험 동안 그 기능을 끕니다.
  - 작업 집합 정리(Process Lasso라면 SmartTrim)의 제외 목록에도 같은 셋을 넣습니다. 게임과 python이 몇 시간에 수십–수백 번 정리됐습니다.
  - relay는 C++이라 우리 keeper가 없습니다. 보통 이상 등급으로 띄우거나 위 제외로 막습니다.
  - 실차 컴퓨터에는 이런 도구를 두지 않습니다.

### 2.3 자율주행 상태 기계와 미션 선택 (계약 v2, `apps/laplab/as_state.py`)

KSAE 자율주행 포뮬러 규정(2026 제정안 v6, 이하 "규정")이 정한 상태와 미션을 스택의 AS 노드(`as_supervisor`)가 가집니다. 하드웨어 안전 사슬(DSMS, DSB, 셧다운 회로, 시작·종료 버튼)은 차의 것이고, 스택은 car_bridge가 보고하는 그 신호를 보고 상태를 정합니다. 드라이버는 상태가 DRIVING일 때만 arm합니다. 규정의 이름은 FS-Driverless와 다릅니다: DS(AS), DSMS(ASMS), DSSI(ASSI), DSB(EBS), DSO(ASR), RTAD(AS Ready). 둘이 다르면 규정을 따릅니다.

```mermaid
stateDiagram-v2
    [*] --> OFF
    OFF --> CHECK: DSMS on
    CHECK --> OFF: DSMS off
    CHECK --> READY: 모든 조건 5 s 이상 연속 (제6조⑤, 제37조②)
    CHECK --> EMERGENCY: RES/종료 버튼, DSB 작동
    READY --> DRIVING: 시작 버튼(go) (제26조②)
    READY --> EMERGENCY: 조건 하나라도 잃음
    DRIVING --> FINISHED: 미션 완료 + 정지 (제6조⑥, 제35조③)
    DRIVING --> EMERGENCY: RES/종료 버튼, DSB, heartbeat, 차 신호 끊김, 해제, 미션 실패, DSMS off
    FINISHED --> OFF: DSMS off
    EMERGENCY --> OFF: 정지 상태에서 DSMS off
```

| 상태 | 규정 | DSSI(제20조) | 들어가는 조건 | 스택이 하는 일 |
|---|---|---|---|---|
| OFF | 수동운전 상태 등 | 소등 | DSMS off | 구동 명령 없음 |
| CHECK | 시스템점검 상태(제6조④) | 황색 점멸 | DSMS on | 조건 확인: 미션 선택, DSB armed, 제동압 충분(제25조①2), 정지, 차 신호·critical heartbeat 살아 있음, 드라이버 준비(코스 받고 MPC 빌드 끝남), 드라이버 해제 상태. 지금 막힌 조건은 `AsState.blocking` |
| READY | RTAD(제6조⑤) | 황색 | CHECK에서 조건이 모두 5 s 이상 연속 | 제동 유지 요청(`brake_request`), go 대기. READY에 들어오기 전에 누른 시작 버튼은 세지 않음 |
| DRIVING | 자율주행 상태(제6조③) | 청색 | READY에서 시작 버튼 | 드라이버가 arm하고 달림 |
| FINISHED | 자율주행 종료 상태(제6조⑥) | 소등 | 드라이버가 미션 완료를 알리고(heartbeat `mission=done`) 차가 정지 | 드라이버는 정지까지 제동하고 FINISHED를 받은 뒤 해제. DSMS off까지 유지 |
| EMERGENCY | (규정에 따로 없음, FS의 AS Emergency) | 소등(제20조①) | 위 그림의 DRIVING → EMERGENCY 사유, READY 조건 상실 | 드라이버: 스로틀 0, 브레이크 1(조향은 드라이버 값)로 정지까지, 그다음 해제하고 멈춤(다시 arm하지 않음). 정지 상태에서 DSMS off까지 유지 |

미션(제21조)과 스택 설정(`as_state.MISSIONS`): 검차(1), 가속(2, `accel:accel_std`), 스키드패드(3, `skidpad:skidpad_std:ksae`), 오토크로스(4), 트랙드라이브(5). 스택이 모는 것은 가속과 스키드패드이고, 나머지를 고르면 `SelectMission`이 거절합니다. 미션은 OFF·CHECK에서만 바꿀 수 있고(READY부터 잠김), 바꾸면 CHECK의 5 s를 다시 셉니다. `realcar_bringup`은 AS 노드를 먼저 띄우고, 고른 미션의 코스·드라이버 설정으로 코스 노드와 drive를 띄웁니다(`--mission`은 피트 노트북처럼 여기서 고름, 없으면 car_bridge가 고를 때까지 기다림).

기존 장치와의 관계:
- 명령 lease(200 ms)와 car_bridge의 워치독은 그대로입니다. DRIVING 중에 드라이버가 해제되면(어떤 `DISARM_*`이든, 미션 완료 전) AS는 `disarm:<사유>`로 EMERGENCY입니다. RES(9)·FAULT(10)는 car_bridge가 해제하고, 드라이버는 원래대로 다시 arm하지 않습니다.
- epoch: arm할 때마다 새 epoch(v1과 같음). AS 게이트가 있으면 arm은 DRIVING에서만, 에피소드당 한 번입니다(v1의 "정지 후 arm"은 출발점 보기(look)에서 arm 없이 정지만 기다림으로 바뀜).
- heartbeat(`contract.Heartbeat`, 0.2 s): AS 노드는 critical 노드(`laplab` = 드라이버, `perception_course`)의 heartbeat가 1.0 s 끊기면 잃은 것으로 봅니다. 차 신호(`/ac/as/car`)는 0.5 s.
- `/diagnostics`의 플랫폼 상태는 정보용이고, AS 판단에 쓰는 차 신호는 타입 메시지 `AsCarSignals`입니다.

car_bridge가 할 일(차 쪽)과 스택이 정하는 일:

| car_bridge (차) | 스택 (AS 노드 + 드라이버) |
|---|---|
| `/ac/as/car`를 20 Hz 이상: DSMS, DSB armed / 작동, 제동압 충분(제25조①2), RES·종료 버튼·셧다운 회로 개방(`emergency_stop`), 시작 버튼 누른 횟수(`go_count`), 정지(바퀴 속도) | `AsState`(상태, 미션, DSSI, 제동 요청, 사유, 막힌 조건)를 20 Hz와 바뀔 때 |
| DSSI 램프를 `AsState.dssi`대로 켬(제9조, 제20조) | DSSI 값을 정함 |
| 대시보드 미션 스위치 → `SelectMission` 호출 | 미션 확인(스택이 모는 미션인지), READY부터 잠금 |
| 하드웨어 안전: RES·종료 버튼이면 셧다운 회로 개방과 DSB 작동(스택을 기다리지 않음), DSMS off면 구동·조향·제동 제어 차단(제8조③) | EMERGENCY에서 스로틀 0·브레이크 1·해제(하드웨어 정지의 보조) |
| `/ac/drive/control`: `AsState.drive_allowed`가 거짓이면 arm 거절(이중 확인), lease 200 ms, RES 9·FAULT 10 해제 | 드라이버는 DRIVING에서만 arm, 떠나면 정지까지 제동 후 해제 |
| 시작 버튼 → SS 릴레이(제10조, 제18조), 자율주행 릴레이는 READY에서만 닫음(제17조②, 제25조) | READY 판정(5 s 점검)과 go 판단 |
| FINISHED에서 차를 붙잡아 둠(DSB 또는 주차 제동) | 미션 완료 판단(드라이버의 완료 + 정지) |

AS 노드 자체가 죽으면 `AsState`가 끊기고, 드라이버는 0.5 s 뒤 DRIVING이 아닌 것으로 보고 제동·해제합니다. car_bridge도 `AsState`가 끊기면 DSB를 걸어야 합니다.

규정에서 정하지 않아 스택이 정한 것(질문으로 남김):
- 규정에는 RES(원격 비상 정지)가 없습니다. 유인 운용이면 탑승 감독자의 종료 버튼(제11조), 무인 운용(제24조④가 "탑승할 수 있다")이면 무엇으로 멈추는지 정해져 있지 않습니다. 스택은 둘 다 `emergency_stop` 하나로 받습니다.
- 규정에는 비상 상태가 없고(제6조⑥은 중단도 "종료"), DSSI 청색 점멸·경고음도 없습니다. 스택의 EMERGENCY는 DSSI 소등으로 냅니다.
- go 뒤 최소 대기: 규정은 5 s를 시스템점검(CHECK)에 둡니다. RTAD 뒤 대기는 없어서 `GO_MIN_READY_S` = 0입니다(FS는 AS Ready 5 s 뒤 go).
- 시작 버튼이 SS 릴레이를 닫는 신호(제10조②)라서, "go"는 car_bridge가 버튼 누름을 세어 보냅니다. RTAD 전에 누른 버튼이 차 쪽에서 무엇을 하는지(SS가 닫히는지)는 규정에 없습니다.
- 정지 후 30 s 안에 종료로 바꿔야 합니다(제35조③). 스택은 정지 즉시 바꿉니다. 정지 30 s 뒤 재출발(제27조, 제38조)은 다루지 않습니다(EMERGENCY/FINISHED 래치, DSMS off 후 다시).
- 검차 미션(제22조: 바퀴를 떼고 구동축 저속, 조향 ±15° 0.5–1 Hz 25–30 s, 제동 명령 후 3 s 안에 정지)은 아직 드라이버가 없습니다.

## 3. AC에서 옮겨지는 것과 아닌 것

| 항목 | AC에서 옮겨짐 | 옮겨지지 않음 → 실차에서 | 어떻게 덮나 |
|---|---|---|---|
| 차량 동역학 구조 | DynEnv 구조(이중 궤도, 하중 이동, 결합 슬립, 지연·컴플라이언스), 식별 파이프라인, 한계표 보정 | 수치 전부 | 사양 → 사전 모델(docs/15) → 실차 식별 → 사후 모델 |
| 타이어 | 형식(마찰 타원, 하중 감도 지수) | 마찰 수준: AC 식별값은 파일값보다 25–30 % 낮았음(온도·공기압, docs/12 §5). 실차는 노면·온도·마모로 세션마다 변함 | 사양의 `surface_mu_scale` 넓게, 세션 시작마다 원선회 한계 확인, 온라인 그립 추정(MPC A2) |
| 속도 그립(`mu_y_v2`) | 없음 | AC 타이어 가열의 대리 변수 | 실차에서 0으로 시작, 큰 원 데이터가 있으면 다시 맞춤 |
| 액추에이터 | 없음(AC 조향·페달은 이상적) | EPS 지연·변화율·백래시, 인버터 토크 응답, 브레이크 유압 | `actuator.py` 프로파일(docs/14): 게임 앞에 가상으로 넣어 개발, 실차 ident로 교체 |
| 지연 | 측정 방법(docs/07 §7) | AC 1 프레임 + relay. 실차: 센서 + 계산 + CAN + 액추에이터 | 실차에서 `latency` 방식 재측정, DR에 +0–2 프레임 |
| 트랙션 컨트롤 슬립비 | TC 규칙(`mpc_tc_slip`), 측정 슬립비의 식과 여백(`slipmeas.py`: 휠속도 4 + 추정 vx와 그 σ + 보정 반경 + IMU ax; 여백 = 3σ + ax × 한 프레임) | 게임의 슬립 채널(실차는 NaN). 휠속도 센서 잡음, 휠과 속도 추정의 시각 차이, 회전반경 | `--slip measured`(실차·추정 odom의 기본값). 실차에서 휠속도 잡음과 센서 시각 차이를 재서 `SlipConfig`(σ_ω, τ)를 바꿈. DynEnv와 게임 Accel에서 잘못된 개입 0, 게임 슬립 TC 대비 +1 % 안(docs/10 §14) |
| 상태 추정 | 추정기 구조, 잡음 모델, 위치추정 노드(`localization.py`: IMU + 휠 + 조향 + 콘 랜드마크, 선택 GNSS; 입력을 stamp 순서로 버퍼링, `/ac/estimation/odom`을 GT odom 규약으로 냄) | GT 없음: IMU 바이어스, 휠 슬립, 유효 회전반경(공칭과 수 % 차이), GNSS 오차 | 출발선 정지 중 자이로 바이어스 보정, 회전반경 1회 보정(`localization.py calibrate`), realcar.NOISE와 `SENSORS`를 실측 산포로 교체. 에뮬레이터 자리에 실제 센서 드라이버. RTK는 두 종목에 불필요(docs/07 §8) |
| 인식 | `/ac/sensing/cones` 인터페이스, 현실성 모델 형식 | AC 렌더 영상(조명·질감·렌즈 왜곡), LiDAR 합성 점군 | 영상에서 학습한 모델은 옮기지 않음. 검출기 출력 통계(거리별 검출률·잡음·색 오류)를 실차에서 재서 cone_detector 프리셋을 보정 |
| 노면 | 평탄, 균일 그립 | 경사, 요철, 먼지, 젖음, 콘 위치 오차 | 강건 DR(그립 ±, 코스 잡음), 실차 첫 주행은 건조 노면만 |
| 장착 | 사양의 장착 위치 → 프리셋 | 실제 장착 오차 | 캘리브레이션, `extrinsic_*_bias` DR |

## 4. DR 포락선

제어기·정책은 아래 합집합에서 시험·학습합니다. 실차 모델이 이 안에 있어야 합니다.

1. AC 식별 모델 v2/v3(+ 그립 배율 `robust.SCENARIOS`) — 구조 다양성.
2. 사양 DR: `vehicle_spec.dr_models(spec, n, seed)`가 사양의 모든 불확실 항목(질량, CG, Iz, 타이어 마찰·강성·형상, 공력, 토크, 브레이크, 조향)을 균일 추첨. 실차 사양이 오기 전에는 프록시 사양 + 넓힌 마찰(`surface_mu_scale` 0.6–1.0)로 대신합니다.
3. 액추에이터 DR: 프로파일의 `dr`(`actuator.sample_profile`).
4. 지연 0–2 프레임 추가, 추정기 잡음, 콘 검출 현실성 DR.

포함 검사: 실차 식별 후 `vehicle_spec.fuse`의 사후값이 각 항목의 DR 범위 안인지 확인합니다. 밖이면 범위를 넓히고 정책·튜닝을 다시 돌립니다. 합격(시뮬): 포락선 위 skidpad·accel에서 DNF 0, 콘 0, 랩 시간 분산 보고.

## 5. 실차 도입 절차와 합격 기준

| 단계 | 하는 일 | 합격 기준 | 도구 |
|---|---|---|---|
| 0. 정적 점검 | 코너 저울(질량·하중 배분), 기울임 시험(CG 높이), 조향 지도(명령 5점 × 좌우, 바퀴각 측정, Ackermann), 센서 외부 파라미터, 시계 동기, RES·워치독·해제 경로, 토픽 표(§2) 전부 발행 | 사양 갱신; 질량 ±0.5 %, 조향 지도 RMS < 0.2°, 외부 파라미터 < 1 cm / 0.2°, stamp 오프셋 < 1 ms, 워치독 200 ms에서 해제 확인 | `vehicle_spec.py validate/build` |
| 1. 액추에이터 식별 | 정지(잭업 → 바닥) 램프·chirp, 저속 원 위 횡하중 아래 램프(`--act-probe`) | 식별 프로파일이 측정 바퀴각을 RMS < 0.3°로 재현, 반복 산포 → `dr` | `campaign.py --act-probe`, `actuator.py ident` (docs/14 §5) |
| 2. 식별 캠페인(주차장) | 공터 카탈로그를 실제 공간으로 축소: `Area`(x/y 범위)만 바꾸면 `build_catalog(probe, area)`가 원 반경·차선 길이·속도를 맞춤(예: 60 × 100 m → 원 8·12·20 m, 차선 ~80 m). 처음엔 probe의 `ay_lim`을 0.7배로 제한해 원 램프 끝을 잘라냄 | hold-out 2초 위치 오차 중앙값 ≤ 0.5 m(AC v3 0.41), 탄 반경에서 한계 ay 오차 ≤ 0.5 m/s², 사후값이 DR 범위 안 | `campaign.py`, `bagdata.py`, `dynfit.py --sensors realcar`, `vehicle_spec.fuse` |
| 3. 그림자 모드 | 사람이 운전(또는 저속 원격), 자율 스택은 명령을 기록만(drive.py shadow 드라이버와 같은 구조) | 추정기 vs INS 위치 < 0.1 m, 그림자 조향 vs 사람 차이 기록(목표 아님), 솔버 초과 < 0.5 %, NaN 0, 콘 맵 vs 측량 RMSE < 0.2 m | drive.py shadow, 추정기, P1 |
| 4. 제한 제어 | 자율 명령 적용 + 게이트: 속도 상한(5 → 10 m/s), ay 상한(식별 한계의 50 %), 코리도 이탈(|n| > 0.5 m → 제동), RES·사람 개입. skidpad 저속, accel 짧게 | 게이트 발동 < 5 % 시간, 콘 0, 횡 오차 d(s) RMSE < 0.3 m, 사후 모델 예측 대비 랩 오차 < 0.2 s | MPC/trim + 게이트(실차 전용) |
| 5. 전체 제어 | 상한을 단계적으로(ay 50 → 70 → 85 %) | 각 단계 DNF 0·콘 0 3회 연속; 실차 vs 사후 모델 랩 오차 ≤ 0.1 s(skidpad), d(s) 상관 ≥ 0.9 | gapeval(실차 세션) |

- 각 단계의 기록은 다음 단계의 모델 갱신에 씁니다(2 → 사후 모델 → 3–5의 MPC 모델·DR 중심).
- 게이트는 실차 전용입니다(게임 실험에는 넣지 않음).

## 6. 실차 전에 할 것 (게임·오프라인)

- 실차 사양(초안이라도)으로 `vehicle_spec.py build` → 제어기·정책을 사양 DR(§4)에서 시험.
- 가상 액추에이터(`act_profile=` 사양 프로파일)를 단 채로 게임 시험: 실차 액추에이터 한계 아래에서도 동작하는지.
- 실차 센서 장착(사양) 프리셋으로 게임 인식 파이프라인(P1) 시험: 시야·가림·거리별 검출률.
- 장기: 우리 차의 AC 모드(docs/15 §8)로 게임 안에서 모양·센서 시야까지 맞춤.
- 센서·계산기 최소/권장 사양과 근거(스윕·폐루프·노드 프로파일): [docs/18](18_sensor_compute_requirements.md).
- GT 없는 주행(docs/07 §8): 게임에서 위치추정 노드(콘 패키지, RTK 패키지)로 Accel·Skidpad 콘 0, DNF 0, GT 상태 대비 +0.2…+1.2 %. 실차 전에 남은 것: 게임 Skidpad 콘 패키지 횡오차(7–8 cm)가 DynEnv(1.3 cm)보다 큰 원인(relay 검출기 오차 모델 의심), 실제 IMU·휠 센서의 잡음·바이어스·지연 측정으로 `SENSORS` 교체.
