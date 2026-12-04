# 시스템 구조 및 센서 배치 가이드

## 1. 전체 데이터 흐름

```text
Assetto Corsa (CSP 0.2.11)
  └─ apps/lua/ac_autonomy_bridge (무후킹 CSP Lua, LAZY=NONE)
       ├─ 차량·4륜·타이어 슬립/하중·물리 GT ──→ Local\AC_Autonomy_State (Seqlock MMF)
       ├─ 제어 명령 + 동적 센서 리그 설정 ←── Local\AC_Autonomy_Control (Seqlock MMF)
       │    └─ ac.overrideCarControls(0) (200 ms 워치독, 브레이크/조향 개입·F11 즉시 해제)
       ├─ 수요 기반 GPU 카메라/Depth (ac.GeometryShot + ui.ExtraCanvas R32_FLOAT)
       │    └─ D3D11_RESOURCE_MISC_SHARED 핸들 (구독자 없으면 0 ms 오버헤드)
       └─ 3D 월드 오버레이 (draw3D: 센서 축/프러스텀 + Local\AC_Autonomy_Overlay 궤적)

ac_relay (Windows C++20, ROS 2 Jazzy / pixi, ROS_DOMAIN_ID=43)
  ├─ SensorSynthesizer (rclcpp 비의존):
  │    ├─ 임의 장착 IMU (/ac/imu/data_raw): CG→장착점 레버암 가속도(α×r + ω×(ω×r)) + 중력 + 노이즈
  │    ├─ 임의 장착 RTK GNSS (/ac/gnss/fix, /ac/gnss/vel): FSK-2026-*.json 영광 RTK 좌표계(35.292°N, 126.574°E)
  │    ├─ 4륜 엔코더·슬립·하중 (/ac/wheels/state, /ac/wheels/odometry)
  │    └─ 트랙 콘 GT (/ac/ground_truth/cones) + FOV/거리/노이즈 가상 콘 센서 (/ac/sensing/cones)
  ├─ GpuTextureReader (DX11 OpenSharedResource + WIC JPEG):
  │    ├─ /ac/camera/<name>/{image_raw, preview/image/compressed, depth/image_raw, camera_info}
  │    └─ /ac/lidar/<name>/{points, preview/points} (32FC1 Depth → 다채널 3D PointCloud2)
  └─ /clock, /tf, /tf_static, /ac/drive/control, /ac/drive/command, /ac/overlay/path
```

## 2. 좌표계 계약

- **ROS `world` (ENU)** ↔ **Assetto Corsa `(X_ac, Y_ac, Z_ac)`** (`FSK-2026-Endurance.json` 및 `fast_lane.ai` 교차 검증 완료):
  - `x_enu (East)  = +X_ac`
  - `y_enu (North) = -Z_ac`
  - `z_enu (Up)    = +Y_ac`
- **`base_link` (ROS FLU)**: 후륜 차축 중심 아래 명목 지면점 (`+x` 전방, `+y` 좌측, `+z` 상방).
- **장착 좌표 수정법**: `bridge/presets/<preset>.json`의 `sensors.{imu, gnss, cameras, lidars, cone_detector}`에서 `mount_pos_base_m: [x, y, z]`와 `mount_rpy_deg: [roll, pitch, yaw]`만 수정하면, 코드 재컴파일 없이 `/tf_static`, IMU 레버암 보정, GNSS 안테나 위치, 인게임 GPU 카메라 위치 및 3D 프러스텀 표시까지 일괄 반영됩니다.

## 3. ROS 2 토픽 표

| 토픽 | 메시지 타입 | 설명 |
| --- | --- | --- |
| `/ac/imu/data_raw` | `sensor_msgs/Imu` | 임의 장착점 레버암 보정 specific force + 각속도 |
| `/ac/gnss/fix` | `sensor_msgs/NavSatFix` | FSK 영광 트랙 RTK 기준 WGS84 좌표 (기본 20 Hz) |
| `/ac/gnss/vel` | `geometry_msgs/TwistWithCovarianceStamped` | 안테나 장착점 ENU 속도 |
| `/ac/wheels/state` | `ac_msgs/WheelState` | 4륜 각속도·조향각·하중·슬립각·슬립비·Fx/Fy/Mz·서스펜션 |
| `/ac/wheels/odometry` | `nav_msgs/Odometry` | 휠 구름·조향 적분 오도메트리 (`wheel_odom`) |
| `/ac/vehicle/state` | `ac_msgs/VehicleState` | 차속·RPM·기어·운전자/적용 입력·파워트레인·랩 정보 |
| `/ac/ground_truth/ego/{pose,odom}` | `PoseStamped` / `Odometry` | `world → gt/base_link` 물리 자세 GT |
| `/ac/ground_truth/{track_centerline,cones,cone_markers}` | `Path` / `ConeArray` / `MarkerArray` | FSK 트랙 중심선 및 RTK 콘 GT (Blue/Yellow/Orange) |
| `/ac/sensing/{cones,cone_markers}` | `ConeArray` / `MarkerArray` | 현실성 모델이 적용된 가상 콘 검출 (SLAM 입력용). `id`는 0(고유 ID 없음), stamp는 촬영 시각 |
| `/ac/debug/cone_detection_truth` | `ConeArray` | 위와 같은 순서의 정답: `id`=GT 콘 ID(0=오검출), 정답 색·위치, `confidence`=보이는 비율 (teacher/평가 전용) |
| `/ac/camera/<name>/image_raw` | `sensor_msgs/Image` | RGB8 원본 (구독 시에만 GPU 캡처 활성) |
| `/ac/camera/<name>/preview/image/compressed` | `sensor_msgs/CompressedImage` | 절반 해상도 JPEG (Foxglove 표시용) |
| `/ac/camera/<name>/depth/image_raw` | `sensor_msgs/Image` | `32FC1` 광축 거리(m) |
| `/ac/lidar/<name>/{points,preview/points}` | `sensor_msgs/PointCloud2` | `x, y, z, range, ring` 3D LiDAR 점군 |
| `/ac/drive/{control,command,state}` | `DriveControl.srv` / `DriveCommand` / `DriveState` | 단일 소유권·200 ms 워치독·F11 패닉 Drive-by-Wire |
| `/ac/overlay/path` | `nav_msgs/Path` | 인게임 AC 노면 3D 궤적 오버레이 입력 |
| `/ac/sensors/config` | `std_msgs/String` (latched JSON) | 차량 블록(`steer_lock_deg` 등)과 센서 장착 = 프리셋 / `vehicle_spec` 센서 조각 |
| `/ac/sim/{command,command_result}` | `SimCommand.srv` / `SimCommandResult` | 텔레포트·리셋 (AC 전용, 실차 스택은 쓰지 않음) |
| `/ac/perception/{cones,map}` | `ConeArray` | 인식 노드의 콘(base_link), 코스 노드의 지도 콘(odom) |
| `/ac/perception/course` | `ac_msgs/CourseEstimate` | 코스 노드 → 드라이버: 종류(skidpad/accel), 기하, 중심선·좌우 경계, 맞춤 품질. RELIABLE + TRANSIENT_LOCAL |
| `/ac/perception/course_cmd` | `ac_msgs/CourseCommand` | 드라이버 → 코스 노드 (에피소드 리셋) |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 플랫폼 상태와 스택 노드 heartbeat |

ROS 계약 버전은 `apps/laplab/contract.py`의 `CONTRACT_VERSION`(현재 1)이고, 실차가 내야 할 것과 AC 전용인 것의 구분, 버전 이력은 [docs/16 §2](16_sim2real.md)에 있습니다.

## 4. 가상 콘 센서 현실성 모델

`bridge/presets/*.json`의 `sensors.cone_detector`에서 조정합니다. 키가 없으면 해당 효과는 꺼집니다(이전 동작). 기본 프리셋 값은 카메라+LiDAR 융합 검출기를 가정한 출발점이며 실차 데이터로 보정해야 합니다.

| 키 | 기본 프리셋 | 의미 |
| --- | --- | --- |
| `range_noise_pct`, `range_noise_quad_per_m`, `min_range_sigma_m` | 0.01, 0.0005, 0.02 | 거리 노이즈 σ = max(최소값, pct·r + quad·r²) |
| `bearing_noise_deg` | 0.3 | 방위 노이즈 σ |
| `detect_prob_near`, `range_50pct_m`, `falloff_width_m` | 0.97, 18, 2.5 | 거리별 검출 확률 (18 m에서 약 50%) |
| `color_accuracy`, `color_accuracy_at_max_range`, `color_swap_share` | 0.97, 0.8, 0.25 | 거리에 따라 떨어지는 색 정확도, 오류 중 25%는 파랑↔노랑(작은↔큰 주황) 뒤바뀜 |
| `occlusion`, `cone_base_radius_m`, `cone_height_m`, `min_visible_fraction` | true, 0.114, 0.325, 0.4 | 앞 콘에 의한 가림 (센서 높이 기준 그림자 + 좌우 겹침) |
| `false_positives_per_scan` | 0.3 | 스캔당 평균 오검출 수 (포아송, 시야 내 균일) |
| `latency_s` | 0.05 | 처리 지연. 늦게 발행되지만 stamp는 촬영 시각 |
| `extrinsic_yaw_bias_deg`, `extrinsic_pos_bias_m` | 0 | 장착 캘리브레이션 오차 (실제 센서는 틀어져 있지만 공칭 위치로 변환해 보고) |
| `expose_gt_ids` | false | 디버그 전용. 켜면 `Cone.id`에 GT ID가 실려 SLAM 데이터 연관이 공짜가 됨 |

노이즈를 끄면(`enable_noise=false`) 확률적 효과(검출 확률, 오검출, 색 오류, 노이즈)는 빠지고 가림·지연·캘리브레이션 오차는 그대로 적용됩니다.

## 5. 드라이브 바이 와이어 해제 조건

`ac.overrideCarControls(0)`로 차를 몰 때, 아래 경우 즉시 제어를 놓고 사람에게 돌려줍니다. 사람 개입과 F11로 해제된 경우에는 그 epoch가 잠기므로, 호스트가 다시 arm(새 epoch)해야 재개됩니다.

| 해제 사유 (`disarm_reason`) | 조건 |
| --- | --- |
| `1` 시간 초과 | 명령이 `lease_timeout_ms`(기본 200 ms)보다 오래 끊김, 또는 relay가 쓴 시각(Lua 시계로 바꾼 `sent_qpc_ns`)이 그보다 오래됨. 호스트 프로세스가 죽으면 이 경로로 해제 |
| `2` 사용자 브레이크 | 사람이 밟은 브레이크가 우리가 낸 브레이크 명령(최근 두 프레임 최대값)보다 0.08 이상 큼 |
| `3` 사용자 조향 | 게임패드 조향 스틱이 0.3초 넘게 0.25 이상 기울어짐 |
| `4` F11 / 패닉 버튼 | 인게임 F11 또는 앱 창의 패닉 버튼 |
| `5`/`7` 일시정지·리플레이, `6` 호스트 해제 | 게임 상태 또는 호스트의 disarm 요청 |
| `8` sim command | 텔레포트·리셋이 실행됨 |
| `9` RES, `10` FAULT | 실차 전용: car_bridge가 원격 비상 정지·종료 버튼·DSB 작동, 액추에이터·인버터·AS 고장에 해제 |

실차(계약 v2, docs/16 §2.3)에서는 이 해제 위에 스택의 자율주행 상태 기계가 있습니다. 드라이버(`drive.py --as-gate`)는 AS 상태가 DRIVING(시작 버튼 뒤)일 때만 arm하고, DRIVING 중에 어떤 사유로든 해제되면 AS는 EMERGENCY로 가서 래치됩니다. 사람 개입·F11·RES·FAULT 뒤 다시 arm하지 않는 규칙은 같습니다.

판정에 쓰는 입력에 대해 인게임에서 확인한 사항:

- `physics.getCarInputControls()`와 `ac.getControllerSteerValue()`는 override 중에 **우리가 넣은 값**을 돌려줍니다. 페달은 최종값이 max(사람, 명령)이라 명령보다 큰 부분만 사람 입력으로 봅니다. 조향은 사람 값이 완전히 덮이므로 장치를 직접 읽습니다.
- 조향 개입 감지는 `cfg/controls.ini`의 `INPUT_METHOD=X360`(게임패드)일 때만 동작하며, `[X360] JOYPAD_INDEX`, `STEER_THUMB` 설정을 따릅니다. 휠과 키보드에서는 조향 개입 감지가 꺼지고, 브레이크와 F11로 해제합니다.
- `/ac/vehicle/state`의 `user_steering`은 게임패드면 스틱 원시값이고, 아니면 AC가 보고하는 값(override 중에는 명령값)입니다. `user_brake`, `user_throttle`은 max(사람, 명령)입니다.
