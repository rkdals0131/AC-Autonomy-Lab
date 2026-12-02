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
